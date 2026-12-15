import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  BarChart3,
  Bot,
  Film,
  OctagonAlert,
  Radio,
  ShieldCheck,
} from "lucide-react";
import { CinemaTransportBar } from "@/components/CinemaTransportBar";
import { CollaborationSafetyPanel } from "@/components/CollaborationSafetyPanel";
import { ExperimentControls } from "@/components/ExperimentControls";
import { PerceptionPanel } from "@/components/PerceptionPanel";
import { PredictionPanel } from "@/components/PredictionPanel";
import { ResearchAnalytics } from "@/components/ResearchAnalytics";
import { StatusBadge } from "@/components/ui/StatusBadge";
import { Workstation3D } from "@/components/Workstation3D";
import { HealthInfo, TelemetryFrame } from "@/types/aura";

type PageTab = "stage" | "telemetry" | "research";

export function App() {
  const [activeTab, setActiveTab] = useState<PageTab>("stage");
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [frame, setFrame] = useState<TelemetryFrame | null>(null);
  const [history, setHistory] = useState<TelemetryFrame[]>([]);
  const [wsConnected, setWsConnected] = useState(false);
  const [selectedScenario, setSelectedScenario] = useState("scenario_01_anticipatory_handover");
  const [selectedActor, setSelectedActor] = useState("actor_10");
  const [confThreshold, setConfThreshold] = useState(0.68);
  const [uncThreshold, setUncThreshold] = useState(0.52);
  const [stabilityTicks, setStabilityTicks] = useState(3);
  const [webcamActive, setWebcamActive] = useState(false);
  const [researchResults, setResearchResults] = useState<any>(null);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  const wsRef = useRef<WebSocket | null>(null);

  const fetchHealthAndState = useCallback(async () => {
    try {
      const [hRes, sRes] = await Promise.all([fetch("/api/health"), fetch("/api/state")]);
      if (hRes.ok) {
        const h: HealthInfo = await hRes.json();
        setHealth(h);
        setConfThreshold(h.thresholds.confidence_threshold);
        setUncThreshold(h.thresholds.max_uncertainty_threshold);
        setStabilityTicks(h.thresholds.stability_ticks);
        setWebcamActive(h.webcam_active);
      }
      if (sRes.ok) {
        const s = await sRes.json();
        if (s.frame) {
          setFrame(s.frame);
          setHistory([s.frame]);
        }
      }
    } catch {
      setErrorBanner("Backend API unreachable. Start FastAPI server on port 8000.");
    }
  }, []);

  const fetchResearch = useCallback(async () => {
    try {
      const res = await fetch("/api/research/results");
      if (res.ok) {
        setResearchResults(await res.json());
      }
    } catch {
      // Ignore transient load error
    }
  }, []);

  useEffect(() => {
    fetchHealthAndState();
    fetchResearch();
  }, [fetchHealthAndState, fetchResearch]);

  useEffect(() => {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${proto}//${window.location.host}/ws/telemetry`;
    let closed = false;

    const connect = () => {
      if (closed) return;
      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;
      ws.onopen = () => {
        setWsConnected(true);
        setErrorBanner(null);
      };
      ws.onmessage = (evt) => {
        try {
          const msg = JSON.parse(evt.data);
          if (msg.type === "telemetry" && msg.data) {
            const incoming: TelemetryFrame = msg.data;
            setFrame(incoming);
            setHistory((prev) => [...prev.slice(-119), incoming]);
          }
        } catch {
          // Ignore malformed packet
        }
      };
      ws.onclose = () => {
        setWsConnected(false);
        if (!closed) {
          setTimeout(connect, 1500);
        }
      };
    };

    connect();
    return () => {
      closed = true;
      wsRef.current?.close();
    };
  }, []);

  const postJson = useCallback(async (url: string, body?: object) => {
    setErrorBanner(null);
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: body ? JSON.stringify(body) : undefined,
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      setErrorBanner(err.detail ?? "Request failed");
      return null;
    }
    return res.json();
  }, []);

  const handleStart = useCallback(async () => {
    const data = await postJson("/api/simulation/start", {
      scenario_id: selectedScenario,
      actor_id: selectedActor,
      seed: 42,
    });
    if (data?.frame) {
      setFrame(data.frame);
      setHistory([data.frame]);
    }
  }, [postJson, selectedActor, selectedScenario]);

  const handleReset = useCallback(
    async (scenarioOverride?: string, actorOverride?: string) => {
      const data = await postJson("/api/simulation/reset", {
        scenario_id: scenarioOverride ?? selectedScenario,
        actor_id: actorOverride ?? selectedActor,
        seed: 42,
      });
      if (data?.frame) {
        setFrame(data.frame);
        setHistory([data.frame]);
      }
    },
    [postJson, selectedActor, selectedScenario]
  );

  const handleScenarioChange = (id: string) => {
    setSelectedScenario(id);
    void handleReset(id, selectedActor);
  };

  const handleActorChange = (actorId: string) => {
    setSelectedActor(actorId);
    if (frame?.status !== "running") {
      void handleReset(selectedScenario, actorId);
    }
  };

  const handleStep = useCallback(async () => {
    const data = await postJson("/api/simulation/step");
    if (data?.frame) {
      setFrame(data.frame);
      setHistory((p) => [...p.slice(-119), data.frame]);
    }
  }, [postJson]);

  const handleEstopToggle = useCallback(async () => {
    const engage = !(frame?.decision?.safety_status?.estop_active ?? false);
    const data = await postJson("/api/simulation/estop", { engage });
    if (data?.frame) setFrame(data.frame);
  }, [frame?.decision?.safety_status?.estop_active, postJson]);

  const handleModelChange = async (modelType: string) => {
    const data = await postJson("/api/config/update", { model_type: modelType });
    if (data) {
      setHealth((prev) => (prev ? { ...prev, active_model: data.active_model } : prev));
    }
  };

  const handleThresholds = async (conf: number, unc: number, stab: number) => {
    setConfThreshold(conf);
    setUncThreshold(unc);
    setStabilityTicks(stab);
    await postJson("/api/config/update", {
      confidence_threshold: conf,
      max_uncertainty_threshold: unc,
      stability_ticks: stab,
    });
  };

  const handleToggleWebcam = async (enabled: boolean) => {
    const data = await postJson("/api/config/update", { webcam_enabled: enabled });
    if (data) {
      setWebcamActive(Boolean(data.webcam_active));
      if (data.frame) {
        setFrame(data.frame);
      }
    }
  };

  // Spacebar Play/Pause shortcut on Stage view
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (activeTab !== "stage") return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA" || tag === "BUTTON") return;
      if (e.code === "Space") {
        e.preventDefault();
        if (frame?.status === "running") {
          void postJson("/api/simulation/pause");
        } else if (frame?.status === "paused") {
          void postJson("/api/simulation/resume");
        } else {
          void handleStart();
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [activeTab, frame?.status, handleStart, postJson]);

  const safety = frame?.decision?.safety_status;
  const estopActive = safety?.estop_active ?? false;
  const safetyStatus = estopActive
    ? "error"
    : safety && !safety.is_safe
      ? "error"
      : safety && safety.speed_scale < 1.0
        ? "warning"
        : "success";

  return (
    <div className="min-h-screen bg-[#07090e] text-slate-100">
      {/* Sleek Single-Row Navigation Header */}
      <header className="sticky top-0 z-30 border-b border-[#19202c] bg-[#090d14]/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-[1680px] flex-wrap items-center justify-between gap-3 px-4 py-2">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-sky-500/35 bg-sky-500/10">
              <Bot className="h-4 w-4 text-sky-400" />
            </div>
            <div className="flex items-baseline gap-2">
              <span className="text-sm font-bold tracking-tight text-white">AURA</span>
              <span className="hidden rounded border border-[#253041] bg-[#101620] px-1.5 py-0.5 font-mono text-[10px] text-slate-400 sm:inline">
                SIM · {health?.active_model ?? "st_transformer"}
              </span>
            </div>
          </div>

          {/* Primary Page Switcher */}
          <nav className="flex items-center rounded-lg border border-[#202938] bg-[#0c1119] p-0.5 text-xs">
            <button
              onClick={() => setActiveTab("stage")}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium transition ${
                activeTab === "stage"
                  ? "bg-sky-600 text-white shadow-sm"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <Film className="h-3.5 w-3.5" />
              Stage
            </button>
            <button
              onClick={() => setActiveTab("telemetry")}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium transition ${
                activeTab === "telemetry"
                  ? "bg-sky-600 text-white shadow-sm"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <Activity className="h-3.5 w-3.5" />
              Telemetry
            </button>
            <button
              onClick={() => setActiveTab("research")}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium transition ${
                activeTab === "research"
                  ? "bg-sky-600 text-white shadow-sm"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <BarChart3 className="h-3.5 w-3.5" />
              Research
            </button>
          </nav>

          {/* Compact Live Status Indicators */}
          <div className="flex items-center gap-2">
            <StatusBadge
              status={wsConnected ? "success" : "error"}
              leftIcon={<Radio className="h-3 w-3" />}
              leftLabel={wsConnected ? "Live" : "Offline"}
              rightLabel={frame ? `${frame.sim_time_sec.toFixed(1)}s` : "0.0s"}
            />
            <StatusBadge
              status={safetyStatus}
              leftIcon={<ShieldCheck className="h-3 w-3" />}
              leftLabel={estopActive ? "E-STOP" : safety?.is_safe === false ? "Hold" : "Safe"}
              rightLabel={safety ? `${safety.human_separation_m.toFixed(2)}m` : "--"}
            />
            {activeTab !== "stage" && (
              <button
                onClick={handleEstopToggle}
                className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-bold tracking-wide transition ${
                  estopActive
                    ? "border-emerald-500/50 bg-emerald-600 text-white hover:bg-emerald-500"
                    : "border-rose-500/60 bg-rose-600 text-white hover:bg-rose-500"
                }`}
              >
                <OctagonAlert className="h-3.5 w-3.5" />
                {estopActive ? "RELEASE" : "E-STOP"}
              </button>
            )}
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-[1680px] px-4 py-3">
        {errorBanner && (
          <div className="mb-3 rounded-lg border border-rose-500/40 bg-rose-950/30 px-3 py-2 text-xs text-rose-300">
            {errorBanner}
          </div>
        )}

        {activeTab === "stage" && (
          <section className="overflow-hidden rounded-xl border border-[#202938] shadow-2xl">
            <Workstation3D frame={frame} cinemaMode={true} webcamActive={webcamActive} />
            <CinemaTransportBar
              health={health}
              frame={frame}
              selectedScenario={selectedScenario}
              selectedActor={selectedActor}
              confidenceThreshold={confThreshold}
              uncertaintyThreshold={uncThreshold}
              stabilityTicks={stabilityTicks}
              webcamActive={webcamActive}
              onScenarioChange={handleScenarioChange}
              onActorChange={handleActorChange}
              onStart={handleStart}
              onPause={() => void postJson("/api/simulation/pause")}
              onResume={() => void postJson("/api/simulation/resume")}
              onStep={handleStep}
              onReset={() => void handleReset()}
              onModelChange={handleModelChange}
              onThresholdsChange={handleThresholds}
              onToggleWebcam={handleToggleWebcam}
              onEstopToggle={handleEstopToggle}
            />
          </section>
        )}

        {activeTab === "telemetry" && (
          <section className="grid grid-cols-1 gap-4 xl:grid-cols-12">
            <div className="space-y-4 xl:col-span-6">
              <ExperimentControls
                health={health}
                selectedScenario={selectedScenario}
                selectedActor={selectedActor}
                simStatus={frame?.status ?? "idle"}
                confidenceThreshold={confThreshold}
                uncertaintyThreshold={uncThreshold}
                stabilityTicks={stabilityTicks}
                onScenarioChange={handleScenarioChange}
                onActorChange={handleActorChange}
                onStart={handleStart}
                onPause={() => void postJson("/api/simulation/pause")}
                onResume={() => void postJson("/api/simulation/resume")}
                onStep={handleStep}
                onReset={() => void handleReset()}
                onModelChange={handleModelChange}
                onThresholdsChange={handleThresholds}
              />
              <PerceptionPanel
                frame={frame}
                webcamActive={webcamActive}
                onToggleWebcam={handleToggleWebcam}
              />
            </div>

            <div className="space-y-4 xl:col-span-6">
              <PredictionPanel frame={frame} history={history} />
              <CollaborationSafetyPanel frame={frame} stabilityTarget={stabilityTicks} />
            </div>
          </section>
        )}

        {activeTab === "research" && (
          <ResearchAnalytics
            results={researchResults}
            onRunBenchmark={async () => {
              await postJson("/api/research/run_benchmark");
              await fetchResearch();
            }}
          />
        )}
      </main>
    </div>
  );
}

export default App;
