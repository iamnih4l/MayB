import React, { useState } from "react";
import {
  OctagonAlert,
  Pause,
  Play,
  RotateCcw,
  SlidersHorizontal,
  StepForward,
  Video,
  VideoOff,
  X,
} from "lucide-react";
import { HealthInfo, TelemetryFrame } from "@/types/mayb";

interface CinemaTransportBarProps {
  health: HealthInfo | null;
  frame: TelemetryFrame | null;
  selectedScenario: string;
  selectedActor: string;
  confidenceThreshold: number;
  uncertaintyThreshold: number;
  stabilityTicks: number;
  webcamActive: boolean;
  onScenarioChange: (id: string) => void;
  onActorChange: (id: string) => void;
  onStart: () => void;
  onPause: () => void;
  onResume: () => void;
  onStep: () => void;
  onReset: () => void;
  onModelChange: (modelType: string) => void;
  onThresholdsChange: (conf: number, unc: number, stability: number) => void;
  onToggleWebcam: (enabled: boolean) => void;
  onEstopToggle: () => void;
}

function formatTimecode(sec: number): string {
  const safe = Math.max(0, sec);
  const mins = Math.floor(safe / 60);
  const rem = safe - mins * 60;
  return `${String(mins).padStart(2, "0")}:${rem.toFixed(2).padStart(5, "0")}`;
}

export const CinemaTransportBar: React.FC<CinemaTransportBarProps> = ({
  health,
  frame,
  selectedScenario,
  selectedActor,
  confidenceThreshold,
  uncertaintyThreshold,
  stabilityTicks,
  webcamActive,
  onScenarioChange,
  onActorChange,
  onStart,
  onPause,
  onResume,
  onStep,
  onReset,
  onModelChange,
  onThresholdsChange,
  onToggleWebcam,
  onEstopToggle,
}) => {
  const [tuningOpen, setTuningOpen] = useState(false);

  const scenarios = health?.scenarios ?? {};
  const models = health?.available_models ?? ["st_transformer", "tcn", "gru"];
  const simStatus = frame?.status ?? "idle";
  const simTime = frame?.sim_time_sec ?? 0;
  const estopActive = frame?.decision?.safety_status?.estop_active ?? false;
  const isPlaying = simStatus === "running";

  // Visual progress along episode timeline (~15s nominal span, 100% on completion)
  const progressPct =
    simStatus === "completed" ? 100 : Math.min(100, Math.max(0, (simTime / 15.0) * 100));

  const handlePrimaryPlayPause = () => {
    if (isPlaying) {
      onPause();
    } else if (simStatus === "paused") {
      onResume();
    } else {
      onStart();
    }
  };

  return (
    <div className="relative rounded-b-xl border-x border-b border-[#222a36] bg-[#0b0f16]/95 backdrop-blur-md">
      {/* Subtle Top Timeline Scrubber Progress */}
      <div className="h-1 w-full overflow-hidden bg-[#161e2b]">
        <div
          className={`h-full transition-all duration-150 ${
            estopActive
              ? "bg-rose-500"
              : simStatus === "completed"
                ? "bg-emerald-400"
                : "bg-sky-400"
          }`}
          style={{ width: `${progressPct}%` }}
        />
      </div>

      {/* Collapsible Floating Settings / Tuning Popover */}
      {tuningOpen && (
        <div className="absolute bottom-20 right-4 z-30 w-80 rounded-xl border border-[#2a3444] bg-[#0f141d]/95 p-4 text-xs shadow-2xl backdrop-blur-xl">
          <div className="mb-3 flex items-center justify-between border-b border-[#1f2836] pb-2">
            <span className="font-semibold tracking-wide text-slate-100">
              Model & Gate Controls
            </span>
            <button
              onClick={() => setTuningOpen(false)}
              className="rounded p-1 text-slate-400 hover:bg-white/5 hover:text-slate-200"
              aria-label="Close controls"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>

          <div className="space-y-3">
            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="mayb-label mb-1 block">Predictor</label>
                <select
                  value={health?.active_model ?? "st_transformer"}
                  onChange={(e) => onModelChange(e.target.value)}
                  className="w-full rounded-md border border-[#273244] bg-[#090d13] px-2 py-1.5 font-mono text-[11px] text-sky-300 focus:border-sky-500 focus:outline-none"
                >
                  {models.map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="mayb-label mb-1 block">Actor</label>
                <select
                  value={selectedActor}
                  onChange={(e) => onActorChange(e.target.value)}
                  className="w-full rounded-md border border-[#273244] bg-[#090d13] px-2 py-1.5 text-[11px] text-slate-200 focus:border-sky-500 focus:outline-none"
                >
                  <option value="actor_10">actor_10 (Test)</option>
                  <option value="actor_11">actor_11 (Test)</option>
                  <option value="actor_08">actor_08 (Val)</option>
                  <option value="actor_00">actor_00 (Train)</option>
                </select>
              </div>
            </div>

            <div>
              <div className="mb-1 flex justify-between text-[11px]">
                <span className="text-slate-400">Confidence Gate</span>
                <span className="font-mono text-slate-200">{confidenceThreshold.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.4}
                max={0.95}
                step={0.02}
                value={confidenceThreshold}
                onChange={(e) =>
                  onThresholdsChange(parseFloat(e.target.value), uncertaintyThreshold, stabilityTicks)
                }
                className="w-full accent-sky-500"
              />
            </div>

            <div>
              <div className="mb-1 flex justify-between text-[11px]">
                <span className="text-slate-400">Max Uncertainty</span>
                <span className="font-mono text-slate-200">{uncertaintyThreshold.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.2}
                max={0.85}
                step={0.02}
                value={uncertaintyThreshold}
                onChange={(e) =>
                  onThresholdsChange(confidenceThreshold, parseFloat(e.target.value), stabilityTicks)
                }
                className="w-full accent-amber-500"
              />
            </div>

            <div>
              <div className="mb-1 flex justify-between text-[11px]">
                <span className="text-slate-400">Stability Ticks</span>
                <span className="font-mono text-slate-200">{stabilityTicks}</span>
              </div>
              <input
                type="range"
                min={1}
                max={8}
                step={1}
                value={stabilityTicks}
                onChange={(e) =>
                  onThresholdsChange(
                    confidenceThreshold,
                    uncertaintyThreshold,
                    parseInt(e.target.value, 10)
                  )
                }
                className="w-full accent-emerald-500"
              />
            </div>

            <button
              onClick={() => onToggleWebcam(!webcamActive)}
              className={`flex w-full items-center justify-center gap-2 rounded-md border px-3 py-1.5 text-[11px] font-medium transition ${
                webcamActive
                  ? "border-sky-500/50 bg-sky-500/15 text-sky-300"
                  : "border-[#273244] bg-[#121823] text-slate-300 hover:bg-[#18202e]"
              }`}
            >
              {webcamActive ? <Video className="h-3.5 w-3.5" /> : <VideoOff className="h-3.5 w-3.5" />}
              {webcamActive ? "Using Local Webcam Input" : "Switch to Local Webcam Input"}
            </button>
          </div>
        </div>
      )}

      {/* Main Docked Transport Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-2.5">
        {/* Left: Scene / Scenario Picker */}
        <div className="flex min-w-[230px] flex-1 items-center gap-2.5 sm:max-w-sm">
          <select
            value={selectedScenario}
            onChange={(e) => onScenarioChange(e.target.value)}
            aria-label="Select collaborative scenario"
            className="w-full rounded-lg border border-[#253041] bg-[#111722] px-3 py-1.5 text-xs font-medium text-slate-100 transition hover:border-[#34445c] focus:border-sky-500 focus:outline-none"
          >
            {Object.entries(scenarios).map(([id, meta]) => (
              <option key={id} value={id}>
                {meta.title}
              </option>
            ))}
          </select>
        </div>

        {/* Center: Player Transport Buttons & Timecode */}
        <div className="flex items-center gap-2">
          <button
            onClick={onReset}
            title="Reset scene to beginning"
            className="flex h-9 w-9 items-center justify-center rounded-full border border-[#263142] bg-[#121823] text-slate-300 transition hover:border-slate-500 hover:bg-[#1a2231] hover:text-white active:scale-95"
          >
            <RotateCcw className="h-4 w-4" />
          </button>

          <button
            onClick={handlePrimaryPlayPause}
            disabled={estopActive}
            title={isPlaying ? "Pause simulation" : simStatus === "paused" ? "Resume" : "Play scenario"}
            className={`flex h-11 w-11 items-center justify-center rounded-full shadow-lg transition active:scale-95 ${
              estopActive
                ? "cursor-not-allowed border border-slate-700 bg-slate-800 text-slate-500"
                : isPlaying
                  ? "border border-sky-400/50 bg-sky-500/20 text-sky-300 hover:bg-sky-500/30"
                  : "bg-sky-500 text-white hover:bg-sky-400"
            }`}
          >
            {isPlaying ? <Pause className="h-5 w-5" /> : <Play className="ml-0.5 h-5 w-5" />}
          </button>

          <button
            onClick={onStep}
            disabled={estopActive}
            title="Step forward 1 frame (50ms)"
            className="flex h-9 w-9 items-center justify-center rounded-full border border-[#263142] bg-[#121823] text-slate-300 transition hover:border-slate-500 hover:bg-[#1a2231] hover:text-white active:scale-95 disabled:opacity-40"
          >
            <StepForward className="h-4 w-4" />
          </button>

          <div className="ml-2 hidden items-center gap-2 rounded-lg border border-[#1f2836] bg-[#0a0e14] px-3 py-1.5 font-mono text-xs tabular-nums sm:flex">
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                isPlaying
                  ? "animate-pulse bg-emerald-400"
                  : estopActive
                    ? "bg-rose-500"
                    : "bg-slate-500"
              }`}
            />
            <span className="text-slate-100">{formatTimecode(simTime)}</span>
            <span className="text-[10px] uppercase tracking-wider text-slate-500">
              {simStatus}
            </span>
          </div>
        </div>

        {/* Right: Settings Popover & E-Stop */}
        <div className="flex items-center gap-2">
          <button
            onClick={() => setTuningOpen((v) => !v)}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-2 text-xs font-medium transition ${
              tuningOpen
                ? "border-sky-500/50 bg-sky-500/15 text-sky-300"
                : "border-[#253041] bg-[#121823] text-slate-300 hover:border-slate-500 hover:text-white"
            }`}
          >
            <SlidersHorizontal className="h-3.5 w-3.5" />
            <span className="hidden md:inline">Controls</span>
          </button>

          <button
            onClick={onEstopToggle}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-2 text-xs font-bold tracking-wider transition active:scale-95 ${
              estopActive
                ? "border-emerald-500/60 bg-emerald-600 text-white hover:bg-emerald-500"
                : "border-rose-500/60 bg-rose-600/90 text-white hover:bg-rose-500"
            }`}
          >
            <OctagonAlert className="h-3.5 w-3.5" />
            <span>{estopActive ? "RELEASE" : "E-STOP"}</span>
          </button>
        </div>
      </div>
    </div>
  );
};

