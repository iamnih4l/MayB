import React from "react";
import { Pause, Play, RotateCcw, Sliders, StepForward } from "lucide-react";
import { HealthInfo } from "@/types/mayb";

interface ExperimentControlsProps {
  health: HealthInfo | null;
  selectedScenario: string;
  selectedActor: string;
  simStatus: string;
  confidenceThreshold: number;
  uncertaintyThreshold: number;
  stabilityTicks: number;
  onScenarioChange: (id: string) => void;
  onActorChange: (id: string) => void;
  onStart: () => void;
  onPause: () => void;
  onResume: () => void;
  onStep: () => void;
  onReset: () => void;
  onModelChange: (modelType: string) => void;
  onThresholdsChange: (conf: number, unc: number, stability: number) => void;
}

export const ExperimentControls: React.FC<ExperimentControlsProps> = ({
  health,
  selectedScenario,
  selectedActor,
  simStatus,
  confidenceThreshold,
  uncertaintyThreshold,
  stabilityTicks,
  onScenarioChange,
  onActorChange,
  onStart,
  onPause,
  onResume,
  onStep,
  onReset,
  onModelChange,
  onThresholdsChange,
}) => {
  const scenarios = health?.scenarios ?? {};
  const models = health?.available_models ?? ["st_transformer", "tcn", "gru"];
  const activeDesc = scenarios[selectedScenario]?.description ?? "";

  return (
    <div className="mayb-panel flex flex-col">
      <div className="mayb-panel-header">
        <div className="flex items-center gap-2">
          <Sliders className="h-4 w-4 text-slate-300" />
          <span className="text-xs font-semibold tracking-wide text-slate-200">
            EXPERIMENT & SCENARIO MANAGER
          </span>
        </div>
        <span className="font-mono text-[11px] uppercase text-sky-400">{simStatus}</span>
      </div>

      <div className="space-y-3 p-3.5 text-xs">
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
          <div className="sm:col-span-2">
            <label className="mayb-label mb-1 block">Collaborative Scenario</label>
            <select
              value={selectedScenario}
              onChange={(e) => onScenarioChange(e.target.value)}
              className="w-full rounded border border-[#253041] bg-[#0c1017] px-2.5 py-1.5 text-xs text-slate-100 focus:border-sky-500 focus:outline-none"
            >
              {Object.entries(scenarios).map(([id, meta]) => (
                <option key={id} value={id}>
                  {meta.title}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="mayb-label mb-1 block">Test Actor Profile</label>
            <select
              value={selectedActor}
              onChange={(e) => onActorChange(e.target.value)}
              className="w-full rounded border border-[#253041] bg-[#0c1017] px-2.5 py-1.5 text-xs text-slate-100 focus:border-sky-500 focus:outline-none"
            >
              <option value="actor_10">actor_10 (Unseen Test)</option>
              <option value="actor_11">actor_11 (Unseen Test)</option>
              <option value="actor_08">actor_08 (Validation)</option>
              <option value="actor_00">actor_00 (Train Ref)</option>
            </select>
          </div>
        </div>

        {activeDesc && <p className="text-[11px] text-slate-400">{activeDesc}</p>}

        <div className="flex flex-wrap items-center gap-2">
          <button
            onClick={onStart}
            className="inline-flex items-center gap-1.5 rounded bg-sky-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-sky-500"
          >
            <Play className="h-3.5 w-3.5" /> Start Scenario
          </button>
          {simStatus === "running" ? (
            <button
              onClick={onPause}
              className="inline-flex items-center gap-1.5 rounded border border-[#2a3648] bg-[#151c27] px-2.5 py-1.5 text-xs text-slate-200 hover:bg-[#1b2433]"
            >
              <Pause className="h-3.5 w-3.5" /> Pause
            </button>
          ) : (
            <button
              onClick={onResume}
              className="inline-flex items-center gap-1.5 rounded border border-[#2a3648] bg-[#151c27] px-2.5 py-1.5 text-xs text-slate-200 hover:bg-[#1b2433]"
            >
              <Play className="h-3.5 w-3.5" /> Resume
            </button>
          )}
          <button
            onClick={onStep}
            className="inline-flex items-center gap-1.5 rounded border border-[#2a3648] bg-[#151c27] px-2.5 py-1.5 text-xs text-slate-200 hover:bg-[#1b2433]"
          >
            <StepForward className="h-3.5 w-3.5" /> Step
          </button>
          <button
            onClick={onReset}
            className="inline-flex items-center gap-1.5 rounded border border-[#2a3648] bg-[#151c27] px-2.5 py-1.5 text-xs text-slate-200 hover:bg-[#1b2433]"
          >
            <RotateCcw className="h-3.5 w-3.5" /> Reset
          </button>

          <div className="ml-auto flex items-center gap-2">
            <span className="mayb-label">Model:</span>
            <select
              value={health?.active_model ?? "st_transformer"}
              onChange={(e) => onModelChange(e.target.value)}
              className="rounded border border-[#253041] bg-[#0c1017] px-2 py-1 font-mono text-[11px] text-sky-300"
            >
              {models.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-3 border-t border-[#1d2532] pt-2.5 sm:grid-cols-3">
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
                onThresholdsChange(confidenceThreshold, uncertaintyThreshold, parseInt(e.target.value, 10))
              }
              className="w-full accent-emerald-500"
            />
          </div>
        </div>
      </div>
    </div>
  );
};
