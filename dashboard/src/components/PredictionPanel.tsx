import React from "react";
import { Activity, AlertTriangle, BrainCircuit } from "lucide-react";
import { TelemetryFrame } from "@/types/mayb";

interface PredictionPanelProps {
  frame: TelemetryFrame | null;
  history: TelemetryFrame[];
}

export const PredictionPanel: React.FC<PredictionPanelProps> = ({ frame, history }) => {
  const pred = frame?.prediction;
  const gt = frame?.ground_truth;

  // Sparkline points for last 60 ticks (confidence vs uncertainty)
  const recent = history.slice(-60);
  const w = 300;
  const h = 58;
  const buildPath = (extractor: (f: TelemetryFrame) => number) => {
    if (recent.length < 2) return "";
    return recent
      .map((f, idx) => {
        const x = (idx / Math.max(recent.length - 1, 1)) * w;
        const y = h - Math.max(0, Math.min(1, extractor(f))) * (h - 8) - 4;
        return `${idx === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");
  };

  return (
    <div className="mayb-panel flex flex-col">
      <div className="mayb-panel-header">
        <div className="flex items-center gap-2">
          <BrainCircuit className="h-4 w-4 text-violet-400" />
          <span className="text-xs font-semibold tracking-wide text-slate-200">
            TEMPORAL INTENTION PREDICTION
          </span>
        </div>
        <span className="rounded border border-sky-500/30 bg-sky-500/10 px-2 py-0.5 font-mono text-[10px] text-sky-300">
          LIVE INFERENCE · {pred?.model_name ?? "--"}
        </span>
      </div>

      <div className="space-y-3 p-3.5 text-xs">
        <div className="grid grid-cols-3 gap-2">
          <div className="col-span-2 rounded border border-[#1d2532] bg-[#0c1017] p-2.5">
            <div className="mayb-label">Predicted Next Action & Target</div>
            <div className="mt-1 flex flex-wrap items-baseline gap-2">
              <span className="font-mono text-sm font-semibold text-sky-300">
                {pred?.predicted_action ?? "--"}
              </span>
              <span className="text-slate-500">→</span>
              <span className="rounded bg-violet-500/15 px-1.5 py-0.5 font-mono text-xs text-violet-300">
                {pred?.target_object ?? "--"}
              </span>
            </div>
            <div className="mt-1.5 flex items-center gap-3 text-[11px] text-slate-400 tabular-nums">
              <span>Lead Horizon: {pred ? `${pred.prediction_horizon_seconds.toFixed(2)}s` : "--"}</span>
              <span>Latency: {pred ? `${pred.inference_latency_ms.toFixed(1)}ms` : "--"}</span>
            </div>
          </div>

          <div className="rounded border border-[#1d2532] bg-[#0c1017] p-2.5">
            <div className="mayb-label">Uncertainty</div>
            <div
              className={`mt-1 font-mono text-lg font-bold tabular-nums ${
                (pred?.uncertainty ?? 0) > 0.52 ? "text-amber-400" : "text-emerald-400"
              }`}
            >
              {pred ? `${(pred.uncertainty * 100).toFixed(1)}%` : "--"}
            </div>
            <div className="mt-0.5 text-[10px] text-slate-400 tabular-nums">
              OOD: {pred ? pred.ood_score.toFixed(2) : "--"}
            </div>
          </div>
        </div>

        {pred?.is_ambiguous && (
          <div className="flex items-center gap-2 rounded border border-amber-500/40 bg-amber-500/10 px-2.5 py-1.5 text-[11px] text-amber-300">
            <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
            <span>High predictive ambiguity / OOD shift flagged — robot movement inhibited.</span>
          </div>
        )}

        <div>
          <div className="mayb-label mb-1.5">Top-K Action Probabilities</div>
          <div className="space-y-1.5">
            {(pred?.top_k_actions ?? []).map((item) => (
              <div key={item.action} className="flex items-center gap-2">
                <span className="w-40 truncate font-mono text-[11px] text-slate-300">{item.action}</span>
                <div className="h-2 flex-1 overflow-hidden rounded bg-[#18202c]">
                  <div
                    className="h-full rounded bg-gradient-to-r from-sky-500 to-violet-500 transition-all"
                    style={{ width: `${Math.round(item.probability * 100)}%` }}
                  />
                </div>
                <span className="w-11 text-right font-mono text-[11px] text-slate-200 tabular-nums">
                  {(item.probability * 100).toFixed(1)}%
                </span>
              </div>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-3 gap-2 rounded border border-[#1d2532] bg-[#0c1017] p-2 text-[11px] tabular-nums">
          <div>
            <span className="text-slate-400">Confidence: </span>
            <strong className="font-mono text-sky-300">{pred ? `${(pred.confidence * 100).toFixed(1)}%` : "--"}</strong>
          </div>
          <div>
            <span className="text-slate-400">Epistemic: </span>
            <strong className="font-mono text-violet-300">
              {pred ? pred.epistemic_uncertainty.toFixed(3) : "--"}
            </strong>
          </div>
          <div>
            <span className="text-slate-400">Aleatoric: </span>
            <strong className="font-mono text-amber-300">
              {pred ? pred.aleatoric_uncertainty.toFixed(3) : "--"}
            </strong>
          </div>
        </div>

        {/* Confidence vs Uncertainty Timeline */}
        <div>
          <div className="mb-1 flex items-center justify-between text-[10px] text-slate-400">
            <span className="flex items-center gap-1">
              <Activity className="h-3 w-3 text-sky-400" />
              Confidence (Sky) vs Uncertainty (Amber) History
            </span>
            <span>Last {recent.length} ticks</span>
          </div>
          <svg viewBox={`0 0 ${w} ${h}`} className="h-14 w-full rounded border border-[#1b2230] bg-[#090c11]">
            <line x1="0" y1={h / 2} x2={w} y2={h / 2} stroke="#1f2937" strokeDasharray="3 3" />
            <path d={buildPath((f) => f.prediction?.confidence ?? 0)} fill="none" stroke="#38bdf8" strokeWidth="1.75" />
            <path d={buildPath((f) => f.prediction?.uncertainty ?? 0)} fill="none" stroke="#f59e0b" strokeWidth="1.5" />
          </svg>
        </div>

        {/* Strictly Isolated Ground Truth Evaluation Channel */}
        <div className="rounded border border-dashed border-[#2b3749] bg-[#0d121a] p-2 text-[11px]">
          <div className="flex items-center justify-between">
            <span className="font-semibold uppercase tracking-wider text-slate-400">
              Ground Truth (Eval Only — Never Sent to Model)
            </span>
            <span className="font-mono text-slate-400 tabular-nums">
              Actor: {gt?.actor_id ?? "--"}
            </span>
          </div>
          <div className="mt-1 flex flex-wrap items-center gap-3 font-mono text-slate-300 tabular-nums">
            <span>Current: {gt?.current_action ?? "--"}</span>
            <span>Upcoming: {gt?.upcoming_action ?? "--"}</span>
            <span>Target: {gt?.upcoming_target ?? "--"}</span>
            <span>TTA: {gt ? `${gt.time_to_action_sec.toFixed(2)}s` : "--"}</span>
          </div>
        </div>
      </div>
    </div>
  );
};
