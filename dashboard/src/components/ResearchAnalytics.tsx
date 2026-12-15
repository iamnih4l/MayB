import React, { useState } from "react";
import { BarChart3, FlaskConical, RefreshCw } from "lucide-react";

interface ResearchAnalyticsProps {
  results: {
    evaluation?: any;
    training?: any;
    scenarios?: any;
  } | null;
  onRunBenchmark: () => Promise<void>;
}

export const ResearchAnalytics: React.FC<ResearchAnalyticsProps> = ({
  results,
  onRunBenchmark,
}) => {
  const [running, setRunning] = useState(false);

  const evalData = results?.evaluation;
  const scenData = results?.scenarios;
  const combinedModels = {
    ...(evalData?.baselines ?? {}),
    ...(evalData?.models ?? {}),
  };
  const ablations = evalData?.ablations ?? {};
  const stModel = evalData?.models?.st_transformer ?? Object.values(evalData?.models ?? {})[0];

  const handleBenchmark = async () => {
    setRunning(true);
    try {
      await onRunBenchmark();
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="space-y-4">
      <div className="mayb-panel">
        <div className="mayb-panel-header">
          <div className="flex items-center gap-2">
            <BarChart3 className="h-4 w-4 text-sky-400" />
            <span className="text-xs font-semibold tracking-wide text-slate-200">
              OFFLINE BENCHMARKS & BASELINE COMPARISON (HELD-OUT TEST ACTORS)
            </span>
          </div>
          <span className="font-mono text-[11px] text-slate-400">
            Test Samples: {evalData?.test_samples ?? "--"}
          </span>
        </div>

        <div className="overflow-x-auto p-3.5">
          {Object.keys(combinedModels).length === 0 ? (
            <div className="text-xs text-slate-400">
              No evaluation report found yet. Run <code>scripts/evaluate_research.py</code> to populate real experimental benchmarks.
            </div>
          ) : (
            <table className="w-full text-left font-mono text-xs tabular-nums">
              <thead>
                <tr className="border-b border-[#1f2937] text-[11px] text-slate-400">
                  <th className="py-2 pr-3">Model / Baseline</th>
                  <th className="py-2 pr-3">Top-1 Acc</th>
                  <th className="py-2 pr-3">Top-5 Acc</th>
                  <th className="py-2 pr-3">Macro F1</th>
                  <th className="py-2 pr-3">Target Acc</th>
                  <th className="py-2 pr-3">Brier</th>
                  <th className="py-2 pr-3">ECE</th>
                  <th className="py-2 pr-3">TTA MAE</th>
                  <th className="py-2">False Ant/min</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#18202c]">
                {Object.entries(combinedModels).map(([name, m]: [string, any]) => (
                  <tr key={name} className="hover:bg-[#151c27]/60">
                    <td className="py-2 pr-3 font-semibold text-sky-300">{name}</td>
                    <td className="py-2 pr-3">{(m.top1_accuracy * 100).toFixed(1)}%</td>
                    <td className="py-2 pr-3">{(m.top5_accuracy * 100).toFixed(1)}%</td>
                    <td className="py-2 pr-3 text-emerald-400">{(m.macro_f1 * 100).toFixed(1)}%</td>
                    <td className="py-2 pr-3">{(m.target_object_accuracy * 100).toFixed(1)}%</td>
                    <td className="py-2 pr-3">{m.brier_score.toFixed(4)}</td>
                    <td className="py-2 pr-3">{m.ece.toFixed(4)}</td>
                    <td className="py-2 pr-3">{m.tta_mae_sec.toFixed(3)}s</td>
                    <td className="py-2">{m.false_anticipations_per_min.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {/* Ablation Studies */}
        <div className="mayb-panel">
          <div className="mayb-panel-header">
            <div className="flex items-center gap-2">
              <FlaskConical className="h-4 w-4 text-violet-400" />
              <span className="text-xs font-semibold tracking-wide text-slate-200">
                ABLATION EXPERIMENTS (FEATURE & TEMPORAL CONTEXT)
              </span>
            </div>
          </div>
          <div className="overflow-x-auto p-3.5">
            <table className="w-full text-left font-mono text-xs tabular-nums">
              <thead>
                <tr className="border-b border-[#1f2937] text-[11px] text-slate-400">
                  <th className="py-1.5 pr-3">Configuration</th>
                  <th className="py-1.5 pr-3">Top-1 Acc</th>
                  <th className="py-1.5 pr-3">Macro F1</th>
                  <th className="py-1.5">Target Acc</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#18202c]">
                {Object.entries(ablations).map(([name, m]: [string, any]) => (
                  <tr key={name}>
                    <td className="py-1.5 pr-3 text-slate-200">{name}</td>
                    <td className="py-1.5 pr-3">{(m.top1_accuracy * 100).toFixed(1)}%</td>
                    <td className="py-1.5 pr-3 text-violet-300">{(m.macro_f1 * 100).toFixed(1)}%</td>
                    <td className="py-1.5">{(m.target_object_accuracy * 100).toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Anticipation Lead Time Breakdown */}
        <div className="mayb-panel">
          <div className="mayb-panel-header">
            <span className="text-xs font-semibold tracking-wide text-slate-200">
              EARLY ANTICIPATION BY LEAD TIME HORIZON
            </span>
          </div>
          <div className="space-y-2.5 p-3.5 text-xs">
            {stModel?.horizon_breakdown ? (
              Object.entries(stModel.horizon_breakdown).map(([bin, vals]: [string, any]) => (
                <div key={bin} className="space-y-1">
                  <div className="flex justify-between font-mono text-[11px] tabular-nums">
                    <span className="text-slate-300">Horizon {bin} (n={vals.count})</span>
                    <span className="text-emerald-400">
                      Acc {(vals.top1_accuracy * 100).toFixed(1)}% · Target {(vals.target_accuracy * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="h-2 overflow-hidden rounded bg-[#18202c]">
                    <div
                      className="h-full rounded bg-sky-500"
                      style={{ width: `${Math.round(vals.top1_accuracy * 100)}%` }}
                    />
                  </div>
                </div>
              ))
            ) : (
              <div className="text-slate-400">Run evaluation script to compute horizon breakdown.</div>
            )}
          </div>
        </div>
      </div>

      {/* Closed-Loop 5-Scenario MuJoCo Benchmark */}
      <div className="mayb-panel">
        <div className="mayb-panel-header">
          <span className="text-xs font-semibold tracking-wide text-slate-200">
            CLOSED-LOOP MUJOCO 5-SCENARIO BENCHMARK
          </span>
          <button
            onClick={handleBenchmark}
            disabled={running}
            className="inline-flex items-center gap-1.5 rounded border border-[#2a3648] bg-[#151c27] px-2.5 py-1 text-[11px] text-slate-200 hover:bg-[#1e2736] disabled:opacity-50"
          >
            <RefreshCw className={`h-3 w-3 ${running ? "animate-spin" : ""}`} />
            {running ? "Running MuJoCo Suite..." : "Run 5-Scenario Benchmark"}
          </button>
        </div>
        <div className="overflow-x-auto p-3.5">
          {scenData?.scenarios ? (
            <table className="w-full text-left font-mono text-xs tabular-nums">
              <thead>
                <tr className="border-b border-[#1f2937] text-[11px] text-slate-400">
                  <th className="py-2 pr-3">Scenario</th>
                  <th className="py-2 pr-3">Success</th>
                  <th className="py-2 pr-3">Dispatches</th>
                  <th className="py-2 pr-3">Replans</th>
                  <th className="py-2 pr-3">False Ant.</th>
                  <th className="py-2 pr-3">Mean Unc.</th>
                  <th className="py-2 pr-3">Max OOD</th>
                  <th className="py-2 pr-3">Plan Lat.</th>
                  <th className="py-2">Safety Int.</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#18202c]">
                {scenData.scenarios.map((s: any) => (
                  <tr key={s.scenario_id}>
                    <td className="py-2 pr-3 text-slate-200">{s.scenario_id}</td>
                    <td className="py-2 pr-3">
                      <span
                        className={`rounded px-1.5 py-0.5 text-[10px] ${
                          s.task_success
                            ? "bg-emerald-500/15 text-emerald-400"
                            : "bg-rose-500/15 text-rose-400"
                        }`}
                      >
                        {s.task_success ? "PASS" : "FAIL"}
                      </span>
                    </td>
                    <td className="py-2 pr-3">{s.proactive_dispatches}</td>
                    <td className="py-2 pr-3">{s.replans}</td>
                    <td className="py-2 pr-3">{s.false_anticipations}</td>
                    <td className="py-2 pr-3">{s.mean_uncertainty.toFixed(3)}</td>
                    <td className="py-2 pr-3">{s.max_ood_score.toFixed(3)}</td>
                    <td className="py-2 pr-3">{s.prediction_to_motion_ms.toFixed(1)} ms</td>
                    <td className="py-2">{s.safety_interventions}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <div className="text-xs text-slate-400">
              Click "Run 5-Scenario Benchmark" or run <code>scripts/evaluate_research.py</code>.
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
