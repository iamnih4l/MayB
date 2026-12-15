import React from "react";
import { Cpu, ShieldAlert, ShieldCheck } from "lucide-react";
import { TelemetryFrame } from "@/types/mayb";

interface CollaborationSafetyPanelProps {
  frame: TelemetryFrame | null;
  stabilityTarget: number;
}

export const CollaborationSafetyPanel: React.FC<CollaborationSafetyPanelProps> = ({
  frame,
  stabilityTarget,
}) => {
  const dec = frame?.decision;
  const safety = dec?.safety_status;
  const qpos = frame?.scene?.robot_qpos ?? [];

  const decisionColor =
    dec?.decision === "abort"
      ? "text-rose-400"
      : dec?.decision === "replan"
        ? "text-amber-400"
        : dec?.decision === "retrieve_component" || dec?.decision === "prepare_handover"
          ? "text-emerald-400"
          : "text-sky-300";

  return (
    <div className="mayb-panel flex flex-col">
      <div className="mayb-panel-header">
        <div className="flex items-center gap-2">
          <Cpu className="h-4 w-4 text-emerald-400" />
          <span className="text-xs font-semibold tracking-wide text-slate-200">
            COLLABORATION ENGINE & SAFETY SUPERVISOR
          </span>
        </div>
        <span className="font-mono text-[11px] text-slate-400">
          State: <strong className="text-slate-100">{dec?.task_state ?? "idle"}</strong>
        </span>
      </div>

      <div className="space-y-3 p-3.5 text-xs">
        <div className="rounded border border-[#1d2532] bg-[#0c1017] p-2.5">
          <div className="flex items-center justify-between">
            <span className="mayb-label">Active Robot Decision</span>
            <span className="font-mono text-[11px] text-slate-400 tabular-nums">
              Stability {dec?.stability_count ?? 0}/{stabilityTarget}
            </span>
          </div>
          <div className={`mt-1 font-mono text-base font-bold uppercase ${decisionColor}`}>
            {dec?.decision ?? "observe"}
            {dec && dec.target_object !== "none" ? ` → ${dec.target_object}` : ""}
          </div>
          <p className="mt-1 text-[11px] leading-relaxed text-slate-300">
            {dec?.reason ?? "Awaiting live telemetry stream."}
          </p>
          <div className="mt-2 flex items-center justify-between border-t border-[#1b222e] pt-1.5 text-[11px] text-slate-400">
            <span>
              Planner: <strong className="font-mono text-slate-200">{dec?.planner_status ?? "idle"}</strong>
            </span>
            <span>
              Gate Threshold: <strong className="font-mono text-slate-200">{dec ? dec.threshold_used.toFixed(2) : "--"}</strong>
            </span>
          </div>
        </div>

        {/* Independent Safety Supervisor */}
        <div
          className={`rounded border p-2.5 ${
            safety && (!safety.is_safe || safety.estop_active)
              ? "border-rose-500/40 bg-rose-950/20"
              : "border-emerald-500/25 bg-emerald-950/10"
          }`}
        >
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-1.5 font-semibold">
              {safety && (!safety.is_safe || safety.estop_active) ? (
                <ShieldAlert className="h-4 w-4 text-rose-400" />
              ) : (
                <ShieldCheck className="h-4 w-4 text-emerald-400" />
              )}
              <span className="text-slate-100">Independent Safety Supervisor</span>
            </div>
            <span className="font-mono text-[11px] text-slate-300 tabular-nums">
              Speed Scale: {safety ? `${Math.round(safety.speed_scale * 100)}%` : "100%"}
            </span>
          </div>
          <div className="mt-1.5 grid grid-cols-2 gap-2 text-[11px] text-slate-300 tabular-nums">
            <div>Separation: {safety ? `${safety.human_separation_m.toFixed(3)} m` : "--"}</div>
            <div>Interventions: {frame?.metrics_snapshot?.safety_interventions ?? 0}</div>
          </div>
          {safety && safety.violations.length > 0 && (
            <div className="mt-1.5 font-mono text-[11px] text-rose-300">
              Violations: {safety.violations.join(", ")}
            </div>
          )}
        </div>

        {/* 7-DOF Joint State Telemetry */}
        <div>
          <div className="mayb-label mb-1">Franka Panda 7-DOF Joint Positions (rad)</div>
          <div className="grid grid-cols-7 gap-1 font-mono text-[10px] tabular-nums">
            {qpos.map((q, idx) => (
              <div key={idx} className="rounded border border-[#1d2532] bg-[#0c1017] px-1 py-1 text-center">
                <div className="text-slate-500">J{idx + 1}</div>
                <div className="text-slate-200">{q.toFixed(2)}</div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
