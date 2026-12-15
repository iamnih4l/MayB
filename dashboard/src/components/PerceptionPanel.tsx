import React from "react";
import { Eye, Hand, Video, VideoOff } from "lucide-react";
import { TelemetryFrame } from "@/types/aura";

interface PerceptionPanelProps {
  frame: TelemetryFrame | null;
  webcamActive: boolean;
  onToggleWebcam: (enabled: boolean) => void;
}

export const PerceptionPanel: React.FC<PerceptionPanelProps> = ({
  frame,
  webcamActive,
  onToggleWebcam,
}) => {
  const human = frame?.human;
  const rwVel = human?.joint_velocities?.right_wrist ?? [0, 0, 0];
  const rwSpeed = Math.hypot(rwVel[0], rwVel[1], rwVel[2]);
  const lwVel = human?.joint_velocities?.left_wrist ?? [0, 0, 0];
  const lwSpeed = Math.hypot(lwVel[0], lwVel[1], lwVel[2]);

  return (
    <div className="aura-panel flex flex-col">
      <div className="aura-panel-header">
        <div className="flex items-center gap-2">
          <Eye className="h-4 w-4 text-sky-400" />
          <span className="text-xs font-semibold tracking-wide text-slate-200">
            HUMAN PERCEPTION & KINEMATICS
          </span>
        </div>
        <button
          onClick={() => onToggleWebcam(!webcamActive)}
          className={`inline-flex items-center gap-1.5 rounded border px-2 py-0.5 text-[11px] font-medium transition ${
            webcamActive
              ? "border-sky-500/50 bg-sky-500/15 text-sky-300"
              : "border-[#283242] bg-[#141a24] text-slate-300 hover:border-slate-500"
          }`}
          title="Optional local-only MediaPipe webcam stream (no footage stored)"
        >
          {webcamActive ? <Video className="h-3 w-3" /> : <VideoOff className="h-3 w-3" />}
          {webcamActive ? "Webcam Active" : "Sim Perception"}
        </button>
      </div>

      <div className="space-y-3 p-3.5 text-xs">
        <div className="grid grid-cols-3 gap-2">
          <div className="rounded border border-[#1d2532] bg-[#0c1017] p-2">
            <div className="aura-label">Track Confidence</div>
            <div className="mt-1 font-mono text-base font-semibold text-emerald-400 tabular-nums">
              {human ? `${(human.tracking_confidence * 100).toFixed(1)}%` : "--"}
            </div>
          </div>
          <div className="rounded border border-[#1d2532] bg-[#0c1017] p-2">
            <div className="aura-label">R-Wrist Speed</div>
            <div className="mt-1 font-mono text-base font-semibold text-slate-100 tabular-nums">
              {rwSpeed.toFixed(2)} m/s
            </div>
          </div>
          <div className="rounded border border-[#1d2532] bg-[#0c1017] p-2">
            <div className="aura-label">L-Wrist Speed</div>
            <div className="mt-1 font-mono text-base font-semibold text-slate-100 tabular-nums">
              {lwSpeed.toFixed(2)} m/s
            </div>
          </div>
        </div>

        <div>
          <div className="mb-1.5 flex items-center justify-between">
            <span className="aura-label">Object Proximity (Hands to Scene Targets)</span>
            <span className="text-[11px] text-slate-400">
              Source: <strong className="text-slate-200">{human?.source ?? "simulation"}</strong>
            </span>
          </div>
          <div className="space-y-1.5">
            {Object.entries(human?.object_distances ?? {}).map(([obj, dist]) => {
              const pct = Math.max(5, Math.min(100, (1.0 - dist / 1.1) * 100));
              return (
                <div key={obj} className="flex items-center gap-2">
                  <span className="w-32 truncate font-mono text-[11px] text-slate-300">{obj}</span>
                  <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-[#1a212e]">
                    <div
                      className={`h-full rounded-full transition-all ${
                        dist < 0.25 ? "bg-amber-400" : "bg-sky-500/80"
                      }`}
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                  <span className="w-12 text-right font-mono text-[11px] text-slate-400 tabular-nums">
                    {dist.toFixed(2)}m
                  </span>
                </div>
              );
            })}
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#1d2532] pt-2">
          <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
            <Hand className="h-3.5 w-3.5 text-amber-400" />
            <span>Active Interactions:</span>
            {human && human.object_interactions.length > 0 ? (
              human.object_interactions.map((inter, i) => (
                <span
                  key={i}
                  className="rounded border border-amber-500/30 bg-amber-500/10 px-1.5 py-0.5 font-mono text-[10px] text-amber-300"
                >
                  {inter.type}:{inter.object}
                </span>
              ))
            ) : (
              <span className="text-slate-500">none</span>
            )}
          </div>
          {human && human.occluded_joints.length > 0 && (
            <span className="rounded border border-rose-500/30 bg-rose-500/10 px-1.5 py-0.5 font-mono text-[10px] text-rose-300">
              Occluded: {human.occluded_joints.join(", ")}
            </span>
          )}
        </div>
      </div>
    </div>
  );
};
