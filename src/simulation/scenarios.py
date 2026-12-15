"""Procedural collaborative scenario engine with strict ground-truth isolation.

Generates realistic, variable human upper-body trajectories across the 5 required
demonstration scenarios as well as procedural randomized training/validation/test
episodes across disjoint actors and layouts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.common.schemas import ActionLabel, GroundTruthRecord, ObjectTarget
from src.simulation.human_avatar import ActorProfile, DEFAULT_ACTORS, HumanAvatarModel, minimum_jerk_blend


@dataclass
class ActionSegment:
    duration_sec: float
    current_action: ActionLabel
    upcoming_action: ActionLabel
    upcoming_target: ObjectTarget
    right_target: np.ndarray
    left_target: np.ndarray
    gaze_target: np.ndarray
    hand_holding: str | None = None
    place_target_on_platform: str | None = None
    is_ambiguous: bool = False
    curvilinear_arc: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    oscillation_amp: float = 0.0
    pause_fraction: float = 0.0
    occlusion_prob: float = 0.0


@dataclass
class ScenarioDefinition:
    scenario_id: str
    title: str
    description: str
    total_duration_sec: float
    segments: list[ActionSegment]


def _default_object_positions(jitter_rng: np.random.Generator | None = None, scale: float = 0.0) -> dict[str, np.ndarray]:
    base = {
        "screwdriver": np.array([0.42, -0.24, 0.45], dtype=np.float64),
        "red_component": np.array([0.34, 0.24, 0.455], dtype=np.float64),
        "blue_component": np.array([0.38, 0.32, 0.455], dtype=np.float64),
        "tool_container": np.array([0.36, -0.34, 0.46], dtype=np.float64),
        "assembly_platform": np.array([0.74, 0.0, 0.45], dtype=np.float64),
        "handover_zone": np.array([0.48, 0.0, 0.56], dtype=np.float64),
    }
    if jitter_rng is not None and scale > 0.0:
        for name in ("screwdriver", "red_component", "blue_component", "tool_container"):
            dx, dy = jitter_rng.uniform(-scale, scale, size=2)
            base[name] = base[name] + np.array([dx, dy, 0.0], dtype=np.float64)
    return base


SCENARIO_CATALOG: dict[str, dict[str, str]] = {
    "scenario_01_anticipatory_handover": {
        "title": "Scenario 01 — Anticipatory Object Handover",
        "description": "Human reaches and signals for a component; AURA predicts the target and proactively delivers it to the handover zone.",
    },
    "scenario_02_collaborative_assembly": {
        "title": "Scenario 02 — Collaborative Multi-Stage Assembly",
        "description": "Human performs multi-stage assembly while AURA anticipates upcoming blue component and screwdriver needs.",
    },
    "scenario_03_ambiguous_intention": {
        "title": "Scenario 03 — Ambiguous Intention",
        "description": "Human exhibits low-commitment hesitant motion between competing objects; robot withholds premature movement.",
    },
    "scenario_04_intention_reversal": {
        "title": "Scenario 04 — Intention Reversal",
        "description": "Human initiates reach toward red component then reverses mid-trajectory toward blue component; robot replans dynamically.",
    },
    "scenario_05_unfamiliar_movement": {
        "title": "Scenario 05 — Unfamiliar / OOD Movement",
        "description": "Out-of-distribution curved trajectories, speed spikes, pauses, and partial joint occlusion elevate uncertainty.",
    },
}


class HumanScenarioEngine:
    """Executes continuous biomechanical human motion with non-leaking ground truth."""

    def __init__(
        self,
        actor: ActorProfile | None = None,
        seed: int = 42,
    ) -> None:
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.actor = actor or DEFAULT_ACTORS["actor_00"]
        self.avatar = HumanAvatarModel(actor=self.actor, rng=np.random.default_rng(seed + 1))
        self.scenario_id = "scenario_01_anticipatory_handover"
        self.definition: ScenarioDefinition | None = None
        self.elapsed_sec = 0.0
        self.frame_index = 0
        self._segment_idx = 0
        self._segment_start_t = 0.0
        self._start_right = self.avatar.rest_right_wrist.copy()
        self._start_left = self.avatar.rest_left_wrist.copy()
        self._start_gaze = np.array([0.74, 0.0, 0.45], dtype=np.float64)
        self._ground_truth_state: GroundTruthRecord | None = None
        self._last_object_positions = _default_object_positions()

    def build_scenario(
        self,
        scenario_id: str,
        object_positions: dict[str, np.ndarray] | None = None,
        variation_seed: int | None = None,
    ) -> ScenarioDefinition:
        rng = np.random.default_rng(variation_seed if variation_seed is not None else self.seed)
        objs = object_positions or _default_object_positions(rng, scale=0.025)
        self._last_object_positions = {k: v.copy() for k, v in objs.items()}
        rest_r = self.avatar.rest_right_wrist.copy()
        rest_l = self.avatar.rest_left_wrist.copy()
        plat = objs["assembly_platform"] + np.array([0.0, 0.0, 0.14], dtype=np.float64)
        handover = objs["handover_zone"]
        spd = 1.0 / max(self.actor.speed_scale, 0.6)

        if scenario_id == "scenario_01_anticipatory_handover":
            target_key = str(rng.choice(["blue_component", "red_component", "screwdriver"]))
            target_enum = ObjectTarget(target_key)
            target_pt = np.array([0.71, objs[target_key][1] * 0.60, 0.60], dtype=np.float64)
            segments = [
                ActionSegment(
                    duration_sec=1.4 * spd,
                    current_action=ActionLabel.CONTINUE_ASSEMBLY,
                    upcoming_action=ActionLabel.REACH_FOR_OBJECT,
                    upcoming_target=target_enum,
                    right_target=plat + np.array([0.08, 0.05, 0.03]),
                    left_target=plat + np.array([0.08, -0.08, 0.02]),
                    gaze_target=objs[target_key],
                ),
                ActionSegment(
                    duration_sec=2.4 * spd,
                    current_action=ActionLabel.REACH_FOR_OBJECT,
                    upcoming_action=ActionLabel.REQUEST_ASSISTANCE,
                    upcoming_target=target_enum,
                    right_target=target_pt,
                    left_target=plat + np.array([0.04, -0.10, 0.01]),
                    gaze_target=objs[target_key],
                ),
                ActionSegment(
                    duration_sec=2.8 * spd,
                    current_action=ActionLabel.REQUEST_ASSISTANCE,
                    upcoming_action=ActionLabel.HAND_OVER_OBJECT,
                    upcoming_target=target_enum,
                    right_target=handover + np.array([0.28, 0.04, 0.03]),
                    left_target=rest_l,
                    gaze_target=handover,
                ),
                ActionSegment(
                    duration_sec=2.2 * spd,
                    current_action=ActionLabel.HAND_OVER_OBJECT,
                    upcoming_action=ActionLabel.PLACE_OBJECT,
                    upcoming_target=ObjectTarget.ASSEMBLY_PLATFORM,
                    right_target=handover + np.array([0.26, 0.0, 0.02]),
                    left_target=rest_l,
                    gaze_target=handover,
                    hand_holding=target_key,
                ),
                ActionSegment(
                    duration_sec=2.2 * spd,
                    current_action=ActionLabel.PLACE_OBJECT,
                    upcoming_action=ActionLabel.CONTINUE_ASSEMBLY,
                    upcoming_target=ObjectTarget.ASSEMBLY_PLATFORM,
                    right_target=plat,
                    left_target=plat + np.array([0.0, -0.07, 0.0]),
                    gaze_target=plat,
                    place_target_on_platform=target_key,
                ),
            ]
        elif scenario_id == "scenario_02_collaborative_assembly":
            segments = [
                ActionSegment(
                    duration_sec=1.6 * spd,
                    current_action=ActionLabel.CONTINUE_ASSEMBLY,
                    upcoming_action=ActionLabel.REQUEST_ASSISTANCE,
                    upcoming_target=ObjectTarget.BLUE_COMPONENT,
                    right_target=plat + np.array([0.0, 0.04, 0.02]),
                    left_target=plat + np.array([0.0, -0.06, 0.02]),
                    gaze_target=objs["blue_component"],
                    place_target_on_platform="red_component",
                ),
                ActionSegment(
                    duration_sec=3.0 * spd,
                    current_action=ActionLabel.REQUEST_ASSISTANCE,
                    upcoming_action=ActionLabel.HAND_OVER_OBJECT,
                    upcoming_target=ObjectTarget.BLUE_COMPONENT,
                    right_target=np.array([0.66, 0.24, 0.59], dtype=np.float64),
                    left_target=plat + np.array([0.04, -0.08, 0.0]),
                    gaze_target=objs["blue_component"],
                ),
                ActionSegment(
                    duration_sec=3.0 * spd,
                    current_action=ActionLabel.HAND_OVER_OBJECT,
                    upcoming_action=ActionLabel.PLACE_OBJECT,
                    upcoming_target=ObjectTarget.BLUE_COMPONENT,
                    right_target=handover + np.array([0.26, 0.02, 0.01]),
                    left_target=rest_l,
                    gaze_target=handover,
                    hand_holding="blue_component",
                ),
                ActionSegment(
                    duration_sec=2.2 * spd,
                    current_action=ActionLabel.PLACE_OBJECT,
                    upcoming_action=ActionLabel.REACH_FOR_OBJECT,
                    upcoming_target=ObjectTarget.SCREWDRIVER,
                    right_target=plat,
                    left_target=plat + np.array([0.0, -0.07, 0.0]),
                    gaze_target=objs["screwdriver"],
                    place_target_on_platform="blue_component",
                ),
                ActionSegment(
                    duration_sec=2.6 * spd,
                    current_action=ActionLabel.REACH_FOR_OBJECT,
                    upcoming_action=ActionLabel.HAND_OVER_OBJECT,
                    upcoming_target=ObjectTarget.SCREWDRIVER,
                    right_target=np.array([0.66, -0.20, 0.59], dtype=np.float64),
                    left_target=plat + np.array([0.02, -0.08, 0.0]),
                    gaze_target=objs["screwdriver"],
                ),
                ActionSegment(
                    duration_sec=2.2 * spd,
                    current_action=ActionLabel.CONTINUE_ASSEMBLY,
                    upcoming_action=ActionLabel.WITHDRAW_AWAY,
                    upcoming_target=ObjectTarget.NONE,
                    right_target=plat + np.array([0.0, 0.02, 0.04]),
                    left_target=plat + np.array([0.0, -0.05, 0.02]),
                    gaze_target=plat,
                ),
            ]
        elif scenario_id == "scenario_03_ambiguous_intention":
            midpoint = 0.5 * (objs["red_component"] + objs["screwdriver"]) + np.array([0.26, 0.0, 0.20])
            segments = [
                ActionSegment(
                    duration_sec=2.4 * spd,
                    current_action=ActionLabel.AMBIGUOUS_OR_UNKNOWN,
                    upcoming_action=ActionLabel.AMBIGUOUS_OR_UNKNOWN,
                    upcoming_target=ObjectTarget.NONE,
                    right_target=midpoint,
                    left_target=rest_l + np.array([-0.04, 0.0, 0.04]),
                    gaze_target=np.array([0.45, 0.0, 0.48]),
                    is_ambiguous=True,
                    oscillation_amp=0.065,
                    pause_fraction=0.42,
                ),
                ActionSegment(
                    duration_sec=2.8 * spd,
                    current_action=ActionLabel.AMBIGUOUS_OR_UNKNOWN,
                    upcoming_action=ActionLabel.AMBIGUOUS_OR_UNKNOWN,
                    upcoming_target=ObjectTarget.NONE,
                    right_target=midpoint + np.array([0.02, -0.01, 0.02]),
                    left_target=rest_l + np.array([-0.03, 0.01, 0.03]),
                    gaze_target=np.array([0.46, 0.0, 0.48]),
                    is_ambiguous=True,
                    oscillation_amp=0.070,
                    pause_fraction=0.45,
                ),
                ActionSegment(
                    duration_sec=2.2 * spd,
                    current_action=ActionLabel.WITHDRAW_AWAY,
                    upcoming_action=ActionLabel.WITHDRAW_AWAY,
                    upcoming_target=ObjectTarget.NONE,
                    right_target=rest_r,
                    left_target=rest_l,
                    gaze_target=plat,
                    is_ambiguous=False,
                ),
            ]
        elif scenario_id == "scenario_04_intention_reversal":
            red_approach = np.array([0.68, 0.16, 0.59], dtype=np.float64)
            screw_approach = np.array([0.68, -0.18, 0.59], dtype=np.float64)
            segments = [
                ActionSegment(
                    duration_sec=1.2 * spd,
                    current_action=ActionLabel.REACH_FOR_OBJECT,
                    upcoming_action=ActionLabel.REACH_FOR_OBJECT,
                    upcoming_target=ObjectTarget.RED_COMPONENT,
                    right_target=red_approach,
                    left_target=rest_l,
                    gaze_target=objs["red_component"],
                ),
                ActionSegment(
                    duration_sec=0.8 * spd,
                    current_action=ActionLabel.REQUEST_ASSISTANCE,
                    upcoming_action=ActionLabel.CHANGE_TARGET_OBJECT,
                    upcoming_target=ObjectTarget.SCREWDRIVER,
                    right_target=red_approach + np.array([-0.02, 0.0, 0.01]),
                    left_target=rest_l,
                    gaze_target=objs["red_component"],
                ),
                ActionSegment(
                    duration_sec=2.0 * spd,
                    current_action=ActionLabel.CHANGE_TARGET_OBJECT,
                    upcoming_action=ActionLabel.REACH_FOR_OBJECT,
                    upcoming_target=ObjectTarget.SCREWDRIVER,
                    right_target=screw_approach,
                    left_target=rest_l,
                    gaze_target=objs["screwdriver"],
                    curvilinear_arc=np.array([0.08, -0.08, 0.09]),
                ),
                ActionSegment(
                    duration_sec=2.6 * spd,
                    current_action=ActionLabel.REQUEST_ASSISTANCE,
                    upcoming_action=ActionLabel.HAND_OVER_OBJECT,
                    upcoming_target=ObjectTarget.SCREWDRIVER,
                    right_target=handover + np.array([0.26, -0.02, 0.02]),
                    left_target=rest_l,
                    gaze_target=handover,
                ),
                ActionSegment(
                    duration_sec=2.0 * spd,
                    current_action=ActionLabel.PLACE_OBJECT,
                    upcoming_action=ActionLabel.CONTINUE_ASSEMBLY,
                    upcoming_target=ObjectTarget.ASSEMBLY_PLATFORM,
                    right_target=plat,
                    left_target=plat + np.array([0.0, -0.06, 0.0]),
                    gaze_target=plat,
                    place_target_on_platform="screwdriver",
                ),
            ]
        elif scenario_id == "scenario_05_unfamiliar_movement":
            segments = [
                ActionSegment(
                    duration_sec=2.4 * spd,
                    current_action=ActionLabel.AMBIGUOUS_OR_UNKNOWN,
                    upcoming_action=ActionLabel.AMBIGUOUS_OR_UNKNOWN,
                    upcoming_target=ObjectTarget.NONE,
                    right_target=np.array([0.82, 0.44, 1.04]),
                    left_target=np.array([0.78, -0.44, 1.02]),
                    gaze_target=np.array([0.85, 0.45, 1.10]),
                    is_ambiguous=True,
                    curvilinear_arc=np.array([-0.14, 0.22, 0.26]),
                    oscillation_amp=0.075,
                    occlusion_prob=0.65,
                ),
                ActionSegment(
                    duration_sec=2.4 * spd,
                    current_action=ActionLabel.AMBIGUOUS_OR_UNKNOWN,
                    upcoming_action=ActionLabel.WITHDRAW_AWAY,
                    upcoming_target=ObjectTarget.NONE,
                    right_target=np.array([0.76, -0.42, 0.98]),
                    left_target=np.array([0.80, 0.38, 0.96]),
                    gaze_target=np.array([0.85, -0.42, 1.05]),
                    is_ambiguous=True,
                    curvilinear_arc=np.array([0.12, -0.22, 0.22]),
                    pause_fraction=0.35,
                    occlusion_prob=0.65,
                ),
                ActionSegment(
                    duration_sec=2.2 * spd,
                    current_action=ActionLabel.WITHDRAW_AWAY,
                    upcoming_action=ActionLabel.WITHDRAW_AWAY,
                    upcoming_target=ObjectTarget.NONE,
                    right_target=rest_r,
                    left_target=rest_l,
                    gaze_target=plat,
                    is_ambiguous=True,
                    occlusion_prob=0.40,
                ),
            ]
        else:
            raise ValueError(f"Unknown scenario_id: {scenario_id}")

        total_dur = sum(seg.duration_sec for seg in segments)
        return ScenarioDefinition(
            scenario_id=scenario_id,
            title=SCENARIO_CATALOG.get(scenario_id, {}).get("title", scenario_id),
            description=SCENARIO_CATALOG.get(scenario_id, {}).get("description", ""),
            total_duration_sec=total_dur,
            segments=segments,
        )

    def reset(
        self,
        scenario_id: str = "scenario_01_anticipatory_handover",
        actor: ActorProfile | None = None,
        object_positions: dict[str, np.ndarray] | None = None,
        seed: int | None = None,
    ) -> ScenarioDefinition:
        if seed is not None:
            self.seed = seed
            self.rng = np.random.default_rng(seed)
        if actor is not None:
            self.actor = actor
        self.avatar.reset(actor=self.actor, seed=self.seed + 1)
        self.scenario_id = scenario_id
        self.definition = self.build_scenario(scenario_id, object_positions=object_positions, variation_seed=self.seed)
        self.elapsed_sec = 0.0
        self.frame_index = 0
        self._segment_idx = 0
        self._segment_start_t = 0.0
        self._start_right = self.avatar.rest_right_wrist.copy()
        self._start_left = self.avatar.rest_left_wrist.copy()
        self._start_gaze = np.array([0.74, 0.0, 0.45], dtype=np.float64)
        self._ground_truth_state = None
        return self.definition

    @property
    def is_completed(self) -> bool:
        if self.definition is None:
            return True
        return self.elapsed_sec >= self.definition.total_duration_sec

    def get_ground_truth(self) -> GroundTruthRecord | None:
        """Exposed strictly to evaluation and analytics subsystems."""
        return self._ground_truth_state

    def step(self, dt: float = 0.05) -> dict[str, Any]:
        """Advance human trajectory by dt seconds; returns observable pose dict ONLY (no GT)."""
        if self.definition is None:
            self.reset(self.scenario_id)
        assert self.definition is not None

        segs = self.definition.segments
        seg = segs[min(self._segment_idx, len(segs) - 1)]
        seg_elapsed = self.elapsed_sec - self._segment_start_t

        while self._segment_idx < len(segs) - 1 and seg_elapsed >= seg.duration_sec:
            self._start_right = seg.right_target.copy()
            self._start_left = seg.left_target.copy()
            self._start_gaze = seg.gaze_target.copy()
            self._segment_start_t += seg.duration_sec
            self._segment_idx += 1
            seg = segs[self._segment_idx]
            seg_elapsed = self.elapsed_sec - self._segment_start_t

        raw_u = float(np.clip(seg_elapsed / max(seg.duration_sec, 1e-4), 0.0, 1.0))
        if seg.pause_fraction > 0.0:
            if 0.35 <= raw_u <= 0.35 + seg.pause_fraction:
                eff_u = 0.35
            elif raw_u > 0.35 + seg.pause_fraction:
                eff_u = 0.35 + (raw_u - (0.35 + seg.pause_fraction)) / max(1.0 - seg.pause_fraction, 1e-4) * 0.65
            else:
                eff_u = raw_u
        else:
            eff_u = raw_u

        s = minimum_jerk_blend(eff_u)
        arc_offset = np.sin(np.pi * np.clip(eff_u, 0.0, 1.0)) * seg.curvilinear_arc
        osc = np.zeros(3, dtype=np.float64)
        if seg.oscillation_amp > 0.0:
            osc = np.array(
                [
                    0.5 * seg.oscillation_amp * np.sin(2.0 * np.pi * 1.4 * self.elapsed_sec),
                    seg.oscillation_amp * np.sin(2.0 * np.pi * 1.1 * self.elapsed_sec),
                    0.35 * seg.oscillation_amp * np.cos(2.0 * np.pi * 1.7 * self.elapsed_sec),
                ],
                dtype=np.float64,
            )

        right_des = (1.0 - s) * self._start_right + s * seg.right_target + arc_offset + osc
        left_des = (1.0 - s) * self._start_left + s * seg.left_target
        gaze_des = (1.0 - s) * self._start_gaze + s * seg.gaze_target

        occluded: list[str] = []
        if seg.occlusion_prob > 0.0 and self.rng.random() < seg.occlusion_prob:
            occluded.append("right_wrist")
        if seg.occlusion_prob > 0.25 and self.rng.random() < seg.occlusion_prob * 0.6:
            occluded.append("right_elbow")

        pose_obs = self.avatar.compute_pose(
            right_wrist_desired=right_des,
            left_wrist_desired=left_des,
            gaze_target=gaze_des,
            dt=dt,
            add_noise=True,
            occluded_joints=occluded,
        )

        # Compute remaining time to upcoming action onset (ground truth only!)
        remaining = max(0.05, seg.duration_sec - seg_elapsed)
        self._ground_truth_state = GroundTruthRecord(
            timestamp=round(self.elapsed_sec, 4),
            scenario_id=self.scenario_id,
            actor_id=self.actor.actor_id,
            current_action=seg.current_action,
            upcoming_action=seg.upcoming_action,
            upcoming_target=seg.upcoming_target,
            time_to_action_sec=round(remaining, 3),
            is_ambiguous_phase=seg.is_ambiguous,
        )

        self.elapsed_sec += dt
        self.frame_index += 1
        return {
            "timestamp": round(self.elapsed_sec - dt, 4),
            "frame_index": self.frame_index - 1,
            "person_id": self.actor.actor_id,
            **pose_obs,
        }
