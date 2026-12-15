"""Procedural physics-grounded synthetic trajectory dataset generator.

Creates actor-disjoint and layout-perturbed training, validation, and test
splits without temporal leakage or memorization of demonstration scripts.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.common.schemas import (
    ACTION_LABELS,
    ActionLabel,
    OBJECT_TARGETS,
    ObjectState,
    ObjectTarget,
    Pose3D,
    SceneState,
)
from src.perception.features import FEATURE_DIM, TemporalWindowBuffer
from src.perception.tracker import PerceptionEngine
from src.simulation.human_avatar import ActorProfile, DEFAULT_ACTORS, HumanAvatarModel, minimum_jerk_blend
from src.simulation.scenarios import ActionSegment, _default_object_positions

ACTION_TO_IDX = {a: i for i, a in enumerate(ACTION_LABELS)}
TARGET_TO_IDX = {t: i for i, t in enumerate(OBJECT_TARGETS)}

TRAIN_ACTORS = [f"actor_{i:02d}" for i in range(0, 8)]
VAL_ACTORS = [f"actor_{i:02d}" for i in range(8, 10)]
TEST_ACTORS = [f"actor_{i:02d}" for i in range(10, 12)]


@dataclass
class ProceduralEpisode:
    episode_id: str
    actor_id: str
    split: str
    object_positions: dict[str, np.ndarray]
    segments: list[ActionSegment]


def _build_procedural_episode(
    episode_id: str,
    split: str,
    actor: ActorProfile,
    rng: np.random.Generator,
) -> ProceduralEpisode:
    objs = _default_object_positions(rng, scale=0.055)
    plat = objs["assembly_platform"] + np.array([0.0, 0.0, 0.14], dtype=np.float64)
    handover = objs["handover_zone"]
    container = objs["tool_container"] + np.array([0.12, 0.0, 0.14], dtype=np.float64)
    rest_r = np.array([actor.base_pelvis[0] - 0.18, actor.base_pelvis[1] + 0.20, 0.68], dtype=np.float64)
    rest_l = np.array([actor.base_pelvis[0] - 0.18, actor.base_pelvis[1] - 0.20, 0.68], dtype=np.float64)

    spd = 1.0 / max(actor.speed_scale, 0.65)
    template = str(rng.choice(["assist_handover", "assembly_cycle", "pick_place_tool", "reversal", "ambiguous"]))
    assist_choices = [ObjectTarget.RED_COMPONENT, ObjectTarget.BLUE_COMPONENT, ObjectTarget.SCREWDRIVER]
    primary_obj = assist_choices[int(rng.integers(0, len(assist_choices)))]
    secondary_obj = assist_choices[(assist_choices.index(primary_obj) + int(rng.integers(1, 3))) % 3]
    p_pos = objs[primary_obj.value]
    s_pos = objs[secondary_obj.value]

    occ_p = float(rng.uniform(0.0, 0.12)) if split != "train" else float(rng.uniform(0.0, 0.08))
    segments: list[ActionSegment] = []

    if template == "assist_handover":
        segments = [
            ActionSegment(
                duration_sec=rng.uniform(1.1, 1.8) * spd,
                current_action=ActionLabel.CONTINUE_ASSEMBLY,
                upcoming_action=ActionLabel.REACH_FOR_OBJECT,
                upcoming_target=primary_obj,
                right_target=plat + rng.uniform(-0.04, 0.04, 3),
                left_target=plat + np.array([0.0, -0.07, 0.0]),
                gaze_target=p_pos,
                occlusion_prob=occ_p,
            ),
            ActionSegment(
                duration_sec=rng.uniform(1.6, 2.5) * spd,
                current_action=ActionLabel.REACH_FOR_OBJECT,
                upcoming_action=ActionLabel.REQUEST_ASSISTANCE,
                upcoming_target=primary_obj,
                right_target=p_pos + np.array([0.18, 0.0, 0.14]) + rng.uniform(-0.03, 0.03, 3),
                left_target=plat + np.array([0.02, -0.09, 0.0]),
                gaze_target=p_pos,
                occlusion_prob=occ_p,
            ),
            ActionSegment(
                duration_sec=rng.uniform(1.5, 2.3) * spd,
                current_action=ActionLabel.REQUEST_ASSISTANCE,
                upcoming_action=ActionLabel.HAND_OVER_OBJECT,
                upcoming_target=primary_obj,
                right_target=handover + np.array([0.07, 0.02, 0.02]),
                left_target=rest_l,
                gaze_target=handover,
                occlusion_prob=occ_p,
            ),
            ActionSegment(
                duration_sec=rng.uniform(1.4, 2.2) * spd,
                current_action=ActionLabel.HAND_OVER_OBJECT,
                upcoming_action=ActionLabel.PLACE_OBJECT,
                upcoming_target=ObjectTarget.ASSEMBLY_PLATFORM,
                right_target=handover + np.array([0.01, 0.0, 0.01]),
                left_target=rest_l,
                gaze_target=handover,
                hand_holding=primary_obj.value,
                occlusion_prob=occ_p,
            ),
            ActionSegment(
                duration_sec=rng.uniform(1.5, 2.2) * spd,
                current_action=ActionLabel.PLACE_OBJECT,
                upcoming_action=ActionLabel.CONTINUE_ASSEMBLY,
                upcoming_target=ObjectTarget.ASSEMBLY_PLATFORM,
                right_target=plat,
                left_target=plat + np.array([0.0, -0.06, 0.0]),
                gaze_target=plat,
                place_target_on_platform=primary_obj.value,
            ),
        ]
    elif template == "assembly_cycle":
        segments = [
            ActionSegment(
                duration_sec=rng.uniform(1.2, 1.9) * spd,
                current_action=ActionLabel.CONTINUE_ASSEMBLY,
                upcoming_action=ActionLabel.PICK_UP_OBJECT,
                upcoming_target=primary_obj,
                right_target=plat + np.array([0.0, 0.03, 0.02]),
                left_target=plat + np.array([0.0, -0.06, 0.02]),
                gaze_target=p_pos,
            ),
            ActionSegment(
                duration_sec=rng.uniform(1.6, 2.3) * spd,
                current_action=ActionLabel.PICK_UP_OBJECT,
                upcoming_action=ActionLabel.PLACE_OBJECT,
                upcoming_target=ObjectTarget.ASSEMBLY_PLATFORM,
                right_target=p_pos + np.array([0.14, 0.0, 0.10]),
                left_target=rest_l,
                gaze_target=p_pos,
                hand_holding=primary_obj.value,
            ),
            ActionSegment(
                duration_sec=rng.uniform(1.5, 2.2) * spd,
                current_action=ActionLabel.PLACE_OBJECT,
                upcoming_action=ActionLabel.CONTINUE_ASSEMBLY,
                upcoming_target=ObjectTarget.ASSEMBLY_PLATFORM,
                right_target=plat + np.array([0.0, 0.01, 0.01]),
                left_target=plat + np.array([0.0, -0.06, 0.0]),
                gaze_target=plat,
                place_target_on_platform=primary_obj.value,
            ),
            ActionSegment(
                duration_sec=rng.uniform(1.3, 2.0) * spd,
                current_action=ActionLabel.CONTINUE_ASSEMBLY,
                upcoming_action=ActionLabel.WITHDRAW_AWAY,
                upcoming_target=ObjectTarget.NONE,
                right_target=plat + np.array([0.02, 0.03, 0.03]),
                left_target=plat + np.array([0.02, -0.05, 0.02]),
                gaze_target=plat,
            ),
            ActionSegment(
                duration_sec=rng.uniform(1.2, 1.8) * spd,
                current_action=ActionLabel.WITHDRAW_AWAY,
                upcoming_action=ActionLabel.WITHDRAW_AWAY,
                upcoming_target=ObjectTarget.NONE,
                right_target=rest_r,
                left_target=rest_l,
                gaze_target=plat,
            ),
        ]
    elif template == "pick_place_tool":
        segments = [
            ActionSegment(
                duration_sec=rng.uniform(1.4, 2.0) * spd,
                current_action=ActionLabel.REACH_FOR_OBJECT,
                upcoming_action=ActionLabel.PICK_UP_OBJECT,
                upcoming_target=ObjectTarget.SCREWDRIVER,
                right_target=objs["screwdriver"] + np.array([0.16, 0.02, 0.12]),
                left_target=rest_l,
                gaze_target=objs["screwdriver"],
            ),
            ActionSegment(
                duration_sec=rng.uniform(1.4, 2.0) * spd,
                current_action=ActionLabel.PICK_UP_OBJECT,
                upcoming_action=ActionLabel.PLACE_OBJECT,
                upcoming_target=ObjectTarget.TOOL_CONTAINER,
                right_target=objs["screwdriver"] + np.array([0.10, 0.0, 0.18]),
                left_target=rest_l,
                gaze_target=objs["tool_container"],
                hand_holding="screwdriver",
            ),
            ActionSegment(
                duration_sec=rng.uniform(1.5, 2.2) * spd,
                current_action=ActionLabel.PLACE_OBJECT,
                upcoming_action=ActionLabel.WITHDRAW_AWAY,
                upcoming_target=ObjectTarget.NONE,
                right_target=container,
                left_target=rest_l,
                gaze_target=objs["tool_container"],
            ),
            ActionSegment(
                duration_sec=rng.uniform(1.2, 1.8) * spd,
                current_action=ActionLabel.WITHDRAW_AWAY,
                upcoming_action=ActionLabel.WITHDRAW_AWAY,
                upcoming_target=ObjectTarget.NONE,
                right_target=rest_r,
                left_target=rest_l,
                gaze_target=plat,
            ),
        ]
    elif template == "reversal":
        segments = [
            ActionSegment(
                duration_sec=rng.uniform(1.2, 1.8) * spd,
                current_action=ActionLabel.REACH_FOR_OBJECT,
                upcoming_action=ActionLabel.REACH_FOR_OBJECT,
                upcoming_target=primary_obj,
                right_target=p_pos + np.array([0.18, 0.0, 0.13]),
                left_target=rest_l,
                gaze_target=p_pos,
            ),
            ActionSegment(
                duration_sec=rng.uniform(1.1, 1.6) * spd,
                current_action=ActionLabel.REQUEST_ASSISTANCE,
                upcoming_action=ActionLabel.CHANGE_TARGET_OBJECT,
                upcoming_target=secondary_obj,
                right_target=p_pos + np.array([0.15, 0.01, 0.13]),
                left_target=rest_l,
                gaze_target=p_pos,
            ),
            ActionSegment(
                duration_sec=rng.uniform(1.6, 2.3) * spd,
                current_action=ActionLabel.CHANGE_TARGET_OBJECT,
                upcoming_action=ActionLabel.REACH_FOR_OBJECT,
                upcoming_target=secondary_obj,
                right_target=s_pos + np.array([0.18, 0.0, 0.14]),
                left_target=rest_l,
                gaze_target=s_pos,
                curvilinear_arc=np.array([0.05, rng.uniform(-0.07, 0.07), 0.07]),
            ),
            ActionSegment(
                duration_sec=rng.uniform(1.4, 2.1) * spd,
                current_action=ActionLabel.REQUEST_ASSISTANCE,
                upcoming_action=ActionLabel.HAND_OVER_OBJECT,
                upcoming_target=secondary_obj,
                right_target=handover + np.array([0.07, 0.02, 0.02]),
                left_target=rest_l,
                gaze_target=handover,
            ),
        ]
    else:  # ambiguous hesitation
        midpoint = 0.5 * (p_pos + s_pos) + np.array([0.22, 0.0, 0.18])
        segments = [
            ActionSegment(
                duration_sec=rng.uniform(1.8, 2.5) * spd,
                current_action=ActionLabel.AMBIGUOUS_OR_UNKNOWN,
                upcoming_action=ActionLabel.AMBIGUOUS_OR_UNKNOWN,
                upcoming_target=ObjectTarget.NONE,
                right_target=midpoint,
                left_target=rest_l + np.array([-0.04, 0.0, 0.03]),
                gaze_target=np.array([0.46, rng.uniform(-0.04, 0.04), 0.48]),
                is_ambiguous=True,
                oscillation_amp=float(rng.uniform(0.04, 0.07)),
                pause_fraction=float(rng.uniform(0.25, 0.45)),
            ),
            ActionSegment(
                duration_sec=rng.uniform(1.6, 2.4) * spd,
                current_action=ActionLabel.AMBIGUOUS_OR_UNKNOWN,
                upcoming_action=ActionLabel.WITHDRAW_AWAY,
                upcoming_target=ObjectTarget.NONE,
                right_target=midpoint + rng.uniform(-0.03, 0.03, 3),
                left_target=rest_l,
                gaze_target=np.array([0.48, 0.0, 0.48]),
                is_ambiguous=True,
                oscillation_amp=float(rng.uniform(0.04, 0.07)),
                pause_fraction=0.35,
            ),
            ActionSegment(
                duration_sec=rng.uniform(1.4, 2.0) * spd,
                current_action=ActionLabel.WITHDRAW_AWAY,
                upcoming_action=ActionLabel.WITHDRAW_AWAY,
                upcoming_target=ObjectTarget.NONE,
                right_target=rest_r,
                left_target=rest_l,
                gaze_target=plat,
            ),
        ]

    return ProceduralEpisode(
        episode_id=episode_id,
        actor_id=actor.actor_id,
        split=split,
        object_positions=objs,
        segments=segments,
    )


def _rollout_episode_samples(
    ep: ProceduralEpisode,
    window_size: int = 30,
    dt: float = 0.05,
    stride: int = 2,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    actor = DEFAULT_ACTORS[ep.actor_id]
    avatar = HumanAvatarModel(actor=actor, rng=np.random.default_rng(seed + 17))
    perception = PerceptionEngine()
    buf = TemporalWindowBuffer(window_size=window_size)
    rng = np.random.default_rng(seed + 31)

    start_r = avatar.rest_right_wrist.copy()
    start_l = avatar.rest_left_wrist.copy()
    start_g = np.array([0.74, 0.0, 0.45], dtype=np.float64)
    placed_on_platform: set[str] = set()

    windows: list[np.ndarray] = []
    y_action: list[int] = []
    y_target: list[int] = []
    y_horizon: list[float] = []
    lead_times: list[float] = []

    t = 0.0
    frame_idx = 0
    for seg in ep.segments:
        n_steps = max(4, int(round(seg.duration_sec / dt)))
        if seg.place_target_on_platform:
            placed_on_platform.add(seg.place_target_on_platform)
        for s_i in range(n_steps):
            raw_u = (s_i + 1) / n_steps
            if seg.pause_fraction > 0.0 and 0.35 <= raw_u <= 0.35 + seg.pause_fraction:
                eff_u = 0.35
            elif seg.pause_fraction > 0.0 and raw_u > 0.35 + seg.pause_fraction:
                eff_u = 0.35 + (raw_u - (0.35 + seg.pause_fraction)) / max(1.0 - seg.pause_fraction, 1e-4) * 0.65
            else:
                eff_u = raw_u

            s = minimum_jerk_blend(eff_u)
            arc = np.sin(np.pi * np.clip(eff_u, 0.0, 1.0)) * seg.curvilinear_arc
            osc = np.zeros(3, dtype=np.float64)
            if seg.oscillation_amp > 0.0:
                osc = np.array(
                    [
                        0.5 * seg.oscillation_amp * np.sin(2.0 * np.pi * 1.4 * t),
                        seg.oscillation_amp * np.sin(2.0 * np.pi * 1.1 * t),
                        0.35 * seg.oscillation_amp * np.cos(2.0 * np.pi * 1.7 * t),
                    ],
                    dtype=np.float64,
                )

            r_des = (1.0 - s) * start_r + s * seg.right_target + arc + osc
            l_des = (1.0 - s) * start_l + s * seg.left_target
            g_des = (1.0 - s) * start_g + s * seg.gaze_target

            occ: list[str] = []
            if seg.occlusion_prob > 0.0 and rng.random() < seg.occlusion_prob:
                occ.append("right_wrist")

            pose_obs = avatar.compute_pose(r_des, l_des, g_des, dt=dt, add_noise=True, occluded_joints=occ)
            raw_obs = {"timestamp": t, "frame_index": frame_idx, "person_id": ep.actor_id, **pose_obs}

            obj_states: dict[str, ObjectState] = {}
            for name in ("screwdriver", "red_component", "blue_component", "tool_container", "assembly_platform"):
                pos = ep.object_positions[name].copy()
                held_h = seg.hand_holding == name
                on_plat = name in placed_on_platform
                if held_h:
                    pos = np.asarray(pose_obs["hand_position"]["right"], dtype=np.float64)
                elif on_plat:
                    pos = ep.object_positions["assembly_platform"] + np.array([0.0, 0.0, 0.04], dtype=np.float64)
                obj_states[name] = ObjectState(
                    name=name,
                    position=[float(x) for x in pos],
                    is_held_by_human=held_h,
                    on_platform=on_plat,
                )

            scene = SceneState(
                timestamp=t,
                step_index=frame_idx,
                robot_qpos=[0.0, -0.55, 0.0, -2.15, 0.0, 1.65, 0.785],
                robot_qvel=[0.0] * 7,
                gripper_opening=0.08,
                ee_pose=Pose3D(position=[0.35, 0.0, 0.65]),
                objects=obj_states,
                human_robot_min_distance_m=0.65,
            )
            human_state = perception.process_observation(raw_obs, scene, dt=dt, source="simulation")
            win = buf.push(human_state, scene, dt=dt)

            rem = max(0.2, (n_steps - s_i) * dt)
            # Label strictly as the upcoming action when >= 0.25s ahead; otherwise current action
            target_act = seg.upcoming_action if rem >= 0.25 else seg.current_action
            if frame_idx >= 6 and (frame_idx % stride == 0):
                windows.append(win.copy())
                y_action.append(ACTION_TO_IDX[target_act])
                y_target.append(TARGET_TO_IDX[seg.upcoming_target])
                y_horizon.append(float(np.clip(rem, 0.2, 3.0)))
                lead_times.append(float(np.clip(rem, 0.2, 3.0)))

            t += dt
            frame_idx += 1

        start_r = seg.right_target.copy()
        start_l = seg.left_target.copy()
        start_g = seg.gaze_target.copy()

    return (
        np.asarray(windows, dtype=np.float32),
        np.asarray(y_action, dtype=np.int64),
        np.asarray(y_target, dtype=np.int64),
        np.asarray(y_horizon, dtype=np.float32),
        np.asarray(lead_times, dtype=np.float32),
    )


def generate_split_dataset(
    split: str,
    num_episodes: int,
    window_size: int = 30,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    actor_pool = {"train": TRAIN_ACTORS, "val": VAL_ACTORS, "test": TEST_ACTORS}[split]
    rng = np.random.default_rng(seed + {"train": 0, "val": 1000, "test": 2000}[split])

    all_x, all_ya, all_yt, all_yh, all_lt = [], [], [], [], []
    for ep_i in range(num_episodes):
        actor_id = actor_pool[ep_i % len(actor_pool)]
        ep = _build_procedural_episode(
            episode_id=f"{split}_ep_{ep_i:04d}",
            split=split,
            actor=DEFAULT_ACTORS[actor_id],
            rng=rng,
        )
        x, ya, yt, yh, lt = _rollout_episode_samples(
            ep, window_size=window_size, dt=0.05, stride=2, seed=seed + ep_i * 13 + (0 if split == "train" else 5000)
        )
        if len(x) > 0:
            all_x.append(x)
            all_ya.append(ya)
            all_yt.append(yt)
            all_yh.append(yh)
            all_lt.append(lt)

    return {
        "X": np.concatenate(all_x, axis=0),
        "y_action": np.concatenate(all_ya, axis=0),
        "y_target": np.concatenate(all_yt, axis=0),
        "y_horizon": np.concatenate(all_yh, axis=0),
        "lead_times": np.concatenate(all_lt, axis=0),
    }


def generate_and_save_datasets(
    output_dir: str | Path,
    train_episodes: int = 180,
    val_episodes: int = 45,
    test_episodes: int = 60,
    window_size: int = 30,
    seed: int = 42,
) -> dict[str, Any]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"feature_dim": FEATURE_DIM, "window_size": window_size, "splits": {}}
    for split, count in [("train", train_episodes), ("val", val_episodes), ("test", test_episodes)]:
        data = generate_split_dataset(split=split, num_episodes=count, window_size=window_size, seed=seed)
        npz_path = out / f"aura_{split}.npz"
        np.savez_compressed(npz_path, **data)
        summary["splits"][split] = {
            "episodes": count,
            "samples": int(data["X"].shape[0]),
            "actors": {"train": TRAIN_ACTORS, "val": VAL_ACTORS, "test": TEST_ACTORS}[split],
            "file": str(npz_path),
        }
    return summary
