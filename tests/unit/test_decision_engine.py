"""Unit tests for the uncertainty-aware CollaborationDecisionEngine."""

from __future__ import annotations

from src.common.schemas import (
    ACTION_LABELS,
    ActionLabel,
    HumanState,
    IntentionPrediction,
    OBJECT_TARGETS,
    ObjectState,
    ObjectTarget,
    Pose3D,
    RobotDecisionType,
    RobotTaskState,
    SafetyValidationResult,
    SceneState,
    TopKPrediction,
)
from src.decision.collaboration_manager import CollaborationDecisionEngine


def _scene(held_by_human: bool = False) -> SceneState:
    return SceneState(
        timestamp=2.0,
        step_index=40,
        robot_qpos=[0.0, -0.55, 0.0, -2.15, 0.0, 1.65, 0.785],
        robot_qvel=[0.0] * 7,
        gripper_opening=0.08,
        ee_pose=Pose3D(position=[0.35, 0.0, 0.65]),
        objects={
            "blue_component": ObjectState(
                name="blue_component", position=[0.38, 0.32, 0.455], is_held_by_human=held_by_human
            ),
            "red_component": ObjectState(name="red_component", position=[0.34, 0.24, 0.455]),
        },
        human_robot_min_distance_m=0.60,
    )


def _human() -> HumanState:
    return HumanState(
        timestamp=2.0,
        frame_index=40,
        keypoints={"pelvis": [1.05, 0.0, 0.62], "right_wrist": [0.75, 0.22, 0.60]},
        hand_position={"right": [0.75, 0.22, 0.60], "left": [0.90, -0.20, 0.68]},
        body_orientation={"yaw_rad": 3.14, "pitch_rad": 0.0, "gaze_x": -1.0, "gaze_y": 0.0, "gaze_z": -0.2},
        joint_velocities={"right_wrist": [-0.2, 0.1, 0.0]},
        tracking_confidence=0.98,
    )


def _pred(
    action: ActionLabel,
    target: ObjectTarget,
    conf: float,
    unc: float,
    is_ambig: bool = False,
    t: float = 2.0,
) -> IntentionPrediction:
    rem = (1.0 - conf) / max(len(ACTION_LABELS) - 1, 1)
    ap = {a.value: rem for a in ACTION_LABELS}
    ap[action.value] = conf
    t_rem = (1.0 - conf) / max(len(OBJECT_TARGETS) - 1, 1)
    tp = {o.value: t_rem for o in OBJECT_TARGETS}
    tp[target.value] = conf
    return IntentionPrediction(
        timestamp=t,
        model_name="st_transformer",
        predicted_action=action,
        target_object=target,
        action_probabilities=ap,
        target_probabilities=tp,
        top_k_actions=[TopKPrediction(action=action, probability=conf)],
        prediction_horizon_seconds=1.4,
        confidence=conf,
        uncertainty=unc,
        epistemic_uncertainty=unc * 0.3,
        aleatoric_uncertainty=unc * 0.7,
        ood_score=0.1,
        is_ambiguous=is_ambig,
    )


def _safe_res(is_safe: bool = True, estop: bool = False) -> SafetyValidationResult:
    return SafetyValidationResult(
        timestamp=2.0,
        is_safe=is_safe,
        estop_active=estop,
        human_separation_m=0.60 if is_safe else 0.15,
        speed_scale=1.0 if is_safe else 0.0,
        violations=[] if is_safe else ["human_separation_violation:0.150m"],
    )


def test_decision_withholds_on_ambiguity_or_uncertainty() -> None:
    eng = CollaborationDecisionEngine()
    dec = eng.evaluate(
        _pred(ActionLabel.AMBIGUOUS_OR_UNKNOWN, ObjectTarget.NONE, conf=0.32, unc=0.78, is_ambig=True),
        _scene(),
        _human(),
        _safe_res(),
    )
    assert dec.decision in {RobotDecisionType.OBSERVE, RobotDecisionType.WAIT}
    assert eng.task_state == RobotTaskState.OBSERVING


def test_decision_requires_stability_then_dispatches_and_replans() -> None:
    eng = CollaborationDecisionEngine()
    s = _scene()
    h = _human()
    safe = _safe_res()

    # Ticks 1 & 2 accumulate stability; tick 3 dispatches
    for tick in range(2):
        dec = eng.evaluate(
            _pred(ActionLabel.REQUEST_ASSISTANCE, ObjectTarget.BLUE_COMPONENT, conf=0.86, unc=0.19, t=2.0 + 0.05 * tick),
            s,
            h,
            safe,
        )
        assert dec.decision == RobotDecisionType.OBSERVE

    dec3 = eng.evaluate(
        _pred(ActionLabel.REQUEST_ASSISTANCE, ObjectTarget.BLUE_COMPONENT, conf=0.88, unc=0.17, t=2.1),
        s,
        h,
        safe,
    )
    assert dec3.decision == RobotDecisionType.PREPARE_HANDOVER
    assert dec3.target_object == ObjectTarget.BLUE_COMPONENT
    assert eng.task_state == RobotTaskState.PLANNING

    # Intention reversal to red_component across 2 ticks triggers REPLAN
    eng.task_state = RobotTaskState.MOVING_TO_PREGRASP
    eng.evaluate(
        _pred(ActionLabel.CHANGE_TARGET_OBJECT, ObjectTarget.RED_COMPONENT, conf=0.84, unc=0.22, t=2.2),
        s,
        h,
        safe,
    )
    dec_replan = eng.evaluate(
        _pred(ActionLabel.REACH_FOR_OBJECT, ObjectTarget.RED_COMPONENT, conf=0.87, unc=0.20, t=2.25),
        s,
        h,
        safe,
    )
    assert dec_replan.decision == RobotDecisionType.REPLAN
    assert dec_replan.target_object == ObjectTarget.RED_COMPONENT


def test_safety_overrides_high_confidence_prediction() -> None:
    eng = CollaborationDecisionEngine()
    dec = eng.evaluate(
        _pred(ActionLabel.REQUEST_ASSISTANCE, ObjectTarget.BLUE_COMPONENT, conf=0.99, unc=0.05),
        _scene(),
        _human(),
        _safe_res(is_safe=False),
    )
    assert dec.decision == RobotDecisionType.ABORT
    assert dec.task_state == RobotTaskState.SAFETY_HOLD
