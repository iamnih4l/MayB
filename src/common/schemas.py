"""Validated Pydantic schemas shared across MayB perception, prediction, decision, safety, simulation, and monitoring."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class ActionLabel(str, Enum):
    REACH_FOR_OBJECT = "reach_for_object"
    PICK_UP_OBJECT = "pick_up_object"
    PLACE_OBJECT = "place_object"
    HAND_OVER_OBJECT = "hand_over_object"
    REQUEST_ASSISTANCE = "request_assistance"
    CONTINUE_ASSEMBLY = "continue_assembly"
    CHANGE_TARGET_OBJECT = "change_target_object"
    WITHDRAW_AWAY = "withdraw_away"
    AMBIGUOUS_OR_UNKNOWN = "ambiguous_or_unknown"


ACTION_LABELS: tuple[ActionLabel, ...] = tuple(ActionLabel)


class ObjectTarget(str, Enum):
    SCREWDRIVER = "screwdriver"
    RED_COMPONENT = "red_component"
    BLUE_COMPONENT = "blue_component"
    TOOL_CONTAINER = "tool_container"
    ASSEMBLY_PLATFORM = "assembly_platform"
    NONE = "none"


OBJECT_TARGETS: tuple[ObjectTarget, ...] = tuple(ObjectTarget)
INTERACTIVE_OBJECTS: tuple[ObjectTarget, ...] = (
    ObjectTarget.SCREWDRIVER,
    ObjectTarget.RED_COMPONENT,
    ObjectTarget.BLUE_COMPONENT,
    ObjectTarget.TOOL_CONTAINER,
    ObjectTarget.ASSEMBLY_PLATFORM,
)


class RobotDecisionType(str, Enum):
    WAIT = "wait"
    OBSERVE = "observe"
    MOVE_TO_PREGRASP = "move_to_pregrasp"
    RETRIEVE_COMPONENT = "retrieve_component"
    PREPARE_HANDOVER = "prepare_handover"
    ASSIST_TASK = "assist_task"
    REPLAN = "replan"
    ABORT = "abort"


class RobotTaskState(str, Enum):
    IDLE = "idle"
    OBSERVING = "observing"
    PLANNING = "planning"
    MOVING_TO_PREGRASP = "moving_to_pregrasp"
    GRASPING = "grasping"
    TRANSPORTING = "transporting"
    HOLDING_HANDOVER = "holding_handover"
    RETRACTING = "retracting"
    REPLANNING = "replanning"
    SAFETY_HOLD = "safety_hold"
    EMERGENCY_STOP = "emergency_stop"
    RECOVERING = "recovering"


class Pose3D(BaseModel):
    position: list[float] = Field(..., min_length=3, max_length=3)
    quaternion: list[float] = Field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0], min_length=4, max_length=4)


class ObjectState(BaseModel):
    name: str
    position: list[float] = Field(..., min_length=3, max_length=3)
    orientation: list[float] = Field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0], min_length=4, max_length=4)
    velocity: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)
    is_held_by_human: bool = False
    is_held_by_robot: bool = False
    on_platform: bool = False
    in_handover_zone: bool = False
    in_tool_container: bool = False


class HumanState(BaseModel):
    timestamp: float = Field(..., ge=0.0)
    frame_index: int = Field(..., ge=0)
    person_id: str = "human_01"
    source: Literal["simulation", "webcam"] = "simulation"
    keypoints: dict[str, list[float]]
    hand_position: dict[str, list[float]]
    hand_landmarks: dict[str, list[list[float]]] = Field(default_factory=dict)
    body_orientation: dict[str, float]
    joint_velocities: dict[str, list[float]]
    joint_accelerations: dict[str, list[float]] = Field(default_factory=dict)
    object_distances: dict[str, float] = Field(default_factory=dict)
    object_interactions: list[dict[str, Any]] = Field(default_factory=list)
    tracking_confidence: float = Field(..., ge=0.0, le=1.0)
    occluded_joints: list[str] = Field(default_factory=list)
    gesture: str = "none"
    aim_target: str = "none"
    locked_target: str | None = None


class SceneState(BaseModel):
    timestamp: float = Field(..., ge=0.0)
    step_index: int = Field(..., ge=0)
    robot_qpos: list[float] = Field(..., min_length=7, max_length=7)
    robot_qvel: list[float] = Field(..., min_length=7, max_length=7)
    gripper_opening: float = Field(..., ge=0.0, le=0.10)
    ee_pose: Pose3D
    ee_velocity: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)
    objects: dict[str, ObjectState]
    human_robot_min_distance_m: float = Field(..., ge=0.0)
    contact_events: list[str] = Field(default_factory=list)
    joint_link_positions: dict[str, list[float]] = Field(default_factory=dict)


class TopKPrediction(BaseModel):
    action: ActionLabel
    probability: float = Field(..., ge=0.0, le=1.0)


class IntentionPrediction(BaseModel):
    timestamp: float = Field(..., ge=0.0)
    model_name: str
    predicted_action: ActionLabel
    target_object: ObjectTarget
    action_probabilities: dict[str, float]
    target_probabilities: dict[str, float]
    top_k_actions: list[TopKPrediction]
    prediction_horizon_seconds: float = Field(..., ge=0.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    uncertainty: float = Field(..., ge=0.0, le=1.0)
    epistemic_uncertainty: float = Field(..., ge=0.0, le=1.0)
    aleatoric_uncertainty: float = Field(..., ge=0.0, le=1.0)
    ood_score: float = Field(..., ge=0.0)
    is_ambiguous: bool = False
    inference_latency_ms: float = Field(default=0.0, ge=0.0)

    @field_validator("action_probabilities")
    @classmethod
    def _validate_action_probs(cls, probs: dict[str, float]) -> dict[str, float]:
        total = sum(probs.values())
        if not (0.98 <= total <= 1.02):
            raise ValueError(f"Action probabilities must sum to 1.0, got {total:.4f}")
        return probs


class SafetyValidationResult(BaseModel):
    timestamp: float = Field(..., ge=0.0)
    is_safe: bool
    estop_active: bool = False
    human_separation_m: float = Field(..., ge=0.0)
    speed_scale: float = Field(..., ge=0.0, le=1.0)
    violations: list[str] = Field(default_factory=list)
    recommended_recovery: str = "none"


class CollaborationDecision(BaseModel):
    timestamp: float = Field(..., ge=0.0)
    decision: RobotDecisionType
    task_state: RobotTaskState
    target_object: ObjectTarget
    reason: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    uncertainty: float = Field(..., ge=0.0, le=1.0)
    threshold_used: float = Field(..., ge=0.0, le=1.0)
    stability_count: int = Field(..., ge=0)
    planner_status: str = "idle"
    safety_status: SafetyValidationResult


class GroundTruthRecord(BaseModel):
    """Ground-truth evaluation metadata. Strictly isolated from inference and decision subsystems."""

    timestamp: float = Field(..., ge=0.0)
    scenario_id: str
    actor_id: str
    current_action: ActionLabel
    upcoming_action: ActionLabel
    upcoming_target: ObjectTarget
    time_to_action_sec: float = Field(..., ge=0.0)
    is_ambiguous_phase: bool = False


class TelemetryFrame(BaseModel):
    """Structured live telemetry packet streamed to monitoring dashboard and experiment logger."""

    timestamp: float
    scenario_id: str
    status: Literal["idle", "running", "paused", "completed", "estop"]
    sim_time_sec: float
    scene: SceneState
    human: HumanState
    prediction: IntentionPrediction | None = None
    decision: CollaborationDecision | None = None
    ground_truth: GroundTruthRecord | None = None
    metrics_snapshot: dict[str, Any] = Field(default_factory=dict)
