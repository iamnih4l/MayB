"""Uncertainty-aware Collaboration Decision Engine and task-level state machine."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.common.config import AuraConfig, load_config
from src.common.logging_utils import get_logger
from src.common.schemas import (
    ActionLabel,
    CollaborationDecision,
    HumanState,
    IntentionPrediction,
    ObjectTarget,
    RobotDecisionType,
    RobotTaskState,
    SafetyValidationResult,
    SceneState,
)

logger = get_logger("aura.decision")

ASSISTABLE_TARGETS = {
    ObjectTarget.SCREWDRIVER,
    ObjectTarget.RED_COMPONENT,
    ObjectTarget.BLUE_COMPONENT,
}

PROACTIVE_ACTIONS = {
    ActionLabel.REACH_FOR_OBJECT,
    ActionLabel.REQUEST_ASSISTANCE,
    ActionLabel.PICK_UP_OBJECT,
    ActionLabel.HAND_OVER_OBJECT,
    ActionLabel.CHANGE_TARGET_OBJECT,
}


@dataclass
class CollaborationDecisionEngine:
    """Evaluates probabilistic predictions, scene availability, and safety to command the robot."""

    config: AuraConfig = field(default_factory=load_config)
    task_state: RobotTaskState = RobotTaskState.IDLE
    active_target: ObjectTarget = ObjectTarget.NONE
    _candidate_target: ObjectTarget = ObjectTarget.NONE
    _stability_count: int = 0
    _replan_candidate: ObjectTarget = ObjectTarget.NONE
    _replan_count: int = 0
    _handover_hold_ticks: int = 0

    def __post_init__(self) -> None:
        dcfg = self.config.decision
        self.confidence_threshold = float(dcfg.get("confidence_threshold", 0.68))
        self.target_confidence_threshold = float(dcfg.get("target_confidence_threshold", 0.60))
        self.max_uncertainty_threshold = float(dcfg.get("max_uncertainty_threshold", 0.52))
        self.stability_ticks = int(dcfg.get("stability_ticks", 3))
        self.min_margin = float(dcfg.get("min_margin", 0.18))
        self.replan_on_target_change = bool(dcfg.get("replan_on_target_change", True))

    def reset(self) -> None:
        self.task_state = RobotTaskState.IDLE
        self.active_target = ObjectTarget.NONE
        self._candidate_target = ObjectTarget.NONE
        self._stability_count = 0
        self._replan_candidate = ObjectTarget.NONE
        self._replan_count = 0
        self._handover_hold_ticks = 0

    def update_thresholds(
        self,
        confidence_threshold: float | None = None,
        max_uncertainty_threshold: float | None = None,
        stability_ticks: int | None = None,
    ) -> None:
        if confidence_threshold is not None:
            self.confidence_threshold = float(max(0.25, min(0.98, confidence_threshold)))
        if max_uncertainty_threshold is not None:
            self.max_uncertainty_threshold = float(max(0.10, min(0.95, max_uncertainty_threshold)))
        if stability_ticks is not None:
            self.stability_ticks = int(max(1, min(10, stability_ticks)))

    def _is_object_assistable(self, target: ObjectTarget, scene: SceneState) -> tuple[bool, str]:
        if target not in ASSISTABLE_TARGETS:
            return False, f"target '{target.value}' is non-assistable"
        obj = scene.objects.get(target.value)
        if obj is None:
            return False, f"target '{target.value}' not found in scene"
        if obj.is_held_by_human:
            return False, f"target '{target.value}' already held by human"
        if obj.on_platform:
            return False, f"target '{target.value}' already placed on assembly platform"
        if obj.in_handover_zone and not obj.is_held_by_robot:
            return False, f"target '{target.value}' already waiting in handover zone"
        return True, "available"

    def evaluate(
        self,
        prediction: IntentionPrediction,
        scene: SceneState,
        human: HumanState,
        safety_status: SafetyValidationResult,
        planner_status: str = "idle",
        warmup_ready: bool = True,
        allow_new_dispatch: bool = True,
    ) -> CollaborationDecision:
        """Select robot collaboration action given probabilistic prediction and independent safety."""
        if safety_status.estop_active:
            self.task_state = RobotTaskState.EMERGENCY_STOP
            return CollaborationDecision(
                timestamp=prediction.timestamp,
                decision=RobotDecisionType.ABORT,
                task_state=self.task_state,
                target_object=self.active_target,
                reason="Emergency stop active; motion halted by SafetySupervisor",
                confidence=prediction.confidence,
                uncertainty=prediction.uncertainty,
                threshold_used=self.confidence_threshold,
                stability_count=self._stability_count,
                planner_status=planner_status,
                safety_status=safety_status,
            )

        if not safety_status.is_safe:
            self.task_state = RobotTaskState.SAFETY_HOLD
            return CollaborationDecision(
                timestamp=prediction.timestamp,
                decision=RobotDecisionType.ABORT,
                task_state=self.task_state,
                target_object=self.active_target,
                reason=f"Safety intervention: {', '.join(safety_status.violations)}",
                confidence=prediction.confidence,
                uncertainty=prediction.uncertainty,
                threshold_used=self.confidence_threshold,
                stability_count=self._stability_count,
                planner_status=planner_status,
                safety_status=safety_status,
            )

        if self.task_state == RobotTaskState.SAFETY_HOLD:
            # Safety condition cleared: transition smoothly into recovery
            self.task_state = RobotTaskState.RECOVERING
            self.active_target = ObjectTarget.NONE
            self._stability_count = 0

        if not warmup_ready:
            self.task_state = RobotTaskState.OBSERVING
            return CollaborationDecision(
                timestamp=prediction.timestamp,
                decision=RobotDecisionType.OBSERVE,
                task_state=self.task_state,
                target_object=ObjectTarget.NONE,
                reason="Accumulating initial causal observation window before dispatching motion",
                confidence=prediction.confidence,
                uncertainty=prediction.uncertainty,
                threshold_used=self.confidence_threshold,
                stability_count=0,
                planner_status=planner_status,
                safety_status=safety_status,
            )

        sorted_probs = sorted(prediction.action_probabilities.values(), reverse=True)
        top_margin = (sorted_probs[0] - sorted_probs[1]) if len(sorted_probs) >= 2 else sorted_probs[0]
        target_prob = prediction.target_probabilities.get(prediction.target_object.value, 0.0)
        proactive_mass = sum(
            prediction.action_probabilities.get(a.value, 0.0) for a in PROACTIVE_ACTIONS
        )
        non_proactive_max = max(
            (v for k, v in prediction.action_probabilities.items() if k not in {a.value for a in PROACTIVE_ACTIONS}),
            default=0.0,
        )
        effective_conf = (
            max(prediction.confidence, proactive_mass * (1.0 - 0.25 * prediction.uncertainty))
            if (prediction.predicted_action in PROACTIVE_ACTIONS and target_prob >= 0.72)
            else prediction.confidence
        )
        effective_margin = (
            max(top_margin, proactive_mass - non_proactive_max)
            if (prediction.predicted_action in PROACTIVE_ACTIONS and target_prob >= 0.72)
            else top_margin
        )

        # If currently executing an active robotic collaboration phase, monitor for completion or reversal
        if self.task_state in {
            RobotTaskState.PLANNING,
            RobotTaskState.MOVING_TO_PREGRASP,
            RobotTaskState.GRASPING,
            RobotTaskState.TRANSPORTING,
            RobotTaskState.HOLDING_HANDOVER,
        }:
            if (
                self.replan_on_target_change
                and self.task_state in {RobotTaskState.PLANNING, RobotTaskState.MOVING_TO_PREGRASP, RobotTaskState.GRASPING}
                and prediction.target_object in ASSISTABLE_TARGETS
                and prediction.target_object != self.active_target
                and prediction.confidence >= self.confidence_threshold * 0.88
                and prediction.uncertainty <= self.max_uncertainty_threshold
                and target_prob >= self.target_confidence_threshold * 0.90
            ):
                if prediction.target_object == self._replan_candidate:
                    self._replan_count += 1
                else:
                    self._replan_candidate = prediction.target_object
                    self._replan_count = 1

                if self._replan_count >= 2:
                    old_target = self.active_target
                    self.active_target = prediction.target_object
                    self.task_state = RobotTaskState.REPLANNING
                    self._replan_count = 0
                    self._replan_candidate = ObjectTarget.NONE
                    return CollaborationDecision(
                        timestamp=prediction.timestamp,
                        decision=RobotDecisionType.REPLAN,
                        task_state=self.task_state,
                        target_object=self.active_target,
                        reason=f"Intention reversal detected ({old_target.value} -> {self.active_target.value}); replanning trajectory",
                        confidence=prediction.confidence,
                        uncertainty=prediction.uncertainty,
                        threshold_used=self.confidence_threshold,
                        stability_count=2,
                        planner_status="replanning",
                        safety_status=safety_status,
                    )
            else:
                self._replan_count = 0

            # If human withdraws decisively during pre-grasp, abort and retract
            if (
                self.task_state in {RobotTaskState.PLANNING, RobotTaskState.MOVING_TO_PREGRASP}
                and prediction.predicted_action == ActionLabel.WITHDRAW_AWAY
                and prediction.confidence >= self.confidence_threshold
            ):
                self.task_state = RobotTaskState.RETRACTING
                self.active_target = ObjectTarget.NONE
                return CollaborationDecision(
                    timestamp=prediction.timestamp,
                    decision=RobotDecisionType.ABORT,
                    task_state=self.task_state,
                    target_object=ObjectTarget.NONE,
                    reason="Human withdrew from workspace; aborting preparation and retracting",
                    confidence=prediction.confidence,
                    uncertainty=prediction.uncertainty,
                    threshold_used=self.confidence_threshold,
                    stability_count=self._stability_count,
                    planner_status=planner_status,
                    safety_status=safety_status,
                )

            return CollaborationDecision(
                timestamp=prediction.timestamp,
                decision=RobotDecisionType.PREPARE_HANDOVER
                if self.task_state in {RobotTaskState.TRANSPORTING, RobotTaskState.HOLDING_HANDOVER}
                else RobotDecisionType.RETRIEVE_COMPONENT,
                task_state=self.task_state,
                target_object=self.active_target,
                reason=f"Executing active collaboration for {self.active_target.value} ({self.task_state.value})",
                confidence=prediction.confidence,
                uncertainty=prediction.uncertainty,
                threshold_used=self.confidence_threshold,
                stability_count=self._stability_count,
                planner_status=planner_status,
                safety_status=safety_status,
            )

        if self.task_state in {RobotTaskState.RETRACTING, RobotTaskState.RECOVERING}:
            return CollaborationDecision(
                timestamp=prediction.timestamp,
                decision=RobotDecisionType.WAIT,
                task_state=self.task_state,
                target_object=ObjectTarget.NONE,
                reason="Returning manipulator safely to home posture",
                confidence=prediction.confidence,
                uncertainty=prediction.uncertainty,
                threshold_used=self.confidence_threshold,
                stability_count=0,
                planner_status=planner_status,
                safety_status=safety_status,
            )

        # Idle / Observing gating logic
        if prediction.is_ambiguous or prediction.predicted_action == ActionLabel.AMBIGUOUS_OR_UNKNOWN:
            self._stability_count = 0
            self._candidate_target = ObjectTarget.NONE
            self.task_state = RobotTaskState.OBSERVING
            return CollaborationDecision(
                timestamp=prediction.timestamp,
                decision=RobotDecisionType.OBSERVE,
                task_state=self.task_state,
                target_object=ObjectTarget.NONE,
                reason=f"Ambiguous or unfamiliar motion (uncertainty={prediction.uncertainty:.2f}, OOD={prediction.ood_score:.2f}); observing without moving",
                confidence=prediction.confidence,
                uncertainty=prediction.uncertainty,
                threshold_used=self.confidence_threshold,
                stability_count=0,
                planner_status=planner_status,
                safety_status=safety_status,
            )

        if prediction.uncertainty > self.max_uncertainty_threshold:
            self._stability_count = 0
            self.task_state = RobotTaskState.OBSERVING
            return CollaborationDecision(
                timestamp=prediction.timestamp,
                decision=RobotDecisionType.WAIT,
                task_state=self.task_state,
                target_object=prediction.target_object,
                reason=f"Uncertainty {prediction.uncertainty:.2f} exceeds threshold {self.max_uncertainty_threshold:.2f}; waiting for clearer evidence",
                confidence=prediction.confidence,
                uncertainty=prediction.uncertainty,
                threshold_used=self.confidence_threshold,
                stability_count=0,
                planner_status=planner_status,
                safety_status=safety_status,
            )

        if effective_conf < self.confidence_threshold or effective_margin < self.min_margin:
            self._stability_count = 0
            self.task_state = RobotTaskState.OBSERVING
            return CollaborationDecision(
                timestamp=prediction.timestamp,
                decision=RobotDecisionType.OBSERVE,
                task_state=self.task_state,
                target_object=prediction.target_object,
                reason=f"Insufficient confidence ({effective_conf:.2f} < {self.confidence_threshold:.2f}) or margin ({effective_margin:.2f}); observing",
                confidence=prediction.confidence,
                uncertainty=prediction.uncertainty,
                threshold_used=self.confidence_threshold,
                stability_count=0,
                planner_status=planner_status,
                safety_status=safety_status,
            )

        if prediction.predicted_action not in PROACTIVE_ACTIONS:
            self._stability_count = 0
            self.task_state = RobotTaskState.OBSERVING
            return CollaborationDecision(
                timestamp=prediction.timestamp,
                decision=RobotDecisionType.WAIT,
                task_state=self.task_state,
                target_object=prediction.target_object,
                reason=f"Predicted action '{prediction.predicted_action.value}' requires no proactive retrieval",
                confidence=prediction.confidence,
                uncertainty=prediction.uncertainty,
                threshold_used=self.confidence_threshold,
                stability_count=0,
                planner_status=planner_status,
                safety_status=safety_status,
            )

        avail, avail_reason = self._is_object_assistable(prediction.target_object, scene)
        if not avail or target_prob < self.target_confidence_threshold:
            self._stability_count = 0
            self.task_state = RobotTaskState.OBSERVING
            return CollaborationDecision(
                timestamp=prediction.timestamp,
                decision=RobotDecisionType.WAIT,
                task_state=self.task_state,
                target_object=prediction.target_object,
                reason=f"Target gate blocked: {avail_reason} (target_prob={target_prob:.2f})",
                confidence=prediction.confidence,
                uncertainty=prediction.uncertainty,
                threshold_used=self.confidence_threshold,
                stability_count=0,
                planner_status=planner_status,
                safety_status=safety_status,
            )

        # Temporal stability filter across consecutive ticks
        if prediction.target_object == self._candidate_target:
            self._stability_count += 1
        else:
            self._candidate_target = prediction.target_object
            self._stability_count = 1

        if self._stability_count < self.stability_ticks:
            self.task_state = RobotTaskState.OBSERVING
            return CollaborationDecision(
                timestamp=prediction.timestamp,
                decision=RobotDecisionType.OBSERVE,
                task_state=self.task_state,
                target_object=prediction.target_object,
                reason=f"Accumulating temporal consistency ({self._stability_count}/{self.stability_ticks}) for {prediction.target_object.value}",
                confidence=prediction.confidence,
                uncertainty=prediction.uncertainty,
                threshold_used=self.confidence_threshold,
                stability_count=self._stability_count,
                planner_status=planner_status,
                safety_status=safety_status,
            )

        if not allow_new_dispatch:
            self._stability_count = 0
            self.task_state = RobotTaskState.IDLE
            return CollaborationDecision(
                timestamp=prediction.timestamp,
                decision=RobotDecisionType.WAIT,
                task_state=self.task_state,
                target_object=ObjectTarget.NONE,
                reason="Scenario horizon completed; holding safe standby",
                confidence=prediction.confidence,
                uncertainty=prediction.uncertainty,
                threshold_used=self.confidence_threshold,
                stability_count=0,
                planner_status=planner_status,
                safety_status=safety_status,
            )

        # Trigger proactive collaboration!
        self.active_target = prediction.target_object
        self.task_state = RobotTaskState.PLANNING
        decision_type = (
            RobotDecisionType.PREPARE_HANDOVER
            if prediction.predicted_action in {ActionLabel.REQUEST_ASSISTANCE, ActionLabel.HAND_OVER_OBJECT}
            else RobotDecisionType.RETRIEVE_COMPONENT
        )
        return CollaborationDecision(
            timestamp=prediction.timestamp,
            decision=decision_type,
            task_state=self.task_state,
            target_object=self.active_target,
            reason=f"High-confidence stable prediction ({prediction.predicted_action.value} -> {self.active_target.value}, conf={prediction.confidence:.2f}, unc={prediction.uncertainty:.2f}); dispatching motion plan",
            confidence=prediction.confidence,
            uncertainty=prediction.uncertainty,
            threshold_used=self.confidence_threshold,
            stability_count=self._stability_count,
            planner_status="requested",
            safety_status=safety_status,
        )
