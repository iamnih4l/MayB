export interface ObjectState {
  name: string;
  position: [number, number, number];
  orientation: [number, number, number, number];
  velocity: [number, number, number];
  is_held_by_human: boolean;
  is_held_by_robot: boolean;
  on_platform: boolean;
  in_handover_zone: boolean;
  in_tool_container: boolean;
}

export interface SceneState {
  timestamp: number;
  step_index: number;
  robot_qpos: number[];
  robot_qvel: number[];
  gripper_opening: number;
  ee_pose: {
    position: [number, number, number];
    quaternion: [number, number, number, number];
  };
  ee_velocity: [number, number, number];
  objects: Record<string, ObjectState>;
  human_robot_min_distance_m: number;
  contact_events: string[];
  joint_link_positions: Record<string, [number, number, number]>;
}

export interface HumanState {
  timestamp: number;
  frame_index: number;
  person_id: string;
  source: "simulation" | "webcam";
  keypoints: Record<string, [number, number, number]>;
  hand_position: {
    right: [number, number, number];
    left: [number, number, number];
  };
  body_orientation: {
    yaw_rad: number;
    pitch_rad: number;
    gaze_x: number;
    gaze_y: number;
    gaze_z: number;
  };
  joint_velocities: Record<string, [number, number, number]>;
  object_distances: Record<string, number>;
  object_interactions: Array<{
    object: string;
    type: string;
    distance_m: number;
    approach_speed_m_s?: number;
  }>;
  tracking_confidence: number;
  occluded_joints: string[];
  gesture?: string;
  aim_target?: string;
  locked_target?: string | null;
}

export interface IntentionPrediction {
  timestamp: number;
  model_name: string;
  predicted_action: string;
  target_object: string;
  action_probabilities: Record<string, number>;
  target_probabilities: Record<string, number>;
  top_k_actions: Array<{ action: string; probability: number }>;
  prediction_horizon_seconds: number;
  confidence: number;
  uncertainty: number;
  epistemic_uncertainty: number;
  aleatoric_uncertainty: number;
  ood_score: number;
  is_ambiguous: boolean;
  inference_latency_ms: number;
}

export interface SafetyValidationResult {
  timestamp: number;
  is_safe: boolean;
  estop_active: boolean;
  human_separation_m: number;
  speed_scale: number;
  violations: string[];
  recommended_recovery: string;
}

export interface CollaborationDecision {
  timestamp: number;
  decision: string;
  task_state: string;
  target_object: string;
  reason: string;
  confidence: number;
  uncertainty: number;
  threshold_used: number;
  stability_count: number;
  planner_status: string;
  safety_status: SafetyValidationResult;
}

export interface GroundTruthRecord {
  timestamp: number;
  scenario_id: string;
  actor_id: string;
  current_action: string;
  upcoming_action: string;
  upcoming_target: string;
  time_to_action_sec: number;
  is_ambiguous_phase: boolean;
}

export interface TelemetryFrame {
  timestamp: number;
  scenario_id: string;
  status: "idle" | "running" | "paused" | "completed" | "estop";
  sim_time_sec: number;
  scene: SceneState;
  human: HumanState;
  prediction: IntentionPrediction | null;
  decision: CollaborationDecision | null;
  ground_truth: GroundTruthRecord | null;
  metrics_snapshot: Record<string, number>;
}

export interface HealthInfo {
  status: string;
  mode: string;
  ros2_namespace: string;
  active_model: string;
  checkpoint_loaded: boolean;
  available_models: string[];
  webcam_active: boolean;
  scenarios: Record<string, { title: string; description: string }>;
  thresholds: {
    confidence_threshold: number;
    max_uncertainty_threshold: number;
    stability_ticks: number;
  };
}
