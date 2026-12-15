# AURA Technical Architecture

## 1. System Overview

**AURA (Anticipatory Understanding for Robotic Assistance)** implements a closed-loop anticipatory human-robot collaboration architecture:

```
PREDICT -> UNDERSTAND -> ANTICIPATE -> PLAN -> COLLABORATE
```

Unlike reactive robotics pipelines that wait for explicit commands or physical trigger completion, AURA continuously extracts spatiotemporal human kinematic and object-relational evidence from partial observations, produces calibrated probabilistic predictions with epistemic and aleatoric uncertainty estimates, gates robotic action through an uncertainty-aware collaboration policy, plans collision-free 7-DOF trajectories in joint space, validates safety independently, and executes torque/position-controlled motion in a rigid-body MuJoCo physics simulator (with a parallel ROS 2 Jazzy + MoveIt 2 + Gazebo Harmonic workspace).

## 2. End-to-End Pipeline

```mermaid
flowchart TD
    H["Simulated Human Scenario Engine\nor Optional Live Webcam (MediaPipe)"] --> P["Human & Object Perception\n(src/perception)"]
    P --> F["Causal Behavioural Feature Extractor\n(Sliding Window W=30, Zero Future Leakage)"]
    F --> M["Temporal Intention Prediction\n(GRU / TCN / Spatio-Temporal Transformer)"]
    M --> U["Probabilistic Uncertainty & Calibration\n(Entropy, Margin, MC Dropout, OOD Energy, Temp Scaling)"]
    U --> D["Collaboration Decision Engine\n(Hysteresis Filter, Task State Machine, Replan Policy)"]
    D --> MP["7-DOF Motion Planner\n(FK, DLS IK, RRT-Connect, Quintic Trajectory)"]
    MP --> S["Independent Safety Supervisor\n(Workspace, Joint/Vel/Acc Limits, ISO/TS 15066 Separation, E-Stop)"]
    S --> SIM["MuJoCo Rigid-Body Physics Simulation\n(Franka Emika Panda 7-DOF + Gripper + Human Avatar + Objects)"]
    SIM --> P
    P -.-> MON["Monitoring & Experimentation\n(FastAPI + WebSocket Telemetry + React/Three.js Console)"]
    U -.-> MON
    D -.-> MON
    S -.-> MON
    SIM -.-> MON
```

## 3. Host Environment & Dependency Matrix

| Subsystem | Native Host Runtime (Windows 11 / Python 3.12) | Linux / Docker / WSL2 ROS 2 Runtime | Rationale |
|---|---|---|---|
| Physics Simulator | `mujoco >= 3.2` + `robot_descriptions` (`panda_mj_description`) | Gazebo Harmonic (`gz-sim`) + `ros_gz_bridge` | Native prebuilt Windows x64 wheel with full rigid-body dynamics, gravity, contact friction, and Franka Panda 7-DOF + gripper; Gazebo Harmonic for ROS 2 Jazzy |
| Kinematics & Planning | Custom 7-DOF MuJoCo FK + Damped Least Squares IK + RRT-Connect + Quintic C-Space Trajectories | MoveIt 2 (`moveit_ros_planning_interface`, OMPL) + `ros2_control` | True collision-checked joint-space planning without hardcoded joint keyframes on both runtimes |
| Human Perception | Simulated upper-body keypoint stream + optional OpenCV/MediaPipe webcam tracker | `aura_perception` ROS 2 Python node (`rclpy`) | Deterministic physics-coupled human simulation + optional privacy-preserving local webcam mode |
| Intention ML Engine | PyTorch 2.x (GRU, TCN, Spatio-Temporal Transformer) + Scikit-Learn calibration | `aura_prediction` ROS 2 node sharing `src/prediction` | Causal observation windows, zero scenario label leakage, probabilistic uncertainty |
| Safety Supervisor | Independent `SafetySupervisor` module gating all joint commands | `aura_robot_control` safety monitor in `/sim/aura` namespace | Strict boundary separation: ML outputs never bypass physical/kinematic safety checks |
| Backend & UI | FastAPI + WebSockets + React 18 + TypeScript + Vite + Tailwind + Three.js | Connects via FastAPI WebSocket bridge | Real-time telemetry, 3D workstation digital twin, scenario & experiment control |

## 4. Scientific Non-Leakage & Boundary Guarantees

1. **Strict Causal Observation Windows**: Feature extraction (`src/perception/features.py`) computes normalized upper-body poses, hand velocities/accelerations, object distances, approach rates, gaze-to-object alignments, and *already-completed* physical placement states strictly from timestamps $\le t$.
2. **No Ground-Truth Leakage**: Scenario IDs, actor goal scripts, and future action labels live inside `HumanScenarioEngine._ground_truth_state` and are exposed *only* to `src/evaluation/` after inference. Neither `PerceptionEngine`, `IntentionPredictor`, nor `CollaborationDecisionEngine` ever reads ground-truth targets.
3. **Simulation-Only Control Namespace**: All robot control messages and ROS 2 topics are scoped under `/sim/aura/*`; no physical robot hardware driver is included or exposed.
4. **Independent Safety Isolation**: `SafetySupervisor.validate_command(...)` inspects raw physical robot state, human proximity, workspace AABBs, joint limits, velocity/acceleration bounds, and active E-stop flags independently of prediction confidence.

## 5. Technical Risk Assessment & Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Native Windows lacks `rclpy` / Gazebo / MoveIt 2 | Cannot run `ros2 launch` directly on Windows without WSL2/Docker | Deliver a dual-runtime architecture: full executable MuJoCo + 7-DOF RRT-Connect + DLS IK runtime on Windows AND complete ROS 2 Jazzy + MoveIt 2 + Gazebo Harmonic workspace (`ros2_ws/`) + Dockerfile |
| Host RAM pressure (15.7 GB total, ~2–4 GB available during multi-app sessions) | Large ML batches or heavy meshes could cause memory contention | Keep model footprints compact (~150k–400k params), stream telemetry at 20 Hz via bounded ring buffers, and avoid oversized GPU downloads when CPU training finishes in seconds |
| Model overfitting to 5 fixed demonstration scripts | Invalidates generalization claims | Procedural multi-actor synthetic generator with randomized layouts, movement speeds, pauses, noise, occlusions, and intention reversals; strict actor/session train-val-test splits |
| Premature / jittery robot triggers on ambiguous human motion | Unsafe or erratic robot motion | Multi-factor gating: calibrated confidence $\ge \theta_c$, normalized entropy $\le \theta_u$, top-2 probability margin $\ge \theta_m$, and $k$-tick temporal hysteresis + continuous replan/abort on intention reversal |
