# MayB Development Log

This log records implemented subsystems, verification runs, test results, and known environment constraints throughout MayB's engineering lifecycle.

---

## Phase 1 — Environment Inspection & Architecture Design
- Inspected Windows 11 host (`Python 3.12.7`, `16` logical CPUs, `15.73 GB` RAM, `NVIDIA GeForce RTX 3060 Laptop GPU`, `Node.js v23.0.0`).
- Created isolated virtual environment `.venv` and installed `mujoco 4.1.0`, `robot_descriptions 3.4.0`, `torch 2.15.0`, `scipy 1.18.1`, `pandas 3.1.2`, `scikit-learn 1.9.1`, `matplotlib 3.11.2`, `opencv-python 5.1.0`, `mediapipe 1.3.0`, `fastapi 0.165.2`, `uvicorn 0.56.0`, `websockets 17.4`, `pydantic 2.14.4`, `pytest 9.2.0`.
- Authored `docs/architecture.md`, `docs/research_methodology.md`, `docs/safety.md`, `docs/installation.md`, `configs/mayb_default.yaml`, and `scripts/inspect_env.py`.

## Phase 2 — Physics Simulation & 7-DOF Robotics Control
- Vendored Apache-2.0 Franka Emika Panda MJCF & mesh assets (`models/robots/franka_emika_panda/`).
- Built collaborative workstation MJCF compiler (`src/simulation/workstation_mjcf.py`) with gravity (`-9.81 m/s²`), table, handover zone, interactive rigid bodies (`red_component`, `blue_component`, `screwdriver`, `tool_container`, `assembly_platform`), and 9 articulated human mocap bodies.
- Implemented exact MuJoCo FK, geometric Jacobians, Damped Least Squares 7-DOF IK (`src/simulation/kinematics.py`), bidirectional `RRTConnectPlanner` with shortcutting & minimum-jerk resampling (`src/simulation/motion_planner.py`), and `MayBMujocoSimulator` (`src/simulation/mujoco_env.py`).
- Verified MuJoCo simulation & physical pick-and-transport to handover zone via `tests/simulation/test_mujoco_kinematics_and_manipulation.py`.

## Phase 3 & 4 — Human Collaborator & Causal Perception
- Implemented Flash–Hogan minimum-jerk articulated upper-body `HumanAvatarModel` and 5 non-leaking collaborative scenarios (`src/simulation/human_avatar.py`, `src/simulation/scenarios.py`).
- Implemented `PerceptionEngine` with EMA temporal smoothing and occlusion hold (`src/perception/tracker.py`), causal `70-D` feature extraction + `TemporalWindowBuffer` (`src/perception/features.py`), and optional privacy-preserving local webcam tracker (`src/perception/webcam_tracker.py`).

## Phase 5 — Dataset Generation, Training & Uncertainty Calibration
- Generated actor-disjoint splits (`train: 13,673`, `val: 2,793`, `test: 3,418` windows across 12 actors).
- Trained and temperature-calibrated `GRUIntentionModel` (`91.11%` test Top-1, `88.78%` F1), `TCNIntentionModel` (`91.28%` test Top-1, `89.52%` F1), and `SpatioTemporalTransformer` (`91.43%` test Top-1, `89.10%` F1, `0.0172` ECE, `0.1717 s` TTA MAE) with MC Dropout + Mahalanobis/p95 OOD detector.
- Implemented Assembly101 and EPIC-KITCHENS-100 metadata adapters (`src/prediction/dataset_adapters.py`).

## Phase 6 & 7 — Decision Engine, Orchestrator & Independent Safety
- Implemented uncertainty-aware `CollaborationDecisionEngine` (`src/decision/collaboration_manager.py`) with warm-up gating, temporal consistency filter, and intention-reversal replanning.
- Implemented independent `SafetySupervisor` (`src/safety/supervisor.py`) with ISO/TS 15066 separation monitoring, workspace bounds, joint/velocity/acceleration checks, E-stop, and recovery.
- Resolved closed-loop trajectory queue synchronization during slow-zone scaling, tabletop grasp clearance margins (`ee_z` vs fingertip pad height), and handover zone spatial separation (`[0.48, 0.0, 0.56]`).
- Connected full closed-loop `MayBOrchestrator` (`src/collaboration/orchestrator.py`) driving MuJoCo from live trained model predictions.

## Phase 8 — ROS 2 Workspace, FastAPI Backend & React/Three.js Dashboard
- Implemented `ros2_ws/src/` (`mayb_interfaces`, `mayb_description`, `mayb_perception`, `mayb_prediction`, `mayb_robot_control`, `mayb_simulation`, `mayb_bringup`) and `docker/Dockerfile.ros2`.
- Built FastAPI + WebSocket backend (`src/monitoring/server.py`) and React + TypeScript + Vite + Tailwind + Three.js Research Console (`dashboard/dist/`) incorporating 21st.dev `StatusBadge` patterns.

## Phase 9 & 10 — Research Evaluation & Full Validation
- Evaluated baselines, neural models, lead-time horizons, ablations, and closed-loop 5-scenario MuJoCo benchmarks (`scripts/evaluate_research.py` → `experiments/evaluation_report.json`, `experiments/scenario_benchmarks.json`, `docs/experiments.md`).
- Closed-loop 5/5 scenarios passed (`100%` success rate, `0` false anticipations, `0` nominal safety interventions).
- **Known Limitations**: ROS 2 Jazzy + MoveIt 2 + Gazebo Harmonic nodes are syntax-checked on Windows and require Docker/Ubuntu 24.04 for full `colcon build` / `ros2 launch` runtime execution.
