<div align="center" id="project-aura-top">

# Project AURA
### Anticipatory Understanding for Robotic Assistance

*Closed-loop anticipatory human-robot collaboration powered by causal temporal deep learning, calibrated uncertainty, 7-DOF collision-free motion planning, and real-time MuJoCo physics.*

[![Runtime](https://img.shields.io/badge/Simulation-MuJoCo_4.1_+_7--DOF_Panda-0ea5e9?style=for-the-badge)](configs/aura_default.yaml)
[![ML](https://img.shields.io/badge/PyTorch-SpatioTemporal_Transformer-6366f1?style=for-the-badge)](src/prediction/models.py)
[![ROS2](https://img.shields.io/badge/ROS_2-Jazzy_+_MoveIt_2_+_Gazebo-10b981?style=for-the-badge)](ros2_ws/src/aura_bringup/launch/aura_sim.launch.py)
[![UI](https://img.shields.io/badge/Console-FastAPI_+_React_+_Three.js-f59e0b?style=for-the-badge)](dashboard/src/App.tsx)
[![Safety](https://img.shields.io/badge/Mode-Simulation_Only_%2Fsim%2Faura-ef4444?style=for-the-badge)](docs/safety.md)

**Explore:**
[Why AURA?](#why-aura) ·
[Quick-Start Selector](#quick-start) ·
[Interactive Challenge](#interactive-quiz) ·
[How It Works](#how-it-works) ·
[5 Scenarios](#scenarios) ·
[Results & Plots](#results) ·
[API & Dashboard](#console-api) ·
[ROS 2](#ros2) ·
[FAQ](#faq) ·
[Docs](#docs)

</div>

---

```text
PREDICT  ──▶  UNDERSTAND  ──▶  ANTICIPATE  ──▶  PLAN  ──▶  COLLABORATE
```

> [!IMPORTANT]
> **Scientific & Safety Boundary**
> 1. **No "Mind Reading":** AURA never reads private intent or future scenario scripts. Every prediction uses strictly causal evidence at or before time $t$ — upper-body kinematics, gaze direction, hand velocity/acceleration, spatial proximity to objects, and observable workstation state.
> 2. **Uncertainty Knows When to Wait:** A confident-looking neural network guess is never blindly trusted. AURA gates actions using post-hoc **Temperature Scaling**, **MC Dropout** epistemic variance, **Mahalanobis/OOD** scoring, and a **temporal stability filter**. When evidence is ambiguous or out-of-distribution, the robot stays still.
> 3. **Simulation-Only Safety Firewall:** AURA runs exclusively under `AURA_ENV=simulation` (`/sim/aura/*`) with no physical hardware drivers loaded. The [`SafetySupervisor`](src/safety/supervisor.py) sits strictly downstream of planning and cannot be bypassed by high ML confidence.

---

<a id="why-aura"></a>
## 💡 Why AURA? (In 30 Seconds)

Traditional collaborative robots are **reactive**: they wait for a human to finish an action, press a button, or give an explicit command before starting to move. That creates awkward pauses and bottlenecks in shared assembly work.

**AURA tests a different paradigm:** *Can a robot watch how a person naturally moves and interacts at a shared table, form calibrated probability estimates over what action is about to happen $0.2\text{–}3.0\text{ s}$ ahead, and proactively prepare or withhold help safely inside a real physics simulator?*

| Dimension | Conventional Reactive Cobot | Project AURA (Anticipatory) |
|---|---|---|
| **When does it act?** | After explicit trigger or task completion | $0.2\text{–}2.2\text{ s}$ before onset when evidence is clear |
| **How are predictions represented?** | Binary command or fixed state label | Calibrated distribution over 9 actions + 6 targets + horizon (s) |
| **What if the human hesitates?** | False triggers or rigid timeouts | High entropy / low top-2 margin → robot **waits & observes** |
| **What if the human changes mind?** | Executes stale scripted animation | Detects target reversal in 2 ticks → **cancels & replans** via RRT-Connect |
| **How is motion executed?** | Hardcoded keyframes | Live 7-DOF DLS IK + bidirectional RRT-Connect + MuJoCo dynamics |
| **Who enforces safety?** | Scripted speed caps | Independent downstream ISO/TS 15066 [`SafetySupervisor`](src/safety/supervisor.py) |

---

<a id="quick-start"></a>
## 🚀 Choose Your Starting Track

Pick what you want to do first and expand the corresponding guide:

<details open>
<summary><strong>Track A — Launch the Live 3D Physics Simulation & Research Console (Recommended First Try)</strong></summary>

1. **First-time setup (Windows PowerShell):**
   ```powershell
   .\scripts\install.ps1
   ```
   <details>
   <summary>Prefer manual step-by-step setup (Linux / macOS / custom venv)?</summary>

   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\python.exe -m pip install --upgrade pip && .venv\Scripts\python.exe -m pip install -e ".[dev]"
   # Linux/macOS: source .venv/bin/activate && pip install --upgrade pip && pip install -e ".[dev]"

   cd dashboard && npm install && npm run build && cd ..
   python scripts/verify_deps.py
   ```
   </details>

2. **Start the unified backend + 3D workstation console:**
   ```powershell
   .venv\Scripts\python.exe scripts/launch_aura.py
   ```
   Open **`http://127.0.0.1:8000`** in your browser.

3. **Try this 60-second interactive tour inside the Console:**
   - Select **`Scenario 01 — Anticipatory Object Handover`** and click **Start** — watch the Three.js 3D twin update at 20 Hz as the human reaches, the `SpatioTemporalTransformer` locks onto the target object, the stability counter reaches `3/3`, and the 7-DOF Franka Panda physically picks up and presents the component in the handover zone (`[0.48, 0.0, 0.56]`).
   - Switch live between **`Scenario 03 — Ambiguous Intention`** (robot holds position with `OBSERVE`) and **`Scenario 04 — Intention Reversal`** (watch `REPLAN` cancel mid-motion).
   - Drag the **Confidence Threshold**, **Uncertainty Threshold**, or **Stability Ticks** sliders, or swap models live (`st_transformer` ↔ `tcn` ↔ `gru`).
   - Click the top-right red **E-STOP** button mid-reach to verify the independent safety supervisor freezes commands immediately.
   - Switch to the **Research Analytics** tab to inspect held-out metrics, ablations, and trigger live closed-loop benchmarks.

</details>

<details>
<summary><strong>Track B — Run the Headless 5-Scenario Closed-Loop Demo (No Browser Needed)</strong></summary>

Executes all 5 scenarios end-to-end inside MuJoCo using the calibrated [st_transformer_best.pt](models/checkpoints/st_transformer_best.pt) checkpoint and prints live telemetry metrics:

```powershell
.venv\Scripts\python.exe scripts/run_demo.py
```

</details>

<details>
<summary><strong>Track C — Regenerate Actor-Disjoint Data, Retrain Models & Run All Benchmarks</strong></summary>

1. **Generate `train`/`val`/`test` datasets (`actor_00–07`, `08–09`, `10–11`) & train GRU, TCN, and SpatioTemporalTransformer:**
   ```powershell
   .venv\Scripts\python.exe scripts/train_models.py
   ```
   *(Pass `--skip-existing` to reuse existing checkpoints/datasets if already generated.)*

2. **Run offline test benchmarks, lead-time evaluation, feature ablations, and closed-loop scenario trials:**
   ```powershell
   .venv\Scripts\python.exe scripts/evaluate_research.py
   ```
   Outputs update [`experiments/evaluation_report.json`](experiments/evaluation_report.json), [`experiments/scenario_benchmarks.json`](experiments/scenario_benchmarks.json), and [`experiments/plots/`](experiments/plots/).

</details>

<details>
<summary><strong>Track D — Verify Installation & Run the Complete Automated Test Suite</strong></summary>

```powershell
.venv\Scripts\python.exe scripts/inspect_env.py
.venv\Scripts\python.exe scripts/verify_deps.py
.\scripts\run_tests.ps1
# Equivalent direct command:
.venv\Scripts\python.exe -m pytest tests/unit tests/simulation tests/integration tests/end_to_end -v
```

Latest verified suite run: **24 passed, 0 failed, 0 skipped** across unit, MuJoCo physics manipulation, FastAPI/WebSocket integration, and full 5-scenario end-to-end tests.

</details>

<details>
<summary><strong>Track E — Launch Full ROS 2 Jazzy + MoveIt 2 + Gazebo Harmonic Stack (Ubuntu 24.04 / Docker)</strong></summary>

Because Windows 11 does not run native `rclpy`, MoveIt 2, or Gazebo Harmonic binaries, AURA packages the complete ROS 2 Jazzy workspace inside [`docker/`](docker/) alongside [`ros2_ws/src/`](ros2_ws/src/):

```bash
docker compose -f docker/docker-compose.ros2.yml up --build
```

Inside the container (or native Ubuntu 24.04 with ROS 2 Jazzy sourced):

```bash
cd ros2_ws
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
source install/setup.bash
ros2 launch aura_bringup aura_sim.launch.py scenario_id:=scenario_01_anticipatory_handover
```

</details>

<details>
<summary><strong>Track F — Try Optional Privacy-Preserving Local Webcam Perception</strong></summary>

AURA works deterministically without a camera, or you can toggle **Webcam Perception** directly in the dashboard (or via `POST /api/config/update` with `{"webcam_enabled": true}`):
- Uses local **OpenCV + MediaPipe** (`src/perception/webcam_tracker.py`).
- **Zero video retention:** `retain_camera_footage: false` in [`configs/aura_default.yaml`](configs/aura_default.yaml), and no cloud transmission occurs.

</details>

---

<a id="interactive-quiz"></a>
## 🎯 Think Like AURA: Interactive Scenario Quiz

Before reading the math, test your intuition on what an anticipatory collaborator *should* do. Click each prompt to reveal how AURA actually resolves it in MuJoCo:

<details>
<summary><strong>Puzzle 1: Human pauses assembly, gazes toward the orange screwdriver, and begins accelerating their right wrist along that vector. Move or Wait?</strong></summary>

- **Observable Evidence:** `vel_align` and `gaze_align` toward `screwdriver` climb while distance `r_dist` decreases across the 30-frame window.
- **AURA Prediction:** Proactive action mass rises above `confidence_threshold = 0.68`, top-2 probability margin exceeds `min_margin = 0.18`, target probability $\ge 0.72$, and normalized uncertainty stays low (`mean ≈ 0.21` in Scenario 01).
- **Decision (`CollaborationDecisionEngine`):** Candidate target holds steady for `stability_ticks = 3` → **`RETRIEVE_COMPONENT`** → RRT-Connect plans collision-free approach → Panda grasps `screwdriver` (`try_grasp_object`) and delivers it to `handover_zone = [0.48, 0.0, 0.56]`.

</details>

<details>
<summary><strong>Puzzle 2: Human hand drifts slowly at mid-height, oscillating slightly between the red component and screwdriver while pausing 42% of the segment. Move or Wait?</strong></summary>

- **Observable Evidence:** Low wrist velocity, oscillating approach rate, and divided gaze/velocity alignment (`Scenario 03 — Ambiguous Intention`).
- **AURA Prediction:** Competing hypotheses dilute top-2 margin (`< 0.18`) or classify directly as `ambiguous_or_unknown`.
- **Decision (`CollaborationDecisionEngine`):** Stability counter resets to `0` → **`OBSERVE`**. In benchmark trials, AURA achieved **`100.0%` ambiguous hold rate**, **`0` proactive dispatches**, and **`0` false anticipations**.

</details>

<details>
<summary><strong>Puzzle 3: Robot already committed to retrieving the red component and is descending to pre-grasp — then the human sharply pivots right toward the screwdriver! What happens?</strong></summary>

- **Observable Evidence:** Wrist decelerates and rotates along a curvilinear arc toward `screwdriver` (`ActionLabel.CHANGE_TARGET_OBJECT` in `Scenario 04 — Intention Reversal`).
- **AURA Prediction:** Target probability shifts decisively to `screwdriver` with `confidence >= 0.88 * confidence_threshold`, `target_prob >= 0.90 * target_confidence_threshold`, and `uncertainty <= 0.52`.
- **Decision (`CollaborationDecisionEngine`):** Once the new target persists for **`2` consecutive ticks** while in `PLANNING`, `MOVING_TO_PREGRASP`, or `GRASPING`, AURA issues **`REPLAN`**, clears the active trajectory queue, synchronizes velocity continuity, replans via RRT-Connect, and hands over `screwdriver`.

</details>

<details>
<summary><strong>Puzzle 4: Model is 99% confident on a test frame, EXCEPT the human's elbow steps within 0.20 m of the Panda link surface — OR the trajectory traces unseen overhead arcs with 65% keypoint occlusion! Move or Wait?</strong></summary>

- **Case 4A (Close Proximity):** Prediction confidence is irrelevant. The independent [`SafetySupervisor`](src/safety/supervisor.py) enforces `min_human_separation_m = 0.24 m`, immediately setting `speed_scale = 0.0` (`SAFETY_HOLD` / `ABORT`) until separation recovers (`> 0.24 m`), after which the robot enters `RECOVERING` smoothly to `home_qpos`.
- **Case 4B (Unfamiliar / Occluded Arcs — `Scenario 05`):** Penultimate feature embedding exceeds train Mahalanobis/p95 OOD threshold (`max OOD = 3.7377`) and MC Dropout variance spikes (`mean uncertainty = 0.6156 > 0.52`). The gate outputs **`WAIT` / `OBSERVE`** with `0` proactive dispatches.

</details>

---

<a id="how-it-works"></a>
## ⚙️ How AURA Works Under the Hood

### End-to-End Closed-Loop Pipeline

```mermaid
flowchart TD
    H["Human Trajectory Generator or Local Webcam\n(12 Disjoint Actors / OpenCV + MediaPipe)"] --> P["PerceptionEngine\n(EMA Smoothing & Occlusion Hold)"]
    P --> F["Causal Feature Extractor\n(30 x 70-D Sliding Window, Zero Future Leakage)"]
    F --> M["Temporal Intention Model\n(SpatioTemporalTransformer / TCN / GRU)"]
    M --> U["Calibration & Uncertainty Estimator\n(Temp Scaling + MC Dropout + Mahalanobis OOD)"]
    U --> D["CollaborationDecisionEngine\n(Confidence, Margin, Entropy & 3-Tick Stability Gate)"]
    D --> MP["7-DOF Motion Planner\n(MuJoCo FK, DLS IK, RRT-Connect, Min-Jerk)"]
    MP --> S["Independent SafetySupervisor\n(ISO/TS 15066 SSM, Bounds, Joint/Vel/Acc, E-Stop)"]
    S --> SIM["MuJoCo 4.1 Physics Simulator\n(Franka Emika Panda + Gripper + 5 Objects)"]
    SIM --> P
    P -.-> MON["FastAPI + 20 Hz WebSocket + Three.js Console"]
    U -.-> MON
    D -.-> MON
    S -.-> MON
    SIM -.-> MON
```

### Collaboration & Safety State Machine

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> OBSERVING: "Warmup / Ambiguous / Unclear"
    OBSERVING --> IDLE: "Wait Decision"
    OBSERVING --> PLANNING: "Stable Conf >= Threshold (3 Ticks)"
    PLANNING --> MOVING_TO_PREGRASP: "RRT-Connect Path Valid"
    MOVING_TO_PREGRASP --> GRASPING: "Above Target Pre-Grasp"
    GRASPING --> TRANSPORTING: "Finger Grasp Success"
    TRANSPORTING --> HOLDING_HANDOVER: "Handover Zone Reached"
    HOLDING_HANDOVER --> RETRACTING: "Human Hand Proximal / Timeout"
    RETRACTING --> IDLE: "Home Posture Reached"

    PLANNING --> REPLANNING: "Target Reversal (2 Ticks)"
    MOVING_TO_PREGRASP --> REPLANNING: "Target Reversal (2 Ticks)"
    GRASPING --> REPLANNING: "Target Reversal (2 Ticks)"
    REPLANNING --> MOVING_TO_PREGRASP: "New RRT-Connect Plan"

    IDLE --> SAFETY_HOLD: "Safety Violation (< 0.24m)"
    MOVING_TO_PREGRASP --> SAFETY_HOLD: "Safety Violation"
    TRANSPORTING --> SAFETY_HOLD: "Safety Violation"
    SAFETY_HOLD --> RECOVERING: "Hazard Cleared"
    RECOVERING --> IDLE: "Safe Home Recovery"

    IDLE --> EMERGENCY_STOP: "E-Stop Triggered"
    OBSERVING --> EMERGENCY_STOP: "E-Stop Triggered"
    MOVING_TO_PREGRASP --> EMERGENCY_STOP: "E-Stop Triggered"
    EMERGENCY_STOP --> RECOVERING: "E-Stop Released & Separation Safe"
```

### Expandable Subsystem Deep Dives

<details>
<summary><strong>1. Causal Perception & 70-D Behavioral Feature Vector (<code>src/perception/</code>)</strong></summary>

Every frame at $20\text{ Hz}$ ($\Delta t = 0.05\text{ s}$) is validated into [`HumanState`](src/common/schemas.py) and [`SceneState`](src/common/schemas.py) Pydantic models before entering [`TemporalWindowBuffer`](src/perception/features.py) ($W = 30$ frames = $1.5\text{ s}$).

| Feature Block | Dims | Exact Signals Extracted (Strictly Causal $\le t$) |
|---|---:|---|
| Upper-body keypoints | 24 | Pelvis-relative `(x, y, z)` for 8 joints: `torso`, `head`, `right_shoulder`, `right_elbow`, `right_wrist`, `left_shoulder`, `left_elbow`, `left_wrist` |
| Right wrist kinematics | 6 | `rw_vx`, `rw_vy`, `rw_vz`, `rw_speed`, normalized `rw_acc_norm`, `rw_table_clearance` (`z - 0.42`) |
| Left wrist & bimanual | 6 | `lw_vx`, `lw_vy`, `lw_vz`, `lw_speed`, normalized `lw_acc_norm`, `bimanual_dist` |
| Orientation, gaze & tracking | 7 | `torso_sin_yaw`, `torso_cos_yaw`, `head_pitch`, unit `gaze_x`, `gaze_y`, `gaze_z`, `tracking_confidence` |
| Human–object interaction graph | 25 | For each of the 5 workstation objects (`screwdriver`, `red_component`, `blue_component`, `tool_container`, `assembly_platform`): `r_dist`, `l_dist`, `approach_rate`, `vel_align`, `gaze_align` |
| Observable task state | 2 | `obs_platform_fill_ratio` (parts physically already on platform), `obs_handover_occupied` |
| **Total** | **70** | Zero future frames, zero target IDs, zero scenario labels |

**Prediction Taxonomy:**
- **9 Action Classes (`ActionLabel`):** `reach_for_object`, `pick_up_object`, `place_object`, `hand_over_object`, `request_assistance`, `continue_assembly`, `change_target_object`, `withdraw_away`, `ambiguous_or_unknown`.
- **6 Target Classes (`ObjectTarget`):** `screwdriver`, `red_component`, `blue_component`, `tool_container`, `assembly_platform`, `none`.

</details>

<details>
<summary><strong>2. Temporal Architectures, Calibration & Uncertainty Decomposition (<code>src/prediction/</code>)</strong></summary>

1. **Architectures Implemented & Compared:**
   - **Non-learned baselines (`baselines.py`):** `RandomBaseline`, `MajorityClassBaseline`, `HeuristicKinematicBaseline` (wrist velocity alignment + distance score).
   - **`GRUIntentionModel` (310,801 params):** 2-layer GRU + attention pooling + multi-task heads (action logits, target logits, horizon regression).
   - **`TCNIntentionModel` (409,873 params):** 3-stage causal dilated 1D ResNet + multi-task heads.
   - **`SpatioTemporalTransformer` (537,745 params — default):** Separately encodes the human kinematic stream and a **5-node human-object interaction attention graph**, fuses them across a 3-layer causal Transformer encoder with positional encodings, and outputs multi-task predictions.
2. **Uncertainty & OOD Pipeline (`uncertainty.py`):**
   - **Post-hoc Temperature Scaling:** Action & target temperatures fitted strictly on validation logits (`actor_08..09`).
   - **MC Dropout ($T = 8$ passes):** Computes total predictive entropy $H[\bar{p}]$ and epistemic mutual information $\text{MI} = H[\bar{p}] - \mathbb{E}_t[H(p^{(t)})]$.
   - **OOD Scoring:** Mahalanobis distance and input norm statistics fitted strictly on the training split inflate total uncertainty when an episode deviates sharply from training kinematics.

</details>

<details>
<summary><strong>3. Uncertainty-Aware Decision Gate (<code>src/decision/collaboration_manager.py</code>)</strong></summary>

`CollaborationDecisionEngine.evaluate(...)` refuses premature robot dispatch unless **all** conditions pass simultaneously:

1. **Window Warmup:** `warmup_ready` is true (`>= 8` causal frames observed at episode start).
2. **Not Ambiguous:** `predicted_action != AMBIGUOUS_OR_UNKNOWN` and `not is_ambiguous`.
3. **Uncertainty Bound:** `uncertainty <= max_uncertainty_threshold` (default `0.52`).
4. **Confidence & Top-2 Margin:** `effective_conf >= confidence_threshold` (`0.68`) **and** `effective_margin >= min_margin` (`0.18`). Proactive probability mass aggregation is enabled only when `target_prob >= 0.72` on a proactive action (`reach_for_object`, `request_assistance`, `pick_up_object`, `hand_over_object`, `change_target_object`).
5. **Object Availability:** Target is in `{screwdriver, red_component, blue_component}` and physically not already held by human, not already on `assembly_platform`, and not already sitting in `handover_zone`.
6. **Temporal Hysteresis:** Candidate target must remain consistent for `stability_ticks` (`3` ticks = `150 ms`). Mid-execution target changes require `2` consistent reversal ticks to trigger `REPLAN`.

</details>

<details>
<summary><strong>4. MuJoCo Physics, 7-DOF Kinematics & RRT-Connect Motion Planning (<code>src/simulation/</code>)</strong></summary>

- **Compiler (`workstation_mjcf.py`):** Merges vendored Franka Emika Panda MJCF ([panda.xml](models/robots/franka_emika_panda/panda.xml)) atop pedestal `(0.0, 0.0, 0.42)`, adds explicit `ee_tcp` site between finger pads (`pos="0 0 0.102"`), workstation table (`z = 0.42`), gravity `[0, 0, -9.81]`, `timestep = 0.0025`, `implicitfast` integrator, elliptic friction cones, 5 rigid workstation objects, and 9 articulated human upper-body mocap bodies into [`aura_workstation_generated.xml`](models/robots/aura_workstation_generated.xml).
- **Kinematics & Planning (`kinematics.py`, `motion_planner.py`):** Computes exact MuJoCo FK and geometric Jacobians (`mj_jacSite`), solves 7-DOF IK via Damped Least Squares with nullspace elbow posture regularization toward `home_qpos = [0.0, -0.55, 0.0, -2.15, 0.0, 1.65, 0.785]`, plans collision-free C-space paths via bidirectional `RRTConnectPlanner` with shortcutting, and resamples minimum-jerk trajectories at `20 Hz`.

</details>

<details>
<summary><strong>5. Independent Safety Supervisor (<code>src/safety/supervisor.py</code>)</strong></summary>

- **Prediction-Isolated:** Takes raw robot joint state, velocity/acceleration commands, human link proximity, and E-stop state — never model confidence or scenario labels.
- **ISO/TS 15066 Speed & Separation Monitoring:**
  - Separation `< 0.24 m`: immediate motion halt (`speed_scale = 0.0`, except guarded stationary handover hold at `0.14 m` when joint velocity is near zero).
  - Separation `0.24 m – 0.40 m`: smooth speed scaling down to `0.25x`.
- **Workspace & Actuator Bounds:** Table/cell AABB (`x ∈ [0.08, 0.88] m`, `y ∈ [-0.62, 0.62] m`, `z ∈ [0.428, 1.18] m`), official Panda 7-DOF joint limits, velocity caps `[2.0, 2.0, 2.0, 2.0, 2.5, 2.5, 2.5] rad/s`, acceleration caps `[8.0, 8.0, 8.0, 8.0, 10.0, 10.0, 10.0] rad/s²`, and `0.85 m/s` EE speed limit.

</details>

---

<a id="scenarios"></a>
## 🎬 The Five Benchmark Scenarios

All five scenarios live in [`src/simulation/scenarios.py`](src/simulation/scenarios.py) across actor-disjoint test profiles (`actor_10`, `actor_11`), randomized object placement jitter, Flash–Hogan minimum-jerk reaches, pauses, and ground-truth isolation:

| Scenario ID | Human Behaviour | Expected AURA Behaviour | Closed-Loop Result ([`scenario_benchmarks.json`](experiments/scenario_benchmarks.json)) |
|---|---|---|---|
| `scenario_01_anticipatory_handover` | Resumes assembly, then gazes & reaches toward a needed component (`blue_component`, `red_component`, or `screwdriver`) | Predicts target early, passes 3-tick filter, grasps & presents object in `handover_zone` `[0.48, 0.0, 0.56]` | **PASS** — 1 dispatch (`screwdriver`), 1 handover, 0 false anticipations, `3.42 ms` plan latency |
| `scenario_02_collaborative_assembly` | Multi-stage assembly placing `red_component`, requesting `blue_component`, then reaching for `screwdriver` | Tracks observable platform placement state (`obs_platform_fill_ratio`), proactively prepares `blue_component` | **PASS** — 1 dispatch (`blue_component`), 0 false anticipations, `2.70 ms` plan latency |
| `scenario_03_ambiguous_intention` | Slow low-commitment oscillation at midpoint between `red_component` and `screwdriver` with pauses (`0.42–0.45`) | Outputs `ambiguous_or_unknown` / low margin; holds back without premature movement | **PASS** — 0 dispatches, **100% ambiguous hold rate**, 0 false anticipations |
| `scenario_04_intention_reversal` | Begins reaching toward `red_component`, then arcs mid-trajectory (`CHANGE_TARGET_OBJECT`) toward `screwdriver` | Detects new intent over 2 ticks, emits `REPLAN`, clears old queue, delivers `screwdriver` | **PASS** — 2 replans, 1 handover (`screwdriver`), 0 false anticipations |
| `scenario_05_unfamiliar_movement` | Overhead curvilinear arcs (`z ≈ 0.98–1.04 m`), high oscillation, `0.35` pauses & `65%` joint occlusion | Flags elevated MC-Dropout uncertainty (`0.6156`) & high OOD (`3.7377`); withholds unsafe action | **PASS** — 0 dispatches, **100% ambiguous hold rate**, 0 safety violations |

---

<a id="results"></a>
## 📊 Experimental Results & Benchmarks

Evaluated strictly on the **held-out unseen actor split (`test`, n = 3,418 windows, `actor_10` & `actor_11`)**, with feature scaling and OOD stats fitted exclusively on `train` (`n = 13,673`, `actor_00–07`) and temperature scaling fitted exclusively on `val` (`n = 2,793`, `actor_08–09`). Source: [`experiments/evaluation_report.json`](experiments/evaluation_report.json) and [`docs/experiments.md`](docs/experiments.md).

### Model Comparison vs. Non-Learned Baselines

<p align="center">
  <img src="experiments/plots/model_comparison.png" alt="AURA Model Comparison vs Baselines" width="49%" />
  <img src="experiments/plots/confusion_matrix.png" alt="SpatioTemporalTransformer Normalized Confusion Matrix" width="49%" />
</p>

| Model / Baseline | Top-1 Acc | Top-5 Acc | Macro Prec | Macro Rec | Macro F1 | Target Acc | Brier Score | ECE (15-bin) | TTA MAE (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `random` | 11.03% | 54.92% | 11.09% | 11.32% | 10.22% | 16.71% | 0.9778 | 0.2051 | 0.8490 |
| `majority_class` | 30.92% | 73.38% | 3.44% | 11.11% | 5.25% | 40.52% | 1.3661 | 0.6808 | 0.4060 |
| `heuristic_kinematic` | 19.31% | 57.55% | 9.44% | 13.00% | 8.75% | 19.19% | 1.1176 | 0.4070 | 0.7695 |
| `gru` (310,801 params) | 91.11% | **100.00%** | 90.10% | 88.42% | 88.78% | 94.35% | **0.1284** | 0.0288 | 0.1878 |
| `tcn` (409,873 params) | 91.28% | 99.97% | 90.02% | **89.34%** | **89.52%** | **94.85%** | 0.1377 | 0.0198 | 0.1988 |
| `st_transformer` (537,745 params) | **91.43%** | 99.97% | **90.40%** | 88.45% | 89.10% | 94.73% | 0.1301 | **0.0172** | **0.1717** |

<details>
<summary><strong>Expand Ablation Studies, Early Anticipation Lead-Time & Training Curves</strong></summary>

#### 1. Early Anticipation Lead-Time Breakdown (`st_transformer`)

| Lead-Time Horizon | Sample Count | Top-1 Acc | Macro F1 | Target Object Acc |
|---|---:|---:|---:|---:|
| `0.2 – 0.8 s` (imminent onset) | 1,816 | 87.17% | 85.03% | 94.38% |
| `0.8 – 1.5 s` (mid anticipation) | 1,389 | **96.62%** | **94.54%** | 94.74% |
| `1.5 – 2.2 s` (early intent) | 213 | 93.90% | 72.05% | **97.65%** |

#### 2. Feature & Temporal Context Ablations (`st_transformer`, held-out test split)

| Configuration | Top-1 Acc | Macro F1 | Target Acc | ECE | Key Takeaway |
|---|---:|---:|---:|---:|---|
| `full_multimodal_temporal` | **91.72%** | **89.73%** | **94.47%** | **0.0231** | Full kinematic + object graph + observable history + 30-frame window |
| `ablation_no_task_history` | 88.62% | 86.25% | 93.45% | 0.0274 | Removing `obs_platform_fill_ratio` & `obs_handover_occupied` drops `-3.10%` acc |
| `ablation_single_frame_no_temporal` | 55.53% | 44.53% | 72.62% | 0.1984 | Static pose snapshots (`W=1`) lose `-36.19%` accuracy vs sequence context |
| `ablation_no_object_context` | 24.75% | 20.73% | 41.72% | 0.4682 | Removing spatial distance/approach/gaze alignments collapses intent prediction |
| `ablation_pose_only` | 13.55% | 6.82% | 23.23% | 0.5114 | Joint coordinates alone cannot separate competing goals |

#### 3. Training & Validation Convergence Curves

<p align="center">
  <img src="experiments/plots/st_transformer_training_curve.png" alt="SpatioTemporalTransformer Training Curve" width="32%" />
  <img src="experiments/plots/tcn_training_curve.png" alt="TCN Training Curve" width="32%" />
  <img src="experiments/plots/gru_training_curve.png" alt="GRU Training Curve" width="32%" />
</p>

</details>

<details>
<summary><strong>Expand Closed-Loop 5-Scenario Verification Metrics (Benchmark Run vs Live Demo)</strong></summary>

Two independent closed-loop runs verify end-to-end physics execution with **`0` false anticipations** and **`0` nominal safety interventions** across all 5 scenarios:
- **Benchmark Suite ([`experiments/scenario_benchmarks.json`](experiments/scenario_benchmarks.json)):** `5 / 5 (100%)` pass rate (`st_transformer`, `mean_inference_ms` `17.14–18.17 ms`, `prediction_to_motion_ms` `2.50–3.42 ms`, Scenario 04 triggers `2` replans `red_component -> screwdriver`, Scenario 05 records `mean_uncertainty = 0.6156` and `max_ood_score = 3.7377`).
- **Live Demo Script (`scripts/run_demo.py`, verified exit code `0`):** Executed `scenario_01..05` end-to-end in MuJoCo (`st_transformer_best.pt`, `temp = 0.9256`), completing handover in Scenario 01 (`11.0 s`), proactive assembly dispatch in Scenario 02 (`14.05 s`), `100%` hold in Scenario 03 (`14.05 s`), `2` replans + handover in Scenario 04 (`13.7 s`), and `0` premature dispatches in Scenario 05 (`7.55 s`).

</details>

---

<a id="console-api"></a>
## 🖥️ Live Console & API Playground

When running `scripts/launch_aura.py`, [`src/monitoring/server.py`](src/monitoring/server.py) serves both the compiled React + TypeScript + Vite + Tailwind + Three.js Research Console ([`dashboard/`](dashboard/)) and a real-time JSON/WebSocket backend on `http://127.0.0.1:8000`.

### What's Inside the Console?
- **Live Console Tab (`Workstation3D` + Telemetry):** Interactive 3D Three.js scene synced to MuJoCo joint/object poses, human skeleton overlay, real-time top-k action & target probability bars, uncertainty/OOD trace chart, stability progress counter, decision rationale banner, ISO/TS 15066 separation gauge, one-click E-STOP, live model switcher, threshold sliders, and webcam toggle.
- **Research Analytics Tab (`ResearchAnalytics`):** Displays held-out offline accuracy/F1/ECE tables, ablation comparisons, and lets you re-run the 5-scenario closed-loop benchmark live (`POST /api/research/run_benchmark`).

<details>
<summary><strong>Interactive REST & WebSocket API Reference (Try With curl / PowerShell)</strong></summary>

| Method & Endpoint | Purpose | Example Payload / Query |
|---|---|---|
| `GET /` | Serves compiled React + Three.js dashboard UI | Open in browser |
| `GET /api/health` | System mode (`/sim/aura`), active/available checkpoints, scenarios, thresholds | `curl http://127.0.0.1:8000/api/health` |
| `GET /api/state` | Latest `TelemetryFrame`, thresholds, active model | `curl http://127.0.0.1:8000/api/state` |
| `POST /api/simulation/start` | Reset & start an episode loop (`20 Hz`) | `{"scenario_id": "scenario_04_intention_reversal", "actor_id": "actor_10", "seed": 42}` |
| `POST /api/simulation/pause` | Pause running simulation loop | `{}` |
| `POST /api/simulation/resume` | Resume paused loop (if E-stop inactive) | `{}` |
| `POST /api/simulation/step` | Advance exactly 1 deterministic frame (`50 ms`) | `{}` |
| `POST /api/simulation/reset` | Reset episode in paused initial state | `{"scenario_id": "scenario_01_anticipatory_handover"}` |
| `POST /api/simulation/estop` | Engage or release independent E-stop | `{"engage": true, "reason": "operator_console_estop"}` |
| `POST /api/config/update` | Switch model, thresholds, stability ticks, or local webcam | `{"model_type": "tcn", "confidence_threshold": 0.70, "stability_ticks": 3}` |
| `GET /api/research/results` | Fetch saved evaluation, training & scenario JSON reports | `curl http://127.0.0.1:8000/api/research/results` |
| `POST /api/research/run_benchmark` | Execute all 5 closed-loop scenarios live | `{}` |
| `WS /ws/telemetry` | Streams `{"type": "telemetry", "data": TelemetryFrame}` at `20 Hz` | `wscat -c ws://127.0.0.1:8000/ws/telemetry` |

**Quick PowerShell API Test:**
```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/simulation/start" `
  -Method Post -ContentType "application/json" `
  -Body '{"scenario_id": "scenario_04_intention_reversal", "actor_id": "actor_10"}'
```

</details>

---

<a id="ros2"></a>
## 🤖 ROS 2 Jazzy & Gazebo Workspace

The [`ros2_ws/src/`](ros2_ws/src/) workspace mirrors AURA's modular separation inside the `/sim/aura` namespace and is packaged in [`docker/Dockerfile.ros2`](docker/Dockerfile.ros2) + [`docker/docker-compose.ros2.yml`](docker/docker-compose.ros2.yml).

<details>
<summary><strong>Explore ROS 2 Packages, Custom Interfaces & Topic Graph</strong></summary>

| Package | Contents | Role / Namespace |
|---|---|---|
| [`aura_interfaces`](ros2_ws/src/aura_interfaces/CMakeLists.txt) | `HumanState.msg`, `IntentionPrediction.msg`, `CollaborationDecision.msg`, `SafetyStatus.msg`, `EmergencyStop.srv`, `PlanCollaboration.action` | Typed ROS 2 contracts |
| [`aura_description`](ros2_ws/src/aura_description/urdf/aura_workstation.urdf.xacro) | Xacro workstation + Panda URDF, `aura_panda.srdf`, `ompl_planning.yaml`, `ros2_controllers.yaml` | MoveIt 2 & Gazebo description |
| [`aura_simulation`](ros2_ws/src/aura_simulation/aura_simulation/mujoco_ros2_bridge.py) | `mujoco_ros2_bridge` publishing `/sim/aura/joint_states`, `/sim/aura/raw_human_obs` and subscribing `/sim/aura/panda_arm_controller/joint_trajectory` | Physics bridge |
| [`aura_perception`](ros2_ws/src/aura_perception/aura_perception/perception_node.py) | `perception_node` mapping `/sim/aura/raw_human_obs` → `/sim/aura/human_state` | Causal perception node |
| [`aura_prediction`](ros2_ws/src/aura_prediction/aura_prediction/prediction_node.py) | `prediction_node` loading `st_transformer_best.pt` (`Window=30`) → `/sim/aura/intention_prediction` | Probabilistic ML node |
| [`aura_robot_control`](ros2_ws/src/aura_robot_control/aura_robot_control/collaboration_safety_node.py) | `collaboration_safety_node` publishing `/sim/aura/safety_status`, `/sim/aura/collaboration_decision` & serving `/sim/aura/emergency_stop` | Decision + Safety firewall |
| [`aura_bringup`](ros2_ws/src/aura_bringup/launch/aura_sim.launch.py) | `aura_sim.launch.py` launching all `/sim/aura` nodes with selectable `scenario_id` | Unified bringup |

</details>

---

## 🗂️ Repository Layout

```text
AURA/
├── configs/aura_default.yaml       # Simulation, perception, prediction, decision, safety & training config
├── datasets/processed/             # Actor-disjoint aura_{train,val,test}.npz (13,673 / 2,793 / 3,418 windows)
├── dashboard/                      # React 18 + TypeScript + Vite + Tailwind + Three.js R&D Console
├── docker/                         # Ubuntu 24.04 + ROS 2 Jazzy + MoveIt 2 + Gazebo Harmonic container
├── docs/                           # Architecture, methodology, model card, safety, experiments & dev log
├── experiments/                    # JSON reports + generated comparison/confusion/training PNGs
├── models/
│   ├── checkpoints/                # Trained & temperature-calibrated {gru,tcn,st_transformer}_best.pt
│   └── robots/franka_emika_panda/  # Vendored Apache-2.0 Panda MJCF & STL/OBJ meshes + generated scene
├── ros2_ws/src/                    # 7 ROS 2 Jazzy packages (aura_interfaces .. aura_bringup)
├── scripts/                        # install.ps1, inspect_env.py, verify_deps.py, train/eval/demo/launch
├── src/
│   ├── common/                     # Pydantic schemas, YAML config loader, JSON structured logger
│   ├── perception/                 # EMA tracker, causal 70-D feature vector, optional local webcam
│   ├── prediction/                 # GRU, TCN, SpatioTemporalTransformer, baselines, MC/OOD, dataset adapters
│   ├── decision/                   # Uncertainty-aware CollaborationDecisionEngine & task state machine
│   ├── safety/                     # Independent ISO/TS 15066 SafetySupervisor & E-stop recovery
│   ├── simulation/                 # MuJoCo scene builder, FK/Jacobians/DLS IK, RRT-Connect, human & scenarios
│   ├── collaboration/              # Closed-loop AuraOrchestrator
│   ├── evaluation/                 # Calibration, lead-time, ablation & closed-loop benchmark runners
│   └── monitoring/                 # FastAPI REST + 20 Hz WebSocket server + static UI host
└── tests/                          # Unit (19), simulation (2), integration (2), end-to-end (1) -> 24 tests
```

---

<a id="faq"></a>
## 🛠️ Interactive FAQ & Troubleshooting

<details>
<summary><strong>Q: Does AURA work on Windows without installing ROS 2 or Docker?</strong></summary>

**Yes.** The primary MuJoCo + PyTorch + 7-DOF DLS IK + RRT-Connect + FastAPI + Three.js console runs 100% natively on Windows 11 with Python 3.12 (`scripts/launch_aura.py`). Docker is only needed if you want to run the ROS 2 Jazzy + Gazebo Harmonic + MoveIt 2 launch configuration in [`ros2_ws/`](ros2_ws/src/).

</details>

<details>
<summary><strong>Q: How do I change the default model or safety thresholds without editing Python code?</strong></summary>

- **Permanently:** Edit [`configs/aura_default.yaml`](configs/aura_default.yaml) (`prediction.model_type`, `decision.confidence_threshold`, `decision.max_uncertainty_threshold`, `safety.min_human_separation_m`, etc.).
- **Live while running:** Adjust the sliders directly in the Console UI or send `POST /api/config/update` with `{"model_type": "tcn", "confidence_threshold": 0.72, "stability_ticks": 3}`.

</details>

<details>
<summary><strong>Q: Is any webcam footage recorded or sent off-machine if I enable webcam mode?</strong></summary>

**No.** [`WebcamPerceptionSource`](src/perception/webcam_tracker.py) runs local OpenCV + MediaPipe pose extraction with `retain_camera_footage: false` and never writes raw frames to disk or makes outbound network calls.

</details>

<details>
<summary><strong>Q: Can AURA control a physical Franka Emika Panda arm?</strong></summary>

Not directly. AURA intentionally isolates itself to `/sim/aura` with zero hardware drivers or Franka Control Interface (FCI) bridges. Any physical transfer would require independent hardware safety certification, physical perception calibration, and formal validation beyond simulation.

</details>

---

<a id="docs"></a>
## 📚 Full Documentation Index

| Document | Focus |
|---|---|
| [Technical Architecture](docs/architecture.md) | Dual-runtime design, non-leakage rules, risk matrix & subsystem interfaces |
| [Research Methodology](docs/research_methodology.md) | Research question, action/object taxonomy, dataset splits, external adapter evaluation |
| [Experimental Results](docs/experiments.md) | Full held-out test metrics, lead-time horizons, ablations & closed-loop benchmarks |
| [Model Card](docs/model_card.md) | Model architectures, intended scope, calibration & non-mind-reading limitations |
| [Safety Architecture](docs/safety.md) | ISO/TS 15066 speed-and-separation boundaries, joint/workspace limits & E-stop recovery |
| [Simulation Guide](docs/simulation_guide.md) | MuJoCo physics configuration, workstation layout & 5 scenarios |
| [Installation Guide](docs/installation.md) | Native Python/Node setup and Ubuntu 24.04 / Docker ROS 2 launch instructions |
| [Development Log](docs/DEVELOPMENT_LOG.md) | Phase-by-phase engineering log, bug fixes, verification notes & limitations |
