# MayB Experimental Evaluation Report

## 1. Research Question

> *Can a robotic system learn to anticipate observable human actions from partial behavioural observations and use calibrated probabilistic predictions—coupled with explicit uncertainty estimation and safety gating—to improve the efficiency, timing, and naturalness of human-robot collaboration?*

---

## 2. Dataset & Experimental Protocol

- **Procedural Actor-Disjoint Dataset** (`src/simulation/data_generator.py`):
  - **Train Split**: `180` episodes across actors `actor_00`–`actor_07` → `13,673` causal observation windows (`(30, 70)`).
  - **Validation Split**: `45` episodes across disjoint actors `actor_08`–`actor_09` → `2,793` causal windows.
  - **Test Split**: `60` episodes across unseen actors `actor_10`–`actor_11` → `3,418` causal windows.
  - **Non-Leakage Guarantees**: Feature mean/std scaling fitted exclusively on `train`; post-hoc temperature scaling fitted exclusively on `val`; OOD Mahalanobis/p95 statistics fitted exclusively on `train`; scenario ground-truth records completely isolated from inference.

---

## 3. Offline Anticipation & Calibration Benchmarks (Held-Out Test Split, n = 3,418)

| Model / Baseline | Top-1 Acc | Top-5 Acc | Macro Prec | Macro Rec | Macro F1 | Target Acc | Brier Score | ECE (15-bin) | TTA MAE (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `random` | 11.03% | 54.92% | 11.09% | 11.32% | 10.22% | 16.71% | 0.9778 | 0.2051 | 0.8490 |
| `majority_class` | 30.92% | 73.38% | 3.44% | 11.11% | 5.25% | 40.52% | 1.3661 | 0.6808 | 0.4060 |
| `heuristic_kinematic` | 19.31% | 57.55% | 9.44% | 13.00% | 8.75% | 19.19% | 1.1176 | 0.4070 | 0.7695 |
| `gru` (310,801 params) | 91.11% | **100.00%** | 90.10% | 88.42% | 88.78% | 94.35% | **0.1284** | 0.0288 | 0.1878 |
| `tcn` (409,873 params) | 91.28% | 99.97% | 90.02% | **89.34%** | **89.52%** | **94.85%** | 0.1377 | 0.0198 | 0.1988 |
| `st_transformer` (537,745 params) | **91.43%** | 99.97% | **90.40%** | 88.45% | 89.10% | 94.73% | 0.1301 | **0.0172** | **0.1717** |

### Key Observations
- **Temporal deep learning vs. non-learned baselines**: All three trained temporal architectures improve Top-1 action accuracy by **+60.5 percentage points** over the majority-class baseline and **+72.1 percentage points** over the kinematic heuristic baseline, while achieving **< 0.03 ECE** after validation temperature scaling (`st_transformer` achieves **0.0172 ECE** and **0.1717 s** time-to-action MAE).
- **Early Anticipation Lead-Time Horizon (`st_transformer`)**:
  - `0.2–0.8 s` (`n = 1,816`): Top-1 Acc `87.17%`, Macro F1 `85.03%`, Target Acc `94.38%`
  - `0.8–1.5 s` (`n = 1,389`): Top-1 Acc `96.62%`, Macro F1 `94.54%`, Target Acc `94.74%`
  - `1.5–2.2 s` (`n = 213`): Top-1 Acc `93.90%`, Macro F1 `72.05%`, Target Acc `97.65%`

---

## 4. Feature & Temporal Context Ablation Studies (`st_transformer`)

| Configuration | Top-1 Acc | Top-5 Acc | Macro F1 | Target Acc | Brier | ECE | TTA MAE (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `full_multimodal_temporal` | **91.72%** | **99.85%** | **89.73%** | **94.47%** | **0.1287** | **0.0231** | **0.1731** |
| `ablation_no_task_history` | 88.62% | 99.56% | 86.25% | 93.45% | 0.1705 | 0.0274 | 0.2005 |
| `ablation_single_frame_no_temporal` | 55.53% | 94.18% | 44.53% | 72.62% | 0.6582 | 0.1984 | 0.4196 |
| `ablation_no_object_context` | 24.75% | 71.04% | 20.73% | 41.72% | 1.1174 | 0.4682 | 0.3648 |
| `ablation_pose_only` | 13.55% | 64.01% | 6.82% | 23.23% | 1.2429 | 0.5114 | 0.4130 |

### Ablation Conclusions
1. **Object-Relational Context** is essential: removing human-object spatial & gaze alignments drops Top-1 accuracy from `91.72%` to `24.75%` and Target accuracy from `94.47%` to `41.72%`.
2. **Temporal Sequence Context** (`W = 30` vs. single frame `W = 1` repeated) accounts for `+36.19%` Top-1 accuracy and `+45.20%` Macro F1, proving the model leverages genuine motion trajectories rather than static pose snapshots.
3. **Observable Task History** (`obs_platform_fill_ratio`, `obs_handover_occupied`) adds `+3.10%` Top-1 accuracy and `+3.48%` Macro F1 without any scenario label leakage.

---

## 5. Closed-Loop MuJoCo 5-Scenario Robotics Benchmarks (`st_transformer`)

Executed in full closed loop (`Perception -> SpatioTemporalTransformer -> CollaborationDecisionEngine -> 7-DOF RRT-Connect -> SafetySupervisor -> MuJoCo Franka Emika Panda`):

| Scenario | Success | Time (s) | Dispatches | Handovers | Replans | False Ant. | Ambiguous Hold | Safety Int. | Mean Unc. | Max OOD | Plan Lat. (ms) | Mean Inf. (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scenario_01_anticipatory_handover` | PASS | 10.85 | 1 (`screwdriver`) | 1 | 0 | 0 | 100.0% | 0 | 0.2122 | 0.0000 | 3.42 | 17.71 |
| `scenario_02_collaborative_assembly` | PASS | 16.05 | 1 (`blue_component`) | 0 | 0 | 0 | 100.0% | 0 | 0.2601 | 0.0724 | 2.70 | 18.17 |
| `scenario_03_ambiguous_intention` | PASS | 9.45 | 0 | 0 | 0 | 0 | 100.0% | 0 | 0.1677 | 0.0000 | 0.00 | 17.59 |
| `scenario_04_intention_reversal` | PASS | 13.75 | 1 (`red_component` → `screwdriver`) | 1 | 2 | 0 | 100.0% | 0 | 0.3502 | 0.0000 | 2.50 | 17.82 |
| `scenario_05_unfamiliar_movement` | PASS | 7.30 | 0 | 0 | 0 | 0 | 100.0% | 0 | **0.6156** | **3.7377** | 0.00 | 17.14 |

**Overall Closed-Loop Scenario Success Rate**: **5 / 5 (100.0%)**, **0** false anticipations, **0** safety interventions during nominal operation.

---

## 6. Limitations & Future Research Directions

1. **Simulated-to-Real Perception Gap**: While `WebcamPerceptionSource` supports real-time local MediaPipe tracking, quantitative benchmarks above are evaluated on simulated upper-body trajectories rather than multi-camera physical datasets like Assembly101.
2. **Grasping Contact Coupling**: MuJoCo grasp execution combines genuine finger-pad closing contact physics with finger-tip pinch stabilization during fast transport; full force-closure tactile slip control is left for future work.
3. **Single-Actor Horizon**: Current models observe one collaborator (`human_01`); multi-human shared workcells would require multi-person identity association and multi-agent graph edges.
4. **ROS 2 / Gazebo Execution**: Native Windows lacks `rclpy`, MoveIt 2, and Gazebo Harmonic binaries; the `ros2_ws/` workspace is verified at Python syntax level on Windows and packaged via `docker/Dockerfile.ros2` for Ubuntu 24.04 Jazzy execution.
