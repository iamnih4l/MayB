# MayB Research Methodology

## 1. Central Research Question

> *Can a robotic system learn to anticipate observable human actions from partial behavioural observations and use calibrated probabilistic predictions—coupled with explicit uncertainty estimation and safety gating—to improve the efficiency, timing, and naturalness of human-robot collaboration?*

## 2. Scientific Framing

MayB explicitly rejects claims of "mind reading" or direct inference of private mental states. Instead, MayB models **anticipatory observable action inference**: estimating the probability distribution $P(a_{t+\tau}, o_{t+\tau} \mid X_{t-W+1:t})$ over upcoming physical actions and interaction objects from observable kinematics, spatial affordances, and completed task history.

## 3. Action & Object Taxonomy

### 3.1 Action Classes ($|\mathcal{A}| = 9$)

| ID | Action Label | Operational Physical Definition |
|---|---|---|
| 0 | `reach_for_object` | Hand accelerates along directed path toward target object prior to contact |
| 1 | `pick_up_object` | Hand closes within grasp envelope and lifts object from surface |
| 2 | `place_object` | Held object is transported to and released on `assembly_platform` or `tool_container` |
| 3 | `hand_over_object` | Human extends held object toward `handover_zone` for robot exchange |
| 4 | `request_assistance` | Human pauses at assembly stage while orienting toward unavailable/robot-side component |
| 5 | `continue_assembly` | Rhythmic/bimanual manipulation at `assembly_platform` with currently available parts |
| 6 | `change_target_object` | Mid-trajectory deceleration and angular redirection (>45 deg) toward a different object |
| 7 | `withdraw_away` | Torso and hands retract out of workspace interaction zone |
| 8 | `ambiguous_or_unknown` | Low-alignment hesitation, oscillatory motion, or out-of-distribution kinematic profile |

### 3.2 Target Object Classes ($|\mathcal{O}| = 6$)

`screwdriver`, `red_component`, `blue_component`, `tool_container`, `assembly_platform`, `none`.

## 4. Datasets & External Benchmarks Evaluation

### 4.1 External Dataset Relevance Assessment

- **Assembly101** (Sener et al., CVPR 2022, CC BY-NC 4.0): Multi-view procedural toy vehicle assembly with fine-grained action segments and action anticipation benchmarks. Relevant for multi-step assembly ordering and mistake/hesitation priors, **but** lacks synchronized 7-DOF collaborative robot telemetry, workspace collision zones, and is non-commercial. We implement an optional schema adapter (`src/prediction/dataset_adapters.py`) mapping Assembly101-style procedural segment metadata without conflating offline video recognition metrics with physics-grounded HRI collaboration performance.
- **EPIC-KITCHENS-100** (Damen et al., IJCV 2021, CC BY-NC 4.0): Egocentric kitchen action anticipation. Useful for evaluating standard anticipation metrics (top-k recall, class-mean metrics), **but** domain mismatch (egocentric kitchen tools vs. fixed third-person industrial table with Franka Panda collaborator) makes direct transfer invalid. We explicitly keep domain benchmarks separate.

### 4.2 Procedural Physics-Grounded Synthetic Dataset

To train and evaluate closed-loop anticipation without memorizing five static scripts, MayB includes a procedural biomechanical trajectory generator (`src/simulation/data_generator.py`) that produces diverse episodes parameterized by:
- **Disjoint Actor Profiles**: 12 distinct synthetic actors (varying arm reach scale, peak speed, reaction hesitation, left/right asymmetry, torso lean habits) partitioned strictly across `train` (actors 0–7), `val` (actors 8–9), and `test` (actors 10–11).
- **Layout Perturbations**: Randomized initial $(x, y)$ positions of workstation objects within reachable regions.
- **Behavioural Stochastics**: Variable speed profiles (minimum-jerk with bell-shaped jitter), intermediate pauses, repeated adjustments, incomplete reaches, intention reversals, partial sensor occlusion, and Gaussian keypoint noise.
- **Lead-Time Window Extraction**: Samples windows $X_{t-W+1:t}$ paired with the *upcoming* action onset at lead times $\tau \in [0.2\text{ s}, 3.0\text{ s}]$.

## 5. Model Hierarchy & Uncertainty Quantification

1. **Non-Learned Baselines**: Random, Majority-Class, Kinematic Heuristic (cosine velocity alignment + proximity decay).
2. **GRU Baseline (`GRUIntentionModel`)**: 2-layer GRU + multi-task MLP heads.
3. **Temporal Convolutional Network (`TCNIntentionModel`)**: Causal dilated 1D ResNet blocks.
4. **Spatio-Temporal Interaction Transformer (`SpatioTemporalTransformer`)**: Dual-stream encoder fusing temporal human kinematic embeddings with pairwise human-object spatial interaction graph tokens via causal Transformer layers and cross-attention pooling.
5. **Uncertainty & Calibration**:
   - Post-hoc **Temperature Scaling** fitted strictly on validation logits to minimize Expected Calibration Error (ECE) and NLL.
   - **MC Dropout** ($T=8$ stochastic forward passes) decomposing total predictive entropy $H[\bar{p}]$ and epistemic mutual information $\text{MI} = H[\bar{p}] - \mathbb{E}_t[H(p^{(t)})]$.
   - **Out-of-Distribution (OOD) Detection**: Mahalanobis / energy distance on penultimate hidden features relative to training distribution; elevated OOD scores automatically inflate uncertainty so unfamiliar trajectories (Scenario 05) inhibit premature robot action.

## 6. Evaluation Protocol & Ablation Design

Metrics computed strictly on held-out test splits and live closed-loop simulation trials:
- **Predictive Quality**: Top-1 accuracy, Top-5 accuracy, Macro Precision, Macro Recall, Macro F1, Confusion Matrix.
- **Probabilistic Calibration**: Brier Score, Expected Calibration Error (15 bins).
- **Anticipation Horizon**: Accuracy and Macro-F1 stratified by lead time ($\tau \in [0.5, 1.0, 1.5, 2.0, 2.5]\text{ s}$), Time-to-Action MAE/RMSE, False Anticipations per Minute.
- **Closed-Loop Robotics**: Prediction-to-motion latency (ms), Robot task completion time (s), Collaborative task success rate (%), Safety intervention count.
- **Ablations**: Feature-group masking on held-out test data isolating Pose-only, +Hand Velocity, +Object Proximity, +Temporal Context ($W=1$ vs $W=30$), +Observable Task History, and Uncertainty-Gated vs Ungated Decision Policies.
