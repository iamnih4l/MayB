# MayB Model Card — Temporal Intention Prediction Models

## Model Details
- **Architectures**:
  - `GRUIntentionModel` (2-layer GRU + attention pooling + multi-task heads, 310,801 params)
  - `TCNIntentionModel` (3-stage dilated causal 1D ConvNet + residual connections + multi-task heads, 409,873 params)
  - `SpatioTemporalTransformer` (Dual-stream Human Kinematic + 5-Node Object Relational Graph Attention + Causal Transformer Encoder)
- **Inputs**: Causal observation window $X \in \mathbb{R}^{30 \times 70}$ (1.5 s at 20 Hz) encoding upper-body keypoints, hand kinematics, gaze orientation, pairwise object distances/approach rates/alignments, and observed physical placement state.
- **Outputs**:
  - Calibrated 9-class upcoming action probabilities (`ActionLabel`)
  - Calibrated 6-class interaction object probabilities (`ObjectTarget`)
  - Estimated time-to-action horizon (seconds)
  - Uncertainty decomposition: Aleatoric entropy, Epistemic MC-Dropout mutual information ($T=8$), and Mahalanobis/input-norm OOD score.

## Intended Use & Limitations
- **Intended Use**: Simulation-only human-robot collaboration research, early action anticipation benchmarking, and uncertainty-gated trajectory planning.
- **Out-of-Scope**: Direct deployment onto physical robotic hardware without independent hardware safety certification, physical perception calibration, and domain adaptation.
- **Non-Mind-Reading Disclaimer**: Models predict observable upcoming physical actions strictly from external kinematics and scene geometry; they do not infer private mental states.

## Training & Evaluation Hygiene
- Disjoint actor splits: Train (`actor_00..07`), Validation (`actor_08..09`), Test (`actor_10..11`).
- Feature normalization fitted strictly on training split; temperature scaling fitted strictly on validation split.
- Zero future information or ground-truth scenario labels are accessible during inference.
