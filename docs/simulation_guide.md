# MayB Simulation Guide

## 1. Physics Engine & Robot Configuration
- **Physics Engine**: Google DeepMind MuJoCo (`option timestep="0.0025"`, gravity `[0, 0, -9.81]`, `implicitfast` integrator, elliptic friction cones).
- **Manipulator**: Vendored Apache-2.0 **Franka Emika Panda** (`models/robots/franka_emika_panda/panda.xml`) mounted at `(0.0, 0.0, 0.42)` atop the collaborative workstation pedestal, with 7 revolute actuators (`actuator1..actuator7`), parallel finger tendon actuator (`actuator8`), and explicit end-effector TCP site (`ee_tcp`).
- **Kinematics & Motion Planning**:
  - Exact MuJoCo forward kinematics & geometric Jacobians (`src/simulation/kinematics.py`).
  - Damped Least Squares (Levenberg-Marquardt) 7-DOF Inverse Kinematics with nullspace ergonomic posture regularization.
  - Bidirectional **RRT-Connect** collision-free C-space planner (`src/simulation/motion_planner.py`) with path shortcutting and minimum-jerk trajectory time parameterization at 20 Hz.

## 2. Workstation Layout & Interactive Objects
- **Workstation Table**: Spanning `x ∈ [0.02, 0.94] m`, `y ∈ [-0.58, 0.58] m`, top surface at `z = 0.42 m`.
- **Interactive Objects**:
  - `red_component` (`[0.34, 0.24, 0.448]`, `freejoint` rigid box)
  - `blue_component` (`[0.38, 0.32, 0.448]`, `freejoint` rigid box)
  - `screwdriver` (`[0.42, -0.24, 0.444]`, `freejoint` rigid body)
  - `tool_container` (`[0.36, -0.34, 0.445]`)
  - `assembly_platform` (`[0.74, 0.0, 0.435]`)
- **Handover Zone**: `[0.58, 0.0, 0.56]` shared reachable region between robot and human collaborator.

## 3. Five Collaborative Demonstration Scenarios
1. **`scenario_01_anticipatory_handover`**: Human starts reaching/orienting toward a component; MayB anticipates the target before explicit request and transports it to the handover zone.
2. **`scenario_02_collaborative_assembly`**: Multi-stage assembly sequence where MayB tracks platform state and anticipates `blue_component` and `screwdriver` needs.
3. **`scenario_03_ambiguous_intention`**: Human moves slowly and oscillates between objects with low commitment; MayB detects elevated entropy/low margin and withholds premature movement.
4. **`scenario_04_intention_reversal`**: Human initiates reach toward `red_component` then reverses mid-trajectory to `blue_component`; MayB cancels and replans via RRT-Connect.
5. **`scenario_05_unfamiliar_movement`**: Out-of-distribution curved trajectories, speed variations, pauses, and partial occlusions trigger elevated uncertainty and OOD detection.
