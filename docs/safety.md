# AURA Safety Architecture & Guarantees

## 1. Simulation-Only Boundary
- AURA operates exclusively in simulation (`AURA_ENV=simulation`, ROS 2 namespace `/sim/aura/*`).
- No physical robot hardware drivers, real-time FCI Ethernet interfaces, or live actuator bridges are loaded or exposed.

## 2. Independent Safety Supervisor (`src/safety/supervisor.py`)
The `SafetySupervisor` executes strictly downstream of motion planning and strictly independent of the ML intention predictor:
1. **Prediction Isolation**: The supervisor never accepts prediction probabilities or bypass flags. Even a 99.9% confident prediction is halted if physical safety invariants fail.
2. **ISO/TS 15066 Speed and Separation Monitoring (SSM)**:
   - Critical stop boundary (`< 0.24 m` human-to-robot minimum link/end-effector separation): immediate motion halt (`speed_scale = 0.0`).
   - Monitored slow zone (`0.24 m` to `0.40 m`): continuous velocity scaling down to 25%.
3. **Kinematic & Workspace Limits**:
   - Official Franka Emika Panda 7-DOF joint limits enforced before actuator dispatch.
   - Per-joint velocity and step-acceleration limits clamped deterministically.
   - Collaborative cell AABB bounds (`x ∈ [0.08, 0.88] m`, `y ∈ [-0.62, 0.62] m`, `z ∈ [0.43, 1.18] m`) prevent table impact or out-of-cell excursions.
4. **Collision Checking**:
   - Every RRT-Connect waypoint and commanded step is checked against scene collision geometry.
5. **Emergency Stop & Safe Recovery**:
   - Operator or supervisor E-stop freezes joint targets immediately.
   - E-stop clearance requires verified human separation outside the critical threshold before bounded-speed retraction to `home_qpos`.
