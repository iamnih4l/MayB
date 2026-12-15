# MayB Installation & Setup Guide

## 1. Prerequisites
- **Native Runtime (Windows 11 / Linux / macOS)**:
  - Python 3.11 or 3.12
  - Node.js 20+ and npm 10+
- **Optional ROS 2 Jazzy + MoveIt 2 + Gazebo Harmonic Runtime (Ubuntu 24.04 / WSL2 / Docker)**:
  - Docker Desktop with WSL 2 backend, or Ubuntu 24.04 Noble Numbat with ROS 2 Jazzy Desktop

## 2. Native Python Environment Setup (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Verify environment & dependencies:
```powershell
python scripts/inspect_env.py
```

## 3. Frontend Dashboard Setup

```powershell
cd dashboard
npm install
npm run build
cd ..
```

## 4. Train Models & Run Research Evaluation

```powershell
.venv\Scripts\python.exe scripts/train_models.py
.venv\Scripts\python.exe scripts/evaluate_research.py
```

## 5. Launch Full MayB System (Backend + Physics Sim + Dashboard)

```powershell
.venv\Scripts\python.exe scripts/launch_mayb.py
```
Then open `http://127.0.0.1:5173` (or the backend-served UI port printed in the console).

## 6. Optional ROS 2 Jazzy + Gazebo Harmonic + MoveIt 2 Launch (Docker / Ubuntu 24.04)

```bash
docker compose -f docker/docker-compose.ros2.yml up --build
```
Inside the container (or on Ubuntu 24.04 with ROS 2 Jazzy sourced):
```bash
cd ros2_ws
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
source install/setup.bash
ros2 launch mayb_bringup mayb_sim.launch.py
```
