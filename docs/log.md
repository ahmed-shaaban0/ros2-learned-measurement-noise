# Lab log

## 2026-12-24

- Environment for milestone 1: ROS 2 Jazzy from RoboStack with micromamba, see [setup.md](setup.md). Installed in 32 to 64 s, 2.4 GB. `scripts/check_environment.py` passes: publish/subscribe between two processes and ArUco detection.
- OpenCV is held at 4.x; without the pin the solver picked 5.1.0.
- Open for milestone 2: the continuous integration build uses the official ROS image, whose OpenCV may be older than this one, so the ArUco calls have to be checked there.
- Simulator, filter, tests and continuous integration of milestone 1 are not started.
