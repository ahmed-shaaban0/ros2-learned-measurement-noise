# Lab log

## 2026-12-24

- Environment for milestone 1: ROS 2 Jazzy from RoboStack with micromamba, see [setup.md](setup.md). Installed in 32 to 64 s, 2.4 GB. `scripts/check_environment.py` passes: publish/subscribe between two processes and ArUco detection.
- OpenCV is held at 4.x; without the pin the solver picked 5.1.0.
- Open for milestone 2: the continuous integration build uses the official ROS image, whose OpenCV may be older than this one, so the ArUco calls have to be checked there.
- Simulator, filter, tests and continuous integration of milestone 1 were not started at this point; see below.

### Milestone 1: simulator and filter

- Library `markerloc` (no ROS): renderer, robot and odometry, detector, Kalman filter. Tests cover projection against OpenCV, rendered corners against projection, both Jacobians against finite differences and filter consistency with known noise. GitHub Actions runs `ruff` and `pytest`.
- `scripts/evaluate_filter.py`, 20 development and 20 check runs of 60 s. Fixed noise from a grid search on position error: 0.067 m range, 0.00026 rad bearing, 0.073 rad heading. About 2.3 detections per image.
- Check runs, position error: odometry only 0.642 m, fixed noise 0.010 m, fixed noise with a 99.9 % gate 0.026 m. Coverage of the 95 % ellipse: 74 %, 88 %, 89 %.
- Heading errors of detections have heavy tails: 0.018 rad from the median, 0.159 rad root mean square. One fixed number fits them badly.
- Gate lockout: in one check run (seed 2017) the gated filter drifted and then rejected every detection for several seconds, with a worst error of 1.38 m. The same run without the gate stayed within 0.19 m. The development runs showed no such case, so the grid search could not see it.
- Detector setting: with the default `minMarkerDistanceRate` of OpenCV, some sharp markers were not detected (718 of 732 visible ones found on a sample of views from two development rooms, 731 with 0.05; counted with a one-off script that is not in the repository). Set to 0.05, with a test.
- Decisions: the measurement is taken from the camera, not the robot centre. Of the two poses of a square, the one with the more level normal is chosen when both fit about equally well. Blur from driving forward is left out. The filter assumes 4e-4 m^2 of wheel variance per metre, above the white noise of 2e-4, to cover slip and radius errors.
- Open for milestone 2: the grid search only minimises position error, so the fixed noise is not tuned for calibration. The gate has no way back after a lockout; this matters for H4. The test of equal estimates with and without ROS comes with the nodes.
