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

## 2026-12-26

### Milestone 2: ROS 2 and the learned noise

- Not started before today, so it was done together with milestone 3.
- Four nodes, launch file and launch test. The nodes and the library give the same estimate (test, tolerance 1e-8). The localizer uses messages in the order of their steps, so it does not matter which node is faster.
- The official image has OpenCV 4.6, which has the older ArUco calls; `detector.py` and `render.py` handle both. CI builds the package in `ros:jazzy-ros-base` and runs the launch test.
- `scripts/train_models.py`: 120 training, 20 validation and 20 development runs, 83,040 training detections. Validation likelihood loss (lower is better): fixed -3.58, fixed fitted by likelihood -3.67, analytic -3.95, network -4.76 to -4.77 over five seeds.
- `demo/run_bag`: 30 s without images. Replayed into a fresh localizer and evaluator it gave the same poses as the live run.
- The RViz layout was written but not opened: the machine has no display and RViz is not installed.

### Milestone 3: experiments

- `scripts/run_experiments.py`: six conditions, 50 runs each, the same routes and seeds for every method. Harder conditions: exposure 0.04 s; light 0.15 with noise 4; occlusion probability 0.5; true focal length 5 % longer; a mix that changes every 10 s. The strength of each was set once and not changed after seeing results.
- Position error, fixed against learned: 0.91 and 0.79 cm as in training, 1.18 and 1.05 cm in the mix. Coverage: 91 and 94 %, 80 and 88 %.
- H1 half right, H2 wrong, H3 right only near training, H4 partly right; numbers in the README.
- Decisions: added "fixed, fitted by likelihood"; renamed the oracle to "condition statistics". The gate is the 99.9 % value used before.
- A wrong focal length biases every range. No noise model can express a bias, so all methods fail there. The gate lowers the error but the ellipse stays far too small.
- With occlusion the learned model without gate has a normalised error squared of 11.7 against 2.7 with it: a few gross errors that the network does not foresee.
- Open for milestone 4: the report, and a script that checks the numbers in the README and report against the result files (the tables here were copied from `results/tables.md`). Not studied: why the network stays overconfident in darkness, and the correlation of repeated detections.

## 2026-12-27

### Milestone 4: report and README

- `paper/report.typ`, four pages, built by `scripts/build_report.py` with Typst 0.15.2. It reads its results from the files in `results/`, so none of them is typed into the source.
- `scripts/check_numbers.py` checks the numbers in the README and the settings named in the report, that the means in `summary.json` follow from `experiments.csv`, and that the PDF is current. It runs as a test. Some settings are literals in the code (room size, speeds, training ranges); for these the script only fixes the wording.
- `train_models.py` and `run_experiments.py` were run again from an empty cache, 39 minutes on 4 cores. `models.json`, `training.json`, `summary.json`, `experiments.csv` and `detections.csv` came out byte for byte the same.
- Position and coverage numbers are unchanged. All four milestones are done.
- Not studied: why the network stays overconfident in darkness, which features it uses, the correlation of repeated detections, and the published formulas of the analytic model. Nothing was tried on a real robot, and the RViz layout was never opened.
