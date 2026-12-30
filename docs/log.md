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

## 2026-12-29

### Milestone 5: errors that repeat

- Looked at training runs first. The range error is mostly one bias: corner refinement makes every marker look 0.36 pixels too small in the median, a little more when it is far away. Range errors correlate 0.88 for the same marker and 0.83 for different markers at short travel. With the bias taken off by one number (`markerloc/bias.py`) the median range error falls from 2.3 to 0.4 cm, and the correlations fall to 0.28 and 0.09. Bearing errors hardly repeat, heading errors a little (0.15). This bias was in all results of the first part.
- The plan was changed before any test run was filtered: every treatment also runs with the bias removed, and there are two controls, one tuned factor on the variances and random signs of the errors.
- `markerloc/repeated.py`: the five treatments and the fit of the correlation. Tests: a known correlation is recovered, and the filters (a) and (b) are consistent when the model is right, while the plain filter is not.
- H5, as measured and without gate, coverage of the plain filter 88 % in the mix and 86 % in occlusion. (a) kept error estimated: 91 and 82 %. (b) considered: 94 and 89 %. (c) count: 97 and 93 %. (e) covariance intersection: 98 and 97 %, but three to four times the position error. **H5 is right in the mix, with (b) only, and wrong in occlusion.**
- With random signs nothing repeats. This closes 92 % of the coverage gap in the mix, 94 % in darkness and 33 % in occlusion. So the overconfidence in darkness is mostly repeated error too and not a wrong variance, which matters for H6.
- In occlusion 3.8 % of the detections are beyond the 99.9 % gate of their true error; after such a detection only 4.9 % of the next ones are. The kept error takes them for something that lasts, so (a) does worse than the plain filter there. With the gate (a), (b) and the plain filter are all between 95 and 97 %.
- (d) spaced sightings: the development runs prefer no spacing at all, so the smallest spacing above zero (5 cm) was run. It changes almost nothing; larger ones cost accuracy.
- With the bias removed the gate makes the wrong focal length worse: the position error is 1.8 cm higher than with the bias left in.
- Real recordings, robots 1 and 3, recordings 1 to 3 only: range errors belong to the landmark (0.60 after 2 to 5 cm of travel, different landmarks 0.02), bearing errors are partly shared by all landmarks, which points to the heading or the clock. Six runs, so the intervals are rough. In recording 1 the places of landmarks 11 and 17 are exchanged; this made almost all range errors above 1 m.
- Checks: 3,300 rows that both parts have in common agree. `scripts/repeat_rows.py` drew five runs from each of the two result files and recorded them again: 900 rows, none differs.
- Open: a filter with one shared range bias as a state was not tried (the focal scale of milestone 6 is close to it). The bias of the detector could also be removed at its source.

## 2026-12-30

### Milestone 6: adapting and calibrating

- `markerloc/adapt.py`: variational Bayes scale of the learned noise, and the window estimate from innovations and from residuals. `markerloc/calibrate.py`: focal scale and principal point as filter states. New test condition `centre` (principal point 10 pixels off).
- Settings from development runs: no forgetting for the variational filter on raw input, windows of 1000 (innovations) and 100 (residuals).
- H6 wrong for darkness: coverage 80 % against 79 % of the plain filter, best setting in hindsight 83 %. Occlusion without gate: 93 against 86 %. Wrong focal length: 2 %, as expected.
- H7 half right: 11.15 to 1.20 cm with a wrong focal length; with a right one the cost is 0.08 [0.05, 0.11] cm as in training and 0.18 cm in darkness.
- Two faults found. The calibration filter lost the symmetry of its covariance when the robot stood still and could jump by metres; fixed, with a test. The focal scale was also applied to marker headings; fixed after the first test runs (2.25 cm and 26 % coverage before, 1.20 cm and 62 % after).
- The innovation-based estimate cannot see the bearing noise, also where the filter's model is exactly right.
- Observability: one marker seen while standing still gives nothing about the focal scale beyond the start pose, and the filter claims 0.7 % standard deviation with 3.0 % error.
- Checks: 6,000 plain-filter rows agree with those of milestone 5; `scripts/repeat_rows.py` (seed 6) recomputed 1,048 rows of three result files, none differs.
- Open: why the ellipse with the estimated focal scale covers only 62 % (range bias and repeated errors are the likely parts, not separated); an observability-consistent filter for the standing case; calibration states together with the repeated-error treatments.
