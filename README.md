# When Should a Robot Trust Its Camera?

Learned measurement noise for marker-based localisation in ROS 2.

A mobile robot combines wheel odometry with camera measurements of known markers in a Kalman filter. The filter has to be told how wrong each measurement may be, and most systems use one fixed number for all of them. Here a small network predicts the error of each detection from six image features.

**Main result, in simulation:** with predicted noise the position error is about 1 mm lower than with the best fixed noise (0.79 against 0.91 cm in conditions like the training data, 1.05 against 1.18 cm when conditions change), and the 95 % ellipse is more honest. It is still overconfident in darkness, and no noise model saves a wrongly calibrated camera.

The [report](paper/report.pdf) (four pages) has the method, the intervals and the limits.

![Position error and coverage of the 95 % ellipse for four noise models in six conditions](docs/figures/results.png)

![One run in changing conditions: camera image, route and position error](docs/figures/run.gif)

One run of 60 s in the changing mix (the first test seed), played faster than real time.

## Results

50 runs of 60 s per condition, in rooms and on routes not used for training or tuning. The network was trained on clean images with mild blur and light changes only.

Position error, root mean square in cm (lower is better):

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix |
|---|---|---|---|---|---|---|
| Odometry only | 52.67 | 52.67 | 52.67 | 52.67 | 52.67 | 52.67 |
| Fixed | 0.91 | 1.37 | 1.21 | 1.21 | 12.22 | 1.18 |
| Fixed with gate | 0.96 | 1.41 | 1.24 | 1.20 | 6.90 | 1.21 |
| Fixed, likelihood fit | 0.91 | 1.38 | 1.17 | 1.18 | 12.07 | 1.16 |
| Analytic | 0.96 | 1.35 | 1.15 | 1.26 | 12.03 | 1.16 |
| Learned | 0.79 | 1.21 | 1.07 | 1.19 | 11.15 | 1.05 |
| Learned with gate | 0.78 | 1.21 | 1.02 | 0.91 | 7.64 | 0.96 |
| Condition statistics | 0.91 | 1.38 | 1.11 | 1.17 | 7.29 | 1.14 |

Coverage of the 95 % ellipse in % (95 is right, lower is overconfident):

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix |
|---|---|---|---|---|---|---|
| Odometry only | 87 | 87 | 87 | 87 | 87 | 87 |
| Fixed | 91 | 90 | 63 | 80 | 1 | 80 |
| Fixed with gate | 92 | 92 | 75 | 88 | 12 | 85 |
| Fixed, likelihood fit | 94 | 92 | 74 | 86 | 1 | 85 |
| Analytic | 86 | 88 | 66 | 78 | 1 | 78 |
| Learned | 94 | 94 | 79 | 86 | 1 | 88 |
| Learned with gate | 94 | 94 | 82 | 95 | 6 | 91 |
| Condition statistics | 94 | 90 | 90 | 94 | 10 | 91 |

*Fixed* is tuned for position error on development runs; *likelihood fit* uses one noise for all detections but fits it like the network is fitted. *Condition statistics* uses the true mean squared error of each test condition, which no real robot knows. Heading error, worst error, lost runs and the normalised error squared are in [results/tables.md](results/tables.md), intervals in [results/summary.json](results/summary.json). No method with markers lost a run (error above 0.5 m).

## The hypotheses

The four hypotheses were written in the plan before any experiment. Differences are paired by run, with 95 % bootstrap intervals.

| | Hypothesis | Verdict |
|---|---|---|
| H1 | Predicted noise gives a lower position error than fixed noise, and the gain is largest when conditions change. | **First part mostly true, second part false.** The learned model gains 1.2 mm [0.9, 1.6] as in training, 1.6 mm in blur, 1.4 mm in darkness and 1.2 mm [0.4, 1.9] in the mix. In occlusion, 0.3 mm [-1.2, 1.6] is not a clear gain without the gate. The mix does not show the largest gain. |
| H2 | An analytic model of distance and viewing angle gets most of the gain in clean images, but not under blur or low light. | **False.** As in training it is no better than fixed noise: error 0.5 mm higher [0.0, 1.2], coverage 86 against 91 %. |
| H3 | With predicted noise the 95 % ellipse holds the true position close to 95 % of the time. | **Only near the training conditions.** 94 % there and in blur, 88 % in the mix, 86 % in occlusion, 79 % in darkness, 1 % with a wrong focal length. |
| H4 | Under much worse conditions the network is overconfident, and a gate limits the damage. | **Partly true.** Overconfident in darkness, occlusion and with a wrong focal length, not in blur. The gate repairs occlusion (86 to 95 %), helps little in darkness (79 to 82 %), and lowers the focal length error from 11.2 to 7.6 cm while the ellipse stays useless. |

Two cautions. The gains in position are small in absolute terms. And much of the gain in coverage over the tuned fixed noise comes from fitting by likelihood: as in training, one fixed noise fitted that way covers 94 %, the same as the network, though with a larger error.

## Second part, in progress: errors that repeat

[The second plan](docs/plan2.md) asks why the filter stays overconfident. Its first hypothesis, H5, says that most of it comes from treating repeated sightings of a marker as independent, and that a filter with a slowly changing error per marker reaches a coverage between 92 and 97 % in the changing mix and in occlusion.

![Correlation of two range errors against the travel between them, in simulation and on real robots](docs/figures/repeats_correlation.png)

- **In simulation the range errors repeat, but not per marker.** Corner refinement makes every marker look 0.36 pixels too small, so every range is too long. Taking this one number off lowers the median range error from 2.3 to 0.4 cm and the position error in the mix from 1.05 to 1.00 cm.
- **On real robots** (UTIAS recordings, two of the five robots) range errors belong to the landmark: the correlation is 0.60 for the same landmark after 2 to 5 cm of travel and 0.02 for two different ones.
- **H5 is right in the mix and wrong in occlusion.** In the mix the filter that considers the kept error (b) reaches the wanted coverage without a larger position error; the one that estimates it (a) just misses. In occlusion neither does, and (a) is worse than the plain filter. Only raising the noise by a simple count (c) comes into the wanted range in both, and one tuned factor on all variances does as well as (a) or better. On the measurements as they are, without a gate:

| Treatment of repeated errors | mix: error (cm) | mix: coverage (%) | occlusion: error (cm) | occlusion: coverage (%) |
|---|---|---|---|---|
| Fixed noise, likelihood fit | 1.16 | 85 [82, 87] | 1.18 | 86 [83, 88] |
| Learned, independent | 1.05 | 88 [86, 90] | 1.19 | 86 [84, 88] |
| Learned, scaled | 1.03 | 92 [91, 94] | 1.11 | 90 [88, 92] |
| (a) kept error estimated | 1.05 | 91 [90, 92] | 1.22 | 82 [80, 84] |
| (b) kept error considered | 1.03 | 94 [93, 95] | 1.17 | 89 [88, 91] |
| (c) noise raised by count | 1.04 | 97 [95, 97] | 1.15 | 93 [91, 94] |
| (d) spaced sightings | 1.06 | 88 [86, 90] | 1.20 | 87 [85, 88] |
| (e) covariance intersection | 3.45 | 98 [98, 99] | 4.51 | 97 [97, 98] |
| Control: random signs | 0.98 | 94 [93, 95] | 1.10 | 89 [88, 91] |

With random signs the errors keep their size but nothing repeats: this closes 92 % [78, 105] of the gap to 95 % coverage in the mix and 94 % [88, 99] in darkness, but only 33 % [22, 45] in occlusion. In occlusion 3.8 % of the detections are grossly wrong, mostly once and not again, and a filter that expects errors to last is misled by them. A gate is the better answer: with it, the plain filter covers 95 % in occlusion and 91 % in the mix, and with the range bias removed as well 95 % and 93 %.

![Position error and coverage of every treatment in the mix and in occlusion](docs/figures/repeats_treatments.png)

All treatments, conditions and metrics are in [the tables of this part](results/part2/repeated_tables.md).

### Noise that adapts, and a camera that lies

The second plan has two more hypotheses here. H6: scaling the predicted noise online repairs the overconfidence in darkness, but not with a wrong focal length. H7: estimating the focal scale as one more state cuts the position error with a wrong focal length by more than half, and costs less than 0.1 cm when the calibration is right. On the measurements as they are, without a gate:

| Method | training: error (cm) | training: coverage (%) | darkness: error (cm) | darkness: coverage (%) | focal: error (cm) | focal: coverage (%) |
|---|---|---|---|---|---|---|
| Learned, fixed calibration | 0.79 | 94 | 1.07 | 79 | 11.15 | 1 |
| Variational scale | 0.78 | 93 | 1.04 | 80 | 8.51 | 2 |
| Window scale, residuals | 0.79 | 94 | 1.09 | 79 | 8.17 | 3 |
| Window scale, innovations | 0.87 | 67 | 1.25 | 55 | 11.87 | 2 |
| Focal scale as a state | 0.87 | 92 | 1.25 | 75 | 1.20 | 62 |
| Focal scale and principal point | 0.94 | 89 | 1.33 | 75 | 1.31 | 57 |

- **H6 is wrong for darkness.** The variational scale (Särkkä and Nummenmaa, 2009) covers 80 % [77, 83] there, and no setting of it, even picked on the test runs, goes above 83 %. The overconfidence comes from errors that repeat (see above), and a scale fitted to one innovation at a time does not see that. With a wrong focal length it covers 2 %, as expected.
- **It does help in occlusion**, where some detections are grossly wrong: coverage 93 instead of 86 %, position error 0.94 instead of 1.19 cm, without a gate.
- **H7 is half right.** With the focal scale as a state the error with a wrong focal length falls from 11.15 to 1.20 cm, and the estimated scale is 1.049 for a true 1.05. The ellipse is better but still too small (62 %). With a right calibration the state costs 0.08 cm [0.05, 0.11] in conditions like the training data and 0.18 cm [0.12, 0.24] in darkness, so the limit of 0.1 cm does not hold everywhere.
- **The principal point** as a second state lowers the error with a shifted one from 3.93 to 1.28 cm; its ellipse covers only 55 %.
- **A correction made after the test runs.** The first version also applied the focal scale to the heading of a marker. The test runs showed that this was wrong: the pose solver's heading does not change on average with the focal length. That version reached 2.25 cm; its results are [kept](results/part2/adaptive_first_model.json).

![Position error and coverage with adapting noise and calibration states in seven conditions](docs/figures/adaptive.png)

**When can the focal scale be observed?** Turning on the spot, driving towards a marker, or seeing three markers at once is enough. A robot that stands still and sees one marker learns nothing about it from the measurements; only the known start pose says something. With a wrong focal length the filter then claims a standard deviation of 0.7 % while its error is 3.0 %, so it is overconfident exactly where it cannot observe.

![Standard deviation and error of the focal scale on six routes](docs/figures/observability.png)

Tables of all conditions, with and without gate and range bias: [adaptive_tables.md](results/part2/adaptive_tables.md). The classical window estimate of Mehra (1970), from innovations, fails here: the bearing noise is lost in the much larger uncertainty of the pose.

## How it works

![A rendered camera image with the detected markers outlined](docs/figures/camera_view.png)

- `markerloc/` is a plain Python library: a rendered room with ArUco markers, motion blur, darkness, sensor noise and occlusion; a differential-drive robot whose wheel odometry slips; detection and pose solving; an extended Kalman filter; the noise models.
- The network has two hidden layers of 32 units, written in NumPy. Its inputs are size in the image, viewing angle, sharpness, contrast, reprojection error and distance; its outputs are the variances of range, bearing and relative heading. It was trained on 83,040 detections from 120 runs, with five seeds.
- The analytic model fits the log variance to distance and viewing angle in the same way. It follows the idea of Adámek et al. (2023), not their formulas.
- `ros/markerloc_ros/` wraps the library in four nodes (simulator, detector, localizer, evaluator) and a launch file. A test runs them and checks that they give the same estimate as the library.

## Run it

With Python 3.12 or newer:

```bash
pip install -e ".[test,figures]"
pytest
ruff check .
PYTHONPATH=. python scripts/train_models.py     # about 25 minutes on 4 cores
PYTHONPATH=. python scripts/run_experiments.py  # about 30 minutes on 4 cores
PYTHONPATH=. python scripts/make_figures.py
PYTHONPATH=. python scripts/animate.py
PYTHONPATH=. python scripts/measure_real_repeats.py  # second part, downloads recordings
PYTHONPATH=. python scripts/measure_repeats.py  # about 10 minutes
PYTHONPATH=. python scripts/compare_repeats.py  # about 40 minutes
PYTHONPATH=. python scripts/make_figures_repeats.py
PYTHONPATH=. python scripts/compare_adaptive.py  # about 90 minutes
PYTHONPATH=. python scripts/observe_focal.py  # a few minutes
PYTHONPATH=. python scripts/make_figures_adaptive.py
pip install -e ".[report]"
python scripts/build_report.py                  # paper/report.pdf
python scripts/check_numbers.py                 # README and report against results/
```

The scripts keep recorded runs in `cache/`; delete it after a change to the simulator or the detector. With ROS 2 Jazzy:

```bash
colcon build --base-paths ros
source install/setup.bash
ros2 launch markerloc_ros demo.launch.py
```

[docs/setup.md](docs/setup.md) shows how to install ROS 2, and how to replay the recorded demo in `demo/`.

## Limits

- All results about filters are simulated, and rendered images are simpler than real ones.
- The marker map and the start pose are known, and the robot moves on a plane.
- The filter of the first part treats detections as independent, although their errors repeat (see the second part).
- One camera, one marker size, one filter. Nothing was tried on a real robot.

## License

[MIT](LICENSE)
