# Research plan, part 2: errors that repeat, a camera that lies, and a real robot

The first part ([plan.md](plan.md)) showed in simulation that predicted measurement noise gives a small gain in position and a more honest filter. It also showed two failures: the filter stays overconfident in hard conditions, and no noise model helps when the camera is wrongly calibrated. This part works on both, and leaves the simulator for recordings of a real robot.

## What the first part left open

- The filter treats detections as independent. A marker seen again from almost the same place repeats much of its error.
- With a wrong focal length the error is above 11 cm and the 95 % ellipse holds the robot 1 % of the time. This is a bias, and a variance cannot describe a bias.
- Everything was simulated.

## Data of a real robot

The UTIAS multi-robot data set (Leung et al., 2011): five robots drive among 15 landmarks with barcodes. Each recording has the wheel odometry, range and bearing from a camera, and the true poses from a motion capture system. Recordings 1 to 7 are read at run time from `https://raw.githubusercontent.com/CAOR-MINES-ParisTech/esde/master/experiments/MRCLAM<1..7>/`, with checksums. They are not copied into this repository.

**A first look, 28 December 2026,** at robots 1 and 3 in all seven recordings (81,791 sightings of landmarks), before the hypotheses below were written:

| Bearing of the landmark (rad) | Median range error (cm) | Robust standard deviation (cm) |
|---|---|---|
| 0.00 to 0.08 | 7.8 | 2.1 |
| 0.08 to 0.18 | 5.8 | 2.5 |
| 0.18 to 0.28 | 1.2 | 3.7 |
| 0.28 to 0.40 | -7.3 | 7.2 |
| 0.40 to 0.57 | -21.3 | 14.3 |

So the range error depends strongly on where the landmark is in the image, and it is mostly a bias. Two range errors of the same landmark within two seconds have a correlation of 0.94. About 1.5 % of the ranges are wrong by more than 1 m. These numbers have to be computed again by a script of this repository.

*Corrected on 29 December 2026 (`scripts/measure_real_repeats.py`, robots 1 and 3 in recordings 1 to 3):* the ranges that are wrong by more than 1 m are almost all in recording 1 (1,178 of 1,190), where the places of landmarks 11 and 17 are exchanged. With the exchange undone, 12 are left, none of them in recording 1. The correlation of neighbouring range errors is 0.99 before and 0.93 after. The reader in `markerloc/utias.py` undoes the exchange.

Because robots 1 and 3 were looked at, **robots 2, 4 and 5 are the test robots**. For every robot, recordings 1 to 3 are for fitting, 4 for choosing settings, and 5 to 7 for testing. Sightings of other robots are not used.

## Questions and hypotheses

Written on 28 December 2026, after the first part and after the first look above, before any experiment of this part. A hypothesis that turns out wrong is reported as wrong.

- **H5, repeated errors.** Most of the overconfidence left in the changing mix and in occlusion comes from treating repeated sightings as independent. A filter that carries a slowly changing error per marker has a coverage between 92 and 97 % there, without a larger position error.
- **H6, noise that adapts.** Scaling the predicted noise online from the innovations repairs the overconfidence in darkness, but not with a wrong focal length.
- **H7, calibration while driving.** Estimating the focal scale as one more state cuts the position error with a wrong focal length by more than half, and costs less than 0.1 cm when the calibration is right.
- **H8, a real robot.** On the real recordings, a network that predicts bias and variance of each sighting has a lower position error and a better coverage than one fixed noise tuned with the same care, and most of the gain comes from the bias.
- **H9, the estimator.** The noise model matters more than the estimator: going from the filter to a sliding-window smoother with robust losses gains less than going from fixed to predicted noise.

## Methods

1. **Repeated errors.** Measure the correlation of the errors over time and over the distance driven, in simulation and in the recordings. Then compare: (a) a state per marker for range, bearing and heading that decays with the distance driven (first-order Gauss-Markov), (b) the same error considered but not estimated (Schmidt filter), (c) noise raised by the number of recent sightings, (d) using a marker again only after enough motion, (e) covariance intersection (Julier and Uhlmann, 1997) as the cautious extreme. The time constants come from training data.
   *Added on 29 December 2026, after a look at training runs and before any test run was filtered:* the range error is mostly a bias that all markers share, because corner refinement makes every marker look about a third of a pixel too small. An error kept per marker is the wrong model for that. So every treatment runs on two inputs: as measured, and with this bias removed by one number from the training runs (networks fitted again). Two more controls: all predicted variances times one tuned factor, and the plain filter on the same errors with random signs, which keeps their sizes but not their repetition. The last one shows how much of the overconfidence comes from repeated errors at all.
2. **Adapting online.** A scale on the predicted noise, estimated with variational Bayes (Särkkä and Nummenmaa, 2009), with a classical innovation-based estimate (Mehra, 1970) for comparison.
3. **Calibration as a state.** Focal scale and principal point in the state (Civera et al., 2009, for the idea). Show on which routes the focal scale can be observed at all, and what the filter does when it cannot.
   *Fixed on 30 December 2026, before any test run was filtered with methods 2 or 3.* Method 2 estimates one factor per component (range, bearing, heading) on the learned noise. The innovation-based estimate cannot see the bearing noise, even where the filter's model is right, so the same window estimate from the residuals is a second classical comparison. The memory of each (forgetting factor, window) is chosen by the negative log likelihood of the true position on the development runs, separately without and with gate. Method 3 starts from a standard deviation of 0.03 for the logarithm of the focal scale and of 0.02 (10 pixels) for the principal point; other values are reported as a sensitivity and not used to choose. A new test condition, `centre`, shifts the true principal point by 10 pixels, with the seeds of the other conditions.
   *Changed on 30 December 2026, after the first test runs:* the focal scale no longer acts on the relative heading in the measurement model. The pose solver's heading does not change on average with a wrong focal length (checked on rooms that are neither training nor test rooms; the need for the check came from the test runs). The results of the first version are kept in `results/part2/adaptive_first_model.json`.
4. **Real robot.** Inputs of the network: measured range, bearing, turn rate, speed, time since the last sighting of this landmark. Outputs: bias and variance of range and bearing. Baselines tuned on the same data: fixed noise, fixed noise with gate, a polynomial bias correction with fixed noise. Outliers need an explicit treatment in every method. Fitted per robot, and also fitted on some robots and used on another one.
5. **Sliding-window smoother.** Gauss-Newton over the last poses with marginalisation, in NumPy and SciPy, with Huber and dynamic covariance scaling (Agarwal et al., 2013) as robust losses (Dellaert and Kaess, 2017, for the formulation).
6. **ROS 2 in C++.** The filter as a `rclcpp` node with Eigen. A test shows the same estimate as the Python library to 1e-6 on a recorded bag. Latency per detection and the largest rate without lost messages are measured for both nodes.

## Evaluation

- Simulation: the test runs, conditions and intervals of the first part, so both parts can be compared run by run. Settings come from development runs.
- Real recordings: position and heading error, coverage of the 95 % ellipse, normalised error squared, share of time lost (error above 0.5 m). Runs are cut into windows of 60 s that start from the true pose with a realistic error, and whole recordings are run as well. Intervals by bootstrap over recordings and robots, not over time steps.
- **Judging H5 to H7:** by the numbers in the hypotheses, with the 95 % interval. All on the measurements as they are, without gate, with the learned noise; the other cases are reported next to it. *Added on 30 December 2026, before the test runs:* for H6 "repairs" means a coverage between 92 and 97 % in darkness, as for H5, and it is judged on the variational filter; "not with a wrong focal length" means that the coverage there stays outside that range. H7 compares the filter with the focal scale alone as a state with the plain filter. For H5 "without a larger position error" means that the interval of the paired difference to the plain filter does not lie above zero; the test is made on the input as measured, without gate, and the other cases are reported next to it. **H8:** interval of the paired difference on the test robots below zero; the share of the bias is read from a version that corrects the bias but keeps a fixed variance. **H9:** both gains with intervals, on the simulated mix and on the recordings.

## Milestones

- [x] **5. Repeated errors.** Correlation measured, the five treatments, tests (a simulated error with known correlation is recovered, the filter is consistent when the model is right), first answer to H5.
- [x] **6. Adapting and calibrating.** Online scale, focal scale as a state, observability, tests, first answers to H6 and H7.
- [ ] **7. A real robot.** Reader with checksums, the table of the first look computed again, bias and variance networks, all baselines, results on the test robots, figures, first answer to H8.
- [ ] **8. Smoother and C++ node.** The smoother on simulation and recordings, the C++ node with its equality test in continuous integration, latency, an animation of a real recording, first answer to H9.
- [ ] **9. Final runs and second report.** Best combination on everything, statistics, a six-page report `paper/report2.typ` and `paper/report2.pdf`, README with both parts, every number checked against the result files.

## Working rules

The rules of [plan.md](plan.md) stay in force. Added after the first part:

- `scripts/repeat_rows.py` draws stored result rows at random, computes them again in a fresh process and compares them. It is run before a result is reported, and its outcome goes into the log.
- No function changes a setting that another run can see. Settings are passed as arguments.
- New results get their own files (`results/part2/`). The files of the first part are not overwritten.
