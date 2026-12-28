# Research plan: when should a robot trust its camera?

## Question

A mobile robot combines wheel odometry with camera measurements of known markers in an extended Kalman filter. The filter has to be told how wrong each measurement may be. Most systems use one fixed number, although a far, blurred or tilted marker is much worse than a near and sharp one. **Does a small network that predicts the error of each detection give better localisation and a more honest filter, and does it still help in conditions it was not trained on?**

## Hypotheses (written before any experiment)

- **H1.** Predicted noise gives a lower position error than the best fixed noise, and the gain is largest when conditions change during the run.
- **H2.** An analytic model based on distance and viewing angle (Adámek et al., 2023) gets most of the gain in clean images, but not under blur or low light, which it cannot see.
- **H3.** The filter with predicted noise is better calibrated: its 95 % ellipse contains the true position close to 95 % of the time.
- **H4.** Under conditions much worse than in training, the network becomes overconfident. A gate on the innovation limits the damage.

A hypothesis that turns out wrong is reported as wrong.

## System

A ROS 2 Jazzy package in Python. The algorithms live in a plain library, and the nodes are thin wrappers around it, so thousands of runs can be done faster than real time without ROS, and a test shows that both ways give the same estimate.

| Node | Job |
|---|---|
| `simulator` | Differential-drive robot in a room with ArUco markers on the walls. Publishes wheel odometry with slip, camera images and the true pose. |
| `detector` | Finds markers with OpenCV, solves for the pose, computes image features, attaches the predicted noise. |
| `localizer` | Extended Kalman filter on (x, y, heading). Publishes the pose, its covariance and the transform. |
| `evaluator` | Compares the estimate with the true pose and writes the metrics. |

- **Images** are rendered by projecting the marker textures, with motion blur from the robot's real turning speed and exposure time, low light, sensor noise, and partial occlusion.
- **Launch file** with parameters for the condition and the noise model, an RViz layout, and a recorded bag for a quick demo.

## Noise models

1. **Fixed**, tuned by grid search on the training conditions.
2. **Fixed with a chi-square gate** on the innovation.
3. **Analytic:** a function of distance and viewing angle fitted to the training data.
4. **Learned:** a small network from the detection's features (size in pixels, viewing angle, sharpness, contrast, reprojection error, distance) to the variances of range, bearing and relative heading, trained with the Gaussian likelihood.
5. **Learned with the gate.**
6. **Condition statistics:** one noise per condition, the true mean squared error of its test detections. Planned as an "oracle" and upper bound; it is not an upper bound, because it cannot tell a good detection from a bad one, and the learned model does better in several conditions.
7. **Fixed, fitted by likelihood** (added with the experiments): separates what the network gains by looking at each detection from what it gains by the way it is fitted.

## Evaluation

- Training on clean images with mild blur and light changes. Testing in new rooms, in the same conditions and in harder ones: strong blur, darkness, occlusion, a wrong focal length, and a mix that changes during the run.
- 50 random routes per condition, the same routes and noise seeds for every model, five training seeds for the network.
- Metrics: position and heading error (root mean square), worst error, coverage of the 95 % ellipse, normalised estimation error squared, share of runs that get lost (over 0.5 m).
- 95 % bootstrap intervals over routes, paired by route.

## Milestones

- [x] **1. Simulator and filter.** Rendering, robot and odometry model, marker detection, Kalman filter with fixed noise, tests (projection against OpenCV, filter Jacobians against finite differences, filter consistency when the noise is known), continuous integration.
- [x] **2. ROS 2 and the learned noise.** The four nodes, launch file, a build and launch test in continuous integration with the official ROS image, data set of detection errors, the network and the analytic model, first comparison.
- [x] **3. Experiments.** All conditions and noise models, statistics, figures, an animation of one run, hypotheses checked one by one.
- [x] **4. Report.** Four-page report in `paper/`, final README, every number checked against the result files.

The second part, milestones 5 to 9, is planned in [plan2.md](plan2.md).

## Working rules

- Every number in the README and the report comes from a script in this repository. Raw results are stored in `results/` as CSV or JSON, with seeds and settings.
- Settings are chosen on training or development conditions, never on test conditions, and baselines are tuned with the same care as the proposed method.
- Negative results and wrong hypotheses are reported like any other result. If the plan has to change, it is changed here, with the reason.
- `docs/log.md` is the lab log: short dated entries with what was done, the main numbers, decisions and open problems.
- `ruff` and the tests pass on every commit. Large jobs save partial results and can resume.
- The report is written in Typst (`paper/report.typ`, `paper/report.pdf`), four pages in two columns: abstract, question, related work, method, experiments, results with intervals, the hypotheses one by one, limits. It cites the works in `docs/references.bib`, each only for what it says.
- The final README starts with the main result and figure, followed by the results table, how it works, how to run it, limits and a link to the report. A script checks every number in the README and the report against the result files.

## Known limits

Rendered images are simpler than real ones, marker positions are assumed to be known, and the robot moves on a plane.
