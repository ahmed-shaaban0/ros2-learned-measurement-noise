# When Should a Robot Trust Its Camera?

Learned measurement noise for marker-based localisation in ROS 2.

A mobile robot combines wheel odometry with camera measurements of known markers in a Kalman filter. The filter has to be told how wrong each measurement may be, and most systems use one fixed number for all of them. This project trains a small network that predicts the error of each detection, and asks whether the robot then knows better where it is, and how well it knows it, also in blur, darkness and occlusion it was not trained on.

**Status:** in progress. The simulator and the filter (milestone 1 of [the plan](docs/plan.md)) are finished. The ROS 2 nodes and the learned noise model come next, so the question is not answered yet.

## What works now

A plain Python library, `markerloc`, that does not need ROS:

- a rendered room with ArUco markers on the walls, with motion blur, low light, sensor noise and partial occlusion,
- a differential-drive robot with wheel odometry that slips,
- marker detection, pose solving and image features for each detection,
- an extended Kalman filter on position and heading, with an optional gate on the innovation.

![A rendered camera image with the detected markers outlined](docs/figures/camera_view.png)

![Top view of one run: true route, odometry only and the filter](docs/figures/route.png)

## First check of the filter

The fixed measurement noise was chosen by grid search on 20 development runs. The table shows 20 other runs of 60 s each, in clean images with mild blur. Position and heading errors are root mean squares, averaged over the runs. A run is lost if the error ever exceeds 0.5 m. Coverage is the share of time the true position is inside the 95 % ellipse.

| Method | Position error | Heading error | Coverage | Lost runs |
|---|---|---|---|---|
| Odometry only | 0.642 m | 0.528 rad | 74 % | 19 of 20 |
| Filter, fixed noise | 0.010 m | 0.014 rad | 88 % | 0 of 20 |
| Filter, fixed noise and gate | 0.026 m | 0.023 rad | 89 % | 1 of 20 |

The filter with fixed noise is somewhat overconfident: its 95 % ellipse holds the true position less often than it should. The gate did not help here. In one run the estimate drifted and the gate then rejected the correct detections.

This is a check of the pipeline, not the experiment of the plan. The raw results are in [results/filter_fixed_noise.json](results/filter_fixed_noise.json).

## Run it

With Python 3.12:

```bash
pip install -e ".[test,figures]"
pytest
ruff check .
python scripts/evaluate_filter.py   # table and figures, about 20 minutes on 4 cores
```

For the environment with ROS 2 Jazzy, see [docs/setup.md](docs/setup.md). Inside it, do not use `pip`; run the script with `PYTHONPATH=.`.

## License

[MIT](LICENSE)
