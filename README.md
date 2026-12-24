# When Should a Robot Trust Its Camera?

Learned measurement noise for marker-based localisation in ROS 2.

A mobile robot combines wheel odometry with camera measurements of known markers in a Kalman filter. The filter has to be told how wrong each measurement may be, and most systems use one fixed number for all of them. This project trains a small network that predicts the error of each detection, and asks whether the robot then knows better where it is, and how well it knows it, also in blur, darkness and occlusion it was not trained on.

**Status:** in progress. The question, hypotheses, methods and milestones are in [docs/plan.md](docs/plan.md). Results are added here as the milestones are finished.

## License

[MIT](LICENSE)
