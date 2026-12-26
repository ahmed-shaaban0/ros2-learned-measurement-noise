# Setup

ROS 2 Jazzy and the Python libraries of this project on Ubuntu 24.04 (x86-64), installed with [micromamba](https://mamba.readthedocs.io/) from the `conda-forge` and `robostack-jazzy` channels. It does not use `packages.ros.org`, an apt installation of ROS or root rights, and everything goes under your home directory. The only host it downloads from is `conda.anaconda.org`.

## Install

`curl`, `bzip2`, `tar` and CA certificates are needed. If any is missing:

```bash
sudo apt-get update && sudo apt-get install -y curl bzip2 tar ca-certificates
```

Then, from the root of the repository:

```bash
# micromamba, a single program
mkdir -p "$HOME/.local/bin"
tmp=$(mktemp -d)
curl -fsSL -o "$tmp/micromamba.tar.bz2" https://conda.anaconda.org/conda-forge/linux-64/micromamba-2.10.0-1.tar.bz2
tar -xjf "$tmp/micromamba.tar.bz2" -C "$tmp" bin/micromamba
install -m 755 "$tmp/bin/micromamba" "$HOME/.local/bin/micromamba"
rm -rf "$tmp"

# the environment
export MAMBA_ROOT_PREFIX="$HOME/micromamba"
"$HOME/.local/bin/micromamba" create -y --channel-priority strict -f environment.yml
```

## Check

```bash
"$HOME/.local/bin/micromamba" run -n ros2-noise python scripts/check_environment.py
```

A publisher in a second process sends a message to a subscriber, OpenCV draws an ArUco marker and detects it in the same Python, and `pytest` and `ruff` are started once. The output of a successful run:

```text
Python 3.12.16, ROS_DISTRO=jazzy
NumPy 2.5.5, SciPy 1.18.1, OpenCV 4.13.0
ok    publish/subscribe: message received from a second process
ok    ArUco: marker 7 detected, corner error 0.00 px
ok    pytest: pytest 9.2.0
ok    ruff: ruff 0.17.8
```

## Use

To work inside the environment in a `bash` shell:

```bash
export MAMBA_ROOT_PREFIX="$HOME/micromamba"
eval "$("$HOME/.local/bin/micromamba" shell hook --shell bash)"
micromamba activate ros2-noise
```

## The ROS 2 package

Inside the environment, from the root of the repository:

```bash
colcon build --base-paths ros
source install/setup.bash
ros2 launch markerloc_ros demo.launch.py
```

The launch file starts a simulated robot, the marker detector, the filter and an evaluator, which writes `metrics.json` after 60 s. Arguments include `condition:=blur` (also `same`, `dark`, `occlusion`, `focal`, `mix`), `noise_model:=fixed` (also `fixed_likelihood`, `analytic`, `learned`), `gate:=16.27` and `seed:=20001`; `--show-args` lists them all. `rviz:=true` opens the layout in `ros/markerloc_ros/rviz/`. RViz is not part of the environment: add `ros-jazzy-rviz2` with `micromamba install` first.

The test that compares the nodes with the library:

```bash
launch_test ros/markerloc_ros/test/test_launch.py
```

## Recorded demo

`demo/run_bag` holds 30 s of one run (seed 20000, changing mix, learned noise): wheel odometry, detections and the true pose, without images. To filter it again, start these two in the background or in their own terminals, then play the bag:

```bash
ros2 run markerloc_ros localizer --ros-args -p seed:=20000 -p duration:=30.0
ros2 run markerloc_ros evaluator --ros-args -p duration:=30.0 -p output:=replay.json
ros2 bag play demo/run_bag --topics /wheel_odometry /detections /true_pose
```

It was recorded with `ros2 bag record -o demo/run_bag /clock /wheel_odometry /detections /true_pose /markers` while the demo ran with `duration:=30.0`.

## Time and disk space

Measured on 2026-12-24 with 4 CPU cores, 16 GB of RAM and no GPU. Both installs started without micromamba or a package cache.

| | |
|---|---|
| Install, first run | 64 s |
| Install, second run after deleting everything | 32 s |
| micromamba | 19 MB |
| Environment alone | 2.4 GB |
| Environment and package cache together | 3.4 GB |

Matplotlib and colcon were added to `environment.yml` after these measurements, so the environment is now somewhat larger.

The time depends mostly on the network. Files are shared between the environment and the cache, so their sizes do not add up. `micromamba clean --all --yes` removes cached files that are no longer needed.

The machine used already had `curl`, `bzip2`, `tar` and the certificates, so the `apt-get` line above was not run there.

## Versions

`environment.yml` fixes Python to 3.12, the version of ROS 2 Jazzy on Ubuntu 24.04, and OpenCV to 4.x. Other packages are not pinned, so a later install can pick newer builds than those above.
