"""Read the UTIAS multi-robot recordings (Leung et al., 2011).

The files are downloaded when they are needed, checked and kept in a folder.
Only the recordings and robots with a checksum below can be read.
"""

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .geometry import wrap

SOURCE = (
    "https://raw.githubusercontent.com/CAOR-MINES-ParisTech/esde/master/experiments/"
)
# First 16 digits of the SHA-256 of every file.
CHECKSUMS = {
    "MRCLAM1/Barcodes.dat": "11049b54d75d8142",
    "MRCLAM1/Landmark_Groundtruth.dat": "682c416aafb06699",
    "MRCLAM1/Robot1_Groundtruth.dat": "c6e6f1d4bd241e86",
    "MRCLAM1/Robot1_Measurement.dat": "3257dd730fe65773",
    "MRCLAM1/Robot1_Odometry.dat": "51a3f6362684a399",
    "MRCLAM1/Robot3_Groundtruth.dat": "cd389d151679d805",
    "MRCLAM1/Robot3_Measurement.dat": "2ad96e0d6a4fab5e",
    "MRCLAM1/Robot3_Odometry.dat": "787fe8b11d2506d7",
    "MRCLAM2/Barcodes.dat": "2aeae2aaf177dcbb",
    "MRCLAM2/Landmark_Groundtruth.dat": "199273ee1299d303",
    "MRCLAM2/Robot1_Groundtruth.dat": "770e2c9af2ca806d",
    "MRCLAM2/Robot1_Measurement.dat": "a2382d2c4279d80a",
    "MRCLAM2/Robot1_Odometry.dat": "50aaf32d4ca0794a",
    "MRCLAM2/Robot3_Groundtruth.dat": "cfd680c47695e7dc",
    "MRCLAM2/Robot3_Measurement.dat": "595d823da80f4756",
    "MRCLAM2/Robot3_Odometry.dat": "c4b5d0c35af793d7",
    "MRCLAM3/Barcodes.dat": "8363682c3b19a248",
    "MRCLAM3/Landmark_Groundtruth.dat": "00131f57786bf489",
    "MRCLAM3/Robot1_Groundtruth.dat": "21b820b513e23f15",
    "MRCLAM3/Robot1_Measurement.dat": "86d0833cbd38110f",
    "MRCLAM3/Robot1_Odometry.dat": "57cd813055f14eef",
    "MRCLAM3/Robot3_Groundtruth.dat": "a13d9c44767f54d5",
    "MRCLAM3/Robot3_Measurement.dat": "f657db27e2848598",
    "MRCLAM3/Robot3_Odometry.dat": "cd622b189669d0f6",
}
# In recording 1 the places of these two landmarks are exchanged: both robots that
# were looked at see each of them where the other one should be, to within 10 cm.
EXCHANGED = {1: (11, 17)}
MAX_GAP = 0.3  # seconds between two true poses; sightings in longer gaps are dropped


@dataclass(frozen=True)
class RealRun:
    """One robot in one recording. Times are in seconds from the first pose."""

    truth: np.ndarray  # time, x, y, heading (N, 4)
    odometry: np.ndarray  # time, forward speed, turn rate (N, 3)
    sightings: np.ndarray  # time, range, bearing (N, 3), landmarks only
    ids: np.ndarray  # landmark of every sighting (N,)
    landmarks: dict  # landmark -> (x, y)


def fetch(name, folder):
    """The numbers in one file, downloaded if it is not in the folder yet."""
    path = Path(folder) / name
    if not path.exists():
        with urllib.request.urlopen(SOURCE + name, timeout=60) as reply:
            content = reply.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        part.write_bytes(content)
        part.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest()[:16] != CHECKSUMS[name]:
        raise ValueError(f"wrong checksum: {name}")
    return np.loadtxt(path, comments="#", ndmin=2)


def in_gap(times, at, longest=MAX_GAP):
    """Whether a time lies outside the samples at or in a long gap between them."""
    after = np.searchsorted(at, times)
    outside = (after == 0) | (after == len(at))
    after = np.clip(after, 1, len(at) - 1)
    return outside | (at[after] - at[after - 1] > longest)


def read_run(recording, robot, folder, repair=True):
    """One RealRun. Sightings of other robots and unknown codes are left out.

    repair exchanges the landmarks in EXCHANGED.
    """
    base = f"MRCLAM{recording}/"
    codes = {int(code): int(i) for i, code in fetch(base + "Barcodes.dat", folder)}
    places = fetch(base + "Landmark_Groundtruth.dat", folder)
    landmarks = {int(row[0]): row[1:3] for row in places}
    if repair and recording in EXCHANGED:
        a, b = EXCHANGED[recording]
        landmarks[a], landmarks[b] = landmarks[b], landmarks[a]
    truth, seen, odometry = (
        fetch(f"{base}Robot{robot}_{kind}.dat", folder)
        for kind in ("Groundtruth", "Measurement", "Odometry")
    )
    ids = np.array([codes.get(int(code), -1) for code in seen[:, 1]])
    known = np.isin(ids, list(landmarks)) & ~in_gap(seen[:, 0], truth[:, 0])
    start = truth[0, 0]
    for table in (truth, seen, odometry):
        table[:, 0] -= start
    return RealRun(truth, odometry, seen[known][:, [0, 2, 3]], ids[known], landmarks)


def true_poses(run, times):
    """The true pose at the given times, linear between two samples."""
    at = run.truth[:, 0]
    heading = np.unwrap(run.truth[:, 3])
    columns = [run.truth[:, 1], run.truth[:, 2], heading]
    return np.stack([np.interp(times, at, c) for c in columns], axis=1)


def sighting_errors(run):
    """Measured minus true (range, bearing) of every sighting."""
    poses = true_poses(run, run.sightings[:, 0])
    offset = np.array([run.landmarks[i] for i in run.ids]) - poses[:, :2]
    distance = np.hypot(offset[:, 0], offset[:, 1])
    bearing = np.arctan2(offset[:, 1], offset[:, 0]) - poses[:, 2]
    errors = run.sightings[:, 1:] - np.stack([distance, bearing], axis=1)
    errors[:, 1] = wrap(errors[:, 1])
    return errors


def travel(run, times):
    """Distance driven until the given times, from the odometry."""
    t, speed = run.odometry[:, 0], np.abs(run.odometry[:, 1])
    driven = np.concatenate([[0.0], np.cumsum(speed[:-1] * np.diff(t))])
    return np.interp(times, t, driven)
