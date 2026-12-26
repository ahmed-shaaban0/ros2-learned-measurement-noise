"""Shared by the scripts: record runs in parallel and keep them on disk."""

import pickle
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2

from markerloc.conditions import record_condition

ROOT = Path(__file__).resolve().parents[1]
# Delete this folder after a change to the simulator or the detector.
CACHE = ROOT / "cache"


def cached_recording(condition, seed):
    path = CACHE / f"{condition}_{seed}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    recording = record_condition(condition, seed)
    CACHE.mkdir(exist_ok=True)
    part = path.with_suffix(".part")
    part.write_bytes(pickle.dumps(recording))
    part.replace(path)
    return recording


def pool():
    return ProcessPoolExecutor(initializer=cv2.setNumThreads, initargs=(1,))


def recordings(workers, condition, seeds):
    runs = list(workers.map(partial(cached_recording, condition), seeds))
    print(f"recorded {len(runs)} runs, condition {condition}", flush=True)
    return runs
