"""Noise models: each one gives the 3x3 measurement covariance of a detection."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .detector import FEATURES

MODELS_FILE = Path(__file__).with_name("models.json")
# Smallest and largest standard deviation a fitted model may give:
# range (m), bearing (rad), relative heading (rad).
MIN_STD = np.array([0.005, 0.0001, 0.005])
MAX_STD = np.array([2.0, 0.1, 2.0])


@dataclass(frozen=True)
class FixedNoise:
    """The same standard deviations for every detection."""

    range_std: float  # metres
    bearing_std: float  # radians
    heading_std: float  # radians

    def __call__(self, detection):
        return np.diag([self.range_std, self.bearing_std, self.heading_std]) ** 2


def clip_variance(log_variance):
    return np.clip(np.exp(log_variance), MIN_STD**2, MAX_STD**2)


def analytic_terms(features):
    """Terms of distance and viewing angle for features (N, 6)."""
    view = features[:, FEATURES.index("view_angle")]
    distance = features[:, FEATURES.index("distance")]
    return np.stack(
        [np.ones_like(view), np.log(distance), view, view**2], axis=1
    )


@dataclass(frozen=True)
class AnalyticNoise:
    """Log variance linear in the terms of distance and viewing angle."""

    weights: np.ndarray  # (4, 3)

    def variances(self, features):
        return clip_variance(analytic_terms(features) @ self.weights)

    def __call__(self, detection):
        return np.diag(self.variances(detection.features[None])[0])


def network_inputs(features):
    """Features (N, 6) with the skewed ones on a log scale."""
    inputs = np.array(features, dtype=float)
    for name in ("size_px", "distance"):
        inputs[:, FEATURES.index(name)] = np.log(inputs[:, FEATURES.index(name)])
    i = FEATURES.index("reprojection_error")
    inputs[:, i] = np.log(inputs[:, i] + 0.01)
    return inputs


def forward(layers, inputs):
    """Output of a network with tanh layers and a linear last layer."""
    activations = [inputs]
    for weight, bias in layers[:-1]:
        activations.append(np.tanh(activations[-1] @ weight + bias))
    weight, bias = layers[-1]
    return activations[-1] @ weight + bias, activations


@dataclass(frozen=True)
class LearnedNoise:
    """A small network from the features to the three log variances."""

    mean: np.ndarray  # of the inputs in training
    std: np.ndarray
    layers: list  # (weight, bias) pairs

    def variances(self, features):
        inputs = (network_inputs(features) - self.mean) / self.std
        return clip_variance(forward(self.layers, inputs)[0])

    def __call__(self, detection):
        return np.diag(self.variances(detection.features[None])[0])


def save_models(models, path=MODELS_FILE):
    """Write the fixed, analytic and learned models to a JSON file."""
    data = {
        "fixed": vars(models["fixed"]),
        "fixed_likelihood": vars(models["fixed_likelihood"]),
        "analytic": models["analytic"].weights.tolist(),
        "learned": [
            {
                "mean": m.mean.tolist(),
                "std": m.std.tolist(),
                "layers": [[w.tolist(), b.tolist()] for w, b in m.layers],
            }
            for m in models["learned"]
        ],
    }
    Path(path).write_text(json.dumps(data) + "\n")


def load_models(path=MODELS_FILE):
    """The models written by save_models; "learned" has one per training seed."""
    data = json.loads(Path(path).read_text())
    return {
        "fixed": FixedNoise(**data["fixed"]),
        "fixed_likelihood": FixedNoise(**data["fixed_likelihood"]),
        "analytic": AnalyticNoise(np.array(data["analytic"])),
        "learned": [
            LearnedNoise(
                np.array(m["mean"]),
                np.array(m["std"]),
                [(np.array(w), np.array(b)) for w, b in m["layers"]],
            )
            for m in data["learned"]
        ],
    }
