import numpy as np
import pytest

from markerloc.conditions import TEST_CONDITIONS, record_condition, schedule
from markerloc.noise import FEATURES, load_models, save_models
from markerloc.train import fit_analytic, fit_fixed, fit_network, likelihood_loss


def synthetic(rng, n):
    """Errors whose size grows with the distance and shrinks with sharpness."""
    features = rng.uniform([20, 0, 0.1, 50, 0.01, 0.5], [90, 1, 0.5, 200, 0.3, 4], (n, 6))
    distance = features[:, FEATURES.index("distance")]
    sharpness = features[:, FEATURES.index("sharpness")]
    std = np.outer(0.01 * distance / sharpness, [1.0, 0.1, 2.0])
    return features, rng.normal(0.0, std), std**2


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(0)
    train, validation = synthetic(rng, 4000), synthetic(rng, 1000)
    network, _ = fit_network(train[:2], validation[:2], seed=0, epochs=30)
    models = {
        "fixed": fit_fixed(train[1]),
        "fixed_likelihood": fit_fixed(train[1]),
        "analytic": fit_analytic(*train[:2], epochs=30),
        "learned": [network],
    }
    return models, validation


def test_network_finds_variances_the_analytic_model_cannot(fitted):
    models, (features, errors, variance) = fitted
    best = likelihood_loss(errors, variance)
    learned = likelihood_loss(errors, models["learned"][0].variances(features))
    analytic = likelihood_loss(errors, models["analytic"].variances(features))
    assert learned < best + 0.1
    assert analytic > learned + 0.1


def test_models_survive_saving(fitted, tmp_path):
    models, (features, _, _) = fitted
    save_models(models, tmp_path / "models.json")
    again = load_models(tmp_path / "models.json")
    assert again["fixed"] == models["fixed"]
    for name in ("analytic",):
        assert np.allclose(
            again[name].variances(features), models[name].variances(features)
        )
    assert np.allclose(
        again["learned"][0].variances(features), models["learned"][0].variances(features)
    )


def test_stored_models_load():
    assert len(load_models()["learned"]) == 5


def test_mix_goes_through_every_kind_and_others_stay():
    mix = schedule("mix", 1, 60.0)
    assert len({mix(step) for step in range(1, 1201)}) == 4
    for name in TEST_CONDITIONS[:-1]:
        condition = schedule(name, 1, 60.0)
        assert condition(1) == condition(1200)


def test_wrong_focal_length_changes_the_measurements_only():
    same = record_condition("same", 3, 2.0)
    focal = record_condition("focal", 3, 2.0)
    assert np.array_equal(same.poses, focal.poses)
    assert focal.camera == same.camera
    first = {d.id: d.z for f in same.frames.values() for d in f}
    second = {d.id: d.z for f in focal.frames.values() for d in f}
    assert any(not np.allclose(first[i], second[i]) for i in first.keys() & second.keys())
