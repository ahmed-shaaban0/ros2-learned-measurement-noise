"""Fit the noise models to detection errors with the Gaussian likelihood.

The loss of one component with error e and predicted variance v is
(log v + e^2 / v) / 2.
"""

import numpy as np

from .noise import (
    AnalyticNoise,
    FixedNoise,
    LearnedNoise,
    analytic_terms,
    forward,
    network_inputs,
)


def likelihood_loss(errors, variances):
    """Mean negative log likelihood, without the constant."""
    return float(np.mean(0.5 * (np.log(variances) + errors**2 / variances)))


def fit_fixed(errors):
    """The most likely fixed variances are the mean squared errors."""
    return FixedNoise(*np.sqrt(np.mean(errors**2, axis=0)).tolist())


def adam(parameters, gradient, count, rng, epochs, rate, batch=256, after=None):
    """Minimise in place; gradient(rows) gives one array per parameter."""
    first = [np.zeros_like(p) for p in parameters]
    second = [np.zeros_like(p) for p in parameters]
    t = 0
    for epoch in range(epochs):
        order = rng.permutation(count)
        # The rate falls to zero along a half cosine.
        now = rate * 0.5 * (1.0 + np.cos(np.pi * epoch / epochs))
        for start in range(0, count, batch):
            t += 1
            grads = gradient(order[start : start + batch])
            for p, g, m, v in zip(parameters, grads, first, second, strict=True):
                m += 0.1 * (g - m)
                v += 0.001 * (g**2 - v)
                step = m / (1 - 0.9**t) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
                p -= now * step
        if after is not None:
            after()


def output_gradient(log_variance, squared):
    """Derivative of the loss by the predicted log variances."""
    # Clipped so that one gross error cannot throw the fit around.
    return 0.5 * (1.0 - np.minimum(squared * np.exp(-log_variance), 100.0))


def fit_analytic(features, errors, seed=0, epochs=60):
    terms = analytic_terms(features)
    squared = errors**2
    weights = np.zeros((terms.shape[1], 3))
    weights[0] = np.log(squared.mean(axis=0))

    def gradient(rows):
        x = terms[rows]
        return [x.T @ output_gradient(x @ weights, squared[rows]) / len(rows)]

    adam([weights], gradient, len(terms), np.random.default_rng(seed), epochs, 0.02)
    return AnalyticNoise(weights)


def fit_network(train, validation, seed, hidden=32, epochs=60, rate=0.01):
    """Train the network and keep the weights with the best validation loss.

    train and validation are (features, errors) pairs. Returns the model and
    its validation loss.
    """
    rng = np.random.default_rng(seed)
    inputs = network_inputs(train[0])
    mean, std = inputs.mean(axis=0), inputs.std(axis=0)
    inputs = (inputs - mean) / std
    squared = train[1] ** 2
    sizes = [inputs.shape[1], hidden, hidden, 3]
    layers = [
        (rng.normal(0.0, 1.0 / np.sqrt(a), (a, b)), np.zeros(b))
        for a, b in zip(sizes[:-1], sizes[1:], strict=True)
    ]
    # Start at the best fixed variances.
    layers[-1][0][:] *= 0.1
    layers[-1][1][:] = np.log(squared.mean(axis=0))
    parameters = [p for layer in layers for p in layer]

    def gradient(rows):
        output, activations = forward(layers, inputs[rows])
        delta = output_gradient(output, squared[rows]) / len(rows)
        grads = []
        for (weight, _), a in zip(layers[::-1], activations[::-1], strict=True):
            grads = [a.T @ delta, delta.sum(axis=0)] + grads
            delta = (delta @ weight.T) * (1.0 - a**2)
        return grads

    best = [np.inf, None]

    def keep_best():
        model = LearnedNoise(mean, std, layers)
        loss = likelihood_loss(validation[1], model.variances(validation[0]))
        if loss < best[0]:
            copy = [(w.copy(), b.copy()) for w, b in layers]
            best[:] = [loss, LearnedNoise(mean, std, copy)]

    adam(parameters, gradient, len(inputs), rng, epochs, rate, after=keep_best)
    return best[1], best[0]
