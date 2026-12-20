"""Synthetic hourly origin-destination demand model."""

import numpy as np

ZONE_NAMES = (
    "Residential",
    "Train Station",
    "City Center",
    "Employment",
    "Beach",
)

DISTANCES = np.array([
    [0, 2, 3, 5, 4],
    [2, 0, 2, 3, 5],
    [3, 2, 0, 2, 3],
    [5, 3, 2, 0, 4],
    [4, 5, 3, 4, 0],
], dtype=float)


def expected_demand(hour, multiplier=1.0):
    """Return expected trip demand for a given hour."""
    hour = hour % 24

    rates = np.full((5, 5), 0.35)
    np.fill_diagonal(rates, 0)

    if 6 <= hour <= 9:
        rates[0, 1] += 5
        rates[0, 3] += 6
        rates[1, 3] += 4
        rates[0, 2] += 3

    elif 16 <= hour <= 19:
        rates[3, 0] += 6
        rates[3, 1] += 4
        rates[1, 0] += 5
        rates[2, 0] += 3

    elif 10 <= hour <= 15:
        rates[0, 2] += 3
        rates[2, 4] += 3
        rates[1, 2] += 2
        rates[4, 2] += 2

    elif 20 <= hour <= 22:
        rates[2, 0] += 3
        rates[4, 0] += 3
        rates[2, 1] += 2

    else:
        rates *= 0.4

    return rates * multiplier


def generate_demand(seed, time_steps=24, multiplier=1.0):
    """Generate reproducible hourly Poisson demand."""
    rng = np.random.default_rng(seed)

    return np.stack([
        rng.poisson(expected_demand(hour, multiplier))
        for hour in range(time_steps)
    ])
