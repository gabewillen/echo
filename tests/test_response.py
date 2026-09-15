"""Tests for the held-input response head (:mod:`echo.response`)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from echo import response
from echo.response import LAGS, first_passage


def test_first_passage_statuses() -> None:
    t = np.array([0.0, 10.0, 20.0])
    below = np.array([70.0, 68.0, 60.0])
    assert first_passage(t, below, 71.0, "below") == 0.0
    assert first_passage(t, below, 69.0, "below") == pytest.approx(5.0)
    assert first_passage(t, below, 55.0, "below") == math.inf
    above = np.array([70.0, 71.0, 72.0])
    assert first_passage(t, above, 70.5, "above") == pytest.approx(5.0)
    gapped = np.array([70.0, np.nan, 60.0])
    assert first_passage(t, gapped, 61.0, "below") == math.inf


def test_issue_is_the_anchor_with_zero_weights() -> None:
    # two channels: 0 = real target, 1 = binary input; all weights zero
    d, lags = 2, len(LAGS)
    state = response.allocate_state(d, lags, ridge=0.1)
    scale = np.array([1.0, 1.0])
    binary = np.array([False, True])
    last = np.array([10.0, 1.0])
    span = response.RING
    history = np.zeros((span, d))
    stamps = np.full(span, -1, dtype=np.int64)
    for t in range(60):
        history[t] = last
        stamps[t] = t
    hold = np.array([np.nan, 0.0])  # the input was ON; holding OFF is a moved switch
    out = np.empty((d, lags))
    response.issue(history, stamps, last, scale, binary, 59, hold, state, LAGS, out)
    assert out[0, 0] == pytest.approx(10.0)  # the anchor: zero weights add nothing
    assert np.isnan(out[1, 3])  # binary targets are never issued


def test_features_contract() -> None:
    d = 2
    width = response.n_features(d)
    assert width == (1 + response.NS) * (1 + d)
    phi = np.zeros(width)
    scale = np.array([2.0, 2.0])
    binary = np.array([False, True])
    span = response.RING
    history = np.zeros((span, d))
    stamps = np.full(span, -1, dtype=np.int64)
    for t in range(60):
        history[t] = (10.0 + 0.5 * (t - 40), 1.0)
        stamps[t] = t
    x = np.array([0.0, -1.0])
    t = 59
    response.features(history, stamps, scale, binary, t, x, 0, phi)
    # y0 = 19.5; y(t-3) = 18.0 -> slope = 1.5 / scale = 0.75
    assert phi[0] == 1.0  # bias
    assert phi[1] == pytest.approx(0.75)  # slope over SLOPES[0] = 3 minutes, scaled
    assert phi[1 + response.NS + 0] == 0.0  # real input carries no held deviation
    assert phi[1 + response.NS + 1] == -1.0  # held deviation of the binary input
    # trend x deviation interaction terms exist for each slope window
    assert phi[1 + response.NS + d + 1] == pytest.approx(-1.0 * 0.75)


def test_realized_x_window_semantics() -> None:
    ring = 16
    held = np.zeros((ring, 1))
    ring_stamps = np.full(ring, -1, dtype=np.int64)
    history = np.zeros((32, 1))
    stamps = np.full(32, -1, dtype=np.int64)
    binary = np.array([True])
    cur = np.array([1.0])
    x = np.zeros(1)
    # held ring holds CUMULATIVE sums: minutes 6,7,8 add 1.0 each over minute 5
    for t, total in ((5, 1.0), (6, 2.0), (7, 3.0), (8, 4.0)):
        held[t % ring, 0] = total
        ring_stamps[t % ring] = t
    history[5] = 0.0
    stamps[5] = 5
    # window (5, 9]: levels 1,1,1,1 -> mean 1, u0 at t0=5... but u0 needs history[5];
    # u0 = 0.0 -> x = 1.0 - 0.0 = 1.0
    assert response.realized_x(held, ring_stamps, history, stamps, binary, 5, 9, cur, x)
    assert x[0] == pytest.approx(1.0)
    # missing ring stamp -> False
    assert not response.realized_x(held, ring_stamps, history, stamps, binary, 3, 9, cur, x)
    # t0 before any data -> False
    assert not response.realized_x(held, ring_stamps, history, stamps, binary, -1, 4, cur, x)


def test_lags_contract() -> None:
    assert LAGS[0] == 5 and LAGS[-1] == 480
    assert int(LAGS.max()) + 16 == response.RING
    assert tuple(response.SLOPES) == (3, 10, 30)
