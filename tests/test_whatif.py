"""Tests for the held-input response head (:mod:`echo.whatif`)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from echo import whatif
from echo.whatif import INPUT_OFFSET, LAGS, NCTX, NS, first_passage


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
    state = whatif.allocate_state(d, lags, ridge=0.1)
    first = np.array([10.0, 1.0])
    scale = np.array([1.0, 1.0])
    binary = np.array([False, True])
    last = np.array([10.0, 1.0])
    span = whatif.RING
    history = np.zeros((span, d))
    stamps = np.full(span, -1, dtype=np.int64)
    for t in range(60):
        history[t] = last
        stamps[t] = t
    hold = np.array([np.nan, 0.0])  # the input was ON; holding OFF is a moved switch
    out = np.empty((d, lags))
    whatif.issue(history, stamps, last, first, scale, binary, 59, hold, state, LAGS, out)
    assert out[0, 0] == pytest.approx(10.0)  # the anchor: zero weights add nothing
    assert np.isnan(out[1, 3])  # binary targets are never issued


def test_features_contract() -> None:
    d = 2
    width = whatif.n_features(d)
    assert width == INPUT_OFFSET + (1 + NS) * d
    assert INPUT_OFFSET == 1 + NS + NCTX
    phi = np.zeros(width)
    first = np.array([10.0, 1.0])
    scale = np.array([2.0, 2.0])
    binary = np.array([False, True])
    span = whatif.RING
    history = np.zeros((span, d))
    stamps = np.full(span, -1, dtype=np.int64)
    for t in range(60):
        history[t] = (10.0 + 0.5 * (t - 40), 1.0)
        stamps[t] = t
    x = np.array([0.0, -1.0])
    t = 59
    whatif.features(history, stamps, first, scale, binary, t, 10, x, 0, phi)
    # y0 = 19.5; y(t-3) = 18.0 -> slope = 1.5 / scale = 0.75
    assert phi[0] == 1.0  # bias
    assert phi[1] == pytest.approx(0.75)  # slope over SLOPES[0] = 3 minutes, scaled
    assert phi[4] == 0.0  # no yesterday history yet
    assert phi[5] == 0.0  # no 7-day median history yet
    assert phi[6] == pytest.approx(np.arcsinh((19.5 - 10.0) / 2.0) / 3.0)  # relative level
    assert phi[7] == pytest.approx(1.0)  # active binary fraction
    assert phi[8] == pytest.approx(phi[6])  # real high z
    assert phi[9] == pytest.approx(phi[6])  # real low z
    assert phi[INPUT_OFFSET + 0] == 0.0  # real input carries no held deviation
    assert phi[INPUT_OFFSET + 1] == -1.0  # held deviation of the binary input
    # trend x deviation interaction terms exist for each slope window
    assert phi[INPUT_OFFSET + d + 1] == pytest.approx(-1.0 * 0.75)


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
    assert whatif.realized_x(held, ring_stamps, history, stamps, binary, 5, 9, cur, x)
    assert x[0] == pytest.approx(1.0)
    # missing ring stamp -> False
    assert not whatif.realized_x(held, ring_stamps, history, stamps, binary, 3, 9, cur, x)
    # t0 before any data -> False
    assert not whatif.realized_x(held, ring_stamps, history, stamps, binary, -1, 4, cur, x)


def test_lags_contract() -> None:
    assert LAGS[0] == 5 and LAGS[-1] == 480
    assert int(LAGS.max()) + 16 == whatif.RING
    assert tuple(whatif.SLOPES) == (3, 10, 30)
