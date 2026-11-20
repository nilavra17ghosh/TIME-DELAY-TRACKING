"""Fast tests of sdet/lock.py (DLL loss of lock, notebook 09).

Run from the repository root:   python -m pytest -q tests/test_lock.py     (~20 s)
Each test checks against an independent fact: exact waveform sums, a random-walk
exit-time formula, or a direct simulation of the loop.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdet import Config, random_chips  # noqa: E402
from sdet.lock import (DLLTables, LockChain, linear_loop_mse, noise_var, pull_in_range,  # noqa: E402
                       s_curve, simulate_dll)
from sdet.tracking import TrackingScenario, dll_linear_var  # noqa: E402

K_FIXED = Config().dll_gain          # gain of notebook 02 (2/17)


@pytest.fixture(scope="module")
def setup():
    cfg = Config()
    sc = TrackingScenario(cfg, random_chips(64, np.random.default_rng(2026)), m=4,
                          q=0.05 ** 2, p0=0.2 ** 2)
    return sc, DLLTables(sc)


def test_s_curve_tables_match_exact_sums(setup):
    sc, tb = setup
    eps = np.array([-2.3, -1.0, -0.37, 0.0, 0.21, 0.8, 1.7, 3.1])
    exact = s_curve(sc, eps, per_block=True)                 # direct waveform sums
    assert np.max(np.abs(s_curve(sc, eps, per_block=True, tables=tb) - exact)) < 1e-4
    # normalisation by k_bar: average slope at 0 is 1, and the curve is odd
    h = 1e-3
    slope = (s_curve(sc, [h], tables=tb) - s_curve(sc, [-h], tables=tb)) / (2 * h)
    assert abs(slope[0] - 1) < 2e-3
    e = np.linspace(0.05, 3, 60)
    assert np.max(np.abs(s_curve(sc, e, tables=tb) + s_curve(sc, -e, tables=tb))) < 1e-3


def test_pull_in_range(setup):
    sc, tb = setup
    eps = np.arange(-3, 3.0001, 1 / 256)
    D = s_curve(sc, eps, tables=tb)
    R = pull_in_range(eps, D)
    assert 1.7 < R < 1.9
    inside = (np.abs(eps) > 0.01) & (np.abs(eps) < R - 0.01)
    assert np.all(D[inside] * eps[inside] > 0)                   # restoring force inside


def test_noise_variance_matches_tracking(setup):
    sc, _ = setup
    for ecn0 in (0.01, 0.3):
        assert abs(noise_var(sc, ecn0) / sc.r_dll(ecn0) - 1) < 1e-12


def test_linear_loop_mse_reaches_steady_state(setup):
    sc, _ = setup
    e, k = 0.1, 0.08
    assert abs(linear_loop_mse(sc, e, k, 400)[-1] / dll_linear_var(sc.q, sc.r_dll(e), k) - 1) < 1e-6


def test_chain_random_walk_exit_time(setup):
    """Gain 0: Gaussian random walk in (-R, R). Continuous limit R^2/q, plus Siegmund's
    overshoot correction R -> R + 0.5826 sqrt(q)."""
    sc, tb = setup
    ch = LockChain(sc, 0.1, gain=0.0, tables=tb, cyclic=False)
    ref = (ch.R + 0.5826 * np.sqrt(sc.q)) ** 2 / sc.q
    assert abs(ch.mtll() / ref - 1) < 0.01


def test_chain_grid_converged_and_nearly_homogeneous(setup):
    sc, tb = setup
    e = 10 ** (-1.8)
    m1 = LockChain(sc, e, K_FIXED, tables=tb, step=0.005).mtll()
    m2 = LockChain(sc, e, K_FIXED, tables=tb, step=0.0025).mtll()
    mh = LockChain(sc, e, K_FIXED, tables=tb, step=0.005, cyclic=False).mtll()
    assert abs(m1 / m2 - 1) < 0.01
    assert abs(mh / m1 - 1) < 0.03


def test_simulator_follows_s_curve_noise_free(setup):
    """With (almost) no noise each update is e -> e - K D_b(e) (post-update error)."""
    sc, tb = setup
    k = 0.3
    out = simulate_dll(tb, 1e12, k, 6, 40, np.random.default_rng(3), e0=0.9)
    for step in range(40):
        b = step % sc.n_blk
        pred = [out["pre"][step, j] - k * s_curve(sc, [out["pre"][step, j]], per_block=True,
                                                  tables=tb)[b, 0] for j in range(6)]
        assert np.max(np.abs(out["err"][step] - pred)) < 2e-4


def test_projected_noise_equals_sample_noise(setup):
    sc, tb = setup
    e = 10 ** (-1.6)
    a = simulate_dll(tb, e, K_FIXED, 3000, 60, np.random.default_rng(5))["err"][-1]
    b = simulate_dll(tb, e, K_FIXED, 3000, 60, np.random.default_rng(6), noise="samples")["err"][-1]
    va, vb = np.var(a), np.var(b)
    assert abs(va / vb - 1) < 4 * np.sqrt(2 / 3000) * 1.5


def test_mtll_chain_matches_simulation(setup):
    sc, tb = setup
    e = 10 ** (-2.4)
    m_chain = LockChain(sc, e, K_FIXED, tables=tb).mtll()
    T = simulate_dll(tb, e, K_FIXED, 3000, 2000, np.random.default_rng(7), e0=0.0,
                     stop_R=LockChain(sc, e, K_FIXED, tables=tb).R)["T"]
    assert np.all(T <= 2000)
    assert abs(T.mean() / m_chain - 1) < 4 * T.std() / T.mean() / np.sqrt(T.size)


def test_p_lost_horizon_matches_simulation(setup):
    sc, tb = setup
    e = 10 ** (-1.8)
    ch = LockChain(sc, e, K_FIXED, tables=tb)
    p_chain = ch.p_lost(200)[-1]
    pre = simulate_dll(tb, e, K_FIXED, 3000, 200, np.random.default_rng(8))["pre"]
    p_sim = np.mean(np.any(np.abs(pre) >= ch.R, axis=0))
    assert abs(p_sim - p_chain) < 4 * np.sqrt(p_chain * (1 - p_chain) / 3000)


def test_wide_chain_mse_matches_simulation(setup):
    """Non-absorbing chain predicts the full MSE (lost trials included), here half the trials lose lock."""
    sc, tb = setup
    e = 10 ** (-1.8)
    m_chain = LockChain(sc, e, K_FIXED, tables=tb, absorbing=False).mse(200)[100:].mean()
    err = simulate_dll(tb, e, K_FIXED, 3000, 200, np.random.default_rng(9))["err"][100:]
    per_trial = np.mean(err ** 2, axis=0)
    assert abs(per_trial.mean() - m_chain) < 4 * per_trial.std() / np.sqrt(per_trial.size)
