"""Fast regression tests for sdet/tracking.py (research extension D1).

Run from the repository root:   python -m pytest -q tests/test_tracking.py   (well under a minute)

Each test compares the tracker code against an independently derived fact:
the Kalman-Riccati steady state, the linearised-loop variance formula, the
analytic waveform, or the sign convention of the early-late discriminator.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdet import Config, random_chips  # noqa: E402
from sdet.tracking import TrackingScenario, dll_linear_var, riccati_steady  # noqa: E402

ECN0_HIGH = 10.0          # +10 dB per chip: far above every tracker's threshold


@pytest.fixture(scope="module")
def ts():
    cfg = Config()
    return TrackingScenario(cfg, random_chips(64, np.random.default_rng(cfg.seed)), m=4,
                            q=0.05 ** 2, p0=0.2 ** 2, n_steps=200)


@pytest.fixture(scope="module")
def high_snr_run(ts):
    out = ts.run(ECN0_HIGH, 300, np.random.default_rng(11))
    return {k: np.mean(out[k][100:] ** 2) for k in ("grid", "ekf", "dll")}, out


def test_lookup_tables_match_waveform(ts):
    """The interpolated tables reproduce the analytic waveform, slope and E-L replica."""
    d = np.array([0.0, 0.123456, -2.71, 3.33, 0.5 / 1024])
    dsp = ts.cfg.el_spacing / 2
    for b in (0, 5):
        s, ds, el = ts.lookup(b, d, (0, 1, 2))
        w = ts.waves[b]
        arg = ts.u[None, :] - d[:, None]
        assert np.max(np.abs(s - w(arg))) < 1e-5
        assert np.max(np.abs(ds - w.derivative(arg))) < 1e-4
        assert np.max(np.abs(el - (w(arg + dsp) - w(arg - dsp)))) < 1e-5
    # far outside the window (a DLL that drifted away) the replica is exactly zero
    assert np.all(ts.lookup(0, np.array([40.0, -40.0]), (0, 1, 2))[2] == 0.0)


def test_pcrb_steady_state_matches_riccati(ts):
    """Late PCRB (averaged over one pilot period) = Riccati steady state with block-averaged J_D."""
    ecn0 = 10 ** (0.0 / 10)
    pc = ts.pcrb(ecn0)
    r_bar = ts.sigma2(ecn0) / np.mean(ts.slope2)            # 1 / mean measurement information
    p_ss = riccati_steady(ts.q, r_bar)[0]
    late = pc[-ts.n_blk:].mean()
    assert abs(late / p_ss - 1) < 0.02
    # and the recursion is in steady state by then (periodic with the pilot)
    assert np.allclose(pc[-ts.n_blk:], pc[-2 * ts.n_blk:-ts.n_blk], rtol=1e-9)


def test_riccati_is_fixed_point():
    q, r = 0.05 ** 2, 0.01
    p_post, k = riccati_steady(q, r)
    p_pred = p_post + q
    assert abs(1.0 / (1.0 / p_pred + 1.0 / r) - p_post) < 1e-14
    assert abs(p_pred / (p_pred + r) - k) < 1e-14
    # with the Kalman gain, the fixed-gain loop variance equals the Riccati posterior
    assert abs(dll_linear_var(q, r, k) / p_post - 1) < 1e-12


def test_discriminator_sign(ts):
    """Noise-free E-L discriminator: D(theta - d = +0.1) > 0, D(-0.1) < 0, D(0) ~ 0, mean slope 1."""
    dps = []
    for b in range(ts.n_blk):
        r = ts.lookup(b, np.array([0.0]))[0]
        el = ts.lookup(b, np.array([0.1, -0.1, 0.0]), (2,))[0]
        dp, dm, d0 = (el @ r[0]) / ts.k_bar
        assert dp > 0 > dm
        assert abs(d0) < 1e-6
        dps.append(dp)
    assert abs(np.mean(dps) / 0.1 - 1) < 0.02     # block average normalised so that D ~ theta - d


def test_high_snr_trackers_attain_pcrb(ts, high_snr_run):
    mse, _ = high_snr_run
    pcrb = ts.pcrb(ECN0_HIGH)[100:].mean()
    for key in ("grid", "ekf"):
        assert 0.9 < mse[key] / pcrb < 1.15, (key, mse[key] / pcrb)


def test_high_snr_dll_matches_linear_theory(ts, high_snr_run):
    mse, out = high_snr_run
    v = dll_linear_var(ts.q, ts.r_dll(ECN0_HIGH), out["dll_gain"])
    assert 0.85 < mse["dll"] / v < 1.25, mse["dll"] / v
    assert out["dll_gain"] == pytest.approx(ts.dll_gain_opt(ECN0_HIGH))


def test_run_shapes_and_reproducibility(ts):
    a = ts.run(1.0, 5, np.random.default_rng(3))
    b = ts.run(1.0, 5, np.random.default_rng(3))
    for key in ("grid", "ekf", "dll", "d"):
        assert a[key].shape == (ts.n_steps, 5)
        assert np.array_equal(a[key], b[key])
