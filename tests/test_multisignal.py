import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdet import BatchMLE, Config, EarlyLateDLL, crlb
from sdet.multisignal import (EchoDLL, JointMLE, MultiScenario, correlations, crlb_two_path,
                              crossing, first_lobes, mle_two, noise_free_bias, objective_two,
                              observe_two, other_code, two_signal)


@pytest.fixture(scope="module")
def setup():
    cfg = Config()
    sc = MultiScenario(cfg, np.random.default_rng(cfg.seed))
    return cfg, sc, BatchMLE(sc)


def test_window_and_energy(setup):
    cfg, sc, _ = setup
    s = sc.wave(sc.t - (sc.hi + 3.0))
    assert abs(np.sum(s ** 2) / sc.energy - 1) < 1e-6
    assert sc.lo == sc.tau_c - cfg.prior_width / 2


def test_decomposition_equals_direct_objective(setup):
    _, sc, mle = setup
    tau1 = sc.lo + np.array([0.3, 1.1, 2.0])
    tau2 = tau1 + 0.8
    a2, en0 = 0.6, 10.0
    comp = correlations(sc, mle, tau1, tau2, np.random.default_rng(4))
    noise = np.random.default_rng(4).standard_normal((3, sc.t.size))
    r = two_signal(sc, tau1, tau2, a2) + np.sqrt(sc.sigma2(en0)) * noise
    assert np.allclose(objective_two(sc, mle, comp, a2, en0), mle.objective(r), atol=1e-8)


def test_zero_amplitude_is_single_signal(setup):
    _, sc, mle = setup
    tau1 = sc.lo + np.linspace(0.2, 3.8, 50)
    comp = correlations(sc, mle, tau1, tau1 + 1.0, np.random.default_rng(0))
    assert np.max(np.abs(mle_two(sc, mle, comp, 0.0, np.inf) - tau1)) < 2e-3


def test_fisher_two_path(setup):
    _, sc, _ = setup
    en0 = 10.0
    r = crlb_two_path(sc, en0, [0.1, 0.5, 1.0, 3.0], 0.5) / crlb(sc, en0)
    assert np.all(r >= 1 - 1e-9)
    assert r[0] > 100 and np.all(np.diff(r) < 0)
    assert abs(r[-1] - 1) < 0.02
    assert np.allclose(crlb_two_path(sc, en0, 0.5, 0.1), crlb_two_path(sc, en0, 0.5, 0.9))
    k1 = crlb_two_path(sc, en0, 0.5, 0.1, amplitudes_known=True)
    assert k1 <= crlb_two_path(sc, en0, 0.5, 0.1) and k1 >= crlb(sc, en0) * (1 - 1e-9)


def test_merged_lobes_bias(setup):
    _, sc, mle = setup
    b = noise_free_bias(sc, mle, [0.25, 0.25, 3.0], [0.7, -0.7, 0.1])
    assert 0 < b[0] < 0.25 and -1.0 < b[1] < 0
    assert abs(b[2]) < 0.005


def test_two_true_lobes(setup):
    _, sc, mle = setup
    tau1 = sc.lo + 0.8
    j = mle.objective(two_signal(sc, tau1, tau1 + 2.0, 1.0))[0]
    pk = np.sort(mle.grid[first_lobes(mle.grid, j)])
    assert np.allclose(pk, [tau1, tau1 + 2.0], atol=0.1)
    w2 = other_code(Config(), 7)
    jb = mle.objective(two_signal(sc, tau1, tau1 + 2.0, 1.0, w2))[0]
    p = first_lobes(mle.grid, jb, n=1)
    assert abs(mle.grid[p[0]] - tau1) < 0.25


def test_joint_mle_noise_free(setup):
    _, sc, mle = setup
    jm = JointMLE(sc, mle)
    tau1 = sc.lo + np.array([0.4, 1.3])
    tau2 = tau1 + np.array([0.6, 1.7])
    t1, t2 = jm.estimate(observe_two(sc, tau1, tau2, 0.7, 1e9, np.random.default_rng(0)))
    assert np.max(np.abs(t1 - tau1)) < 0.02 and np.max(np.abs(t2 - tau2)) < 0.02


def test_echo_dll_reduces_to_dll(setup):
    cfg, sc, _ = setup
    eps = np.linspace(-1.0, 1.0, 21)
    d0 = EarlyLateDLL(cfg, sc.wave.chips).s_curve(eps)
    e = EchoDLL(cfg, sc.wave.chips, a2=0.0, delta=1.0)
    assert np.allclose(e.s_curve_echo(eps), d0)
    assert abs(e.lock_point()) < 1e-3
    assert EchoDLL(cfg, sc.wave.chips, a2=0.5, delta=0.5).lock_point() > 0.05


def test_crossing_skips_bias_floor():
    x = np.arange(0.0, 10.0)
    y = np.array([50, 20, 8, 3, 1.5, 1.2, 1.5, 2.5, 4, 6.0])
    assert 3 < crossing(x, y, 2.0) < 4
    assert np.isnan(crossing(x, y + 2, 2.0))


def test_glrt_detects_strong_echo(setup):
    _, sc, mle = setup
    jm = JointMLE(sc, mle)
    g = np.random.default_rng(3)
    tau1 = sc.lo + g.uniform(0, 2, 40)
    en0 = 10 ** 2.0
    t0 = jm.glrt(observe_two(sc, tau1, tau1 + 1.5, 0.0, en0, g), sc.sigma2(en0))
    t1 = jm.glrt(observe_two(sc, tau1, tau1 + 1.5, 0.7, en0, g), sc.sigma2(en0))
    assert np.all(t0 >= -1e-6) and np.median(t1) > 10 * np.median(t0)
