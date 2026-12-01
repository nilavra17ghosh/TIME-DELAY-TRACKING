import numpy as np
from scipy.special import erfc


def qfunc(x):
    return 0.5 * erfc(np.asarray(x) / np.sqrt(2.0))


def rms_bandwidth_sq(scenario):
    t = scenario.t - scenario.tau_c
    ds = scenario.wave.derivative(t)
    return float(np.sum(ds ** 2) / np.sum(scenario.wave(t) ** 2))


def crlb(scenario, en0):
    return 1.0 / (2.0 * np.asarray(en0) * rms_bandwidth_sq(scenario))


def autocorrelation(scenario, h):
    base = scenario.tau_c - scenario.cfg.prior_width / 2.0
    s0 = scenario.wave(scenario.t - base)
    h = np.asarray(h, dtype=float)
    out = np.empty(h.size)
    for c in range(0, h.size, 256):
        sh = scenario.wave(scenario.t[None, :] - base - h[c:c + 256, None])
        out[c:c + 256] = sh @ s0
    return out / np.sum(s0 ** 2)


def zzb(scenario, en0, n_h=8001):
    ta = scenario.cfg.prior_width
    h = np.linspace(0.0, ta, n_h)
    one_minus_rho = np.clip(1.0 - autocorrelation(scenario, h), 0.0, None)
    en0 = np.atleast_1d(np.asarray(en0, dtype=float))
    f = (1.0 - h / ta)[None, :] * qfunc(np.sqrt(en0[:, None] * one_minus_rho[None, :]))
    f_vf = np.maximum.accumulate(f[:, ::-1], axis=1)[:, ::-1]
    return np.trapezoid(h[None, :] * f_vf, h, axis=1)


def prior_variance(cfg):
    return cfg.prior_width ** 2 / 12.0
