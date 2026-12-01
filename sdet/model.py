from dataclasses import dataclass, field

import numpy as np


@dataclass
class Config:
    n_chips: int = 64
    sps: int = 4
    rolloff: float = 0.5
    span: int = 6

    prior_width: float = 4.0

    mle_grid_step: float = 1 / 64

    el_spacing: float = 0.5
    acq_step: float = 0.5
    dll_block_chips: int = 4
    dll_settle_factor: int = 10

    snr_db: np.ndarray = field(default_factory=lambda: np.arange(-10.0, 32.0, 2.0))
    n_trials: int = 2000
    seed: int = 2026

    @property
    def dll_n_eff(self) -> float:
        return self.n_chips / self.dll_block_chips

    @property
    def dll_gain(self) -> float:
        return 2.0 / (self.dll_n_eff + 1.0)

    @property
    def dll_bl(self) -> float:
        k, t_i = self.dll_gain, self.dll_block_chips
        return k / (2.0 * (2.0 - k) * t_i)

    @property
    def dll_n_updates(self) -> int:
        return int(self.dll_settle_factor * self.dll_n_eff)


def rc_pulse(t, alpha):
    t = np.asarray(t, dtype=float)
    den = 1.0 - (2.0 * alpha * t) ** 2
    singular = np.abs(den) < 1e-10
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.sinc(t) * np.cos(np.pi * alpha * t) / den
    return np.where(singular, np.pi / 4.0 * np.sinc(1.0 / (2.0 * alpha)), p)


def truncated_pulse(t, alpha, span):
    t = np.asarray(t, dtype=float)
    a = np.abs(t)
    w = np.where(a <= span - 1, 1.0, 0.5 * (1.0 + np.cos(np.pi * (a - (span - 1)))))
    return np.where(a <= span, rc_pulse(t, alpha) * w, 0.0)


class BPSKWaveform:
    def __init__(self, chips, alpha, span):
        self.chips = np.asarray(chips, dtype=float)
        self.alpha = alpha
        self.span = span
        self._offsets = np.arange(-span - 1, span + 1)

    def __call__(self, t):
        t = np.asarray(t, dtype=float)
        k = np.floor(t)[..., None] + self._offsets
        valid = (k >= 0) & (k < self.chips.size)
        a = np.where(valid, self.chips[np.clip(k, 0, self.chips.size - 1).astype(int)], 0.0)
        return np.sum(a * truncated_pulse(t[..., None] - k, self.alpha, self.span), axis=-1)

    def derivative(self, t, h=1e-5):
        return (self(np.asarray(t) + h) - self(np.asarray(t) - h)) / (2.0 * h)


def random_chips(n, rng):
    return rng.choice([-1.0, 1.0], size=n)


class BatchScenario:
    def __init__(self, cfg, rng, chips=None):
        self.cfg = cfg
        chips = random_chips(cfg.n_chips, rng) if chips is None else np.asarray(chips, float)
        self.n_chips = chips.size
        self.wave = BPSKWaveform(chips, cfg.rolloff, cfg.span)
        self.tau_c = cfg.span + cfg.prior_width / 2.0 + 1.0
        n_win = self.n_chips + 2 * cfg.span + int(np.ceil(cfg.prior_width)) + 3
        self.t = np.arange(n_win * cfg.sps) / cfg.sps
        self.energy = float(np.sum(self.wave(self.t - self.tau_c) ** 2))

    def sigma2(self, en0):
        return self.energy / (2.0 * en0)

    def draw_delays(self, n, rng):
        w = self.cfg.prior_width
        return self.tau_c + rng.uniform(-w / 2.0, w / 2.0, size=n)

    def observe(self, tau, en0, rng):
        clean = self.wave(self.t[None, :] - np.asarray(tau)[:, None])
        noise = rng.standard_normal(clean.shape) * np.sqrt(self.sigma2(en0))
        return clean + noise
