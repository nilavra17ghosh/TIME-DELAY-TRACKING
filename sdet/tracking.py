"""Tracking a time-varying delay (research extension D1, docs/evaluation/research_proposal.md §3.4).

Model, per update k (one block of M chips of the periodic pilot):
    d_k = d_{k-1} + w_k,              w_k ~ N(0, q),      d_0 ~ N(0, p0)
    r_k[n] = s_b(u_n - d_k) + v_k[n], v_k[n] ~ N(0, sigma^2),  b = k mod (n_chips / M)
s_b is block b's chips only and u is time relative to the block start, so each
update sees one isolated block (the per-epoch model of the proposal). The tracker
starts after acquisition (d_0 ~ N(0, p0)): this module studies TRACKING, not
acquisition.

SNR axis: per-chip Ec/N0 (linear), sigma^2 = Ec / (2 Ec/N0) with Ec = mean
energy per chip of the sampled blocks (same convention as model.BatchScenario).

Trackers, all fed the same r_k:
    grid  exact Bayes (point-mass) filter on a fine delay grid, MMSE estimate
    ekf   extended Kalman filter (linearised about the predicted delay)
    dll   coherent early-late DLL, first-order loop  theta <- theta - K D_k
Bound: posterior CRB (Tichavsky et al. 1998)  J_k = (q + 1/J_{k-1})^-1 + J_D,b.

Speed: the per-step waveform evaluations s_b(u - d), s_b'(u - d) and the
early-late replica s_b(u - d + D/2) - s_b(u - d - D/2) use dense per-block lookup
tables on the lattice t_j = t0 + j h, h = 1/(sps L) (default L = 256, h = 1/1024
chip), with linear interpolation. Because the samples u_n lie on the 1/sps lattice,
every sample of one trial shares the same fractional table offset, so one floor()
per trial and one gather per table suffice. Interpolation error <= h^2/8 max|s''|
~ 1e-6 (checked against BPSKWaveform in tests/test_tracking.py).
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .model import BPSKWaveform


def riccati_steady(q, r):
    """Steady state of the scalar random-walk Kalman filter.

    Returns (P_post, K): posterior variance and gain for measurement-noise
    variance r (P_pred = P_post + q).
    """
    p_prior = 0.5 * (q + np.sqrt(q * q + 4.0 * q * r))      # predicted variance
    k = p_prior / (p_prior + r)
    return (1.0 - k) * p_prior, k


def dll_linear_var(q, r, k):
    """Steady post-update error variance of the linearised first-order loop.

    e_k = (1 - K)(e_{k-1} - w_k) - K n_k  ->  V = ((1-K)^2 q + K^2 r) / (1 - (1-K)^2).
    """
    a = (1.0 - k) ** 2
    return (a * q + k * k * r) / (1.0 - a)


class TrackingScenario:
    def __init__(self, cfg, pilot, m=4, q=0.05 ** 2, p0=0.2 ** 2, n_steps=200,
                 grid_half=4.0, grid_step=1 / 64, clip=3.5, table_os=256):
        pilot = np.asarray(pilot, dtype=float)
        if pilot.size % m:
            raise ValueError("pilot length must be a multiple of the block length m")
        self.cfg, self.m, self.q, self.p0, self.n_steps = cfg, m, q, p0, n_steps
        self.clip, self.n_blk = clip, pilot.size // m
        sps, span = cfg.sps, cfg.span
        lead = span + 1 + grid_half                           # window covers every grid delay
        self.u = np.arange(int(-lead * sps), int((m + lead) * sps)) / sps
        self.grid = np.arange(-grid_half, grid_half + grid_step / 2, grid_step)
        self.step = grid_step
        self.waves = [BPSKWaveform(pilot[b * m:(b + 1) * m], cfg.rolloff, span)
                      for b in range(self.n_blk)]
        self.templates = [w(self.u[None, :] - self.grid[:, None]) for w in self.waves]
        self.half_en = [0.5 * np.sum(t ** 2, axis=1) for t in self.templates]
        self.e_chip = np.mean([np.sum(w(self.u) ** 2) for w in self.waves]) / m
        self.slope2 = np.array([np.sum(w.derivative(self.u) ** 2) for w in self.waves])
        # DLL constants: early-late replica difference at zero error, its slope
        d = cfg.el_spacing
        self.el = [w(self.u + d / 2) - w(self.u - d / 2) for w in self.waves]
        h = 1e-4
        k_b = [(np.sum(w(self.u) * (w(self.u - h + d / 2) - w(self.u - h - d / 2)))
                - np.sum(w(self.u) * (w(self.u + h + d / 2) - w(self.u + h - d / 2)))) / (2 * h)
               for w in self.waves]
        # D = sum r (E - L) / k_bar with the replica at theta, so D ~ +(theta - d)
        self.k_bar = float(np.mean(k_b))
        self.dll_noise_factor = np.mean([np.sum(e ** 2) for e in self.el]) / self.k_bar ** 2
        self._build_tables(table_os)

    # ---- dense lookup tables (speed) -------------------------------------------
    def _build_tables(self, os_):
        """Tables of s_b, s_b' and the E-L replica on t_j = t0 + j h, h = 1/(sps os_).

        Support of s_b is (-span, m - 1 + span); the E-L replica extends d/2 further.
        Two zero entries at each end make index clipping return exactly 0 outside.
        """
        cfg = self.cfg
        self.tab_h = 1.0 / (cfg.sps * os_)
        self.tab_stride = os_                               # table steps per sample
        pad = cfg.span + 1 + int(np.ceil(cfg.el_spacing))
        self.tab_t0 = -pad - 2 * self.tab_h
        n_tab = int(round((self.m + 2 * pad) / self.tab_h)) + 5
        t = self.tab_t0 + self.tab_h * np.arange(n_tab)
        dsp = cfg.el_spacing / 2
        tabs = []
        for w in self.waves:
            tb = np.stack([w(t), w.derivative(t), w(t + dsp) - w(t - dsp)])   # (3, n_tab)
            tb[:, :2] = 0.0
            tb[:, -2:] = 0.0
            tabs.append(tb)
        self.tables = np.stack(tabs)                        # (n_blk, 3, n_tab)
        self._tab_n = n_tab
        self._u0 = (self.u[0] - self.tab_t0) / self.tab_h    # u_0 in table units
        self._steps = np.arange(self.u.size) * os_

    def lookup(self, b, d, which=(0,)):
        """Block-b tables at u - d for each delay in d -> tuple of (len(d), len(u)) arrays.

        which: 0 = s_b, 1 = s_b', 2 = s_b(.+D/2) - s_b(.-D/2) (E-L replica).
        """
        z = self._u0 - np.asarray(d, dtype=float) / self.tab_h
        i0 = np.floor(z)
        f = (z - i0)[:, None]
        idx = np.clip(i0.astype(np.int64)[:, None] + self._steps[None, :], 0, self._tab_n - 2)
        out = []
        for j in which:
            tb = self.tables[b, j]
            lo = tb[idx]
            out.append(lo + f * (tb[idx + 1] - lo))
        return tuple(out)

    # ---- noise level and bounds ------------------------------------------------
    def sigma2(self, ecn0):
        return self.e_chip / (2.0 * ecn0)

    def pcrb(self, ecn0):
        """Posterior CRB on d_k (post-update), k = 0..n_steps-1."""
        jd = self.slope2 / self.sigma2(ecn0)
        out, j = np.empty(self.n_steps), 1.0 / self.p0
        for k in range(self.n_steps):
            if k:
                j = 1.0 / (self.q + 1.0 / j)
            j += jd[k % self.n_blk]
            out[k] = 1.0 / j
        return out

    def steady_p0(self, ecn0):
        """Steady-state PCRB with the block-averaged information J_D = mean(slope2)/sigma^2.

        Using it as p0 starts the run as if the tracker had been running for ever,
        so short runs measure steady-state behaviour even when 1/K is long.
        """
        return riccati_steady(self.q, self.sigma2(ecn0) / np.mean(self.slope2))[0]

    def r_dll(self, ecn0):
        """Variance of the normalised DLL discriminator noise (chips^2)."""
        return self.sigma2(ecn0) * self.dll_noise_factor

    def dll_gain_opt(self, ecn0):
        """Steady-state Kalman gain for the DLL's own measurement noise."""
        return riccati_steady(self.q, self.r_dll(ecn0))[1]

    # ---- simulation ----------------------------------------------------------
    def run(self, ecn0, n_trials, rng, dll_gain=None):
        """Simulate n_trials delay trajectories and run all three trackers.

        Returns dict of error arrays (n_steps, n_trials): 'grid', 'ekf', 'dll',
        plus 'd' (true delays) and the DLL gain used.
        """
        s2 = self.sigma2(ecn0)
        k_dll = self.dll_gain_opt(ecn0) if dll_gain is None else dll_gain
        sd_q, n = np.sqrt(self.q), n_trials
        d = rng.normal(0.0, np.sqrt(self.p0), n)
        # grid: Gaussian prior; EKF: same prior; DLL starts at the prior mean
        logp = -0.5 * self.grid[None, :] ** 2 / self.p0 * np.ones((n, 1))
        post = None
        x, p = np.zeros(n), np.full(n, self.p0)
        theta = np.zeros(n)
        err = {key: np.empty((self.n_steps, n)) for key in ("grid", "ekf", "dll")}
        truth = np.empty((self.n_steps, n))
        for k in range(self.n_steps):
            b = k % self.n_blk
            if k:
                d = np.clip(d + sd_q * rng.standard_normal(n), -self.clip, self.clip)
                post = gaussian_filter1d(post, sd_q / self.step, axis=1, mode="constant",
                                         truncate=6.0)
                logp = np.log(post + 1e-300)
                p = p + self.q
            r = self.lookup(b, d)[0] + np.sqrt(s2) * rng.standard_normal((n, self.u.size))
            # grid (exact Bayes)
            logp = logp + (r @ self.templates[b].T - self.half_en[b]) / s2
            # avoid subnormal floats (they make exp / sums / the convolution ~50x slower):
            # entries below 1e-200 of the peak carry no mass and are set to exactly 0
            post = np.exp(np.maximum(logp - logp.max(axis=1, keepdims=True), -500.0))
            post /= post.sum(axis=1, keepdims=True)
            post[post < 1e-200] = 0.0
            err["grid"][k] = post @ self.grid - d
            # EKF
            s, ds = self.lookup(b, x, (0, 1))
            p = 1.0 / (1.0 / p + np.sum(ds ** 2, axis=1) / s2)
            x = x - p * np.sum(ds * (r - s), axis=1) / s2
            err["ekf"][k] = x - d
            # DLL
            el = self.lookup(b, theta, (2,))[0]
            disc = np.sum(r * el, axis=1) / self.k_bar
            theta = theta - k_dll * disc
            err["dll"][k] = theta - d
            truth[k] = d
        err["d"], err["dll_gain"] = truth, k_dll
        return err
