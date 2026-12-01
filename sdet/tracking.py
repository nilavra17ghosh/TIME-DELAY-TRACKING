import numpy as np
from scipy.ndimage import gaussian_filter1d

from .model import BPSKWaveform


def riccati_steady(q, r):
    p_prior = 0.5 * (q + np.sqrt(q * q + 4.0 * q * r))
    k = p_prior / (p_prior + r)
    return (1.0 - k) * p_prior, k


def dll_linear_var(q, r, k):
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
        lead = span + 1 + grid_half
        self.u = np.arange(int(-lead * sps), int((m + lead) * sps)) / sps
        self.grid = np.arange(-grid_half, grid_half + grid_step / 2, grid_step)
        self.step = grid_step
        self.waves = [BPSKWaveform(pilot[b * m:(b + 1) * m], cfg.rolloff, span)
                      for b in range(self.n_blk)]
        self.templates = [w(self.u[None, :] - self.grid[:, None]) for w in self.waves]
        self.half_en = [0.5 * np.sum(t ** 2, axis=1) for t in self.templates]
        self.e_chip = np.mean([np.sum(w(self.u) ** 2) for w in self.waves]) / m
        self.slope2 = np.array([np.sum(w.derivative(self.u) ** 2) for w in self.waves])
        d = cfg.el_spacing
        self.el = [w(self.u + d / 2) - w(self.u - d / 2) for w in self.waves]
        h = 1e-4
        k_b = [(np.sum(w(self.u) * (w(self.u - h + d / 2) - w(self.u - h - d / 2)))
                - np.sum(w(self.u) * (w(self.u + h + d / 2) - w(self.u + h - d / 2)))) / (2 * h)
               for w in self.waves]
        self.k_bar = float(np.mean(k_b))
        self.dll_noise_factor = np.mean([np.sum(e ** 2) for e in self.el]) / self.k_bar ** 2
        self._build_tables(table_os)

    def _build_tables(self, os_):
        cfg = self.cfg
        self.tab_h = 1.0 / (cfg.sps * os_)
        self.tab_stride = os_
        pad = cfg.span + 1 + int(np.ceil(cfg.el_spacing))
        self.tab_t0 = -pad - 2 * self.tab_h
        n_tab = int(round((self.m + 2 * pad) / self.tab_h)) + 5
        t = self.tab_t0 + self.tab_h * np.arange(n_tab)
        dsp = cfg.el_spacing / 2
        tabs = []
        for w in self.waves:
            tb = np.stack([w(t), w.derivative(t), w(t + dsp) - w(t - dsp)])
            tb[:, :2] = 0.0
            tb[:, -2:] = 0.0
            tabs.append(tb)
        self.tables = np.stack(tabs)
        self._tab_n = n_tab
        self._u0 = (self.u[0] - self.tab_t0) / self.tab_h
        self._steps = np.arange(self.u.size) * os_

    def lookup(self, b, d, which=(0,)):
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

    def sigma2(self, ecn0):
        return self.e_chip / (2.0 * ecn0)

    def pcrb(self, ecn0):
        jd = self.slope2 / self.sigma2(ecn0)
        out, j = np.empty(self.n_steps), 1.0 / self.p0
        for k in range(self.n_steps):
            if k:
                j = 1.0 / (self.q + 1.0 / j)
            j += jd[k % self.n_blk]
            out[k] = 1.0 / j
        return out

    def steady_p0(self, ecn0):
        return riccati_steady(self.q, self.sigma2(ecn0) / np.mean(self.slope2))[0]

    def r_dll(self, ecn0):
        return self.sigma2(ecn0) * self.dll_noise_factor

    def dll_gain_opt(self, ecn0):
        return riccati_steady(self.q, self.r_dll(ecn0))[1]

    def run(self, ecn0, n_trials, rng, dll_gain=None):
        s2 = self.sigma2(ecn0)
        k_dll = self.dll_gain_opt(ecn0) if dll_gain is None else dll_gain
        sd_q, n = np.sqrt(self.q), n_trials
        d = rng.normal(0.0, np.sqrt(self.p0), n)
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
            logp = logp + (r @ self.templates[b].T - self.half_en[b]) / s2
            post = np.exp(np.maximum(logp - logp.max(axis=1, keepdims=True), -500.0))
            post /= post.sum(axis=1, keepdims=True)
            post[post < 1e-200] = 0.0
            err["grid"][k] = post @ self.grid - d
            s, ds = self.lookup(b, x, (0, 1))
            p = 1.0 / (1.0 / p + np.sum(ds ** 2, axis=1) / s2)
            x = x - p * np.sum(ds * (r - s), axis=1) / s2
            err["ekf"][k] = x - d
            el = self.lookup(b, theta, (2,))[0]
            disc = np.sum(r * el, axis=1) / self.k_bar
            theta = theta - k_dll * disc
            err["dll"][k] = theta - d
            truth[k] = d
        err["d"], err["dll_gain"] = truth, k_dll
        return err
