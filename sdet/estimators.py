import numpy as np

from .model import BPSKWaveform, truncated_pulse


class BatchMLE:
    def __init__(self, scenario):
        cfg = scenario.cfg
        lo = scenario.tau_c - cfg.prior_width / 2.0
        hi = scenario.tau_c + cfg.prior_width / 2.0
        n_grid = int(round((hi - lo) / cfg.mle_grid_step)) + 1
        self.grid = np.linspace(lo, hi, n_grid)
        self.step = self.grid[1] - self.grid[0]
        self.templates = scenario.wave(scenario.t[None, :] - self.grid[:, None])
        self.half_energy = 0.5 * np.sum(self.templates ** 2, axis=1)
        self.trap = np.full(n_grid, 1.0)
        self.trap[[0, -1]] = 0.5

    def objective(self, r):
        return r @ self.templates.T - self.half_energy

    def _ml_from_objective(self, j):
        g = np.argmax(j, axis=1)
        rows = np.arange(j.shape[0])
        interior = (g > 0) & (g < j.shape[1] - 1)
        gm, gp = np.clip(g - 1, 0, None), np.clip(g + 1, None, j.shape[1] - 1)
        jm, j0, jp = j[rows, gm], j[rows, g], j[rows, gp]
        den = jm - 2.0 * j0 + jp
        with np.errstate(divide="ignore", invalid="ignore"):
            delta = np.where(interior & (den < 0), 0.5 * (jm - jp) / den, 0.0)
        theta = self.grid[g] + np.clip(delta, -0.5, 0.5) * self.step
        return np.clip(theta, self.grid[0], self.grid[-1])

    def _mmse_from_objective(self, j, sigma2):
        logp = j / sigma2
        w = np.exp(logp - logp.max(axis=1, keepdims=True)) * self.trap
        return (w @ self.grid) / np.sum(w, axis=1)

    def estimate(self, r):
        return self._ml_from_objective(self.objective(r))

    def estimate_both(self, r, sigma2):
        j = self.objective(r)
        return self._ml_from_objective(j), self._mmse_from_objective(j, sigma2)


class EarlyLateDLL:
    GUARD = 32

    def __init__(self, cfg, pilot):
        self.cfg = cfg
        m, sps, span, ta = cfg.dll_block_chips, cfg.sps, cfg.span, cfg.prior_width
        n_upd = cfg.dll_n_updates
        period = len(pilot)
        n_stream = int(np.ceil((n_upd * m + 2 * span + self.GUARD) / period)) * period
        self.chips = np.tile(np.asarray(pilot, dtype=float), n_stream // period)
        self.wave = BPSKWaveform(self.chips, cfg.rolloff, span)
        self.tau_c = self.GUARD + span + ta / 2.0 + 1.0
        n_total = int(np.ceil(self.tau_c + ta + n_stream + span + self.GUARD)) * sps
        self.t = np.arange(n_total) / sps
        lead = span + 1.0
        start = np.round((self.tau_c + np.arange(n_upd) * m - lead) * sps).astype(int)
        width = int(np.ceil((m + 2 * lead) * sps))
        self.block_idx = start[:, None] + np.arange(width)[None, :]
        self.block_chips = np.arange(n_upd)[:, None] * m + np.arange(m)[None, :]
        self.slope, self.el_diff, self.offset = self._block_constants()
        self.k_bar = float(np.mean(self.slope))
        n_acq = int(round(ta / cfg.acq_step)) + 1
        self.acq_grid = np.linspace(self.tau_c - ta / 2.0, self.tau_c + ta / 2.0, n_acq)
        lead_acq = span + 1 + ta / 2.0
        lo = int(np.floor((self.tau_c - lead_acq) * sps))
        hi = int(np.ceil((self.tau_c + period + lead_acq) * sps))
        self.acq_idx = np.arange(lo, hi)
        first = BPSKWaveform(np.asarray(pilot, dtype=float), cfg.rolloff, span)
        self.acq_templates = first(self.t[self.acq_idx][None, :] - self.acq_grid[:, None])

    def _replica(self, j, t, theta):
        k = self.block_chips[j]
        x = (t - theta)[..., None] - k
        return truncated_pulse(x, self.cfg.rolloff, self.cfg.span) @ self.chips[k]

    def _el(self, j, t, theta):
        d = self.cfg.el_spacing
        return self._replica(j, t, theta - d / 2.0), self._replica(j, t, theta + d / 2.0)

    def acquire(self, r):
        corr = r[:, self.acq_idx] @ self.acq_templates.T
        return self.acq_grid[np.argmax(corr, axis=1)]

    def _block_constants(self, h=1e-4):
        slope, diff, offset = [], [], []
        for j, idx in enumerate(self.block_idx):
            t = self.t[idx]
            rx = self.wave(t - self.tau_c)
            e_p, l_p = self._el(j, t, self.tau_c + h)
            e_m, l_m = self._el(j, t, self.tau_c - h)
            slope.append((np.sum(rx * (e_p - l_p)) - np.sum(rx * (e_m - l_m))) / (2 * h))
            e0, l0 = self._el(j, t, self.tau_c)
            diff.append(e0 - l0)
            offset.append(np.sum(rx * (e0 - l0)))
        return np.array(slope), np.array(diff), np.array(offset)

    def received(self, tau, sigma2, rng):
        r = np.empty((tau.size, self.t.size))
        for c in range(0, tau.size, 200):
            r[c:c + 200] = self.wave(self.t[None, :] - tau[c:c + 200, None])
        r += np.sqrt(sigma2) * rng.standard_normal(r.shape)
        return r

    def run(self, tau, sigma2, rng, keep_history=0, checkpoints=(), theta_init=None):
        k_loop, sps = self.cfg.dll_gain, self.cfg.sps
        r = self.received(tau, sigma2, rng)
        theta0 = self.acquire(r) if theta_init is None else np.asarray(theta_init, float).copy()
        theta = theta0.copy()
        n_upd = len(self.block_idx)
        hist = np.empty((keep_history, n_upd + 1))
        cp = {}
        if keep_history:
            hist[:, 0] = theta[:keep_history] - tau[:keep_history]
        last = r.shape[1] - 1
        for j in range(n_upd):
            shift = np.round((theta - self.tau_c) * sps).astype(int)
            idx = np.clip(self.block_idx[j][None, :] + shift[:, None], 0, last)
            early, late = self._el(j, self.t[idx], theta[:, None])
            corr = np.sum(np.take_along_axis(r, idx, axis=1) * (early - late), axis=1)
            theta = theta - k_loop * (corr - self.offset[j]) / self.k_bar
            if keep_history:
                hist[:, j + 1] = theta[:keep_history] - tau[:keep_history]
            if j + 1 in checkpoints:
                cp[j + 1] = theta - tau
        out = dict(theta=theta, theta0=theta0)
        if keep_history:
            out["hist"] = hist
        if checkpoints:
            out["cp"] = np.array([cp[c] for c in checkpoints])
        return out

    def pull_in_range(self, rng, step=0.05, max_err=4.0, tol=0.05):
        eps = np.arange(step, max_err + step / 2, step)
        rng_out = []
        for sign in (+1.0, -1.0):
            tau = np.full(eps.size, self.tau_c)
            th = self.run(tau, 0.0, rng, theta_init=self.tau_c + sign * eps)["theta"]
            ok = np.abs(th - tau) < tol
            n_ok = np.argmin(ok) if not ok.all() else eps.size
            rng_out.append(eps[n_ok - 1] if n_ok > 0 else 0.0)
        return float(min(rng_out))

    def s_curve(self, eps):
        eps = np.atleast_1d(np.asarray(eps, dtype=float))
        rx = self.wave(self.t - self.tau_c)
        theta = self.tau_c + eps
        shift = np.round(eps * self.cfg.sps).astype(int)
        out = np.zeros(eps.size)
        for j in range(len(self.block_idx)):
            idx = np.clip(self.block_idx[j][None, :] + shift[:, None], 0, rx.size - 1)
            early, late = self._el(j, self.t[idx], theta[:, None])
            out += (np.sum(rx[idx] * (early - late), axis=1) - self.offset[j]) / self.k_bar
        return out / len(self.block_idx)

    def equivalent_weighting(self):
        k = self.cfg.dll_gain
        a = 1.0 - k * self.slope / self.k_bar
        tail = np.append(np.cumprod(a[::-1])[::-1][1:], 1.0)
        c = k / self.k_bar * tail
        g = np.zeros(self.t.size)
        np.add.at(g, self.block_idx, c[:, None] * self.el_diff)
        return g

    def linear_theory_var(self, sigma2):
        return np.sum(self.equivalent_weighting() ** 2) * np.asarray(sigma2)
