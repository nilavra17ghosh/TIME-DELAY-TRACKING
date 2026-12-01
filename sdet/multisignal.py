import numpy as np

from .model import BatchScenario, BPSKWaveform, random_chips
from .estimators import EarlyLateDLL


class MultiScenario(BatchScenario):
    def __init__(self, cfg, rng, chips=None, extra=4):
        super().__init__(cfg, rng, chips)
        n = self.t.size + int(round(extra * cfg.sps))
        self.t = np.arange(n) / cfg.sps
        self.energy = float(np.sum(self.wave(self.t - self.tau_c) ** 2))
        self.lo = self.tau_c - cfg.prior_width / 2.0
        self.hi = self.tau_c + cfg.prior_width / 2.0


def other_code(cfg, seed):
    chips = random_chips(cfg.n_chips, np.random.default_rng(seed))
    return BPSKWaveform(chips, cfg.rolloff, cfg.span)


def two_signal(sc, tau1, tau2, a2, wave2=None):
    w2 = sc.wave if wave2 is None else wave2
    tau1, tau2 = np.atleast_1d(tau1), np.atleast_1d(tau2)
    return sc.wave(sc.t[None, :] - tau1[:, None]) + a2 * w2(sc.t[None, :] - tau2[:, None])


def observe_two(sc, tau1, tau2, a2, en0, rng, wave2=None):
    clean = two_signal(sc, tau1, tau2, a2, wave2)
    return clean + rng.standard_normal(clean.shape) * np.sqrt(sc.sigma2(en0))


def correlations(sc, mle, tau1, tau2, rng, wave2=None, chunk=2000, w=None):
    w2 = sc.wave if wave2 is None else wave2
    n, g = len(tau1), mle.grid.size
    new_w = w is None
    c1, c2 = np.empty((n, g)), np.empty((n, g))
    w = np.empty((n, g)) if new_w else w
    for c in range(0, n, chunk):
        sl = slice(c, c + chunk)
        s1 = sc.wave(sc.t[None, :] - tau1[sl, None])
        s2 = w2(sc.t[None, :] - tau2[sl, None])
        c1[sl], c2[sl] = s1 @ mle.templates.T, s2 @ mle.templates.T
        if new_w:
            w[sl] = rng.standard_normal(s1.shape) @ mle.templates.T
    return dict(c1=c1, c2=c2, w=w)


def objective_two(sc, mle, comp, a2, en0, rows=slice(None)):
    j = comp["c1"][rows] + a2 * comp["c2"][rows] - mle.half_energy
    if np.isfinite(en0):
        j = j + np.sqrt(sc.sigma2(en0)) * comp["w"][rows]
    return j


def mle_two(sc, mle, comp, a2, en0, chunk=5000):
    n = comp["c1"].shape[0]
    out = np.empty(n)
    for c in range(0, n, chunk):
        sl = slice(c, c + chunk)
        out[sl] = mle._ml_from_objective(objective_two(sc, mle, comp, a2, en0, sl))
    return out


def noise_free_bias(sc, mle, delta, a2, tau1=None, wave2=None):
    delta, a2 = np.broadcast_arrays(np.atleast_1d(delta).astype(float), np.atleast_1d(a2).astype(float))
    t1 = sc.lo + 1.0 if tau1 is None else tau1
    r = two_signal(sc, np.full(delta.size, t1), t1 + delta.ravel(), 1.0, wave2)
    s1 = sc.wave(sc.t - t1)
    r = s1[None, :] + a2.ravel()[:, None] * (r - s1[None, :])
    return (mle.estimate(r) - t1).reshape(delta.shape)


def first_lobes(grid, j, n=2, min_sep=0.75):
    peaks = np.flatnonzero((j[1:-1] > j[:-2]) & (j[1:-1] >= j[2:])) + 1
    peaks = peaks[np.argsort(j[peaks])[::-1]]
    out = []
    for p in peaks:
        if all(abs(grid[p] - grid[q]) >= min_sep for q in out):
            out.append(p)
        if len(out) == n:
            break
    return np.array(out, dtype=int)


def crlb_two_path(sc, en0, delta, a2, tau1=None, wave2=None, a1=1.0, amplitudes_known=False):
    w2 = sc.wave if wave2 is None else wave2
    t1 = sc.tau_c if tau1 is None else tau1
    delta = np.atleast_1d(np.asarray(delta, float))
    s1, ds1 = sc.wave(sc.t - t1), sc.wave.derivative(sc.t - t1)
    out = np.empty(delta.size)
    for k, d in enumerate(delta):
        s2, ds2 = w2(sc.t - t1 - d), w2.derivative(sc.t - t1 - d)
        D = np.stack([-a1 * ds1, -a2 * ds2, s1, s2], axis=1)
        if amplitudes_known:
            D = D[:, :2]
        fim = D.T @ D / sc.sigma2(en0)
        out[k] = np.linalg.inv(fim)[0, 0]
    return out


class JointMLE:
    def __init__(self, sc, mle, min_sep=0.125):
        self.grid, self.step = mle.grid, mle.step
        self.templates = mle.templates
        self.en = np.sum(mle.templates ** 2, axis=1)
        self.gram = mle.templates @ mle.templates.T
        g = self.grid.size
        m = int(round(min_sep / self.step))
        i, j = np.triu_indices(g, k=m)
        self.i, self.j = i, j
        det = self.en[i] * self.en[j] - self.gram[i, j] ** 2
        self._a, self._b, self._c = self.en[j] / det, -2 * self.gram[i, j] / det, self.en[i] / det
        self.m = m

    def _p(self, c, i, j):
        rows = np.arange(c.shape[0])
        ci, cj = c[rows, i], c[rows, j]
        rij = self.gram[i, j]
        det = self.en[i] * self.en[j] - rij ** 2
        return (self.en[j] * ci ** 2 - 2 * rij * ci * cj + self.en[i] * cj ** 2) / det

    def _refine(self, c, i, j, which):
        g = self.grid.size
        if which == 0:
            im, ip = i - 1, i + 1
            ok = (im >= 0) & (j - ip >= self.m)
            im, ip = np.clip(im, 0, g - 1), np.minimum(ip, j)
            pm, p0, pp = self._p(c, im, j), self._p(c, i, j), self._p(c, ip, j)
        else:
            im, ip = j - 1, j + 1
            ok = (ip <= g - 1) & (im - i >= self.m)
            im, ip = np.maximum(im, i), np.clip(ip, 0, g - 1)
            pm, p0, pp = self._p(c, i, im), self._p(c, i, j), self._p(c, i, ip)
        den = pm - 2 * p0 + pp
        with np.errstate(divide="ignore", invalid="ignore"):
            d = np.where(ok & (den < 0), 0.5 * (pm - pp) / den, 0.0)
        return np.clip(d, -0.5, 0.5) * self.step

    def glrt(self, r, sigma2, chunk=100):
        c_all = r @ self.templates.T
        p1 = np.max(c_all ** 2 / self.en, axis=1)
        p2 = np.empty(r.shape[0])
        for s in range(0, r.shape[0], chunk):
            c = c_all[s:s + chunk]
            ci, cj = c[:, self.i], c[:, self.j]
            p2[s:s + chunk] = np.max(self._a * ci ** 2 + self._b * ci * cj + self._c * cj ** 2, axis=1)
        return (p2 - p1) / sigma2

    def estimate(self, r, chunk=100):
        c_all = r @ self.templates.T
        t1, t2 = np.empty(r.shape[0]), np.empty(r.shape[0])
        for s in range(0, r.shape[0], chunk):
            c = c_all[s:s + chunk]
            ci, cj = c[:, self.i], c[:, self.j]
            p = self._a * ci ** 2 + self._b * ci * cj + self._c * cj ** 2
            k = np.argmax(p, axis=1)
            i, j = self.i[k], self.j[k]
            t1[s:s + chunk] = self.grid[i] + self._refine(c, i, j, 0)
            t2[s:s + chunk] = self.grid[j] + self._refine(c, i, j, 1)
        return t1, t2


class EchoDLL(EarlyLateDLL):
    def __init__(self, cfg, pilot, a2=0.0, delta=1.0):
        super().__init__(cfg, pilot)
        self.a2, self.delta = a2, delta

    def received(self, tau, sigma2, rng):
        r = np.empty((tau.size, self.t.size))
        for c in range(0, tau.size, 200):
            tt = self.t[None, :] - tau[c:c + 200, None]
            r[c:c + 200] = self.wave(tt) + self.a2 * self.wave(tt - self.delta)
        r += np.sqrt(sigma2) * rng.standard_normal(r.shape)
        return r

    def s_curve_echo(self, eps):
        eps = np.atleast_1d(np.asarray(eps, dtype=float))
        rx = self.wave(self.t - self.tau_c) + self.a2 * self.wave(self.t - self.tau_c - self.delta)
        theta = self.tau_c + eps
        shift = np.round(eps * self.cfg.sps).astype(int)
        out = np.zeros(eps.size)
        for j in range(len(self.block_idx)):
            idx = np.clip(self.block_idx[j][None, :] + shift[:, None], 0, rx.size - 1)
            early, late = self._el(j, self.t[idx], theta[:, None])
            out += (np.sum(rx[idx] * (early - late), axis=1) - self.offset[j]) / self.k_bar
        return out / len(self.block_idx)

    def noise_free_lock(self):
        tc = np.array([self.tau_c])
        out = self.run(tc, 0.0, np.random.default_rng(0), keep_history=1, theta_init=tc)
        per = self.cfg.n_chips // self.cfg.dll_block_chips
        return float(out["theta"][0] - tc[0]), float(out["hist"][0, -per:].mean())

    def lock_point(self, lo=-0.6, hi=1.2, n=361):
        eps = np.linspace(lo, hi, n)
        d = self.s_curve_echo(eps)
        k = np.flatnonzero((d[:-1] <= 0) & (d[1:] > 0))
        if k.size == 0:
            return np.nan
        z = eps[k] - d[k] * (eps[k + 1] - eps[k]) / (d[k + 1] - d[k])
        return float(z[np.argmin(np.abs(z))])


def early_late_lock(sc, delta, a2, d=0.5, lo=-0.6, hi=1.2, n=1801):
    t1 = sc.lo + 1.0
    rx = sc.wave(sc.t - t1) + a2 * sc.wave(sc.t - t1 - delta)
    eps = np.linspace(lo, hi, n)
    e = sc.wave(sc.t[None, :] - (t1 + eps - d / 2)[:, None]) @ rx
    l_ = sc.wave(sc.t[None, :] - (t1 + eps + d / 2)[:, None]) @ rx
    dd = e - l_
    k = np.flatnonzero((dd[:-1] <= 0) & (dd[1:] > 0))
    z = eps[k] - dd[k] * (eps[k + 1] - eps[k]) / (dd[k + 1] - dd[k])
    return float(z[np.argmin(np.abs(z))]) if z.size else np.nan


def crossing(x, y, level):
    y = np.maximum(y, 1e-12)
    for i in range(len(x) - 1, 0, -1):
        if y[i] <= level < y[i - 1]:
            f = (np.log(level) - np.log(y[i])) / (np.log(y[i - 1]) - np.log(y[i]))
            return x[i] + f * (x[i - 1] - x[i])
    return np.nan


def boot_counts(n, n_boot, seed):
    g = np.random.default_rng(seed)
    return np.stack([np.bincount(g.integers(0, n, n), minlength=n) for _ in range(n_boot)]).astype(np.float32)


def thresholds(snr, err, cr, ref=None, counts=None):
    ref = 0.0 if ref is None else ref
    sq = (err ** 2).astype(np.float32)
    gr = (np.abs(err - ref) > 0.5).astype(np.float32)
    n = err.shape[1]
    pt = np.array([crossing(snr, sq.mean(1) / cr, 2.0), crossing(snr, gr.mean(1), 0.01)])
    if counts is None:
        return pt, None
    mse_b = counts @ sq.T / n
    gr_b = counts @ gr.T / n
    boot = np.array([[crossing(snr, m / cr, 2.0), crossing(snr, q, 0.01)] for m, q in zip(mse_b, gr_b)])
    return pt, boot


def ci(b):
    return np.nanpercentile(b, [2.5, 97.5])
