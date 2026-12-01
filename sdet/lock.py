import numpy as np
from scipy.special import ndtr

__all__ = ["DLLTables", "s_curve", "pull_in_range", "noise_var", "LockChain", "simulate_dll",
           "linear_loop_mse", "crossing_db"]


class DLLTables:
    def __init__(self, sc, step=1 / 128, sig_max=4.5, el_max=None, dtype=np.float32):
        self.sc, self.step, self.dtype = sc, step, dtype
        u, dsp = sc.u, sc.cfg.el_spacing / 2
        span = sc.cfg.span
        if el_max is None:
            el_max = max(u[-1] + span + 1, -u[0] + sc.m + span + 1) + dsp + 2 * step
        inv = int(round(1 / step))
        if abs(inv * step - 1) > 1e-12 or any(abs(v * inv - round(v * inv)) > 1e-9
                                              for v in (u[0], 1 / sc.cfg.sps, dsp)):
            raise ValueError("step must divide the sample spacing and d/2")
        sig_max, el_max = np.ceil(sig_max * inv) / inv, np.ceil(el_max * inv) / inv
        self.sig_max, self.el_max = sig_max, el_max
        self.xs = np.arange(-round(sig_max * inv), round(sig_max * inv) + 1) / inv
        self.xe = np.arange(-round(el_max * inv), round(el_max * inv) + 1) / inv
        j_lo = int(round((u[0] - el_max - dsp) * inv)) - 1
        j_hi = int(round((u[-1] + el_max + dsp) * inv)) + 1
        t_fine = np.arange(j_lo, j_hi + 1) / inv
        ju = np.round(u * inv).astype(np.int64) - j_lo
        js = np.round(self.xs * inv).astype(np.int64)
        je = np.round(self.xe * inv).astype(np.int64)
        jd = int(round(dsp * inv))
        self.sig = np.empty((sc.n_blk, js.size, u.size), dtype)
        self.el = np.empty((sc.n_blk, je.size, u.size), dtype)
        for b, w in enumerate(sc.waves):
            f = w(t_fine)
            self.sig[b] = f[ju[None, :] - js[:, None]]
            self.el[b] = f[ju[None, :] - je[:, None] + jd] - f[ju[None, :] - je[:, None] - jd]
        self.el_norm2 = np.sum(self.el.astype(float) ** 2, axis=2)

    @staticmethod
    def _interp(table, x0, step, b, x):
        f = (x - x0) / step
        i = np.floor(f).astype(np.int64)
        n = table.shape[1]
        inside = (i >= 0) & (i < n - 1)
        i = np.clip(i, 0, n - 2)
        f = (f - i)[:, None].astype(table.dtype)
        rows = table[b, i] * (1 - f) + table[b, i + 1] * f
        rows[~inside] = 0.0
        return rows

    def signal(self, b, d):
        return self._interp(self.sig, self.xs[0], self.step, b, d)

    def early_late(self, b, theta):
        return self._interp(self.el, self.xe[0], self.step, b, theta)

    def el_norm2_at(self, b, theta):
        return np.interp(theta, self.xe, self.el_norm2[b], left=0.0, right=0.0)

    def s_curve_blocks(self, eps):
        eps = np.atleast_1d(np.asarray(eps, float))
        s0 = self.sc.waves
        out = np.empty((self.sc.n_blk, eps.size))
        for b, w in enumerate(s0):
            out[b] = self.early_late(b, eps).astype(float) @ w(self.sc.u) / self.sc.k_bar
        return out


def s_curve(sc, eps, per_block=False, tables=None):
    eps = np.atleast_1d(np.asarray(eps, float))
    if tables is not None:
        db = tables.s_curve_blocks(eps)
    else:
        u, dsp = sc.u, sc.cfg.el_spacing / 2
        db = np.array([[np.sum(w(u) * (w(u - e + dsp) - w(u - e - dsp))) for e in eps]
                       for w in sc.waves]) / sc.k_bar
    return db if per_block else db.mean(axis=0)


def pull_in_range(eps, D):
    eps, D = np.asarray(eps), np.asarray(D)
    pos = eps > 1e-9
    e, d = eps[pos], D[pos]
    j = np.nonzero(d <= 0)[0][0]
    return float(e[j - 1] + d[j - 1] * (e[j] - e[j - 1]) / (d[j - 1] - d[j]))


def noise_var(sc, ecn0, per_block=False):
    r_b = sc.sigma2(ecn0) * np.array([np.sum(e ** 2) for e in sc.el]) / sc.k_bar ** 2
    return r_b if per_block else float(np.mean(r_b))


class LockChain:
    def __init__(self, sc, ecn0, gain=None, *, R=None, half_width=None, step=None,
                 cyclic=True, absorbing=True, tables=None, curve_step=1 / 256, n_horizon=200):
        self.sc, self.ecn0 = sc, ecn0
        self.gain = sc.dll_gain_opt(ecn0) if gain is None else float(gain)
        self.cyclic, self.absorbing = cyclic, absorbing
        self.q = sc.q
        tables = DLLTables(sc) if tables is None else tables
        r_b = noise_var(sc, ecn0, per_block=True)
        s_lock = np.sqrt(self.gain ** 2 * np.max(r_b) + self.q)
        if absorbing:
            step = 0.005 if step is None else step
        else:
            if half_width is None:
                half_width = min(60.0, max(6.0, 2.0 + 4.0 * s_lock * np.sqrt(n_horizon)))
            if step is None:
                step = min(max(0.01, s_lock / 5), 0.2)
        self.step = step
        lim = (R if absorbing else half_width) or 0.0
        lim = max(lim, 3.0) + 0.5
        ec = np.arange(-lim, lim + curve_step / 2, curve_step)
        self.curve_eps = ec
        self.curve_blocks = s_curve(sc, ec, per_block=True, tables=tables)
        self.curve = self.curve_blocks.mean(axis=0)
        self.R_pull = pull_in_range(ec, self.curve)
        if absorbing:
            self.R = self.R_pull if R is None else float(R)
            edge = self.R
        else:
            edge = float(half_width)
        n = int(round(2 * edge / step))
        self.edges = np.linspace(-edge, edge, n + 1)
        self.x = 0.5 * (self.edges[1:] + self.edges[:-1])
        rx = sc.sigma2(ecn0) * np.array([tables.el_norm2_at(b, self.x) for b in range(sc.n_blk)])             / sc.k_bar ** 2
        if cyclic:
            D = [np.interp(self.x, ec, c) for c in self.curve_blocks]
            r = list(rx)
        else:
            D, r = [np.interp(self.x, ec, self.curve)], [rx.mean(axis=0)]
        self.r = np.array(r)
        self.P = [self._kernel(d, rr) for d, rr in zip(D, r)]
        self.D_nodes = D

    def _kernel(self, D, r):
        k = self.gain
        mu = self.x - k * D
        s = np.sqrt(k * k * r + self.q)[:, None]
        cdf = ndtr((self.edges[None, :] - mu[:, None]) / s)
        P = np.diff(cdf, axis=1)
        if not self.absorbing:
            P[:, 0] += cdf[:, 0]
            P[:, -1] += 1.0 - cdf[:, -1]
        return P

    @property
    def period(self):
        return len(self.P)

    def mean_exit_time(self):
        if not self.absorbing:
            raise ValueError("mean exit time needs an absorbing chain")
        n = self.x.size
        A, c = np.eye(n), np.zeros(n)
        for P in self.P:
            c = c + A.sum(axis=1)
            A = A @ P
        return np.linalg.solve(np.eye(n) - A, c)

    def mtll(self, e0=0.0):
        return float(np.interp(e0, self.x, self.mean_exit_time()))

    def mean_exit_time_all_phases(self):
        n = self.x.size
        out = np.empty((self.period, n))
        for s in range(self.period):
            A, c = np.eye(n), np.zeros(n)
            for j in range(self.period):
                c = c + A.sum(axis=1)
                A = A @ self.P[(s + j) % self.period]
            out[s] = np.linalg.solve(np.eye(n) - A, c)
        return out

    def initial(self, p0=None, e0=None):
        if e0 is not None:
            p = np.zeros(self.x.size)
            p[np.argmin(np.abs(self.x - e0))] = 1.0
            return p
        s = np.sqrt(self.sc.p0 if p0 is None else p0)
        cdf = ndtr(self.edges / s)
        p = np.diff(cdf)
        if not self.absorbing:
            p[0] += cdf[0]
            p[-1] += 1.0 - cdf[-1]
        return p

    def transient(self, n_steps, p_init=None):
        p = self.initial() if p_init is None else np.asarray(p_init, float)
        out = np.empty((n_steps, p.size))
        for k in range(n_steps):
            out[k] = p
            p = p @ self.P[k % self.period]
        return out

    def p_lost(self, n_steps, p_init=None):
        if not self.absorbing:
            raise ValueError("p_lost needs an absorbing chain")
        return 1.0 - self.transient(n_steps, p_init).sum(axis=1)

    def mse(self, n_steps, p_init=None):
        pk = self.transient(n_steps, p_init)
        out = np.empty(n_steps)
        for k in range(n_steps):
            j = k % self.period
            m = self.x - self.gain * self.D_nodes[j]
            out[k] = pk[k] @ (m ** 2 + self.gain ** 2 * self.r[j])
        return out


def simulate_dll(tables, ecn0, gain=None, n_trials=1000, n_steps=200, rng=None, *,
                 e0=None, stop_R=None, noise="projected", recentre=2.0):
    sc = tables.sc
    rng = np.random.default_rng() if rng is None else rng
    k_gain = sc.dll_gain_opt(ecn0) if gain is None else float(gain)
    s2, sd_q, sps = sc.sigma2(ecn0), np.sqrt(sc.q), sc.cfg.sps
    n = n_trials
    if e0 is None:
        d = rng.normal(0.0, np.sqrt(sc.p0), n)
        theta = np.zeros(n)
    else:
        d = np.zeros(n)
        theta = np.full(n, float(e0))
    track = stop_R is None
    if track:
        err, pre = np.empty((n_steps, n)), np.empty((n_steps, n))
    else:
        T = np.full(n, n_steps + 1, dtype=np.int64)
        alive = np.arange(n)
    for k in range(n_steps):
        b = k % sc.n_blk
        if k:
            d = d + sd_q * rng.standard_normal(d.size)
        if recentre is not None:
            big = np.abs(d) > recentre
            if big.any():
                sh = np.round(d[big] * sps) / sps
                d[big] -= sh
                theta[big] -= sh
        e = theta - d
        if not track:
            if k:
                out = np.abs(e) >= stop_R
                if out.any():
                    T[alive[out]] = k
                    keep = ~out
                    alive, d, theta, e = alive[keep], d[keep], theta[keep], e[keep]
                    if alive.size == 0:
                        break
        el = tables.early_late(b, theta)
        corr = np.einsum("ij,ij->i", tables.signal(b, d), el, dtype=float)
        if noise == "samples":
            v = rng.standard_normal((theta.size, sc.u.size))
            corr = corr + np.sqrt(s2) * np.einsum("ij,ij->i", v, el, dtype=float)
        else:
            corr = corr + np.sqrt(s2 * tables.el_norm2_at(b, theta)) * rng.standard_normal(theta.size)
        theta = theta - k_gain * corr / sc.k_bar
        if track:
            pre[k], err[k] = e, theta - d
    if track:
        return {"err": err, "pre": pre, "gain": k_gain}
    return {"T": T, "gain": k_gain, "censored": int(np.sum(T > n_steps))}


def linear_loop_mse(sc, ecn0, gain=None, n_steps=200, p0=None):
    k = sc.dll_gain_opt(ecn0) if gain is None else float(gain)
    r, v = sc.r_dll(ecn0), sc.p0 if p0 is None else p0
    out = np.empty(n_steps)
    for i in range(n_steps):
        if i:
            v = v + sc.q
        v = (1 - k) ** 2 * v + k * k * r
        out[i] = v
    return out


def crossing_db(x, y, level):
    y = np.maximum(np.asarray(y, float), 1e-300)
    for i in range(len(x) - 1, 0, -1):
        if (y[i] - level) * (y[i - 1] - level) <= 0 and y[i] != y[i - 1]:
            f = (np.log(level) - np.log(y[i])) / (np.log(y[i - 1]) - np.log(y[i]))
            return float(x[i] + f * (x[i - 1] - x[i]))
    return float("nan")
