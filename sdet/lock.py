"""Loss of lock of the early-late DLL as a Markov chain (notebook 09).

Uses the per-block tracking model of sdet/tracking.py (TrackingScenario), which is
only imported, never modified. Notation (all in chips):

    e_k   = theta_k - d_k          pre-update error seen by the discriminator at update k
    D_k   = sum_n r_k[n] (E - L)[n] / k_bar = D_b(e_k) + n_k,   b = k mod n_blk
    theta <- theta - K D_k,  d <- d + w   =>   e_{k+1} = e_k - K D_b(e_k) - K n_k - w_{k+1}

D_b is the noise-free S-curve of block b, n_k ~ N(0, r_b) the normalised discriminator
noise (exactly Gaussian, independent of e) and w ~ N(0, q). So e_k is EXACTLY a Markov
chain with a period-n_blk kernel; the only modelling choices are (i) the state grid and
(ii) optionally replacing D_b, r_b by their block averages D(e), r (homogeneous chain).

Lock region |e| < R_pull (R_pull = first zero of the block-averaged S-curve). The mean
exit time m(e) = 1 + sum_e' P(e -> e') m(e'), m = 0 outside, gives MTLL = m(0).

Contents
    DLLTables     replica tables -> fast sample-level DLL and exact per-block S-curves
    s_curve, pull_in_range, noise_var
    LockChain     absorbing (MTLL, P(lost by N)) or wide non-absorbing (MSE(k)) chain
    simulate_dll  direct Monte Carlo of the DLL on the sample-level model
"""
import numpy as np
from scipy.special import ndtr

__all__ = ["DLLTables", "s_curve", "pull_in_range", "noise_var", "LockChain", "simulate_dll",
           "linear_loop_mse", "crossing_db"]


class DLLTables:
    """Sampled replicas of every block on a fine delay grid (linear interpolation).

    sig[b, i]  = s_b(u - x_i)                            (received signal at delay x_i)
    el[b, i]   = s_b(u - x_i + d/2) - s_b(u - x_i - d/2) (early - late replica at theta = x_i)
    Rows outside the table are zero (exact: the replica has left the window sc.u).
    """

    def __init__(self, sc, step=1 / 128, sig_max=4.5, el_max=None, dtype=np.float32):
        self.sc, self.step, self.dtype = sc, step, dtype
        u, dsp = sc.u, sc.cfg.el_spacing / 2
        span = sc.cfg.span
        if el_max is None:   # beyond this every early/late replica is outside sc.u
            el_max = max(u[-1] + span + 1, -u[0] + sc.m + span + 1) + dsp + 2 * step
        # grids are integer multiples of `step`; u and d/2 are too (step = 1/(sps * 2^j)), so
        # every u - x +- d/2 lies on one fine time grid: evaluate each waveform there once.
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
        # ||E - L||^2 at each theta (for the exact projected-noise option)
        self.el_norm2 = np.sum(self.el.astype(float) ** 2, axis=2)

    @staticmethod
    def _interp(table, x0, step, b, x):
        """Rows of table[b] at positions x (linear interpolation; zero outside)."""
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
        """Exact noise-free S-curves D_b(eps) (d = 0, theta = eps), shape (n_blk, len(eps))."""
        eps = np.atleast_1d(np.asarray(eps, float))
        s0 = self.sc.waves  # signal at d = 0, evaluated exactly
        out = np.empty((self.sc.n_blk, eps.size))
        for b, w in enumerate(s0):
            out[b] = self.early_late(b, eps).astype(float) @ w(self.sc.u) / self.sc.k_bar
        return out


def s_curve(sc, eps, per_block=False, tables=None):
    """Noise-free S-curve D(eps), eps = theta - d, evaluated exactly on the sample grid.

    D_b(eps) = sum_u s_b(u) [s_b(u - eps + d/2) - s_b(u - eps - d/2)] / k_bar.
    Returns the block average (default) or all blocks, shape (n_blk, len(eps)).
    """
    eps = np.atleast_1d(np.asarray(eps, float))
    if tables is not None:
        db = tables.s_curve_blocks(eps)
    else:
        u, dsp = sc.u, sc.cfg.el_spacing / 2
        db = np.array([[np.sum(w(u) * (w(u - e + dsp) - w(u - e - dsp))) for e in eps]
                       for w in sc.waves]) / sc.k_bar
    return db if per_block else db.mean(axis=0)


def pull_in_range(eps, D):
    """Smallest eps > 0 where the S-curve D(eps) (on increasing grid eps) crosses zero.

    Linear interpolation between grid points; symmetric curve assumed (|eps| < R_pull is
    the region where the restoring force has the right sign).
    """
    eps, D = np.asarray(eps), np.asarray(D)
    pos = eps > 1e-9
    e, d = eps[pos], D[pos]
    j = np.nonzero(d <= 0)[0][0]
    return float(e[j - 1] + d[j - 1] * (e[j] - e[j - 1]) / (d[j - 1] - d[j]))


def noise_var(sc, ecn0, per_block=False):
    """Variance of the normalised discriminator noise n_k (chips^2), per block or averaged.

    n_k = sum_u v[u] (E - L)[u] / k_bar  ->  var = sigma^2 ||E - L||^2 / k_bar^2.
    The block average equals sc.r_dll(ecn0).
    """
    r_b = sc.sigma2(ecn0) * np.array([np.sum(e ** 2) for e in sc.el]) / sc.k_bar ** 2
    return r_b if per_block else float(np.mean(r_b))


class LockChain:
    """Discretised error chain e_{k+1} = e_k - K D(e_k) - K n_k - w_{k+1}.

    absorbing=True : states are cells of (-R, R) (R = R_pull by default); leaving = loss
                     of lock. Gives mean exit times and P(lost by step k).
    absorbing=False: states cover (-half_width, half_width), mass beyond the edge is put in
                     the edge cells (reflecting); gives the full error distribution, hence
                     MSE(k) including lost trials. half_width/step default to an automatic
                     grid wide enough for lost trials to drift over n_horizon updates.
    The discriminator-noise variance is evaluated per node (replica at theta = x): constant
    in lock, zero once the replicas have left the observation window sc.u (as in run()).
    cyclic=True uses the exact per-block kernels (period n_blk); False the block-averaged
    S-curve and noise variance (time-homogeneous).
    """

    def __init__(self, sc, ecn0, gain=None, *, R=None, half_width=None, step=None,
                 cyclic=True, absorbing=True, tables=None, curve_step=1 / 256, n_horizon=200):
        self.sc, self.ecn0 = sc, ecn0
        self.gain = sc.dll_gain_opt(ecn0) if gain is None else float(gain)
        self.cyclic, self.absorbing = cyclic, absorbing
        self.q = sc.q
        tables = DLLTables(sc) if tables is None else tables
        r_b = noise_var(sc, ecn0, per_block=True)
        s_lock = np.sqrt(self.gain ** 2 * np.max(r_b) + self.q)     # one-step spread in lock
        if absorbing:
            step = 0.005 if step is None else step
        else:   # wide chain: cover the drift of lost trials over the horizon (auto grid)
            if half_width is None:
                half_width = min(60.0, max(6.0, 2.0 + 4.0 * s_lock * np.sqrt(n_horizon)))
            if step is None:
                step = min(max(0.01, s_lock / 5), 0.2)
        self.step = step
        # S-curves on a fine grid (exact), interpolated to the chain nodes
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
        # noise variance at error x (replica at theta = x, signal at d = 0): constant inside the
        # lock region, falls to 0 once the replicas leave the observation window (as in run())
        rx = sc.sigma2(ecn0) * np.array([tables.el_norm2_at(b, self.x) for b in range(sc.n_blk)])             / sc.k_bar ** 2
        if cyclic:
            D = [np.interp(self.x, ec, c) for c in self.curve_blocks]
            r = list(rx)
        else:
            D, r = [np.interp(self.x, ec, self.curve)], [rx.mean(axis=0)]
        self.r = np.array(r)                     # (period, n): noise variance per node
        self.P = [self._kernel(d, rr) for d, rr in zip(D, r)]
        self.D_nodes = D

    def _kernel(self, D, r):
        k = self.gain
        mu = self.x - k * D
        s = np.sqrt(k * k * r + self.q)[:, None]
        cdf = ndtr((self.edges[None, :] - mu[:, None]) / s)          # (n, n+1)
        P = np.diff(cdf, axis=1)
        if not self.absorbing:          # reflect the tails into the edge cells
            P[:, 0] += cdf[:, 0]
            P[:, -1] += 1.0 - cdf[:, -1]
        return P

    @property
    def period(self):
        return len(self.P)

    # ---- absorbing chain: exit times --------------------------------------------
    def mean_exit_time(self):
        """m(e) on the nodes for an update that starts with block 0 (k = 0)."""
        if not self.absorbing:
            raise ValueError("mean exit time needs an absorbing chain")
        n = self.x.size
        A, c = np.eye(n), np.zeros(n)
        for P in self.P:                # m_0 = c + A m_0 with A = P_0 ... P_{L-1}
            c = c + A.sum(axis=1)
            A = A @ P
        return np.linalg.solve(np.eye(n) - A, c)

    def mtll(self, e0=0.0):
        """Mean time (updates) to loss of lock from pre-update error e0 at k = 0."""
        return float(np.interp(e0, self.x, self.mean_exit_time()))

    def mean_exit_time_all_phases(self):
        """m for every starting block phase b = 0..period-1 (rows)."""
        n = self.x.size
        out = np.empty((self.period, n))
        for s in range(self.period):
            A, c = np.eye(n), np.zeros(n)
            for j in range(self.period):
                c = c + A.sum(axis=1)
                A = A @ self.P[(s + j) % self.period]
            out[s] = np.linalg.solve(np.eye(n) - A, c)
        return out

    # ---- transient distributions ---------------------------------------------------
    def initial(self, p0=None, e0=None):
        """Initial cell masses: N(0, p0) (default sc.p0, like TrackingScenario.run) or a point e0."""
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
        """Masses p_k over the nodes for k = 0..n_steps-1 (pre-update errors), shape (n_steps, n)."""
        p = self.initial() if p_init is None else np.asarray(p_init, float)
        out = np.empty((n_steps, p.size))
        for k in range(n_steps):
            out[k] = p
            p = p @ self.P[k % self.period]
        return out

    def p_lost(self, n_steps, p_init=None):
        """P(|e_j| >= R for some j <= k), k = 0..n_steps-1 (absorbing chain only)."""
        if not self.absorbing:
            raise ValueError("p_lost needs an absorbing chain")
        return 1.0 - self.transient(n_steps, p_init).sum(axis=1)

    def mse(self, n_steps, p_init=None):
        """Post-update MSE E[(theta_k - d_k)^2], k = 0..n_steps-1 (non-absorbing chain).

        post-update error = e - K D_b(e) - K n,  so E = sum p(e) (e - K D_b(e))^2 + K^2 r_b.
        """
        pk = self.transient(n_steps, p_init)
        out = np.empty(n_steps)
        for k in range(n_steps):
            j = k % self.period
            m = self.x - self.gain * self.D_nodes[j]
            out[k] = pk[k] @ (m ** 2 + self.gain ** 2 * self.r[j])
        return out


def simulate_dll(tables, ecn0, gain=None, n_trials=1000, n_steps=200, rng=None, *,
                 e0=None, stop_R=None, noise="projected", recentre=2.0):
    """Direct Monte Carlo of the coherent early-late DLL on the sample-level model.

    Same model as TrackingScenario.run (one isolated block per update, random-walk delay,
    theta <- theta - K sum r (E - L) / k_bar), DLL only:
      * replicas from DLLTables (linear interpolation on a 1/128-chip grid, error < 1e-3),
      * noise="samples": white noise on every sample (as in run);
        noise="projected": the DLL only sees sum v (E-L), which is exactly N(0, sigma^2||E-L||^2),
        so it is drawn directly (same distribution, 100x fewer random numbers),
      * recentre: when |d| > recentre, d and theta are shifted together by a whole number of
        samples (sampled correlations are then unchanged); run() instead clips d at +-3.5,
      * e0=None starts like run(): d_0 ~ N(0, p0), theta_0 = 0; e0=x starts at error x.

    stop_R=None: returns dict with 'err' (n_steps, n_trials) post-update errors theta_k - d_k
    and 'pre' pre-update errors e_k. stop_R=R: runs each trial until its first |e_k| >= R
    (k >= 1) or n_steps, and returns 'T' (exit step, n_steps+1 if censored).
    """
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
    """Post-update MSE of the LINEARISED loop (D(e) = e), same start as run(): e_0 ~ N(0, p0).

    post_k = (1 - K)^2 pre_k + K^2 r,  pre_{k+1} = post_k + q  (-> tracking.dll_linear_var).
    """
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
    """Last x (dB) where the decreasing-in-x curve y crosses `level`, log-linear interpolation."""
    y = np.maximum(np.asarray(y, float), 1e-300)
    for i in range(len(x) - 1, 0, -1):
        if (y[i] - level) * (y[i - 1] - level) <= 0 and y[i] != y[i - 1]:
            f = (np.log(level) - np.log(y[i])) / (np.log(y[i - 1]) - np.log(y[i]))
            return float(x[i] + f * (x[i - 1] - x[i]))
    return float("nan")
