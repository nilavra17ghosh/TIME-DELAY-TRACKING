"""Two BPSK signals in one batch (notebook 11): what happens to the single-signal MLE
and the DLL when a second signal is present, and what the joint (2-delay) MLE and
2-path CRLB say.

Model (time in chips, a1 = 1 is the target, E/N0 is the TARGET's total-batch E/N0):

    r[n] = s1(t_n - tau1) + a2 * s2(t_n - tau2) + w[n],    w ~ N(0, sigma^2),
    sigma^2 = E1 / (2 E/N0),    E1 = sum_n s1[n]^2.

    case A (multipath / echo):        s2 = s1 (same code), tau2 = tau1 + Delta, Delta > 0
    case B (second transmitter):      s2 = a different random 64-chip BPSK code, tau2 random

Everything else (pulse, pilot, sampling, prior window, BatchMLE) is the project's
single-signal model unchanged. The single-signal receiver does NOT know about the
second signal: it maximises J(theta) = <r, s1_theta> - ||s1_theta||^2 / 2.

Speed trick (exact): J is linear in r, so for every trial
    J(theta) = C1(theta) + a2 * C2(theta) + sigma * W(theta) - ||s1_theta||^2 / 2,
    C1 = <s1_tau1, s1_theta>,  C2 = <s2_tau2, s1_theta>,  W = <w_unit, s1_theta>.
C1, C2, W are computed once; any (a2, E/N0) then costs one arg-max. Using the same
noise for every (a2, E/N0) also makes all comparisons paired (common random numbers).
"""
import numpy as np

from .model import BatchScenario, BPSKWaveform, random_chips
from .estimators import EarlyLateDLL


# ----------------------------------------------------------------------------
# Scenario: the project's BatchScenario with room for a delayed second path
# ----------------------------------------------------------------------------
class MultiScenario(BatchScenario):
    """BatchScenario whose observation window is `extra` chips longer at the end,
    so a second path delayed by up to `extra` chips past the prior window is fully
    observed. The prior window, tau_c, E1 and sigma^2(E/N0) are unchanged."""

    def __init__(self, cfg, rng, chips=None, extra=4):
        super().__init__(cfg, rng, chips)
        n = self.t.size + int(round(extra * cfg.sps))
        self.t = np.arange(n) / cfg.sps
        self.energy = float(np.sum(self.wave(self.t - self.tau_c) ** 2))
        self.lo = self.tau_c - cfg.prior_width / 2.0
        self.hi = self.tau_c + cfg.prior_width / 2.0


def other_code(cfg, seed):
    """A second, independent random BPSK code (case B), same pulse and length."""
    chips = random_chips(cfg.n_chips, np.random.default_rng(seed))
    return BPSKWaveform(chips, cfg.rolloff, cfg.span)


def two_signal(sc, tau1, tau2, a2, wave2=None):
    """Noise-free r for each (tau1, tau2) pair -> (n, n_samples)."""
    w2 = sc.wave if wave2 is None else wave2
    tau1, tau2 = np.atleast_1d(tau1), np.atleast_1d(tau2)
    return sc.wave(sc.t[None, :] - tau1[:, None]) + a2 * w2(sc.t[None, :] - tau2[:, None])


def observe_two(sc, tau1, tau2, a2, en0, rng, wave2=None):
    clean = two_signal(sc, tau1, tau2, a2, wave2)
    return clean + rng.standard_normal(clean.shape) * np.sqrt(sc.sigma2(en0))


# ----------------------------------------------------------------------------
# Single-signal MLE on two-signal data (decomposed objective)
# ----------------------------------------------------------------------------
def correlations(sc, mle, tau1, tau2, rng, wave2=None, chunk=2000, w=None):
    """C1, C2, W (each (n, n_grid)) for the decomposition in the module docstring.
    Pass a previous result's W as `w` to reuse the same noise (rng is then unused)."""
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
    """J(theta) for amplitude a2 at total target E/N0 en0 (noise-free if en0 is inf)."""
    j = comp["c1"][rows] + a2 * comp["c2"][rows] - mle.half_energy
    if np.isfinite(en0):
        j = j + np.sqrt(sc.sigma2(en0)) * comp["w"][rows]
    return j


def mle_two(sc, mle, comp, a2, en0, chunk=5000):
    """Single-signal MLE estimates for every trial (chunked to bound memory)."""
    n = comp["c1"].shape[0]
    out = np.empty(n)
    for c in range(0, n, chunk):
        sl = slice(c, c + chunk)
        out[sl] = mle._ml_from_objective(objective_two(sc, mle, comp, a2, en0, sl))
    return out


def noise_free_bias(sc, mle, delta, a2, tau1=None, wave2=None):
    """Noise-free single-signal MLE error theta_hat - tau1 for tau2 = tau1 + delta.

    delta, a2 may be arrays (broadcast together); tau1 defaults to 1 chip above the
    window's lower edge, so tau2 stays inside the search window for delta <= Ta - 1
    and an early (anti-phase) pull of up to 1 chip is not clipped by the edge.
    """
    delta, a2 = np.broadcast_arrays(np.atleast_1d(delta).astype(float), np.atleast_1d(a2).astype(float))
    t1 = sc.lo + 1.0 if tau1 is None else tau1
    r = two_signal(sc, np.full(delta.size, t1), t1 + delta.ravel(), 1.0, wave2)
    # put a2 in: r = s1 + a2 s2  -> rebuild with per-row amplitude
    s1 = sc.wave(sc.t - t1)
    r = s1[None, :] + a2.ravel()[:, None] * (r - s1[None, :])
    return (mle.estimate(r) - t1).reshape(delta.shape)


def first_lobes(grid, j, n=2, min_sep=0.75):
    """Positions of the n highest local maxima of a 1-D objective, >= min_sep apart."""
    peaks = np.flatnonzero((j[1:-1] > j[:-2]) & (j[1:-1] >= j[2:])) + 1
    peaks = peaks[np.argsort(j[peaks])[::-1]]
    out = []
    for p in peaks:
        if all(abs(grid[p] - grid[q]) >= min_sep for q in out):
            out.append(p)
        if len(out) == n:
            break
    return np.array(out, dtype=int)


# ----------------------------------------------------------------------------
# Fisher information: CRLB on tau1 when (a1, a2, tau1, tau2) are all unknown
# ----------------------------------------------------------------------------
def crlb_two_path(sc, en0, delta, a2, tau1=None, wave2=None, a1=1.0, amplitudes_known=False):
    """[I^-1]_{tau1 tau1} for the real model mu = a1 s1(t - tau1) + a2 s2(t - tau2),
    unknowns theta = (tau1, tau2, a1, a2), AWGN sigma^2 = E1 / (2 E/N0):
        I = D^T D / sigma^2,  D = [-a1 s1', -a2 s2', s1, s2]  (columns over samples).
    With all four unknown the result does not depend on a2 (rescaling a column of D
    by a2 only rescales the tau2 parameter); with amplitudes_known=True only
    (tau1, tau2) are unknown and the result does depend on a2.
    Returns an array over delta (en0 scalar)."""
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


# ----------------------------------------------------------------------------
# Joint two-delay MLE (amplitudes by least squares)
# ----------------------------------------------------------------------------
class JointMLE:
    """argmax over grid pairs (theta_i < theta_j) of the least-squares fit of
    r ~ b1 s(t - theta_i) + b2 s(t - theta_j)  (b1, b2 free, real):

        P(i, j) = c^T M^-1 c,   c = [<r, s_i>, <r, s_j>],  M = [[E_i, R_ij], [R_ij, E_j]],

    which is the maximised log-likelihood up to constants. Pairs closer than
    `min_sep` chips are excluded (M becomes singular as the paths coincide).
    The target estimate is the EARLIER path (the direct path in case A).
    Each coordinate is refined by a parabola through its neighbours, the other held fixed.
    """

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
        """P for per-trial index arrays i, j (c: (n, G))."""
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
        """GLRT statistic for 'two paths' (H1) vs 'one path' (H0), amplitudes and delays unknown:
            T = 2 [ max_{i<j} P(i, j) - max_i <r, s_i>^2 / E_i ] / (2 sigma^2) = (P2 - P1) / sigma^2,
        i.e. twice the log generalised-likelihood ratio. Large T -> declare a second path."""
        c_all = r @ self.templates.T
        p1 = np.max(c_all ** 2 / self.en, axis=1)
        p2 = np.empty(r.shape[0])
        for s in range(0, r.shape[0], chunk):
            c = c_all[s:s + chunk]
            ci, cj = c[:, self.i], c[:, self.j]
            p2[s:s + chunk] = np.max(self._a * ci ** 2 + self._b * ci * cj + self._c * cj ** 2, axis=1)
        return (p2 - p1) / sigma2

    def estimate(self, r, chunk=100):
        """-> (tau1_hat, tau2_hat) arrays, tau1_hat < tau2_hat."""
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


# ----------------------------------------------------------------------------
# DLL with an echo (same code) in the received stream
# ----------------------------------------------------------------------------
class EchoDLL(EarlyLateDLL):
    """The project's EarlyLateDLL, unchanged, fed with r = s(t - tau) + a2 s(t - tau - delta) + w.

    The receiver does not know about the echo: replicas, slopes k_j and offsets b_j are
    the echo-free ones (computed by EarlyLateDLL.__init__ before the echo is set)."""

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
        """Noise-free discriminator D(eps) (block average, unit slope without echo)
        with the echo present: the replica of EarlyLateDLL.s_curve with rx including the echo."""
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
        """Noise-free run started at the true delay -> (final error, mean error over the last
        pilot period). With an echo the echo-free offsets b_j no longer cancel block by block,
        so theta ripples with the pilot period; the final estimate sits at one phase of it."""
        tc = np.array([self.tau_c])
        out = self.run(tc, 0.0, np.random.default_rng(0), keep_history=1, theta_init=tc)
        per = self.cfg.n_chips // self.cfg.dll_block_chips          # updates per pilot period
        return float(out["theta"][0] - tc[0]), float(out["hist"][0, -per:].mean())

    def lock_point(self, lo=-0.6, hi=1.2, n=361):
        """Stable zero of the S-curve nearest to 0 (D crosses from - to +): the noise-free lock bias."""
        eps = np.linspace(lo, hi, n)
        d = self.s_curve_echo(eps)
        k = np.flatnonzero((d[:-1] <= 0) & (d[1:] > 0))
        if k.size == 0:
            return np.nan
        z = eps[k] - d[k] * (eps[k + 1] - eps[k]) / (d[k + 1] - d[k])
        return float(z[np.argmin(np.abs(z))])


def early_late_lock(sc, delta, a2, d=0.5, lo=-0.6, hi=1.2, n=1801):
    """Lock point of an ideal full-batch coherent early-late discriminator:
    the theta near tau where C(theta - d/2) = C(theta + d/2), C(theta) = <r_clean, s_theta>.
    (Same discriminator as the DLL but over the whole pilot at once; d -> 0 gives the MLE peak.)"""
    t1 = sc.lo + 1.0
    rx = sc.wave(sc.t - t1) + a2 * sc.wave(sc.t - t1 - delta)
    eps = np.linspace(lo, hi, n)
    e = sc.wave(sc.t[None, :] - (t1 + eps - d / 2)[:, None]) @ rx
    l_ = sc.wave(sc.t[None, :] - (t1 + eps + d / 2)[:, None]) @ rx
    dd = e - l_                                   # ~ +eps near lock (as in the DLL)
    k = np.flatnonzero((dd[:-1] <= 0) & (dd[1:] > 0))
    z = eps[k] - dd[k] * (eps[k + 1] - eps[k]) / (dd[k + 1] - dd[k])
    return float(z[np.argmin(np.abs(z))]) if z.size else np.nan


# ----------------------------------------------------------------------------
# Threshold measurement with a paired (common-trial) bootstrap
# ----------------------------------------------------------------------------
def crossing(x, y, level):
    """Highest x at which y (larger at low SNR) first exceeds `level`, scanning down
    from high SNR; linear in (x, log y). Same rule as notebook 06. Points at the top
    of the grid that are already above `level` (a bias floor) are skipped, so the
    crossing found is the low-SNR departure. NaN if y never drops below `level`."""
    y = np.maximum(y, 1e-12)
    for i in range(len(x) - 1, 0, -1):
        if y[i] <= level < y[i - 1]:
            f = (np.log(level) - np.log(y[i])) / (np.log(y[i - 1]) - np.log(y[i]))
            return x[i] + f * (x[i - 1] - x[i])
    return np.nan


def boot_counts(n, n_boot, seed):
    """Multinomial resampling counts (n_boot, n): the same trial indices are reused for
    every SNR and every configuration (paired bootstrap, matching common random numbers)."""
    g = np.random.default_rng(seed)
    return np.stack([np.bincount(g.integers(0, n, n), minlength=n) for _ in range(n_boot)]).astype(np.float32)


def thresholds(snr, err, cr, ref=None, counts=None):
    """MSE criterion (MSE > 2 CRLB) and gross-error criterion (P(|e - ref| > 0.5) > 1 %),
    point estimates and bootstrap samples.

    err: (n_snr, n) errors theta_hat - tau1;  cr: (n_snr,) single-signal CRLB;
    ref: (n,) or None, the noise-free estimate's error (gross errors are counted
    relative to it, i.e. relative to the possibly biased noise-free peak).
    Returns (point (2,), boot (n_boot, 2) or None)."""
    ref = 0.0 if ref is None else ref
    sq = (err ** 2).astype(np.float32)
    gr = (np.abs(err - ref) > 0.5).astype(np.float32)
    n = err.shape[1]
    pt = np.array([crossing(snr, sq.mean(1) / cr, 2.0), crossing(snr, gr.mean(1), 0.01)])
    if counts is None:
        return pt, None
    mse_b = counts @ sq.T / n                      # (n_boot, n_snr)
    gr_b = counts @ gr.T / n
    boot = np.array([[crossing(snr, m / cr, 2.0), crossing(snr, q, 0.01)] for m, q in zip(mse_b, gr_b)])
    return pt, boot


def ci(b):
    return np.nanpercentile(b, [2.5, 97.5])
