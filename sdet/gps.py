import numpy as np
from scipy.special import erfc

CHIP_RATE = 1.023e6
CODE_LEN = 1023
F_L1 = 1575.42e6

G2_TAPS = {
    1: (2, 6), 2: (3, 7), 3: (4, 8), 4: (5, 9), 5: (1, 9), 6: (2, 10), 7: (1, 8), 8: (2, 9),
    9: (3, 10), 10: (2, 3), 11: (3, 4), 12: (5, 6), 13: (6, 7), 14: (7, 8), 15: (8, 9),
    16: (9, 10), 17: (1, 4), 18: (2, 5), 19: (3, 6), 20: (4, 7), 21: (5, 8), 22: (6, 9),
    23: (1, 3), 24: (4, 6), 25: (5, 7), 26: (6, 8), 27: (7, 9), 28: (8, 10), 29: (1, 6),
    30: (2, 7), 31: (3, 8), 32: (4, 9),
}


def ca_code_bits(prn):
    t1, t2 = G2_TAPS[prn]
    g1 = [1] * 10
    g2 = [1] * 10
    out = np.empty(CODE_LEN, dtype=np.int8)
    for i in range(CODE_LEN):
        out[i] = g1[9] ^ g2[t1 - 1] ^ g2[t2 - 1]
        f1 = g1[2] ^ g1[9]
        f2 = g2[1] ^ g2[2] ^ g2[5] ^ g2[7] ^ g2[8] ^ g2[9]
        g1 = [f1] + g1[:9]
        g2 = [f2] + g2[:9]
    return out


def ca_code(prn):
    return 1.0 - 2.0 * ca_code_bits(prn).astype(float)


def first10_octal(prn):
    return format(int("".join(map(str, ca_code_bits(prn)[:10])), 2), "o")


def sampled_code(prn, fs, n, code_phase=0.0, rate=CHIP_RATE):
    chips = ca_code(prn)
    idx = np.floor(np.arange(n) * (rate / fs) + code_phase).astype(np.int64) % CODE_LEN
    return chips[idx]


def read_ci16(path, start=0, count=None):
    n = -1 if count is None else 2 * int(count)
    raw = np.fromfile(path, dtype="<i2", count=n, offset=4 * int(start))
    return (raw[0::2].astype(np.float32) + 1j * raw[1::2].astype(np.float32)) / 32768.0


def acquire(x, fs, prn, dopplers, n_ms=10, rate=CHIP_RATE, psd=None):
    n = int(round(fs * 1e-3))
    t = np.arange(n) / fs
    c_f = np.conj(np.fft.fft(sampled_code(prn, fs, n, rate=rate)))
    blocks = x[: n * n_ms].reshape(n_ms, n)
    if psd is not None:
        blocks = np.fft.ifft(np.fft.fft(blocks, axis=1) / np.sqrt(psd)[None, :], axis=1)
    surf = np.zeros((len(dopplers), n))
    for i, fd in enumerate(dopplers):
        y = blocks * np.exp(-2j * np.pi * fd * t)[None, :]
        surf[i] = np.sum(np.abs(np.fft.ifft(np.fft.fft(y, axis=1) * c_f, axis=1)) ** 2, axis=0)
    i, k = np.unravel_index(np.argmax(surf), surf.shape)
    row = surf[i].copy()
    excl = int(np.ceil(1.5 * fs / rate))
    for d in range(-excl, excl + 1):
        row[(k + d) % n] = 0.0
    tau = (k * rate / fs) % CODE_LEN
    return dict(metric=surf[i, k] / np.mean(surf), doppler=float(dopplers[i]), code_phase=float(tau),
                peak_ratio=float(surf[i, k] / row.max()), grid=surf, sample=int(k))


def acq_threshold(n_cells, n_ms, pfa):
    from scipy.stats import gamma
    return float(gamma.isf(-np.expm1(np.log1p(-pfa) / n_cells), a=n_ms, scale=1.0 / n_ms))


def refine_doppler(x, fs, prn, fd, tau, n_ms=100, rate=CHIP_RATE):
    n = int(round(fs * 1e-3))
    t = np.arange(n * n_ms) / fs
    rep = sampled_code(prn, fs, n * n_ms, code_phase=-tau, rate=rate * (1 + fd / F_L1))
    p = np.sum((x[: n * n_ms] * rep * np.exp(-2j * np.pi * fd * t)).reshape(n_ms, n), axis=1)
    nfft = 1 << 16
    spec = np.abs(np.fft.fft(p ** 2, nfft))
    f = np.fft.fftfreq(nfft, 1e-3)
    return fd + 0.5 * f[np.argmax(spec)]


def track(path, fs, prn, fd0, tau0, n_ms, start=0, pll_bw=15.0, fll_bw=5.0, dll_k=0.02,
          spacing=0.5, chunk_ms=1000, rate=CHIP_RATE):
    n = int(round(fs * 1e-3))
    T = n / fs
    chips = ca_code(prn)
    nn = np.arange(n)
    w_p, w_f = pll_bw / 0.53, fll_bw / 0.25
    acc = 0.0
    f, phi, p = fd0, 0.0, -tau0
    out = {k: np.empty(n_ms, complex) for k in ("P", "E", "L")}
    out.update({k: np.empty(n_ms) for k in ("f", "phi", "tau")})
    prev = None
    m = 0
    while m < n_ms:
        nb = min(chunk_ms, n_ms - m)
        x = read_ci16(path, start + m * n, nb * n).reshape(nb, n)
        for b in range(nb):
            r = rate * (1.0 + f / F_L1)
            base = p + nn * (r / fs)
            y = x[b] * np.exp(-1j * (phi + 2 * np.pi * f * nn / fs))
            e = y @ chips[np.floor(base + spacing / 2).astype(np.int64) % CODE_LEN]
            pr = y @ chips[np.floor(base).astype(np.int64) % CODE_LEN]
            l_ = y @ chips[np.floor(base - spacing / 2).astype(np.int64) % CODE_LEN]
            out["P"][m], out["E"][m], out["L"][m] = pr, e, l_
            out["f"][m], out["phi"][m], out["tau"][m] = f, phi, CODE_LEN * m - p
            e_p = np.arctan(pr.imag / pr.real) if pr.real != 0 else 0.0
            e_f = 0.0
            if prev is not None:
                d = np.arctan2(prev.real * pr.imag - prev.imag * pr.real,
                               prev.real * pr.real + prev.imag * pr.imag)
                d = d - np.pi if d > np.pi / 2 else (d + np.pi if d < -np.pi / 2 else d)
                e_f = d / T
            prev = pr
            acc += T * (w_p ** 2 * e_p + w_f * e_f)
            phi = (phi + 2 * np.pi * f * T) % (2 * np.pi)
            f = fd0 + (acc + 1.414 * w_p * e_p) / (2 * np.pi)
            ae, al = abs(e), abs(l_)
            eps = -(1.0 - spacing / 2) * (ae - al) / (ae + al)
            p = p + n * r / fs - dll_k * eps
            m += 1
    return out


def bit_signs(prompt_i, period=20):
    s = np.sign(prompt_i)
    ch = np.nonzero(s[1:] != s[:-1])[0] + 1
    hist = np.bincount(ch % period, minlength=period)
    off = int(np.argmax(hist))
    signs = np.empty(prompt_i.size)
    edges = np.concatenate([[0], np.arange(off, prompt_i.size, period), [prompt_i.size]])
    edges = np.unique(edges)
    for a, b in zip(edges[:-1], edges[1:]):
        signs[a:b] = 1.0 if prompt_i[a:b].sum() >= 0 else -1.0
    return signs, off, hist[off] / max(ch.size, 1)


class CodeTemplate:
    def __init__(self, prn, fs, drop_dc=True):
        self.n = int(round(fs * 1e-3))
        self.k = np.fft.fftfreq(self.n, 1.0 / self.n)
        a_f = np.fft.fft(ca_code(prn))
        x = self.k / CODE_LEN
        self.S = (self.n / CODE_LEN) * a_f[self.k.astype(int) % CODE_LEN] * np.sinc(x) * np.exp(-1j * np.pi * x)
        if drop_dc:
            self.S[self.k == 0] = 0.0
        self.p = np.abs(self.S) ** 2
        self.energy = float(self.p.sum() / self.n)
        self.w = 2 * np.pi * self.k / CODE_LEN
        self.beta2 = float(np.sum(self.w ** 2 * self.p) / self.p.sum())

    def samples(self, theta=0.0):
        return np.fft.ifft(self.S * np.exp(-1j * self.w * theta)).real

    def rho(self, h):
        h = np.atleast_1d(np.asarray(h, float))
        return np.cos(np.outer(h, self.w)) @ self.p / self.p.sum()

    def crlb(self, en0):
        return 1.0 / (2.0 * np.asarray(en0, float) * self.beta2)


def qfunc(x):
    return 0.5 * erfc(np.asarray(x) / np.sqrt(2.0))


def zzb_from_rho(h, rho, en0, ta):
    en0 = np.atleast_1d(np.asarray(en0, float))
    f = (1.0 - h / ta)[None, :] * qfunc(np.sqrt(en0[:, None] * np.clip(1.0 - rho, 0, None)[None, :]))
    f = np.maximum.accumulate(f[:, ::-1], axis=1)[:, ::-1]
    return np.trapezoid(h[None, :] * f, h, axis=1)


def noise_psd(path, fs, start, n_ms, smooth=9):
    n = int(round(fs * 1e-3))
    x = read_ci16(path, start, n * n_ms).reshape(n_ms, n)
    p = np.mean(np.abs(np.fft.fft(x - x.mean(), axis=1)) ** 2, axis=0)
    h = smooth // 2
    if h:
        p = np.convolve(np.concatenate([p[-h:], p, p[:h]]), np.ones(smooth) / smooth, mode="valid")
    return p / p.mean()


def epoch_spectra(path, fs, trk, tmpl, psd, epochs, whiten=True):
    n = tmpl.n
    tau = trk["tau"]
    epochs = np.asarray(epochs)
    shift = np.round(tau[epochs] * fs / CHIP_RATE).astype(np.int64)
    s0_all = epochs * n + shift
    b = int(round(np.median(trk["f"][epochs]) / 1e3))
    wgt = (1.0 / np.sqrt(np.roll(psd, -b)) if whiten else np.ones(n)) * np.conj(tmpl.S)
    wgt = wgt.astype(np.complex64)[None, :]
    Y = np.empty((epochs.size, n), np.complex64)
    for a in range(0, epochs.size, 500):
        s0 = s0_all[a:a + 500]
        lo, hi = int(s0.min()), int(s0.max()) + n
        x = read_ci16(path, lo, hi - lo)
        absn = s0[:, None] + np.arange(n)[None, :]
        q = np.clip(absn // n, 0, tau.size - 1)
        ph = trk["phi"][q] + 2 * np.pi * trk["f"][q] * (absn - q * n) / fs
        y = x[absn - lo] * np.exp(-1j * ph).astype(np.complex64)
        Y[a:a + 500] = np.fft.fft(y, axis=1) * wgt
    return Y, tau[epochs] - shift * CHIP_RATE / fs


def corr_at(Y, tmpl, theta):
    th = np.broadcast_to(np.asarray(theta, float), (Y.shape[0],))
    return np.sum(Y * np.exp(1j * np.outer(th, tmpl.w)).astype(np.complex64), axis=1).real / tmpl.n


def moment_en0(c):
    c = np.asarray(c, float)
    v = np.var(np.diff(c)) / 2.0
    m = np.mean(c)
    return m ** 2 / (2 * v), m, v


def add_noise(Y, tmpl, sigma2, rng):
    if sigma2 <= 0:
        return Y
    sd = np.float32(np.sqrt(sigma2 * tmpl.n))
    w = rng.standard_normal(Y.shape, dtype=np.float32) + 1j * rng.standard_normal(Y.shape, dtype=np.float32)
    return Y + (w * sd) * np.conj(tmpl.S).astype(np.complex64)[None, :]


def synth_spectra(tmpl, theta, amp=1.0):
    theta = np.atleast_1d(np.asarray(theta, float))
    return (amp * tmpl.p[None, :] * np.exp(-1j * np.outer(theta, tmpl.w))).astype(np.complex64)


def coherent_sum(Y, tmpl, theta_ref, T):
    nb = Y.shape[0] // T
    m0 = np.arange(nb) * T
    out = np.zeros((nb, Y.shape[1]), np.complex64)
    for j in range(T):
        d = theta_ref[m0 + j] - theta_ref[m0]
        out += Y[m0 + j] * np.exp(1j * np.outer(d, tmpl.w)).astype(np.complex64)
    return out, theta_ref[m0]


def mle_window(Y, tmpl, centers, ta=4.0, step=1 / 64, chunk=500):
    centers = np.asarray(centers, float)
    g = np.arange(-ta / 2, ta / 2 + step / 2, step)
    eg = np.exp(1j * np.outer(tmpl.w, g)).astype(np.complex64)
    out = np.empty(Y.shape[0])
    for a in range(0, Y.shape[0], chunk):
        c = centers[a:a + chunk]
        j = ((Y[a:a + chunk] * np.exp(1j * np.outer(c, tmpl.w)).astype(np.complex64)) @ eg).real
        i = np.argmax(j, axis=1)
        r = np.arange(j.shape[0])
        inner = (i > 0) & (i < g.size - 1)
        jm, j0, jp = j[r, np.clip(i - 1, 0, None)], j[r, i], j[r, np.clip(i + 1, None, g.size - 1)]
        den = jm - 2 * j0 + jp
        with np.errstate(divide="ignore", invalid="ignore"):
            dl = np.where(inner & (den < 0), 0.5 * (jm - jp) / den, 0.0)
        out[a:a + chunk] = c + g[i] + np.clip(dl, -0.5, 0.5) * step
    return out


def el_gain(tmpl, spacing=0.5, h=1e-4):
    def disc(e):
        return tmpl.energy * (tmpl.rho(e - spacing / 2) - tmpl.rho(e + spacing / 2))[0]
    return float((disc(h) - disc(-h)) / (2 * h))


def dll_run(Y, tmpl, theta_ref, amp, sigma2_add, k_loop, n_trials, rng, spacing=0.5, theta0=None):
    M = Y.shape[0]
    k_el = el_gain(tmpl, spacing) * amp
    r_d = float(tmpl.rho(spacing)[0])
    sd = np.sqrt(max(sigma2_add, 0.0) * tmpl.energy)
    th = np.full(n_trials, theta_ref[0]) if theta0 is None else np.asarray(theta0, float).copy()
    err = np.empty((M, n_trials))
    wE = np.exp(-1j * spacing / 2 * tmpl.w)
    for m in range(M):
        err[m] = th - theta_ref[m]
        base = Y[m][None, :] * np.exp(1j * np.outer(th, tmpl.w))
        e_ = (base @ wE).real / tmpl.n
        l_ = (base @ np.conj(wE)).real / tmpl.n
        if sd > 0:
            z1, z2 = rng.standard_normal((2, n_trials))
            e_ = e_ + sd * z1
            l_ = l_ + sd * (r_d * z1 + np.sqrt(1 - r_d ** 2) * z2)
        if m + 1 < M:
            th = th + (theta_ref[m + 1] - theta_ref[m]) - k_loop * (e_ - l_) / k_el
    return err


def threshold_db(snr_db, ratio, level=2.0):
    snr_db, ratio = np.asarray(snr_db, float), np.asarray(ratio, float)
    o = np.argsort(snr_db)[::-1]
    s, r = snr_db[o], np.log(ratio[o])
    for i in range(1, s.size):
        if r[i] > np.log(level) >= r[i - 1]:
            return float(s[i - 1] + (np.log(level) - r[i - 1]) * (s[i] - s[i - 1]) / (r[i] - r[i - 1]))
    return float("nan")
