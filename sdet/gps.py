"""Real GPS L1 C/A data: the project's BPSK delay estimators on a real recording.

GPS L1 C/A is exactly the project's setting: a known +-1 (BPSK) PRN code of 1023
chips at 1.023 Mchip/s, period 1 ms, whose code phase (= delay, in chips) a
receiver estimates with an early-late DLL. This module provides

    ca_code           C/A code generator (G1/G2 LFSRs, IS-GPS-200 Table 3-Ia)
    read_ci16         reader for interleaved int16 I/Q files (SigMF 'ci16')
    acquire           FFT parallel code-phase search over a Doppler grid
    track             Costas PLL (FLL-assisted) + early-late DLL, 1 ms epochs
    bit_signs         navigation-bit wipe-off from the tracked prompt (data-aided)
    CodeTemplate      band-limited C/A replica s(t) on the 1 ms / fs sample grid,
                      its derivative, Gabor bandwidth and autocorrelation
    EpochCorrelator   per-epoch cross-spectra Y_m = X_m conj(S) after carrier and
                      bit wipe-off; noise can be added in the frequency domain
    mle_window        batch MLE of the code phase (fine grid + parabola, as in
                      sdet.BatchMLE) restricted to a prior window of width Ta
    dll_run           coherent, rate-aided early-late DLL on the same epochs
    zzb_from_rho      Ziv-Zakai bound for an arbitrary autocorrelation rho(h)

Units: code phase / delay in CHIPS (Tc = 1/1.023 MHz), time in seconds unless
stated. Model of one 1 ms epoch m after carrier and bit wipe-off (real arm):
    r_m[n] = A s(t_n - tau_m) + w[n],   w ~ N(0, sigma^2)
so the project's E/N0 = A^2 sum s^2 / (2 sigma^2) applies per epoch, with
E/N0 = (C/N0) * T for coherent integration time T.

Untrusted input: recordings are read only with numpy.fromfile as raw int16.
"""
import numpy as np
from scipy.special import erfc

CHIP_RATE = 1.023e6          # chips / s
CODE_LEN = 1023              # chips per period (1 ms)
F_L1 = 1575.42e6             # carrier (Hz)

# IS-GPS-200, Table 3-Ia: G2 output taps (code phase selection) for PRN 1..32
G2_TAPS = {
    1: (2, 6), 2: (3, 7), 3: (4, 8), 4: (5, 9), 5: (1, 9), 6: (2, 10), 7: (1, 8), 8: (2, 9),
    9: (3, 10), 10: (2, 3), 11: (3, 4), 12: (5, 6), 13: (6, 7), 14: (7, 8), 15: (8, 9),
    16: (9, 10), 17: (1, 4), 18: (2, 5), 19: (3, 6), 20: (4, 7), 21: (5, 8), 22: (6, 9),
    23: (1, 3), 24: (4, 6), 25: (5, 7), 26: (6, 8), 27: (7, 9), 28: (8, 10), 29: (1, 6),
    30: (2, 7), 31: (3, 8), 32: (4, 9),
}


# ----------------------------------------------------------------------------
# C/A code
# ----------------------------------------------------------------------------
def ca_code_bits(prn):
    """C/A code of satellite `prn` as 0/1 bits (1023,), first chip first.

    G1 = 1 + x^3 + x^10, G2 = 1 + x^2 + x^3 + x^6 + x^8 + x^9 + x^10, both
    initialised to all ones; chip = G1[10] xor G2[t1] xor G2[t2] (IS-GPS-200).
    """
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
    """C/A code as BPSK chips: bit 0 -> +1, bit 1 -> -1."""
    return 1.0 - 2.0 * ca_code_bits(prn).astype(float)


def first10_octal(prn):
    """First 10 chips as the octal number IS-GPS-200 tabulates (e.g. PRN 1 -> '1440')."""
    return format(int("".join(map(str, ca_code_bits(prn)[:10])), 2), "o")


def sampled_code(prn, fs, n, code_phase=0.0, rate=CHIP_RATE):
    """Rectangular-chip code sampled at fs: c(t_n + code_phase/rate), nearest chip."""
    chips = ca_code(prn)
    idx = np.floor(np.arange(n) * (rate / fs) + code_phase).astype(np.int64) % CODE_LEN
    return chips[idx]


# ----------------------------------------------------------------------------
# File I/O (raw binary only)
# ----------------------------------------------------------------------------
def read_ci16(path, start=0, count=None):
    """Complex samples from an interleaved little-endian int16 I/Q file.

    start / count in complex samples. Returns complex64 (scaled by 1/32768).
    """
    n = -1 if count is None else 2 * int(count)
    raw = np.fromfile(path, dtype="<i2", count=n, offset=4 * int(start))
    return (raw[0::2].astype(np.float32) + 1j * raw[1::2].astype(np.float32)) / 32768.0


# ----------------------------------------------------------------------------
# Acquisition
# ----------------------------------------------------------------------------
def acquire(x, fs, prn, dopplers, n_ms=10, rate=CHIP_RATE, psd=None):
    """Parallel code-phase search (FFT) over a Doppler grid, non-coherent over n_ms.

    Detection statistic per cell (tau, f): sum over n_ms epochs of |correlation|^2,
    divided by its mean over all cells. Under H0 (noise only, white) every cell is
    Gamma(n_ms, 1/n_ms) distributed (see acq_threshold). With `psd` (noise PSD
    shape on the 1 kHz grid, from noise_psd) each 1 ms block is whitened first,
    which notches narrow-band interference.

    Returns dict(metric, doppler, code_phase (chips), peak_ratio, grid) where
    `grid` is the (Doppler, sample) power surface, code_phase is the code phase at
    sample 0 (received code = c(t - tau) -> tau), and peak_ratio = peak / (second
    highest peak outside +-1.5 chips of the first).
    """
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
    tau = (k * rate / fs) % CODE_LEN      # x[n] ~ c(t_n - tau): correlation peak at lag k
    return dict(metric=surf[i, k] / np.mean(surf), doppler=float(dopplers[i]), code_phase=float(tau),
                peak_ratio=float(surf[i, k] / row.max()), grid=surf, sample=int(k))


def acq_threshold(n_cells, n_ms, pfa):
    """Threshold on the normalised statistic for overall false-alarm probability pfa
    over n_cells cells (treated as independent): per-cell P_fa = 1 - (1 - pfa)^(1/n_cells),
    H0 distribution Gamma(n_ms, scale 1/n_ms)."""
    from scipy.stats import gamma
    return float(gamma.isf(-np.expm1(np.log1p(-pfa) / n_cells), a=n_ms, scale=1.0 / n_ms))


# ----------------------------------------------------------------------------
# Classical tracking (high-SNR reference engine)
# ----------------------------------------------------------------------------
def refine_doppler(x, fs, prn, fd, tau, n_ms=100, rate=CHIP_RATE):
    """Refine an acquisition Doppler: FFT of the squared 1 ms prompts (squaring removes bits)."""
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
    """Costas PLL (2nd order, 1st-order FLL assist) + carrier-aided early-late DLL.

    One update per 1 ms epoch (epoch m = samples start + [m N, (m+1) N), N = fs * 1 ms).
    Replica at sample n of epoch m: code index p_m + n R_m / fs (rectangular chips),
    carrier phase phi_m + 2 pi f_m n / fs, with code rate aided by the carrier,
    R_m = rate (1 + f_m / F_L1). Received x[n] ~ c(t_n rate - tau), so tau_m = -p_m.

    Returns dict of per-epoch arrays: P, E, L (complex correlators), f (Hz), phi
    (rad, at the epoch's first sample), tau (chips, unwrapped, at the epoch's first
    sample). Normalised non-coherent DLL discriminator (|E|-|L|)/(|E|+|L|).
    """
    n = int(round(fs * 1e-3))
    T = n / fs
    chips = ca_code(prn)
    nn = np.arange(n)
    w_p, w_f = pll_bw / 0.53, fll_bw / 0.25
    acc = 0.0                      # loop-filter integrator (rad/s)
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
            # carrier loop
            e_p = np.arctan(pr.imag / pr.real) if pr.real != 0 else 0.0
            e_f = 0.0
            if prev is not None:
                d = np.arctan2(prev.real * pr.imag - prev.imag * pr.real,
                               prev.real * pr.real + prev.imag * pr.imag)
                d = d - np.pi if d > np.pi / 2 else (d + np.pi if d < -np.pi / 2 else d)
                e_f = d / T                                   # rad/s
            prev = pr
            acc += T * (w_p ** 2 * e_p + w_f * e_f)
            phi = (phi + 2 * np.pi * f * T) % (2 * np.pi)
            f = fd0 + (acc + 1.414 * w_p * e_p) / (2 * np.pi)
            # code loop (carrier aided)
            ae, al = abs(e), abs(l_)
            eps = -(1.0 - spacing / 2) * (ae - al) / (ae + al)   # replica lead (chips)
            p = p + n * r / fs - dll_k * eps
            m += 1
    return out


def bit_signs(prompt_i, period=20):
    """Data-aided nav-bit wipe-off from the in-phase prompt (1 ms epochs).

    The bit edge phase (epoch index mod 20) is the one with most sign changes;
    each 20-epoch bit is the sign of the summed prompt over it (Costas sign
    ambiguity is irrelevant: it is absorbed in the carrier phase).
    Returns (signs per epoch, edge offset, share of sign changes at that offset).
    """
    s = np.sign(prompt_i)
    ch = np.nonzero(s[1:] != s[:-1])[0] + 1                    # change at epoch index
    hist = np.bincount(ch % period, minlength=period)
    off = int(np.argmax(hist))
    signs = np.empty(prompt_i.size)
    edges = np.concatenate([[0], np.arange(off, prompt_i.size, period), [prompt_i.size]])
    edges = np.unique(edges)
    for a, b in zip(edges[:-1], edges[1:]):
        signs[a:b] = 1.0 if prompt_i[a:b].sum() >= 0 else -1.0
    return signs, off, hist[off] / max(ch.size, 1)


# ----------------------------------------------------------------------------
# Band-limited code template, bounds
# ----------------------------------------------------------------------------
class CodeTemplate:
    """Periodic C/A replica s(t) band-limited to the sampled band |f| < fs/2.

    With u in chips, the rectangular-chip code has Fourier-series coefficients
        c_k = (1/1023) A_k sinc(k/1023) exp(-j pi k/1023),  A_k = sum_i a_i exp(-j 2 pi k i/1023),
    at f_k = k kHz. Keeping |k| < N/2 (N = fs * 1 ms samples per period) gives the
    signal an ideal anti-alias filter passes; S_k = N c_k is its N-point DFT, so
    s[n] = ifft(S)[n] is real, and a delay theta (chips) multiplies S_k by
    exp(-j 2 pi k theta / 1023) exactly, for any fractional theta.
    The DC bin is dropped (the receiver's DC offset sits there).

    Everything refers to this sampled waveform, as in sdet.bounds:
        energy  Es = sum s[n]^2 = (1/N) sum |S_k|^2
        beta2   = sum (2 pi k/1023)^2 |S_k|^2 / sum |S_k|^2      (1/chip^2)
        rho(h)  = sum |S_k|^2 cos(2 pi k h/1023) / sum |S_k|^2
    """

    def __init__(self, prn, fs, drop_dc=True):
        self.n = int(round(fs * 1e-3))
        self.k = np.fft.fftfreq(self.n, 1.0 / self.n)              # integer bin index
        a_f = np.fft.fft(ca_code(prn))
        x = self.k / CODE_LEN
        self.S = (self.n / CODE_LEN) * a_f[self.k.astype(int) % CODE_LEN] * np.sinc(x) * np.exp(-1j * np.pi * x)
        if drop_dc:
            self.S[self.k == 0] = 0.0
        self.p = np.abs(self.S) ** 2
        self.energy = float(self.p.sum() / self.n)
        self.w = 2 * np.pi * self.k / CODE_LEN                      # rad / chip
        self.beta2 = float(np.sum(self.w ** 2 * self.p) / self.p.sum())

    def samples(self, theta=0.0):
        """s(t_n - theta), n = 0..N-1 (real)."""
        return np.fft.ifft(self.S * np.exp(-1j * self.w * theta)).real

    def rho(self, h):
        h = np.atleast_1d(np.asarray(h, float))
        return np.cos(np.outer(h, self.w)) @ self.p / self.p.sum()

    def crlb(self, en0):
        """CRLB on the code phase (chips^2): 1 / (2 (E/N0) beta^2)."""
        return 1.0 / (2.0 * np.asarray(en0, float) * self.beta2)


def qfunc(x):
    return 0.5 * erfc(np.asarray(x) / np.sqrt(2.0))


def zzb_from_rho(h, rho, en0, ta):
    """Ziv-Zakai bound with valley filling for tau ~ U[0, Ta] (as sdet.bounds.zzb),
        MSE >= int_0^Ta h V{(1 - h/Ta) Q(sqrt((E/N0)(1 - rho(h))))} dh,
    for an arbitrary autocorrelation rho sampled on the grid h (0 .. Ta)."""
    en0 = np.atleast_1d(np.asarray(en0, float))
    f = (1.0 - h / ta)[None, :] * qfunc(np.sqrt(en0[:, None] * np.clip(1.0 - rho, 0, None)[None, :]))
    f = np.maximum.accumulate(f[:, ::-1], axis=1)[:, ::-1]
    return np.trapezoid(h[None, :] * f, h, axis=1)


# ----------------------------------------------------------------------------
# Epoch spectra on the real recording
# ----------------------------------------------------------------------------
def noise_psd(path, fs, start, n_ms, smooth=9):
    """Receiver noise PSD shape on the 1 kHz bin grid (mean |FFT|^2 of 1 ms blocks,
    circular moving average over `smooth` bins), normalised to mean 1. GPS signals
    are ~20 dB below the noise in 4 MHz, so this is the front end's |H(f)|^2."""
    n = int(round(fs * 1e-3))
    x = read_ci16(path, start, n * n_ms).reshape(n_ms, n)
    p = np.mean(np.abs(np.fft.fft(x - x.mean(), axis=1)) ** 2, axis=0)
    h = smooth // 2
    if h:
        p = np.convolve(np.concatenate([p[-h:], p, p[:h]]), np.ones(smooth) / smooth, mode="valid")
    return p / p.mean()


def epoch_spectra(path, fs, trk, tmpl, psd, epochs, whiten=True):
    """Whitened, carrier-wiped cross-spectra Y_m = X_m conj(S) of code-aligned epochs.

    Epoch m starts at sample  m N + round(tau_m fs / rate), i.e. at a received
    code-period boundary (to half a sample), so it holds exactly one code period
    and hence one navigation bit. The carrier is removed with the tracking NCO
    (phase/frequency of the tracking epoch containing each sample). With
    whiten=True every bin is divided by sqrt(psd) shifted by the carrier
    frequency, so the noise becomes white (the MLE for coloured noise).
    Returns (Y (M, N) complex64, theta_off): theta_off is the tracked code phase
    relative to each epoch's first sample (chips, |theta_off| <= 0.13).
    """
    n = tmpl.n
    tau = trk["tau"]
    epochs = np.asarray(epochs)
    shift = np.round(tau[epochs] * fs / CHIP_RATE).astype(np.int64)
    s0_all = epochs * n + shift
    b = int(round(np.median(trk["f"][epochs]) / 1e3))          # carrier shift in 1 kHz bins
    wgt = (1.0 / np.sqrt(np.roll(psd, -b)) if whiten else np.ones(n)) * np.conj(tmpl.S)
    wgt = wgt.astype(np.complex64)[None, :]
    Y = np.empty((epochs.size, n), np.complex64)
    for a in range(0, epochs.size, 500):                         # chunked: bounds memory
        s0 = s0_all[a:a + 500]
        lo, hi = int(s0.min()), int(s0.max()) + n
        x = read_ci16(path, lo, hi - lo)
        absn = s0[:, None] + np.arange(n)[None, :]
        q = np.clip(absn // n, 0, tau.size - 1)                 # tracking epoch of each sample
        ph = trk["phi"][q] + 2 * np.pi * trk["f"][q] * (absn - q * n) / fs
        y = x[absn - lo] * np.exp(-1j * ph).astype(np.complex64)
        Y[a:a + 500] = np.fft.fft(y, axis=1) * wgt
    return Y, tau[epochs] - shift * CHIP_RATE / fs


def corr_at(Y, tmpl, theta):
    """Real-arm correlation c_m(theta_m) = sum_n Re(x_m[n]) s(t_n - theta_m), one theta per row."""
    th = np.broadcast_to(np.asarray(theta, float), (Y.shape[0],))
    return np.sum(Y * np.exp(1j * np.outer(th, tmpl.w)).astype(np.complex64), axis=1).real / tmpl.n


def moment_en0(c):
    """E/N0 from peak correlations c_m = A Es + noise (moment method):
    E/N0 = A^2 Es / (2 sigma^2) = mean(c)^2 / var(c_m - c_{m-1}); differencing
    removes slow amplitude changes. Returns (E/N0, A Es, sigma^2 Es)."""
    c = np.asarray(c, float)
    v = np.var(np.diff(c)) / 2.0
    m = np.mean(c)
    return m ** 2 / (2 * v), m, v


def add_noise(Y, tmpl, sigma2, rng):
    """Add white Gaussian noise of variance sigma2 per real component (time domain,
    whitened frame) to the epochs behind Y: Y + W conj(S), W ~ CN(0, 2 N sigma2)."""
    if sigma2 <= 0:
        return Y
    sd = np.float32(np.sqrt(sigma2 * tmpl.n))
    w = rng.standard_normal(Y.shape, dtype=np.float32) + 1j * rng.standard_normal(Y.shape, dtype=np.float32)
    return Y + (w * sd) * np.conj(tmpl.S).astype(np.complex64)[None, :]


def synth_spectra(tmpl, theta, amp=1.0):
    """Noise-free cross-spectra of amp * s(t - theta): amp |S|^2 exp(-j w theta)."""
    theta = np.atleast_1d(np.asarray(theta, float))
    return (amp * tmpl.p[None, :] * np.exp(-1j * np.outer(theta, tmpl.w))).astype(np.complex64)


def coherent_sum(Y, tmpl, theta_ref, T):
    """Rate-aided coherent integration over T consecutive epochs.

    Block b sums Y_m exp(+j w (theta_ref[m] - theta_ref[m0])), m = m0 .. m0+T-1,
    which moves every epoch into the frame of the block's first epoch m0 (the
    drift is known from the high-SNR fit, like carrier aiding of a receiver's
    code NCO). Returns (Y_blocks (B, N), theta_ref[m0] per block)."""
    nb = Y.shape[0] // T
    m0 = np.arange(nb) * T
    out = np.zeros((nb, Y.shape[1]), np.complex64)
    for j in range(T):
        d = theta_ref[m0 + j] - theta_ref[m0]
        out += Y[m0 + j] * np.exp(1j * np.outer(d, tmpl.w)).astype(np.complex64)
    return out, theta_ref[m0]


# ----------------------------------------------------------------------------
# Estimators on epoch spectra
# ----------------------------------------------------------------------------
def mle_window(Y, tmpl, centers, ta=4.0, step=1 / 64, chunk=500):
    """Batch MLE of the code phase inside the prior window [c - Ta/2, c + Ta/2].

    J(theta) = c(theta) - ||s_theta||^2 / 2, and ||s_theta||^2 does not depend on
    theta (periodic band-limited template), so the MLE maximises the correlation.
    As in sdet.BatchMLE: evaluate on a grid of step `step` over the window, then
    refine with a parabola through the best grid point and its two neighbours."""
    centers = np.asarray(centers, float)
    g = np.arange(-ta / 2, ta / 2 + step / 2, step)
    eg = np.exp(1j * np.outer(tmpl.w, g)).astype(np.complex64)          # (N, G)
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
    """Noise-free slope (per unit amplitude) of the coherent E-L discriminator
    c(theta - d/2) - c(theta + d/2) with respect to eps = theta - tau."""
    def disc(e):
        return tmpl.energy * (tmpl.rho(e - spacing / 2) - tmpl.rho(e + spacing / 2))[0]
    return float((disc(h) - disc(-h)) / (2 * h))


def dll_run(Y, tmpl, theta_ref, amp, sigma2_add, k_loop, n_trials, rng, spacing=0.5, theta0=None):
    """Coherent, rate-aided early-late DLL, one update per epoch of Y:

        D_m = [c_m(theta - d/2) - c_m(theta + d/2)] / (A k)        (~ theta - tau)
        theta_{m+1} = theta_m + (theta_ref[m+1] - theta_ref[m]) - K D_m

    (rate aiding with the reference drift; amplitude A known, as in sdet's
    coherent DLL). Extra white noise of variance sigma2_add per real component is
    added to the early and late correlators directly: their noise is jointly
    Gaussian with variance sigma2_add Es and correlation rho(d) - exact, and much
    cheaper than adding noise to every sample. Returns the errors
    theta_m - theta_ref[m], shape (M, n_trials)."""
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
    """Highest SNR at which `ratio` (MSE / CRLB) first exceeds `level`, scanning down
    from high SNR, interpolated in (dB, log ratio) as in notebook 06; NaN if never."""
    snr_db, ratio = np.asarray(snr_db, float), np.asarray(ratio, float)
    o = np.argsort(snr_db)[::-1]
    s, r = snr_db[o], np.log(ratio[o])
    for i in range(1, s.size):
        if r[i] > np.log(level) >= r[i - 1]:
            return float(s[i - 1] + (np.log(level) - r[i - 1]) * (s[i] - s[i - 1]) / (r[i] - r[i - 1]))
    return float("nan")
