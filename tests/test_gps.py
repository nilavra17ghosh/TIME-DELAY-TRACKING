"""Fast tests of sdet/gps.py (real GPS L1 C/A processing) against independent facts.

Run from the repository root:   python -m pytest -q tests/test_gps.py      (a few seconds)
No recording is needed: everything runs on synthetic C/A signals.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdet import gps  # noqa: E402

FS = 4e6

# IS-GPS-200 Table 3-Ia, "First 10 chips C/A (octal)", PRN 1..32
OCTAL = ["1440", "1620", "1710", "1744", "1133", "1455", "1131", "1454", "1626", "1504", "1642", "1750",
         "1764", "1772", "1775", "1776", "1156", "1467", "1633", "1715", "1746", "1763", "1063", "1706",
         "1743", "1761", "1770", "1774", "1127", "1453", "1625", "1712"]


def test_ca_first_chips_match_is_gps_200():
    assert [gps.first10_octal(p) for p in range(1, 33)] == OCTAL


def test_ca_code_is_a_gold_code():
    # balanced (512 ones), and periodic autocorrelation / cross-correlation take only
    # the three Gold values {-1, -65, 63} (n = 10)
    a, b = gps.ca_code(1), gps.ca_code(2)
    assert int(gps.ca_code_bits(1).astype(int).sum()) == 512
    acf = np.round(np.fft.ifft(np.fft.fft(a) * np.conj(np.fft.fft(a))).real).astype(int)
    xcf = np.round(np.fft.ifft(np.fft.fft(a) * np.conj(np.fft.fft(b))).real).astype(int)
    assert acf[0] == 1023
    assert set(acf[1:]) <= {-1, -65, 63}
    assert set(xcf) <= {-1, -65, 63}


def test_template_matches_rect_code_and_beta2():
    tm = gps.CodeTemplate(7, FS)
    s = tm.samples(0.0)
    rect = gps.sampled_code(7, FS, tm.n) * 1.0
    # sampled at chip-time u_n = n*1023/N, the band-limited code follows the rect code closely
    assert np.corrcoef(s, rect)[0, 1] > 0.95
    # beta^2 from the spectrum equals sum s'^2 / sum s^2 by finite differences of the delay
    h = 1e-4
    ds = (tm.samples(-h) - tm.samples(h)) / (2 * h)
    assert abs(np.sum(ds ** 2) / np.sum(s ** 2) / tm.beta2 - 1) < 1e-4
    # a delay of one sample period (1023/N chips) shifts the samples by exactly one
    assert np.allclose(tm.samples(1023 / tm.n), np.roll(s, 1), atol=1e-9)
    assert abs(tm.rho(0.0)[0] - 1) < 1e-12 and abs(tm.rho(1.5)[0]) < 0.05


def test_acquisition_finds_synthetic_satellite():
    rng = np.random.default_rng(0)
    n = int(FS * 4e-3)
    t = np.arange(n) / FS
    tau, fd = 300.4, 1750.0
    sig = gps.sampled_code(5, FS, n, code_phase=-tau) * np.exp(2j * np.pi * fd * t)
    x = 0.1 * sig + (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)   # C/N0 ~ 46 dB-Hz
    a = gps.acquire(x, FS, 5, np.arange(-5000, 5001, 250), n_ms=4)
    assert a["doppler"] == fd
    assert abs((a["code_phase"] - tau + 511.5) % 1023 - 511.5) < 0.3
    assert a["peak_ratio"] > 2


def test_mle_efficient_and_moment_en0_calibrated():
    rng = np.random.default_rng(1)
    tm = gps.CodeTemplate(3, FS)
    en0 = 10 ** 2.5                       # 25 dB, far above threshold
    th = rng.uniform(-0.5, 0.5, 400)
    Y = gps.add_noise(gps.synth_spectra(tm, th, 2.0), tm, 4.0 * tm.energy / (2 * en0), rng)
    est = gps.mle_window(Y, tm, th + rng.uniform(-2, 2, th.size))
    assert abs(np.mean((est - th) ** 2) / tm.crlb(en0) - 1) < 0.25
    c = gps.corr_at(Y, tm, th)
    e_hat, aes, _ = gps.moment_en0(c)
    assert abs(10 * np.log10(e_hat / en0)) < 0.3
    assert abs(aes / (2.0 * tm.energy) - 1) < 0.01


def test_zzb_limits():
    tm = gps.CodeTemplate(3, FS)
    ta = 4.0
    h = np.concatenate([np.linspace(0, 0.2, 4001), np.linspace(0.2, ta, 3801)[1:]])
    z = gps.zzb_from_rho(h, tm.rho(h), np.array([1e-4, 1e4]), ta)
    assert abs(z[0] / (ta ** 2 / 12) - 1) < 0.01            # no information -> prior variance
    assert abs(z[1] / tm.crlb(1e4) - 1) < 0.02              # high SNR -> CRLB


def test_dll_follows_drift_and_matches_linear_theory():
    rng = np.random.default_rng(2)
    tm = gps.CodeTemplate(9, FS)
    m = 1500
    ref = 0.3 + 0.002 * np.arange(m)                          # drifting code phase (rate-aided)
    Y = gps.synth_spectra(tm, ref, 1.0)
    en0, k = 10 ** 1.5, 2 / 21
    s2 = tm.energy / (2 * en0)
    err = gps.dll_run(Y, tm, ref, 1.0, s2, k, 16, rng, theta0=ref[0] + 0.4)
    assert np.all(np.abs(err[-1]) < 0.3)
    kel = gps.el_gain(tm)
    var_d = 2 * s2 * tm.energy * (1 - tm.rho(0.5)[0]) / kel ** 2
    theory = k / (2 - k) * var_d
    assert abs(np.mean(err[300:] ** 2) / theory - 1) < 0.2


def test_bits_and_reader(tmp_path):
    rng = np.random.default_rng(3)
    bits = np.repeat(rng.choice([-1.0, 1.0], 30), 20)[7:507]
    i = 5.0 * bits + rng.standard_normal(bits.size)
    s, off, share = gps.bit_signs(i)
    assert off == 13 and share > 0.99
    assert np.all(s == bits) or np.all(s == -bits)
    raw = np.array([1, -2, 300, -32768], dtype="<i2")
    p = tmp_path / "x.ci16"
    raw.tofile(p)
    x = gps.read_ci16(p)
    assert np.allclose(x * 32768, [1 - 2j, 300 - 32768j])
