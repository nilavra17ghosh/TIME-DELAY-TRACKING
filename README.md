# Threshold effects in time-delay tracking: CRLB vs ZZB for DLL and batch MLE (BPSK)

SDET course project 13. We estimate the delay of a known BPSK signal in white Gaussian noise with a **batch
maximum-likelihood estimator (MLE)** and an **early–late delay-locked loop (DLL)**, compare both with the
**Cramér–Rao lower bound (CRLB)** and the **Ziv–Zakai bound (ZZB)**, and locate the low-SNR **threshold** where the
errors leave the CRLB.

## Notebooks (run in order)

| # | Notebook | Content |
|---|---|---|
| 00 | `00_problem_and_model` | signal and noise model, SNR definition, autocorrelation, notation |
| 01 | `01_batch_mle` | ML estimator derived as a correlator; MSE vs SNR; the wrong-peak mechanism |
| 02 | `02_dll` | early–late discriminator, S-curve, pull-in range, tracking run, steady-state jitter |
| 03 | `03_crlb` | CRLB derivation, verification, pilot dependence, comparison with the MLE |
| 04 | `04_zzb` | ZZB derivation (estimation → binary detection), both limits, numerical evaluation |
| 05 | `05_comparison` | MLE, MMSE, DLL, CRLB, ZZB on one plot; DLL variance theory; DLL failure modes |
| 06 | `06_threshold` | threshold SNR with 95 % confidence intervals, five pilots, DLL vs MLE |
| 07 | `07_prior_width` | effect of the delay uncertainty $T_a$ on the threshold |
| 08 | `08_tracking` | time-varying delay: optimal Bayes tracker, EKF and DLL vs the posterior CRB |
| 09 | `09_loss_of_lock` | mean time to lose lock of the DLL from its S-curve (Markov chain) |
| 11 | `11_multiple_signals` | two BPSK signals / echo: true lobes vs noise lobes, wrong-signal lock, resolution |
| 12 | `12_real_gps_bpsk` | the same estimators and bounds on a real GPS L1 C/A (BPSK) recording |

Notebook 01 must run before 03 and 04 (they reuse `data/s1_mle.npz`). Seeds are fixed, so results reproduce exactly.

## Key results

| Result | Value | Notebook |
|---|---|---|
| MLE efficiency above threshold | MSE/CRLB = 0.997 (14–30 dB) | 01, 03 |
| ZZB limits | → $T_a^2/12$ at low SNR, → CRLB at high SNR (0.997 at 40 dB) | 04 |
| DLL pull-in range / locked jitter | ±1.80 chips / 1.04–1.09 × CRLB | 02 |
| Thresholds (MSE > 2·CRLB, 95 % CI) | ZZB 5.95 · MMSE 8.54 [8.35, 9.07] · MLE 9.52 [9.00, 9.66] · DLL 9.38 [8.72, 9.98] dB | 06 |
| Gap ZZB → MLE | bound looseness ≈ 2.6 dB + MLE sub-optimality 0.85 dB [0.25, 1.24] | 06 |
| DLL vs MLE | same MSE threshold; DLL 0.68 dB [0.40, 0.99] more robust to gross errors; fails by loss of lock below it | 05, 06 |
| Prior width | MLE threshold 9.34 → 13.01 dB from $T_a$ = 4 to 16 chips | 07 |
| Moving delay | DLL leaves the posterior CRB 6.6 dB [4.4, 9.2] earlier than the optimal tracker ($\sqrt q$ = 0.1 chip) | 08 |

SNR axis: total batch $E/N_0$ of the 64-chip pilot (notebooks 00–07); per-chip $E_c/N_0$ for tracking (08–09).

## Code

```
sdet/
  model.py        Config (all parameters), raised-cosine pulse, BPSK waveform, noise, prior
  estimators.py   BatchMLE (+ MMSE), EarlyLateDLL (S-curve, pull-in range, linear variance theory)
  bounds.py       CRLB, ZZB, autocorrelation
  tracking.py     random-walk delay, grid Bayes tracker, EKF, DLL, posterior CRB
  lock.py         DLL loss-of-lock Markov chain
  multisignal.py  two-signal / echo model
  gps.py          GPS C/A code generation, acquisition, code-phase estimation
tests/            regression tests against analytic results
figures/          all figures, named by notebook (s0_… to s12_…)
docs/             project brief, sprint plan, presentations
```

## Setup

```bash
pip install -r requirements.txt     # Python 3.13: numpy, scipy, matplotlib, jupyter, pytest
python -m pytest -q tests
jupyter lab notebooks/
```

## References

S. M. Kay, *Fundamentals of Statistical Signal Processing, Vol. I: Estimation Theory*, 1993 (§3.11, Ch. 7) ·
J. Ziv and M. Zakai, IEEE Trans. IT, 1969 · D. Chazan, M. Zakai and J. Ziv, IEEE Trans. IT, 1975 ·
K. L. Bell et al., IEEE Trans. IT, 1997 · P. Tichavský et al., IEEE Trans. SP, 1998 ·
J. W. Betz and K. R. Kolodziejski, Navigation, 2009 · E. D. Kaplan and C. Hegarty, *Understanding GPS/GNSS*.
