# v2.9.0 OpenBMI cross-date adaptation and hard-negative recognition

## Protocol (fixed before test scoring)

- Public real EEG: OpenBMI (Lee2019-MI), NEMAR nm000338 v1.0.5, BIDS derivative of the original MAT recordings, run `acq-train_run-1` only. Original data: 54 healthy participants, two days, each day two phases of 100 cued trials. This limited experiment uses 12 participants and 20 runs, not all 54 people or both phases. Source subjects 1–4 day 1 only; policy development subjects 5–7, independent audit 8–9, and final test 10–12, each with day 1 and day 2. No prior model comparisons on these subjects. Full raw BDFs and associated BIDS TSV/JSON are downloaded and SHA-256 pinned; no raw signals or model weights committed.
- Use named BIDS event strings, not numeric labels (BIDS and original MAT numeric mappings differ); validate sample/onset, 100 trials, 50 of each hand, 4 s duration. Use 9 explicitly named sensorimotor EEG channels FC3, FC4, C1, C2, C3, Cz, C4, CP3, CP4 from 1000 Hz, convert V to μV, resample complete windows independently to 250 Hz.
- Trial-level imagery segments: average features of two nonoverlapping 1.5 s windows at [0.5,2.0) and [2.0,3.5) s after cue. Fixation proxy: two nonoverlapping 1.5 s windows in documented three seconds immediately before cue, excluding those intersecting prefix or previous imagery. These protocol-inferred negatives are not explicitly annotated demonstrated rest or unconstrained activity; no other unlabeled data scored. Reject an entire segment if either constituent raw window has nonfinite samples, >300 μV peak-to-peak or <0.1 μV standard deviation in any channel. Rejected segments stay in denominator.
- Four-band (4–8, 8–13, 13–20, 20–30 Hz) shrunk cross-spectral SPD covariance, log-Euclidean reference, tangent log upper triangle. First 60 seconds: forty nonoverlapping raw windows, unlabeled and never scored. At least 30 quality-passing windows needed. Identity reference fallback on day 1 if unavailable; if either day reference unavailable, adaptation and rescue/veto preserve baseline exactly. No future reference or label-based second-day update.
- Fit three balanced one-v-rest logistic heads using only first 60 first-day trial identities of four source subjects, each source equally weighted. Personalized heads use same source training pool (50%) and first 60 trials of target's day 1 (50%). The baseline applies day-1 reference to day-2 signals; adapted head changes only reference. The remaining first-day trial identities (60–99) are a separate mining partition: frozen source and personalized base heads score these unseen examples. Right verifier balances true left and fixation negatives equally and weights each negative by 1+3p(right)^2 within stratum. Uniform verifier shares the same data and class masses but no difficulty weighting. No held-day labels used to fit either head.
- Baseline abstains unless left or right wins over fixation and probability-like ranking score ≥0.70. Logistic scores are ranking quantities, not externally calibrated probabilities. Adaptive diagnostic uses the same threshold. Rescue/veto never overwrites accepted left; it can veto a baseline right below verifier floor or recover a baseline rejection if aligned right wins and aligned score and verifier meet cutoffs. Fixed diagnostic cutoffs (rescue 0.70, verifier 0.65, retention 0.35) compare hard versus uniform verifier.
- Dev chooses one from 60 fixed combinations (rescue .50/.60/.70/.80/.90; verifier .50/.65/.80/.90; retention 0/.35/.50). Require positive right recall net gain, no net additional false right for any subject/true negative class. Maximize correct right gain, then minimize newly false rights, then deterministic stricter tuple. Audit on distinct people requires same empirical rules plus simultaneous one-sided exact person-level upper limits (0.025 each, budget 10%) for probability of any newly false right per negative class. With two audit people, zero errors would still yield an upper bound of 84.19%; this study is necessarily exploratory, cannot pass statistical screen. Missing evidence fails closed. Final test never informs threshold; accepted research output falls back exactly to baseline absent both gates. No reliability guarantees or real-world command changes.
- Evaluate aggregate segment counts and per-person contributions, fixation/left false right separately, left outputs and quality-rejected segments. Multiple trials of one person are dependent, so the audit counts people, not windows. This is a new standalone cued benchmark, not a direct comparison with v2.8 external cohorts or full virtual command pipeline.

## Reproduction

```sh
python -m pip install '.[benchmark]'
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m neuroai.openbmi_benchmark --workers 4
python -m neuroai.openbmi_report
python -m unittest discover -s tests -v
```

Use `--preloaded` to reuse locally downloaded data. The benchmark verifies file byte lengths and SHA-256 against the published manifest. Allow ~6 GB disk / network transfer. See [metrics.json](metrics.json) and [openbmi_manifest.json](openbmi_manifest.json).

## Attribution

Lee, M.-H., Kwon, O.-Y., Kim, Y.-J., et al. (2019). EEG dataset and OpenBMI toolbox for three BCI paradigms: an investigation into BCI illiteracy. *GigaScience*, 8(5). https://doi.org/10.1093/gigascience/giz002; original data https://doi.org/10.5524/100542. NEMAR BIDS derivative (MOABB 1.5.0): https://doi.org/10.82901/nemar.nm000338, pinned https://data.nemar.org/nm000338/v1.0.5/. Repository dataset metadata lists GPL-3.0; original article CC BY 4.0. MIT applies to NeuroAI code only. No dataset files redistributed.

## Actual results

All 100 files (20 BDF and 80 metadata sidecars) verified; 5,668,055,390 bytes. Source 3 day 1 had only 24 clean prefix windows, so its representation used the predeclared identity fallback. Other 19 references were available. Independent test: 3 people, 600 scored segments including quality rejections.

| Method | Correct right / 150 | False right from left / 150 | False right from fixation / 300 | Correct left / 150 |
|---|---:|---:|---:|---:|
| Day-1 frozen | 38 | 29 | 14 | 29 |
| Day-2 aligned | 27 | 18 | 6 | 18 |
| Uniform verifier fixed | 33 | 24 | 10 | 29 |
| Hard-negative verifier fixed | 33 | 23 | 8 | 29 |
| Frozen development candidate (diagnostic) | 40 | 29 | 14 | 29 |
| Selected fallback | 38 | 29 | 14 | 29 |

Frozen candidate (.50, .90, 0) selected from 3 qualifying development combinations; development correct right 25→27, no additional false right. Audit correct right 19→20, fixation false right 2→4, left false right 6→7; empirical audit failed. One of two people experienced new error in each true negative stratum, one-sided upper bound 98.74% for each. Candidate is not promoted, despite favorable final test counts. Hard-negative vs uniform fixed cutoffs yields three fewer false rights on held test at same 33/150 correct right, with five fewer correct rights than baseline. Reference adaptation alone reduced both right recall and false rights on test, but increased both on development/audit: clear between-person variability. No clinical or deployment claim.

326 automated tests including 14 new tests passed locally. Python wheel and sdist built. A manual reproduction workflow is included; it is not evidence of a completed remote run.
