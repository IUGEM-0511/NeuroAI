# NeuroAI v2.8.0 — fresh independent motor imagery cohorts

Offline research only. This release focuses on testing on genuinely new EEG
data and a portable domain-alignment experiment. The v2.7 standalone hand
classifiers are re-created and tested, **not** the entire v2.6/v2.7 personalized
command pipeline. No real-time hardware, safety, or medical validation.

## Data acquisition and isolation

- [PhysioNet EEGMMIDB v1.0.0](https://physionet.org/content/eegmmidb/1.0.0/) S037–049, R04/R08/R12: **13 entirely unused subjects, 39 real EDFs**. Previously S001–018 fit, S019–030 source audit and S031–036 test; prior static rest cohorts S050–109 are disjoint. Actual motor imagination (not execution), T0 relaxation/T1 left/T2 right. Native 160 Hz; exact v2.7 harmonized 17-channel and 1.5 s/0.5 s window protocol.
- [Alex Motor Imagery](https://www.nemar.org/dataset/nm000138?v=v1.0.2), archived original source FIFs from NEMAR pinned v1.0.2: **8 new participants, 8 recordings**, another experiment and device. Published task codes: 2 right hand, 3 both feet, 4 rest; 1 is start-of-trial only. Verified all eight 512 Hz files contain 20 of each task event and shared C3,Cz,C4. Each task is 3 s; use complete 1.5 s windows and a 0.5 s imagery onset guard. No left-hand label in AlexMI. Original Zenodo source download returned HTTP 403 in this environment; the legitimate public NEMAR archive supplied all eight original source files. No raw EEG redistributed.
- Keep both new cohorts *only for test*. Neither used to fit head weights, choose threshold or audit policy. Input reference adaptation is separately described below; no test label use. Both cohorts now count as historically evaluated for future releases.
- Downloaded 47 source files totaling 238,275,152 bytes; source URLs, byte counts and SHA-256 in the fresh manifest. The 17-channel heads cannot consume the 3-channel intersection of AlexMI unchanged.

## Experiments

1. Reproduce all three v2.7 standalone two-hand heads (BNCI T1–3 including exact seeded augmentation, PhysioNet S001–018, 50/50 combined). Require exact equality at all six thresholds and confusion values on the old S031–036 control before new test. Evaluate frozen models on all three new PhysioNet imagery runs.
2. Portable models: all use explicit C3,Cz,C4, resample each native completed 1.5 s window to 250 Hz, fixed signal-only screen, four bands (4–8, 8–13, 13–20, 20–30 Hz). Real cross-spectral covariance with 10% trace shrinkage and shared trace normalization. Log-matrix upper triangles. Aligned model uses congruence whitening from per-band log-Euclidean covariance mean of first fixed 60 s **unlabeled** data on first recording, no future-window or class labels. Not an affine-invariant mean; no class-conditional target alignment. Require at least 30 quality-valid prefix windows. Exclude the prefix and all overlapping windows from both portable arms, use same remaining windows. Source training: clean BNCI T1–3 and PhysioNet S001–018, per-domain 50/50 and equal person/class weights. Fit separate weighted left/right one-v-rest ranking heads. Right output only if right beats left and score passes threshold. Unaligned portable model is a separate research comparator, not the earlier stable command policy.
3. Fixed thresholds .50/.60/.70/.80/.90/.95/.99. Baseline unaligned .70. S031–036, previously evaluated in v2.7, now development only for choosing one aligned threshold with positive right gain and no higher aggregate false-right count per true class. If selected, audit on different prior S019–030 requiring no net negative increase for any person/true class and positive right gain, and two one-sided exact source subject-level bounds for newly false right (left/rest), Bonferroni .05/2, 10% research budget. No candidate qualified on development, so no new policy audit/bound was performed. Fallback exactly unaligned comparator. Fixed-threshold diagnostics are not approved policies and must not be tuned from fresh test results.
4. Report each true negative separately (including feet in AlexMI), person-level false-output counts and unlabeled transition right outputs. Unknown transitions are not assumed false or true motor signals; they are unscored. Overlapping windows and repeated same-person recordings are not independent statistical samples; 13 and 8 separate cohorts should not be pooled as exchangeable without justification. Neither fallback nor source-bound method certifies target safety.

## Reproduce

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-benchmark.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m neuroai.fresh_cohort_benchmark --workers 4
python -m neuroai.fresh_cohort_report
python -m unittest discover -s tests -v
```

Use `--preloaded` to use verified local files. All raw files, weights, individual windows excluded from git; aggregate metrics only.

## Attribution

- Schalk, G. (2009). EEG Motor Movement/Imagery Dataset (v1.0.0). PhysioNet, https://doi.org/10.13026/C28G6P. Open Data Commons Attribution License v1.0.
- Barachant, A. (2026). Alex Motor Imagery dataset (version v1.0.2) [Data set]. NEMAR, https://doi.org/10.82901/nemar.nm000138. CC BY-SA 4.0 on dataset. Original research: Barachant, A. (2012), doctoral dissertation, https://tel.archives-ouvertes.fr/tel-01196752. Raw data and derived recordings/weights are not redistributed.

## Actual results

Fresh raw file manifests verified byte-for-byte via SHA-256. v2.7 standalone control exact at every previous cutoff; full new scoring benchmark took 21.7 s on CPU. No hardware tested.

### Frozen v2.7 standalone heads on new PhysioNet, fixed .70

| Model | Correct right / total | Rest false right | Left false right | Total false right |
|---|---:|---:|---:|---:|
| bnci_only | 154/1257 | 230 | 102 | 332 |
| physionet_only | 86/1257 | 74 | 34 | 108 |
| combined | 24/1257 | 30 | 19 | 49 |

### Portable log-covariance heads, fixed .70

| Cohort | Method | Correct right / total | False right from rest | From left | From feet | Total false right | Unknown transition right outputs |
|---|---|---:|---:|---:|---:|---:|---:|
| physionet | raw | 6/1066 | 8 | 3 | — | 11 | 4 |
| physionet | aligned | 30/1066 | 35 | 8 | — | 43 | 49 |
| alexmi | raw | 0/286 | 1 | — | 0 | 1 | 9 |
| alexmi | aligned | 3/286 | 10 | — | 1 | 11 | 104 |

**Finding:** v2.7 combined standalone generalization on new 13-person PhysioNet cohort reduces false right (332 to 49 relative to BNCI only) but also reduces correct right (154 to 24). Portable alignment at the fixed .70 cutoff recovers 24 additional correct right windows on PhysioNet and 3 on AlexMI, while adding 32 and 10 net false right outputs, respectively. AlexMI additionally demonstrates 1 feet→right output and increased unknown-transition outputs after alignment. No aligned cutoff qualified on historical development set, so no new policy is approved; no adjustment using fresh EEG results. This is not a general claim that alignment worsens every possible threshold; full fixed-cutoff curves are provided. Keep prior stable command strategy unchanged; portable comparator is research only. New data now consumed as test, and cannot be reused as a new blind test in a future release.

[Metrics](metrics.json) · [Data provenance](fresh_manifest.json) · [Offline report](report.html)
