# Phase I reproduction guide — v10.8.0

This guide separates software regression, synthetic demonstrations, dataset reanalysis and physical experiments. The final release does not include all historical raw data or private experiment outputs. No output is authorized for a real actuator.

## 1. Source, environment and software tests

Use an isolated local environment. Check out the v10.8.0 release and record the Git commit, OS, Python and dependency versions; the previous history is pinned in the [version register](PHASE1_VERSION_INDEX.md). Python 3.12 is the CI reference (package supports 3.11–3.13); historical versions have their own requirements and random seeds.

```bash
git clone https://github.com/IUGEM-0511/NeuroAI.git
cd NeuroAI
git checkout v10.8.0
python -m venv .venv
# Activate the environment for your OS
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-benchmark.txt
python -m pip install -e . --no-deps
neuroai-research --version
neuroai-research doctor
python -m unittest discover -s tests -v
python -m neuroai --output reports
neuroai-research architecture
neuroai-research phase1-summary
neuroai-research phase1-audit --output phase1-audit.json
```

The `python -m neuroai` demonstration is synthetic; no reported real-EEG accuracy is reproduced by it. The version register must contain exactly 107 historical version-changing commits. The integration-only audit recomputes 1,008 paired cases plus four capacity probes; expected: no post-seal drive, no finite modeled reservation/vector violation, and 756 explicitly unconfirmed-stop cases. It does not rerun all historical experiments. No hardware required.

Optional wheel check:

```bash
python -m pip install build
python -m build --wheel
python -m pip install --force-reinstall --no-deps dist/*.whl
# From outside the source tree, e.g. cd /tmp:
neuroai-research --version
neuroai-research doctor
neuroai-research phase1-summary
```

## 2. Exact archived software-regression comparison

Owner-held private v10.6 and v10.7 experiment archives created during research are not public downloads. Extract into separate directories locally. Use the **experiments** directories that contain the following files, not the archive root:

* v10.6: `historical-held-subset.json`, `replay.json`, `boundary.json`.
* v10.7: `integration-verified.json` (full report including the v10.6 comparisons).

```bash
neuroai-research phase1-audit --output phase1-verified.json \
  --historical-dir /local/v10.6/experiments \
  --previous-integration /local/v10.7/experiments/integration-verified.json
```

Expected: both full v10.6 objects and full normalized v10.7 integration object match, 891 historical fields, 218 distinct residual cases, 1,008 paired contract cases. An incompatible/missing archive fails rather than silently reporting a match; omission of references produces an *uncompared* result. Equality verifies the supplied reference and deterministic replay, not the authenticity of the archive or hardware safety. Do not replace a mismatched reference with new results to make the test pass. No raw EEG is accessed by this audit.

Owner archive provenance at closeout (SHA-256 of original ZIPs):
- v10.6 research result ZIP: `b113aef9213079acedbb99a78d3040507b8e81557c4e313dbf272f274da70d4e`.
- v10.7 research result ZIP: `3c90802e7344eacfcc590013d82c24f146745af89887c287cee649d6083c53ac`.

The public repo also includes the exact audit code and published aggregate summaries. A reader without these archives can run the standalone audit and compare its documented invariants, but cannot claim whole-object equality with unavailable private references.

## 3. Reproducing a real EEG experiment

1. Choose the scientific question and historical version in the [107-version index](PHASE1_VERSION_INDEX.md). Read the report, source code and data acquisition instructions *at that version*. Use the linked exact commit with a separate checkout/environment if necessary. Study-specific scripts, configuration, labels, splits and metrics are in the historical protocol. Early public examples: [v0.2 CSP/LDA](../benchmarks/v0.2.0/README.md), [v0.3 EEGNet](../benchmarks/v0.3.0/README.md), [v0.5 person-specific BNCI](../benchmarks/v0.5.0/README.md), [v3.0 OpenBMI](../benchmarks/v3.0.0/README.md); later examples: [v6.9 matched phase](v6.9.0-same-phase.md), [v7.6 coexistence](v7.6.0-coexistence.md), [v9.9 stopping](v9.9.0-persistent-execution.md).
2. Acquire authorized source material through the study's specified official distribution; record dataset edition, license/access restrictions, file hashes, original channel names and reference, sampling rate, event annotations and inclusion criteria. Keep source files outside Git. MIT does **not** transfer dataset or participant permissions; requests for access do not establish access.
3. Record participant/session/run assignments before fitting; separate training, model selection/calibration, held testing and any previously inspected historical regression set. Fit preprocessing, standardization, CSP, nuisance removal, thresholds and reweighting only using authorized training/selection partitions as described. For few-shot calibration, count labeled samples separately and keep evaluation distinct.
4. Reproduce the exact time window, artifact/quality/exclusion rules, aggregation and denominator. Assess false outputs on continuous non-movement exposure separately from conditional accepted accuracy, coverage/delay and direction errors. Report both subject-level and pooled metrics as applicable, uncertainty and data exclusions; do not treat overlapping windows or multiple profile passes as independent people.
5. Run negative controls with identical support: phase, baseline availability, trial/run identity, label permutation within valid blocks, cue-matched non-movement, timing/EMG/kinematics where available. Do not permit a neural model to enter risk-gain screening on a confounded or weaker-than-control result.
6. Archive immutable configuration, software/data hashes, split manifest, aggregate results, exact logs and known exclusions. Private records should remain in access-controlled local storage. Report deviations from prior protocols rather than silently matching numbers.

The full early datasets are not included, nor are all released scripts accompanied by published aggregate metrics or private model checkpoints. Restricted data may require separate authorization. Code-only v4.2–4.6 and any missing archive cannot support invented results. Historical metrics are reported outcomes, not an assertion of bitwise cross-platform reproducibility. Floating-point implementations, data editions, dependency versions and random initialization may vary. Document access limitations explicitly.

## 4. Interpretation and safety boundary

The synthetic virtual command lab may be used to inspect code behavior; local EEG replay requires explicit processing consent and suitable local data/profiles. No real actuator is supplied or authorized. EEG classification does not establish consent. This project does not read arbitrary thoughts, verify free will or certify control of the physical world. See the [research report](PHASE1_RESEARCH_REPORT.md) and [blocked hardware roadmap](PHASE2_HARDWARE_ROADMAP.md). The code is open for research, not a human-use safety approval.
