# NeuroAI Phase I research report — v10.8.0

**Scope:** independent, non-invasive EEG decoding research and software-only virtual command/authorization experiments. Phase I is closed at v10.8.0, not certified, deployed, clinically validated, or a completed physical BCI. No new raw EEG fit was carried out for this closeout. Historical results below are reported from the pinned source records, not newly reproduced waveform experiments. Version numbers track research changes, not clinical milestones. The v10.6 plan called the closeout v11.0; the project owner selected the compatible v10.8.0 milestone instead.

## 1. Research history and architecture

The [complete version register](PHASE1_VERSION_INDEX.md) identifies every one of the 107 version commits from v0.1.0 through v10.7.0 (including five releases with code/tests but no dedicated public metrics report in the closing tree). The packaged register has commit and source blob SHAs. The earlier experiments, methods, negative outcomes and code remain available; the register is not a list of successful models.

| Period | Question and experiments | Defensible conclusion |
|---|---|---|
| 0.1–0.9 | Synthetic starter, EEGMMIDB real MI, CSP/LDA, EEGNet, subject calibration, idle rejection, virtual streaming | Motor imagery above chance in specific held tests; substantial coverage/false-event trade-off. |
| 1.x–2.x | CNN, temporal transformer, ensembles, two-stage detection, confidence/rejection, independent witness, risk budget, cross-dataset adaptation | Reported improvements depend on data and selection; false commands and missed intent must be scored separately. |
| 3.x–4.x | Cross-day, individual spatial/rhythm features, device/domain shifts, open-set rejection, few-shot calibration, matched cues, cognitive and rest negatives, somatotopic separation | Subject- and device-dependence persists; detection and direction are distinct tasks. |
| 5.x–6.x | Rest-state trajectories, drift, EOG correction, per-electrode/typed demixing, absolute/relative rhythms, P300/SSVEP cognitive negatives | Artifact correction does not establish physiological specificity; reference eligibility can encode experiment phase. |
| 7.x | Spatial contrast, protected physiological evidence, matched condition/negative controls, cognitive–motor coexistence, domain support, individualized reliability | Many weak or confounded motion detectors fail promotion. Individualized evidence may help selected groups; no universal gain demonstrated. |
| 8.x | Preparation versus imagined movement versus requested execution, cancellation, independent sustained authorization and revocation | Prediction is not permission; pre-action neural data lack validated voluntary veto/authorization evidence. |
| 9.x | Asynchronous withdrawal, stale epoch recovery, independent health and local confirmation, auditable stages, finite retained quotas, stop EEG/EMG audits | Fail-closed state and finite software models are testable; correlated false evidence, delay, motion confounds and rollback remain. |
| 10.0–10.7 | Retained history, non-resetting bounds, modeled independent metering, vector caps, common faults, energy/stopping escrow, full-system audit and local integration | Conditional invariants and explicit counterexamples; no hardware independence or physical safety demonstrated. |
| 10.8 | Evidence register, closeout report, reproduction protocol, hardware research gates, final software tests | First-phase research release; original decoder and policy defaults unchanged. |

The [v10.7 architecture](v10.7.0-system-integration.md) indexes nine model families and six layer groups. The research contract separates signal validity and decoded evidence, motor detection and direction, explicit authority and revocation, drive denial and stopping, reserved and delivered effects, and confirmed virtual rest versus unobservable status. The single-action integrated virtual candidate is opt-in and is **not** a replacement or certification of the complete historical stack. See [API](API.md), [source catalog](../neuroai/research_architecture.py) and [integration audit](../neuroai/integration_audit.py). No decoder output, confidence, healthy communication, or apparently normal EEG grants real user authorization. No change to the deployed/default decoding path is proposed here.

## 2. Real EEG evidence: selected reported outcomes

BA = balanced accuracy (averaged class recall); AUC/AUROC measures discrimination, not command safety. Accepted accuracy is conditional on non-rejection, not an unconditional accuracy. A *model-minute* is summed exposure across model/profile–record pairs, not unique human minutes. These tests use different labels, settings, splits and denominators: do not pool them, infer chronological improvement, sum people across versions, or assert an overall accuracy.

### Early real-waveform work

| Source | Design and evidence | Outcome and qualification |
|---|---|---|
| [0.1](PHASE1_VERSION_INDEX.md) | Synthetic starter | No real EEG accuracy. |
| [0.2](../benchmarks/v0.2.0/README.md) | EEGMMIDB: 20 participants, 60 EDFs, 822 usable of 900 trials, 15 development / 5 held (192 trials) | CSP+LDA development BA 60.63%, held mean-person BA 56.72%; pooled accuracy 58.85% (113/192). MLP convergence warning in 13/15 folds. |
| [0.3](../benchmarks/v0.3.0/README.md) | Full EEGMMIDB motor-imagery subset: 109 participants, 327 files, 4,865/4,918 usable; 79/15/15 train/validation/held | EEGNet 62.17% mean-person BA, 62.10% pooled; CSP 56.77% BA. This is cued MI generalization, not unrestricted intent. |
| [0.4](../benchmarks/v0.4.0/README.md) | Same historical 15-person test plus external BNCI 2a transfer (9 people, 18 sessions, 2,346 retained hand trials) | Shallow selected model 60.57% vs frozen EEGNet 62.17% on reused EEGMMIDB test; separate frozen transfer BA 73.05%. Historical test is not fresh. |
| [0.5](../benchmarks/v0.5.0/README.md) | BNCI 2a individualized training session T, E cross-session (9 people, 1,183 eligible held trials) | Mean BA 72.85% frozen → 80.34% personalized. Acceptance 414/1,183 (35%); 97.58% accuracy **conditional on acceptance**, not all trials. |
| [0.6](../benchmarks/v0.6.0/README.md) | BNCI 2a five-state and separate 2b hand-only evaluation | Five-state BA 49.55%; pre-cue events 2.19% after dwell; active command-window rate 10.61%, accepted accuracy 66.47%. 2b 63.66% mean BA on 5,267 trials. |
| [0.7](../benchmarks/v0.7.0/README.md) | Historical matched 41,634 E windows, new external resting recordings (60 files, 30 people) | Five-state BA drops 49.55% → 39.29%; resting emissions 7,149 → 1,274 over 539.7 model-minutes (13.246 → 2.361/min). Neither emission rate is a real hardware accident rate. |
| [0.8](../benchmarks/v0.8.0/README.md) | Matched E plus novel rest recordings | BA 50.42%; pre-cue 11 events (0.44%), correct active trial coverage 19.85%; conditional accepted accuracy 80.76%, median first correct delay 2.440 s. Rest remains nonzero. |
| [0.9](../benchmarks/v0.9.0/README.md) | Same 41,634 E windows, 2,368 eligible trials, separate new resting records | BA 50.49%; 12 pre-cue events (0.48%); 76.82% accepted accuracy, 20.02% trials correct. Rest events/model-minute matched 1.314 → 1.355, new 1.195 → 1.218. Not an all-metric improvement. |
| [3.0](../benchmarks/v3.0.0/README.md) | OpenBMI multi-date extension: 54 people, 104 BDF files, 29.50 GB; 42 new day-2 participants, 8,400 segments (36 audit, 6 final) | More realistic cross-date evidence; no universal cross-device rule. |
| [3.1](../benchmarks/v3.1.0/README.md) | 18 separate online runs, 3,600 segments, same evaluated people | Hand-only median AUC .666 vs fixed fusion .669; baseline 264/900 left and 211/900 right, 452 wrong; frozen conflict 265+211 correct, 449 wrong. Final six runs lose two correct left; no promotion. |
| [4.1](V4.1_CONTINUOUS_REST.md) | Dortmund 20 people/80 EDFs, PROTEUS ten/40 EDFs; ordinary cognitive tasks and rest | Extended negative-state characterization. Full private outcomes not independently rerun or asserted here. |

Many v1–v5 protocols explicitly use independent development/selection/held sets, but reuse is version dependent. The index links their code and aggregate files where present; later public summaries are not raw-data reproductions. In particular, v4.2–4.6 have identifiable historical code and tests; absence of a dedicated closing-tree result is disclosed, and no numeric results are synthesized from the implementation.

### Confounding, physiological transfer and stopping

| Source | Real EEG / physiological test | What the reported result actually supports |
|---|---|---|
| [6.8](v6.8.0-baseline-reliability.md) | 84 newly screened recordings, 20 dataset-person blocks, 7,886 windows (7,520 MI, 366 P300) | Dreyer motion AUC .4688 shared → .5545 personalized absolute, vs .5406 selected; EEGMMIDB .4537 → .4588, Leeuwis .4549 → .4731. Reference eligibility was 0/960 precue vs 1,871/1,920 hand windows; apparent .6061 rolling-reference result is phase-confounded. No command promotion. |
| [6.9](v6.9.0-same-phase.md) | Same-stage reference reanalysis | Scherer shared absolute .4969 vs selected .4918; EEGMMIDB .4921 vs .5077. No robust model admission. |
| [7.0](v7.0.0-physio-trajectory.md) | Independent Scherer 2,248 common windows / 3 people; EEGMMIDB 275 / 3 | Scherer .4877 → .5111; on separate exact support (2,116) reference-only .4880 vs trajectory .4805. EEGMMIDB .4839 → .5265; a pre-reference negative control .6795 vs actual .5080 on 135 windows / one eligible person. No neural-specific conclusion. |
| [7.6](v7.6.0-coexistence.md) | Forenzo movement imagery (MI) vs cognitive OSA; coexistence MIOSA vs OSA | MI/OSA .4565 → .5457; coexistence .5728 → .5472. Run-identity control 1.0 in both contrasts: block confounding precludes admission. |
| [8.3](v8.3.0-predecision.md) | Pre-button EEG controls | Held central AUC .460 at −400 ms and .437 at −200 ms; metadata oracle .880 and trial order .878, matched permutation 95th percentile .569. Prediction is neither reliable decision evidence nor explicit authorization. |
| [9.6](v9.6.0-staged-execution.md) | SenseFOG actual self-selected gait stop, EEG/EMG and motion records | Four held participants robust-QC macro rank .7115 central vs .8056 elapsed time; strict two-person subset .6515 vs time 1.0. Stop physiology cannot be isolated from timing by these comparisons. |
| [9.7](v9.7.0-cumulative-quota.md) | SenseFOG time-bracketed paired contrasts | Historical four participants/26 triplets central residual 64.17% vs time 50%; one new participant/eight triplets 62.5% vs 50%, posterior 75%. Small proxy comparison; not voluntary neural authorization. |
| [9.8](v9.8.0-minimal-execution.md) | Fischer EEG/EMG/kinematics planned end and externally cued stop | Central .6514 vs EMG .6166 at 150 ms; strict matched support one pair, 100 ms two; planned end timing predicts perfectly. Not an independently labeled voluntary cancellation experiment. |
| [9.9](v9.9.0-persistent-execution.md) | Independent STOP/IGNORE acquisition, six persons; successful/failed same cue | 648 comparisons: central 52.6%, EMG 74.2%, time 72.1%, residual 50.8%; 1,019 success/ignore central 50.5%, residual 50.6%. Fails neural-specific admission. |
| [10.0](v10.0.0-independent-effect-limit.md) | Six new held persons with EEG/EMG; matched condition/physical nuisances | Inadequate common support and unresolved voluntary cancellation; do not relabel instructed stopping. |

Use each linked report to interpret exact metric type, split, preprocessing, nuisance handling and uncertainty. Many later cohorts overlap with older audits. The negative controls, selection failures and sparse groups are scientific findings, not missing successes.

### Data provenance and access

The project uses **real recorded** non-invasive EEG (and some synchronized EMG, EOG, motion, or other signals) from study-specific datasets. Source-specific identifiers, acquisition instructions, participant/run splitting and label mapping are in each benchmark/protocol; the following categories are not interchangeable.

| Evidence class | Examples | Use and limitation |
|---|---|---|
| Movement imagery | PhysioNet EEGMMIDB, BNCI 2014-001/004, OpenBMI, Cho, Weibo, Dreyer, Scherer | Cued hand/foot imagery and some rest/non-target classes; not general thought reading. |
| Cognitive/rest and cross-device | Dortmund, PROTEUS, Leeuwis, Forenzo, Stieger; recorded P300/SSVEP and other study-specific cognitive negatives | Different sensor and task distributions, sparse matched support, possible cue/run confounding. |
| Ocular artifacts | historical EOG/eye-labelled protocols, v5.6–6.4 | Eyeblink/vertical/horizontal modeling and calibration; recorded EOG does not furnish a clean counterfactual neural waveform. |
| Preparation/stopping | SenseFOG self-selected gait stop; Fischer planned or externally cued stopping; STOP/IGNORE and paired controls | Timing, EMG, movement artifacts, clinical population and instructions differ. Not verified autonomous cancellation or changing a decision under identical conditions. |
| Dataset/label feasibility audits | Thapa2025 phases, MetaRDK perceptual revision records, public event/channel tables and literature | Labels for movement, perceptual revision or equipment commands do not establish autonomous motor veto. |

v10.1 through v10.5 screened further acquisition metadata/literature: 70 locomotion event tables, IACKD 128 EEG/kinematic recordings (15 people), Thapa 240 normalized event/channel and 240 source event tables, on007788 42 event tables (7 people, 14 sessions), and literature describing 76 people in externally cued longitudinal stopping. These are **metadata/literature audits, not additional trained raw-EEG models**. No verified same-condition autonomous cancellation dataset with the required independent evidence was established. Data-access conditions, licenses and consent are dataset-specific. MIT applies to NeuroAI code, not underlying signals or third-party assets. Do not redistribute private recordings, features, checkpoints or individual outputs without permission. See [reproduction guide](PHASE1_REPRODUCTION.md).

## 3. Authorization / virtual execution evidence (not EEG results)

| Experiment | Paired scope | Reported result and limitation |
|---|---|---|
| [v10.5](v10.5.0-energy-stop.md) | 189 fault laws × 40 tapes = 7,560 paired modeled traces | Fixed energy profile 176 cumulative and 120 step violations; rated profile 240 and 40. Held traces deliberately expose failures, not probabilities. |
| [v10.6 replay](v10.6.0-system-boundary.md) | 440 paired historical cases; 891 profile metric fields | 218 distinct law/tape failures: 176 cumulative, 120 step, 78 overlap. Repeatability is not physical validation. |
| [v10.6 mechanics](v10.6.0-system-boundary.md) | 7 stipulated faults, 128 masks × 192 grid cases = 24,576 paired / 73,728 profile runs | Fixed reserve 19,316 composite failures across grid; brake-only 126/192; all seven faults 192/192 exceed travel and remain moving in each profile. At horizons 48, 96, 192, 384 one modeled witness travels 362, 746, 1,514, 3,050 units at final speed 8. Dimensionless simulation, not measured dynamics or safe ratings. |
| [v10.7 integration](v10.7.0-system-integration.md) | 1,008 paired virtual interface cases, four conditions × 252 plus four capacity probes | Reserved stop reachable in all 1,008, no post-seal drive, no modeled reservation/vector violation; 252 modeled confirmed rest, 756 correctly stop-unconfirmed. Intentional closed-gate comparator demonstrates an interface conflict, not superiority over every previous full stack. |

The studies establish conditional behavior under enumerated software faults. Complete correlated sensor/authority error, common rollback, shared dependencies, uncoupled effects, insufficient brake capability and external disturbance can defeat assumptions; unlimited simulation cannot establish the actual physical envelope. These are controlled virtual cases, not natural-world rates. Do not infer that zero violations in the local integration cases erase full-stack counterexamples.

## 4. Evidence disposition

**Established within stated evidence:** real-data cue-bound MI discrimination is measurable for particular cohorts; individualized calibration can help some participants; rejection trades coverage and false output; matched controls and held cross-date tests can surface severe confounding. Software tests verify selected explicit state transitions, fail-closed cases, regression replay and scoped virtual accounting, including explicit preservation of unconfirmed stop. Repository and exact report provenance are now indexed.

**Not established:** general movement intent versus ordinary cognition; stable high recall/low false-accept across people, devices and dates; neural authorization, autonomous cancellation or changed decisions free of cues, timing and EMG; real-world continuous false-command rate, safe latency and braking; independent physical safety paths, never-resetting hardware history, worst-case impact bounds, clinical efficacy or safety. No operational candidate is admitted. A finite held sample cannot prove unchanged risk for all users or faults. A successful CI job is software evidence only.

**Failure mechanisms:** nonstationary rhythms/impedance and insufficient labels; conflicting hand/foot/topographic features; non-target or idle distributions; low-cost channels; reference availability, cue timing and task blocks; physical/ocular nuisance; dependence of model and witness on shared signals; high confidence on unfamiliar states; common failures and unknowable human state. Some conservative policies reduce valid completion; recovery candidates did not consistently meet all paired risk constraints. Deliberately retain those failures and the previous defaults.

## 5. Phase II gates and conclusion

The [hardware research roadmap](PHASE2_HARDWARE_ROADMAP.md) maps ten outstanding evidence requirements to staged, independently reviewed research. Phase II cannot begin by declaring the virtual bounds physically valid. The highest-value next evidence is a properly consented, condition-matched, independently labeled multimodal stop/normal-end experiment and a qualified laboratory with dedicated device-specific safety engineering. Until such evidence exists, keep outputs virtual and research-only. 

v10.8.0 is an archival, additive closeout. The final audit recomputes the v10.7 finite integration comparison and can compare the complete v10.7 and both v10.6 archived JSON objects. It does not redo every historical model fit or verify archive authenticity. Test and build status must be evaluated from the actual release commit's CI, not inferred from this document. The research question remains open; the first development phase is complete.
