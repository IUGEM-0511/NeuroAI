# Phase II: gated human-evidence and hardware research roadmap

Phase I closes because additional simulation cannot substitute for measurements. No real physical BCI device was used in Phase I. All gates below are **blocked/unverified**, not commissioning instructions. No device-specific safety limits, deployment configuration, human-use safety claim, or assumed permission is provided. Future work requires qualified supervision, relevant independent ethics/safety review, appropriate informed consent and a specified application. Start with passive, non-invasive recording or virtual output, not real actuation.

| Gate | Required independently reviewed evidence | Exit condition (not numeric limits) |
|---|---|---|
| 0 — research setup | Qualified laboratory collaboration, appropriate EEG/EMG/kinematic access; study and data protection plan | Approval for specific protocol and data; no actuation. |
| 1 — neural evidence | Same-condition randomized cue/control, spontaneous action/normal end/voluntary cancel/decision change with independent observed labels; synchronize EEG, EMG and kinematics; preregister negative controls and independent subjects/dates | Demonstrate discrimination beyond timing, cue, movement and nuisance controls, with appropriate uncertainty; no automatic authorization. |
| 2 — virtual/offline transfer | Separate motor detector, direction, non-movement rejection and explicit user authority; hold whole people/dates/devices out; assess continuous idle and cognitive exposure | Replicable benefit without an unacceptable change to pre-specified risk endpoints. |
| 3 — independent hardware characterization | Qualified device-specific engineering, independent reference measurement, validated constraints and stop behavior; separate physical observation from software reports | Independently reviewed measurement evidence of bounds and dependencies for a defined application. No human connection or actuation justified by the Phase I model. |
| 4 — independent safety case | Failure-mode assessment, common-cause separation, observed residual effects, loss of authority and state, physical stop feedback, disturbance envelope and irreversibility | Qualified independent safety review, explicit unresolved faults and no unverified recovery; do not proceed if evidence inadequate. |
| 5 — future controlled study | After all prerequisite approvals and device-specific evidence, obtain a new supervised human-study protocol | Only the specific approved scope; no implied clinical certification or general release. |

## Traceable open requirements (from v10.6)

| ID | Evidence gap | Required future evidence |
|---|---|---|
| H01 | Human authorization truth and timebase | Independent ground truth, measured loss/latency, latest veto, clock evidence. |
| H02 | Actual impact observability | Independent calibrated measurements for travel, force/effort and exposure. |
| H03 | Physical geometry/energy limit | Measured device-specific worst-case reachability, independently specified constraints. |
| H04 | Stop path and supply | Independent proof of braking availability and measured stop distance/time and reserve, including faults. |
| H05 | External disturbances | Characterized load/disturbance envelope and observed residual motion, explicitly unknown outside that envelope. |
| H06 | Common-cause separation | Independent assessment of shared power, clocks, sensing, actuation, storage and host; not merely duplicated Python modules. |
| H07 | Durable limits and reset | Physical/independent retained-state behavior, permission resets and failure recovery. |
| H08 | Actual rest confirmation | Synchronized independent physical reference and stale/false feedback tests. |
| H09 | Valid normal action vs risk | Defined task-specific completion, paired risk/exposure evidence with appropriate uncertainty. |
| H10 | Voluntary-cancellation evidence | Same-condition self-selected stop vs normal end, independent labels, synchronized EEG/EMG/kinematics and negative controls. |

See [v10.6 audit](v10.6.0-system-boundary.md) for exact counterexamples. Even the locally verified stop-only interface cannot guarantee braking if physical coupling fails or the source cannot be observed. Do not use simulated work units, ticks, travel or reserve values as real-world ratings. More simulation cases alone cannot close H01–H10.

**Stop condition for Phase I:** preserve the current research record without proliferating layers. Resume experimental development when material new evidence or qualified hardware access becomes available. Maintain code/CI as needed, but do not claim a new scientific capability solely from maintenance. The project protects the user's right to decline, change or withdraw a command; prediction cannot stand in for consent.
