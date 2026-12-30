"""Stable research model catalog and evidence adapters, not an authority API.

The catalog indexes existing model families without loading optional training
dependencies, changing checkpoints, or ranking them across incompatible tasks.
A prediction is descriptive evidence only. No entry is a source of consent.
"""
from dataclasses import dataclass, asdict
from enum import Enum
from math import isfinite
from .revocable_intent import RevocableGate

# Exact intersection with the legacy SDK EEG-label vocabulary. Feet/tongue
# must never be silently translated to the distinct up/select command labels.
SDK_LABELS=("idle","left","right","feet","tongue")
INTEGRATED_COMMANDS=frozenset(SDK_LABELS)&RevocableGate.COMMANDS

@dataclass(frozen=True)
class ModelFamily:
    key:str
    modules:tuple[str,...]
    role:str
    disposition:str
    authority:bool=False

CORE_MODELS=(
    ModelFamily("portable_csp",("inference","benchmark_models"),"binary cued MI reference","historical baseline; not continuous intent"),
    ModelFamily("classical_hierarchy",("command_model","command_stream"),"covariance/spatial motor and idle-proxy classification","existing virtual-command baseline"),
    ModelFamily("reliable_hybrid_sdk",("reliable_model","reliable_stream","hybrid_model","hybrid_stream","api"),"candidate decoding, signal/temporal checks and local SDK","existing SDK default unchanged"),
    ModelFamily("neural_sequence",("eegnet","temporal_transformer"),"deep and temporal comparison","historical research candidates"),
    ModelFamily("decoupled_spatial",("decoupled","orthogonal_intent","personal_calibration"),"motor and direction features, individual calibration","offline research candidates"),
    ModelFamily("quality_and_effector",("signal_guard","effector_guard"),"quality, non-target or direction support","offline research candidates; not permission"),
    ModelFamily("support_and_counterevidence",("support_alignment","evidence_reliability"),"cross-device support and nonmotor counterevidence","offline research candidates; ranking is not probability"),
    ModelFamily("decision_formation",("decision_evidence","voluntary_evidence","cancellation_decomposition"),"preparation / voluntary decision / cancellation evidence","negative-control research; no demonstrated authorization"),
    ModelFamily("cessation",("stop_deconfounding",),"EEG/EMG and motion confounding checks","offline study; no qualified autonomous cancellation authority"),
)

# Each layer has its own contract. Earlier experiments retain their entry points.
SAFETY_LAYERS=(
    {"name":"neural evidence","modules":("research_architecture","api","revision_guard"),"role":"propose or veto","operational":False},
    {"name":"explicit authority","modules":("revocable_intent","continuous_authorization","authorization_transport","path_coverage"),"role":"modeled independent witness; never EEG","operational":False},
    {"name":"drive and history","modules":("execution_isolation","persistent_execution","irreversible_budget","impact_isolation","vector_impact"),"role":"historical deny-only limits and fault audits","operational":False},
    {"name":"local and retained limits","modules":("independent_observability","worst_case_envelope","energy_stop"),"role":"prospects, stage, drive-only charge and total reserved limit","operational":False},
    {"name":"stop and observation","modules":("integrated_research","energy_dynamics"),"role":"stipulated brake escrow and virtual rest; not device feedback","operational":False},
    {"name":"validation","modules":("system_boundary_audit","system_boundary_replay","integration_audit"),"role":"historical replay and counterexamples","operational":False},
)

def _finite_number(x):
    if type(x) not in (int,float):return False
    try:return isfinite(x)
    except OverflowError:return False

class EvidenceSource(str,Enum):
    SDK="sdk_virtual_decision"
    SYNTHETIC="synthetic_research"

@dataclass(frozen=True)
class EvidenceFrame:
    """A logically timestamped candidate. Source and sequence are not authenticated."""
    source:EvidenceSource
    sequence:int
    captured_ms:int
    command:str|None
    confidence:float|None
    signal_valid:bool
    reason:str

    def usable(self,now_ms):
        return (type(self.source) is EvidenceSource and type(self.sequence) is int and self.sequence>=0
            and type(self.captured_ms) is int and self.captured_ms==now_ms
            and type(self.command) is str and self.command in INTEGRATED_COMMANDS
            and _finite_number(self.confidence)
            and 0<=self.confidence<=1 and self.signal_valid is True and self.reason=="candidate")

def synthetic_evidence(now_ms,command="left",confidence=.9,*,valid=True):
    return EvidenceFrame(EvidenceSource.SYNTHETIC,now_ms,now_ms,command,confidence,valid,
                         "candidate" if valid is True else "signal_invalid")

def evidence_from_decision(decision,captured_ms):
    """Convert existing typed SDK Decision without changing its meaning.

    The capture tick is caller supplied (not verified clock evidence). Scores
    retain the original class order; unsupported labels fail closed, and
    invalid/no-score/no-command decisions never become eligible evidence.
    """
    from .api import Decision
    from .command_data import LABELS
    if type(decision) is not Decision or type(captured_ms) is not int or captured_ms<0:
        raise ValueError("typed SDK decision and nonnegative logical tick required")
    if tuple(LABELS)!=SDK_LABELS:raise ValueError("SDK label order changed; audit required")
    def reject(reason):
        return EvidenceFrame(EvidenceSource.SDK,decision.end_sample,captured_ms,None,None,False,reason)
    if (type(decision.end_sample) is not int or decision.end_sample<0 or
        not _finite_number(decision.elapsed_seconds) or decision.elapsed_seconds<0):
        return reject("invalid_sample_metadata")
    if decision.signal_valid is not True:return reject("signal_invalid")
    command=decision.virtual_command
    if command is None:return reject("no_candidate")
    if type(command) is not str:return reject("unsupported_label")
    if command=="idle":return reject("no_candidate")
    if command not in INTEGRATED_COMMANDS:return reject("unsupported_label")
    s=decision.scores
    if (type(s) is not tuple or len(s)!=len(SDK_LABELS) or
        any(not _finite_number(x) or not 0<=x<=1 for x in s)
        or abs(sum(s)-1)>1e-3):return reject("invalid_scores")
    # Selected class score, never the maximum of unrelated classes.
    return EvidenceFrame(EvidenceSource.SDK,decision.end_sample,captured_ms,command,s[SDK_LABELS.index(command)],True,"candidate")

def catalog():
    return {"model_families":[asdict(x) for x in CORE_MODELS],"safety_layers":SAFETY_LAYERS,
            "sdk_labels":SDK_LABELS,"authorization_labels":sorted(RevocableGate.COMMANDS),
            "integrated_labels":sorted(INTEGRATED_COMMANDS),"operational_admission":False,
            "candidate_wiring":{
                "active":("research_architecture","continuous_authorization","worst_case_envelope","energy_stop","integrated_research"),
                "historical_full_stack":("system_boundary_replay","energy_stop_stress","system_boundary_audit"),
                "not_in_candidate":"earlier quota/vector/terminal/transport variants remain independently replayable, not replaced by the local integration candidate",
                "default_sdk_changed":False},
            "scope":"catalog of existing families; no refit, selection or default change"}
