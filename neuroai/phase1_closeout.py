"""Phase I evidence register and opt-in, offline final regression audit."""
from importlib.resources import files
import json
from collections import Counter
from pathlib import Path, PurePosixPath
import re

BASELINE = "9428170737a48686a6a1552a6bc0ac5cdad90010"
VERSION = "10.8.0"
EXPECTED = tuple(f"{major}.{minor}.0" for major in range(11)
                 for minor in range(10) if 1 <= major * 10 + minor <= 107)
STATUSES = {"synthetic_baseline", "code_and_tests_only", "public_aggregate",
            "published_summary", "protocol_or_summary"}


def load_index():
    return json.loads(files("neuroai").joinpath("resources", "phase1_index.json").read_text(encoding="utf-8"))


def validate_index(index):
    """Validate the shipped provenance register, not the empirical claims."""
    if (index.get("schema_version") != 1 or index.get("release") != VERSION
            or index.get("baseline_commit") != BASELINE or index.get("phase") != "I"
            or index.get("status") != "closed_offline_research"
            or index.get("operational_admission") is not False
            or index.get("hardware_validated") is not False):
        raise ValueError("invalid phase metadata or research scope")
    rows = index["versions"]
    if tuple(row["version"] for row in rows) != EXPECTED:
        raise ValueError("version history incomplete or out of order")
    hashes = [row["sha"] for row in rows]
    if (len(set(hashes)) != len(rows) or not all(re.fullmatch(r"[0-9a-f]{40}", h) for h in hashes)
            or hashes[-1] != BASELINE):
        raise ValueError("invalid or duplicate version commit")
    for row in rows:
        if row["evidence"] not in STATUSES or not row["sources"]:
            raise ValueError("missing evidence disposition")
        for source in row["sources"]:
            path = PurePosixPath(source["path"])
            if (not path.parts or path.is_absolute() or ".." in path.parts
                    or not re.fullmatch(r"[0-9a-f]{40}", source["git_blob_sha"])):
                raise ValueError("invalid source provenance")
    return dict(Counter(row["evidence"] for row in rows))


def summary():
    index = load_index()
    return {"version": VERSION, "phase": "I", "status": index["status"],
            "baseline_commit": BASELINE, "indexed_versions": len(index["versions"]),
            "evidence_dispositions": validate_index(index),
            "new_eeg_fit": False, "hardware_validated": False,
            "operational_admission": False,
            "scope": "offline research closeout; no claim of neural authorization or device safety"}


def audit(*, historical_dir=None, previous_integration=None):
    """Recompute finite v10.7 contract cases; optionally compare archived JSONs."""
    from .integration_audit import audit as integration, verify_history
    result = integration()
    if historical_dir is not None:
        result["historical_verification"] = verify_history(historical_dir)
    verification = {"compared": False}
    if previous_integration is not None:
        import hashlib
        raw = Path(previous_integration).read_bytes()
        prior = json.loads(raw)
        if json.loads(json.dumps(result)) != prior:
            raise AssertionError("v10.7 integration regression or mismatched reference/scope")
        verification = {"compared": True, "matched": True,
                        "reference_sha256": hashlib.sha256(raw).hexdigest()}
    return {"summary": summary(), "integration": result,
            "previous_integration_verification": verification,
            "operational_admission": False, "hardware_validated": False}
