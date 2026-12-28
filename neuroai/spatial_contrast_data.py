"""v7.1 pinned, physical-channel extracts with explicit run/batch and cue clocks."""
from pathlib import Path
from urllib.request import urlopen
import json
import shutil
import numpy as np
from scipy.io import loadmat
from . import physio_trajectory_data as td, same_phase_data as sd, ocular_correction as oc
from .spatial_ocular_benchmark import sha_file
from .delayed_intent_benchmark import lock

CACHE = Path("data/spatial_v71/features")
ZHOU_ROOT = Path("data/spatial_v71/zhou")
ZHOU_BASE = "https://data.nemar.org/nm000115/v1.0.0"
SCHEMA = "spatial-v71-postsymbol-scherer-run-balanced-v1"

def batch_indices(starts, fs, gap_seconds, count, labels, expected, allow_partial=False):
    """Accept only detectable chronological blocks with the documented class balance."""
    starts = np.asarray(starts, int)
    labels = np.asarray(labels)
    if len(starts) != len(labels) or not len(starts) or np.any(np.diff(starts) <= 0):
        raise ValueError("invalid batch chronology")
    batches = np.r_[0, np.cumsum(np.diff(starts) > gap_seconds * fs)]
    for b in np.unique(batches):
        z = labels[batches == b]
        counts = dict(zip(*np.unique(z, return_counts=True)))
        if (not allow_partial and (len(z)!=count or counts!=expected)) or (allow_partial and (len(z)>count or any(k not in expected or v>expected[k] for k,v in counts.items()))):
            raise ValueError("batch boundary or task balance not verified")
    return batches

def posterior(raw, starts):
    """O1/O2 physical power as an independent visual-area control, not a command feature."""
    names = {k.upper(): k for k in raw.ch_names}
    fs = int(raw.info["sfreq"])
    p = np.full((len(starts), 2, 12), np.nan, np.float32)
    for i, name in enumerate(("O1", "O2")):
        if name in names:
            x = raw.get_data(picks=[names[name]]) * 1e6
            v = oc.center(oc.windows(x, np.asarray(starts), fs))
            from scipy.signal import resample_poly
            g = np.gcd(fs, 250)
            v = resample_poly(v, 250 // g, fs // g, axis=2, padtype="line")
            a = oc.power(v, 250, False)[:, :, 0]
            p[:, i] = np.log(np.maximum(a, 1e-12))
    return p.reshape(len(starts), -1)

def enrich(r, batch, slot, record, posterior_power, cue_phase):
    n = len(r["y"])
    r["record"] = np.asarray(record)
    r["batch"] = np.asarray(batch)
    r["slot"] = np.asarray(slot, float)
    r["posterior"] = np.asarray(posterior_power, np.float32)
    r["cue_phase"] = np.full(n, cue_phase)
    return r

def scherer(p, root=sd.ROOT, prepare=False):
    """Published cue [3,4.25)s; four *later* windows [5,9)s.
    Reference [1,3)s during pre-cue fixation, not the v7.0 pre-trial ITI.
    Recover actual recorded run gaps and verify all 25-task runs.
    """
    import mne
    path, row = sd.source(p, root, prepare)
    blocks = np.atleast_1d(loadmat(path, variable_names=["data"], squeeze_me=True, struct_as_record=False)["data"])
    if len(blocks) != 2:
        raise ValueError("Scherer two dates expected")
    for day, b in enumerate(blocks):
        fs = int(b.fs); x = np.asarray(b.X)
        names, canon = sd.semantic_classes(b.classes)
        t = np.asarray(b.trial, int) - 1; y = np.asarray(b.y, int)
        if fs != 256 or x.shape[1] != len(sd.CHANNELS) or not np.isin(y, range(1, 6)).all():
            raise ValueError("Scherer clock/montage/labels")
        run = batch_indices(t, fs, 20, 25, y, {i: 5 for i in range(1, 6)})
        if np.any(t < 0) or np.any(t + 10*fs > np.r_[t[1:], len(x)]):
            raise ValueError("Scherer recorded trial duration")
        tr = np.repeat(np.arange(len(t)), 4); ph = np.tile(np.arange(4), len(t))
        kind = np.asarray(canon)[y[tr]-1]; labels = np.where(kind == "hand", 2, 0)
        starts = t[tr] + (5 + ph)*fs; anchors = t[tr] + 3*fs
        raw = mne.io.RawArray(x.T * 1e-6, mne.create_info(list(sd.CHANNELS), fs, "eeg"), verbose="ERROR")
        try:
            r = td.extract(raw, starts, labels, kind, tr, ph, p, day, "scherer", anchors=anchors)
            post = posterior(raw, starts)
        finally:
            raw.close()
        keys = np.array([f"scherer-{p}-{day}-run-{k}" for k in run[tr]])
        r = enrich(r, keys, (tr % 25)/25, keys, post, "post_symbol_fixation")
        art = np.atleast_1d(getattr(b, "artifacts", np.zeros(len(t), int)))
        if len(art) != len(t) or not np.isin(art, [0, 1]).all():
            raise ValueError("Scherer artifact flags")
        for k in r:
            if r[k].dtype.kind == "f" and k not in ("start", "reference_end", "slot"):
                r[k][art[tr] != 0] = np.nan
        yield day, r, dict(schema=SCHEMA, dataset=sd.DS, version=sd.VER, source=row["path"],
            checksum=row["checksum"], person=p, session=day, trials=len(t), runs=int(run.max()+1),
            original_classes=names, artifact_flags_present=hasattr(b, "artifacts"), artifact_trials=int(art.sum()))

def bnci(p, day, oldcache=td.CACHE, prepare=False):
    """Reuse verified v7.0 BNCI physical power; retained same-run class mixture.
    Cue-relative [0,4)s windows include the initial symbol; no claim same cue.
    """
    r, m = td.cache_one("bnci", p, day, oldcache, prepare)
    rec = r["record"].copy()
    for k in np.unique(rec):
        q = rec == k
        tasks, counts = np.unique(r["task"][q], return_counts=True)
        if len(tasks) != 4 or set(tasks) != {"left", "right", "feet", "tongue"} or not np.all(counts == 48):
            raise ValueError("BNCI same-run balance not verified")
    # First half of the legacy cognitive group consists of log powers, 12 bins x 6 electrodes.
    post = r["abs_cognitive"][:, :72].reshape(-1, 12, 6)[:, :, 4:6].transpose(0, 2, 1).reshape(-1, 24)
    r = enrich(r, rec, (r["trial"] % 100)/48, rec, post, "initial_and_post_symbol")
    return r, dict(m, schema=SCHEMA, inherited_schema=m["schema"])

def zhou_manifest(root, prepare):
    f = Path(root)/"manifest.json"
    if not f.exists():
        if not prepare: raise FileNotFoundError(f)
        f.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(ZHOU_BASE+"/manifest.json", timeout=60) as z: f.write_bytes(z.read())
    return {r["path"]: r for r in json.loads(f.read_text())}

def zhou_fetch(root, row, prepare):
    if row["bytes_url"] != ZHOU_BASE+"/"+row["path"]: raise ValueError("unpinned Zhou source")
    f = Path(root)/"raw"/row["path"]
    if not f.exists():
        if not prepare: raise FileNotFoundError(f)
        f.parent.mkdir(parents=True, exist_ok=True); tmp = f.with_suffix(f.suffix+".part")
        with urlopen(row["bytes_url"], timeout=240) as o, tmp.open("wb") as w: shutil.copyfileobj(o, w, 2**20)
        sha_file(tmp, row); tmp.replace(f)
    sha_file(f, row)
    return f

def zhou(p, day, run, root=ZHOU_ROOT, prepare=False):
    import mne
    import pandas as pd
    stem = f"sub-{p}/ses-{day}/eeg/sub-{p}_ses-{day}_task-imagery_run-{run}"
    m = zhou_manifest(root, prepare)
    suff = ("_eeg.edf", "_events.tsv", "_channels.tsv", "_eeg.json", "_events.json")
    f = {s: zhou_fetch(root, m[stem+s], prepare) for s in suff}
    raw = mne.io.read_raw_edf(f["_eeg.edf"], preload=True, verbose="ERROR")
    try:
        ch = pd.read_csv(f["_channels.tsv"], sep="\t")
        meta = json.loads(f["_eeg.json"].read_text())
        ev = pd.read_csv(f["_events.tsv"], sep="\t")
        fs = int(raw.info["sfreq"])
        if fs != 250 or meta["SamplingFrequency"] != fs or list(ch.name) != raw.ch_names or not set(td.CENTRAL).issubset(raw.ch_names):
            raise ValueError("Zhou montage/clock")
        code = {"left_hand":2, "right_hand":3, "feet":1}
        if not 60<=len(ev)<=90 or set(ev.trial_type)!=set(code) or not np.array_equal(ev.trial_type.map(code),ev.value) or not np.allclose(ev.duration,5):
            raise ValueError("Zhou event schema")
        t = np.asarray(ev["sample"], int)
        if not np.array_equal(np.rint(ev.onset*fs).astype(int), t) or np.any(np.diff(t)<9*fs) or np.any(t+5*fs>np.r_[t[1:],raw.n_times]):
            raise ValueError("Zhou cue timing")
        # Detect inter-block gaps; these source runs use 15 balanced trials per sub-block
        # in the observed data, with recorded partial/extra blocks. Preserve incomplete
        # and single-class blocks in the denominator, never invent absent trials.
        batch = batch_indices(t, fs, 20, 15, ev.value.to_numpy(), {1:5,2:5,3:5},allow_partial=True)
        tr = np.repeat(np.arange(len(t)),4); ph = np.tile(np.arange(4),len(t))
        typ = ev.trial_type.to_numpy()[tr]; labels = np.where(typ=="left_hand",1,np.where(typ=="right_hand",2,0))
        kind = np.where(labels>0,"hand","feet"); starts=t[tr]+(1+ph)*fs
        r=td.extract(raw,starts,labels,kind,tr,ph,p,day,"zhou",anchors=t[tr])
        pp=posterior(raw,starts)
        rec=np.full(len(tr),f"zhou-{p}-{day}-{run}")
        batches=np.array([f"{rec[0]}-block-{b}" for b in batch[tr]])
        slot=np.zeros(len(t))
        for b in np.unique(batch):slot[batch==b]=np.arange((batch==b).sum())/15
        r=enrich(r,batches,slot[tr],rec,pp,"arrow_present")
    finally:
        raw.close()
    return r,dict(schema=SCHEMA,dataset="nm000115",version="v1.0.0",person=p,session=day,run=run,trials=len(t),subblocks=int(batch.max()+1),
        batch_sizes=[int((batch==b).sum()) for b in np.unique(batch)],
        source={s:m[stem+s]["checksum"] for s in suff})

def cached(domain,p,day,run=None,cache=CACHE,oldcache=td.CACHE,zhou_root=ZHOU_ROOT,prepare=False):
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    f=cache/f"{domain}-{p}-{day}{'' if run is None else '-'+str(run)}.npz"
    def write(path,r,m):
        np.savez_compressed(path,**r);lock(path.with_suffix(".json"),m)
    if not f.exists() or not f.with_suffix(".json").exists():
        if domain=="scherer":
            for dd,r,m in scherer(p,prepare=prepare):write(cache/f"scherer-{p}-{dd}.npz",r,m)
        else:
            r,m=bnci(p,day,oldcache,prepare) if domain=="bnci" else zhou(p,day,run,zhou_root,prepare)
            write(f,r,m)
        print("EXTRACT",domain,p,day,run,flush=True)
    m=json.loads(f.with_suffix(".json").read_text())
    if m["schema"]!=SCHEMA:raise ValueError("cache schema")
    with np.load(f,allow_pickle=False) as z:r={k:z[k] for k in z.files}
    return r,m
