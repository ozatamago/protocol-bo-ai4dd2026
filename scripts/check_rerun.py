"""Compare re-run records with the original run records, array by array.

usage: python compare_npz.py <original_dir> <rerun_dir>
Both directories hold rep_XXXX.npz files (same layout). For every file present in
<rerun_dir>, every array is compared with the original: exact equality (bitwise for
floats, NaN == NaN) and, if not exact, the max absolute difference. Arrays whose
name suggests wall-clock time are reported but do not count as a mismatch.
"""
import sys
from pathlib import Path
import numpy as np

TIMING = ("wall", "time", "elapsed", "seconds", "duration")
orig_dir, new_dir = Path(sys.argv[1]), Path(sys.argv[2])
all_ok = True
for new in sorted(new_dir.glob("rep_*.npz")):
    old = orig_dir / new.name
    if not old.exists():
        print(f"[MISSING ORIGINAL] {old}"); all_ok = False; continue
    a, b = np.load(old, allow_pickle=True), np.load(new, allow_pickle=True)
    keys = sorted(set(a.files) | set(b.files))
    bad, timing_diff, extra = [], [], []
    for k in keys:
        if k not in b.files:
            bad.append(f"{k}: missing from rerun"); continue
        if k not in a.files:
            extra.append(k); continue
        if k == "config_json":
            continue  # compared separately below
        x, y = a[k], b[k]
        if x.shape != y.shape or x.dtype != y.dtype:
            msg = f"{k}: shape/dtype {x.shape}/{x.dtype} vs {y.shape}/{y.dtype}"
        elif x.dtype.kind in "fc":
            if np.array_equal(x, y, equal_nan=True) and x.tobytes() == y.tobytes():
                continue
            msg = f"{k}: max|diff|={np.nanmax(np.abs(x - y)):.3e}"
        else:
            if np.array_equal(x, y):
                continue
            msg = f"{k}: differs"
        (timing_diff if any(t in k.lower() for t in TIMING) else bad).append(msg)
    import json
    ca, cb = json.loads(str(a["config_json"])), json.loads(str(b["config_json"]))
    cfg = sorted(k for k in set(ca) | set(cb) if ca.get(k) != cb.get(k))
    status = "MATCH" if not bad else "DIFFERS"
    all_ok &= not bad
    print(f"[{status}] {new.name} ({len(keys)} arrays)" + (f"; timing arrays differ: {len(timing_diff)}" if timing_diff else "")
          + (f"; extra arrays in rerun: {len(extra)}" if extra else "") + (f"; config keys differ: {cfg}" if cfg else ""))
    for m in bad[:15]:
        print("    ", m)
print("ALL_MATCH" if all_ok else "SOME_DIFFER")
