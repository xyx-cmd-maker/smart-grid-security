"""Column-wise comparison of `ieee118.npz` against `ieee118_fix001.npz`.

Why this exists
---------------
`fix001` is the train-only sparse-bin refit (EXPERIMENT_LEDGER.md, action D-02). The
question a reader of the paper will ask is not "did the numbers move" but "which
stored arrays moved". If only `sparse` changed, then a detector that reads `dense`
or `window` and never reads `sparse` cannot have been affected, and that is a
structural argument rather than a single-seed observation.

This script answers that question and writes the answer to disk, so the claim is
auditable instead of being a statement in a report. The 14-bus analogue is
`code/_scratch/compare_before_after_14.py`, which compares *metrics*; this one
compares *stored arrays*, because the metric comparison for 118 exists only as a
single-seed pilot.

What it does not do
-------------------
It does not prove that the generator code was identical at the two generation
times. There is no recorded code hash from either run, so that condition stays
open and is recorded as `generator_code_hash_available: false`.

Usage
-----
    python code/analysis/compare_fix001_columns.py            # defaults to 118
    python code/analysis/compare_fix001_columns.py 57
    python code/analysis/compare_fix001_columns.py 300

Writes `code/results/fix001_column_compare_<system>.json`. Read-only with respect
to the two NPZ files: they are opened with `mmap_mode="r"` and compared in row
chunks, which keeps peak memory near one chunk rather than two full arrays.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "code" / "data_cache"
CHUNK = 500

# Which stored array each closed-form detector reads. Asserted from the source,
# not inferred here:
#   code/baselines/bdd.py       reads batch["dense"]   (no `sparse` token in the file)
#   code/baselines/temporal.py  reads batch["window"]  (no `sparse` token in the file)
CLOSED_FORM_INPUTS = {"BDD": ["dense"], "TemporalResidual": ["window"]}


def resolve(system: str) -> tuple[Path, Path, Path]:
    old = CACHE / f"ieee{system}.npz"
    new = CACHE / f"ieee{system}_fix001.npz"
    out = ROOT / "code" / "results" / f"fix001_column_compare_{system}.json"
    return old, new, out


def sha256_of(path: Path) -> str:
    """Hash a large file without loading it whole."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def diff_rows(a, b) -> tuple[int, np.ndarray]:
    """Return (number of differing elements, mask of rows that differ)."""
    changed = np.zeros(a.shape[0], dtype=bool)
    n_diff = 0
    for start in range(0, a.shape[0], CHUNK):
        chunk_a = np.asarray(a[start:start + CHUNK])
        chunk_b = np.asarray(b[start:start + CHUNK])
        if chunk_a.size == 0:
            continue
        if np.array_equal(chunk_a, chunk_b):
            continue
        neq = chunk_a != chunk_b
        # collapse to one flag per row
        if neq.ndim > 1:
            row_flag = neq.reshape(neq.shape[0], -1).any(axis=1)
        else:
            row_flag = neq
        changed[start:start + row_flag.size] |= row_flag
        # element count only for numeric arrays; for strings count rows
        if np.issubdtype(chunk_a.dtype, np.number):
            n_diff += int(neq.sum())
        else:
            n_diff += int(row_flag.sum())
    return n_diff, changed


def main(system: str = "118") -> int:
    OLD, NEW, OUT = resolve(system)
    if not OLD.exists() or not NEW.exists():
        raise SystemExit(f"  cannot compare: missing {OLD} or {NEW}")

    print(f"  old: {OLD.name}  {OLD.stat().st_size:,} B")
    print(f"  new: {NEW.name}  {NEW.stat().st_size:,} B")

    old_sha = sha256_of(OLD)
    new_sha = sha256_of(NEW)
    print(f"  sha256 old: {old_sha}")
    print(f"  sha256 new: {new_sha}")

    za = np.load(OLD, mmap_mode="r", allow_pickle=False)
    zb = np.load(NEW, mmap_mode="r", allow_pickle=False)

    keys_old = list(za.keys())
    keys_new = list(zb.keys())

    arrays: dict[str, dict] = {}
    print("\n" + "=" * 90)
    print(f"  {'array':<14}{'shape':<22}{'dtype':<12}{'n_diff':>10}{'n_rows':>10}  verdict")
    print("=" * 90)

    for key in keys_old:
        if key not in zb:
            arrays[key] = {"status": "missing_in_new"}
            print(f"  {key:<14}{'---':<22}{'---':<12}{'---':>10}{'---':>10}  missing in new")
            continue
        a, b = za[key], zb[key]
        if a.shape != b.shape or a.dtype != b.dtype:
            arrays[key] = {
                "status": "shape_or_dtype_differs",
                "shape_old": list(a.shape),
                "shape_new": list(b.shape),
                "dtype_old": str(a.dtype),
                "dtype_new": str(b.dtype),
            }
            print(f"  {key:<14}{str(a.shape):<22}{str(a.dtype):<12}{'---':>10}{'---':>10}  shape/dtype differ")
            continue
        if a.ndim == 0:
            same = a.item() == b.item()
            arrays[key] = {
                "shape": [], "dtype": str(a.dtype),
                "n_diff": 0 if same else 1,
                "n_rows": 0 if same else 1,
                "identical": same,
                "len_old": len(str(a.item())), "len_new": len(str(b.item())),
            }
            print(f"  {key:<14}{'scalar':<22}{str(a.dtype):<12}"
                  f"{0 if same else 1:>10}{0 if same else 1:>10}  "
                  f"{'identical' if same else 'DIFFERS (text length ' + str(len(str(a.item()))) + ' -> ' + str(len(str(b.item()))) + ')'}")
            continue

        n_diff, changed = diff_rows(a, b)
        n_rows = int(changed.sum())
        arrays[key] = {
            "shape": list(a.shape),
            "dtype": str(a.dtype),
            "n_diff": n_diff,
            "n_rows": n_rows,
            "identical": n_diff == 0,
        }
        verdict = "identical" if n_diff == 0 else "DIFFERS"
        print(f"  {key:<14}{str(a.shape):<22}{str(a.dtype):<12}{n_diff:>10,}{n_rows:>10,}  {verdict}")

    # ---- detail for the array that moved: sparse ----
    detail: dict = {}
    if "sparse" in arrays and not arrays["sparse"].get("identical", True):
        A = np.asarray(za["sparse"])
        B = np.asarray(zb["sparse"])
        neq = (A != B).any(axis=1)
        rows = np.nonzero(neq)[0]

        split = np.asarray(za["split"])
        label = np.asarray(za["label"])
        atype = np.asarray(za["attack_type"])

        detail = {
            "changed_rows": int(len(rows)),
            "total_rows": int(A.shape[0]),
            "changed_fraction": float(len(rows) / A.shape[0]),
            "per_column_changed_elements": [int(x) for x in (A != B).sum(axis=0)],
            "by_split": {
                int(s): {
                    "changed": int(((split == s) & neq).sum()),
                    "total": int((split == s).sum()),
                }
                for s in sorted(set(split.tolist()))
            },
            "by_label": {
                int(l): {
                    "changed": int(((label == l) & neq).sum()),
                    "total": int((label == l).sum()),
                }
                for l in sorted(set(label.tolist()))
            },
            "by_attack_type": {
                int(a): {
                    "changed": int(((atype == a) & neq).sum()),
                    "total": int((atype == a).sum()),
                }
                for a in sorted(set(atype.tolist()))
            },
            "unique_values_old": int(len(np.unique(A))),
            "unique_values_new": int(len(np.unique(B))),
            "value_range_old": [int(A.min()), int(A.max())],
            "value_range_new": [int(B.min()), int(B.max())],
        }

        print("\n" + "=" * 90)
        print("  detail for `sparse`")
        print("=" * 90)
        print(f"  changed rows            : {detail['changed_rows']:,} / {detail['total_rows']:,} "
              f"({100 * detail['changed_fraction']:.2f}%)")
        print(f"  per-column changed      : {detail['per_column_changed_elements']}")
        for s, d in detail["by_split"].items():
            pct = 100 * d["changed"] / d["total"] if d["total"] else 0.0
            print(f"  split={s}                 : {d['changed']:>6,} / {d['total']:>6,}  ({pct:5.2f}%)")
        for l, d in detail["by_label"].items():
            pct = 100 * d["changed"] / d["total"] if d["total"] else 0.0
            print(f"  label={l}                 : {d['changed']:>6,} / {d['total']:>6,}  ({pct:5.2f}%)")
        for a, d in detail["by_attack_type"].items():
            pct = 100 * d["changed"] / d["total"] if d["total"] else 0.0
            print(f"  attack_type={a}           : {d['changed']:>6,} / {d['total']:>6,}  ({pct:5.2f}%)")
        print(f"  unique values           : {detail['unique_values_old']:,} -> {detail['unique_values_new']:,}")
        print(f"  value range             : {detail['value_range_old']} -> {detail['value_range_new']}")

    # ---- invariance claims: which stored arrays feed which detector ----
    #
    # These are asserted from the source, not from this script:
    #   code/baselines/bdd.py       reads batch["dense"]        (no `sparse` token in the file)
    #   code/baselines/temporal.py  reads batch["window"]       (no `sparse` token in the file)
    # The script records them so a reader can see which claims the array table supports.
    closed_form_inputs = CLOSED_FORM_INPUTS
    feed_unchanged = {
        name: all(arrays.get(arr, {}).get("identical", False) for arr in arrs)
        for name, arrs in closed_form_inputs.items()
    }

    changed_arrays = [k for k, v in arrays.items() if not v.get("identical", True)]
    unchanged_arrays = [k for k, v in arrays.items() if v.get("identical", False)]

    result = {
        "question": f"which stored arrays changed between ieee{system}.npz and ieee{system}_fix001.npz?",
        "system": system,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "command": f"python code/analysis/compare_fix001_columns.py {system}",
        },
        "files": {
            "old": {"path": str(OLD.relative_to(ROOT)), "bytes": OLD.stat().st_size, "sha256": old_sha},
            "new": {"path": str(NEW.relative_to(ROOT)), "bytes": NEW.stat().st_size, "sha256": new_sha},
        },
        "arrays": arrays,
        "changed_arrays": changed_arrays,
        "unchanged_arrays": unchanged_arrays,
        "detail_sparse": detail,
        "closed_form_inputs": closed_form_inputs,
        "closed_form_inputs_unchanged": feed_unchanged,
        "generator_code_hash_available": False,
        "caveats": [
            "The generator code hash at each generation time is not recorded, so 'the generator was identical' is unproven.",
            f"This comparison covers ieee{system} only; the other systems need their own run of this script.",
            "Array identity shows the inputs did not move; it does not by itself establish anything about detectors that read `sparse`.",
        ],
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("\n" + "=" * 90)
    print(f"  changed arrays   : {changed_arrays or 'none'}")
    print(f"  unchanged arrays : {unchanged_arrays}")
    print(f"  closed-form inputs unchanged: {feed_unchanged}")
    print(f"  written {OUT.relative_to(ROOT)}  ({OUT.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    sys_arg = sys.argv[1] if len(sys.argv) > 1 else "118"
    raise SystemExit(main(sys_arg))
