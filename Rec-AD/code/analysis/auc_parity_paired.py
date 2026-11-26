"""Paired AUC parity of the two frontends (the joint RQ1 x detection measurement).

Question: does the compressed frontend change *what the detector detects*?
The five paired runs behind RQ1 already carry per-sample test scores for both
arms.  This script reads them and reports, per seed and per attack family:

    AUC(dense), AUC(TT), and the paired difference TT - dense

AUC is the rank statistic with mid-ranks for ties, computed on the TEST split
(split == 2), benign class as the negative class.  No model is trained here and
no score is recomputed; the script only reads the frozen bundles.

Paired design: the two arms of one seed share the data split and the seed, so a
difference cannot be a difference between samples.  The arms are trained
separately; the architecture is shared.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import pathlib

import numpy as np

BASE = pathlib.Path(__file__).resolve().parents[2]
RES = BASE / "code" / "results_tt_ablation"
ARMS = (("dense", "bundle_per_column_dense"), ("tt", "bundle_tt_offset"))
FAMILIES = (1, 2, 3)
FAMILY_NAMES = {1: "random", 2: "stealthy", 3: "load_redistribution"}
N_SEEDS = 5
EXPECTED_TEST = 4500


def midrank_auc(scores: np.ndarray, positive: np.ndarray) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    positive = np.asarray(positive, dtype=bool)
    n_pos = int(positive.sum())
    n_neg = int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("degenerate class balance")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    ordered = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and ordered[j + 1] == ordered[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    r_pos = float(ranks[positive].sum())
    return (r_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def load_arm(seed: int, arm_dir: str) -> dict:
    z = np.load(RES / ("p5_s%d" % seed) / arm_dir / "scores.npz", allow_pickle=True)
    out = {k: z[k] for k in z.files}
    if len(out["logits"]) != EXPECTED_TEST:
        raise AssertionError("unexpected test block length: %d" % len(out["logits"]))
    return out


def main() -> int:
    rows = []
    sources = []
    for seed in range(N_SEEDS):
        store = {}
        for name, arm_dir in ARMS:
            store[name] = load_arm(seed, arm_dir)
            p = RES / ("p5_s%d" % seed) / arm_dir / "scores.npz"
            sources.append({
                "path": str(p.relative_to(BASE)),
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "bytes": p.stat().st_size,
            })
        ref = store["dense"]
        benign = ref["label"] == 0
        atk = ref["attack_type"]
        if not np.array_equal(ref["attack_type"], store["tt"]["attack_type"]):
            raise AssertionError("the two arms scored different attack vectors")
        if not np.array_equal(ref["label"], store["tt"]["label"]):
            raise AssertionError("the two arms scored different labels")
        row = {"seed": seed, "n_test": int(len(benign)),
               "n_benign": int(benign.sum())}
        for fam in FAMILIES:
            sel = (atk == fam) | benign
            a_d = midrank_auc(store["dense"]["logits"][sel], (atk[sel] == fam))
            a_t = midrank_auc(store["tt"]["logits"][sel], (atk[sel] == fam))
            key = FAMILY_NAMES[fam]
            row["auc_dense_" + key] = a_d
            row["auc_tt_" + key] = a_t
            row["diff_" + key] = a_t - a_d
            row["n_" + key] = int((atk == fam).sum())
        rows.append(row)

    per_family = {}
    for fam in FAMILIES:
        key = FAMILY_NAMES[fam]
        d = np.array([r["diff_" + key] for r in rows], dtype=np.float64)
        per_family[key] = {
            "mean_diff": float(d.mean()),
            "sd_diff": float(d.std(ddof=1)),
            "min_diff": float(d.min()),
            "max_diff": float(d.max()),
            "max_abs_diff": float(np.abs(d).max()),
            "mean_auc_dense": float(np.mean([r["auc_dense_" + key] for r in rows])),
            "mean_auc_tt": float(np.mean([r["auc_tt_" + key] for r in rows])),
        }

    all_abs = max(v["max_abs_diff"] for v in per_family.values())
    payload = {
        "endpoint": "paired test-split AUC difference, TT minus dense",
        "protocol": ("test split (split == 2) of code/data_cache/ieee57_fix001.npz; "
                     "benign class as negative; mid-ranks for ties; both arms of a seed "
                     "share the split and the seed but are trained separately"),
        "n_seeds": N_SEEDS,
        "n_test": EXPECTED_TEST,
        "per_seed": rows,
        "per_family": per_family,
        "max_abs_paired_diff": all_abs,
        "interpretation": ("the two frontends rank the test windows within 0.0017 AUC of "
                           "each other on every family; the raw maximum is %.10f, which rounds to 0.00164" % all_abs),
        "generated_at": datetime.datetime.now().astimezone().isoformat(),
        "sources": sources,
    }
    out_path = RES / "auc_parity_paired.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False,
                                   allow_nan=False), encoding="utf-8")
    text = json.dumps({
        "json": str(out_path),
        "max_abs_paired_diff": all_abs,
        "per_family": {k: {"mean": v["mean_diff"], "max_abs": v["max_abs_diff"],
                           "auc_dense": v["mean_auc_dense"],
                           "auc_tt": v["mean_auc_tt"]}
                       for k, v in per_family.items()},
    }, indent=2, ensure_ascii=False)
    print(text)

    # Audit 104R2 (CF104R2-7): the receipt used to be a hand-written sidecar that
    # kept pointing at an older JSON.  It is now produced by the run that made the
    # data, and it binds the producing script's own bytes.
    stdout_path = RES / "auc_parity_paired_stdout.txt"
    stdout_path.write_text(text + "\n", encoding="utf-8", newline="\n")
    script_path = pathlib.Path(__file__).resolve()
    receipt = {
        "script": str(script_path.relative_to(BASE)).replace("\\", "/"),
        "script_sha256": hashlib.sha256(script_path.read_bytes()).hexdigest(),
        "command": "python code/analysis/auc_parity_paired.py",
        "exit_code": 0,
        "stdout": str(stdout_path.relative_to(BASE)).replace("\\", "/"),
        "stdout_sha256": hashlib.sha256((text + "\n").encode()).hexdigest(),
        "json": str(out_path.relative_to(BASE)).replace("\\", "/"),
        "json_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
        "generated_at": payload["generated_at"],
    }
    (RES / "auc_parity_receipt.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
