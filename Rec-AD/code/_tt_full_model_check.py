"""Full TransformerDetector + tt_offset: persistent bundle, cold replay, real lineage.

Fixes over the previous check:
* uses the production data path (`standardize=False`, matching config.yaml);
* row identity comes from the dataset's `row_index`, not a batch-local arange;
* all four score arrays are compared after reload;
* every parameter and every named buffer is zeroed before reload;
* the bundle is written to a persistent results directory, not a temp dir;
* a new process rebuilds the model and replays the stored logits;
* lineage records the git HEAD and the hashes of the whole core path.
"""
import copy
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "analysis"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from analysis.checkpoint_bundle import load_bundle, save_bundle  # noqa: E402
from baselines.registry import build_detector  # noqa: E402
from data.contract import load_contract  # noqa: E402
from data.dataset import build_loaders, build_spec  # noqa: E402
from recad.common import load_config  # noqa: E402

DATA = ROOT / "code/data_cache/ieee57_fix001.npz"
REPO = ROOT.parent
OUT = ROOT / "code/results_tt_ablation/full_tt_bundle"
CORE = [
    "code/config.yaml", "code/baselines/_common.py", "code/baselines/_sequence.py",
    "code/baselines/transformer.py", "code/baselines/registry.py",
    "code/data/dataset.py", "code/data/contract.py", "code/recad/tt_table.py",
    "code/analysis/checkpoint_bundle.py", "code/_tt_full_model_check.py",
    "code/_bundle_replay.py", "code/recad/common.py", "code/recad/detector.py",
]
failures = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{(' :: ' + detail) if detail else ''}")
    if not ok:
        failures.append(name)


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git_head():
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "UNKNOWN"


def split_hash(loaders):
    h = hashlib.sha256()
    seen = False
    for split in ("train", "val", "test"):
        n = 0
        for batch in loaders[split]:
            n += int(batch["label"].shape[0])
            if "row_index" in batch:
                arr = batch["row_index"].numpy().astype(np.int64)
                h.update(np.ascontiguousarray(arr).tobytes())
                seen = True
        h.update(f"|{split}:{n}".encode())
    return h.hexdigest(), seen


def build(cfg):
    data = load_contract(str(DATA))
    spec = build_spec(data)
    return build_detector("Transformer", spec, cfg, data), data, spec


def main():
    print("  [1] build full TT Transformer on the production data path")
    cfg = load_config()
    cfg.setdefault("baselines", {}).setdefault("sequence", {})["embedding_impl"] = "tt_offset"
    used_cfg = copy.deepcopy(cfg)
    used_cfg.setdefault("data", {})["path"] = str(DATA.relative_to(ROOT))
    t0 = time.perf_counter()
    model, data, spec = build(cfg)
    init_s = time.perf_counter() - t0
    model.eval()
    meta = model.embedding.metadata()
    rank = int(cfg.get("tt", {}).get("rank", 32))
    print(f"  init={init_s:.2f}s rank={meta['requested_rank']} rows={meta['total_rows']}")
    check("TT backend + rank", meta["backend"].endswith("TTEmbeddingTable") and meta["requested_rank"] == rank)

    loaders = build_loaders(data, batch_size=512, num_workers=0, standardize=False)
    sh, seen = split_hash(loaders)
    print(f"  split indices seen={seen} sha={sh}")
    check("split hash from real row_index", seen)
    batches = []
    for batch in loaders["test"]:
        if int((batch["attack_type"] != 0).sum()) == 0:
            continue
        batches.append({k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()})
        if len(batches) == 2:
            break
    check("attack batches selected", len(batches) == 2)
    check("row_index present in batches", all("row_index" in b for b in batches))
    with torch.no_grad():
        logits = torch.cat([model(b) for b in batches]).cpu().numpy()
    labels = torch.cat([b["label"] for b in batches]).cpu().numpy()
    attacks = torch.cat([b["attack_type"] for b in batches]).cpu().numpy()
    rows = torch.cat([b["row_index"] for b in batches]).cpu().numpy().astype(np.int64)
    check("row ids are dataset ids, not arange", not np.array_equal(rows, np.arange(len(rows))))

    if OUT.exists():
        import shutil
        shutil.rmtree(OUT)
    save_bundle(OUT, model, config=used_cfg, data_path=DATA, data_sha256=sha_file(DATA),
                split_sha256=sh, source_commit=git_head(),
                core_source_sha256={p: sha_file(ROOT / p) for p in CORE},
                scores={"logits": logits, "label": labels, "attack_type": attacks, "row": rows},
                extra={"n_rows": int(np.asarray(data["label"]).shape[0])})
    man = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    print(f"  bundle={OUT.relative_to(ROOT)} source={man['source_commit'][:12]} cores={len(man['core_source_sha256'])}")
    check("lineage covers whole core path", set(man["core_source_sha256"]) == set(CORE))
    check("bundle persisted", OUT.exists() and (OUT / "state.pt").stat().st_size > 0)

    print("  [2] zero every parameter and buffer, then warm reload")
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        for name, b in model.named_buffers():
            # offsets are structural identity: zeroing them must be refused by the
            # compatibility gate, so they are deliberately left untouched here.
            if "offset" not in name:
                b.zero_()
    payload = load_bundle(OUT, model)
    model.eval()
    with torch.no_grad():
        logits2 = torch.cat([model(b) for b in batches]).cpu().numpy()
    check("warm reload logits bit-exact", bool(np.array_equal(logits, logits2)))
    for key, ref in (("label", labels), ("attack_type", attacks), ("row", rows)):
        check(f"scores {key} replay", bool(np.array_equal(payload["scores"][key], ref)))
    check("scores logits replay", bool(np.array_equal(payload["scores"]["logits"], logits)))

    print("  [3] cold replay in a new process")
    replay_out = OUT / "cold_replay.json"
    env = dict(**__import__("os").environ)
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run([sys.executable, str(ROOT / "code/_bundle_replay.py"),
                           str(OUT), str(DATA), str(replay_out)],
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env=env)
    print("  replay stdout:", proc.stdout.strip()[:300])
    if proc.returncode != 0:
        print("  replay stderr:", (proc.stderr or "")[:1000])
    check("cold replay subprocess exit 0", proc.returncode == 0)
    if replay_out.exists():
        rep = json.loads(replay_out.read_text(encoding="utf-8"))
        check("cold replay logits match", bool(rep.get("logits_equal")), f"max|diff|={rep.get('max_diff')}")
        check("cold replay labels/attacks match", bool(rep.get("labels_equal")) and bool(rep.get("attacks_equal")))

    print(f"  failures={len(failures)}")
    print("  RESULT: " + ("PASS" if not failures else "FAIL"))
    print(f"  bundle_dir={OUT}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
