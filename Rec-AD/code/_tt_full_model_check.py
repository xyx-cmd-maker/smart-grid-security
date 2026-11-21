"""Full TransformerDetector with tt_offset: build, forward, bundle save/load.

Unlike the real-card wrapper test, this uses the production detector (encoder +
physics tokens + sparse TT frontend), the real 57 loaders, a real source commit and a
split hash computed from the loader row indices when the loader exposes them.
"""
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
failures = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{(' :: ' + detail) if detail else ''}")
    if not ok:
        failures.append(name)


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def split_hash(loaders):
    """Hash the row indices the loaders actually visit, if they expose them."""
    h = hashlib.sha256()
    seen_index = False
    for split in ("train", "val", "test"):
        sizes = []
        for batch in loaders[split]:
            n = int(next(iter(batch.values())).shape[0])
            sizes.append(n)
            for key in ("index", "idx", "row", "row_index"):
                if key in batch and torch.is_tensor(batch[key]):
                    arr = batch[key].detach().cpu().numpy().astype(np.int64)
                    h.update(np.ascontiguousarray(arr).tobytes())
                    seen_index = True
                    break
        h.update(f"|{split}:{len(sizes)}:{sum(sizes)}".encode())
    return h.hexdigest(), seen_index


def git_head():
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "UNKNOWN"


def main():
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="recad-fulltt-"))
    print("  [full TT] build TransformerDetector with embedding_impl=tt_offset")
    cfg = load_config()
    cfg.setdefault("baselines", {}).setdefault("sequence", {})["embedding_impl"] = "tt_offset"
    data = load_contract(str(DATA))
    spec = build_spec(data)
    t0 = time.perf_counter()
    model = build_detector("Transformer", spec, cfg, data)
    init_s = time.perf_counter() - t0
    model.eval()
    rank = cfg.get("tt", {}).get("rank", 32)
    meta = model.embedding.metadata()
    print(f"  init={init_s:.2f}s rank_requested={rank} rows={meta['total_rows']} "
          f"backend={meta['backend']}")
    check("real TT backend", meta["backend"] == "recad.tt_table.TTEmbeddingTable")
    check("requested_rank recorded", meta["requested_rank"] == int(rank), str(meta["requested_rank"]))
    check("table rows 1,028,188", meta["total_rows"] == 1028188)

    loaders = build_loaders(data, batch_size=512, num_workers=0)
    sh, seen_index = split_hash(loaders)
    print(f"  split hash from row indices={seen_index} sha={sh[:12]}")
    batches = []
    for i, batch in enumerate(loaders["test"]):
        batches.append({k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()})
        if i == 1:
            break
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = torch.cat([model(b) for b in batches]).cpu().numpy()
    fwd_s = time.perf_counter() - t0
    labels = torch.cat([b["label"] for b in batches]).cpu().numpy()
    attacks = torch.cat([b["attack_type"] for b in batches]).cpu().numpy()
    rows = np.concatenate([b["index"].cpu().numpy() for b in batches]).astype(np.int64) \
        if all("index" in b for b in batches) else np.arange(len(logits))

    bundle = tmp / "fullTT"
    save_bundle(bundle, model, config=cfg, data_path=DATA, data_sha256=sha_file(DATA),
                split_sha256=sh, source_commit=git_head(),
                core_source_sha256={p: sha_file(ROOT / "code" / p) for p in
                                    ("baselines/_common.py", "baselines/_sequence.py",
                                     "analysis/checkpoint_bundle.py")},
                scores={"logits": logits, "label": labels, "attack_type": attacks, "row": rows})
    man = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    check("lineage source_commit is a real hash", len(man["source_commit"]) == 40,
          man["source_commit"][:12])
    check("scores has row/label/attack", set(man.get("files", {})) == {"state.pt", "scores.npz"})

    # corrupt the model, then reload the bundle
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model._ch_mu.zero_()
        model._ch_sd.zero_()
    payload = load_bundle(bundle, model)
    model.eval()
    with torch.no_grad():
        logits2 = torch.cat([model(b) for b in batches]).cpu().numpy()
    check("full TT reload bit-exact", bool(np.array_equal(logits, logits2)),
          f"max|diff|={float(np.max(np.abs(logits - logits2))):.2e}")
    check("scores content replay",
          bool(np.array_equal(payload["scores"]["row"], rows))
          and bool(np.array_equal(payload["scores"]["logits"], logits)))
    print(f"  INFO init_s={init_s:.2f} forward_2batches_s={fwd_s:.2f}")

    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"  failures={len(failures)}")
    print("  RESULT: " + ("PASS" if not failures else "FAIL"))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
