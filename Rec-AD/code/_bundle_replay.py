"""Cold replay: new process loads a persisted bundle and recomputes the stored logits."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "analysis"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from analysis.checkpoint_bundle import load_bundle  # noqa: E402
from baselines.registry import build_detector  # noqa: E402
from data.contract import load_contract  # noqa: E402
from data.dataset import build_loaders, build_spec  # noqa: E402
from recad.common import load_config  # noqa: E402


def main() -> int:
    bundle, data_path, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    cfg = load_config()
    cfg.setdefault("baselines", {}).setdefault("sequence", {})["embedding_impl"] = "tt_offset"
    data = load_contract(str(data_path))
    model = build_detector("Transformer", build_spec(data), cfg, data)
    model.eval()
    payload = load_bundle(bundle, model)
    loaders = build_loaders(data, batch_size=512, num_workers=0, standardize=False)
    batches = []
    for batch in loaders["test"]:
        if int((batch["attack_type"] != 0).sum()) == 0:
            continue
        batches.append({k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()})
        if len(batches) == 2:
            break
    with torch.no_grad():
        logits = torch.cat([model(b) for b in batches]).cpu().numpy()
    stored = payload["scores"]["logits"]
    rows = torch.cat([b["row_index"] for b in batches]).cpu().numpy().astype(np.int64)
    report = {
        "logits_equal": bool(np.array_equal(logits, stored)),
        "max_diff": float(np.max(np.abs(logits - stored))),
        "rows_equal": bool(np.array_equal(rows, payload["scores"]["row"])),
        "labels_equal": bool(np.array_equal(
            np.concatenate([b["label"].numpy() for b in batches]), payload["scores"]["label"])),
        "attacks_equal": bool(np.array_equal(
            np.concatenate([b["attack_type"].numpy() for b in batches]),
            payload["scores"]["attack_type"])),
        "bundled_source_commit": payload["manifest"].get("source_commit"),
        "bundle_manifest_sha256": __import__("hashlib").sha256(
            (bundle / "manifest.json").read_bytes()).hexdigest(),
    }
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"  replay logits_equal={report['logits_equal']} rows_equal={report['rows_equal']}")
    ok = all(report[k] for k in ("logits_equal", "rows_equal", "labels_equal", "attacks_equal"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
