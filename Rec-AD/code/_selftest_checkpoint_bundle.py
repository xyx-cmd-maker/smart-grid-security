"""Checkpoint-bundle self-test on a real Transformer plus a TT frontend wrapper.

Part A uses the real IEEE-57 contract and a real TransformerDetector (dense arm),
saves a bundle with test logits, reloads into a fresh model and requires bit-exact
logits. Part B exercises the TT frontend on small cardinalities (the IEEE-57 TT init
performs a TT-SVD of a 1M-row table, which is the measured 426-486x cost and is not
appropriate for a unit test), and requires the same exact reload plus a rejection of
incompatible metadata.

Run: python code/_selftest_checkpoint_bundle.py
Exit 0 = all checks passed.
"""
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "analysis"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from analysis.checkpoint_bundle import load_bundle, save_bundle  # noqa: E402
from baselines._common import ColumnOffsetFrontend  # noqa: E402
from baselines.registry import build_detector  # noqa: E402
from data.contract import load_contract  # noqa: E402
from data.dataset import build_loaders, build_spec  # noqa: E402
from recad.common import load_config  # noqa: E402

DATA = ROOT / "code/data_cache/ieee57_fix001.npz"
failures = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{(' :: ' + detail) if detail else ''}")
    if not ok:
        failures.append(name)


class Wrapper(nn.Module):
    def __init__(self, cards, dim, impl):
        super().__init__()
        self.embedding = ColumnOffsetFrontend(cards, dim, impl=impl, rank=4)
        self.head = nn.Linear(dim, 1)

    def forward(self, sparse):
        return self.head(self.embedding(sparse)).squeeze(-1)


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="recad-bundle-"))
    try:
        # ---------------- Part A: real Transformer, dense arm ----------------
        print("  [A] real IEEE-57 Transformer (dense arm)")
        cfg = load_config()
        cfg.setdefault("baselines", {}).setdefault("sequence", {})["embedding_impl"] = "per_column_dense"
        data = load_contract(str(DATA))
        spec = build_spec(data)
        model = build_detector("Transformer", spec, cfg, data)
        model.eval()
        loaders = build_loaders(data, batch_size=512, num_workers=0)
        batches = []
        for i, batch in enumerate(loaders["test"]):
            batches.append({k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()})
            if i == 1:
                break
        with torch.no_grad():
            logits = torch.cat([model(b) for b in batches]).cpu().numpy()
        labels = torch.cat([b["label"] for b in batches]).cpu().numpy()
        attacks = torch.cat([b["attack_type"] for b in batches]).cpu().numpy()
        rows = np.arange(len(logits))
        info = save_bundle(
            tmp / "bundleA", model, config={"embedding_impl": "per_column_dense"},
            data_path=DATA, data_sha256=None, split_sha256=None,
            scores={"logits": logits, "label": labels, "attack_type": attacks, "row": rows},
        )
        print(f"  bundleA manifest={info['manifest_sha256'][:12]} files={sorted(info['files'])}")
        model2 = build_detector("Transformer", spec, cfg, data)
        payload = load_bundle(tmp / "bundleA", model2)
        model2.eval()
        with torch.no_grad():
            logits2 = torch.cat([model2(b) for b in batches]).cpu().numpy()
        check("A bunde reload bit-exact", bool(np.array_equal(logits, logits2)),
              f"max|diff|={float(np.max(np.abs(logits - logits2))):.2e}")
        check("A scores replay shape", payload["scores"]["logits"].shape == logits.shape,
              str(payload["scores"]["logits"].shape))
        check("A frontend metadata present", payload["manifest"]["frontend"] is not None)

        # ---------------- Part B: TT wrapper on small cards ----------------
        print("  [B] TT frontend wrapper (small cards)")
        cards = [30, 20, 10, 40]
        torch.manual_seed(0)
        w = Wrapper(cards, 16, "tt")
        x = torch.stack([torch.randint(0, c, (64,)) for c in cards], dim=1)
        w.eval()
        with torch.no_grad():
            y = w(x).numpy()
        save_bundle(tmp / "bundleB", w, config={"impl": "tt"}, scores={"y": y})
        w2 = Wrapper(cards, 16, "tt")
        load_bundle(tmp / "bundleB", w2)
        w2.eval()
        with torch.no_grad():
            y2 = w2(x).numpy()
        check("B TT reload bit-exact", bool(np.array_equal(y, y2)),
              f"max|diff|={float(np.max(np.abs(y - y2))):.2e}")

        # incompatible metadata must be refused
        man = tmp / "bundleB" / "manifest.json"
        import json
        raw = json.loads(man.read_text(encoding="utf-8"))
        raw["frontend"]["requested_rank"] = 99
        bad = tmp / "bundleBad"
        shutil.copytree(tmp / "bundleB", bad)
        (bad / "manifest.json").write_text(json.dumps(raw), encoding="utf-8")
        w3 = Wrapper(cards, 16, "tt")
        try:
            load_bundle(bad, w3, verify_files=False)
            check("B rejects incompatible frontend", False)
        except ValueError:
            check("B rejects incompatible frontend", True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"  failures={len(failures)}")
    print("  RESULT: " + ("PASS" if not failures else "FAIL"))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
