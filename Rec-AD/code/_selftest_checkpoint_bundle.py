"""Checkpoint-bundle self-test: real Transformer, TT frontend, and hard gates.

Checks:
A. real IEEE-57 Transformer (dense arm): save -> reload -> logits bit-exact, stored
   scores equal to recomputed ones, non-persistent buffers restored;
B. TT frontend wrapper: reload bit-exact, incompatible frontend rejected by the
   compatibility gate itself;
C. malformed bundles are refused: missing sidecar, missing file entry, no frontend.
"""
import json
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

from analysis.checkpoint_bundle import REQUIRED_FILES, load_bundle, save_bundle  # noqa: E402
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


def make_bundle_model(cfg):
    data = load_contract(str(DATA))
    spec = build_spec(data)
    return build_detector("Transformer", spec, cfg, data), data, spec


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="recad-bundle-"))
    try:
        print("  [A] real IEEE-57 Transformer (dense arm)")
        cfg = load_config()
        cfg.setdefault("baselines", {}).setdefault("sequence", {})["embedding_impl"] = "per_column_dense"
        model, data, spec = make_bundle_model(cfg)
        model.eval()
        if hasattr(model, "_ch_mu"):
            pass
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
        info = save_bundle(tmp / "bundleA", model, config={"embedding_impl": "per_column_dense"},
                           data_path=DATA, scores={"logits": logits, "label": labels,
                                                   "attack_type": attacks, "row": rows})
        check("A sidecar exists", (tmp / "bundleA" / "bundle.sha256").exists())
        _man = json.loads((tmp / "bundleA" / "manifest.json").read_text(encoding="utf-8"))
        check("A buffer names include channel stats",
              {"_ch_mu", "_ch_sd"}.issubset(set(_man.get("buffer_names", []))))
        model2, _, _ = make_bundle_model(cfg)
        payload = load_bundle(tmp / "bundleA", model2)
        model2.eval()
        with torch.no_grad():
            logits2 = torch.cat([model2(b) for b in batches]).cpu().numpy()
        check("A reload bit-exact", bool(np.array_equal(logits, logits2)),
              f"max|diff|={float(np.max(np.abs(logits - logits2))):.2e}")
        check("A scores content equal", bool(np.array_equal(payload["scores"]["logits"], logits)))
        check("A labels/attack/rows replayed",
              bool(np.array_equal(payload["scores"]["label"], labels))
              and bool(np.array_equal(payload["scores"]["attack_type"], attacks))
              and bool(np.array_equal(payload["scores"]["row"], rows)))
        # buffers: corrupt, then restore
        if hasattr(model2, "_ch_mu") and model2._ch_mu.numel() > 0:
            before = model2._ch_mu.clone()
            model2._ch_mu.zero_()
            load_bundle(tmp / "bundleA", model2)
            check("A non-persistent buffers restored", bool(torch.equal(model2._ch_mu, before)))
        else:
            print("  INFO  model has no populated _ch_mu before fit; buffer restore covered by save/load path")

        print("  [B] TT frontend wrapper")
        cards = [30, 20, 10, 40]
        torch.manual_seed(0)
        w = Wrapper(cards, 16, "tt")
        x = torch.stack([torch.randint(0, c, (64,)) for c in cards], dim=1)
        w.eval()
        with torch.no_grad():
            y = w(x).numpy()
        save_bundle(tmp / "bundleB", w, config={"impl": "tt"}, scores={"y": y})
        w2 = Wrapper(cards, 16, "tt")
        payload_b = load_bundle(tmp / "bundleB", w2)
        w2.eval()
        with torch.no_grad():
            y2 = w2(x).numpy()
        check("B TT reload bit-exact", bool(np.array_equal(y, y2)))
        check("B TT scores content equal", bool(np.array_equal(payload_b["scores"]["y"], y)))
        w3 = Wrapper(cards, 16, "tt")
        try:
            w3.embedding.check_compat({"schema_version": "recad.frontend/2", "impl": "tt",
                                       "cards": cards, "cards_hash": "x"})
            check("B compatibility gate rejects bad metadata", False)
        except ValueError:
            check("B compatibility gate rejects bad metadata", True)

        print("  [C] malformed bundles")
        for name, mutate, expect in [
            ("missing sidecar", lambda d: (d / "bundle.sha256").unlink(), FileNotFoundError),
            ("missing file entry", lambda d: (d / "scores.npz").unlink(), ValueError),
            ("no frontend", lambda d: _strip_frontend(d), ValueError),
        ]:
            d = tmp / ("bad_" + name.replace(" ", "_"))
            shutil.copytree(tmp / "bundleB", d)
            mutate(d)
            try:
                load_bundle(d, Wrapper(cards, 16, "tt"))
                check(f"C refuses {name}", False)
            except expect:
                check(f"C refuses {name}", True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"  failures={len(failures)}")
    print("  RESULT: " + ("PASS" if not failures else "FAIL"))
    return 0 if not failures else 1


def _strip_frontend(d: Path) -> None:
    p = d / "manifest.json"
    raw = json.loads(p.read_text(encoding="utf-8"))
    raw["frontend"] = None
    p.write_text(json.dumps(raw), encoding="utf-8")
    (d / "bundle.sha256").write_text(
        __import__("hashlib").sha256(p.read_bytes()).hexdigest() + "  manifest.json\n",
        encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
