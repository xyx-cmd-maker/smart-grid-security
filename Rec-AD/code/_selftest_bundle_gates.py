"""Bundle-gate and real-card TT preflight.

1. non-empty non-persistent buffers are restored, not silently dropped;
2. malformed bundles are refused by the full loader (missing sidecar, missing state,
   extra manifest file, hash mismatch, no frontend, bad metadata - each re-sealed);
3. a TT frontend on the REAL IEEE-57 cardinalities (1,028,188 rows) is constructed,
   timed, run on real batches, saved and reloaded bit-exactly.
"""
import hashlib
import json
import shutil
import sys
import tempfile
import time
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
    def __init__(self, cards, dim, impl, rank=4):
        super().__init__()
        self.embedding = ColumnOffsetFrontend(cards, dim, impl=impl, rank=rank)
        self.head = nn.Linear(dim, 1)

    def forward(self, sparse):
        return self.head(self.embedding(sparse)).squeeze(-1)


def file_sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def reseal(d):
    man = Path(d) / "manifest.json"
    (Path(d) / "bundle.sha256").write_text(file_sha(man) + "  manifest.json\n", encoding="utf-8")


def main():
    tmp = Path(tempfile.mkdtemp(prefix="recad-gates-"))
    data_sha = file_sha(DATA)
    split_sha = hashlib.sha256(b"ieee57-upstream-split-v1").hexdigest()
    src_commit = "workspace"
    try:
        print("  [1] non-empty non-persistent buffers")
        cfg = load_config()
        cfg.setdefault("baselines", {}).setdefault("sequence", {})["embedding_impl"] = "per_column_dense"
        data = load_contract(str(DATA))
        spec = build_spec(data)
        model = build_detector("Transformer", spec, cfg, data)
        model.eval()
        with torch.no_grad():
            model._ch_mu = torch.full((3,), 0.25) if model._ch_mu.numel() == 0 else model._ch_mu.fill_(0.25)
            model._ch_sd = torch.full((3,), 1.75) if model._ch_sd.numel() == 0 else model._ch_sd.fill_(1.75)
        loaders = build_loaders(data, batch_size=256, num_workers=0)
        batch = next(iter(loaders["test"]))
        with torch.no_grad():
            ref = model({k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()})
        save_bundle(tmp / "A", model, config={"impl": "per_column_dense"},
                    data_sha256=data_sha, split_sha256=split_sha, source_commit=src_commit,
                    scores={"logits": ref.cpu().numpy()})
        model2 = build_detector("Transformer", spec, cfg, data)
        model2.eval()
        with torch.no_grad():
            model2._ch_mu.zero_(); model2._ch_sd.zero_()
        load_bundle(tmp / "A", model2)
        check("buffers restored to non-empty values",
              bool(torch.allclose(model2._ch_mu, torch.full((3,), 0.25)))
              and bool(torch.allclose(model2._ch_sd, torch.full((3,), 1.75))))
        with torch.no_grad():
            got = model2({k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()})
        check("logits bit-exact after buffer restore", bool(torch.equal(ref, got)))

        print("  [2] full-loader malformed bundles")
        cases = {}
        d = tmp / "bad_no_sidecar"; shutil.copytree(tmp / "A", d); (d / "bundle.sha256").unlink(); cases["missing sidecar"] = d
        d = tmp / "bad_no_state"; shutil.copytree(tmp / "A", d); (d / "state.pt").unlink(); reseal(d); cases["missing state.pt"] = d
        d = tmp / "bad_hash"; shutil.copytree(tmp / "A", d); (d / "scores.npz").write_bytes(b"tampered"); cases["hash mismatch"] = d
        d = tmp / "bad_extra"; shutil.copytree(tmp / "A", d); m = json.loads((d / "manifest.json").read_text(encoding="utf-8")); m["files"]["extra.bin"] = "0" * 64; (d / "manifest.json").write_text(json.dumps(m), encoding="utf-8"); reseal(d); cases["extra manifest file"] = d
        d = tmp / "bad_frontend"; shutil.copytree(tmp / "A", d); m = json.loads((d / "manifest.json").read_text(encoding="utf-8")); m["frontend"] = None; (d / "manifest.json").write_text(json.dumps(m), encoding="utf-8"); reseal(d); cases["no frontend"] = d
        d = tmp / "bad_meta"; shutil.copytree(tmp / "A", d); m = json.loads((d / "manifest.json").read_text(encoding="utf-8")); m["frontend"]["requested_rank"] = 99; m["frontend"]["backend"] = "bogus"; (d / "manifest.json").write_text(json.dumps(m), encoding="utf-8"); reseal(d); cases["bad metadata via loader"] = d
        for name, path in cases.items():
            try:
                load_bundle(path, build_detector("Transformer", spec, cfg, data))
                check(f"refuses {name}", False)
            except (ValueError, FileNotFoundError):
                check(f"refuses {name}", True)

        print("  [3] TT on real IEEE-57 cardinalities")
        with np.load(DATA) as z:
            cards = (z["sparse"].max(axis=0).astype(np.int64) + 1).tolist()
        t0 = time.perf_counter()
        tt = Wrapper(cards, 64, "tt", rank=8)
        init_s = time.perf_counter() - t0
        with np.load(DATA) as z:
            rows = torch.from_numpy(np.ascontiguousarray(z["sparse"][:512])).long()
        w = tt
        w.eval()
        with torch.no_grad():
            y = w(rows).numpy()
        save_bundle(tmp / "TT", w, config={"impl": "tt"}, data_sha256=data_sha,
                    split_sha256=split_sha, source_commit=src_commit, scores={"y": y})
        w2 = Wrapper(cards, 64, "tt", rank=8)
        load_bundle(tmp / "TT", w2)
        w2.eval()
        with torch.no_grad():
            y2 = w2(rows).numpy()
        check("real-card TT reload bit-exact", bool(np.array_equal(y, y2)))
        meta = w2.embedding.metadata()
        check("real-card TT metadata", meta["total_rows"] == 1028188 and meta["requested_rank"] == 8,
              f"rows={meta['total_rows']} rank={meta['requested_rank']} init={init_s:.1f}s")
        print(f"  INFO  TT init seconds = {init_s:.2f}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"  failures={len(failures)}")
    print("  RESULT: " + ("PASS" if not failures else "FAIL"))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
