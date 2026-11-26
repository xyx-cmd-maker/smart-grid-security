"""Do the two TT lookup paths return the same tensor?

Audit-104 follow-up to ``code/_scratch/diag_tt_path_57.py``.  That script timed
the two contraction paths of ``TTEmbeddingTable.lookup`` on two *separately
initialised* models, which answers the timing question but not the numerical
one: a timing comparison between two paths is only meaningful for the same
function.  Here one model is built once and the same table is evaluated twice,
once per path, so the only difference between the two outputs is the order in
which the per-core slices are contracted.

``reuse_enabled`` selects the path (``recad/tt_table.py``):
  * ``False`` -> ``_contract_all``          (one batched einsum, no Python loop)
  * ``True``  -> ``_contract_with_reuse``   (loop over prefix groups + members)

Writes ``code/results_tt_ablation/l3a_impl_equivalence.json``.

Run:  python code/analysis/l3a_impl_equivalence.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(r"D:\Deepseek Harness\smart-grid-security\Rec-AD")
sys.path.insert(0, str(ROOT / "code"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from baselines._common import ColumnOffsetFrontend  # noqa: E402

DATA = ROOT / "code/data_cache/ieee57_fix001.npz"
OUT = ROOT / "code/results_tt_ablation/l3a_impl_equivalence.json"
DIM, BATCH, RANK, SEED = 64, 512, 32, 0


def main() -> int:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with np.load(DATA) as z:
        sparse_np = z["sparse"]
    cards = (sparse_np.max(axis=0).astype(np.int64) + 1).tolist()
    rng = np.random.default_rng(SEED)
    rows = rng.choice(sparse_np.shape[0], size=BATCH, replace=False)
    ids = torch.from_numpy(np.ascontiguousarray(sparse_np[rows])).long().to(dev)

    frontend = ColumnOffsetFrontend(cards, DIM, impl="tt", rank=RANK).to(dev)
    table = frontend.bag.table
    assert table.d >= 2, "reuse path is only taken for d >= 2"

    frontend.eval()
    with torch.no_grad():
        table.reuse_enabled = False
        plain = frontend(ids).clone()
        table.reuse_enabled = True
        grouped = frontend(ids).clone()

    if not torch.isfinite(plain).all() or not torch.isfinite(grouped).all():
        raise SystemExit("ABORT: non-finite output; equivalence test is void")

    diff = (plain - grouped).abs()
    scale = float(plain.abs().max())
    payload = {
        "question": "do the two TT lookup paths (_contract_all vs _contract_with_reuse) "
                    "return the same tensor for the same table?",
        "why": "the L3a timing comparison in diag_tt_path_57.py used two separately "
               "initialised models, so it did not test numerical agreement",
        "data_file": str(DATA.relative_to(ROOT)),
        "protocol": {
            "batch": BATCH,
            "lookups": int(ids.numel()),
            "dim": DIM,
            "rank": RANK,
            "seed": SEED,
            "device": str(dev),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__,
            "python": sys.version.split()[0],
            "dtype": str(plain.dtype),
            "one_model_two_paths": True,
        },
        "output_shape": list(plain.shape),
        "output_abs_max": scale,
        "max_abs_diff": float(diff.max()),
        "max_rel_diff": float((diff / plain.abs().clamp_min(1e-30)).max()),
        "mean_abs_diff": float(diff.mean()),
        "n_exactly_equal": int((plain == grouped).sum()),
        "n_elements": int(plain.numel()),
        "bitwise_identical": bool(torch.equal(plain, grouped)),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }

    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"device {dev}  lookups {payload['protocol']['lookups']}  output {plain.shape}")
    print(f"  max|diff| = {payload['max_abs_diff']:.6e}   (|output|max = {scale:.4e})")
    print(f"  max rel   = {payload['max_rel_diff']:.6e}")
    print(f"  exactly equal elements: {payload['n_exactly_equal']} / {payload['n_elements']}")
    print(f"  bitwise identical: {payload['bitwise_identical']}")
    print(f"  written {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
