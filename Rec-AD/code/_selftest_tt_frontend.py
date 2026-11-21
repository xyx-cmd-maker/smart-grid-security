"""Self-test for the column-offset TT/dense frontends.

Proves, in order:
1. offsets are disjoint and cover the table exactly once;
2. the offset mapping is injective across columns (same local id in two columns lands
   on two different global rows);
3. dense-per-column and dense-offset frontends agree numerically (so the offset path
   implements the same function as the baseline);
4. the TT frontend returns finite (B, dim) output with the expected shape;
5. out-of-range ids and wrong column counts are refused.

Run: python code/_selftest_tt_frontend.py
Exit 0 = all checks passed.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "analysis"))

import torch  # noqa: E402

from tt_frontend import ColumnOffsetFrontend, PerColumnDenseFrontend  # noqa: E402

CARDS = [256, 135, 57, 32, 32, 32, 32, 1027612]
DIM = 64
failures = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{(' :: ' + detail) if detail else ''}")
    if not ok:
        failures.append(name)


torch.manual_seed(0)

# 1. offsets disjoint and exhaustive
dense_ref = PerColumnDenseFrontend(CARDS, DIM)
off = ColumnOffsetFrontend(CARDS, DIM, impl="dense")
starts = off.offsets.tolist()
ends = [s + c for s, c in zip(starts, CARDS)]
disjoint = all(ends[i] == starts[i + 1] for i in range(len(CARDS) - 1))
check("offsets contiguous", disjoint and starts[0] == 0 and ends[-1] == off.total_rows,
      f"total_rows={off.total_rows}")

# 2. injective across columns
same_local = torch.full((1, len(CARDS)), 1, dtype=torch.long)
gids = off.global_ids(same_local)[0].tolist()
check("same local id -> distinct global ids", len(set(gids)) == len(CARDS), str(gids[:4]))

# 3. dense offset == dense per-column (copy the per-column weights into the global bag)
with torch.no_grad():
    for i, table in enumerate(dense_ref.tables):
        off.bag.weight[starts[i]:ends[i]] = table.weight
ids = torch.stack([torch.randint(0, c, (512,)) for c in CARDS], dim=1)
with torch.no_grad():
    a = dense_ref(ids)
    b = off(ids)
check("dense offset == per-column", torch.allclose(a, b, atol=1e-5, rtol=1e-4),
      f"max|diff|={float((a - b).abs().max()):.2e}")

# 4. TT frontend shape/finiteness
tt = ColumnOffsetFrontend(CARDS, DIM, impl="tt", rank=32)
with torch.no_grad():
    out = tt(ids)
check("tt output shape", tuple(out.shape) == (512, DIM), str(tuple(out.shape)))
check("tt output finite", bool(torch.isfinite(out).all()))
check("tt compression ratio", tt.compression_ratio() > 100,
      f"{tt.compression_ratio():.2f}x")

# 5. guards
try:
    tt.global_ids(torch.tensor([[CARDS[0], 0, 0, 0, 0, 0, 0, 0]]))
    check("refuses out-of-range id", False)
except ValueError:
    check("refuses out-of-range id", True)
try:
    tt.global_ids(torch.zeros((2, 3), dtype=torch.long))
    check("refuses wrong column count", False)
except ValueError:
    check("refuses wrong column count", True)

# 6. metrics API expected by SequenceDetectorBase.extra_metrics()
check("embedding_rows", off.embedding_rows() == off.total_rows == sum(CARDS))
check("embedding_bytes (TT arm)", 0 < tt.embedding_bytes() < dense_ref.footprint_bytes(),
      f"{tt.embedding_bytes()} vs {dense_ref.footprint_bytes()}")
check("per-column rows", dense_ref.embedding_rows() == sum(CARDS))
check("per-column bytes", dense_ref.embedding_bytes() == dense_ref.footprint_bytes())

# 7. checkpoint round-trip
import io
buf = io.BytesIO()
torch.save(off.state_dict(), buf)
buf.seek(0)
off2 = ColumnOffsetFrontend(CARDS, DIM, impl="dense")
off2.load_state_dict(torch.load(buf))
with torch.no_grad():
    check("state_dict reload", torch.allclose(off(ids), off2(ids), atol=0, rtol=0))

# 8. bool ids rejected
try:
    off.global_ids(torch.zeros((2, len(CARDS)), dtype=torch.bool))
    check("refuses bool ids", False)
except TypeError:
    check("refuses bool ids", True)

# 9. empty batch: record the behaviour instead of assuming it
try:
    with torch.no_grad():
        out0 = off(ids[:0])
    empty_shaped = tuple(out0.shape) == (0, DIM)
    empty_note = f"shape={tuple(out0.shape)}"
except Exception as exc:  # noqa: BLE001
    empty_shaped = False
    empty_note = f"raises {type(exc).__name__}"
print(f"  INFO  empty batch :: {empty_note}")

# 10. empty batch contract: explicit (0, dim)
with torch.no_grad():
    empty_out = off(ids[:0])
check("empty batch -> (0, dim)", tuple(empty_out.shape) == (0, DIM), str(tuple(empty_out.shape)))

# 11. float ids rejected (explicit branch)
try:
    off.global_ids(ids.float())
    check("refuses float ids", False)
except TypeError:
    check("refuses float ids", True)

# 12. TT frontend checkpoint round-trip
tt2 = ColumnOffsetFrontend(CARDS, DIM, impl="tt", rank=32)
buf2 = io.BytesIO()
torch.save(tt.state_dict(), buf2)
buf2.seek(0)
tt2.load_state_dict(torch.load(buf2))
with torch.no_grad():
    check("tt state_dict reload", torch.allclose(tt(ids), tt2(ids), atol=0, rtol=0))

# 13/14. old checkpoint without `offsets`: strict load must reject; strict=False keeps
# the rebuilt offsets (policy: rebuild at construction, never silently shift rows).
sd = off.state_dict()
sd.pop("offsets")
bad = ColumnOffsetFrontend(CARDS, DIM, impl="dense")
try:
    bad.load_state_dict(sd)
    check("strict load rejects missing offsets", False)
except RuntimeError:
    check("strict load rejects missing offsets", True)
bad.load_state_dict(sd, strict=False)
with torch.no_grad():
    check("strict=False keeps rebuilt offsets", torch.equal(bad.global_ids(ids), off.global_ids(ids)))

# 15. device round-trip
if torch.cuda.is_available():
    dev_off = ColumnOffsetFrontend(CARDS, DIM, impl="dense").cuda()
    with torch.no_grad():
        y = dev_off(ids.cuda()).cpu()
    check("gpu round-trip", tuple(y.shape) == (512, DIM))
else:
    print("  INFO  cuda unavailable; gpu round-trip skipped")

# 16. dtype matrix: complex and narrow ints must be refused
for dt in (torch.complex64, torch.int16):
    try:
        off.global_ids(ids.to(dt))
        check(f"refuses {dt}", False)
    except TypeError:
        check(f"refuses {dt}", True)

# 17. TT empty batch must also return (0, dim)
with torch.no_grad():
    tt_empty = tt(ids[:0])
check("tt empty batch -> (0, dim)", tuple(tt_empty.shape) == (0, DIM), str(tuple(tt_empty.shape)))

# 18. checkpoint compatibility metadata
meta = off.metadata()
off.check_compat(meta)
check("metadata self-compat", True)
bad_meta = dict(meta)
bad_meta["cards"] = list(reversed(meta["cards"]))
try:
    off.check_compat(bad_meta)
    check("rejects reordered cards", False)
except ValueError:
    check("rejects reordered cards", True)

print(f"  failures={len(failures)}")
print("  RESULT: " + ("PASS" if not failures else "FAIL"))
raise SystemExit(0 if not failures else 1)
