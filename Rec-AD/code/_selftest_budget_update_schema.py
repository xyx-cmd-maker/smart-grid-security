"""Self-test for the epoch/update schema, output guard, and atomic writer.

Run:
    python code/_selftest_budget_update_schema.py            # expect exit 0
    python code/_selftest_budget_update_schema.py --expect-fail   # expect exit 0 too

The `--expect-fail` mode runs a deliberately wrong formula through the same case table
and exits 0 only if the table rejects it. That is the positive control required by the
project rule "a checker that has only been seen passing has not been shown to work".

Exit codes: 0 = all cases passed (and, with --expect-fail, the wrong formula was
rejected); 1 = at least one case failed or the positive control did not fail.
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "analysis"))

from recad_update_schema import (  # noqa: E402
    DERIVED_FIELDS,
    SchemaInputError,
    atomic_write_json,
    ensure_output_available,
    split_hash,
    update_fields,
)

# (steps_per_epoch, best_epoch, epochs_run, ep0, ep1, best_updates, final_updates)
VALID_CASES = [
    (42, None, 60, None, None, None, 2520),
    (42, 0, 0, None, None, None, 0),
    (42, 0, 1, 0, 1, 42, 42),
    (42, 0, 60, 0, 1, 42, 2520),
    (42, 14, 60, 14, 15, 630, 2520),
    (42, 30, 60, 30, 31, 1302, 2520),
    (42, 59, 60, 59, 60, 2520, 2520),
]

# Inputs that cannot describe a real run; the helper must refuse them.
INVALID_CASES = [
    (0, None, 60, "zero steps per epoch"),
    (-1, 0, 10, "negative steps per epoch"),
    (42, 0, -1, "negative epochs_run"),
    (42, -1, 10, "negative best_epoch"),
    (42, 60, 60, "best_epoch equal to epochs_run"),
    (42, 61, 60, "best_epoch beyond epochs_run"),
    (42, 5, 0, "best_epoch set while zero epochs ran"),
]


def legacy_updates(spe, ep0):
    """The pre-fix formula, kept only as a positive control. Returns None for ep0=0."""
    return (spe * int(ep0)) if ep0 else None


def check_valid_cases() -> list:
    failures = []
    for spe, best_ep, run, e0, e1, best_upd, final_upd in VALID_CASES:
        got = update_fields(spe, best_ep, run)
        label = f"spe={spe} best_epoch={best_ep} epochs_run={run}"
        missing = [k for k in DERIVED_FIELDS if k not in got]
        if missing:
            failures.append(f"{label}: missing fields {missing}")
            continue
        for name, actual, expected in [
            ("best_epoch_zero_based", got["best_epoch_zero_based"], e0),
            ("best_epoch_one_based", got["best_epoch_one_based"], e1),
            ("best_checkpoint_updates", got["best_checkpoint_updates"], best_upd),
            ("final_updates", got["final_updates"], final_upd),
            ("executed_updates", got["executed_updates"], spe * run),
        ]:
            if actual != expected:
                failures.append(f"{label}: {name} = {actual!r}, expected {expected!r}")
        if got["final_updates"] != got["executed_updates"]:
            failures.append(f"{label}: final_updates != executed_updates")
        print(f"  valid   {label:<38} -> ep0={got['best_epoch_zero_based']!r:>4} "
              f"best_upd={got['best_checkpoint_updates']!r:>5} final_upd={got['final_updates']:>5}")
    return failures


def check_invalid_cases() -> list:
    failures = []
    for spe, best_ep, run, why in INVALID_CASES:
        try:
            update_fields(spe, best_ep, run)
        except SchemaInputError as exc:
            print(f"  refused spe={spe} best_epoch={best_ep} epochs_run={run:<3} ({why}): {exc}")
            continue
        failures.append(f"helper accepted invalid input ({why}): spe={spe} best_epoch={best_ep} run={run}")
    return failures


def check_output_guard(tmp: Path) -> list:
    failures = []
    target = tmp / "guarded.json"
    if not ensure_output_available(target):
        failures.append("ensure_output_available returned a falsy path")
    atomic_write_json(target, {"ok": 1})
    if not target.exists():
        failures.append("atomic_write_json did not create the file")
    try:
        atomic_write_json(target, {"ok": 2})
        failures.append("atomic_write_json overwrote an existing artefact without force")
    except FileExistsError:
        print(f"  refused  second write to existing {target.name}")
    atomic_write_json(target, {"ok": 3}, force=True)
    if json.loads(target.read_text(encoding="utf-8"))["ok"] != 3:
        failures.append("forced overwrite did not take effect")
    leftovers = list(tmp.glob("*.tmp"))
    if leftovers:
        failures.append(f"temporary files left behind: {leftovers}")
    return failures


def run_positive_control() -> bool:
    """Run the legacy formula against two known points; True iff it disagrees."""
    rejected = False
    for spe, ep0, run, expected in [(42, 0, 60, 42), (42, 14, 60, 630)]:
        legacy = legacy_updates(spe, ep0)
        canonical = update_fields(spe, ep0, run)["best_checkpoint_updates"]
        print(f"  legacy  ep0={ep0}: legacy={legacy!r} canonical={canonical!r} (expected {expected})")
        if canonical != expected:
            return False
        if legacy != canonical:
            rejected = True
    return rejected


def check_split_identity(tmp: Path) -> list:
    """Equal sizes with different members must not share a split hash."""
    failures = []
    a = {"train": [0, 1, 2, 3], "val": [4, 5], "test": [6, 7]}
    b = {"train": [3, 2, 1, 0], "val": [5, 4], "test": [7, 6]}   # same sizes, other rows
    ha, hb = split_hash(a), split_hash(b)
    print(f"  split   same-size different-members: {ha[:12]} vs {hb[:12]}")
    if ha == hb:
        failures.append("split_hash collapsed two different memberships of equal size")
    if split_hash(a) != split_hash({"train": [0, 1, 2, 3], "val": [4, 5], "test": [6, 7]}):
        failures.append("split_hash is not deterministic for identical membership")
    try:
        split_hash({"train": [0], "val": [1]})
        failures.append("split_hash accepted a missing split")
    except SchemaInputError:
        pass
    return failures


def check_concurrent_write(tmp: Path) -> list:
    """Two concurrent writers must not both succeed on the same path."""
    import threading
    target = tmp / "race.json"
    results = []

    def writer(i):
        try:
            atomic_write_json(target, {"writer": i})
            results.append("ok")
        except FileExistsError:
            results.append("exists")

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"  race    two concurrent writers -> {sorted(results)}")
    if sorted(results) != ["exists", "ok"]:
        return [f"concurrent write guard did not isolate writers: {results}"]
    return []


def main() -> int:
    expect_fail = "--expect-fail" in sys.argv[1:]
    if expect_fail:
        print("  mode: --expect-fail (positive control must reject the wrong formula)")
        rejected = run_positive_control()
        if rejected:
            print("  RESULT: EXPECTED FAILURE CONFIRMED")
            return 0
        print("  RESULT: FAIL (the wrong formula was accepted)")
        return 1

    failures = []
    failures += check_valid_cases()
    failures += check_invalid_cases()
    with tempfile.TemporaryDirectory() as td:
        failures += check_output_guard(Path(td))
        failures += check_split_identity(Path(td))
        failures += check_concurrent_write(Path(td))
    if not run_positive_control():
        failures.append("positive control did not reject the legacy formula on epoch 0")

    print(f"  valid={len(VALID_CASES)} invalid={len(INVALID_CASES)} failures={len(failures)}")
    for msg in failures:
        print(f"  FAIL {msg}")
    if failures:
        print("  RESULT: FAIL")
        return 1
    print("  RESULT: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
