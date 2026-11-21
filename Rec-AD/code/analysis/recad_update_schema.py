"""Canonical epoch/update schema, split identity, output guards, atomic writes.

Epoch semantics
---------------
`train.py` counts epochs from 0 and initialises its history with `best_epoch = 0`, so
`best_epoch` alone cannot distinguish "epoch 0 was best" from "no epoch finished".
`update_fields` takes `epochs_run` as an explicit second input and derives all
epoch/update fields from one integer:

    ep1                     = ep0 + 1
    best_checkpoint_updates = steps_per_epoch * ep1
    executed_updates        = steps_per_epoch * epochs_run
    final_updates           = executed_updates        (identity by construction)

Split identity
--------------
`split_hash` hashes the *membership indices* used by a run, not the file's metadata and
not the split sizes. `FDIADataset` stores its member indices in `self.index`
(`code/data/dataset.py:54`); using any other field (e.g. `indices`) silently falls back
to `range(n)` and produces a size hash that two same-size different splits share. A
self-test asserts that swapping members while keeping sizes equal changes the hash.

Output guards
-------------
`atomic_write_json` writes through a temporary file and then **links** it into place
(`os.link`), which fails atomically if the destination already exists. That closes the
`exists()`/`replace()` race window: two concurrent writers can both pass an early
`exists()` check, but only one `link` succeeds. `force=True` switches to `os.replace`
and is the only way to overwrite; result scripts should not expose it in evidence mode.
"""
import array
import hashlib
import json
import os
import tempfile
from pathlib import Path

SCHEMA_VERSION = "recad.budget/2"

DERIVED_FIELDS = (
    "best_epoch_zero_based",
    "best_epoch_one_based",
    "best_checkpoint_updates",
    "steps_per_epoch",
    "epochs_run",
    "executed_updates",
    "final_updates",
)

SPLIT_KEYS = ("train", "val", "test")


class SchemaInputError(ValueError):
    """Raised when the epoch/update inputs cannot describe a real training run."""


def update_fields(steps_per_epoch: int, best_epoch, epochs_run: int) -> dict:
    """Return the canonical epoch/update fields for one training record.

    Raises
    ------
    SchemaInputError
        If `steps_per_epoch <= 0`, `epochs_run < 0`, `best_epoch < 0`,
        `best_epoch >= epochs_run` while `epochs_run > 0`, or `best_epoch` is set while
        `epochs_run == 0`. A negative or out-of-range epoch would silently produce
        negative update counts or a checkpoint that never existed.
    """
    spe = int(steps_per_epoch)
    run = int(epochs_run)
    if spe <= 0:
        raise SchemaInputError(f"steps_per_epoch must be positive, got {spe}")
    if run < 0:
        raise SchemaInputError(f"epochs_run must be >= 0, got {run}")

    if best_epoch is None:
        ep0 = None
    else:
        ep0 = int(best_epoch)
        if ep0 < 0:
            raise SchemaInputError(f"best_epoch must be >= 0, got {ep0}")
        if run > 0 and ep0 >= run:
            raise SchemaInputError(
                f"best_epoch ({ep0}) cannot be >= epochs_run ({run}): "
                "the history would name an epoch that never finished"
            )
        if run == 0 and ep0 != 0:
            raise SchemaInputError(
                f"best_epoch ({ep0}) is set while epochs_run is 0: "
                "no epoch finished, so no checkpoint can exist"
            )

    if run <= 0 or ep0 is None:
        ep0_out = None
        ep1 = None
        best_updates = None
    else:
        ep0_out = ep0
        ep1 = ep0 + 1
        best_updates = spe * ep1

    executed = spe * run
    return {
        "best_epoch_zero_based": ep0_out,
        "best_epoch_one_based": ep1,
        "best_checkpoint_updates": best_updates,
        "steps_per_epoch": spe,
        "epochs_run": run,
        "executed_updates": executed,
        "final_updates": executed,  # identity with executed_updates, by construction
    }


def split_hash(parts: dict) -> str:
    """Hash the membership indices of the three splits.

    `parts` maps "train"/"val"/"test" to a sequence of row indices. The hash covers the
    split name, the member count and every member value, so two splits of equal size but
    different membership produce different digests.
    """
    h = hashlib.sha256()
    for key in SPLIT_KEYS:
        if key not in parts:
            raise SchemaInputError(f"split_hash: missing split {key!r}")
        members = array.array("q", (int(v) for v in parts[key]))
        h.update(key.encode("utf-8"))
        h.update(str(len(members)).encode("ascii"))
        h.update(members.tobytes())
    return h.hexdigest()


def ensure_output_available(path, force: bool = False) -> Path:
    """Return `path` as a Path, or raise FileExistsError when it already exists.

    This is the fast, pre-training check. It is not the exclusion mechanism itself:
    `atomic_write_json` links the finished file into place and lets the filesystem
    reject a second writer even when both pass this check.
    """
    p = Path(path)
    if p.exists() and not force:
        raise FileExistsError(
            f"refusing to overwrite existing artefact: {p} "
            "(pass force=True only when the overwrite is intentional)"
        )
    return p


def atomic_write_json(path, payload, force: bool = False) -> Path:
    """Write JSON atomically; refuse to replace an existing file unless `force`.

    Without `force`, the finished temp file is hard-linked into place: `os.link` fails
    with FileExistsError if the target appeared in the meantime, so two concurrent
    writers cannot both succeed. With `force`, `os.replace` overwrites by design.
    """
    p = Path(path)
    if not force:
        ensure_output_available(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=p.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            # Path objects appear in manifests; stringify rather than crash mid-write.
            json.dump(payload, fh, indent=2, default=lambda o: str(o) if isinstance(o, Path) else float(o))
            fh.flush()
            os.fsync(fh.fileno())
        if force:
            os.replace(tmp, p)
        else:
            os.link(tmp, p)   # atomic no-overwrite: fails if p exists
            os.unlink(tmp)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return p


def schema_block() -> dict:
    """Fields every versioned result file should carry."""
    return {
        "schema_version": SCHEMA_VERSION,
        "schema_note": (
            "best_epoch is a legacy alias of best_epoch_zero_based; "
            "final_updates is identical to executed_updates by construction"
        ),
    }
