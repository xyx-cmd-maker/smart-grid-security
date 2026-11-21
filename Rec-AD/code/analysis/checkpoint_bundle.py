"""Checkpoint bundle: save, verify and reload a detector with its frontend contract.

The bundle is the unit P5 needs. It must be self-describing enough that a new process
can (a) refuse an incompatible frontend, (b) reload weights, and (c) replay the scores
that were written with the run.

Layout of one bundle directory::

    state.pt        {"state_dict": ...}
    scores.npz      arrays supplied by the caller (labels/scores/attack/index ...)
    manifest.json   schema, frontend metadata, config, data/split hashes, argv/cwd,
                    environment, per-file SHA256, created_at
    bundle.sha256   sha256 of manifest.json

`load_bundle` verifies the file hashes before touching the model, calls
`model.embedding.check_compat(meta["frontend"])` when both exist, then loads the state
dict with `strict=True` by default.
"""
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

BUNDLE_SCHEMA = "recad.bundle/1"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save_bundle(out_dir, model, *, config=None, data_path=None, data_sha256=None,
                split_sha256=None, scores=None, argv=None, extra=None,
                force: bool = False) -> dict:
    out = Path(out_dir)
    manifest_path = out / "manifest.json"
    if manifest_path.exists() and not force:
        raise FileExistsError(f"refusing to overwrite existing bundle: {out}")
    out.mkdir(parents=True, exist_ok=True)

    torch.save({"state_dict": model.state_dict()}, out / "state.pt")
    if scores:
        np.savez_compressed(out / "scores.npz", **{k: np.asarray(v) for k, v in scores.items()})
    else:
        np.savez_compressed(out / "scores.npz")

    frontend = None
    emb = getattr(model, "embedding", None)
    if emb is not None and hasattr(emb, "metadata"):
        frontend = emb.metadata()

    files = {p.name: sha256_of(p) for p in (out / "state.pt", out / "scores.npz")}
    manifest = {
        "schema_version": BUNDLE_SCHEMA,
        "frontend": frontend,
        "config": config,
        "data_path": None if data_path is None else str(data_path),
        "data_sha256": data_sha256,
        "split_sha256": split_sha256,
        "argv": list(sys.argv if argv is None else argv),
        "cwd": os.getcwd(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "files": files,
        "extra": extra or {},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    digest = sha256_of(manifest_path)
    (out / "bundle.sha256").write_text(f"{digest}  manifest.json\n", encoding="utf-8")
    return {"bundle_dir": str(out), "manifest_sha256": digest, "files": files}


def load_bundle(out_dir, model=None, *, strict: bool = True, verify_files: bool = True) -> dict:
    out = Path(out_dir)
    manifest_path = out / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"no manifest.json in {out}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != BUNDLE_SCHEMA:
        raise ValueError(f"unsupported bundle schema {manifest.get('schema_version')!r}")
    if verify_files:
        for name, expected in manifest.get("files", {}).items():
            got = sha256_of(out / name)
            if got != expected:
                raise ValueError(f"bundle file hash mismatch for {name}: {got} != {expected}")
    side = out / "bundle.sha256"
    if side.exists():
        expected = side.read_text(encoding="utf-8").split()[0]
        if sha256_of(manifest_path) != expected:
            raise ValueError("manifest.json does not match bundle.sha256")
    if model is not None:
        frontend = manifest.get("frontend")
        emb = getattr(model, "embedding", None)
        if frontend is not None and emb is not None and hasattr(emb, "check_compat"):
            emb.check_compat(frontend)
        state = torch.load(out / "state.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(state["state_dict"], strict=strict)
    scores_path = out / "scores.npz"
    scores = dict(np.load(scores_path)) if scores_path.exists() else {}
    return {"manifest": manifest, "scores": scores}
