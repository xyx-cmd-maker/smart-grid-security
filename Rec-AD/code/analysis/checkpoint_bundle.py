"""Checkpoint bundle: save, verify and reload a detector with its frontend contract.

Hard requirements (each one is enforced on load):

* ``bundle.sha256`` must exist and match ``manifest.json``;
* ``manifest["files"]`` must list exactly ``state.pt`` and ``scores.npz``, and both
  hashes must match;
* ``manifest["frontend"]`` must be present, and the model's embedding must pass
  ``check_compat`` against it;
* ``state.pt`` carries both ``state_dict`` and *all* buffers, including buffers
  registered with ``persistent=False`` (the channel normalisation statistics), which
  ``state_dict()`` alone would silently drop;
* scores are returned as arrays; the caller is expected to compare content, not shape.

Layout::

    <dir>/state.pt        {"state_dict": ..., "buffers": {name: tensor}}
    <dir>/scores.npz      arrays supplied by the caller
    <dir>/manifest.json   schema, frontend metadata, config, data/split hashes,
                          argv/cwd, versions, per-file SHA256, created_at
    <dir>/bundle.sha256   sha256 of manifest.json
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

BUNDLE_SCHEMA = "recad.bundle/2"
REQUIRED_FILES = ("state.pt", "scores.npz")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _buffers_of(model) -> dict:
    return {name: buf.detach().cpu().clone() for name, buf in model.named_buffers()}


def save_bundle(out_dir, model, *, config=None, data_path=None, data_sha256=None,
                split_sha256=None, scores=None, argv=None, extra=None,
                force: bool = False) -> dict:
    out = Path(out_dir)
    manifest_path = out / "manifest.json"
    if manifest_path.exists() and not force:
        raise FileExistsError(f"refusing to overwrite existing bundle: {out}")
    out.mkdir(parents=True, exist_ok=True)

    torch.save({"state_dict": model.state_dict(), "buffers": _buffers_of(model)},
               out / "state.pt")
    np.savez_compressed(out / "scores.npz",
                        **{k: np.asarray(v) for k, v in (scores or {}).items()})

    frontend = None
    emb = getattr(model, "embedding", None)
    if emb is not None and hasattr(emb, "metadata"):
        frontend = emb.metadata()

    files = {name: sha256_of(out / name) for name in REQUIRED_FILES}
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
        "buffer_names": sorted(_buffers_of(model).keys()),
        "extra": extra or {},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    digest = sha256_of(manifest_path)
    (out / "bundle.sha256").write_text(f"{digest}  manifest.json\n", encoding="utf-8")
    return {"bundle_dir": str(out), "manifest_sha256": digest, "files": files}


def _resolve(model, dotted: str):
    obj = model
    for part in dotted.split("."):
        obj = getattr(obj, part)
    return obj


def load_bundle(out_dir, model=None, *, strict: bool = True) -> dict:
    out = Path(out_dir)
    manifest_path = out / "manifest.json"
    side = out / "bundle.sha256"
    if not manifest_path.exists():
        raise FileNotFoundError(f"no manifest.json in {out}")
    if not side.exists():
        raise FileNotFoundError(f"missing bundle.sha256 in {out}")
    if sha256_of(manifest_path) != side.read_text(encoding="utf-8").split()[0]:
        raise ValueError("manifest.json does not match bundle.sha256")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != BUNDLE_SCHEMA:
        raise ValueError(f"unsupported bundle schema {manifest.get('schema_version')!r}")
    if set(manifest.get("files", {})) != set(REQUIRED_FILES):
        raise ValueError(f"manifest files must be exactly {REQUIRED_FILES}")
    for name, expected in manifest["files"].items():
        if not (out / name).exists():
            raise ValueError(f"bundle is missing required file {name}")
        got = sha256_of(out / name)
        if got != expected:
            raise ValueError(f"bundle file hash mismatch for {name}: {got} != {expected}")
    if manifest.get("frontend") is None:
        raise ValueError("manifest has no frontend metadata; refusing to load")

    if model is not None:
        emb = getattr(model, "embedding", None)
        if emb is None or not hasattr(emb, "check_compat"):
            raise ValueError("model has no embedding.check_compat contract")
        emb.check_compat(manifest["frontend"])
        state = torch.load(out / "state.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(state["state_dict"], strict=strict)
        for name, tensor in state.get("buffers", {}).items():
            _resolve(model, name).copy_(tensor)

    scores_path = out / "scores.npz"
    scores = dict(np.load(scores_path)) if scores_path.exists() else {}
    return {"manifest": manifest, "scores": scores}
