"""Checkpoint bundle with enforced lineage, buffer and frontend gates.

Load refuses a bundle unless: sidecar matches; manifest files are exactly
{state.pt, scores.npz} with matching hashes; data/split/source commit are present;
frontend metadata passes check_compat; the buffer set equals the model's named_buffers.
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

BUNDLE_SCHEMA = "recad.bundle/3"
REQUIRED_FILES = ("state.pt", "scores.npz")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _buffers_of(model):
    return {n: b.detach().cpu().clone() for n, b in model.named_buffers()}


def save_bundle(out_dir, model, *, config, data_sha256, split_sha256, data_path=None,
                scores=None, argv=None, extra=None, source_commit=None,
                core_source_sha256=None, force=False):
    out = Path(out_dir)
    if (out / "manifest.json").exists() and not force:
        raise FileExistsError(f"refusing to overwrite existing bundle: {out}")
    for name, value in (("config", config), ("data_sha256", data_sha256),
                        ("split_sha256", split_sha256), ("source_commit", source_commit)):
        if not value:
            raise ValueError(f"save_bundle requires a non-empty {name}")
    out.mkdir(parents=True, exist_ok=True)
    buffers = _buffers_of(model)
    torch.save({"state_dict": model.state_dict(), "buffers": buffers}, out / "state.pt")
    np.savez_compressed(out / "scores.npz",
                        **{k: np.asarray(v) for k, v in (scores or {}).items()})
    emb = getattr(model, "embedding", None)
    frontend = emb.metadata() if emb is not None and hasattr(emb, "metadata") else None
    files = {name: sha256_of(out / name) for name in REQUIRED_FILES}
    manifest = {
        "schema_version": BUNDLE_SCHEMA,
        "frontend": frontend,
        "config": config,
        "data_path": None if data_path is None else str(data_path),
        "data_sha256": data_sha256,
        "split_sha256": split_sha256,
        "source_commit": source_commit,
        "core_source_sha256": core_source_sha256 or {},
        "argv": list(sys.argv if argv is None else argv),
        "cwd": os.getcwd(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "files": files,
        "n_rows": int(extra.get("n_rows", 0)) if extra else 0,
        "buffer_names": sorted(buffers),
        "extra": extra or {},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    digest = sha256_of(out / "manifest.json")
    (out / "bundle.sha256").write_text(f"{digest}  manifest.json\n", encoding="utf-8")
    return {"bundle_dir": str(out), "manifest_sha256": digest, "files": files,
            "buffer_names": sorted(buffers)}


def _restore_buffer(model, dotted: str, tensor) -> None:
    """Replace a registered buffer by name (its shape can differ before fit)."""
    owner, _, attr = dotted.rpartition(".")
    module = model
    for part in owner.split(".") if owner else []:
        module = getattr(module, part)
    if attr not in dict(module.named_buffers(recurse=False)):
        raise ValueError(f"no registered buffer {dotted!r} on the target model")
    module._buffers[attr] = tensor.clone()


def load_bundle(out_dir, model=None, *, strict=True):
    out = Path(out_dir)
    manifest_path, side = out / "manifest.json", out / "bundle.sha256"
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
        p = out / name
        if not p.exists():
            raise ValueError(f"bundle is missing required file {name}")
        if sha256_of(p) != expected:
            raise ValueError(f"bundle file hash mismatch for {name}")
    if manifest.get("frontend") is None:
        raise ValueError("manifest has no frontend metadata; refusing to load")
    for key in ("data_sha256", "split_sha256", "source_commit"):
        if not manifest.get(key):
            raise ValueError(f"manifest missing required field {key}")
    if "buffer_names" not in manifest:
        raise ValueError("manifest missing buffer_names")

    if model is not None:
        emb = getattr(model, "embedding", None)
        if emb is None or not hasattr(emb, "check_compat"):
            raise ValueError("model has no embedding.check_compat contract")
        emb.check_compat(manifest["frontend"])
        state = torch.load(out / "state.pt", map_location="cpu", weights_only=False)
        bundle_buffers = sorted(state.get("buffers", {}))
        model_buffers = sorted(n for n, _ in model.named_buffers())
        if bundle_buffers != sorted(manifest["buffer_names"]):
            raise ValueError("state.pt buffers do not match manifest buffer_names")
        if model_buffers != sorted(manifest["buffer_names"]):
            raise ValueError(f"model buffers {model_buffers} != bundle {sorted(manifest['buffer_names'])}")
        model.load_state_dict(state["state_dict"], strict=strict)
        for name, tensor in state.get("buffers", {}).items():
            _restore_buffer(model, name, tensor)

    scores = dict(np.load(out / "scores.npz")) if (out / "scores.npz").exists() else {}
    required = ("logits", "label", "attack_type", "row")
    missing = [k for k in required if k not in scores]
    if missing:
        raise ValueError(f"scores.npz missing {missing}")
    n = len(scores["logits"])
    for k in required:
        if len(scores[k]) != n:
            raise ValueError(f"scores {k} length {len(scores[k])} != {n}")
    if not np.isfinite(scores["logits"]).all():
        raise ValueError("scores logits contain non-finite values")
    n_rows = int(manifest.get("n_rows", 0))
    if n_rows and (scores["row"].min() < 0 or scores["row"].max() >= n_rows):
        raise ValueError("scores row outside dataset range")
    return {"manifest": manifest, "scores": scores}
