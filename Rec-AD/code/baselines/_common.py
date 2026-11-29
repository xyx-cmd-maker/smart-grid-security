"""Shared building blocks for the baseline detectors."""

from __future__ import annotations

import warnings
import numpy as np

from typing import Dict, List, Optional

import torch
import torch.nn as nn

from recad.detector import DataSpec, DetectorBase


def resolve_emb_dim(cfg: Dict) -> int:
    """The embedding dimension Rec-AD uses, so baselines cannot diverge from it.

    Previously the baselines defaulted to 16 in four places while Rec-AD resolved 64
    from `cfg['tt']['split']`. Every cross-family comparison was therefore also a
    comparison of capacity. The module docstring says the only intended difference is
    the representation, so both sides now read one source.
    """
    from recad.model import RecADConfig
    return int(RecADConfig.from_cfg(cfg).embedding_dim)


class SparseEmbeddingFrontend(nn.Module):
    """Standard dense embedding tables + mean pooling over sparse columns.

    This is the *uncompressed* counterpart of Rec-AD's Eff-TT table. Using a
    plain `nn.Embedding` per column here is deliberate: it makes the memory
    comparison in the paper meaningful, because the only difference between a
    baseline and Rec-AD is the embedding representation, not the feature set.
    """

    def __init__(self, cardinalities: List[int], dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.tables = nn.ModuleList([nn.Embedding(c, dim) for c in cardinalities])
        self._init_weights()

    def _init_weights(self) -> None:
        for table in self.tables:
            nn.init.normal_(table.weight, mean=0.0, std=0.02)

    def forward(self, sparse: torch.Tensor) -> torch.Tensor:
        """sparse: (B, S) int64 -> (B, dim) pooled embedding."""
        if sparse.dim() == 3:            # (B, S, k) bags
            sparse = sparse.reshape(sparse.shape[0], -1)
        cols = [self.tables[i](sparse[:, i]) for i in range(sparse.shape[1])]
        return torch.stack(cols, dim=1).mean(dim=1)

    def embedding_bytes(self) -> int:
        return int(sum(t.weight.numel() * t.weight.element_size() for t in self.tables))

    def embedding_rows(self) -> int:
        return int(sum(t.num_embeddings for t in self.tables))



    # -- checkpoint metadata (same contract as ColumnOffsetFrontend) ---------
    def metadata(self) -> dict:
        import hashlib
        cards = [int(t.num_embeddings) for t in self.tables]
        dim = int(self.tables[0].weight.shape[1])
        cards_bytes = ",".join(str(c) for c in cards).encode("ascii")
        return {
            "schema_version": "recad.frontend/2",
            "impl": "per_column_dense",
            "cards": cards,
            "cards_hash": hashlib.sha256(cards_bytes).hexdigest(),
            "dim": dim,
            "total_rows": int(sum(cards)),
            "offset_hash": None,
            "pooling": "mean",
            "init_mode": "normal(0,0.02)",
            "requested_rank": None,
            "backend": "torch.nn.Embedding (per column)",
            "actual_ranks": None,
            "padded_rows": None,
            "reuse": None,
            "split": None,
            "factor_shape": None,
        }

    def check_compat(self, meta: dict) -> None:
        if not isinstance(meta, dict):
            raise ValueError("checkpoint metadata missing; refusing to load")
        mine = self.metadata()
        for key in ("schema_version", "impl", "cards", "cards_hash", "dim",
                    "total_rows", "offset_hash", "pooling", "init_mode",
                    "requested_rank", "backend", "actual_ranks", "padded_rows",
                    "reuse", "factor_shape"):
            if key not in meta or meta[key] != mine[key]:
                raise ValueError(
                    f"checkpoint incompatible: {key} {meta.get(key)!r} != current {mine[key]!r}"
                )



class FlatFeatureDetector(DetectorBase):
    """Base for detectors that consume a single flat feature vector.

    Feature vector = [dense measurements | pooled sparse embedding].
    Autoencoder, LSTM-as-MLP and other tabular baselines inherit this.
    """

    def __init__(self, spec: DataSpec, cfg: Dict, name: str,
                 emb_dim: Optional[int] = None,
                 h_matrix: Optional[np.ndarray] = None) -> None:
        super().__init__(spec, cfg, name)
        if emb_dim is None:
            emb_dim = resolve_emb_dim(cfg)
        self.embedding = SparseEmbeddingFrontend(spec.sparse_cardinalities, emb_dim)
        # Per-dimension standardisation of the assembled feature vector, the same procedure the
        # sequence detectors apply to their channel blocks. Without it the dense block and the
        # pooled embedding differ in scale by four orders of magnitude (see check_flat_scale.py),
        # and the larger block dominates the first linear layer.
        #
        # DEFAULT FALSE ON PURPOSE: the reported autoencoder numbers were produced without
        # this step, so a fresh clone must reproduce them. Enabling it moves that baseline
        # from about 0.49 to 0.52 AUROC, which is a different result and must be reported.
        self.normalise_features = bool(
            ((cfg.get("baselines", {}) or {}).get("autoencoder", {}) or {})
            .get("normalise_features", False))
        self.register_buffer("_flat_mu", torch.zeros(0), persistent=False)
        self.register_buffer("_flat_sd", torch.ones(0), persistent=False)

        self.in_dim = spec.num_dense + emb_dim

        # Optional residual input. See the module docstring of
        # `_add_residual_input.py` for why this exists.
        bcfg = (cfg.get("baselines", {}) or {})
        self.input_mode = str(bcfg.get("input_mode", "dense")).lower()
        self._proj = None
        if self.input_mode == "residual":
            if h_matrix is None:
                warnings.warn(
                    f"{name}: input_mode='residual' requested but the contract has no "
                    "h_matrix; falling back to raw measurements. The run is NOT the "
                    "residual-input condition.",
                    RuntimeWarning, stacklevel=2,
                )
                self.input_mode = "dense"
            else:
                H = np.asarray(h_matrix, dtype=np.float64)
                q, r = np.linalg.qr(H)
                keep = np.abs(np.diag(r)) > 1e-10
                self._proj = q[:, keep]          # orthonormal basis of col(H)

    def _to_residual(self, dense: torch.Tensor) -> torch.Tensor:
        """z - H (H^T H)^-1 H^T z, i.e. the component outside col(H)."""
        if self._proj is None:
            return dense
        P = torch.as_tensor(self._proj, dtype=dense.dtype, device=dense.device)
        return dense - (dense @ P) @ P.T

    def features(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        # Both halves must sit on the module's device. The loader puts the batch on
        # CPU; the tables and projections move with the model. Moving here keeps the
        # lookup and the concatenation consistent without either side assuming.
        dev = next(self.parameters()).device
        dense = batch["dense"].to(dev)
        if self.input_mode == "residual":
            dense = self._to_residual(dense)
        pooled = self.embedding(batch["sparse"].to(dev))
        out = torch.cat([dense, pooled], dim=1)
        # Inert until `fit` has estimated the statistics; see __init__.
        if self.normalise_features and self._flat_sd.numel() == out.shape[1]:
            out = (out - self._flat_mu.to(out.dtype)) / self._flat_sd.to(out.dtype)
        return out

    def _estimate_feature_statistics(self, train_loader) -> None:
        """Per-dimension mean and standard deviation on the TRAIN split.

        One pass before any gradient step, so the transform is fixed preprocessing the
        optimiser cannot game. Inert when normalisation is off.
        """
        if not self.normalise_features:
            return
        # Markers either side of the statistics pass, flushed so they survive a native crash.
        # Their purpose is to separate "crash inside this pass" from "crash later" using evidence
        # rather than timing.
        import sys as _sys
        if __import__('os').environ.get('_DSH_STATS_MARKERS'):
            print('STATS-PASS-BEGIN', flush=True)
            _sys.stdout.flush()
        total_sum = None
        total_sq = None
        count = 0
        with torch.no_grad():
            for batch in train_loader:
                f = self._raw_features(batch)
                total_sum = f.sum(dim=0) if total_sum is None else total_sum + f.sum(dim=0)
                total_sq = (f ** 2).sum(dim=0) if total_sq is None else total_sq + (f ** 2).sum(dim=0)
                count += int(f.shape[0])
        if count > 0 and total_sum is not None:
            mean = total_sum / count
            var = torch.clamp(total_sq / count - mean ** 2, min=1e-12)
            self._flat_mu = mean.detach()
            self._flat_sd = var.sqrt().detach().clamp_min(1e-6)
        if __import__('os').environ.get('_DSH_STATS_MARKERS'):
            print(f'STATS-PASS-END count={count}', flush=True)
            _sys.stdout.flush()
        # release the accumulators before training: on the largest system they are what the
        # optimiser then has no room for
        total_sum = None
        total_sq = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


    def _raw_features(self, batch):
        """The assembled vector before standardisation, used to estimate the statistics."""
        dev = next(self.parameters()).device
        dense = self._to_residual(batch["dense"].to(dev)) if self.input_mode == "residual" else batch["dense"].to(dev)
        pooled = self.embedding(batch["sparse"].to(dev))
        return torch.cat([dense, pooled], dim=1)

    def extra_metrics(self, y_true, y_score, attack_type=None):
        return {
            "embedding_rows": float(self.embedding.embedding_rows()),
            "embedding_bytes": float(self.embedding.embedding_bytes()),
        }


def make_mlp(in_dim: int,
             hidden: List[int],
             out_dim: int = 1,
             dropout: float = 0.0) -> nn.Sequential:
    layers: List[nn.Module] = []
    prev = in_dim
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)
class ColumnOffsetFrontend(nn.Module):
    """One global embedding bag fed by offset-shifted column ids.

    ``SparseEmbeddingFrontend`` gives every column its own table, so ``sparse[:, i]``
    is a local id. A single global bag needs ``global_id = local_id + offset_i``; without
    the offsets two different columns would alias onto the same rows. This class applies
    that mapping and is the only production entry point for the TT arm of the pair
    experiment (see ``baselines/_sequence.py``).
    """

    def __init__(self, cardinalities, dim: int, impl: str = "dense", rank: int = 32,
                 init_std: float = 0.02) -> None:
        super().__init__()
        cards = [int(c) for c in cardinalities]
        if not cards or any(c <= 0 for c in cards):
            raise ValueError(f"cardinalities must be positive, got {cards}")
        self.cards = cards
        self.dim = int(dim)
        self.total_rows = int(sum(cards))
        self.impl = impl
        self.rank = int(rank) if impl == "tt" else None
        offsets, running = [], 0
        for c in cards:
            offsets.append(running)
            running += c
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long))
        if impl == "dense":
            self.bag = nn.EmbeddingBag(self.total_rows, self.dim, mode="mean")
            nn.init.normal_(self.bag.weight, mean=0.0, std=init_std)
        elif impl == "tt":
            from recad.tt_table import TTEmbeddingBag
            # reuse=False is deliberate: the prefix-grouping lookup path measured
            # 573x the dense frontend against 1.20x for the plain einsum path on
            # the IEEE-57 vocabulary (diagnostic `_scratch/diag_tt_path_57.py`).
            self.bag = TTEmbeddingBag(num_rows=self.total_rows, dim=self.dim,
                                      rank=rank, mode="mean", reuse=False)
        else:
            raise ValueError(f"impl must be 'dense' or 'tt', got {impl!r}")

    def global_ids(self, sparse: torch.Tensor) -> torch.Tensor:
        self._validate(sparse)
        return sparse + self.offsets.to(sparse.device)
    def _validate(self, sparse: torch.Tensor) -> None:
        if sparse.dim() != 2:
            raise ValueError(f"sparse must be (B, S), got {tuple(sparse.shape)}")
        if sparse.shape[1] != len(self.cards):
            raise ValueError(f"expected {len(self.cards)} sparse columns, got {sparse.shape[1]}")
        if sparse.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"sparse ids must be int32/int64, got {sparse.dtype}")
        if sparse.numel() and int(sparse.min()) < 0:
            raise ValueError("sparse ids must be non-negative")
        limits = torch.tensor(self.cards, dtype=sparse.dtype, device=sparse.device)
        if sparse.numel() and bool((sparse >= limits).any()):
            raise ValueError("sparse id outside column cardinality")


    def forward(self, sparse: torch.Tensor) -> torch.Tensor:
        self._validate(sparse)                       # validation runs even for empty batches
        if sparse.shape[0] == 0:
            return torch.zeros((0, self.dim), dtype=torch.float32, device=sparse.device)
        return self.bag(self.global_ids(sparse))

    # -- checkpoint compatibility -------------------------------------------
    def offset_hash(self) -> str:
        import hashlib
        return hashlib.sha256(self.offsets.cpu().numpy().tobytes()).hexdigest()

    def metadata(self) -> dict:
        import hashlib
        cards_bytes = ",".join(str(c) for c in self.cards).encode("ascii")
        meta = {
            "schema_version": "recad.frontend/2",
            "impl": str(self.impl),
            "cards": list(self.cards),
            "cards_hash": hashlib.sha256(cards_bytes).hexdigest(),
            "dim": int(self.dim),
            "total_rows": int(self.total_rows),
            "offset_hash": self.offset_hash(),
            "pooling": "mean",
            "init_mode": "normal(0,0.02)",
            "requested_rank": None,
            "backend": "torch.nn.EmbeddingBag",
            "actual_ranks": None,
            "padded_rows": None,
            "reuse": None,
            "split": None,
            "factor_shape": None,
        }
        if self.impl == "tt":
            t = self.bag.table
            meta["backend"] = "recad.tt_table.TTEmbeddingTable"
            meta["requested_rank"] = int(self.rank)
            meta["init_mode"] = str(getattr(t, "init_mode", "unknown"))
            meta["padded_rows"] = int(getattr(t, "padded_rows", 0) or 0)
            meta["reuse"] = bool(getattr(t, "reuse_enabled", False))
            try:
                meta["actual_ranks"] = [int(r) for r in t.ranks()]
            except Exception:
                meta["actual_ranks"] = None
            shape = getattr(t, "shape_meta", None)
            if shape is not None:
                meta["factor_shape"] = {
                    "m": [int(x) for x in shape.m],
                    "n": [int(x) for x in shape.n],
                }
        return meta

    def check_compat(self, meta: dict) -> None:
        """Refuse a checkpoint whose frontend semantics differ from this table.

        Every field that can change the row mapping or the value of a lookup is
        compared; ``split`` is excluded because the TT table does not store it, but
        the factorisation shape is compared instead.
        """
        if not isinstance(meta, dict):
            raise ValueError("checkpoint metadata missing; refusing to load without compatibility data")
        required = ("schema_version", "impl", "cards", "cards_hash", "dim", "total_rows",
                    "offset_hash", "pooling", "init_mode", "requested_rank",
                    "backend", "actual_ranks", "padded_rows", "reuse", "factor_shape")
        missing = [k for k in required if k not in meta]
        if missing:
            raise ValueError(f"checkpoint metadata missing {missing}")
        mine = self.metadata()
        for key in required:
            if meta[key] != mine[key]:
                raise ValueError(
                    f"checkpoint incompatible: {key} {meta[key]!r} != current {mine[key]!r}"
                )



    def compression_ratio(self) -> float:
        dense = self.total_rows * self.dim * 4
        return float(dense / max(1, self.embedding_bytes()))

    def embedding_rows(self) -> int:
        return int(self.total_rows)

    def embedding_bytes(self) -> int:
        if self.impl == "tt":
            return int(self.bag.footprint_bytes())
        return int(self.bag.weight.numel() * self.bag.weight.element_size())

    def footprint_bytes(self) -> int:
        """Same quantity as `embedding_bytes`, under the name the analysis scripts use.

        `code/analysis/tt_overhead_actual_57.py` calls `model.footprint_bytes()` on
        every arm. That method existed when the frozen L3a JSON was produced and had
        since been dropped from this class, so the script could not be re-run against
        the current tree -- found 2026-11-26 while re-measuring L3a.
        """
        return self.embedding_bytes()
