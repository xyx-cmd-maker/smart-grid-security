"""Frontends for the TT/no-TT pair.

`ColumnOffsetFrontend` lives in ``baselines/_common.py`` because that is the module the
production Transformer imports; this file re-exports it for the analysis scripts and
keeps the per-column reference used by the self-test.
"""
import torch
import torch.nn as nn

from baselines._common import ColumnOffsetFrontend  # re-exported

__all__ = ["ColumnOffsetFrontend", "PerColumnDenseFrontend"]


class PerColumnDenseFrontend(nn.Module):
    """Reference frontend copied from ``baselines._common.SparseEmbeddingFrontend``."""

    def __init__(self, cardinalities, dim: int, init_std: float = 0.02) -> None:
        super().__init__()
        self.tables = nn.ModuleList([nn.Embedding(int(c), dim) for c in cardinalities])
        for t in self.tables:
            nn.init.normal_(t.weight, mean=0.0, std=init_std)

    def forward(self, sparse: torch.Tensor) -> torch.Tensor:
        cols = [self.tables[i](sparse[:, i]) for i in range(sparse.shape[1])]
        return torch.stack(cols, dim=1).mean(dim=1)

    def footprint_bytes(self) -> int:
        return int(sum(t.weight.numel() * t.weight.element_size() for t in self.tables))

    def embedding_rows(self) -> int:
        return int(sum(t.num_embeddings for t in self.tables))

    def embedding_bytes(self) -> int:
        return int(self.footprint_bytes())