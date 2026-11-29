# Schematic figure sources (TikZ)

The two schematics are drawn here as standalone TikZ documents and included in
`paper/main.tex` as PDFs, the same way the data figures are. Nothing here is
generated from experiment output; every number printed inside them is an
algebraic quantity that must match the manuscript and the bundle manifest.

`slab.tex` holds the palette and the isometric `\slab` macro. **Both figures
`\input` it and neither redefines it.** Verified 2026-11-26 by perturbing the
front-face line width in `slab.tex` from 0.45 pt to 1.30 pt: both
`fig_frontends.pdf` and `fig_lookup.pdf` changed; restoring the file restored the
rendered geometry. (PDF bytes are not bit-reproducible across runs because the
PDFs carry a creation date, so the check is reactivity of the drawing, not
equality of the file.)

## Build

```
cd paper/figs/src
pdflatex -interaction=nonstopmode -halt-on-error fig_frontends.tex
pdflatex -interaction=nonstopmode -halt-on-error fig_lookup.tex
cp fig_frontends.pdf fig_lookup.pdf ..
pdftoppm -png -r 300 ../fig_frontends.pdf ../fig_frontends
pdftoppm -png -r 300 ../fig_lookup.pdf    ../fig_lookup
```

`mathptmx` is loaded so the figure text is Times, matching the IEEE Access body
font. Printed sizes: Fig. 1 is 7.00 × 2.08 in, Fig. 2 is 6.43 × 2.18 in; both are
two-column floats included at `\textwidth`, so the 7 pt source text lands at
7.1–7.8 pt.

## What each figure states, and where it comes from

`fig_frontends.tex` (manuscript Fig. 1):

| Item in the figure | Source of truth |
|---|---|
| eight cardinalities, $d=64$, $N=1{,}028{,}188$ | bundle manifest: `frontend.cards`, `.dim`, `.total_rows` |
| dense arm: eight tables, $P=65{,}804{,}032$ | Eq. (5); manifest `impl="per_column_dense"` |
| TT arm: three cores, $\tilde{N}=101^3$, ($m_1,m_2,m_3)=(101,101,101)$, $(n_1,n_2,n_3)=(2,4,8)$, $r=(32,32,1)$, row $\mathrm{off}_j+i$, $P=446{,}016$ | Eq. (5); manifest `factor_shape`, `actual_ranks`, `padded_rows` |
| **token $[\mathbf{z}_t;\mathbf{r}_t;\boldsymbol{\nu}_t]\in\mathbb{R}^{3m}$** | `baselines/_sequence.py`: `physics_features` defaults to **true** (line 104), the bundle config does not override it, `physics_channels = 3` (line 114) and `in_dim = 3 * num_measurements` (line 119) |
| **linear $3m\to128$ and positional encoding** | `_sequence.py:241` (`self.input_proj(...)`) and `baselines/transformer.py` (`PositionalEncoding` before the encoder) |
| detector: 3-layer Transformer, $d_{\text{model}}=128$, ff 256 | `baselines.transformer` config block |
| pool (mean, max, std), head on $[\text{pooled};e]$ | `_sequence.py:243-245` |
| $\tau$ = 99th percentile of benign validation | Section V-B |

The three cores are drawn at equal width on purpose: their parameter counts are
$6{,}464$, $413{,}696$ and $25{,}856$, so core *width* in the drawing does not
encode size, and nothing in the figure claims that it does.

`fig_lookup.tex` (manuscript Fig. 2) is the logical tensor-network reading of
Eq. (4): flat index split into three mode indices, one slice per core, ranks
contracted, $2\times4\times8$ flattened to 64. The gathers are the dense-index
gathers of `TTEmbeddingTable._core_slices`. **It is a logical diagram, not the
exact runtime path:** the RQ1 bundles run with `frontend.reuse = true`, so
`lookup` dispatches to `_contract_with_reuse` (prefix-sharing) rather than to
`_contract_all`, which is the reference path. The figure does not show the
prefix-sharing layer.

## Artefacts as of 2026-11-26

| File | Bytes | SHA-256 |
|---|---|---|
| `src/slab.tex` | 848 | `110ac69e7b4b80640978b6d8ed969869b8d46c68f11e033979caa2c638cd773a` |
| `src/fig_frontends.tex` | 4,726 | `6c026ad1c93a04f7c4c4c9fadba139501f61295ff106eb91117a49101f157753` |
| `src/fig_lookup.tex` | 3,559 | `2dd5939d1ec3815cab7aed22106a9e2d1d2fd286489620354589bc852f257c76` |
| `fig_frontends.pdf` | 79,652 | `d50832682f2b46102c349e1661ccd8fae0706ffd28cce7338552fb403690bb76` |
| `fig_lookup.pdf` | 76,675 | `beea38119b538b5cd866b7bf498a766f38b38de7d0eaa5ac2d299c67fbb5bf25` |

The PDFs include a creation timestamp, so a recompile changes their bytes even
when nothing in the drawing changed. Treat the PDF hashes as identity of the
included artefact, not as a reproducibility check; the reproducibility check is
that the `.tex` sources compile with the command above.
