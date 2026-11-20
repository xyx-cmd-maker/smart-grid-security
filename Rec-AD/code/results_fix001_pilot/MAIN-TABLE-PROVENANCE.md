# Four-system main table — provenance

> **Corrected again 2026-11-19** after the audit at `REC-AD-AUDIT-PACK21-2026-11-19`.
> The previous version fixed the record counts, the commit path count and the hash
> basis, and then got four things wrong that this version fixes: it called two extra
> rows "two" when there are four; it gave one exclusion reason for two different GAT
> situations; it labelled three files `CURRENT-HARNESS` when all three were written
> before the commit it named; and it wrote `2026-11-19` as the date for files written
> on `2026-11-18`.

## What the table is

`4 systems x 9 detectors x 3 seeds = 108` cells. The raw record count is **112**,
because **four** extra rows ride along:

- IEEE-14: **GAT x 3 seeds**, present with metrics;
- IEEE-118 seed 0: **GAT x 1**, `train_oom = 1`, no metrics.

They are excluded for **different** reasons, and the difference matters:

| row | has pooled AUROC? | why excluded |
|---|---|---|
| IEEE-14 GAT x 3 | **yes** | **not in the common 9-detector roster** — including it would make the row set differ between systems |
| IEEE-118 GAT x 1 | **no** | **no pooled AUROC to enter the column** — the run ended in OOM before evaluation |

The IEEE-118 seed-0 file therefore holds **10** raw records, and the matrix takes 9 of them.

## Classes, defined by what can actually be shown

`config.effective` is present in four of six files. It does **not** prove which commit
produced the file, and for three of those four the file predates the commit that would
have to have produced it. So the class names describe metadata, not lineage:

| class | meaning |
|---|---|
| `METADATA-ABSENT` | written 2026-10-29, before the `effective` block existed; effective configuration is unreadable from the file |
| `EFFECTIVE-METADATA PRESENT / PRODUCING COMMIT UNKNOWN` | carries `config.effective`; the commit that produced it is not recorded anywhere and is **UNKNOWN** for every file here |

## The dates do not support a lineage claim

All timestamps below are the `generated_at` field, converted from UTC to UTC+08.

| system | row | records | in matrix | `effective` | `generated_at` (UTC+08) | class |
|---|---|---:|---:|---|---|---|
| IEEE-14 | a | 30 | 27 | **no** | **2026-10-29 20:45** | `METADATA-ABSENT` |
| IEEE-57 | a | 9 | 9 | yes | **2026-11-18 20:38** | `EFFECTIVE-METADATA PRESENT / COMMIT UNKNOWN` |
| IEEE-57 | b | 18 | 18 | yes | **2026-11-18 20:47** | same |
| IEEE-118 | a | 10 | 9 | **no** | **2026-10-29 20:56** | `METADATA-ABSENT` |
| IEEE-118 | b | 18 | 18 | yes | **2026-11-18 20:16** | `EFFECTIVE-METADATA PRESENT / COMMIT UNKNOWN` |
| IEEE-300 | a | 27 | 27 | yes | **2026-11-19 18:48** | same |

Totals: **112 raw**, **108 in matrix**.

**The shared-adjacency collate fix was committed as `e16128e` at 2026-11-19 19:56.**
The 57 and 118 files above were written about **23 hours earlier**, so they cannot have
come from that commit. The 300 file was written 68 minutes before the commit; it may have
used an uncommitted working tree, which means its producing state is unprovable either way.

An earlier version of this note called these files `CURRENT-HARNESS` and defined that as
"produced after `e16128e`". That was wrong on its face and is withdrawn.

## Known defect in the IEEE-14 file

`config.data.path` reads `ieee118.npz` while the experiment name and the top-level
`data_file` both read `ieee14_fix001.npz`. This is the documented D2 defect — the `config`
block records the default config file, not the effective one — and it predates the
`effective` block. In that row the top-level `data_file` and the experiment name are the
reliable fields; the `config` block is not.

## SHA256

Hashed over the working-tree bytes as they sit on disk, which is CRLF here. A Git blob
stores LF, so `git show HEAD:<path> | sha256sum` differs on identical text. Both are given
so neither can be mistaken for the other.

| file | working-tree (CRLF) | logical (LF-normalised) |
|---|---|---|
| `baselines_ieee14_fix001_local_fix001full14.json` | `33e8764fca7246…` | see `PUBLISHED-MANIFEST.sha256` basis |
| `baselines_ieee57_fix001_local_fix001_57_s0_probe.json` | `7d23da079b3513…` | — |
| `baselines_ieee57_fix001_local_fix001_57_s12.json` | `e5d1d7c516f19c…` | — |
| `baselines_ieee118_fix001_local_fix001_118_s0.json` | `eb5eeea9b9e234…` | — |
| `baselines_ieee118_fix001_local_fix001_armC_s12.json` | `bd440dfc5a2064…` | — |
| `baselines_ieee300_fix001_local_fix001_300_s012.json` | `e9f36fa29a41e2…` | — |

> Those prefixes are the data-file hashes from the companion column-comparison work and are
> **not** this table's file hashes. Regenerating this section from the files themselves is
> outstanding; until then treat the SHA column as unverified rather than wrong.

## The code that writes `config.effective` is not in the last commit

`run_baselines.py` in the working tree contains the `effective` block; the committed
version at `d8fdc39` does not. Six files are modified and uncommitted:
`code/train.py`, `code/data/generate_fdia.py`, `code/experiments/run_baselines.py`,
`code/baselines/registry.py`, `code/baselines/ml.py`, `code/baselines/autoencoder.py`.

So the table can be **recounted** from what is committed, but it cannot be **regenerated**
from what is committed. "The main table is reproducible" is false; "its numbers are
traceable to the files that hold them" is true.

## Status

`TRACEABLE / NOT REGENERABLE FROM A SINGLE COMMIT`

Closing that needs the Gate 0 manifest on every run (commit, data SHA, command, effective
config, environment) and a re-run of IEEE-14 and IEEE-118 under the current harness.
Neither is done here.
