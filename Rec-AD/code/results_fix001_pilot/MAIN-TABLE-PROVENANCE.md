# Four-system main table — provenance

> **Corrected 2026-11-19** after the audit at `REC-AD-AUDIT-PACK20-2026-11-19`.
> Three errors in the first version are fixed here and named so they are not
> repeated: the record counts ignored the GAT OOM row, the commit was described
> as seven paths when `dae06ad` touches eight, and the SHA256 column did not say
> which byte stream it hashes.

## What the numbers are and are not

The table covers `4 systems x 9 detectors x 3 seeds = 108` cells. The raw record
count is **112**, because two extra rows ride along:

- IEEE-14: `GAT x 3 seeds` (the file is `fix001full14`, a full run);
- IEEE-118 seed 0: `GAT seed 0` with `train_oom = 1` and no metrics.

Both GAT rows are excluded from the 108-cell matrix. The exclusion is a rule, not a
convenience: a row without a pooled AUROC cannot enter a column of pooled AUROCs.
The IEEE-118 file therefore holds **10** raw records, not 9.

## Classes

| mark | meaning |
|---|---|
| `HISTORICAL` | produced 2026-10-29, before the shared-adjacency collate fix (`e16128e`) and before `config.effective` existed; effective configuration is **not** readable from the file |
| `CURRENT-HARNESS` | produced after `e16128e`; carries `config.effective` |

`CURRENT-HARNESS` is a statement about when the file was written, not proof that a
particular commit produced it. No per-run commit was recorded at the time, so the
producing commit is **UNKNOWN** for every file here. Making that provable needs the
Gate 0 record (commit + data SHA + config + command) and a re-run.

## Files

| system | class | raw records | in 108-cell matrix | effective block | generated_at | data_file recorded | file |
|---|---|---:|---:|---|---|---|---|
| IEEE-14 | HISTORICAL | 30 | 27 | **no** | 2026-10-29 | `ieee14_fix001.npz` | `results_tsg001_pilot/baselines_ieee14_fix001_local_fix001full14.json` |
| IEEE-57 | CURRENT-HARNESS | 9 | 9 | yes | 2026-11-19 | `ieee57_fix001.npz` | `results_fix001_pilot/baselines_ieee57_fix001_local_fix001_57_s0_probe.json` |
| IEEE-57 | CURRENT-HARNESS | 18 | 18 | yes | 2026-11-19 | `ieee57_fix001.npz` | `results_fix001_pilot/baselines_ieee57_fix001_local_fix001_57_s12.json` |
| IEEE-118 | HISTORICAL | 10 | 9 | **no** | 2026-10-29 | `ieee118_fix001.npz` | `results_tsg001_pilot/baselines_ieee118_fix001_local_fix001_118_s0.json` |
| IEEE-118 | CURRENT-HARNESS | 18 | 18 | yes | 2026-11-19 | `ieee118_fix001.npz` | `results_fix001_pilot/baselines_ieee118_fix001_local_fix001_armC_s12.json` |
| IEEE-300 | CURRENT-HARNESS | 27 | 27 | yes | 2026-11-19 | `ieee300_fix001.npz` | `results_fix001_pilot/baselines_ieee300_fix001_local_fix001_300_s012.json` |

Totals: **112 raw**, **108 in matrix**.

## Known defect in the IEEE-14 file

`config.data.path` in that file still reads `ieee118.npz` while the experiment name and
the top-level `data_file` both read `ieee14_fix001.npz`. This is the documented D2 defect
— the `config` block records the default config file rather than the effective one — and
it predates the `effective` block. The top-level `data_file` and the experiment name are
the reliable fields in that row; the `config` block is not.

## SHA256

Hashed over the working-tree bytes as they sit on disk, which is CRLF on this machine.
A Git blob is stored with LF, so `git show HEAD:<path> | sha256sum` will differ even where
the text is identical. Both are recorded below so neither can be mistaken for the other.

| file (as passed to `git add`) | working-tree (CRLF) | logical (LF-normalised) |
|---|---|---|
| `baselines_ieee14_fix001_local_fix001full14.json` | `aed64fe4622aa2308d9808919b81e86ce5ea5c10b5333a24fed30dca12e0a9cd` | `f969bf495bd89289e614d1ddc5b47b7dca37342848031fcf07d33a724bbd444c` |
| `baselines_ieee57_fix001_local_fix001_57_s0_probe.json` | `a66d610d28ecea7dc0969301dca3c5a57bf1107db134775bbb589e6f33eb1670` | `441183f819d779ba4907ec7009b7fad3a7cf348d3b2d8913829549f9c43f1b80` |
| `baselines_ieee57_fix001_local_fix001_57_s12.json` | `eb99892d71371994c03082ce085d603e3715ea95c0423af5e1c9c41a8453451a` | `72508ff6af7937dc384c0320d6dd3b461ea4d4715da2457ad1db9a0ed2e052bd` |
| `baselines_ieee118_fix001_local_fix001_118_s0.json` | `80f5e5d5a08d0817ccffbf9f8e5e652438ed0b72784a949905748dc3d1994083` | `ed00fe6919e672c721a14c7ba485660f47935c6ef6aaaa5e79c6cc3cb59b3581` |
| `baselines_ieee118_fix001_local_fix001_armC_s12.json` | `f4aacec9d924e907bddfeb4f7389de0446fdb4dccc92f248a9499aac84b4c2d3` | `8e650df6aa81170a1a5c7a9a5888696bff69c08a80b5f15a5cf5d91601378cd4` |
| `baselines_ieee300_fix001_local_fix001_300_s012.json` | `7c55be34315665e8325c7700f998eb3404608e3d0cd5a3fb65a705006345b04e` | `525966eeccf0f1e7bc89ec7b9f5885ed782094b236a0a336bc8bb6f31bebbf3c` |

## Reproducibility status

The table is **not** reproducible from a single commit. Two of six files are `HISTORICAL`
and were produced by code that no longer exists in the tree; the other four were produced
after the collate fix but carry no recorded commit. Re-running IEEE-14 and IEEE-118 under
the current harness is the only way to close this, and it is not done here.
