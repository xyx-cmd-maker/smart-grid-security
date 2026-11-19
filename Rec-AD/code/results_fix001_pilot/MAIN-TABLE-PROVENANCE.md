# Four-system main table — provenance

Two of the six files predate the current harness: `HISTORICAL` rows were produced on
2026-10-29, before the shared-adjacency collate fix (commit `e16128e`) and before
`config.effective` existed. They carry `data_file` at the top level but their `config`
block is the default file, so the effective configuration cannot be read from them.

| system | kind | records | effective block | generated_at | data_file | file |
|---|---|---:|---|---|---|---|
| IEEE-14 | HISTORICAL | 30 | **no** | 2026-10-29T12:45:48.207674+00:00 | `code\data_cache\ieee14_fix001.npz` | `baselines_ieee14_fix001_local_fix001full14.json` |
| IEEE-57 | CURRENT | 9 | yes | 2026-11-18T12:38:50.871326+00:00 | `code/data_cache/ieee57_fix001.npz` | `baselines_ieee57_fix001_local_fix001_57_s0_probe.json` |
| IEEE-57 | CURRENT | 18 | yes | 2026-11-18T12:47:48.587658+00:00 | `code/data_cache/ieee57_fix001.npz` | `baselines_ieee57_fix001_local_fix001_57_s12.json` |
| IEEE-118 | HISTORICAL | 9 | **no** | 2026-10-29T12:56:18.677991+00:00 | `code\data_cache\ieee118_fix001.npz` | `baselines_ieee118_fix001_local_fix001_118_s0.json` |
| IEEE-118 | CURRENT | 18 | yes | 2026-11-18T12:16:03.551352+00:00 | `code/data_cache/ieee118_fix001.npz` | `baselines_ieee118_fix001_local_fix001_armC_s12.json` |
| IEEE-300 | CURRENT | 27 | yes | 2026-11-19T10:48:09.889104+00:00 | `code/data_cache/ieee300_fix001.npz` | `baselines_ieee300_fix001_local_fix001_300_s012.json` |

## Known discrepancy on the IEEE-14 historical file

`config.data.path` in that file still reads `ieee118.npz` while the top-level
`data_file` reads `ieee14_fix001.npz`. This is the known D2 defect (the `config`
block records the default config file, not the effective one) and predates the
`effective` block. The top-level `data_file` and the experiment name both say 14.

## SHA256

- `code/results_tsg001_pilot/baselines_ieee14_fix001_local_fix001full14.json` — `aed64fe4622aa2308d9808919b81e86ce5ea5c10b5333a24fed30dca12e0a9cd`
- `code/results_fix001_pilot/baselines_ieee57_fix001_local_fix001_57_s0_probe.json` — `a66d610d28ecea7dc0969301dca3c5a57bf1107db134775bbb589e6f33eb1670`
- `code/results_fix001_pilot/baselines_ieee57_fix001_local_fix001_57_s12.json` — `eb99892d71371994c03082ce085d603e3715ea95c0423af5e1c9c41a8453451a`
- `code/results_tsg001_pilot/baselines_ieee118_fix001_local_fix001_118_s0.json` — `80f5e5d5a08d0817ccffbf9f8e5e652438ed0b72784a949905748dc3d1994083`
- `code/results_fix001_pilot/baselines_ieee118_fix001_local_fix001_armC_s12.json` — `f4aacec9d924e907bddfeb4f7389de0446fdb4dccc92f248a9499aac84b4c2d3`
- `code/results_fix001_pilot/baselines_ieee300_fix001_local_fix001_300_s012.json` — `7c55be34315665e8325c7700f998eb3404608e3d0cd5a3fb65a705006345b04e`
