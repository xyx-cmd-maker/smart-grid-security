# C1 四层台账（value / derivation / artifact / hash+commit）

> 口径：`value` 是论文里出现的数；`derivation` 是从 artifact 字段出发的算式；
> `artifact` 是可打开的文件 + 字段；`hash+commit` 是内容哈希（必要时附脚本所在提交）。
> **结果文件随本仓库发布**，因此 artifact 的同一性由 **SHA-256** 直接确定；manifest 里的
> `source_commit` 只作历史字段保留，不用于定位当前代码。

| # | value | derivation | artifact | hash + commit |
|---|---|---|---|---|
| 1 | 147.54× | `dense_parameters / tt_parameters` = 65,804,032 / 446,016 = **147.5374**；TT 参数由核形状 $r_{k-1}m_k n_k r_k$ 逐项相加（`paper/main.tex` App. A） | `code/results_tt_ablation/tt_overhead_57.json` 字段 `dense_parameters`、`tt_parameters`；核形状取自 `p5_s0/bundle_tt_offset/manifest.json` 的 `frontend.actual_ranks=[32,32,1]`、`factor_shape` | json `02e01374501b8f0b3cf44cf599794cc7c0d4d89eab450d1374ee9f7db82e57af`；脚本 `code/analysis/tt_overhead_57.py` sha `6dd304c2835949aa82932c06044a783e8830988ec682d0976e3770fc4844891a` |
| 2 | 53.27×（254.09 MiB → 4.77 MiB） | 4 个文件字节和 266,434,417 / 5,001,765 = **53.2681**；文件数 4 / 4 | `code/results_tt_ablation/p5_s0/bundle_per_column_dense/` 与 `bundle_tt_offset/`（`state.pt`+`scores.npz`+`manifest.json`+`bundle.sha256`） | dense manifest `9ed640e0daf1d41a3fe0d49ddd0b5efac8cb602f9ba1f0dd7767b5ddcd6a87e5`；tt manifest `3e8fa3f6bb9060cddc0a9f178e5cb1848843d78d311b6207e28b15729434b792`（内含 `frontend.reuse=false`）；两者 `source_commit = 797ac9697fe64fee42e7254fd22b68590c69bb10` |
| 3a | **1.4176×**（三次重测 1.2566–1.4176×） | `tt median_ms / per_column_dense median_ms` = 10.529 / 7.427 = **1.4176**；另两次 1.3094 / 1.2566（component 基准：batch 512、warmup 2、3 trials × 5 steps、取 15 步中位数） | `code/results_tt_ablation/tt_overhead_actual_57.json` 字段 `tt_vs_per_column_ratio_median`（及 `results.*.median_ms`）；重复运行 `.repeat2.json` / `.repeat3.json` | json `8a5f465c8c2264c7f95afb979045ddb58ff8d18b156256cee043be94a6ba76fc`；脚本 `code/analysis/tt_overhead_actual_57.py` sha `27e8cbc3fa8b60cc9bcddef806fa7e2db7bf8aa1a0f562683eeaad49f3acdf97` |
| 3b | ~~426.24×~~ **已退役** | 同一脚本在 **grouping 路径**（`reuse=True` → `_contract_with_reuse`，逐步对 479 个前缀组 + 4,096 个成员做 Python 循环）下的读数：2,400.90 / 5.6327 = 426.2438。**不代表 TT 的开销**，是一条失效优化路径的开销 | `code/results_tt_ablation/tt_overhead_actual_57.grouping-path.json`（原文件名保留为历史副本） | `bce6424fbb9b087ce6bce221e10ff83164fb311e4a28fdfb5b9b596c12b7cfab`。同协议下的对照：plain einsum = 1.1988×、grouping = 573.64× |
| 4 | 4 vs 4 | 两 bundle 目录下的文件数 | 同 #2 | 同 #2 |
| 5 | 82.80×（上限） | 266,434,417 / 3,217,701 = **82.8027**；3,217,701 = 非嵌入 checkpoint + scores + manifest + sha256 | 由 #2 四个文件与 #6 的非嵌入量推导，无新增 artifact | 派生量，见 `paper/figs/figure-data.json` → `rq1_ceiling` |
| 6 | 3,170,874 / 3,170,057 B | `state.pt − 4×P`：266,387,002−4×65,804,032；4,954,121−4×446,016；差值 **817 B**（0.0258%） | 同上 `state.pt`；$P$ 取自 #1 | 同 #2、#1 |
| 7 | **0.0017**（配对 AUC 差上界；raw 最大 **0.0016356666392304264**，**显示**为 0.00164） | 5 seeds × 3 families 的 test-split 配对差 `AUC_TT − AUC_dense` 的绝对值最大者 = **0.0016356666392304264**；同族均值 stealthy **+0.00040**、redist **+0.00004**、random **0**。**0.00164 是五位显示值，不是 exact maximum**；0.0017 才是"at most"的界 | `code/results_tt_ablation/auc_parity_paired.json` 字段 `per_family.*.max_abs_diff`、`mean_auc_dense` / `mean_auc_tt` | json `a342bd5355e3ee0913b8a55082c6f3b157c25ab1c4e087f6ca9bd05051464529`；脚本 `code/analysis/auc_parity_paired.py` sha `70aac8313bd727332d1777988ea6653728d8e1875274e8c6330f6c206155394c`；回执 `auc_parity_receipt.json` |
| 8 | **−0.18 pp**（95% CI **[−1.43, +1.06]**，单侧下界 **−1.14**） | 阈值 = 每臂 benign 验证分数的 99 分位（1% 目标 FPR，test 不重调）；test 上 stealthy 检出率 dense **0.9897±0.0011**、TT **0.9879±0.0095**（n=5，SD 用 ddof=1）；配对差均值 −0.18 pp，t(0.975,4)=2.776 | `code/results_tt_ablation/matched_fpr_paired.json` 字段 `dense[].test_stealthy`、`tt[].test_stealthy`、`paired_diff_mean`、`ci95_two_sided`、`ci95_one_sided_lower`、`ni_established=false` | json `8edce7a073e59c9cc973463762d21b767005449ff4f3745d30f8c214c052c828`；脚本 `code/analysis/matched_fpr_paired.py` sha `cca5aa39e4db886df4aa62840d9f7d2964e2405ca87cdaf39b320a19cf17966a`；回执 `matched_fpr_receipt.json` |
| 9 | **1.20× / 574×**（同一张 TT 表的两种收缩策略） | `tt_plain_einsum.median_ms / per_column_dense.median_ms` = 5.9107 / 4.9306 = **1.19878**（论文 1.20×）；`tt_reuse_default` = 2,828.4074 / 4.9306 = **573.6437**（论文 574×）；二者相差 **478.5 倍**，论文只写 "nearly 500"（不写 478，避免与 574/1.20 = 478.3 的舍入不一致）。**数值一致性另测**：同一模型、同一 4,096 个 lookup 各求值一次，输出 max\|Δ\| = **6.984919e-10**，最大分量 3.1038e-3，相对 **2.25e-7 ≈ 1.9 个 float32 eps**；逐元素全等 7,190 / 32,768（**非逐位相同**）。**计时用的是分别初始化的三个模型**；等价性比的是 **frontend 输出 512×64**，不是 4,096 个 lookup 的每一维。`paper_reports.l3a_ratio = 426.2438` 是**历史字段（superseded）**，不得当作当前性能 | `code/results_tt_ablation/l3a_impl_compare.json` 字段 `ratio_vs_dense`、`grouping.n_groups=479`、`grouping.rows_per_step=4096`、`grouping.mean_group_size=8.5511`；`l3a_impl_equivalence.json` 字段 `max_abs_diff`、`output_abs_max`、`n_exactly_equal`、`protocol.one_model_two_paths`、`output_shape` | compare json `631b0c780de880cbf94b6ff1193e361ef4b5b627637a869eaa7972a24600d523`；equivalence json `29684e8f770ff3e7…`；脚本 `code/analysis/l3a_impl_equivalence.py` sha `8ed1d291d120d961…` |
| 10 | **0.9981 / 0.9981 / 0.9981**（稀疏块打乱三个尺度下的 stealthy AUC） | 冻结 dense seed-0 臂，test 4,500 窗口；**全局**一次置换（改动了 **4,495**/4,500 个 logit）、**batch 内**置换、**每个攻击族层内**置换（含 benign），三者 stealthy AUC 都是 0.9981，与 intact 相同 → 依赖度 **0.0000**。对照：打乱时间顺序 0.9981→**0.8816**，阈值虚警 1.0%→**99.4%**。旧探针只在 batch 内置换，而 test loader 不打乱样本；本行改用全域置换。 | `code/results_tt_ablation/sparse_pairing_probe.json` 字段 `variants.*.auc_stealthy`、`variants.sparse_global.n_logits_differing_from_intact`、`interpretation.pairing_dependence_global`；旧记录 `detection_mechanism_probe.json` | json `965594fc36c895cfe7548b87f8d02e41ba7deaa18e7a5fdf0d56f0594d2ae887`（3,106 B）；**自写回执** `sparse_pairing_probe_receipt.json`（610 B / `a7d5abec600101c4…`，记 script/stdout/json 三哈希）；stdout `sparse_pairing_probe_stdout.txt`（637 B）；脚本 `code/analysis/sparse_pairing_probe.py` sha `200aeb0ce174ff8ca7a8054f14199e96c344f8839c9ba993936b14debfdc4b12`；两文件都读同一批四个 bundle 文件并逐个校验 SHA-256 |

## 复核命令

```powershell
python paper/figs/verify_numbers.py     # 打印 #1 #2 #3a #5 #6 #7 #8 #9 与 RQ2 全部数值
python paper/figs/write_gate_receipt.py # 跑同一道门并归档 stdout + meta 回执
python paper/figs/make_figures.py       # 重绘 fig 1–3 并写出 figure-data.json（含 9 个 sweep 文件与 2 个成本文件的 SHA-256）
python code/analysis/auc_parity_paired.py    # 重建 #7
python code/analysis/matched_fpr_paired.py   # 重建 #8
python code/analysis/l3a_impl_equivalence.py # 重建 #9 的数值一致性一半（约 5 秒，不进训练）
```

