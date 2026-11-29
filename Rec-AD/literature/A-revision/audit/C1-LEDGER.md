# C1 四层台账（value / derivation / artifact / hash+commit）

> 口径：`value` 是论文里出现的数；`derivation` 是从 artifact 字段出发的算式；
> `artifact` 是可打开的文件 + 字段；`hash+commit` 是内容哈希（必要时附脚本所在提交）。
> **`code/results*/` 下的结果文件不在版本控制内**（主仓库 `.gitignore` 是白名单，按设计排除 `results/`），
> 因此 artifact 的同一性由 **SHA-256 + manifest 自带的 `source_commit` 字段** 共同确定，而不是由路径确定。
> **★ 2026-11-26 重测后，`source_commit` 是 `797ac9697fe6…`，该提交的树里没有"关掉 reuse"这一行。**
> **修复已单独提交为 `be79face6ceaabede7a0391e44aa786ef00f2660`**（2026-11-26 15:59:36，
> 3 文件 +29/−8：`tt_table.py` / `model.py` / `_common.py`）。冻结 manifest 里的 `source_commit`
> 是历史字段，**不重写**；运行时的实际代码仍由 manifest 的 `core_source_sha256` 逐文件锁定
> （见 #2 与 Pack 104 §7.5）。
> **★ 检出注意**：仓库 `core.autocrlf = true` 且无 `.gitattributes`，所以该提交**检出后是 CRLF**，
> 而 `core_source_sha256` 是在 **LF 工作副本**上算的 —— 逐字节复现需 `git -c core.autocrlf=false checkout`。

| # | value | derivation | artifact | hash + commit |
|---|---|---|---|---|
| 1 | 147.54× | `dense_parameters / tt_parameters` = 65,804,032 / 446,016 = **147.5374**；TT 参数由核形状 $r_{k-1}m_k n_k r_k$ 逐项相加（`paper/main.tex` App. A） | `code/results_tt_ablation/tt_overhead_57.json` 字段 `dense_parameters`、`tt_parameters`；核形状取自 `p5_s0/bundle_tt_offset/manifest.json` 的 `frontend.actual_ranks=[32,32,1]`、`factor_shape` | json `02e01374501b8f0b3cf44cf599794cc7c0d4d89eab450d1374ee9f7db82e57af`；脚本 `code/analysis/tt_overhead_57.py` sha `6dd304c2835949aa82932c06044a783e8830988ec682d0976e3770fc4844891a` |
| 2 | 53.27×（254.09 MiB → 4.77 MiB） | 4 个文件字节和 266,434,417 / 5,001,765 = **53.2681**；文件数 4 / 4 | `code/results_tt_ablation/p5_s0/bundle_per_column_dense/` 与 `bundle_tt_offset/`（`state.pt`+`scores.npz`+`manifest.json`+`bundle.sha256`） | dense manifest `9ed640e0daf1d41a3fe0d49ddd0b5efac8cb602f9ba1f0dd7767b5ddcd6a87e5`；tt manifest `3e8fa3f6bb9060cddc0a9f178e5cb1848843d78d311b6207e28b15729434b792`（内含 `frontend.reuse=false`）；两者 `source_commit = 797ac9697fe64fee42e7254fd22b68590c69bb10` |
| 3a | **1.4176×**（三次重测 1.2566–1.4176×） | `tt median_ms / per_column_dense median_ms` = 10.529 / 7.427 = **1.4176**；另两次 1.3094 / 1.2566（component 基准：batch 512、warmup 2、3 trials × 5 steps、取 15 步中位数） | `code/results_tt_ablation/tt_overhead_actual_57.json` 字段 `tt_vs_per_column_ratio_median`（及 `results.*.median_ms`）；重复运行 `.repeat2.json` / `.repeat3.json` | json `8a5f465c8c2264c7f95afb979045ddb58ff8d18b156256cee043be94a6ba76fc`；脚本 `code/analysis/tt_overhead_actual_57.py` sha `27e8cbc3fa8b60cc9bcddef806fa7e2db7bf8aa1a0f562683eeaad49f3acdf97` |
| 3b | ~~426.24×~~ **已退役** | 同一脚本在 **grouping 路径**（`reuse=True` → `_contract_with_reuse`，逐步对 479 个前缀组 + 4,096 个成员做 Python 循环）下的读数：2,400.90 / 5.6327 = 426.2438。**不代表 TT 的开销**，是一条失效优化路径的开销 | `code/results_tt_ablation/tt_overhead_actual_57.grouping-path.json`（原文件名保留为历史副本） | `bce6424fbb9b087ce6bce221e10ff83164fb311e4a28fdfb5b9b596c12b7cfab`。对照诊断：`code/_scratch/diag_tt_path_57.py`，同协议下 plain einsum = 1.1988×、grouping = 573.64× |
| 4 | 4 vs 4 | 两 bundle 目录下的文件数 | 同 #2 | 同 #2 |
| 5 | 82.80×（上限） | 266,434,417 / 3,217,701 = **82.8027**；3,217,701 = 非嵌入 checkpoint + scores + manifest + sha256 | 由 #2 四个文件与 #6 的非嵌入量推导，无新增 artifact | 派生量，见 `paper/figs/figure-data.json` → `rq1_ceiling` |
| 6 | 3,170,874 / 3,170,057 B | `state.pt − 4×P`：266,387,002−4×65,804,032；4,954,121−4×446,016；差值 **817 B**（0.0258%） | 同上 `state.pt`；$P$ 取自 #1 | 同 #2、#1 |
| 7 | **0.0017**（配对 AUC 差上界；raw 最大 **0.0016356666392304264**，**显示**为 0.00164） | 5 seeds × 3 families 的 test-split 配对差 `AUC_TT − AUC_dense` 的绝对值最大者 = **0.0016356666392304264**；同族均值 stealthy **+0.00040**、redist **+0.00004**、random **0**。**0.00164 是五位显示值，不是 exact maximum**（审计 104R3-1）；0.0017 才是"at most"的界 | `code/results_tt_ablation/auc_parity_paired.json` 字段 `per_family.*.max_abs_diff`、`mean_auc_dense` / `mean_auc_tt` | json `a342bd5355e3ee0913b8a55082c6f3b157c25ab1c4e087f6ca9bd05051464529`；脚本 `code/analysis/auc_parity_paired.py` sha `70aac8313bd727332d1777988ea6653728d8e1875274e8c6330f6c206155394c`；回执 `auc_parity_receipt.json` |
| 8 | **−0.18 pp**（95% CI **[−1.43, +1.06]**，单侧下界 **−1.14**） | 阈值 = 每臂 benign 验证分数的 99 分位（1% 目标 FPR，test 不重调）；test 上 stealthy 检出率 dense **0.9897±0.0011**、TT **0.9879±0.0095**（n=5，SD 用 ddof=1）；配对差均值 −0.18 pp，t(0.975,4)=2.776 | `code/results_tt_ablation/matched_fpr_paired.json` 字段 `dense[].test_stealthy`、`tt[].test_stealthy`、`paired_diff_mean`、`ci95_two_sided`、`ci95_one_sided_lower`、`ni_established=false` | json `8edce7a073e59c9cc973463762d21b767005449ff4f3745d30f8c214c052c828`；脚本 `code/analysis/matched_fpr_paired.py` sha `cca5aa39e4db886df4aa62840d9f7d2964e2405ca87cdaf39b320a19cf17966a`；回执 `matched_fpr_receipt.json` |
| 9 | **1.20× / 574×**（同一张 TT 表的两种收缩策略） | `tt_plain_einsum.median_ms / per_column_dense.median_ms` = 5.9107 / 4.9306 = **1.19878**（论文 1.20×）；`tt_reuse_default` = 2,828.4074 / 4.9306 = **573.6437**（论文 574×）；二者相差 **478.5 倍**，论文只写 "nearly 500"（不写 478，避免与 574/1.20 = 478.3 的舍入不一致）。**数值一致性另测**：同一模型、同一 4,096 个 lookup 各求值一次，输出 max\|Δ\| = **6.984919e-10**，最大分量 3.1038e-3，相对 **2.25e-7 ≈ 1.9 个 float32 eps**；逐元素全等 7,190 / 32,768（**非逐位相同**）。**审计 104 CF104-7**：计时用的是**分别初始化**的三个模型（只能计时）；等价性比的是 **frontend 输出 512×64**，不是 4,096 个 lookup 的每一维；正文已按此改写。`paper_reports.l3a_ratio = 426.2438` 是**历史字段（superseded）**，不得当作当前性能 | `code/results_tt_ablation/l3a_impl_compare.json` 字段 `ratio_vs_dense`、`grouping.n_groups=479`、`grouping.rows_per_step=4096`、`grouping.mean_group_size=8.5511`；`l3a_impl_equivalence.json` 字段 `max_abs_diff`、`output_abs_max`、`n_exactly_equal`、`protocol.one_model_two_paths`、`output_shape` | compare json `631b0c780de880cbf94b6ff1193e361ef4b5b627637a869eaa7972a24600d523`（`lit*/A-revision/audit/receipts/l3a-path-diagnostic.json` 与 `G:\recad-work\diag\tt_path_57.json` 同哈希）；equivalence json `29684e8f770ff3e7…`；脚本 `code/_scratch/diag_tt_path_57.py` sha `9630fa1628980366…` 与 `code/analysis/l3a_impl_equivalence.py` sha `8ed1d291d120d961…` |
| 10 | **0.9981 / 0.9981 / 0.9981**（稀疏块打乱三个尺度下的 stealthy AUC） | 冻结 dense seed-0 臂，test 4,500 窗口；**全局**一次置换（改动了 **4,495**/4,500 个 logit）、**batch 内**置换、**每个攻击族层内**置换（含 benign），三者 stealthy AUC 都是 0.9981，与 intact 相同 → 依赖度 **0.0000**。对照：打乱时间顺序 0.9981→**0.8816**，阈值虚警 1.0%→**99.4%**。**审计 104 CF104-5** 指出旧探针只在 batch 内置换而 test loader 不 shuffle（`dataset.py:264`），故本行是新增的全域检验 | `code/results_tt_ablation/sparse_pairing_probe.json` 字段 `variants.*.auc_stealthy`、`variants.sparse_global.n_logits_differing_from_intact`、`interpretation.pairing_dependence_global`；旧记录 `detection_mechanism_probe.json` | json `965594fc36c895cfe7548b87f8d02e41ba7deaa18e7a5fdf0d56f0594d2ae887`（3,106 B）；**自写回执** `sparse_pairing_probe_receipt.json`（610 B / `a7d5abec600101c4…`，记 script/stdout/json 三哈希）；stdout `sparse_pairing_probe_stdout.txt`（637 B）；脚本 `code/analysis/sparse_pairing_probe.py` sha `200aeb0ce174ff8ca7a8054f14199e96c344f8839c9ba993936b14debfdc4b12`；两文件都读同一批四个 bundle 文件并逐个校验 SHA-256 |

## 复核命令

```powershell
python paper/figs/verify_numbers.py     # 打印 #1 #2 #3a #5 #6 #7 #8 #9 与 RQ2 全部数值
python paper/figs/write_gate_receipt.py # 跑同一道门并归档 stdout + meta 回执
python paper/figs/make_figures.py       # 重绘 fig 1–3 并写出 figure-data.json（含 9 个 sweep 文件与 2 个成本文件的 SHA-256）
python code/analysis/auc_parity_paired.py    # 重建 #7
python code/analysis/matched_fpr_paired.py   # 重建 #8
python code/analysis/l3a_impl_equivalence.py # 重建 #9 的数值一致性一半（约 5 秒，不进训练）
```

## 变更记录

- 2026-11-26（第六轮，Codex 复审 104R2 后）：**#7、#8、#10 的证据链补齐**。
  ① `auc_parity_paired.py` 不再用 `%.4f` 写 interpretation（那会把 0.0016357 写成 0.0016），
  改写"0.0017 上界 + raw 0.0016356666"并**自己写回执**（script/stdout/json 三哈希）；
  ② `sparse_pairing_probe.py` 原本**没有任何回执**，现同样自写；③ #8 的脚本哈希更新；
  ④ #10 的"族内"改为"每个攻击族层内（含 benign）"—— 探针实际是逐 stratum 置换，不是单一族。
  **同时纠正一处措辞**：论文原写 "exact maximum is 0.00164"，实为 raw `0.0016356666` 的五位显示值，
  已改为 "raw maximum … which rounds to 0.00164"（CF104R2-3）。
- 2026-11-26（第五轮，Codex 审计 104 后）：**#7 的显示值改 0.0017（精确 0.00164）**、**#9 补三条限定**、
  **新增 #10（全域稀疏置换）**。逐条对应 CF104-6 / CF104-7 / CF104-5。
  同时：`l3a_impl_compare.json` 的 `paper_reports.l3a_ratio = 426.2438` 明确标注为**历史字段（superseded）**，
  因为文件字节是冻结的、不能回改，只能在台账里说明它的地位。
  这一轮**没有新增训练**：唯一的新测量是一次 5 秒的等价性求值（#9 的一半）与一次全域置换重打分（#10）。

- 2026-11-26（第四轮，用户授权 D1-B）：**E1 定位由 `NON-CLAIM` 改为可报告的有界测量**。
  **依据三条**：#7（五 seed、三族、15 格，配对 AUC 差 ≤ 0.0016）、#8（matched-FPR 差 −0.18 pp、
  95% CI [−1.43,+1.06]、单侧下界 −1.14、`ni_established=false`）、以及机制探针
  （打乱稀疏块对 stealthy AUC 的依赖度 0.0000，打乱时间顺序 0.9981→0.8816）。
  **改的是决定，不是数字**：不重训、不重冻结，bundle 字节与哈希不变，L1/L2/L3a/上限/Fig. 3–4 不变；
  五个 `summary.json` 里的 `ENGINEERING SMOKE / NON-CLAIM` 字符串**不回改** —— 它是运行时的历史字段，
  处置方式与冻结 manifest 里的 `source_commit` 相同：权威定位在状态文件与本台账，不在被冻结的字节里。
  **换来的上限是窄的**：可以报"配对测量有界"，**仍不可**写「TT 保持检测」「非劣性成立」「优于 dense」。
  三份状态文件的同一处改动见 `AGENTS-STATE.md`「2026-11-26 E1 定位变更」。
- 2026-11-26（第四轮）：**新增 #9（L3a 实现对照）**。论文 §VII 第三观察新增一段：同一张 TT 表在
  `_contract_all`（批式 einsum）下是 dense 的 **1.20×**，在 `_contract_with_reuse`（Python 分组循环）下是
  **574×**，两条路径对同一模型的输出相差 **6.984919e-10**（最大分量 3.1038e-3，约 1.9 个 float32 eps）。
  这一条把"运行时间是实现的属性、不是秩的属性"从断言变成测量；Limitations 第三项补一句 "nearly 500"。
  同时修正论文三处**自相矛盾**（非主张级）：早停区间 7–12 → **7–17**（与 Table III 一致）、
  "no ranking loss at all" → "bound the ranking change in either direction at 0.0016"（与 −0.0016 并存）、
  "has not flattened" 与 factor-of-two/three 两处改为带阈值的写法（>0.55 覆盖 0.5–1.5 为三倍；>0.6 只覆盖 0.7–1.5 为两倍）。
  另补 seed 整数（RQ1 0–4、RQ2 0–2），使 Data Availability 里"listed in Section protocol"成立。
- 2026-11-26（第三轮）：**三个代码改动已提交** `be79face6ceaabede7a0391e44aa786ef00f2660`。
  此前 `source_commit` 指向一棵**不含**修复的树（脏树 HEAD），这是 Pack 104 第 2 版 §7.5 的未修项。
  现在修复在 HEAD 里，但**冻结 manifest 的 `source_commit` 字段不变**（它是历史事实）；
  逐字节复现的锁仍是 `core_source_sha256`，且需关掉 `core.autocrlf`。
- 2026-11-26（第二轮）：**新增 #7 与 #8**，即"压缩是否改变检测"这一联合测量。两者都读同一批
  五个配对 bundle，不新增训练。**并记录一次陈旧记录事故**：`matched_fpr_paired.json` 原是
  2026-11-25 16:15 在 **重训前**的 bundle 上生成的（旧读数 −0.47 pp、[−1.55,+0.60]、单侧 −1.30），
  重训后 sources 里的 `scores.npz` 哈希已对不上。新加的门检查（"sources match the ten bundles
  on disk"）把它拦下；旧记录归档为 `matched_fpr_paired.grouping-path.json`，随后按当前 bundle
  重算为 #8 的数值。**判据：一份记录被引用之前，先核它的 sources 哈希，而不是先核它的数字。**
- 2026-11-26：**#3a 重测，#3b（426.24×）退役**。原因是审计 104 期间发现冻结的 L3a 读数取自
  `_contract_with_reuse`（前缀分组 + 逐成员 Python 循环），而正文描述的是 `_contract_all`（纯 einsum）。
  两条路径在整批 4,096 个 lookup 上逐元素一致（max|diff| = 6.985e-10），但耗时差 573.64× vs 1.1988×。
  默认改为 `reuse=False` 后重测三次，得 1.2566 / 1.3094 / 1.4176。
- 2026-11-26：**#2 与 #5 随重训更新**。五个 seed 用 `reuse=False` 重训（`p5_s0..s4`），
  bundle 比 53.2681–53.2749，floor 3,217,701（比旧值少 25 B，因 `scores.npz` 与 manifest 文本变短）。
- 2026-11-25：**#1、#3a 从 citation-only 改为绑定**（此前标 unbound）。#1 现为可推导恒等式（参数算式 + manifest 核形状）；#3a 绑定到 `tt_overhead_actual_57.json` 的哈希与字段。
- 2026-11-25：**#3b（485.57×）退役**。原因为"首次未记录运行、无 artifact"，按数字纪律不得对外；论文与 Pack 98 只报 426.24×。
  **（2026-11-26 追加：426.24× 本身也于本轮退役，见第一条，故 485.57× 与本轮问题无关，保持退役。）**
- 2026-11-25：新增 #5（上限 82.80×）与 #6（非嵌入量 3,170,874 / 3,170,057 B），二者支撑论文 Table IV 与 Fig. 2 的"压缩上限"论证。
