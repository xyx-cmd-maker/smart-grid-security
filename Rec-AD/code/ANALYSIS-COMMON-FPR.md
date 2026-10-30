# Common-FPR class-gap analysis

**Script**: `code/class_gap_common_fpr.py`
**Outputs**: `code/results/analysis/common_fpr_class_gap_results.{json,csv}`
**Status**: reproduces the manuscript's `1.5–26.1` percentage-point range from the stored JSON under a documented method.

---

## 1 · What this analysis is for

The manuscript reports how much of its ten-percent detection rate a detector keeps at a lower false-alarm rate. Two
detectors' own budget runs sit at **different realised** false-alarm rates, so subtracting their own `rate@1% / rate@10%`
ratios mixes the class effect with the interval. This analysis measures both detectors over **one common interval of
actual false-alarm rate** instead.

## 2 · This method is not the old one

| | **This analysis (common-FPR)** | **Old method** |
|---|---|---|
| realised % denominator | both detectors sampled at the **same actual FPR** | each detector's **own** 1% and 10% budget runs |
| FPR axis | **actual observed** FPR | **target** budgets |
| interpolation | **linear**, at the interval endpoints | none |
| candidates | **3** IEEE 118 learned detectors | **13** points (6 closed + 7 learned, incl. 57-bus) |
| tolerance | **none** | `abs(dAUC) <= 0.06` |
| script | `code/class_gap_common_fpr.py` | `code/build_full_class_curve.py`, `code/build_class_curve.py` |

**The two are not interchangeable.** The old scripts are kept unchanged as the record of the earlier method; they still
print `8.8–32.1`. Neither is "wrong" — they answer different questions.

## 3 · Input files

22 JSON files under `code/results/`, all tracked by git, each hashed in the output. The manuscript's six gaps need:

**Closed-form ladder** (IEEE 118, `TemporalResidual`, two budget files per amplitude):

| amplitude | 1% budget | 10% budget |
|---|---|---|
| 1.5 | `baselines_ieee118_local_fpr01_ieee118.json` | `baselines_ieee118_local_fpr10_ieee118.json` |
| 1.2 | `baselines_ieee118_s12_local_s12tr_fpr001.json` | `baselines_ieee118_s12_local_s12tr_fpr010.json` |
| 1.0 | `baselines_ieee118_s10_local_s10tr_fpr001.json` | `baselines_ieee118_s10_local_s10tr_fpr010.json` |
| 0.9 | `baselines_ieee118_s09_local_s09tr_fpr001.json` | `baselines_ieee118_s09_local_s09tr_fpr010.json` |
| 0.8 | `baselines_ieee118_s08_local_s08tr_fpr001.json` | `baselines_ieee118_s08_local_s08tr_fpr010.json` |
| 0.7 | `baselines_ieee118_s07_local_s07tr_fpr001.json` | `baselines_ieee118_s07_local_s07tr_fpr010.json` |

**Learned candidates, SET A** — `baselines_ieee118_local_fpr{01,02,05,10}_ieee118.json` × `Transformer`, `LSTM`, `CNN`.

**Learned candidates, SET B** (adds the 57-bus capacity ladder) — `baselines_ieee57_local_cap{1,2,3}ep57_fpr{001,010}.json`,
plus `baselines_ieee57_local_fam57.json` and `baselines_ieee57_local_cap20ep57_fpr010.json` for the 20-epoch point.

## 4 · SET A — the primary comparison

The three IEEE 118 learned detectors, **Transformer, LSTM and CNN**. These are the only gradient-trained 118-bus models
with a complete four-budget curve; the closed-form detector itself is excluded because it cannot be its own comparator.

## 5 · SET B — a cross-system sensitivity check

SET A **plus** the four IEEE 57 CNN capacity points (1, 2, 3, 20 epochs). Adding them moves the observed maximum from
**26.1** to **27.0** points and changes most pairings, because the 57-bus points sit closer in AUROC.

**SET B is cross-system**: the lower bound compares 118-bus against 118-bus, the upper bound 118-bus against 57-bus. It is
**not** a same-system comparison and does **not** replace SET A.

## 6 · Common FPR interval

```
FPR_low  = max over the six closed-form curves of (that curve's smallest mean FPR)
FPR_high = min over the six closed-form curves of (that curve's largest mean FPR)
```

Result: `0.02331002331002328 .. 0.08827463218903249` (**2.331002% .. 8.827463%**).

- The lower endpoint is set by the **lowered-amplitude** curves (2.331%).
- The upper endpoint is set by the **default-amplitude** curve (8.827%).
- Learned curves are **checked for coverage** but do not enter the intersection.
- Adding every learned curve gives the *same* interval, because the learned spans are wider. That is a diagnostic, not a
  redefinition.

## 7 · Seed aggregation

Three seeds per budget point, **mean first, then interpolate**. Not the other order — the orders give different numbers and
this one is what the manuscript uses.

## 8 · Interpolation

Linear, in **mean actual FPR**, using `detect_rate_stealthy`. **No extrapolation**: a bracketing failure raises an error
rather than inventing a value.

## 9 · AUROC pairing

For each amplitude: mean `auc_stealthy` of the closed-form curve, then the candidate with the smallest absolute difference.
The full candidate table is printed and stored, not just the winner. A tie raises an error.

## 10 · Gap definition

```
gap = 100 * (rate_low / rate_high)_closed - 100 * (rate_low / rate_high)_learned
```

Both rates are interpolated at the same common-FPR positions.

## 11 · Running it

```bash
python code/class_gap_common_fpr.py                      # SET A, one decimal
python code/class_gap_common_fpr.py --set both --verify  # both sets, check against baselines
python code/class_gap_common_fpr.py --precision 6        # full displayed precision
```

Python standard library only. No model, no GPU, no network, no checkpoints.

## 12 · Expected results

**SET A** (unrounded → displayed):

| amplitude | paired with | gap |
|---|---|---|
| 1.5 | Transformer | 25.413017 → 25.4 |
| 1.2 | Transformer | 22.470644 → 22.5 |
| 1.0 | Transformer | 11.122373 → 11.1 |
| 0.9 | Transformer | 1.462495 → 1.5 |
| 0.8 | CNN | 26.065077 → 26.1 |
| 0.7 | LSTM | 17.420839 → 17.4 |

Range **1.5–26.1**.

**SET B**: 5.793292, 24.503145, 20.065260, 1.462495, 26.956673, 17.420839. Range **1.5–27.0**.

## 13 · Statistical limits

- **`1.5–26.1` is a descriptive min–max range, not a confidence interval.** No gap-level interval exists.
- **The six gaps are not independent.** They share one dataset and one split; SET A reuses the Transformer at four of six
  amplitudes.
- **Two-point interpolation cannot be checked.** Each closed-form curve has only two budget points, so linearity between
  them is an assumption with no intermediate observation to test it against.
- **The nearest-AUROC pairing is exploratory.** It is a selection made by looking at the results.
- Three seeds re-run training on one stored partition; they are not three independent datasets.
- The range is conditional on the closed-form curves that were measured, not a universal operating range.
