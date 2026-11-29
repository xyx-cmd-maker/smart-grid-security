# smart-grid-security

Code for a study of **false data injection attack (FDIA) detection in power systems**:
which detector families can see which attacks, and why.

The artifact covers three experiments:

| directory | what it does |
|---|---|
| `Rec-AD/code/data/` | generates the measurement datasets for the IEEE 14/57/118/300-bus cases, including the stealthy attack model |
| `Rec-AD/code/baselines/` | eleven detector implementations sharing one feature contract |
| `Rec-AD/code/experiments/` | runners for the comparisons, the component ablation and the manifold test |
| `Rec-AD/code/recad/` | the tensor-train embedding table, its reference (Python) backend and the index reordering |
| `Rec-AD/code/results_tt_ablation/` | the per-seed records behind the manuscript's cost tables |
| `Rec-AD/code/results_tt_baselines/` | the three-architecture comparison and the rank sweep |
| `Rec-AD/paper/figs/` | regenerates every figure, and runs the number gate |

## Status

**Public.** The repository is readable by anyone with the URL and is cited from the paper as
the reproducibility artifact. It is not a frozen release: code continues to change, so a result
should be tied to a commit rather than to `main`.

## Reproducing

Datasets are **not** committed: `data_cache/` is generated and the IEEE 300-bus case alone is
763 MB. Generate them first. The generation parameters matter, since a different `--attack-scale`
or `--window` produces a different dataset; the command below is the one the paper's data came
from, and each `data_cache/*.npz` records its parameters and its topology source in its metadata.

```bash
python -m pip install -r Rec-AD/code/requirements.txt
cd Rec-AD/code
python data/generate_fdia.py --case 118 --samples 30000 --window 8 \
    --attack-scale 1.5 --state-step-sigma 0.02 --redist-bias-sigma 0.3 \
    --redist-frac 0.1 --benign-fraction 0.5 --bins 32 --bin-cross 4 --time-buckets 256
python verify_threat_model.py data_cache/ieee118.npz
python experiments/run_baselines.py --data data_cache/ieee118.npz --seeds 0,1,2
```

`--case` takes a plain number (`14`, `57`, `118`, `300`). Any other value is now a **hard error**.
It used to fall back to a synthetic topology of the same bus count without warning, which produced
runs that looked successful and were not the case they claimed. A synthetic topology is still
reachable, but only by asking for it: `--no-pandapower`.

## Two things a reader should know before using the numbers

**1. There are two result sets.** `code/results/` holds the earlier debug-tier runs. They were
produced on an unnamed local device, so their resource figures are not reportable; they are kept
for the ablation and baseline history rather than as the manuscript's numbers. The numbers in the
current manuscript come from `code/results_tt_ablation/` and `code/results_tt_baselines/`, measured
on an NVIDIA GeForce RTX 5060 Laptop GPU with 8,151 MiB of usable memory.

**2. Some configurations are not bit-reproducible.** Cells that build a tensor-train embedding
table go through an SVD, and the run-to-run agreement varies; cells using the dense table
agree exactly. If you need bit-exact reproduction of a tensor-train cell, pin the BLAS thread
count before running. See `CHANGELOG.md` for what was measured.

## Checking the numbers

```bash
cd Rec-AD
python paper/figs/verify_numbers.py --allow-deferred-checkpoints
```

The gate reads the manuscript sources, the claim ledger and the result files, and prints one line
per literal it checks. It needs no GPU and no third-party packages; the standard library is enough.

The ten trained state dictionaries are not committed, since together they weigh 1.36 GB. Their
byte counts and SHA-256 are recorded in `code/results_tt_ablation/checkpoint-sizes.json`, which is
what the arithmetic uses, so the reported numbers can be recomputed without the weights. Two
checks compare hashes of those files against the records that cite them, and a hash cannot be
checked without the bytes. `--allow-deferred-checkpoints` lets exactly those two report themselves
as deferred, and the gate then prints `RESULT: PASS (2 deferred)` and names them. Without the flag
the same run fails, which is the behaviour to keep while working on the paper: a missing input
should stop the gate, not quietly weaken it. With the weights in place, drop the flag and the
command prints `RESULT: PASS` with nothing deferred.

`python paper/figs/make_figures.py` regenerates every figure from
`paper/figs/figure-data.json`. It needs `matplotlib` and nothing else. The figure content is
reproducible; the PDF bytes are not, because matplotlib stamps a creation date into each file.

## Citation

Citation details are added when the manuscript is accepted.

## License

MIT. See `LICENSE`.
