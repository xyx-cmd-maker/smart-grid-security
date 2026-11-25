"""Apply the four source edits required by the Pack 97 audit (P0-97B/97C/97D).

Edits are literal and idempotent: running twice is a no-op.  Each edit prints
the file, the anchor it replaced and the resulting SHA-256, so the change is
checkable without diffing by eye.

Run:  python code/_apply_e2_grid_edits.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "code" / "data"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def patch(path: Path, old: str, new: str, label: str) -> None:
    text = path.read_text(encoding="utf-8")
    if new in text:
        print(f"  [{label}] already applied ({path.name})")
        return
    if text.count(old) != 1:
        raise SystemExit(f"[{label}] anchor not unique in {path.name}: "
                         f"{text.count(old)} occurrences")
    path.write_text(text.replace(old, new), encoding="utf-8")
    print(f"  [{label}] applied to {path.name}  sha256={sha(path)[:16]}")


# ---------------------------------------------------------------- contract.py
patch(
    DATA / "contract.py",
    "                  h_matrix: Optional[np.ndarray] = None,\n"
    "                  window: Optional[np.ndarray] = None) -> Path:",
    "                  h_matrix: Optional[np.ndarray] = None,\n"
    "                  window: Optional[np.ndarray] = None,\n"
    "                  injection: Optional[np.ndarray] = None) -> Path:",
    "C1 contract signature",
)
patch(
    DATA / "contract.py",
    '    if h_matrix is not None:\n'
    '        payload["h_matrix"] = np.asarray(h_matrix, dtype=np.float32)',
    '    if h_matrix is not None:\n'
    '        payload["h_matrix"] = np.asarray(h_matrix, dtype=np.float32)\n'
    '    if injection is not None:\n'
    '        # Realised injection, i.e. AFTER the per-sample step mask. Saved only\n'
    '        # when asked for, so the key is absent from every previously\n'
    '        # generated dataset and no archived result is reinterpreted.\n'
    '        payload["injection"] = np.asarray(injection, dtype=np.float32)',
    "C1 contract payload",
)

# ------------------------------------------------------------ generate_fdia.py
patch(
    DATA / "generate_fdia.py",
    "             allow_pandapower: bool = True,\n"
    "             seed: int = 0) -> Path:",
    "             allow_pandapower: bool = True,\n"
    "             save_injection: bool = False,\n"
    "             seed: int = 0) -> Path:",
    "C2 generator signature",
)
patch(
    DATA / "generate_fdia.py",
    "        h_matrix=h.astype(np.float32),\n"
    "        window=window_arr.astype(np.float32),\n"
    "    )",
    "        h_matrix=h.astype(np.float32),\n"
    "        window=window_arr.astype(np.float32),\n"
    "        injection=(injection.astype(np.float32) if save_injection else None),\n"
    "    )",
    "C2 generator save",
)
patch(
    DATA / "generate_fdia.py",
    '        "attack_scale": attack_scale,',
    '        "attack_scale": attack_scale,\n'
    '        # The audit for Pack 97 established that `attack_scale` is the\n'
    '        # PRE-STEP normalisation scale applied before the per-sample step\n'
    '        # mask. It is therefore not the realised per-measurement RMS of the\n'
    '        # injection that ends up in the window; that quantity differs per\n'
    '        # sample and is measured separately (see code/run_e2_grid.py).\n'
    '        "attack_scale_semantics": "pre-step generator normalisation scale",',
    "C3 scale semantics",
)
patch(
    DATA / "generate_fdia.py",
    "        stealthy_ramp=args.stealthy_ramp, ramp_span=args.ramp_span,",
    "        stealthy_ramp=args.stealthy_ramp, ramp_span=args.ramp_span,\n"
    "        save_injection=args.save_injection,",
    "C3 CLI wiring",
)
patch(
    DATA / "generate_fdia.py",
    '    p.add_argument("--window", type=int, default=8,',
    '    p.add_argument("--save-injection", action="store_true",\n'
    '                   help="also store the realised (post-mask) injection so the "\n'
    '                        "realised RMS can be measured instead of asserted")\n'
    '    p.add_argument("--window", type=int, default=8,',
    "C3 CLI flag",
)

# -------------------------------------------------------- sweep_attack_scale.py
patch(
    ROOT / "code" / "sweep_attack_scale.py",
    "            r = subprocess.run(\n"
    "                [py, \"-X\", \"utf8\", str(HERE / \"data\" / \"generate_fdia.py\"),\n"
    "                 \"--case\", args.case, \"--samples\", str(args.samples), \"--seed\", str(args.seed),\n"
    "                 \"--attack-scale\", str(sc), \"--out\", str(tmp), \"--quiet\"],\n"
    "                cwd=str(HERE), capture_output=True, text=True,\n"
    "            )",
    "            r = subprocess.run(\n"
    "                [py, \"-X\", \"utf8\", str(HERE / \"data\" / \"generate_fdia.py\"),\n"
    "                 \"--case\", args.case, \"--samples\", str(args.samples), \"--seed\", str(args.seed),\n"
    "                 \"--attack-scale\", str(sc), \"--out\", str(tmp), \"--quiet\"],\n"
    "                cwd=str(HERE), capture_output=True, text=True,\n"
    "                # Pack 97 audit P0-97B: without an explicit encoding the\n"
    "                # parent decoded the child's UTF-8 output with the Windows\n"
    "                # GBK locale and died in a reader thread, leaving a\n"
    "                # traceback in stderr of an otherwise successful run.\n"
    "                encoding=\"utf-8\", errors=\"replace\",\n"
    "            )",
    "C4 sweep encoding",
)

print("\nall edits applied")
for p in (DATA / "contract.py", DATA / "generate_fdia.py",
          ROOT / "code" / "sweep_attack_scale.py"):
    print(f"  {p.relative_to(ROOT)}  {p.stat().st_size:>7} B  sha256={sha(p)}")
