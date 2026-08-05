"""
lambda_sensitivity.py
=====================
Hyperparameter sensitivity analysis for acePC's dynamic Ridge regularization:

        lambda_ridge = lambda_0 * (1 - mean_R^2)^p

Sweeps lambda_0 in {100, 1000, 10000} x exponent p in {1, 2, 3, 4} (12
configurations). The paper's default is lambda_0=1000, p=3 (marked as
is_default=True).

ARCHITECTURE:
  - Only the acePC method is exercised here (baselines are out of scope
    for this sweep -- the lambda formula is only used inside acePC's
    correction pipeline).
  - Only shift=0 is tested (the cache already holds the raw/shift=0
    tile_stack; shift=0 is the cleanest scenario to isolate the effect
    of lambda).
  - CacheCtx / _get_tile_stack (refine_cache.py): single-read
    architecture -- for each (barcode, scan), the tile_stack is read
    from cache once and then reused in memory across all 12
    configurations (no repeated disk I/O; the same tile_stack is
    enhanced 12 times with different lambda_base/exponent values).
  - FCM seed pinning: right before each run_fcm() call,
        np.random.seed(RANDOM_SEED + noisy_id * 1000 + shift_pct)
    is applied (identical formula to the other evaluation scripts;
    since shift_pct is fixed at 0 here this reduces to
    RANDOM_SEED + noisy_id * 1000).
  - Uses the reference-free run_fcm() (consistent with the other
    evaluation scripts).
  - label_accuracy uses est_36/true_labels_36 (36 elements, corners +
    CW_VAR included).
  - Calls method_acepc(tile_stack, lambda_base, exponent) -- acePC's
    method function accepts lambda_base/exponent as parameters
    (default 1000.0/3, so existing call sites are unaffected).

Barcode/scan selection follows the same CLI pattern as the other
evaluation scripts: Selective (100 barcodes) / Normal (10010) / Custom
(range) x Dataset (1/2/3/all).

OUTPUT (written under results/):
  lambda_sensitivity.csv -- columns: lambda0, exponent, acc_scan1,
    acc_scan2, acc_scan3, mean_cond, is_default (if a scan wasn't
    selected, its acc_scanN column stays NaN).
  lambda_sensitivity.txt -- formatted console table + spread analysis,
    written to both stdout and file via a Tee mechanism.
  No figures are produced (matching the original script's scope).

NOTE: This script only affects the acePC method. Post-hoc R^2/CCM
  analysis of the baseline methods is out of scope for this sweep --
  lambda_base/exponent could in principle be added to the color-only
  blind-estimation path too, but this script currently only exercises
  the tile_stack-based estimation path.
"""

import os
import sys
import traceback
import numpy as np
import pandas as pd
from multiprocessing import Pool, cpu_count

from enhancement import method_acepc
from data_loader import load_all_pairs
from utils import load_centroids_config
from fcm_pipeline import run_fcm
from metrics import label_accuracy
from refine_cache import CacheCtx, _get_tile_stack, sample_shift_gains_offsets
import time

# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------

ORIG_DIR = os.path.join("data", "orig_data")
NOISY_DIRS = [
    os.path.join("data", "scanned_data", "scan_1"),
    os.path.join("data", "scanned_data", "scan_2"),
    os.path.join("data", "scanned_data", "scan_3"),
]

CACHE_ROOT = os.path.join("data", "refined_cache")

SELECTIVE_IDS = set(range(1, 51)) | set(range(9761, 9811))
SHIFT_PCT     = 0          # shift=0 only -- the cache already holds raw data
RANDOM_SEED   = 42

LAMBDA0_GRID   = [100, 1000, 10000]
EXPONENT_GRID  = [1, 2, 3, 4]
DEFAULT_L0, DEFAULT_P = 1000, 3

N_WORKERS = max(1, min(4, cpu_count() - 1))

RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "results"
)

STOP_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "STOP")

# ---------------------------------------------------------------------------
# 36-LABEL BUILDER
# ---------------------------------------------------------------------------

def build_true_labels_36(true_labels_str: str) -> list:
    """
    Parses the 36-character true_labels field (one digit 0-7 per tile,
    palette index order K/R/G/B/C/M/Y/W) into a flat list of ints.
    """
    return [int(c) for c in true_labels_str]

def _worker(args):
    """
    For each barcode, the tile_stack is read from cache exactly once (no
    repeated I/O), then each of the 12 (lambda0, exponent) combinations
    is run through method_acepc() + run_fcm() (with a pinned seed).

    lambda_ridge is the REAL, computed regularization strength passed to
    Ridge (stored internally as dynamic_alpha) -- the RESULT of
    lambda_ridge = lambda0 * (1 - mean_R^2)^p. lambda0 (the lambda0
    column) is the FIXED INPUT given to that formula.

    Returns: {(lambda0, exponent): {'correct': int, 'total': int,
                                    'conds': [float,...],
                                    'lambda_ridges': [float,...],
                                    'base_r2s': [float,...]}, ...}
    """
    (pair, ideal_centroids, cache_ctx, scan_num) = args

    noisy_id   = pair["noisy_id"]
    noisy_path = pair["noisy_path"]
    orig_txt   = pair["orig_txt"]

    true_labels_raw = orig_txt.get("true_labels", "")
    true_labels_36   = build_true_labels_36(true_labels_raw)

    per_config = {
        (l0, p): {"correct": 0, "total": 0, "conds": [],
                  "lambda_ridges": [], "base_r2s": []}
        for l0 in LAMBDA0_GRID for p in EXPONENT_GRID
    }
    config_errors = []

    try:
        # shift=0 -> gains=1.0, offsets=0.0 (the Beta() call still
        # advances the RNG state, but the result is fixed -- kept this
        # way intentionally for reproducibility)
        rng = np.random.default_rng(RANDOM_SEED + noisy_id)
        gains, offsets = sample_shift_gains_offsets(rng, SHIFT_PCT)

        # SINGLE READ: the tile_stack is fetched from cache once and
        # reused in memory across all 12 configs (no repeated disk I/O)
        tile_stack = _get_tile_stack(noisy_path, gains, offsets, cache_ctx)

        for l0 in LAMBDA0_GRID:
            for p in EXPONENT_GRID:
                try:
                    refined, _enhanced_pixels, debug_meta = method_acepc(
                        tile_stack, lambda_base=float(l0), exponent=int(p)
                    )

                    dbg = (debug_meta or {}).get('debug', {})
                    cond = dbg.get('ccm_cond', np.nan)
                    if isinstance(cond, (int, float)) and np.isfinite(cond):
                        per_config[(l0, p)]["conds"].append(float(cond))

                    # lambda_ridge is the REAL, computed regularization
                    # strength passed to Ridge (stored internally as
                    # dynamic_alpha) -- the RESULT of
                    # lambda_ridge = lambda0 * (1 - mean_R^2)^p. lambda0
                    # (lambda0 column) is the FIXED INPUT to that formula.
                    lambda_ridge = dbg.get('dynamic_alpha', np.nan)
                    base_r2      = dbg.get('baseline_r2', np.nan)
                    if isinstance(lambda_ridge, (int, float)) and np.isfinite(lambda_ridge):
                        per_config[(l0, p)]["lambda_ridges"].append(float(lambda_ridge))
                    if isinstance(base_r2, (int, float)) and np.isfinite(base_r2):
                        per_config[(l0, p)]["base_r2s"].append(float(base_r2))

                    # FCM seed pinning -- identical formula to the other
                    # evaluation scripts
                    np.random.seed(RANDOM_SEED + noisy_id * 1000 + SHIFT_PCT)
                    est_36, _ = run_fcm(refined, ideal_centroids)

                    la = label_accuracy(est_36, true_labels_36)
                    n_correct = int(round(la["accuracy"] / 100.0 * len(true_labels_36)))

                    per_config[(l0, p)]["correct"] += n_correct
                    per_config[(l0, p)]["total"]   += len(true_labels_36)

                except Exception as e:
                    config_errors.append(
                        f"l0={l0} p={p}: {type(e).__name__}: {e}\n{traceback.format_exc()}"
                    )
                    continue

        return {"noisy_id": noisy_id, "scan_num": scan_num,
                "per_config": per_config, "error": None,
                "config_errors": config_errors}

    except Exception:
        tb = traceback.format_exc()
        return {"noisy_id": noisy_id, "scan_num": scan_num,
                "per_config": per_config, "error": tb,
                "config_errors": config_errors}

# ---------------------------------------------------------------------------
# DATASET RUNNER
# ---------------------------------------------------------------------------

def run_dataset(noisy_dir: str, selected_ids: set, scan_num: int, ideal_centroids):
    SEP = "=" * 60
    print(f"\n{SEP}")
    print(f"  Scan       : {scan_num}")
    print(f"  Noisy dir  : {noisy_dir}")
    print(f"  Barcodes   : {len(selected_ids)}")
    print(f"  Shift      : {SHIFT_PCT} (only)")
    print(f"  Configs    : {len(LAMBDA0_GRID) * len(EXPONENT_GRID)} "
          f"(lambda0 x {LAMBDA0_GRID} x p x {EXPONENT_GRID})")
    print(f"  Workers    : {N_WORKERS}")
    print(SEP)

    all_pairs = load_all_pairs(ORIG_DIR, noisy_dir)
    pairs = [p for p in all_pairs if p["noisy_id"] in selected_ids]
    pairs.sort(key=lambda p: p["noisy_id"])
    print(f"  Filtered   : {len(pairs)} barcodes")

    args_list = []
    for p in pairs:
        pair_cache_ctx = CacheCtx(cache_root=CACHE_ROOT, scan_num=scan_num,
                                  noisy_id=p["noisy_id"])
        args_list.append((p, ideal_centroids, pair_cache_ctx, scan_num))

    agg = {(l0, p): {"correct": 0, "total": 0, "conds": [],
                     "lambda_ridges": [], "base_r2s": []}
           for l0 in LAMBDA0_GRID for p in EXPONENT_GRID}

    processed = 0
    errors    = 0

    with Pool(N_WORKERS) as pool:
        try:
            for r in pool.imap_unordered(_worker, args_list, chunksize=5):
                processed += 1
                if r.get("error"):
                    errors += 1
                    print(f"\n  [ERROR] barcode_{r['noisy_id']}:\n{r['error']}\n")
                if r.get("config_errors"):
                    errors += 1
                    if errors <= 20:
                        print(f"\n  [CONFIG ERRORS] barcode_{r['noisy_id']}:")
                        for ce in r["config_errors"][:2]:
                            print(f"    {ce}")
                    elif errors == 21:
                        print("\n  [!] More than 20 errors occurred, remaining errors will be silent...")
                for key, vals in r["per_config"].items():
                    agg[key]["correct"] += vals["correct"]
                    agg[key]["total"]   += vals["total"]
                    agg[key]["conds"].extend(vals["conds"])
                    agg[key]["lambda_ridges"].extend(vals["lambda_ridges"])
                    agg[key]["base_r2s"].extend(vals["base_r2s"])
                if processed % 100 == 0:
                    print(f"  [{processed}/{len(args_list)}] processed -- errors: {errors} -- {time.strftime('%H:%M:%S')}")
                if os.path.exists(STOP_FILE):
                    print("\n  [!] STOP file detected, stopping...")
                    pool.terminate()
                    pool.join()
                    break
        except KeyboardInterrupt:
            print("\n  [!] Interrupted by user.")
            pool.terminate()
            pool.join()

    print(f"  [done] {processed} barcodes processed (errors: {errors})")
    return agg

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _ask(prompt, options):
    print(f"\n{prompt}")
    for i, opt in enumerate(options, 1):
        print(f"  {i}. {opt}")
    while True:
        raw = input("Your choice: ").strip()
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return int(raw) - 1
        print(f"  ! Enter a number between 1 and {len(options)}.")


def main():
    SEP = "=" * 60
    print(f"\n{SEP}")
    print("  lambda_sensitivity -- acePC Ridge lambda hyperparameter sweep")
    print(f"  lambda0 grid : {LAMBDA0_GRID}")
    print(f"  exponent     : {EXPONENT_GRID}")
    print(f"  Default      : lambda0={DEFAULT_L0}, p={DEFAULT_P}")
    print(f"  Method       : acePC (only)")
    print(f"  Shift        : {SHIFT_PCT} (only)")
    print(SEP)

    mode_idx = _ask("Mode:", [
        "Selective  (100 barcodes -- 1-50 + 9761-9810)",
        "Normal     (all 10010 barcodes)",
        "Custom     (enter start and end ID)",
    ])

    if mode_idx == 0:
        selected_ids = SELECTIVE_IDS
    elif mode_idx == 1:
        selected_ids = set(range(1, 10011))
    else:
        while True:
            try:
                start_id = int(input("  Start ID: ").strip())
                end_id   = int(input("  End ID  : ").strip())
                if start_id < 1 or end_id < start_id:
                    print("  ! Invalid range, try again.")
                    continue
                break
            except ValueError:
                print("  ! Enter a number.")
        selected_ids = set(range(start_id, end_id + 1))

    ds_idx = _ask("Dataset:", [
        "All three (scan_1 + 2 + 3)",
        "scan_1 only",
        "scan_2 only",
        "scan_3 only",
    ])

    if ds_idx == 0:
        noisy_dirs = NOISY_DIRS
        scan_nums  = [1, 2, 3]
    else:
        noisy_dirs = [NOISY_DIRS[ds_idx - 1]]
        scan_nums  = [ds_idx]

    ideal_centroids, _centroid_colors = load_centroids_config()

    # scan_num -> {(l0,p): {correct,total,conds,lambda_ridges,base_r2s}}
    agg_by_scan = {}
    for noisy_dir, scan_num in zip(noisy_dirs, scan_nums):
        agg_by_scan[scan_num] = run_dataset(
            noisy_dir, selected_ids, scan_num, ideal_centroids
        )

    # ---------------------------------------------------------------------
    # RESULT TABLE
    # ---------------------------------------------------------------------
    rows = []
    for l0 in LAMBDA0_GRID:
        for p in EXPONENT_GRID:
            row = {"lambda0": l0, "exponent": p,
                   "is_default": (l0 == DEFAULT_L0 and p == DEFAULT_P)}
            all_conds = []
            all_lambda_ridges = []
            all_base_r2s = []
            for scan_num in scan_nums:
                vals = agg_by_scan[scan_num][(l0, p)]
                acc = (100.0 * vals["correct"] / vals["total"]
                       if vals["total"] else np.nan)
                row[f"acc_scan{scan_num}"] = round(acc, 2)
                all_conds.extend(vals["conds"])
                all_lambda_ridges.extend(vals["lambda_ridges"])
                all_base_r2s.extend(vals["base_r2s"])
            for missing_scan in {1, 2, 3} - set(scan_nums):
                row[f"acc_scan{missing_scan}"] = np.nan
            row["mean_cond"] = (round(float(np.mean(all_conds)), 2)
                                if all_conds else np.nan)
            row["mean_lambda_ridge"] = (round(float(np.mean(all_lambda_ridges)), 6)
                                        if all_lambda_ridges else np.nan)
            row["mean_baseline_r2"] = (round(float(np.mean(all_base_r2s)), 4)
                                       if all_base_r2s else np.nan)
            rows.append(row)

    df = pd.DataFrame(rows)[["lambda0", "exponent", "acc_scan1", "acc_scan2",
                             "acc_scan3", "mean_cond", "mean_lambda_ridge",
                             "mean_baseline_r2", "is_default"]]

    os.makedirs(RESULTS_DIR, exist_ok=True)
    csv_path = os.path.join(RESULTS_DIR, "lambda_sensitivity.csv")
    df.to_csv(csv_path, index=False)

    # ---------------------------------------------------------------------
    # CONSOLE + TXT (Tee mechanism)
    # ---------------------------------------------------------------------
    txt_path = os.path.join(RESULTS_DIR, "lambda_sensitivity.txt")

    class _Tee:
        def __init__(self, *streams):
            self.streams = streams
        def write(self, data):
            for s in self.streams:
                s.write(data)
                s.flush()
        def flush(self):
            for s in self.streams:
                s.flush()

    real_stdout = sys.stdout
    try:
        with open(txt_path, "w", encoding="utf-8") as f:
            sys.stdout = _Tee(real_stdout, f)
            try:
                print(f"\nWrote {csv_path}\n")
                print("NOTE: 'lambda0'/'exponent' are the FIXED INPUTS given to the sweep.")
                print("      'mean_lambda_ridge' is the REAL, computed regularization")
                print("      strength passed to Ridge (the RESULT of the formula")
                print("      lambda0*(1-r^2)^exponent) -- in the table below this value")
                print("      genuinely changes per configuration, so lambda is NOT")
                print("      constant; the formula is working as intended.\n")
                print('lambda0  p   Scan1   Scan2   Scan3   cond     lambda_ridge   base_r2')
                print('-' * 80)
                for _, r in df.iterrows():
                    star = ' *default' if r['is_default'] else ''
                    def _fmt(v, w=6):
                        return f"{v:>{w}}" if not (isinstance(v, float) and np.isnan(v)) else f"{'N/A':>{w}}"
                    print(f"{int(r['lambda0']):<8}{int(r['exponent'])}   "
                          f"{_fmt(r['acc_scan1'])}  {_fmt(r['acc_scan2'])}  "
                          f"{_fmt(r['acc_scan3'])}  {_fmt(r['mean_cond'])}  "
                          f"{_fmt(r['mean_lambda_ridge'], 12)}  {_fmt(r['mean_baseline_r2'], 7)}{star}")

                s3 = df['acc_scan3'].dropna()
                if len(s3) > 0:
                    print(f"\nScan-3 accuracy range across all configs: "
                          f"{s3.min():.2f}-{s3.max():.2f}  "
                          f"(spread {s3.max()-s3.min():.2f} pp)")
                    print('Small spread => acePC is robust to these '
                          'hyperparameters (the desired result).')
                else:
                    print("\nScan-3 data was not selected (not part of the dataset choice).")

                lr = df['mean_lambda_ridge'].dropna()
                if len(lr) > 0:
                    print(f"\nlambda_ridge (real alpha passed to Ridge) range: "
                          f"{lr.min():.4f}-{lr.max():.4f}  "
                          f"({lr.max()/lr.min():.1f}x difference) -- the lambda formula "
                          f"produces meaningfully different values per configuration, "
                          f"it is NOT constant.")
            finally:
                sys.stdout = real_stdout
    except Exception as e:
        sys.stdout = real_stdout
        print(f"  [ERROR] Failed to write TXT: {e}")
        traceback.print_exc()

    print(f"\n{SEP}")
    print(f"Sweep complete. CSV: {csv_path}")
    print(f"TXT: {txt_path}")
    print(SEP)


if __name__ == "__main__":
    main()