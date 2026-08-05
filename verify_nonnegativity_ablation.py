"""
verify_nonnegativity_ablation.py
=================================
Re-verifies the paper's non-negativity ablation claim (Section 4.8) by
running acePC on the same barcodes twice -- once with the CCM
coefficients constrained to be non-negative (use_positive=True, the
shipped default) and once unconstrained (use_positive=False) -- and
comparing:

    * classification accuracy per scan cycle
    * mean fit quality (R^2)
    * mean CCM condition number
    * how often negative coefficients actually appear in the
      unconstrained fit

ARCHITECTURE:
  - CacheCtx / _get_tile_stack (refine_cache.py): the tile_stack is read
    from cache once per barcode and reused in memory across both
    variants (no repeated disk I/O).
  - run_fcm() (reference-free) + a pinned FCM seed before every call,
    identical formula to the other evaluation scripts.
  - Accuracy is computed with the actual classification pipeline
    (run_fcm + pinned seed + label_accuracy), not an approximate proxy.

SCOPE: shift=0 only -- the cache's raw data corresponds to this
condition, and isolating the non-negativity effect from shift-induced
variance keeps the comparison clean.

OUTPUT (written under "Test Sonuçları/"):
  nonnegativity_ablation.csv -- columns: variant (constrained/
    unconstrained), acc_scan1, acc_scan2, acc_scan3, acc_overall,
    mean_r2, mean_cond, mean_n_negative, pct_barcodes_with_negative.
  nonnegativity_ablation.txt -- formatted console table plus a
    comparison against the manuscript's reported values, written to
    both stdout and file via a Tee mechanism.
"""

import os
import sys
import traceback
import numpy as np
import pandas as pd
from multiprocessing import Pool, cpu_count
from PIL import Image
import time

import acepc as ace

from data_loader import load_all_pairs
from utils import load_centroids_config
from fcm_pipeline import run_fcm
from metrics import label_accuracy
from refine_cache import CacheCtx, _get_tile_stack, sample_shift_gains_offsets
from refine_wrapper import refine_pil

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

CACHE_ROOT = os.path.join("data", "refined_cache")

SELECTIVE_IDS = set(range(1, 51)) | set(range(9761, 9811))
SHIFT_PCT     = 0          # shift=0 only
RANDOM_SEED   = 42

VARIANTS = [("constrained", True), ("unconstrained", False)]

N_WORKERS = max(1, min(4, cpu_count() - 1))

TEST_SONUCLARI_DIR = os.path.join(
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

# ---------------------------------------------------------------------------
# BUILD CHECK -- confirms use_positive=False genuinely produces negative
# coefficients on a synthetic test case (i.e. the constraint isn't
# hard-coded to always-on)
# ---------------------------------------------------------------------------

def _build_check():
    """
    Verifies that use_positive=False is genuinely honored in this build
    (not silently hard-coded to positive=True), using a small synthetic
    test case. If this check fails, the ablation results below are not
    trustworthy.
    """
    ideal = np.repeat(ace.PALETTE_ARR, 4, axis=0).astype(float)
    Mx = np.array([[0.6, -0.25, 0.10], [0.05, 0.7, -0.20], [-0.15, 0.10, 0.65]])
    meas = ideal @ Mx.T + 30
    neg_free = (ace._fit_color_correction(ideal, meas, use_positive=False)[0] < -1e-9).sum()
    if neg_free == 0:
        return False, (
            "!! WARNING: use_positive=False produced no negative coefficients on a\n"
            "   test case that requires them. This build still hard-codes\n"
            "   positive=True -- fix this before trusting these results.\n"
        )
    else:
        return True, f"Build check OK: unconstrained fit yields {neg_free} negative coefficients.\n"

# ---------------------------------------------------------------------------
# WORKER -- one barcode, a single tile_stack read, 2 variants
# ---------------------------------------------------------------------------

def _worker(args):
    """
    For each barcode, the tile_stack is read from cache exactly once (no
    repeated disk I/O), then each of the 2 variants (constrained/
    unconstrained) is run through acepc.enhance_tile_stack() + run_fcm()
    (with a pinned seed).

    Returns: {variant_name: {'correct', 'total', 'r2s', 'conds',
                             'n_negatives': [int,...]}, ...}
    """
    (pair, ideal_centroids, cache_ctx, scan_num) = args

    noisy_id   = pair["noisy_id"]
    noisy_path = pair["noisy_path"]
    orig_txt   = pair["orig_txt"]

    true_labels_raw = orig_txt.get("true_labels", "")
    true_labels_36   = build_true_labels_36(true_labels_raw)

    per_variant = {
        name: {"correct": 0, "total": 0, "r2s": [], "conds": [], "n_negatives": []}
        for name, _ in VARIANTS
    }
    variant_errors = []

    try:
        # shift=0 -> gains=1.0, offsets=0.0 (the Beta() call still
        # advances the RNG state, but the result is fixed -- kept this
        # way intentionally for reproducibility)
        rng = np.random.default_rng(RANDOM_SEED + noisy_id)
        gains, offsets = sample_shift_gains_offsets(rng, SHIFT_PCT)

        # SINGLE READ: the tile_stack is fetched from cache once and
        # reused in memory across both variants (no repeated disk I/O)
        tile_stack = _get_tile_stack(noisy_path, gains, offsets, cache_ctx)

        for variant_name, use_positive in VARIANTS:
            try:
                corrected_stack, _report, debug_meta = ace.enhance_tile_stack(
                    tile_stack, ref_tiles=None, use_positive=use_positive
                )
                full_img = ace.stack_to_image(corrected_stack)
                refined  = refine_pil(Image.fromarray(full_img))

                dbg = (debug_meta or {}).get('debug', {})

                r2_vals = [dbg.get(f'r2_channel_{c}', np.nan) for c in range(3)]
                valid_r2 = [v for v in r2_vals if isinstance(v, (int, float)) and np.isfinite(v)]
                if valid_r2:
                    per_variant[variant_name]["r2s"].append(float(np.mean(valid_r2)))

                cond = dbg.get('ccm_cond', np.nan)
                if isinstance(cond, (int, float)) and np.isfinite(cond):
                    per_variant[variant_name]["conds"].append(float(cond))

                ccm_matrix = dbg.get('ccm_matrix', None)
                if ccm_matrix is not None:
                    ccm_arr = np.array(ccm_matrix, dtype=float)
                    if np.isfinite(ccm_arr).all():
                        n_neg = int((ccm_arr < -1e-9).sum())
                        per_variant[variant_name]["n_negatives"].append(n_neg)

                np.random.seed(RANDOM_SEED + noisy_id * 1000 + SHIFT_PCT)
                est_36, _ = run_fcm(refined, ideal_centroids)

                la = label_accuracy(est_36, true_labels_36)
                n_correct = int(round(la["accuracy"] / 100.0 * len(true_labels_36)))

                per_variant[variant_name]["correct"] += n_correct
                per_variant[variant_name]["total"]   += len(true_labels_36)

            except Exception as e:
                variant_errors.append(
                    f"{variant_name}: {type(e).__name__}: {e}\n{traceback.format_exc()}"
                )
                continue

        return {"noisy_id": noisy_id, "scan_num": scan_num,
                "per_variant": per_variant, "error": None,
                "variant_errors": variant_errors}

    except Exception:
        tb = traceback.format_exc()
        return {"noisy_id": noisy_id, "scan_num": scan_num,
                "per_variant": per_variant, "error": tb,
                "variant_errors": variant_errors}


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
    print(f"  Variants   : {[v[0] for v in VARIANTS]}")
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

    agg = {name: {"correct": 0, "total": 0, "r2s": [], "conds": [], "n_negatives": []}
           for name, _ in VARIANTS}

    processed = 0
    errors    = 0

    with Pool(N_WORKERS) as pool:
        try:
            for r in pool.imap_unordered(_worker, args_list, chunksize=5):
                processed += 1
                if r.get("error"):
                    errors += 1
                    print(f"\n  [ERROR] barcode_{r['noisy_id']}:\n{r['error']}\n")
                if r.get("variant_errors"):
                    errors += 1
                    if errors <= 20:
                        print(f"\n  [VARIANT ERRORS] barcode_{r['noisy_id']}:")
                        for ve in r["variant_errors"][:2]:
                            print(f"    {ve}")
                    elif errors == 21:
                        print("\n  [!] More than 20 errors occurred, remaining errors will be silent...")
                for name, vals in r["per_variant"].items():
                    agg[name]["correct"] += vals["correct"]
                    agg[name]["total"]   += vals["total"]
                    agg[name]["r2s"].extend(vals["r2s"])
                    agg[name]["conds"].extend(vals["conds"])
                    agg[name]["n_negatives"].extend(vals["n_negatives"])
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
    print("  verify_nonnegativity_ablation -- acePC Section 4.8 Non-Negativity Ablation")
    print(f"  Variants  : constrained (use_positive=True, DEFAULT) vs "
          f"unconstrained (use_positive=False)")
    print(f"  Shift     : {SHIFT_PCT} (only)")
    print(SEP)

    build_ok, build_msg = _build_check()
    print(build_msg)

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

    # scan_num -> {variant_name: {correct,total,r2s,conds,n_negatives}}
    agg_by_scan = {}
    for noisy_dir, scan_num in zip(noisy_dirs, scan_nums):
        agg_by_scan[scan_num] = run_dataset(
            noisy_dir, selected_ids, scan_num, ideal_centroids
        )

    # ---------------------------------------------------------------------
    # RESULT TABLE
    # ---------------------------------------------------------------------
    rows = []
    for variant_name, _ in VARIANTS:
        row = {"variant": variant_name}
        all_r2s = []
        all_conds = []
        all_n_negs = []
        for scan_num in scan_nums:
            vals = agg_by_scan[scan_num][variant_name]
            acc = (100.0 * vals["correct"] / vals["total"]
                   if vals["total"] else np.nan)
            row[f"acc_scan{scan_num}"] = round(acc, 2)
            all_r2s.extend(vals["r2s"])
            all_conds.extend(vals["conds"])
            all_n_negs.extend(vals["n_negatives"])
        for missing_scan in {1, 2, 3} - set(scan_nums):
            row[f"acc_scan{missing_scan}"] = np.nan

        total_correct = sum(agg_by_scan[s][variant_name]["correct"] for s in scan_nums)
        total_total   = sum(agg_by_scan[s][variant_name]["total"]   for s in scan_nums)
        row["acc_overall"] = (round(100.0 * total_correct / total_total, 2)
                              if total_total else np.nan)

        row["mean_r2"]   = round(float(np.mean(all_r2s)), 4) if all_r2s else np.nan
        row["mean_cond"] = (round(float(np.mean(all_conds)), 3)
                            if all_conds else np.nan)
        row["mean_n_negative"] = (round(float(np.mean(all_n_negs)), 2)
                                  if all_n_negs else np.nan)
        row["pct_barcodes_with_negative"] = (
            round(100.0 * float(np.mean([n > 0 for n in all_n_negs])), 1)
            if all_n_negs else np.nan
        )
        rows.append(row)

    df = pd.DataFrame(rows)[["variant", "acc_scan1", "acc_scan2", "acc_scan3",
                             "acc_overall", "mean_r2", "mean_cond",
                             "mean_n_negative", "pct_barcodes_with_negative"]]

    os.makedirs(TEST_SONUCLARI_DIR, exist_ok=True)
    csv_path = os.path.join(TEST_SONUCLARI_DIR, "nonnegativity_ablation.csv")
    df.to_csv(csv_path, index=False)

    # ---------------------------------------------------------------------
    # CONSOLE + TXT (Tee mechanism)
    # ---------------------------------------------------------------------
    txt_path = os.path.join(TEST_SONUCLARI_DIR, "nonnegativity_ablation.txt")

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
                print(build_msg)
                print(f"Wrote {csv_path}\n")
                print('=' * 72)
                print('  NON-NEGATIVITY ABLATION  (paper Section 4.8)')
                print('=' * 72)

                con = df[df['variant'] == 'constrained'].iloc[0]
                unc = df[df['variant'] == 'unconstrained'].iloc[0]

                print(f"\n{'':<16}{'Scan 1':>10}{'Scan 2':>10}{'Scan 3':>10}{'overall':>10}")
                for _, r in df.iterrows():
                    def _fmt(v):
                        return f"{v:>10.2f}" if not (isinstance(v, float) and np.isnan(v)) else f"{'N/A':>10}"
                    print(f"  acc {r['variant']:<12}" +
                          _fmt(r['acc_scan1']) + _fmt(r['acc_scan2']) +
                          _fmt(r['acc_scan3']) + _fmt(r['acc_overall']))

                def _diff(a, b):
                    if isinstance(a, float) and np.isnan(a): return np.nan
                    if isinstance(b, float) and np.isnan(b): return np.nan
                    return a - b

                d_scan1 = _diff(con['acc_scan1'], unc['acc_scan1'])
                d_scan2 = _diff(con['acc_scan2'], unc['acc_scan2'])
                d_scan3 = _diff(con['acc_scan3'], unc['acc_scan3'])
                d_overall = _diff(con['acc_overall'], unc['acc_overall'])

                def _fmt_signed(v):
                    return f"{v:>+10.2f}" if not (isinstance(v, float) and np.isnan(v)) else f"{'N/A':>10}"

                print(f"  {'Delta (con-unc)':<14}" + _fmt_signed(d_scan1) +
                      _fmt_signed(d_scan2) + _fmt_signed(d_scan3) + _fmt_signed(d_overall))
                print('  paper claims: +1.68 to +1.93 pp across cycles')

                print(f"\n{'':<16}{'mean R2':>12}{'mean cond':>12}")
                for _, r in df.iterrows():
                    def _fmt2(v, w=12):
                        return f"{v:>{w}.4f}" if not (isinstance(v, float) and np.isnan(v)) else f"{'N/A':>{w}}"
                    print(f"  {r['variant']:<14}{_fmt2(r['mean_r2'])}{_fmt2(r['mean_cond'], 12)}")
                print('  paper claims: R2 0.767 (constrained) vs 0.801 (unconstrained);  '
                      'cond 5.53 (constrained) vs 12.17 (unconstrained)')

                print(f"\n  Barcodes where the unconstrained fit used negative coefficients: "
                      f"{unc['pct_barcodes_with_negative']:.1f}%")
                print(f"  Mean negative coefficients per CCM (unconstrained): "
                      f"{unc['mean_n_negative']:.2f} of 9")
                print('\n  -> If these differ materially from the manuscript, update Section 4.8.')
            finally:
                sys.stdout = real_stdout
    except Exception as e:
        sys.stdout = real_stdout
        print(f"  [ERROR] Failed to write TXT: {e}")
        traceback.print_exc()

    print(f"\n{'='*60}")
    print(f"Ablation complete. CSV: {csv_path}")
    print(f"TXT: {txt_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()