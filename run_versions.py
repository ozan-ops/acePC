"""
run_versions.py
================
Main test engine — Standard + 7 Baselines + acePC (unsupervised)

Methods (9):
  Standard
  GHE_PC, GHE_gray, GHE_y, CLAHE, Gamma, UniformHSV, GrayWorld
  acePC

Shift levels : [0, 5, 15, 30]
Datasets     : scan_1 / 2 / 3

R²/CCM diagnostics (mode column):
  mode='unsupervised' -> acePC's own pipeline (pre-correction diagnostics).
  mode='baseline'     -> Standard + 7 baselines, analyzed post-hoc by
    feeding each method's final tile-mean output through
    estimate_shifts_blind_from_colors().
"""
import cv2
import os
import sys
import traceback
import numpy as np
from multiprocessing import Pool, cpu_count
import time
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from enhancement import METHODS, METHOD_NAMES, DEFAULT_PROPOSED, PROPOSED_NAMES, BASELINE_NAMES, _load_rgb
from data_loader import load_all_pairs
from utils import load_centroids_config
from fcm_pipeline import run_fcm
from metrics import (
    label_accuracy, snr_metrics, compute_delta_e_pixel, compute_delta_e_tile,
    channel_accuracy,
)
from refine_wrapper import refine_image
from refine_cache import CacheCtx, _get_tile_stack, sample_shift_gains_offsets
from acepc import estimate_shifts_blind_from_colors, image_to_stack
from report_generator import (
    save_barcode_result, compute_summary,
    write_summary, save_channel_summary_txt,
)
from visualization import fig_4_2_noise_analysis, generate_summary_figures
from parquet_export import (
    write_combined_metrics_versions_parquet,
    write_confusion_details_versions_parquet,
    write_per_barcode_metrics_parquet,
)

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
SAMPLE_IDS    = {1, 2004, 4007, 6010, 8013, 9054, 10010}
SHIFT_LEVELS  = [0, 5, 15, 30]
N_WORKERS     = max(1, min(4, cpu_count() - 1))
RANDOM_SEED   = 42

GRID_COLS = 6
RESIZE_DIM = 360

NOISE_FIG_METHODS = tuple(METHOD_NAMES)

SAMPLE_METHODS = (
    "Standard",
    "acePC",
)

STOP_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "STOP")

RESULT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "results"
)

STYLE = {
    'font.family':      'serif',
    'font.size':        11,
    'axes.titlesize':   12,
    'axes.labelsize':   11,
    'xtick.labelsize':  10,
    'ytick.labelsize':  10,
    'legend.fontsize':  10,
    'axes.linewidth':   0.8,
    'axes.edgecolor':   'black',
    'axes.facecolor':   'white',
    'figure.facecolor': 'white',
    'grid.color':       '#cccccc',
    'grid.linewidth':   0.5,
    'grid.linestyle':   '--',
}

N_COLOURS = 8
COLOUR_NAMES = ['K', 'R', 'G', 'B', 'C', 'M', 'Y', 'W']
PROPOSED_SET = set(PROPOSED_NAMES)


def _colors_to_grid_image(tile_colors: np.ndarray, tile_h=33, tile_w=33, grid=6) -> np.ndarray:
    """
    Builds a flat 6x6 color-block image from a (36,3) tile-mean color
    vector -- each tile filled with its own single mean color. Used for
    visual comparison panels, since all 9 methods produce (36,3) at this
    stage regardless of their internal pixel-level representation.
    """
    img = np.zeros((grid * tile_h, grid * tile_w, 3), dtype=np.uint8)
    colors_u8 = np.clip(tile_colors, 0, 255).astype(np.uint8)
    for i in range(min(36, len(colors_u8))):
        r, c = i // grid, i % grid
        img[r*tile_h:(r+1)*tile_h, c*tile_w:(c+1)*tile_w] = colors_u8[i]
    return img


def _make_gt_image(labels_36, tile_h=33, tile_w=33, grid=6):
    PALETTE = {
        0: [0,   0,   0],   1: [255, 0,   0],
        2: [0,   255, 0],   3: [0,   0,   255],
        4: [0,   255, 255], 5: [255, 0,   255],
        6: [255, 255, 0],   7: [255, 255, 255],
    }
    img = np.zeros((grid*tile_h, grid*tile_w, 3), dtype=np.uint8)
    for i, label in enumerate(labels_36):
        r, c = i // grid, i % grid
        img[r*tile_h:(r+1)*tile_h, c*tile_w:(c+1)*tile_w] = PALETTE[label]
    return img


def _to_pixel_tile_stack(enhanced_pixels: np.ndarray) -> np.ndarray:
    """
    Normalizes a method's pixel-level enhanced output into a (36,60,60,3)
    tile-stack on a common 360x360 canvas, regardless of whether it
    arrived as a full (H,W,3) image (baselines) or already as a
    (36,H,W,3) stack (acePC). A common canvas size is required because
    orig and noisy source PNGs, and acePC's own tile sampling grid, can
    all have different native resolutions.
    """
    tile_dim = RESIZE_DIM // GRID_COLS

    if enhanced_pixels.ndim == 4:
        n_tiles = enhanced_pixels.shape[0]
        resized = np.empty((n_tiles, tile_dim, tile_dim, 3), dtype=enhanced_pixels.dtype)
        for i in range(n_tiles):
            resized[i] = cv2.resize(enhanced_pixels[i], (tile_dim, tile_dim))
        return resized

    resized_full = cv2.resize(enhanced_pixels, (RESIZE_DIM, RESIZE_DIM))
    return image_to_stack(resized_full, 36, tile_dim, tile_dim, grid_cols=GRID_COLS)
# ---------------------------------------------------------------------------
# MODE RESOLVER
# ---------------------------------------------------------------------------

def _method_mode(method_name: str) -> str:
    return "unsupervised" if method_name in PROPOSED_SET else "baseline"


def _extract_r2_row(noisy_id, shift_pct, method_name, mode, debug_meta):
    """
    debug_meta = {'path': '...', 'debug': {...}}.

    For acePC, debug_meta comes from its own pipeline (pre-correction
    diagnostics). For the 8 other methods, debug_meta comes from a
    post-hoc estimate_shifts_blind_from_colors() call on the method's
    final output. Both cases share the same debug_meta format and the
    same fields read here.

    n_pairs reads debug['n_matched'] -- how many centroids were
    successfully assigned to a palette color via the Hungarian matching
    (a reliability indicator for the CCM fit).
    """
    dbg = (debug_meta or {}).get('debug', {})

    r2_vals = [dbg.get(f'r2_channel_{c}', np.nan) for c in range(3)]
    valid_r2 = [v for v in r2_vals if not (isinstance(v, float) and np.isnan(v))]
    r2_global = float(np.mean(valid_r2)) if valid_r2 else np.nan

    alpha = [dbg.get(f'alpha_{ch}', np.nan) for ch in ['R', 'G', 'B']]
    beta  = [dbg.get(f'beta_{ch}',  np.nan) for ch in ['R', 'G', 'B']]

    cluster_sizes = dbg.get('cluster_sizes', [])

    return {
        "noisy_id":  noisy_id,
        "shift_pct": shift_pct,
        "method":    method_name,
        "mode":      mode,
        "r2_R":      r2_vals[0],
        "r2_G":      r2_vals[1],
        "r2_B":      r2_vals[2],
        "r2_global": r2_global,
        "n_pairs":   dbg.get('n_matched', None),
        "path":      (debug_meta or {}).get('path', '-'),
        "alpha_R":   alpha[0],
        "alpha_G":   alpha[1],
        "alpha_B":   alpha[2],
        "beta_R":    beta[0],
        "beta_G":    beta[1],
        "beta_B":    beta[2],
        "baseline_r2":        dbg.get('baseline_r2', np.nan),
        "lambda_ridge":       dbg.get('dynamic_alpha', np.nan),
        "deltae76_matched":   dbg.get('deltae76_matched', np.nan),
        "deltae2000_matched": dbg.get('deltae2000_matched', np.nan),
        "ccm_cond":           dbg.get('ccm_cond', np.nan),
        "ccm_offdiag_ratio":  dbg.get('ccm_offdiag_ratio', np.nan),
        "rmse_channel_0":     dbg.get('rmse_channel_0', np.nan),
        "rmse_channel_1":     dbg.get('rmse_channel_1', np.nan),
        "rmse_channel_2":     dbg.get('rmse_channel_2', np.nan),
        "intra_lab_var":      dbg.get('intra_lab_var', np.nan),
        "n_singleton":        int(sum(1 for s in cluster_sizes if s == 1)) if cluster_sizes else None,
        "min_cluster":        int(min(cluster_sizes)) if cluster_sizes else None,
        "max_cluster":        int(max(cluster_sizes)) if cluster_sizes else None,
        "fallback_trigger":   dbg.get('fallback_trigger', None),
        "error":     None,
    }


def _na_r2_row(noisy_id, shift_pct, method_name, mode, error=None):
    """
    Used when R²/alpha/beta could not be computed (the method itself
    failed, or the post-hoc estimate_shifts_blind_from_colors() call
    raised). The row still appears in the table, marked N/A.
    """
    return {
        "noisy_id":  noisy_id, "shift_pct": shift_pct, "method": method_name,
        "mode": mode,
        "r2_R": np.nan, "r2_G": np.nan, "r2_B": np.nan,
        "r2_global": np.nan, "n_pairs": None,
        "path": "N/A" if error is None else "ERROR",
        "alpha_R": np.nan, "alpha_G": np.nan, "alpha_B": np.nan,
        "beta_R":  np.nan, "beta_G":  np.nan, "beta_B":  np.nan,
        "baseline_r2": np.nan, "lambda_ridge": np.nan,
        "deltae76_matched": np.nan, "deltae2000_matched": np.nan,
        "ccm_cond": np.nan, "ccm_offdiag_ratio": np.nan,
        "rmse_channel_0": np.nan, "rmse_channel_1": np.nan, "rmse_channel_2": np.nan,
        "intra_lab_var": np.nan,
        "n_singleton": None, "min_cluster": None, "max_cluster": None,
        "fallback_trigger": None,
        "error": error,
    }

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
# NOISE FIGURES
# ---------------------------------------------------------------------------

def _save_noise_figures(noisy_id, refined_for_fig,
                        true_labels_36, ideal_centroids, results_dir):
    fig_dir = os.path.join(results_dir, f"barcode_{noisy_id:03d}", "figures")
    os.makedirs(fig_dir, exist_ok=True)

    for method_name, refined in refined_for_fig.items():
        save_path = os.path.join(fig_dir, f"noise_{method_name}.png")
        try:
            fig_4_2_noise_analysis(
                refined, true_labels_36, ideal_centroids,
                save_path=save_path,
            )
        except Exception:
            pass

# ---------------------------------------------------------------------------
# PER-BARCODE COMBINED R² + CONFUSION MATRIX TXT
# ---------------------------------------------------------------------------

def _save_r2_txt(noisy_id, r2_rows, confusion_by_shift, results_dir):
    barcode_dir = os.path.join(results_dir, f"barcode_{noisy_id:03d}")
    os.makedirs(barcode_dir, exist_ok=True)

    def _f(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "    N/A"
        return f"{v:7.4f}"

    rows = sorted(r2_rows, key=lambda r: (r["shift_pct"], r["method"]))

    sep   = "═" * 130
    lines = [
        sep,
        f"  R² / Alpha / Beta / CCM Diagnostics — BARCODE {noisy_id:03d}  "
        f"(Standard + 7 Baselines + acePC)",
        "  mode='unsupervised' -> acePC (pre-correction diagnostics)",
        "  mode='baseline'     -> Standard + 7 baselines (post-hoc, final-output diagnostics)",
        sep,
        "",
    ]

    lines.append(
        f"  {'Method':<32} {'Mode':<13} {'Shift':>6} {'R²_Avg':>8} "
        f"{'αR':>7} {'αG':>7} {'αB':>7} "
        f"{'βR':>7} {'βG':>7} {'βB':>7} "
        f"{'n_pairs':>7} {'Path':<20} {'baseR²':>8} {'λ_ridge':>9} "
        f"{'Ds_pre':>8} {'cond':>8} {'offdiag':>8} {'fallback':<24}"
    )
    lines.append(f"  {'─'*195}")
    for r in rows:
        lines.append(
            f"  {r['method']:<32} {r['mode']:<13} {r['shift_pct']:>5}% "
            f"{_f(r['r2_global'])} "
            f"{_f(r['alpha_R'])} {_f(r.get('alpha_G'))} {_f(r.get('alpha_B'))} "
            f"{_f(r['beta_R'])} {_f(r.get('beta_G'))} {_f(r.get('beta_B'))} "
            f"{str(r.get('n_pairs','-') if r.get('n_pairs') is not None else '-'):>7} "
            f"{str(r.get('path','-')):<20} "
            f"{_f(r.get('baseline_r2'))} "
            f"{_f(r.get('lambda_ridge'))} "
            f"{_f(r.get('deltae76_matched'))} "
            f"{_f(r.get('ccm_cond'))} "
            f"{_f(r.get('ccm_offdiag_ratio'))} "
            f"{str(r.get('fallback_trigger') or '-'):<24}"
        )

    lines.append("")
    lines.append(sep)
    lines.append(f"  BARCODE {noisy_id:03d} — CONFUSION MATRIX (this barcode's own tiles)")
    lines.append(sep)
    lines.append("")

    for method in METHOD_NAMES:
        lines.append(f"  {'─'*100}")
        lines.append(f"  {method}")
        lines.append(f"  {'─'*100}")

        for shift_pct in SHIFT_LEVELS:
            cm = confusion_by_shift.get(method, {}).get(shift_pct)
            if cm is None or cm.sum() == 0:
                lines.append(f"    SHIFT ±{shift_pct}%: no data")
                continue

            lines.append(f"    SHIFT ±{shift_pct}%")
            header = "    True\\Pred " + "".join(f"{c:>5}" for c in COLOUR_NAMES)
            lines.append(header)
            for i, name in enumerate(COLOUR_NAMES):
                row_str = f"    {name:<7} " + "".join(f"{cm[i,j]:>5}" for j in range(N_COLOURS))
                lines.append(row_str)

            total = cm.sum()
            correct = np.diag(cm).sum()
            overall = 100 * correct / total if total > 0 else 0.0
            lines.append(f"    Overall accuracy: {overall:.2f}%")
            lines.append("")

    lines.append(sep)
    fname = os.path.join(barcode_dir, f"r2_{noisy_id:03d}.txt")
    with open(fname, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

# ---------------------------------------------------------------------------
# WORKER
# ---------------------------------------------------------------------------

def _worker(args):
    (pair, ideal_centroids, centroid_colors,
     results_dir, is_sample, shift_seeds, scan_num) = args

    noisy_id       = pair["noisy_id"]
    noisy_path     = pair["noisy_path"]
    orig_png       = pair["orig_png"]
    orig_txt       = pair["orig_txt"]

    true_labels_raw = orig_txt.get("true_labels", "")
    true_labels_36   = build_true_labels_36(true_labels_raw)

    try:
        refined_orig     = refine_image(orig_png)
        _orig_rgb        = _load_rgb(orig_png)
        _orig_rgb        = cv2.resize(_orig_rgb, (RESIZE_DIM, RESIZE_DIM))
        orig_pixel_stack = image_to_stack(
            _orig_rgb, 36, RESIZE_DIM // GRID_COLS, RESIZE_DIM // GRID_COLS,
            grid_cols=GRID_COLS,
        )

        csv_rows         = []
        r2_rows          = []
        results_by_shift = {}
        ch_acc_by_shift  = {}
        refined_for_fig  = {}
        sample_data      = {}
        vis_rows_by_shift = {}

        confusion_by_shift = {
            m: {s: np.zeros((N_COLOURS, N_COLOURS), dtype=np.int64) for s in SHIFT_LEVELS}
            for m in METHOD_NAMES
        }

        cache_ctx = CacheCtx(cache_root=CACHE_ROOT, scan_num=scan_num,
                             noisy_id=noisy_id)

        for shift_idx, shift_pct in enumerate(SHIFT_LEVELS):
            seed = int(shift_seeds[shift_idx]) + noisy_id
            rng  = np.random.default_rng(seed)
            gains, offsets = sample_shift_gains_offsets(rng, shift_pct)

            v48_tile_stack = _get_tile_stack(noisy_path, gains, offsets, cache_ctx)

            results_by_shift[shift_pct] = {}
            ch_acc_by_shift[shift_pct]  = {}

            if is_sample:
                vis_rows_by_shift[shift_pct] = {
                    'gt_img':      _make_gt_image(true_labels_36),
                    'shifted_img': None,
                    'enhanced':    {},
                }
                if shift_pct > 0:
                    try:
                        shifted_colors = v48_tile_stack.astype(np.float32).mean(axis=(1, 2))
                        vis_rows_by_shift[shift_pct]['shifted_img'] = \
                            _colors_to_grid_image(shifted_colors)
                    except Exception:
                        pass

            for method_name, method_fn in METHODS:
                mode = _method_mode(method_name)
                try:
                    t0 = time.time()

                    if method_name in PROPOSED_SET:
                        result = method_fn(v48_tile_stack)
                    else:
                        result = method_fn(noisy_path, gains, offsets)

                    runtime = time.time() - t0
                    refined, enhanced_pixels, debug_meta = result

                    if method_name not in PROPOSED_SET:
                        try:
                            _, _, use_fallback, post_dbg = \
                                estimate_shifts_blind_from_colors(refined)
                            debug_meta = {
                                'path': 'blind_ghe_fallback' if use_fallback else 'blind',
                                'debug': post_dbg,
                            }
                        except Exception:
                            debug_meta = None

                    np.random.seed(RANDOM_SEED + noisy_id * 1000 + shift_pct)
                    est_36, _ = run_fcm(refined, ideal_centroids)

                    la     = label_accuracy(est_36, true_labels_36)
                    snr    = snr_metrics(refined, true_labels_36, ideal_centroids)

                    enhanced_stack = _to_pixel_tile_stack(enhanced_pixels)
                    de_pixel = compute_delta_e_pixel(enhanced_stack, orig_pixel_stack)
                    de_tile  = compute_delta_e_tile(refined, refined_orig)
                    ch_acc = channel_accuracy(est_36, true_labels_36, centroid_colors)

                    results_by_shift[shift_pct][method_name] = {
                        "label_acc":     la["accuracy"],
                        "snr":           snr["snr"],
                        "psnr":          snr["psnr"],
                        "mse":           snr["mse"],
                        "delta_e_pixel": de_pixel,
                        "delta_e_tile":  de_tile,
                        "runtime":       runtime,
                        "error":         None,
                    }

                    ch_acc_by_shift[shift_pct][method_name] = ch_acc

                    row = {
                        "noisy_id":      noisy_id,
                        "orig_id":       pair["orig_id"],
                        "shift_pct":     shift_pct,
                        "method":        method_name,
                        "label_acc":     la["accuracy"],
                        "snr":           snr["snr"],
                        "psnr":          snr["psnr"],
                        "mse":           snr["mse"],
                        "delta_e_pixel": de_pixel,
                        "delta_e_tile":  de_tile,
                        "runtime":       runtime,
                    }
                    for i in range(8):
                        row[f"ch_acc_{i}"] = ch_acc[i]["accuracy"]
                    csv_rows.append(row)

                    if debug_meta is not None:
                        r2_rows.append(_extract_r2_row(
                            noisy_id, shift_pct, method_name, mode, debug_meta,
                        ))
                    else:
                        r2_rows.append(_na_r2_row(
                            noisy_id, shift_pct, method_name, mode,
                        ))

                    true_arr = np.array(true_labels_36).flatten()
                    pred_arr = np.array(est_36).flatten()

                    for t, p in zip(true_arr, pred_arr):
                        ti = int(t) % N_COLOURS
                        pi = int(p) % N_COLOURS
                        confusion_by_shift[method_name][shift_pct][ti, pi] += 1

                    if is_sample:
                        try:
                            vis_rows_by_shift[shift_pct]['enhanced'][method_name] = \
                                _colors_to_grid_image(refined)
                        except Exception:
                            pass

                    if shift_pct == 0 and is_sample:
                        if method_name in NOISE_FIG_METHODS:
                            refined_for_fig[method_name] = refined
                        if method_name in SAMPLE_METHODS:
                            sample_data[method_name] = {
                                "refined":       refined,
                                "ch_acc":        ch_acc,
                                "label_acc":     la,
                                "snr":           snr,
                                "delta_e_pixel": de_pixel,
                                "delta_e_tile":  de_tile,
                            }

                except Exception:
                    tb = traceback.format_exc()
                    print(f"  [ERROR] {method_name} shift={shift_pct} "
                          f"barcode_{noisy_id:03d}\n{tb}")
                    results_by_shift[shift_pct][method_name] = {"error": tb[:100]}
                    row = {
                        "noisy_id":      noisy_id,
                        "orig_id":       pair["orig_id"],
                        "shift_pct":     shift_pct,
                        "method":        method_name,
                        "label_acc":     None,
                        "snr":           None,
                        "psnr":          None,
                        "mse":           None,
                        "delta_e_pixel": None,
                        "delta_e_tile":  None,
                        "runtime":       None,
                    }
                    for i in range(8):
                        row[f"ch_acc_{i}"] = None
                    csv_rows.append(row)

                    r2_rows.append(_na_r2_row(
                        noisy_id, shift_pct, method_name, mode,
                        error="method_failed",
                    ))

        try:
            save_barcode_result(
                noisy_id, pair["orig_id"],
                csv_rows, centroid_colors, results_dir,
            )
        except Exception:
            pass

        try:
            from report_generator import save_barcode_channel_txt
            save_barcode_channel_txt(
                noisy_id, pair["orig_id"],
                csv_rows, centroid_colors, results_dir,
            )
        except Exception:
            pass

        try:
            _save_r2_txt(noisy_id, r2_rows, confusion_by_shift, results_dir)
        except Exception:
            pass

        if is_sample:
            try:
                _save_noise_figures(
                    noisy_id, refined_for_fig,
                    true_labels_36, ideal_centroids, results_dir,
                )
            except Exception:
                pass

            try:
                orig_grid_img = _colors_to_grid_image(refined_orig)
            except Exception:
                orig_grid_img = None

            for method_name in METHOD_NAMES:
                try:
                    _save_visualize(
                        noisy_id, scan_num, method_name,
                        vis_rows_by_shift, orig_grid_img, results_dir,
                    )
                except Exception:
                    pass

            try:
                from visualization import generate_figures
                generate_figures(
                    noisy_id=noisy_id,
                    orig_path=orig_png,
                    noisy_path=noisy_path,
                    csv_rows=csv_rows,
                    sample_data=sample_data,
                    true_labels=true_labels_36,
                    centroid_colors=centroid_colors,
                    results_dir=results_dir,
                    ideal_centroids=ideal_centroids,
                )
            except Exception:
                pass

        return {
            "noisy_id":           noisy_id,
            "csv_rows":           csv_rows,
            "r2_rows":            r2_rows,
            "confusion_by_shift": confusion_by_shift,
            "error":              None,
        }

    except Exception:
        tb = traceback.format_exc()
        print(f"  [ERROR] barcode_{noisy_id:03d}: {tb[:300]}")
        return {
            "noisy_id": noisy_id, "csv_rows": [], "r2_rows": [],
            "confusion_by_shift": {
                m: {s: np.zeros((N_COLOURS, N_COLOURS), dtype=np.int64) for s in SHIFT_LEVELS}
                for m in METHOD_NAMES
            },
            "error": tb,
        }
# ---------------------------------------------------------------------------
# COMBINED CCM + CONFUSION SUMMARY
# ---------------------------------------------------------------------------

def _write_ccm_and_confusion(all_r2_rows: list, conf_totals: dict, results_dir: str):
    def _fmt(vals):
        valid = [v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
        if not valid:
            return "N/A"
        arr = np.array(valid)
        return (f"{np.median(arr):.4f} [{np.percentile(arr,25):.4f},"
                f"{np.percentile(arr,75):.4f}]  |  "
                f"{np.mean(arr):.4f}±{np.std(arr):.4f}")

    def _fmt_ab(vals):
        valid = [v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
        if not valid:
            return "N/A"
        arr = np.array(valid)
        return f"{np.mean(arr):.4f} ± {np.std(arr):.4f}"

    def _fmt_mean_int(vals):
        valid = [v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
        if not valid:
            return "N/A"
        arr = np.array(valid, dtype=float)
        return f"{np.mean(arr):.2f}"

    def _fmt_mode(vals):
        valid = [v for v in vals if v is not None and str(v).strip() not in ("", "-", "None")]
        if not valid:
            return "N/A"
        counts = Counter(valid)
        top_val, top_cnt = counts.most_common(1)[0]
        pct = 100 * top_cnt / len(valid)
        return f"{top_val} ({pct:.1f}%)"

    sep   = "═" * 110
    lines = [
        sep,
        "  CCM DIAGNOSTICS + CONFUSION MATRIX — Standard + 7 Baselines + acePC",
        "  mode='unsupervised' -> acePC (pre-correction diagnostics)",
        "  mode='baseline'     -> Standard + 7 baselines (post-hoc, final-output diagnostics)",
        "  R²  -> median [Q1, Q3]  |  mean±std",
        "  α/β -> mean±std",
        sep, "",
        "",
        "─" * 110,
        "  SECTION 1 — R² / ALPHA / BETA / CCM DIAGNOSTICS",
        "─" * 110,
        "",
    ]

    for shift_pct in SHIFT_LEVELS:
        lines.append(f"{'─'*110}")
        lines.append(f"  SHIFT ±{shift_pct}%")
        lines.append(f"{'─'*110}")

        for method in METHOD_NAMES:
            rows = [r for r in all_r2_rows
                    if r["shift_pct"] == shift_pct
                    and r["method"] == method
                    and r.get("error") is None]

            if not rows:
                continue

            n = len(rows)
            mode_label = rows[0].get("mode", "-")
            fallback_n = sum(1 for r in rows
                               if "fallback" in str(r.get("path","")).lower()
                               or "ghe" in str(r.get("path","")).lower())
            fallback_pct = fallback_n / n * 100.0

            lines.append(f"  {method}  (mode={mode_label}, n={n}, GHE_fallback={fallback_pct:.2f}%)")
            lines.append(f"  {'─'*90}")

            for col, label in [('r2_R','R²_R'),('r2_G','R²_G'),
                                ('r2_B','R²_B'),('r2_global','R²_Avg')]:
                lines.append(f"    {label:<10}: {_fmt([r[col] for r in rows])}")
            lines.append("")
            lines.append(f"    {'— Alpha (Gain / CCM Diagonal) —'}")
            for col, label in [('alpha_R','α_R'),('alpha_G','α_G'),('alpha_B','α_B')]:
                lines.append(f"    {label:<10}: {_fmt_ab([r[col] for r in rows])}")
            lines.append("")
            lines.append(f"    {'— Beta (Offset) —'}")
            for col, label in [('beta_R','β_R'),('beta_G','β_G'),('beta_B','β_B')]:
                lines.append(f"    {label:<10}: {_fmt_ab([r[col] for r in rows])}")
            lines.append("")

            lines.append(f"    {'— CCM Diagnostics —'}")
            for col, label in [
                ('baseline_r2', 'baseR²'), ('lambda_ridge', 'λ_ridge'),
                ('deltae76_matched', 'Ds_pre_76'), ('deltae2000_matched', 'Ds_pre_2000'),
                ('ccm_cond', 'ccm_cond'), ('ccm_offdiag_ratio', 'offdiag'),
                ('rmse_channel_0', 'rmse_R'), ('rmse_channel_1', 'rmse_G'), ('rmse_channel_2', 'rmse_B'),
                ('intra_lab_var', 'intra_var'),
            ]:
                lines.append(f"    {label:<14}: {_fmt([r.get(col) for r in rows])}")
            lines.append("")

            lines.append(f"    {'— Additional Diagnostics (Summary Value) —'}")
            lines.append(f"    {'path':<14}: {_fmt_mode([r.get('path') for r in rows])}")
            lines.append(f"    {'fallback_trig':<14}: {_fmt_mode([r.get('fallback_trigger') for r in rows])}")
            lines.append(f"    {'n_pairs':<14}: {_fmt_mean_int([r.get('n_pairs') for r in rows])}")
            lines.append(f"    {'n_singleton':<14}: {_fmt_mean_int([r.get('n_singleton') for r in rows])}")
            lines.append(f"    {'min_cluster':<14}: {_fmt_mean_int([r.get('min_cluster') for r in rows])}")
            lines.append(f"    {'max_cluster':<14}: {_fmt_mean_int([r.get('max_cluster') for r in rows])}")
            lines.append("")

        lines.append("")

    lines.append("─" * 110)
    lines.append("  SECTION 2 — CONFUSION MATRIX (all 9 methods)")
    lines.append("  Row = true color, Column = predicted color")
    lines.append("─" * 110)
    lines.append("")

    for method in METHOD_NAMES:
        lines.append(f"{'═'*90}")
        lines.append(f"  {method}")
        lines.append(f"{'═'*90}")

        for shift_pct in SHIFT_LEVELS:
            cm = conf_totals.get(method, {}).get(shift_pct)
            if cm is None or cm.sum() == 0:
                lines.append(f"  SHIFT ±{shift_pct}%: no data")
                lines.append("")
                continue

            lines.append(f"  {'─'*86}")
            lines.append(f"  SHIFT ±{shift_pct}%")
            lines.append(f"  {'─'*86}")

            header = "  True\\Pred " + "".join(f"{c:>7}" for c in COLOUR_NAMES)
            lines.append(header)
            for i, name in enumerate(COLOUR_NAMES):
                row_str = f"  {name:<9} " + "".join(f"{cm[i,j]:>7}" for j in range(N_COLOURS))
                lines.append(row_str)
            lines.append("")

            total_per_class = cm.sum(axis=1)
            correct_per_class = np.diag(cm)
            overall = correct_per_class.sum() / cm.sum() * 100 if cm.sum() > 0 else 0.0

            lines.append(f"  Overall accuracy: {overall:.2f}%")
            lines.append("")
            lines.append(f"    {'Color':<6}  {'Acc%':>7}  {'n_tile':>8}  Most confused with")
            for i, name in enumerate(COLOUR_NAMES):
                if total_per_class[i] == 0:
                    continue
                acc_i = 100 * correct_per_class[i] / total_per_class[i]
                row = cm[i].copy()
                row[i] = 0
                confused_j = row.argmax()
                confused_n = row[confused_j]
                confused_name = COLOUR_NAMES[confused_j] if confused_n > 0 else '—'
                confused_pct = 100 * confused_n / total_per_class[i] if confused_n > 0 else 0
                lines.append(f"    {name:<6}  {acc_i:7.2f}%  {total_per_class[i]:>8}  "
                            f"→ {confused_name} ({confused_pct:.1f}%)")
            lines.append("")

    lines.append(sep)
    summary_dir = os.path.join(results_dir, "summary")
    os.makedirs(summary_dir, exist_ok=True)
    out = os.path.join(summary_dir, "ccm_and_confusion.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _save_visualize(noisy_id, scan_num, method_name, rows_by_shift, orig_grid_img, results_dir):
    plt.rcParams.update(STYLE)
    fig_dir = os.path.join(results_dir, f"barcode_{noisy_id:03d}", "figures")
    os.makedirs(fig_dir, exist_ok=True)

    vtag       = method_name
    col_labels = ["Ground Truth", "Original", "Shifted", "Enhanced"]
    n_rows     = len(SHIFT_LEVELS)

    fig, axes = plt.subplots(n_rows, 4, figsize=(4*3.5, n_rows*3.5))
    if n_rows == 1:
        axes = [axes]

    for row_i, shift_pct in enumerate(SHIFT_LEVELS):
        row_data = rows_by_shift.get(shift_pct, {})
        row_axes = axes[row_i]
        row_axes[0].set_ylabel(
            f"Shift={shift_pct}", fontsize=11, fontweight='bold',
            rotation=0, labelpad=60, va='center'
        )

        gt_img       = row_data.get('gt_img')
        shifted_img  = row_data.get('shifted_img')
        enhanced_img = row_data.get('enhanced', {}).get(method_name)

        imgs = [gt_img, orig_grid_img,
                shifted_img if shift_pct > 0 else None,
                enhanced_img]

        for col_i, (ax, img) in enumerate(zip(row_axes, imgs)):
            if row_i == 0:
                ax.set_title(col_labels[col_i], fontsize=11, fontweight='bold', pad=6)
            if img is None:
                ax.set_facecolor('#dddddd')
                ax.text(0.5, 0.5, '—', ha='center', va='center',
                        transform=ax.transAxes, fontsize=16, color='#888888')
                ax.axis('off')
            else:
                ax.imshow(img)
                ax.axis('off')

    plt.subplots_adjust(wspace=0.04, hspace=0.08,
                        left=0.08, right=0.99, top=0.97, bottom=0.01)
    fname = f"barcode_{noisy_id:03d}_scan{scan_num}_{vtag}.png"
    fig.savefig(os.path.join(fig_dir, fname), dpi=200,
                bbox_inches='tight', facecolor='white')
    plt.close(fig)

# ---------------------------------------------------------------------------
# CONSOLE PRINT — BASELINE CCM REPORT
# ---------------------------------------------------------------------------

def print_baseline_ccm_report(all_r2_rows: list):
    print("\n" + "="*70)
    print("BASELINE CCM REPORT — Standard + 7 Baselines (post-hoc R²/CCM diagnostics)")
    print("="*70)
    for shift_pct in SHIFT_LEVELS:
        print(f"\nShift {shift_pct}%:")
        for method in BASELINE_NAMES:
            rows = [r for r in all_r2_rows
                    if r["shift_pct"] == shift_pct
                    and r["method"] == method
                    and r.get("error") is None]
            if not rows:
                print(f"  {method:<20}: no data")
                continue
            r2_vals    = [r["r2_global"] for r in rows if not np.isnan(r["r2_global"])]
            alpha_vals = [r["alpha_R"]   for r in rows if not np.isnan(r["alpha_R"])]
            beta_vals  = [r["beta_R"]    for r in rows if not np.isnan(r["beta_R"])]
            r2_str    = f"{np.mean(r2_vals):.4f}"    if r2_vals    else "N/A"
            alpha_str = f"{np.mean(alpha_vals):.4f}" if alpha_vals else "N/A"
            beta_str  = f"{np.mean(beta_vals):.4f}"  if beta_vals  else "N/A"
            print(f"  {method:<20}: R²_avg={r2_str:>8}  α_R={alpha_str:>8}  β_R={beta_str:>8}")


def print_acepc_ccm_summary(all_r2_rows: list):
    print("\n" + "="*70)
    print("acePC CCM SUMMARY (pre-correction diagnostics)")
    print("="*70)
    for shift_pct in SHIFT_LEVELS:
        rows = [r for r in all_r2_rows
                if r["shift_pct"] == shift_pct
                and r["method"] == "acePC"
                and r.get("error") is None]
        if not rows:
            print(f"\nShift {shift_pct}%: no data")
            continue
        r2_vals = [r["r2_global"] for r in rows if not np.isnan(r["r2_global"])]
        r2_str  = f"{np.mean(r2_vals):.4f}" if r2_vals else "N/A"
        print(f"\nShift {shift_pct}%:  R²_avg = {r2_str}")

# ---------------------------------------------------------------------------
# DATASET RUNNER
# ---------------------------------------------------------------------------

def run_dataset(noisy_dir: str, results_dir: str, selected_ids: set, scan_num: int):
    SEP = "=" * 60
    print(f"\n{SEP}")
    print(f"  Scan     : {scan_num}")
    print(f"  Noisy    : {noisy_dir}")
    print(f"  Output   : {results_dir}")
    print(f"  Barcodes : {len(selected_ids)}")
    print(f"  Shifts   : {SHIFT_LEVELS}")
    print(f"  Methods  : {len(METHOD_NAMES)}")
    print(f"  Workers  : {N_WORKERS}")
    print(SEP)

    os.makedirs(results_dir, exist_ok=True)
    ideal_centroids, centroid_colors = load_centroids_config()

    all_pairs = load_all_pairs(ORIG_DIR, noisy_dir)
    pairs = [p for p in all_pairs if p["noisy_id"] in selected_ids]
    pairs.sort(key=lambda p: p["noisy_id"])
    print(f"  Filtered: {len(pairs)} barcodes")

    master_rng  = np.random.default_rng(RANDOM_SEED)
    shift_seeds = master_rng.integers(0, 10**6, size=len(SHIFT_LEVELS)).tolist()

    args_list = [
        (p, ideal_centroids, centroid_colors,
         results_dir, p["noisy_id"] in SAMPLE_IDS, shift_seeds, scan_num)
        for p in pairs
    ]

    all_csv_rows = []
    all_r2_rows  = []
    conf_totals  = {
        m: {s: np.zeros((N_COLOURS, N_COLOURS), dtype=np.int64) for s in SHIFT_LEVELS}
        for m in METHOD_NAMES
    }
    processed    = 0
    errors       = 0

    with Pool(N_WORKERS) as pool:
        try:
            for r in pool.imap_unordered(_worker, args_list, chunksize=5):
                processed += 1
                if r.get("error"):
                    errors += 1
                else:
                    all_csv_rows.extend(r["csv_rows"])
                    all_r2_rows.extend(r["r2_rows"])
                    for m in METHOD_NAMES:
                        for s in SHIFT_LEVELS:
                            conf_totals[m][s] += r["confusion_by_shift"][m][s]
                if processed % 1000 == 0:
                    print(f"  [{processed}/{len(args_list)}] processed — errors: {errors}")
                if os.path.exists(STOP_FILE):
                    print("\n  ⚠ STOP file detected, stopping...")
                    pool.terminate()
                    pool.join()
                    break
        except KeyboardInterrupt:
            print("\n  ⚠ Interrupted by user.")
            pool.terminate()
            pool.join()
            return False, all_csv_rows, all_r2_rows, conf_totals

    print(f"  ✅ {processed} barcodes processed (errors: {errors})")

    if os.path.exists(STOP_FILE):
        return True, all_csv_rows, all_r2_rows, conf_totals

    summary_dir = os.path.join(results_dir, "summary")
    os.makedirs(summary_dir, exist_ok=True)

    try:
        summary = compute_summary(all_csv_rows)
        write_summary(summary, summary_dir)
        save_channel_summary_txt(summary, centroid_colors, summary_dir)
    except Exception as e:
        print(f"  ❌ Summary error: {e}")
        traceback.print_exc()

    try:
        _write_ccm_and_confusion(all_r2_rows, conf_totals, results_dir)
    except Exception as e:
        print(f"  ❌ CCM+Confusion summary error: {e}")
        traceback.print_exc()

    try:
        generate_summary_figures(summary, summary_dir)
    except Exception as e:
        print(f"  ❌ Summary figure error: {e}")
        traceback.print_exc()

    console_out_path = os.path.join(summary_dir, "versions_console_output.txt")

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
        with open(console_out_path, "w", encoding="utf-8") as f:
            sys.stdout = _Tee(real_stdout, f)
            try:
                print(f"\n{'='*60}\n  SCAN {scan_num}\n{'='*60}")
                print_baseline_ccm_report(all_r2_rows)
                print_acepc_ccm_summary(all_r2_rows)
            finally:
                sys.stdout = real_stdout
    except Exception as e:
        sys.stdout = real_stdout
        print(f"  ❌ print_* functions error: {e}")
        traceback.print_exc()

    return False, all_csv_rows, all_r2_rows, conf_totals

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
    if os.path.exists(STOP_FILE):
        os.remove(STOP_FILE)
        print("  [INFO] Cleared stale STOP file.")

    SEP = "=" * 60
    print(f"\n{SEP}")
    print("  run_versions — Standard + Baselines + acePC")
    print(f"  Methods : {len(METHOD_NAMES)}")
    print(f"  Shifts  : {SHIFT_LEVELS}")
    print(SEP)

    mode_idx = _ask("Mode:", [
        "Selective  (100 barcodes — 1-50 + 9761-9810)",
        "Normal     (all 10010 barcodes)",
        "Custom     (enter start/end ID)",
    ])

    if mode_idx == 0:
        selected_ids = SELECTIVE_IDS
        prefix       = "results_selective"
    elif mode_idx == 1:
        selected_ids = set(range(1, 10011))
        prefix       = "results_full"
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
        prefix       = f"results_custom_{start_id}_{end_id}"

    ds_idx = _ask("Dataset:", [
        "All three (scan_1 + 2 + 3)",
        "scan_1 only",
        "scan_2 only",
        "scan_3 only",
    ])

    if ds_idx == 0:
        noisy_dirs = NOISY_DIRS
        suffixes   = ["1", "2", "3"]
    else:
        noisy_dirs = [NOISY_DIRS[ds_idx - 1]]
        suffixes   = [str(ds_idx)]

    results_dirs = [
        os.path.join("results", f"{prefix}_v48-baseline_{s}")
        for s in suffixes
    ]

    csv_rows_by_scan  = {}
    r2_rows_by_scan   = {}
    conf_by_scan      = {}

    for noisy_dir, results_dir, suffix in zip(noisy_dirs, results_dirs, suffixes):
        stopped, scan_csv_rows, scan_r2_rows, scan_conf = run_dataset(
            noisy_dir, results_dir, selected_ids, int(suffix)
        )
        csv_rows_by_scan[int(suffix)] = scan_csv_rows
        r2_rows_by_scan[int(suffix)]  = scan_r2_rows
        conf_by_scan[int(suffix)]     = scan_conf
        if stopped:
            print("  ⚠ Remaining datasets skipped due to STOP.")
            break

    try:
        os.makedirs(RESULT_DIR, exist_ok=True)

        combined_path = write_combined_metrics_versions_parquet(
            csv_rows_by_scan, r2_rows_by_scan, RESULT_DIR,
        )
        confusion_path = write_confusion_details_versions_parquet(
            conf_by_scan, RESULT_DIR,
        )
        per_barcode_path = write_per_barcode_metrics_parquet(
            csv_rows_by_scan, r2_rows_by_scan, RESULT_DIR,
        )
    except Exception as e:
        print(f"  ❌ Results parquet error: {e}")
        traceback.print_exc()

    print(f"\n{SEP}")
    print("✅ All tests completed.")
    print(SEP)


if __name__ == "__main__":
    main()