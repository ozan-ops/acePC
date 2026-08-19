"""
acepc.py
========
acePC (Adaptive Color Enhancement via Palette-Constrained CCM Estimation)
core implementation.

Blind palette-constrained CCM estimation for print-scan color barcode
correction. See: "Blind Color Calibration for Palette-Constrained Imaging
Systems: Application to Color Barcode Classification".
"""

import numpy as np
import cv2
from sklearn.cluster import AgglomerativeClustering
from scipy.optimize import nnls  # Non-Negative Least Squares
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import Ridge


# ──────────────────────────────────────────────────────────────────────────────
# LAB conversion & CIEDE2000  (pure-NumPy; no additional dependencies)
# ──────────────────────────────────────────────────────────────────────────────

def _rgb_to_lab_std(rgb_0_255):
    """
    Vectorised sRGB (0-255, float or uint8) -> CIE L*a*b* (standard ranges).
    D65 illuminant, 2-degree observer.
    Input : (..., 3) RGB
    Output: (..., 3) L* [0,100]  a* [-128,127]  b* [-128,127]
    """
    rgb = np.asarray(rgb_0_255, dtype=np.float64) / 255.0
    # sRGB gamma expansion
    lin = np.where(rgb > 0.04045,
                   ((rgb + 0.055) / 1.055) ** 2.4,
                   rgb / 12.92)
    # Linear RGB -> CIE XYZ  (IEC 61966-2-1, D65)
    M = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = lin @ M.T                       # (..., 3)
    # XYZ -> L*a*b*  (D65 reference whites)
    Xn, Yn, Zn = 0.9504559, 1.0, 1.0890578
    t = xyz / np.array([Xn, Yn, Zn])
    delta = 6.0 / 29.0
    ft = np.where(t > delta ** 3, t ** (1.0 / 3.0),
                  t / (3 * delta ** 2) + 4.0 / 29.0)
    L =  116 * ft[..., 1] - 16
    a =  500 * (ft[..., 0] - ft[..., 1])
    b =  200 * (ft[..., 1] - ft[..., 2])
    return np.stack([L, a, b], axis=-1)


def _delta_e_2000(lab1, lab2):
    """
    Vectorised CIE Delta E 2000  (ISO 11664-6).
    lab1, lab2 : (..., 3)  in standard CIE ranges
    Returns    : (...,)    Delta E00 values
    """
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    C1 = np.sqrt(a1**2 + b1**2);  C2 = np.sqrt(a2**2 + b2**2)
    Cb = (C1 + C2) / 2.0;         Cb7 = Cb**7
    G  = 0.5 * (1.0 - np.sqrt(Cb7 / (Cb7 + 25.0**7)))
    a1p = a1 * (1.0 + G);         a2p = a2 * (1.0 + G)

    C1p = np.sqrt(a1p**2 + b1**2); C2p = np.sqrt(a2p**2 + b2**2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0

    dh  = np.abs(h1p - h2p)
    dhp = np.where(C1p * C2p == 0, 0.0,
          np.where(dh <= 180.0,    h2p - h1p,
          np.where(h2p <= h1p,     h2p - h1p + 360.0,
                                   h2p - h1p - 360.0)))

    dLp = L2 - L1
    dCp = C2p - C1p
    dHp = 2.0 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp / 2.0))

    Lbp  = (L1 + L2) / 2.0;  Cbp  = (C1p + C2p) / 2.0; Cbp7 = Cbp**7
    hbp  = np.where(C1p * C2p == 0, h1p + h2p,
           np.where(dh <= 180.0,    (h1p + h2p) / 2.0,
           np.where(h1p + h2p < 360.0, (h1p + h2p + 360.0) / 2.0,
                                        (h1p + h2p - 360.0) / 2.0)))

    T  = (1.0
          - 0.17 * np.cos(np.radians(hbp - 30.0))
          + 0.24 * np.cos(np.radians(2.0 * hbp))
          + 0.32 * np.cos(np.radians(3.0 * hbp + 6.0))
          - 0.20 * np.cos(np.radians(4.0 * hbp - 63.0)))
    SL = 1.0 + 0.015 * (Lbp - 50.0)**2 / np.sqrt(20.0 + (Lbp - 50.0)**2)
    SC = 1.0 + 0.045 * Cbp
    SH = 1.0 + 0.015 * Cbp * T
    RT = (-np.sin(np.radians(60.0 * np.exp(-((hbp - 275.0) / 25.0)**2)))
          * 2.0 * np.sqrt(Cbp7 / (Cbp7 + 25.0**7)))

    return np.sqrt((dLp / SL)**2 + (dCp / SC)**2 + (dHp / SH)**2
                   + RT * (dCp / SC) * (dHp / SH))

PALETTE_8 = {
    'K': np.array([  0,   0,   0], dtype=np.float32),
    'R': np.array([255,   0,   0], dtype=np.float32),
    'G': np.array([  0, 255,   0], dtype=np.float32),
    'B': np.array([  0,   0, 255], dtype=np.float32),
    'C': np.array([  0, 255, 255], dtype=np.float32),
    'M': np.array([255,   0, 255], dtype=np.float32),
    'Y': np.array([255, 255,   0], dtype=np.float32),
    'W': np.array([255, 255, 255], dtype=np.float32),
}
PALETTE_ARR  = np.array(list(PALETTE_8.values()), dtype=np.float32)
PALETTE_KEYS = list(PALETTE_8.keys())

_CROP_RATIO    = 0.40
_MAX_K         = 8
_MIN_K         = int(_MAX_K * 0.75)  # fallback threshold

_MIN_R2         = 0.2  # fallback R^2 threshold

# ----------------------------------------------------------------------
# Stack utilities
# ----------------------------------------------------------------------
def stack_to_image(tile_stack, grid_rows=6, grid_cols=6):
    N, H, W, C = tile_stack.shape
    img = np.zeros((grid_rows * H, grid_cols * W, C), dtype=tile_stack.dtype)
    for idx in range(N):
        r, c = idx // grid_cols, idx % grid_cols
        img[r*H:(r+1)*H, c*W:(c+1)*W, :] = tile_stack[idx]
    return img

def image_to_stack(img, N, H, W, grid_cols=6):
    stack = np.empty((N, H, W, 3), dtype=img.dtype)
    for idx in range(N):
        r, c = idx // grid_cols, idx % grid_cols
        stack[idx] = img[r*H:(r+1)*H, c*W:(c+1)*W, :]
    return stack

def _tile_means(tile_stack):
    return tile_stack.astype(np.float32).mean(axis=(1, 2))

# ----------------------------------------------------------------------
# Center-crop
# ----------------------------------------------------------------------
def center_crop_tile_colors(tile_stack, crop_ratio=_CROP_RATIO):
    arr = tile_stack.astype(np.float32)
    N, H, W, _ = arr.shape
    margin_h = int(H * (1.0 - crop_ratio) / 2.0)
    margin_w = int(W * (1.0 - crop_ratio) / 2.0)
    r0, r1 = max(margin_h, 0), min(H - margin_h, H)
    c0, c1 = max(margin_w, 0), min(W - margin_w, W)
    if r1 <= r0 or c1 <= c0:
        return arr.mean(axis=(1, 2))
    center = arr[:, r0:r1, c0:c1, :]
    return center.mean(axis=(1, 2))

# ----------------------------------------------------------------------
# Enhancement operators
# ----------------------------------------------------------------------
def _apply_correction(img_array, ccm, offset):
    """
    Applies the inverse 3x3 CCM transform and subtracts the channel offset
    vector, in a vectorized way, to invert cross-channel color leakage.
    """
    img_f = img_array.astype(np.float32)

    # Backward-compatibility wrapper for legacy 1D parameter arrays
    if ccm.ndim == 1:
        ccm = np.diag(ccm)

    try:
        inv_ccm = np.linalg.inv(ccm)
    except np.linalg.LinAlgError:
        # Pseudo-inverse safety net for singular matrices
        inv_ccm = np.linalg.pinv(ccm)

    # Step 1: subtract the dark-level / ambient offset vector
    img_centered = img_f - offset

    # Step 2: project back to the ideal, undistorted color space
    corrected = np.dot(img_centered, inv_ccm.T)

    return np.clip(corrected, 0, 255).astype(np.uint8)

def _ghe_enhance(img_array):
    # Global histogram equalization (per-channel fallback)
    out = np.empty_like(img_array)
    for c in range(3):
        out[:, :, c] = cv2.equalizeHist(img_array[:, :, c])
    return out

# ----------------------------------------------------------------------
# Matrix fit & evaluation engine
# ----------------------------------------------------------------------
def _fit_color_correction(ideal, measured, lambda_base=1000.0, exponent=3, use_positive=True):
    """
    Fits a 3x3 CCM and 3x1 offset via dynamically regularized Ridge
    regression. The Ridge penalty scales with the baseline fit quality,
    automatically balancing between a flexible and a stiff correction.
    """
    ccm = np.zeros((3, 3), dtype=np.float32)
    offset = np.zeros(3, dtype=np.float32)

    # 1. Gauge baseline data quality via per-channel Pearson correlation (R^2)
    baseline_r2_vals = []
    for c in range(3):
        std_ideal = np.std(ideal[:, c])
        std_meas = np.std(measured[:, c])
        if std_ideal > 0 and std_meas > 0:
            r = np.corrcoef(ideal[:, c], measured[:, c])[0, 1]
            baseline_r2_vals.append(r**2)
        else:
            baseline_r2_vals.append(0.0)

    global_baseline_r2 = np.mean(baseline_r2_vals) if baseline_r2_vals else 0.0

    # 2. Compute the dynamic Ridge penalty (parametric exponent, default 3)
    dynamic_alpha = lambda_base * (1.0 - global_baseline_r2)**exponent

    # 3. Fit the regularized multivariate matrix, one Ridge per output channel
    model = Ridge(alpha=dynamic_alpha, fit_intercept=True, positive=use_positive)

    for c in range(3):
        model.fit(ideal, measured[:, c])
        ccm[c, :] = model.coef_
        offset[c] = model.intercept_

    return ccm, offset, dynamic_alpha, global_baseline_r2

def _compute_ccm_r2(ideal, measured_channel, ccm_row, offset_val):
    """Coefficient of determination (R^2) for a multivariate CCM row."""
    y_pred = np.dot(ideal, ccm_row) + offset_val
    y_true = measured_channel
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

def _compute_r2(ideal_vals, measured_vals, gain, offset):
    """Legacy scalar-gain R^2 evaluator, kept for compatibility metrics."""
    y_pred = gain * np.array(ideal_vals) + offset
    y_true = np.array(measured_vals)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

def _fit_channel(ideal_vals, measured_vals):
    """Legacy single-channel (gain, offset) fitter, kept as a safety fallback."""
    x = np.array(ideal_vals, dtype=np.float32)
    y = np.array(measured_vals, dtype=np.float32)
    if np.ptp(x) > 10:
        A = np.column_stack([x, np.ones_like(x)])
        try:
            result, _ = nnls(A, y)
            gain, offset = float(result[0]), float(result[1])
            if gain >= 0.1:
                return gain, offset
        except Exception:
            pass
    return 1.0, float(np.mean(y - x))

# ----------------------------------------------------------------------
# Centroid-to-palette matching (Hungarian assignment)
# ----------------------------------------------------------------------
def match_centroids_to_palette(centroids):
    palette_arr = PALETTE_ARR
    c_min = np.min(centroids, axis=0)
    c_max = np.max(centroids, axis=0)
    diff = c_max - c_min
    diff[diff < 10] = 10

    gain = 255.0 / diff
    offset = -c_min * gain

    matching_space_centroids = (centroids * gain) + offset
    matching_space_centroids = np.clip(matching_space_centroids, 0, 255)

    cost_matrix = cdist(matching_space_centroids, palette_arr, metric='euclidean')
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    pairs = []
    for i in range(len(row_ind)):
        c_idx = row_ind[i]
        p_idx = col_ind[i]
        pairs.append((palette_arr[p_idx], centroids[c_idx]))
    return pairs

# ----------------------------------------------------------------------
# Blind estimation - fixed k (main tile_stack entry point)
# ----------------------------------------------------------------------
def estimate_shifts_blind(tile_stack, min_r2_threshold=_MIN_R2, use_positive=True,
                          lambda_base=1000.0, exponent=3):
    tile_colors = center_crop_tile_colors(tile_stack)  # Shape: (36, 3)

    # 1. Convert tile colors to LAB strictly for clustering
    tc_uint8 = np.clip(tile_colors, 0, 255).astype(np.uint8).reshape(36, 1, 3)
    lab_colors = cv2.cvtColor(tc_uint8, cv2.COLOR_RGB2LAB).reshape(36, 3).astype(np.float32)

    # 2. Cluster in perceptual LAB space
    model = AgglomerativeClustering(n_clusters=_MAX_K, linkage='ward')
    labels = model.fit_predict(lab_colors)

    # 3. Compute centroids in RGB space for regression
    centroids = np.array([tile_colors[labels == i].mean(axis=0) for i in range(_MAX_K)])

    debug = {'method': 'ward_lab_clustered'}

    # 3a. Cluster diagnostics: sizes and intra-cluster LAB variance.
    #     cluster_sizes: tiles per color cluster -- small clusters mean noisy centroids.
    #     intra_lab_var: mean within-cluster LAB spread -- high values indicate
    #                    noise-dominated tiles that a linear CCM cannot correct.
    _cluster_sizes = [int((labels == i).sum()) for i in range(_MAX_K)]
    _intra_vars = []
    for _ci in range(_MAX_K):
        _mask = labels == _ci
        if _mask.sum() > 1:
            _intra_vars.append(float(lab_colors[_mask].var(axis=0).mean()))
    debug['cluster_sizes']   = _cluster_sizes
    debug['intra_lab_var']   = round(float(np.mean(_intra_vars)), 4) if _intra_vars else np.nan

    # 4. Centroid-to-palette matching via Hungarian algorithm on mean-centered
    #    Euclidean distances in RGB space (optimal bipartite assignment).
    c_mean    = centroids.mean(axis=0)
    p_mean    = PALETTE_ARR.mean(axis=0)
    c_centred = centroids   - c_mean        # remove DC offset before matching
    p_centred = PALETTE_ARR - p_mean

    cost_mat  = np.linalg.norm(c_centred[:, None, :] - p_centred[None, :, :],
                                axis=2)                           # (k, k)
    row_ind, col_ind = linear_sum_assignment(cost_mat)            # optimal assignment
    pairs = [(PALETTE_ARR[col_ind[i]], centroids[row_ind[i]])
             for i in range(len(row_ind))]

    # Match diagnostics: per-pair distance in mean-centered RGB space.
    #   match_distances: CIE76-style Euclidean distance per matched pair
    #   High distance on a specific palette entry flags an ambiguous match.
    _pair_distances = [float(cost_mat[row_ind[i], col_ind[i]]) for i in range(len(row_ind))]
    _pair_names     = [PALETTE_KEYS[col_ind[i]] for i in range(len(row_ind))]
    debug['match_distances']    = _pair_distances    # RGB Euclidean, mean-centered
    debug['match_palette_order'] = _pair_names       # which palette color each centroid matched
    debug['n_matched']           = len(pairs)

    if len(pairs) < _MIN_K:
        return np.eye(3), np.zeros(3), True, debug

    ideal = np.array([p[0] for p in pairs])
    measured = np.array([p[1] for p in pairs])

    # 4b. Color-difference quality of the matching (CIE76 and CIEDE2000)
    _ideal_lab    = _rgb_to_lab_std(ideal)    # (k, 3)
    _measured_lab = _rgb_to_lab_std(measured) # (k, 3)
    _de76   = np.sqrt(np.sum((_ideal_lab - _measured_lab)**2, axis=1))
    _de2000 = _delta_e_2000(_ideal_lab, _measured_lab)
    debug['deltae76_matched']   = round(float(_de76.mean()),   4)
    debug['deltae2000_matched'] = round(float(_de2000.mean()), 4)

    # 4c. Fit the 3x3 CCM via dynamically regularized Ridge regression
    ccm, offset, dyn_alpha, base_r2 = _fit_color_correction(
        ideal, measured, lambda_base=lambda_base, exponent=exponent, use_positive=use_positive
    )
    use_fallback = False

    # CCM stability diagnostics
    #   ccm_cond: condition number of the fitted CCM
    #     < 10   -> stable inversion (near-diagonal, well-conditioned)
    #     10-50  -> moderate cross-channel terms, inversion still reliable
    #     > 100  -> ill-conditioned; inversion amplifies noise
    #   ccm_offdiag_ratio: sum(|off-diag|) / sum(|diag|)
    #     < 0.10 -> correction is effectively per-channel (diagonal dominates)
    #     > 0.30 -> significant cross-channel leakage
    _diag_sum    = float(np.abs(np.diag(ccm)).sum())
    _offdiag_sum = float(np.abs(ccm - np.diag(np.diag(ccm))).sum())
    debug['ccm_cond']          = round(float(np.linalg.cond(ccm)), 3)
    debug['ccm_offdiag_ratio'] = round(_offdiag_sum / _diag_sum, 4) if _diag_sum > 0 else np.nan

    for c in range(3):
        r2 = _compute_ccm_r2(ideal, measured[:, c], ccm[c, :], offset[c])
        debug[f'r2_channel_{c}'] = round(r2, 4)

        # Per-channel reconstruction RMSE (residual unexplained by the linear model)
        _pred_c   = ideal @ ccm[c, :] + offset[c]
        _rmse_c   = float(np.sqrt(np.mean((measured[:, c] - _pred_c) ** 2)))
        debug[f'rmse_channel_{c}'] = round(_rmse_c, 3)

        if r2 < min_r2_threshold or np.isnan(r2):
            use_fallback = True
            debug['fallback_trigger'] = f"ch{c}_r2_{r2:.4f} < {min_r2_threshold}"
            break

    if not use_fallback:
        debug.update({
            'alpha_R': ccm[0, 0], 'alpha_G': ccm[1, 1], 'alpha_B': ccm[2, 2],
            'beta_R': offset[0], 'beta_G': offset[1], 'beta_B': offset[2],
            'ccm_matrix': ccm.tolist(),
            'dynamic_alpha': round(dyn_alpha, 2),
            'baseline_r2': round(base_r2, 4)
        })

    debug['ideal_ch0'] = ideal[:, 0]
    debug['ideal_ch1'] = ideal[:, 1]
    debug['ideal_ch2'] = ideal[:, 2]
    debug['measured_ch0'] = measured[:, 0]
    debug['measured_ch1'] = measured[:, 1]
    debug['measured_ch2'] = measured[:, 2]

    return ccm, offset, use_fallback, debug

def estimate_shifts_blind_rgb(tile_stack, min_r2_threshold=_MIN_R2):
    tile_colors = center_crop_tile_colors(tile_stack)

    model = AgglomerativeClustering(n_clusters=_MAX_K, linkage='ward')
    labels = model.fit_predict(tile_colors)
    centroids = np.array([tile_colors[labels == i].mean(axis=0) for i in range(_MAX_K)])

    debug = {'method': 'ward_pure'}

    pairs = match_centroids_to_palette(centroids)

    if len(pairs) < _MIN_K:
        return np.eye(3), np.zeros(3), True, debug

    ideal = np.array([p[0] for p in pairs])
    measured = np.array([p[1] for p in pairs])

    ccm, offset, _, _ = _fit_color_correction(ideal, measured)
    use_fallback = False

    for c in range(3):
        r2 = _compute_ccm_r2(ideal, measured[:, c], ccm[c, :], offset[c])
        debug[f'r2_channel_{c}'] = round(r2, 4)

        if r2 < min_r2_threshold or np.isnan(r2):
            use_fallback = True
            debug['fallback_trigger'] = f"ch{c}_r2_{r2:.4f} < {min_r2_threshold}"
            break

    if not use_fallback:
        debug.update({
            'alpha_R': ccm[0, 0], 'alpha_G': ccm[1, 1], 'alpha_B': ccm[2, 2],
            'beta_R': offset[0], 'beta_G': offset[1], 'beta_B': offset[2],
            'ccm_matrix': ccm.tolist()
        })

    debug['ideal_ch0'] = ideal[:, 0]
    debug['ideal_ch1'] = ideal[:, 1]
    debug['ideal_ch2'] = ideal[:, 2]
    debug['measured_ch0'] = measured[:, 0]
    debug['measured_ch1'] = measured[:, 1]
    debug['measured_ch2'] = measured[:, 2]

    return ccm, offset, use_fallback, debug

# ----------------------------------------------------------------------
# Calibrated estimation
# ----------------------------------------------------------------------
def estimate_shifts_calibrated(tile_stack, ref_tiles):
    N = tile_stack.shape[0]
    measured = []
    ideal = []
    for idx, col_name in ref_tiles.items():
        if 0 <= idx < N and col_name in PALETTE_8:
            tile = tile_stack[idx].astype(np.float32).mean(axis=(0, 1))
            measured.append(tile)
            ideal.append(PALETTE_8[col_name])

    if len(measured) < 2:
        debug = {
            'r2_channel_0': 0.0, 'r2_channel_1': 0.0, 'r2_channel_2': 0.0,
            'alpha_R': 1.0, 'alpha_G': 1.0, 'alpha_B': 1.0,
            'beta_R': 0.0, 'beta_G': 0.0, 'beta_B': 0.0
        }
        return np.eye(3), np.zeros(3), 0, debug

    measured = np.array(measured)
    ideal = np.array(ideal)

    ccm, offset, _, _ = _fit_color_correction(ideal, measured)  # (ccm, offset, dynamic_alpha, baseline_r2)
    debug = {}

    for c in range(3):
        debug[f'ideal_ch{c}'] = ideal[:, c]
        debug[f'measured_ch{c}'] = measured[:, c]

        r2 = _compute_ccm_r2(ideal, measured[:, c], ccm[c, :], offset[c])
        debug[f'r2_channel_{c}'] = round(r2, 4)

    debug.update({
        'alpha_R': ccm[0, 0], 'alpha_G': ccm[1, 1], 'alpha_B': ccm[2, 2],
        'beta_R': offset[0], 'beta_G': offset[1], 'beta_B': offset[2],
        'ccm_matrix': ccm.tolist()
    })
    return ccm, offset, len(measured), debug

# ----------------------------------------------------------------------
# Report builder
# ----------------------------------------------------------------------
def build_shift_report(ccm, offset, mode, n_refs=None,
                       correction_applied=True, extra_info=None):
    if ccm.ndim == 1:
        ccm = np.diag(ccm)

    o = offset if offset is not None else np.zeros(3)
    report = {
        'mode': mode,
        'n_refs': n_refs,
        'correction_applied': correction_applied,
        'channels': {}
    }
    for i, ch in enumerate('RGB'):
        report['channels'][ch] = {
            'gain': round(float(ccm[i, i]), 4),  # diagonal gain term
            'offset': round(float(o[i]), 2),
        }
    if extra_info:
        report['extra'] = extra_info
    return report

# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------
def enhance_tile_stack(tile_stack, ref_tiles=None, use_positive=True,
                       lambda_base=1000.0, exponent=3):
    N, H, W, _ = tile_stack.shape
    grid_cols = int(round(N ** 0.5))
    grid_rows = N // grid_cols

    if ref_tiles is not None:
        ccm, offset, n_refs, debug = estimate_shifts_calibrated(tile_stack, ref_tiles)
        report = build_shift_report(ccm, offset, mode='calibrated', n_refs=n_refs, correction_applied=True)
        corrected_stack = np.array([_apply_correction(t, ccm, offset) for t in tile_stack])
        full_img = stack_to_image(corrected_stack, grid_rows=grid_rows, grid_cols=grid_cols)
        return image_to_stack(full_img, N, H, W, grid_cols), report, {'path': 'calibrated', 'debug': debug}
    else:
        ccm, offset, use_fallback, debug = estimate_shifts_blind(
            tile_stack, use_positive=use_positive, lambda_base=lambda_base, exponent=exponent
        )
        full_img_orig = stack_to_image(tile_stack, grid_rows=grid_rows, grid_cols=grid_cols)

        if not use_fallback:
            corrected_stack = np.array([_apply_correction(t, ccm, offset) for t in tile_stack])
            full_out = stack_to_image(corrected_stack, grid_rows=grid_rows, grid_cols=grid_cols)
            mode = 'blind'
        else:
            full_out = _ghe_enhance(full_img_orig)
            mode = 'blind_ghe_fallback'

        corrected_stack = image_to_stack(full_out, N, H, W, grid_cols)
        report = build_shift_report(ccm, offset, mode=mode, correction_applied=not use_fallback, extra_info=debug)
        return corrected_stack, report, {'path': mode, 'debug': debug}

def enhance_image(img_array, tile_stack=None, ref_tiles=None):
    if tile_stack is None:
        H = img_array.shape[0] // 6
        W = img_array.shape[1] // 6
        tile_stack = image_to_stack(img_array, 36, H, W, grid_cols=6)
    corrected_stack, report, debug_meta = enhance_tile_stack(
        tile_stack, ref_tiles=ref_tiles
    )
    N, H, W, _ = tile_stack.shape
    grid_cols = int(round(N ** 0.5))
    grid_rows = N // grid_cols
    return (stack_to_image(corrected_stack, grid_rows=grid_rows, grid_cols=grid_cols),
            report, debug_meta)

# ----------------------------------------------------------------------
# Blind estimation - tile_colors (N,3) input, no tile_stack required
# ----------------------------------------------------------------------
def estimate_shifts_blind_from_colors(tile_colors, min_r2_threshold=_MIN_R2, use_positive=True):
    """
    Variant of estimate_shifts_blind() that takes tile_colors (N,3)
    directly instead of a tile_stack (N,H,W,3).

    USE CASE: some pipelines already reduce each tile to a single mean/
    median color (N,3) upstream, at which point spatial pixel information
    is permanently lost and a tile_stack cannot be reconstructed.
    estimate_shifts_blind()'s first step already reduces the tile_stack to
    (N,3) via center_crop_tile_colors() -- this function simply skips that
    reduction step; every other step (LAB clustering, Hungarian palette
    matching, CCM fit, R^2/diagnostics) is identical to
    estimate_shifts_blind().

    tile_colors : (N, 3) -- N is typically 36, but can be any size (e.g.
                  for pipelines with a different tile grid layout).

    Returns the same format as estimate_shifts_blind():
    (ccm, offset, use_fallback, debug)
    """
    tile_colors = np.asarray(tile_colors, dtype=np.float32)
    n_tiles = tile_colors.shape[0]
    max_k = min(_MAX_K, n_tiles)
    min_k = max(int(max_k * 0.75), 2)

    # 1. Convert tile colors to LAB strictly for clustering
    tc_uint8 = np.clip(tile_colors, 0, 255).astype(np.uint8).reshape(n_tiles, 1, 3)
    lab_colors = cv2.cvtColor(tc_uint8, cv2.COLOR_RGB2LAB).reshape(n_tiles, 3).astype(np.float32)

    # 2. Cluster in perceptual LAB space
    model = AgglomerativeClustering(n_clusters=max_k, linkage='ward')
    labels = model.fit_predict(lab_colors)

    # 3. Compute centroids in RGB space for regression
    centroids = np.array([tile_colors[labels == i].mean(axis=0) for i in range(max_k)])

    debug = {'method': 'ward_lab_clustered_from_colors'}

    # 3a. Cluster diagnostics: sizes and intra-cluster LAB variance
    _cluster_sizes = [int((labels == i).sum()) for i in range(max_k)]
    _intra_vars = []
    for _ci in range(max_k):
        _mask = labels == _ci
        if _mask.sum() > 1:
            _intra_vars.append(float(lab_colors[_mask].var(axis=0).mean()))
    debug['cluster_sizes']   = _cluster_sizes
    debug['intra_lab_var']   = round(float(np.mean(_intra_vars)), 4) if _intra_vars else np.nan

    # 4. Centroid-to-palette matching via Hungarian algorithm on mean-centered
    #    Euclidean distances in RGB space (optimal bipartite assignment).
    c_mean    = centroids.mean(axis=0)
    p_mean    = PALETTE_ARR.mean(axis=0)
    c_centred = centroids   - c_mean
    p_centred = PALETTE_ARR - p_mean

    cost_mat  = np.linalg.norm(c_centred[:, None, :] - p_centred[None, :, :],
                                axis=2)
    row_ind, col_ind = linear_sum_assignment(cost_mat)
    pairs = [(PALETTE_ARR[col_ind[i]], centroids[row_ind[i]])
             for i in range(len(row_ind))]

    _pair_distances = [float(cost_mat[row_ind[i], col_ind[i]]) for i in range(len(row_ind))]
    _pair_names     = [PALETTE_KEYS[col_ind[i]] for i in range(len(row_ind))]
    debug['match_distances']     = _pair_distances
    debug['match_palette_order'] = _pair_names
    debug['n_matched']           = len(pairs)

    if len(pairs) < min_k:
        return np.eye(3), np.zeros(3), True, debug

    ideal = np.array([p[0] for p in pairs])
    measured = np.array([p[1] for p in pairs])

    # 4b. Color-difference quality of the matching (CIE76 and CIEDE2000)
    _ideal_lab    = _rgb_to_lab_std(ideal)
    _measured_lab = _rgb_to_lab_std(measured)
    _de76   = np.sqrt(np.sum((_ideal_lab - _measured_lab)**2, axis=1))
    _de2000 = _delta_e_2000(_ideal_lab, _measured_lab)
    debug['deltae76_matched']   = round(float(_de76.mean()),   4)
    debug['deltae2000_matched'] = round(float(_de2000.mean()), 4)

    # 4c. Fit the 3x3 CCM via dynamically regularized Ridge regression
    ccm, offset, dyn_alpha, base_r2 = _fit_color_correction(ideal, measured, use_positive=use_positive)
    use_fallback = False

    _diag_sum    = float(np.abs(np.diag(ccm)).sum())
    _offdiag_sum = float(np.abs(ccm - np.diag(np.diag(ccm))).sum())
    debug['ccm_cond']          = round(float(np.linalg.cond(ccm)), 3)
    debug['ccm_offdiag_ratio'] = round(_offdiag_sum / _diag_sum, 4) if _diag_sum > 0 else np.nan

    for c in range(3):
        r2 = _compute_ccm_r2(ideal, measured[:, c], ccm[c, :], offset[c])
        debug[f'r2_channel_{c}'] = round(r2, 4)

        _pred_c   = ideal @ ccm[c, :] + offset[c]
        _rmse_c   = float(np.sqrt(np.mean((measured[:, c] - _pred_c) ** 2)))
        debug[f'rmse_channel_{c}'] = round(_rmse_c, 3)

        if r2 < min_r2_threshold or np.isnan(r2):
            use_fallback = True
            debug['fallback_trigger'] = f"ch{c}_r2_{r2:.4f} < {min_r2_threshold}"
            break

    if not use_fallback:
        debug.update({
            'alpha_R': ccm[0, 0], 'alpha_G': ccm[1, 1], 'alpha_B': ccm[2, 2],
            'beta_R': offset[0], 'beta_G': offset[1], 'beta_B': offset[2],
            'ccm_matrix': ccm.tolist(),
            'dynamic_alpha': round(dyn_alpha, 2),
            'baseline_r2': round(base_r2, 4)
        })

    debug['ideal_ch0'] = ideal[:, 0]
    debug['ideal_ch1'] = ideal[:, 1]
    debug['ideal_ch2'] = ideal[:, 2]
    debug['measured_ch0'] = measured[:, 0]
    debug['measured_ch1'] = measured[:, 1]
    debug['measured_ch2'] = measured[:, 2]

    return ccm, offset, use_fallback, debug