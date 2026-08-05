"""
enhancement.py
==============
Standard + 7 Baseline + acePC (unsupervised)

METHOD_NAMES : 9 methods
  - Standard
  - GHE_PC, GHE_gray, GHE_y, CLAHE, Gamma, UniformHSV, GrayWorld
  - acePC

ARCHITECTURE:
  - Baselines (including Standard): take image_path + gains/offsets,
    internally call _load_rgb() + _apply_channel_shift_gains_offsets_rgb().
    They do not go through the tile-stack cache -- they operate on the
    full-image (H,W,3) representation.
  - acePC (unsupervised): receives an already-prepared tile_stack (read
    from cache, single-read/single-shift architecture applied at the
    worker level).

Every method function returns a 3-tuple:
    (refined, enhanced_pixels, debug_meta)

  refined         : (36, 3) tile-mean colors, after refine_pil() reduces
                    the enhanced image/stack to one color per tile. This
                    is what downstream classification (FCM) consumes.
  enhanced_pixels : the full pixel-level enhanced output, captured just
                    before refine_pil() discards spatial detail --
                    (H, W, 3) for baselines, (36, H, W, 3) for acePC.
                    Used for pixel-level Delta E.
  debug_meta      : None for baselines and Standard; for acePC, the
                    {'path': ..., 'debug': {...}} dict produced by the
                    CCM estimation pipeline.

SHIFT MODEL (identical for both baselines and acePC, for consistency):
  gains, offsets = sample_shift_gains_offsets(rng, shift_pct)  [in worker]
  Baselines : _apply_channel_shift_gains_offsets_rgb(rgb, gains, offsets)
  acePC     : _apply_channel_shift_gains_offsets(tile_stack, gains, offsets)
              [already applied inside _get_tile_stack()]
"""

import numpy as np
import cv2
from PIL import Image

from refine_wrapper import refine_pil, _apply_channel_shift_gains_offsets_rgb

# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------

DEFAULT_PROPOSED = "acePC"

BASELINE_NAMES = [
    "GHE_PC", "GHE_gray", "GHE_y",
    "CLAHE", "Gamma", "UniformHSV", "GrayWorld",
]

PROPOSED_NAMES = ["acePC"]

METHOD_NAMES = (
    ["Standard"]
    + PROPOSED_NAMES
    + BASELINE_NAMES
)
# Total: 1 + 1 + 7 = 9

# ---------------------------------------------------------------------------
# BASELINE RGB->RGB FUNCTIONS
# ---------------------------------------------------------------------------

def _hist_eq_lut_uint8(channel_u8: np.ndarray) -> np.ndarray:
    if channel_u8.dtype != np.uint8:
        raise ValueError("Expected uint8 input.")

    hist = np.bincount(channel_u8.ravel(), minlength=256).astype(np.float64)
    nonzero = np.flatnonzero(hist)

    if nonzero.size <= 1:
        return np.arange(256, dtype=np.uint8)

    cdf = hist.cumsum()
    cdf_min = cdf[nonzero[0]]
    denom = channel_u8.size - cdf_min

    if denom <= 0:
        return np.arange(256, dtype=np.uint8)

    lut = np.round((cdf - cdf_min) * 255.0 / denom)
    lut[cdf < cdf_min] = 0
    return np.clip(lut, 0, 255).astype(np.uint8)


def _ghe_pc_rgb(rgb: np.ndarray) -> np.ndarray:
    channels = cv2.split(rgb)
    return cv2.merge([cv2.equalizeHist(c) for c in channels])


def _ghe_gray_rgb(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lut  = _hist_eq_lut_uint8(gray)
    eq   = lut[gray]
    return cv2.cvtColor(eq, cv2.COLOR_GRAY2RGB)


def _ghe_y_rgb(rgb: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    lut  = _hist_eq_lut_uint8(y)
    y_eq = lut[y]
    return cv2.cvtColor(cv2.merge([y_eq, cr, cb]), cv2.COLOR_YCrCb2RGB)


def _clahe_rgb(rgb: np.ndarray, clip_limit=2.0, tile_size=(8, 8)) -> np.ndarray:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab)
    l, a, b = cv2.split(lab)
    clahe  = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
    merged = cv2.merge([clahe.apply(l), a, b])
    return cv2.cvtColor(cv2.cvtColor(merged, cv2.COLOR_Lab2BGR), cv2.COLOR_BGR2RGB)


def _gamma_rgb(rgb: np.ndarray, gamma=1.5) -> np.ndarray:
    lut = np.array(
        [((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(rgb, lut)


def _uniform_hsv_rgb(rgb: np.ndarray, s_factor=1.5, v_factor=1.4) -> np.ndarray:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * s_factor, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * v_factor, 0, 255)
    return cv2.cvtColor(
        cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR),
        cv2.COLOR_BGR2RGB,
    )


def _gray_world_rgb(rgb: np.ndarray) -> np.ndarray:
    arr = rgb.astype(np.float32)
    mr, mg, mb = arr[:, :, 0].mean(), arr[:, :, 1].mean(), arr[:, :, 2].mean()
    overall = (mr + mg + mb) / 3.0
    if mr > 0: arr[:, :, 0] *= overall / mr
    if mg > 0: arr[:, :, 1] *= overall / mg
    if mb > 0: arr[:, :, 2] *= overall / mb
    return np.clip(arr, 0, 255).astype(np.uint8)


BASELINE_FNS = {
    "GHE_PC":     _ghe_pc_rgb,
    "GHE_gray":   _ghe_gray_rgb,
    "GHE_y":      _ghe_y_rgb,
    "CLAHE":      _clahe_rgb,
    "Gamma":      _gamma_rgb,
    "UniformHSV": _uniform_hsv_rgb,
    "GrayWorld":  _gray_world_rgb,
}

# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def _load_rgb(image_path: str) -> np.ndarray:
    return np.array(Image.open(image_path).convert("RGB"))

# ---------------------------------------------------------------------------
# METHOD FUNCTIONS -- baselines take image_path + gains/offsets
# ---------------------------------------------------------------------------

def method_standard(image_path: str, gains=None, offsets=None):
    rgb = _load_rgb(image_path)
    if gains is not None and offsets is not None:
        rgb = _apply_channel_shift_gains_offsets_rgb(rgb, gains, offsets)
    refined = refine_pil(Image.fromarray(rgb))
    return refined, rgb, None


def _make_baseline_method(baseline_name: str):
    base_fn = BASELINE_FNS[baseline_name]

    def _method(image_path: str, gains=None, offsets=None):
        rgb = _load_rgb(image_path)
        if gains is not None and offsets is not None:
            rgb = _apply_channel_shift_gains_offsets_rgb(rgb, gains, offsets)
        rgb = base_fn(rgb)
        refined = refine_pil(Image.fromarray(rgb))
        return refined, rgb, None

    _method.__name__ = f"method_{baseline_name.lower()}"
    return _method

# ---------------------------------------------------------------------------
# PROPOSED -- acePC (cache-based, receives a pre-built tile_stack)
# ---------------------------------------------------------------------------

def method_acepc(tile_stack: np.ndarray, lambda_base: float = 1000.0, exponent: int = 3):
    from acepc import enhance_tile_stack, stack_to_image

    corrected_stack, _, debug_meta = enhance_tile_stack(
        tile_stack, ref_tiles=None, use_positive=True,
        lambda_base=lambda_base, exponent=exponent)
    full_img = stack_to_image(corrected_stack)
    refined = refine_pil(Image.fromarray(full_img))
    return refined, corrected_stack, debug_meta

# ---------------------------------------------------------------------------
# METHODS -- (name, function) list [single source of truth]
# ---------------------------------------------------------------------------

METHODS: list = [
    ("Standard", method_standard),
    ("acePC",    method_acepc),
]

for _bname in BASELINE_NAMES:
    METHODS.append((_bname, _make_baseline_method(_bname)))

METHODS_DICT: dict = {name: fn for name, fn in METHODS}

PROPOSED_FNS = {
    "acePC": method_acepc,
}