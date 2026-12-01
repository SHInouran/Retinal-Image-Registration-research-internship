"""Coordinate and direction conversion for the core RetinaRegNet wrapper.

Input  : 20 coefficients of the core output, mapping FIXED -> MOVING in the
         ORIGINAL pixel frames of the two images (cubic, basis POLY_BASIS).
Output : 20 coefficients mapping MOVING -> FIXED in the square ``img_size``
         frame, i.e. the frame used by the library builder.

Changes versus the previous version
-----------------------------------
* No Newton inversion. Moving points are f(fixed_grid) by construction, so the
  fixed grid points are the exact targets of the moving -> fixed fit.
* The fit is done in normalised coordinates ([-1, 1]); the raw-pixel cubic
  design matrix was badly conditioned (terms up to ~1e8).
* The accuracy gate uses the mean and the 95th percentile of the held-out
  error (not the maximum) and is expressed in img_size pixels.
* A fold check (Jacobian determinant of the forward map) is reported.
* ``return_diagnostics=True`` returns (coefficients, diagnostics) and never
  raises on a quality failure, so a batch build can store the numbers and let
  the library gates decide. Without it the function raises on failure, which
  is what unit tests want.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from math import comb

import cv2
import numpy as np


POLY_BASIS = (
    (3, 0), (2, 1), (1, 2), (0, 3), (2, 0),
    (1, 1), (0, 2), (1, 0), (0, 1), (0, 0),
)
_K0 = POLY_BASIS.index((0, 0))


def _evaluate(coefficients: np.ndarray, points: np.ndarray) -> np.ndarray:
    terms = np.column_stack([points[:, 0] ** x * points[:, 1] ** y for x, y in POLY_BASIS])
    return np.column_stack((terms @ coefficients[:10], terms @ coefficients[10:]))


def _invert(
    coefficients: np.ndarray,
    targets: np.ndarray,
    *,
    iterations: int = 20,
    tolerance: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Newton inversion (kept for other callers; no longer used by the conversion)."""
    estimates = targets.copy()
    for _ in range(iterations):
        residual = _evaluate(coefficients, estimates) - targets
        jac = np.zeros((len(estimates), 2, 2), dtype=np.float64)
        for axis in range(2):
            for (px, py), value in zip(POLY_BASIS, coefficients[axis * 10:(axis + 1) * 10]):
                if px:
                    jac[:, axis, 0] += value * px * estimates[:, 0] ** (px - 1) * estimates[:, 1] ** py
                if py:
                    jac[:, axis, 1] += value * py * estimates[:, 0] ** px * estimates[:, 1] ** (py - 1)
        try:
            step = np.linalg.solve(jac, residual[..., None])[..., 0]
        except np.linalg.LinAlgError:
            step = np.einsum("nij,nj->ni", np.linalg.pinv(jac), residual)
        valid = np.isfinite(step).all(axis=1)
        estimates[valid] -= step[valid]
        if np.max(np.linalg.norm(residual, axis=1), initial=0.0) <= tolerance:
            break
    errors = np.linalg.norm(_evaluate(coefficients, estimates) - targets, axis=1)
    return estimates, errors


def _jacobian_det(coefficients: np.ndarray, points: np.ndarray) -> np.ndarray:
    jac = np.zeros((len(points), 2, 2), dtype=np.float64)
    for axis in range(2):
        for (px, py), value in zip(POLY_BASIS, coefficients[axis * 10:(axis + 1) * 10]):
            if px:
                jac[:, axis, 0] += value * px * points[:, 0] ** (px - 1) * points[:, 1] ** py
            if py:
                jac[:, axis, 1] += value * py * points[:, 0] ** px * points[:, 1] ** (py - 1)
    return np.linalg.det(jac)


def _change_variables(c10: np.ndarray, a: float, bx: float, by: float) -> np.ndarray:
    """Cubic c(xn, yn) with xn = a*x + bx, yn = a*y + by, rewritten as a cubic in (x, y)."""
    index = {power: i for i, power in enumerate(POLY_BASIS)}
    out = np.zeros(10, dtype=np.float64)
    for coef, (i, j) in zip(c10, POLY_BASIS):
        for p in range(i + 1):
            for q in range(j + 1):
                out[index[(p, q)]] += (
                    coef * comb(i, p) * comb(j, q) * a ** (p + q) * bx ** (i - p) * by ** (j - q)
                )
    return out


def core_to_moving_to_fixed(
    coefficients: Sequence[float],
    fixed_path: str,
    moving_path: str,
    img_size: int,
    *,
    mask_loader: Callable[[str], np.ndarray] | None = None,
    mean_tol_px: float = 2.0,
    p95_tol_px: float = 6.0,
    return_diagnostics: bool = False,
    max_refit_error_px: float | None = None,   # legacy argument, ignored
):
    """Convert core fixed->moving cubic output to square moving->fixed.

    Errors in ``diagnostics`` are in ``img_size`` pixels. The tolerances are
    provisional: set them from the distribution over 20-30 real pairs, write
    down why, and freeze them before the library build.
    """
    raw = np.asarray(coefficients, dtype=np.float64).reshape(-1)
    if raw.size != 20 or not np.isfinite(raw).all():
        raise ValueError("Core registration output must contain 20 finite coefficients")
    fixed = cv2.imread(fixed_path, cv2.IMREAD_COLOR)
    moving = cv2.imread(moving_path, cv2.IMREAD_COLOR)
    if fixed is None or moving is None:
        raise FileNotFoundError(f"Could not read image pair: {fixed_path}, {moving_path}")
    fixed_h, fixed_w = fixed.shape[:2]
    moving_h, moving_w = moving.shape[:2]
    sf = np.array([img_size / fixed_w, img_size / fixed_h], dtype=np.float64)
    sm = np.array([img_size / moving_w, img_size / moving_h], dtype=np.float64)

    # Reverse the core API's axis scaling: original-pixel map -> img_size-frame map.
    fixed_to_moving = np.empty_like(raw)
    for axis in range(2):
        for index, (px, py) in enumerate(POLY_BASIS):
            fixed_to_moving[axis * 10 + index] = (
                raw[axis * 10 + index] * sm[axis] / (sf[0] ** px * sf[1] ** py)
            )

    axis_pts = np.linspace(0.0, img_size - 1.0, 41)
    xx, yy = np.meshgrid(axis_pts, axis_pts)
    fixed_grid = np.column_stack((xx.ravel(), yy.ravel()))
    moving_grid = _evaluate(fixed_to_moving, fixed_grid)
    inside = (
        (moving_grid[:, 0] >= 0) & (moving_grid[:, 0] < img_size)
        & (moving_grid[:, 1] >= 0) & (moving_grid[:, 1] < img_size)
    )
    if mask_loader is not None:
        fixed_mask = mask_loader(fixed_path)
        moving_mask = mask_loader(moving_path)
        if fixed_mask.shape != (img_size, img_size) or moving_mask.shape != (img_size, img_size):
            raise ValueError("mask_loader must return masks at the requested square img_size")
        fx = np.clip(np.rint(fixed_grid[:, 0]).astype(int), 0, img_size - 1)
        fy = np.clip(np.rint(fixed_grid[:, 1]).astype(int), 0, img_size - 1)
        mx = np.clip(np.rint(moving_grid[:, 0]).astype(int), 0, img_size - 1)
        my = np.clip(np.rint(moving_grid[:, 1]).astype(int), 0, img_size - 1)
        inside &= (fixed_mask[fy, fx] > 0) & (moving_mask[my, mx] > 0)
    fixed_pts, moving_pts = fixed_grid[inside], moving_grid[inside]
    if len(fixed_pts) < 60:
        raise ValueError("Too few overlapping retinal grid points to convert registration")

    # No inversion: moving_pts = f(fixed_pts) exactly, so fixed_pts are the targets.
    half = (img_size - 1) / 2.0
    mn = (moving_pts - half) / half
    fn = (fixed_pts - half) / half

    def design(p: np.ndarray) -> np.ndarray:
        return np.column_stack([p[:, 0] ** x * p[:, 1] ** y for x, y in POLY_BASIS])

    held = np.arange(len(mn)) % 5 == 0
    d_train = design(mn[~held])
    cx = np.linalg.lstsq(d_train, fn[~held, 0], rcond=None)[0]
    cy = np.linalg.lstsq(d_train, fn[~held, 1], rcond=None)[0]
    d_held = design(mn[held])
    held_err = np.linalg.norm(
        np.column_stack((d_held @ cx, d_held @ cy)) - fn[held], axis=1
    ) * half

    d_all = design(mn)                                   # final fit on every point
    cx = np.linalg.lstsq(d_all, fn[:, 0], rcond=None)[0]
    cy = np.linalg.lstsq(d_all, fn[:, 1], rcond=None)[0]

    def to_pixels(cn: np.ndarray) -> np.ndarray:
        # x_pix = half * (f(xn, yn) + 1),  xn = (x_pix - half) / half
        out = _change_variables(cn, 1.0 / half, -1.0, -1.0) * half
        out[_K0] += half
        return out

    converted = np.concatenate((to_pixels(cx), to_pixels(cy)))

    # Self-check of the coordinate change: pixel-space and normalised evaluation must agree.
    ref = np.column_stack((d_held @ cx, d_held @ cy)) * half + half
    expansion_err = float(np.max(np.abs(_evaluate(converted, moving_pts[held]) - ref)))
    if expansion_err > 1e-3:
        raise AssertionError(f"coordinate-change error {expansion_err:.2e} px")

    diagnostics = {
        "n_points": int(len(fixed_pts)),
        "refit_mean_px": float(held_err.mean()),
        "refit_p95_px": float(np.percentile(held_err, 95)),
        "refit_max_px": float(held_err.max()),
        "min_jacobian_det": float(_jacobian_det(fixed_to_moving, fixed_pts).min()),
        "expansion_err_px": expansion_err,
        "units": f"px in the {img_size}x{img_size} frame",
    }
    diagnostics["ok"] = bool(
        diagnostics["refit_mean_px"] <= mean_tol_px
        and diagnostics["refit_p95_px"] <= p95_tol_px
        and diagnostics["min_jacobian_det"] > 0
    )
    if return_diagnostics:
        return converted, diagnostics
    if not diagnostics["ok"]:
        raise ValueError(f"Conversion rejected: {diagnostics}")
    return converted
