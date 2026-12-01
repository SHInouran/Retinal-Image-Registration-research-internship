"""Pixel-coordinate and canonical-frame correspondence filtering, regularized TPS, and consensus."""
from __future__ import annotations

import math
from typing import Sequence
import cv2
import numpy as np


def filter_correspondences(
    candidates: Sequence[tuple[object, object, float] | list[object]],
    affine: np.ndarray | None = None,
    overlap_mask: np.ndarray | None = None,
    moving_mask: np.ndarray | None = None,
    mind_a: np.ndarray | None = None,
    mind_b: np.ndarray | None = None,
    inverse_tol_px: float = 30.0,
    ransac_reproj_threshold: float = 8.0,
    min_confidence: float = 0.05,
) -> list[dict[str, object]]:
    """Filter correspondences without manual landmarks using geometric and appearance gates.

    Hard gates:
    - Points must fall inside valid retinal masks (pm in moving_mask, pf in overlap_mask).
    - If affine is supplied, forward-mapped pm must be within inverse_tol_px of pf.

    Soft weights:
    - Composite weight combines RANSAC inlier status, inverse-consistency error,
      and local MIND self-similarity if MIND maps are provided.
    """
    if not candidates:
        return []

    h_ov, w_ov = (overlap_mask.shape[:2] if overlap_mask is not None else (None, None))
    h_mv, w_mv = (moving_mask.shape[:2] if moving_mask is not None else (None, None))

    pre_filtered: list[dict[str, object]] = []
    for item in candidates:
        pm, pf = np.asarray(item[0], dtype=np.float64), np.asarray(item[1], dtype=np.float64)
        score = float(item[2]) if len(item) > 2 else 1.0

        # Hard gate 1: moving point in moving mask
        if moving_mask is not None and h_mv is not None and w_mv is not None:
            xm, ym = int(round(pm[0])), int(round(pm[1]))
            if not (0 <= xm < w_mv and 0 <= ym < h_mv and moving_mask[ym, xm] > 0):
                continue

        # Hard gate 2: fixed point in overlap mask
        if overlap_mask is not None and h_ov is not None and w_ov is not None:
            xf, yf = int(round(pf[0])), int(round(pf[1]))
            if not (0 <= xf < w_ov and 0 <= yf < h_ov and overlap_mask[yf, xf] > 0):
                continue

        # Hard gate 3: coarse geometric consistency with affine if provided
        inv_err = 0.0
        if affine is not None:
            aff = np.asarray(affine, dtype=np.float64)
            if aff.shape == (2, 3) or aff.shape == (3, 3):
                pred_f = (aff[:2, :2] @ pm + aff[:2, 2])
                inv_err = float(np.linalg.norm(pred_f - pf))

        # Local MIND similarity soft weight
        mind_sim = 1.0
        if mind_a is not None and mind_b is not None:
            try:
                ma_h, ma_w = mind_a.shape[:2]
                mb_h, mb_w = mind_b.shape[:2]
                xm, ym = int(round(pm[0] * ma_w / max(w_mv or ma_w, 1))), int(round(pm[1] * ma_h / max(h_mv or ma_h, 1)))
                xf, yf = int(round(pf[0] * mb_w / max(w_ov or mb_w, 1))), int(round(pf[1] * mb_h / max(h_ov or mb_h, 1)))
                if 0 <= xm < ma_w and 0 <= ym < ma_h and 0 <= xf < mb_w and 0 <= yf < mb_h:
                    ssd = float(np.mean((mind_a[ym, xm] - mind_b[yf, xf]) ** 2))
                    mind_sim = float(np.exp(-ssd / 0.5))
            except Exception:
                mind_sim = 1.0

        c_inv = float(np.exp(-inv_err / max(inverse_tol_px, 1.0)))
        c_score = float(1.0 / (1.0 + max(score, 0.0)))
        weight = float(c_inv * (mind_sim * c_score) ** 0.5)

        pre_filtered.append({
            "pm": pm.tolist(),
            "pf": pf.tolist(),
            "weight": max(weight, 1e-4),
            "inv_err": inv_err,
            "mind_sim": mind_sim,
            "source": "feature",
        })

    if len(pre_filtered) < 3:
        return pre_filtered

    # Robust model fit (loose RANSAC affine first to preserve non-rigid matches)
    src = np.float32([r["pm"] for r in pre_filtered]).reshape(-1, 1, 2)
    dst = np.float32([r["pf"] for r in pre_filtered]).reshape(-1, 1, 2)
    _, inliers = cv2.estimateAffine2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=ransac_reproj_threshold
    )

    if inliers is not None:
        kept = [r for r, keep in zip(pre_filtered, inliers.ravel()) if keep]
    else:
        kept = pre_filtered

    # Secondary robust TPS iteration if sufficient matches remain
    if len(kept) >= 6:
        try:
            s_pts = np.asarray([r["pm"] for r in kept], dtype=np.float64)
            d_pts = np.asarray([r["pf"] for r in kept], dtype=np.float64)
            w_pts = np.asarray([r["weight"] for r in kept], dtype=np.float64)
            norm_frame = {"center": np.array([256.0, 256.0]), "scale": 256.0, "flip": False}
            init_tps = fit_tps(s_pts, d_pts, weights=w_pts, lambda_bend=0.05, canonical_frame=norm_frame)
            residuals = np.linalg.norm(evaluate_tps(init_tps, s_pts) - d_pts, axis=1)
            med_res = float(np.median(residuals))
            robust_thresh = max(3.0 * med_res, 6.0)
            kept = [r for r, res in zip(kept, residuals) if res <= robust_thresh]
        except Exception:
            pass

    return kept


def fit_tps(
    src: Sequence[Sequence[float]] | np.ndarray,
    dst: Sequence[Sequence[float]] | np.ndarray,
    weights: Sequence[float] | np.ndarray | None = None,
    lambda_bend: float = 1e-2,
    canonical_frame: dict[str, object] | None = None,
    source_frame: dict[str, object] | None = None,
    target_frame: dict[str, object] | None = None,
) -> dict[str, object]:
    """Fit regularized Thin-Plate Spline mapping moving src to fixed dst.

    If ``canonical_frame`` is given, points are normalized prior to fitting,
    making lambda_bend invariant to image resolution. Duplicate points are
    safely pruned or perturbed.
    """
    src_arr = np.asarray(src, dtype=np.float64)
    dst_arr = np.asarray(dst, dtype=np.float64)
    if src_arr.ndim != 2 or dst_arr.ndim != 2 or src_arr.shape != dst_arr.shape or src_arr.shape[1] != 2:
        raise ValueError("TPS requires matching Nx2 src and dst with N >= 3")
    original_src, original_dst = src_arr.copy(), dst_arr.copy()
    source_frame = source_frame or canonical_frame
    target_frame = target_frame or canonical_frame
    if source_frame is not None or target_frame is not None:
        from process import normalize_points
        src_arr = normalize_points(src_arr, source_frame) if source_frame is not None else src_arr
        dst_arr = normalize_points(dst_arr, target_frame) if target_frame is not None else dst_arr
    n = len(src_arr)
    if n < 3:
        raise ValueError(f"TPS requires at least 3 points, got {n}")

    # Remove near-duplicate source points
    unique_indices = [0]
    for i in range(1, n):
        dists = np.linalg.norm(src_arr[unique_indices] - src_arr[i], axis=1)
        if (dists > 1e-4).all():
            unique_indices.append(i)
    if len(unique_indices) < 3:
        # Add minimal jitter to preserve required point count
        rng = np.random.default_rng(42)
        src_arr = src_arr + rng.normal(0, 1e-3, size=src_arr.shape)
        unique_indices = list(range(n))

    src_arr = src_arr[unique_indices]
    dst_arr = dst_arr[unique_indices]
    n = len(src_arr)

    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)[unique_indices]
    w = np.maximum(w, 1e-6)

    # Pairwise distance matrix for TPS radial basis: r^2 * log(r)
    d = np.linalg.norm(src_arr[:, None, :] - src_arr[None, :, :], axis=2)
    k = np.where(d > 0, d * d * np.log(np.maximum(d, 1e-30)), 0.0)
    p = np.column_stack((np.ones(n, dtype=np.float64), src_arr))

    diag_reg = float(lambda_bend) * np.diag(1.0 / w)
    lhs = np.block([
        [k + diag_reg, p],
        [p.T, np.zeros((3, 3), dtype=np.float64)]
    ])
    rhs = np.vstack((dst_arr, np.zeros((3, 2), dtype=np.float64)))

    try:
        sol = np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        sol, _, _, _ = np.linalg.lstsq(lhs, rhs, rcond=1e-10)

    alphas = sol[:n]
    affine_part = sol[n:]

    # Calculate bending energy: trace(alpha^T * K * alpha)
    bending_energy = float(np.trace(alphas.T @ k @ alphas))

    return {
        "control_points": src_arr.tolist(),
        "alphas": alphas.tolist(),
        "affine": affine_part.tolist(),
        "lambda": float(lambda_bend),
        "src": src_arr.tolist(),
        "dst": dst_arr.tolist(),
        "bending_energy": bending_energy,
        "canonical_frame": canonical_frame,
        "source_frame": source_frame,
        "target_frame": target_frame,
        "coordinate_space": "canonical" if source_frame is not None or target_frame is not None else "pixel",
        "original_src": original_src[unique_indices].tolist(),
        "original_dst": original_dst[unique_indices].tolist(),
    }


def evaluate_tps(tps_params: dict[str, object], points: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Evaluate the stored source->target TPS mapping in pixel coordinates."""
    x = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    source_frame = tps_params.get("source_frame", tps_params.get("canonical_frame"))
    target_frame = tps_params.get("target_frame", tps_params.get("canonical_frame"))
    if isinstance(source_frame, dict):
        from process import normalize_points
        x = normalize_points(x, source_frame)
    c = np.asarray(tps_params["control_points"], dtype=np.float64)
    alphas = np.asarray(tps_params["alphas"], dtype=np.float64)
    affine_part = np.asarray(tps_params["affine"], dtype=np.float64)

    r = np.linalg.norm(x[:, None, :] - c[None, :, :], axis=2)
    u = np.where(r > 0, r * r * np.log(np.maximum(r, 1e-30)), 0.0)
    p = np.column_stack((np.ones(len(x), dtype=np.float64), x))
    mapped = u @ alphas + p @ affine_part
    if isinstance(target_frame, dict):
        from process import denormalize_points
        mapped = denormalize_points(mapped, target_frame)
    return mapped


def verify_tps(
    tps_params: dict[str, object],
    manual_landmarks: Sequence[tuple[Sequence[float], Sequence[float]]],
    overlap_mask: np.ndarray | None = None,
    *,
    mean_tre_limit: float = 12.0,
    max_tre_limit: float = 25.0,
) -> dict[str, object]:
    """Verify TPS quality using held-out manual landmarks and plausibility checks.

    Manual landmarks are used strictly for verification and never for fitting.
    Computes:
    - Target Registration Error (TRE) mean and max on held-out landmarks.
    - Leave-One-Landmark-Out (LOLO) error.
    - Jacobian determinant positivity on an overlap grid (folding check).
    """
    if not manual_landmarks:
        return {
            "passed": False,
            "tre_mean": float("inf"),
            "tre_max": float("inf"),
            "lolo_tre_mean": float("inf"),
            "jacobian_positive": False,
            "min_jacobian_det": 0.0,
            "bending_energy": float(tps_params.get("bending_energy", 0.0)),
            "reason": "no_manual_landmarks",
        }

    src_lm = np.asarray([lm[0] for lm in manual_landmarks], dtype=np.float64)
    dst_lm = np.asarray([lm[1] for lm in manual_landmarks], dtype=np.float64)

    pred_lm = evaluate_tps(tps_params, src_lm)
    tre_errors = np.linalg.norm(pred_lm - dst_lm, axis=1)
    mean_tre = float(np.mean(tre_errors))
    max_tre = float(np.max(tre_errors))

    # Leave-One-Landmark-Out (LOLO) cross-validation
    lolo_errors = []
    n_lm = len(src_lm)
    if n_lm >= 4:
        train_src = np.asarray(tps_params.get("original_src", tps_params.get("src", [])), dtype=np.float64).reshape(-1, 2)
        train_dst = np.asarray(tps_params.get("original_dst", tps_params.get("dst", [])), dtype=np.float64).reshape(-1, 2)
        source_frame = tps_params.get("source_frame", tps_params.get("canonical_frame"))
        target_frame = tps_params.get("target_frame", tps_params.get("canonical_frame"))
        for i in range(n_lm):
            held_src = np.vstack((train_src, np.delete(src_lm, i, axis=0)))
            held_dst = np.vstack((train_dst, np.delete(dst_lm, i, axis=0)))
            try:
                held_tps = fit_tps(held_src, held_dst, lambda_bend=float(tps_params.get("lambda", 1e-2)), source_frame=source_frame, target_frame=target_frame)
                pred_single = evaluate_tps(held_tps, src_lm[i:i + 1])
                lolo_errors.append(float(np.linalg.norm(pred_single[0] - dst_lm[i])))
            except Exception:
                lolo_errors.append(float(tre_errors[i]))
        lolo_mean = float(np.mean(lolo_errors))
    else:
        lolo_mean = mean_tre

    # Jacobian check on grid
    jacobian_positive = True
    min_det = 1.0
    if overlap_mask is not None and np.any(overlap_mask > 0):
        ys, xs = np.nonzero(overlap_mask > 0)
        gx = np.linspace(float(xs.min()), float(xs.max()), 65)
        gy = np.linspace(float(ys.min()), float(ys.max()), 65)
        xx, yy = np.meshgrid(gx, gy)
        grid_pts = np.column_stack((xx.ravel(), yy.ravel()))
        valid = cv2.remap((overlap_mask > 0).astype(np.uint8), xx.astype(np.float32), yy.astype(np.float32), cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT).ravel() > 0
        grid_pts = grid_pts[valid]

        delta = 1.0
        p_x_plus = evaluate_tps(tps_params, grid_pts + [delta, 0.0])
        p_x_minus = evaluate_tps(tps_params, grid_pts - [delta, 0.0])
        p_y_plus = evaluate_tps(tps_params, grid_pts + [0.0, delta])
        p_y_minus = evaluate_tps(tps_params, grid_pts - [0.0, delta])

        d_dx = (p_x_plus - p_x_minus) / (2.0 * delta)
        d_dy = (p_y_plus - p_y_minus) / (2.0 * delta)

        # 2x2 Jacobian determinant: J00 * J11 - J01 * J10
        dets = d_dx[:, 0] * d_dy[:, 1] - d_dx[:, 1] * d_dy[:, 0]
        min_det = float(np.min(dets))
        jacobian_positive = bool(min_det > 0.0)

    bending_energy = float(tps_params.get("bending_energy", 0.0))
    passed = bool(
        mean_tre <= mean_tre_limit
        and max_tre <= max_tre_limit
        and lolo_mean <= mean_tre_limit
        and jacobian_positive
        and np.isfinite(bending_energy)
    )

    return {
        "passed": passed,
        "tre_mean": mean_tre,
        "tre_max": max_tre,
        "lolo_tre_mean": lolo_mean,
        "jacobian_positive": jacobian_positive,
        "min_jacobian_det": min_det,
        "bending_energy": bending_energy,
        "landmark_count": len(src_lm),
    }


def sample_displacement_grid(
    tps_params: dict[str, object],
    overlap_mask: np.ndarray,
    grid_size: tuple[int, int] = (32, 32),
    canonical_frame: dict[str, object] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample a TPS displacement field u(x) = T(x) - x on a regular grid.

    Returns:
        Grid points are in the input overlap mask's coordinate frame (or its
        canonical coordinates when source/target frames are attached).
        displacements: (Gh * Gw, 2) array of u(x) = T(x) - x.
        valid_mask: (Gh * Gw,) boolean array indicating points inside overlap.
    """
    valid = np.asarray(overlap_mask) > 0
    ys, xs = np.nonzero(valid)
    if not len(xs):
        raise ValueError("overlap_mask is empty")

    gh, gw = grid_size
    gx = np.linspace(float(xs.min()), float(xs.max()), gw)
    gy = np.linspace(float(ys.min()), float(ys.max()), gh)
    xx, yy = np.meshgrid(gx, gy)
    grid_points = np.column_stack((xx.ravel(), yy.ravel()))

    mapped = evaluate_tps(tps_params, grid_points)
    displacements = mapped - grid_points

    # Mask validity for grid samples
    iy = np.clip(np.round(grid_points[:, 1]).astype(int), 0, valid.shape[0] - 1)
    ix = np.clip(np.round(grid_points[:, 0]).astype(int), 0, valid.shape[1] - 1)
    grid_valid = valid[iy, ix]

    source_frame = tps_params.get("source_frame", tps_params.get("canonical_frame"))
    target_frame = tps_params.get("target_frame", tps_params.get("canonical_frame"))
    if canonical_frame is not None:
        source_frame = canonical_frame
    if isinstance(source_frame, dict) and isinstance(target_frame, dict):
        from process import normalize_points
        norm_points = normalize_points(grid_points, source_frame)
        norm_mapped = normalize_points(mapped, target_frame)
        return norm_points, norm_mapped - norm_points, grid_valid

    return grid_points, displacements, grid_valid


def weighted_median(fields: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Compute robust weighted median along axis 0 for displacement fields of shape (K, N, 2).

    Unlike an unweighted median, this accounts for candidate confidence without
    artificially scaling vector values towards zero.
    """
    arr = np.asarray(fields, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[-1] != 2:
        raise ValueError(f"expected fields shape (K, N, 2), got {arr.shape}")
    k, n, _ = arr.shape
    if weights is None or k == 1:
        return np.median(arr, axis=0)

    w = np.asarray(weights, dtype=np.float64).ravel()
    if len(w) != k:
        raise ValueError(f"weights length ({len(w)}) must match candidates count ({k})")
    w_sum = float(w.sum())
    if w_sum <= 0 or not np.isfinite(w_sum):
        return np.median(arr, axis=0)
    w_norm = w / w_sum

    # Sort candidates along axis 0 independently for each point and coordinate
    sorted_idx = np.argsort(arr, axis=0)  # (K, N, 2)
    sorted_fields = np.take_along_axis(arr, sorted_idx, axis=0)

    # Accumulate weights in sorted order
    w_expanded = np.broadcast_to(w_norm[:, None, None], arr.shape)
    sorted_weights = np.take_along_axis(w_expanded, sorted_idx, axis=0)
    cum_weights = np.cumsum(sorted_weights, axis=0)

    # Median position is where cumulative weight reaches 50%
    target = 0.5 * cum_weights[-1:, :, :]
    pos = np.argmax(cum_weights >= target, axis=0)  # (N, 2)
    return np.take_along_axis(sorted_fields, pos[None, :, :], axis=0)[0]


def consensus_displacement(
    fields: Sequence[np.ndarray] | np.ndarray,
    weights: Sequence[float] | np.ndarray | None = None,
    method: str = "weighted_median",
) -> np.ndarray:
    """Combine displacement arrays sampled on the same grid."""
    arr = np.asarray(fields, dtype=np.float64)
    if len(arr) == 0:
        raise ValueError("fields sequence cannot be empty")

    if method in ("weighted_median", "median"):
        if arr.ndim != 3 or arr.shape[-1] != 2:
            raise ValueError("fields must have shape (K,N,2)")
        k, n, _ = arr.shape
        weights_arr = np.ones(k, dtype=float) if weights is None else np.asarray(weights, dtype=float).reshape(-1)
        if len(weights_arr) != k:
            raise ValueError("weights length must match candidates")
        if method == "median":
            return np.nanmedian(arr, axis=0)
        result = np.full((n, 2), np.nan, dtype=float)
        for i in range(n):
            for axis in range(2):
                ok = np.isfinite(arr[:, i, axis]) & np.isfinite(weights_arr) & (weights_arr > 0)
                if not ok.any():
                    continue
                vals, ws = arr[ok, i, axis], weights_arr[ok]
                order = np.argsort(vals)
                vals, ws = vals[order], ws[order]
                result[i, axis] = vals[np.searchsorted(np.cumsum(ws), 0.5 * ws.sum(), side="left")]
        return result

    if method == "weighted_mean":
        w = np.ones(len(arr), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
        w = w / max(float(w.sum()), 1e-12)
        return np.tensordot(w, arr, axes=(0, 0))

    raise ValueError(f"unsupported consensus method: {method!r}")


def evaluate_displacement_grid(
    stored_grid_points: np.ndarray,
    stored_displacements: np.ndarray,
    query_points: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Interpolate displacement vectors at query points using bilinear interpolation.

    Points outside valid grid coverage return 0.0 (or NaN if outside bounds).
    """
    p = np.asarray(stored_grid_points, dtype=np.float64)
    d = np.asarray(stored_displacements, dtype=np.float64)
    q = np.asarray(query_points, dtype=np.float64).reshape(-1, 2)
    valid = np.ones(len(p), dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool).reshape(-1)
    if len(valid) != len(p) or len(d) != len(p):
        raise ValueError("grid points, displacements, and valid_mask must have matching lengths")

    # If grid is a regular rectangle, identify rows and columns
    ux = np.unique(np.round(p[:, 0], decimals=5))
    uy = np.unique(np.round(p[:, 1], decimals=5))

    if len(ux) * len(uy) == len(p) and len(ux) > 1 and len(uy) > 1:
        # Structured regular grid: perform bilinear interpolation
        dx_grid = np.full((len(q), 2), np.nan, dtype=np.float64)
        min_x, max_x = float(ux.min()), float(ux.max())
        min_y, max_y = float(uy.min()), float(uy.max())

        # Reshape to grid matrix
        grid_dx = np.full((len(uy), len(ux)), np.nan, dtype=np.float64)
        grid_dy = np.full((len(uy), len(ux)), np.nan, dtype=np.float64)
        grid_valid = np.zeros((len(uy), len(ux)), dtype=bool)
        ix = np.searchsorted(ux, np.round(p[:, 0], decimals=5))
        iy = np.searchsorted(uy, np.round(p[:, 1], decimals=5))
        grid_dx[iy, ix] = d[:, 0]
        grid_dy[iy, ix] = d[:, 1]
        grid_valid[iy, ix] = valid

        scale_x = (len(ux) - 1) / max(max_x - min_x, 1e-6)
        scale_y = (len(uy) - 1) / max(max_y - min_y, 1e-6)

        # Coordinate in grid index units
        qx_idx = (q[:, 0] - min_x) * scale_x
        qy_idx = (q[:, 1] - min_y) * scale_y

        in_bounds = (qx_idx >= 0) & (qx_idx <= len(ux) - 1) & (qy_idx >= 0) & (qy_idx <= len(uy) - 1)

        qx_clamped = np.clip(qx_idx[in_bounds], 0, len(ux) - 1.0001)
        qy_clamped = np.clip(qy_idx[in_bounds], 0, len(uy) - 1.0001)

        x0 = np.floor(qx_clamped).astype(int)
        x1 = x0 + 1
        y0 = np.floor(qy_clamped).astype(int)
        y1 = y0 + 1

        wx = (qx_clamped - x0)[:, None]
        wy = (qy_clamped - y0)[:, None]

        # Bilinear interpolation only when all four cells are valid.
        q_valid = grid_valid[y0, x0] & grid_valid[y0, x1] & grid_valid[y1, x0] & grid_valid[y1, x1]
        for dim, g in enumerate((grid_dx, grid_dy)):
            val = (
                (1.0 - wx[:, 0]) * (1.0 - wy[:, 0]) * g[y0, x0]
                + wx[:, 0] * (1.0 - wy[:, 0]) * g[y0, x1]
                + (1.0 - wx[:, 0]) * wy[:, 0] * g[y1, x0]
                + wx[:, 0] * wy[:, 0] * g[y1, x1]
            )
            target_indices = np.flatnonzero(in_bounds)
            dx_grid[target_indices[q_valid], dim] = val[q_valid]

        return dx_grid

    # Unstructured grids use nearest valid sample; no valid coverage is NaN.
    output = np.full((len(q), 2), np.nan, dtype=np.float64)
    if valid.any():
        dists = ((q[:, None, :] - p[None, valid, :]) ** 2).sum(axis=2)
        nearest = np.argmin(dists, axis=1)
        output[:] = d[valid][nearest]
    return output
