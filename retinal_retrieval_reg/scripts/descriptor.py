"""Named, versioned descriptors for retinal-pair retrieval."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import cv2
import numpy as np


DESCRIPTOR_VERSION = "retinal_pair_signature_v2"
GROUP_DIMS = {
    "affine": 7,
    "mind": 14,
    "position": 6,
    "confidence": 6,
}
GROUP_NAMES = tuple(GROUP_DIMS)
DEFAULT_GROUP_WEIGHTS = {
    "affine": 1.0,
    "mind": 1.0,
    "position": 1.0,
    "confidence": 1.0,
}


def build_image_signature(
    mind: np.ndarray,
    mask: np.ndarray,
    *,
    vessel_feats: np.ndarray | None = None,
    pool: str = "mean",
    grid_shape: tuple[int, int] = (1, 1),
    canonical_frame: dict[str, object] | None = None,
) -> dict:
    """Create per-image retrieval signature from MIND, FOV mask, and canonical layout.

    Supports grid pooling (e.g. 4x4) to preserve spatial layout across devices,
    as well as appending canonical disc and laterality coordinates.
    """
    try:
        from .process import mind_signature
    except ImportError:
        from process import mind_signature

    vector = mind_signature(mind, mask, mode=pool, grid_shape=grid_shape, canonical_frame=canonical_frame)
    if canonical_frame is not None:
        disc_c = np.asarray(canonical_frame.get("center", (0.0, 0.0)), dtype=np.float32)
        fov_c = np.asarray(canonical_frame.get("fov_center", (0.0, 0.0)), dtype=np.float32)
        fov_r = max(float(canonical_frame.get("fov_radius", 1.0)), 1.0)
        norm_disc = (disc_c - fov_c) / fov_r
        if canonical_frame.get("flip", False):
            norm_disc[0] = -norm_disc[0]
        lat = canonical_frame.get("laterality")
        lat_val = 1.0 if lat == "OD" else (-1.0 if lat == "OS" else 0.0)
        canon_feats = np.array([norm_disc[0], norm_disc[1], lat_val], dtype=np.float32)
        vector = np.concatenate((vector, canon_feats))

    if vessel_feats is not None:
        vector = np.concatenate((vector, np.asarray(vessel_feats, dtype=np.float32).ravel()))
    return {"vector": vector.tolist(), "version": DESCRIPTOR_VERSION, "dim": int(vector.size)}


def build_pair_signature(
    signature_m: Mapping[str, object],
    signature_f: Mapping[str, object],
    geometry_features: np.ndarray | Sequence[float] | None = None,
) -> dict[str, object]:
    """Combine moving signature, fixed signature, and relative pair geometry into s_pair.

    s_pair = [s(I_m), s(I_f), g(I_m, I_f)]
    Ensures pair retrieval compares both images and their geometric relationship.
    """
    vm = np.asarray(signature_m["vector"], dtype=np.float32)
    vf = np.asarray(signature_f["vector"], dtype=np.float32)
    parts = [vm, vf]
    if geometry_features is not None:
        g = np.asarray(geometry_features, dtype=np.float32).ravel()
        if g.size > 0:
            parts.append(g)
    vector = np.concatenate(parts)
    return {"vector": vector.tolist(), "version": DESCRIPTOR_VERSION, "dim": int(vector.size)}


def make_library_entry(
    *,
    image_id_m: str,
    image_id_f: str,
    patient: str,
    signature_m: dict,
    signature_f: dict,
    keypoints_m: list,
    keypoints_f: list,
    correspondences: list,
    tps_params: dict,
    displacement_grid: dict,
    overlap_mask: object,
    confidence: float,
    metadata: dict,
    canonical_frame_m: dict | None = None,
    canonical_frame_f: dict | None = None,
    verification: dict | None = None,
    descriptor: dict | None = None,
    pair_signature: dict | None = None,
    retinaregnet_coefficients: list | None = None,
) -> dict:
    """Build JSON-ready pair entry with canonical frames, verification metrics, and fields."""
    def plain(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, dict):
            return {k: plain(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [plain(x) for x in v]
        if isinstance(v, np.generic):
            return v.item()
        return v

    # Compact downsampled mask if full resolution 2D mask provided
    mask_to_store = overlap_mask
    if isinstance(overlap_mask, np.ndarray) and overlap_mask.ndim == 2:
        if overlap_mask.shape[0] > 64 or overlap_mask.shape[1] > 64:
            mask_to_store = cv2.resize(
                (overlap_mask > 0).astype(np.uint8), (32, 32), interpolation=cv2.INTER_NEAREST
            ).tolist()

    pair_sig = pair_signature
    if pair_sig is None and isinstance(signature_m, Mapping) and isinstance(signature_f, Mapping):
        try:
            pair_sig = build_pair_signature(signature_m, signature_f)
        except Exception:
            pair_sig = None

    entry = {
        "image_id_m": image_id_m,
        "image_id_f": image_id_f,
        "patient": str(patient),
        "signature_m": signature_m,
        "signature_f": signature_f,
        "pair_signature": pair_sig,
        "signature": pair_sig,
        "keypoints_m": keypoints_m,
        "keypoints_f": keypoints_f,
        "correspondences": correspondences,
        "tps_params": tps_params,
        "displacement_grid": displacement_grid,
        "overlap_mask": mask_to_store,
        "confidence": float(confidence),
        "metadata": metadata,
        "canonical_frame_m": canonical_frame_m,
        "canonical_frame_f": canonical_frame_f,
        "verification": verification,
        "descriptor": descriptor,
        "retinaregnet_coefficients": retinaregnet_coefficients,
        "descriptor_version": DESCRIPTOR_VERSION,
    }
    return plain(entry)


def fit_quadratic_shift(
    grid: np.ndarray,
    displacements: np.ndarray,
    valid: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Least-squares fit of local dx/dy shifts to quadratic normalized x/y.

    Returns 12 coefficients: six for dx then six for dy, using basis
    ``[x, y, xy, x², y², 1]``. This is the canonical quadratic order used
    by RetinaRegNet's quadratic coefficient layout. Also returns the
    design-matrix condition number.
    """
    points = np.asarray(grid, dtype=np.float64).reshape(-1, 2)
    shifts = np.asarray(displacements, dtype=np.float64).reshape(-1, 2)
    valid = np.asarray(valid, dtype=bool).reshape(-1)
    if len(points) != len(shifts) or len(points) != len(valid):
        raise ValueError("grid, displacements, and valid must have equal lengths")
    points, shifts = points[valid], shifts[valid]
    if len(points) < 6:
        raise ValueError("at least 6 valid local shifts are required for a quadratic fit")
    x, y = points[:, 0], points[:, 1]
    design = np.column_stack((x, y, x * y, x * x, y * y, np.ones_like(x)))
    coefficients_by_axis = []
    for axis in range(2):
        weights = np.ones(len(points), dtype=np.float64)
        coefficients = np.zeros(6, dtype=np.float64)
        for _ in range(8):
            root_weights = np.sqrt(weights)
            coefficients, _, _, _ = np.linalg.lstsq(
                design * root_weights[:, None], shifts[:, axis] * root_weights, rcond=None
            )
            residual = shifts[:, axis] - design @ coefficients
            median = np.median(residual)
            robust_scale = max(1e-6, 1.4826 * float(np.median(np.abs(residual - median)))) #Median Absolute Deviation
            normalized = np.abs(residual - median) / (1.345 * robust_scale) # Huber Reweighting
            weights = np.where(normalized <= 1.0, 1.0, 1.0 / np.maximum(normalized, 1e-12))
        coefficients_by_axis.append(coefficients)
    coeff_x, coeff_y = coefficients_by_axis
    coefficients = np.concatenate((coeff_x, coeff_y))
    return coefficients.astype(np.float64), float(np.linalg.cond(design))


def _affine_features(affine: np.ndarray, image_shape: Sequence[int]) -> np.ndarray:
    matrix = np.asarray(affine, dtype=np.float64)
    if matrix.shape == (3, 3):
        matrix = matrix[:2]
    if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
        raise ValueError("affine_matrix must be a finite 2x3 or 3x3 matrix")
    height, width = int(image_shape[0]), int(image_shape[1])
    linear = matrix[:, :2]
    col_x, col_y = linear[:, 0], linear[:, 1]
    scale_x = float(np.linalg.norm(col_x))
    scale_y = abs(float(np.linalg.det(linear))) / max(scale_x, 1e-12)
    if scale_x <= 1e-12 or scale_y <= 1e-12:
        raise ValueError("affine linear component is singular")
    rotation = float(np.arctan2(linear[1, 0] - linear[0, 1],
                                linear[0, 0] + linear[1, 1]))
    shear = float(np.dot(col_x, col_y) / max(scale_x * np.linalg.norm(col_y), 1e-12))
    translation = matrix[:, 2]
    return np.asarray([
        np.sin(rotation), np.cos(rotation), np.log(scale_x), np.log(scale_y), shear,
        translation[0] / max(width, 1), translation[1] / max(height, 1),
    ], dtype=np.float64)


def _position_features(pair: Mapping[str, object]) -> np.ndarray: # this function use the library thing
    if "overlap_mask" in pair and pair["overlap_mask"] is not None:
        mask = np.asarray(pair["overlap_mask"]) > 0
        ys, xs = np.nonzero(mask)
        if not len(xs):
            centroid = np.array([0.0, 0.0])
            extent = np.array([0.0, 0.0])
        else:
            height, width = mask.shape
            centroid = np.array([
                2.0 * float(xs.mean()) / max(width - 1, 1) - 1.0,
                2.0 * float(ys.mean()) / max(height - 1, 1) - 1.0,
            ])
            extent = np.array([
                float(xs.max() - xs.min() + 1) / max(width, 1),
                float(ys.max() - ys.min() + 1) / max(height, 1),
            ])
    else:
        centroid = np.asarray(pair.get("overlap_centroid", (0.0, 0.0)), dtype=np.float64)
        extent = np.asarray(pair.get("overlap_extent", (0.0, 0.0)), dtype=np.float64)
    fov_a = float(pair.get("fov_a", pair.get("field_A", 0)))
    fov_b = float(pair.get("fov_b", pair.get("field_B", 0)))
    disc_dx = float(pair.get("disc_dx_norm", 0.0))
    lat_val = float(pair.get("laterality_val", 0.0))
    feat_5 = fov_a / 4.0 if 1 <= fov_a <= 4 else disc_dx
    feat_6 = fov_b / 4.0 if 1 <= fov_b <= 4 else lat_val
    return np.asarray([*centroid, *extent, feat_5, feat_6], dtype=np.float64)


def build_descriptor(
    pair: Mapping[str, object],
    groups: Iterable[str] | None = None,
) -> dict[str, object]:
    """Build requested named groups and a flattened vector for one pair.

    Required keys include affine_matrix, image_shape, 12 MIND quadratic
    coefficients, MIND SSD before/after, and six quality/confidence metrics.
    Optional overlap_mask or overlap centroid/extent and FOV labels populate
    the position group.
    """
    selected = tuple(groups or GROUP_NAMES)
    unknown = set(selected) - set(GROUP_DIMS)
    if unknown:
        raise ValueError(f"unknown descriptor groups: {sorted(unknown)}")
    mind_coefficients = np.asarray(pair["mind_quadratic_coefficients"], dtype=np.float64).reshape(-1)
    if mind_coefficients.size != 12:
        raise ValueError("mind_quadratic_coefficients must contain 12 values")
    mind = np.concatenate((mind_coefficients, [
        float(pair["mind_ssd_before"]), float(pair["mind_ssd_after"]),
    ]))
    confidence = np.asarray([
        float(pair["n_inliers"]), float(pair["inlier_spread"]),
        float(pair["overlap_fraction"]), float(pair["fit_residual"]),
        float(pair["valid_point_count"]), float(pair["condition_number"]),
    ], dtype=np.float64)
    values = {
        "affine": _affine_features(np.asarray(pair["affine_matrix"]), pair["image_shape"]),
        "mind": mind,
        "position": _position_features(pair),
        "confidence": confidence,
    }
    for name, value in values.items():
        if value.size != GROUP_DIMS[name] or not np.isfinite(value).all():
            raise ValueError(f"descriptor group {name!r} must be finite and have {GROUP_DIMS[name]} values")
    groups_out = {name: values[name].tolist() for name in selected}
    return {
        "version": DESCRIPTOR_VERSION,
        "groups": groups_out,
        "vector": np.concatenate([values[name] for name in selected]).tolist(),
        "group_order": list(selected),
    }


def _as_groups(descriptor: Mapping[str, object]) -> Mapping[str, Sequence[float]]:
    if descriptor.get("version") != DESCRIPTOR_VERSION:
        raise ValueError(f"descriptor version must be {DESCRIPTOR_VERSION!r}")
    groups = descriptor.get("groups")
    if not isinstance(groups, Mapping):
        raise ValueError("descriptor must contain named groups")
    return groups  # type: ignore[return-value]


def fit_normalizer(
    train_descriptors: Sequence[Mapping[str, object]],
    save_path: str | Path | None = None,
    *,
    group_weights: Mapping[str, float] | None = None,
) -> dict[str, object]:
    """Fit per-feature mean/std using only supplied training descriptors."""
    if not train_descriptors:
        raise ValueError("train_descriptors cannot be empty")
    first = _as_groups(train_descriptors[0])
    names = tuple(first)
    means: dict[str, list[float]] = {}
    stds: dict[str, list[float]] = {}
    for descriptor in train_descriptors:
        groups = _as_groups(descriptor)
        if tuple(groups) != names:
            raise ValueError("all descriptors must have the same named groups in the same order")
    for name in names:
        matrix = np.asarray([_as_groups(d)[name] for d in train_descriptors], dtype=np.float64)
        if matrix.ndim != 2 or not np.isfinite(matrix).all():
            raise ValueError(f"training group {name!r} contains NaN/Inf or inconsistent dimensions")
        means[name] = matrix.mean(axis=0).tolist()
        # Unit scale for constant dimensions avoids division by zero.
        stds[name] = np.where(matrix.std(axis=0) > 1e-8, matrix.std(axis=0), 1.0).tolist()
    weights = {name: DEFAULT_GROUP_WEIGHTS[name] for name in names}
    if group_weights:
        weights.update({key: float(value) for key, value in group_weights.items()})
    if set(weights) - set(names) or any(not np.isfinite(v) or v < 0 for v in weights.values()):
        raise ValueError("group_weights must be non-negative finite values for selected groups")
    normalizer: dict[str, object] = {
        "version": DESCRIPTOR_VERSION,
        "groups": list(names),
        "mean": means,
        "std": stds,
        "group_weights": weights,
        "train_count": len(train_descriptors),
    }
    if save_path is not None:
        Path(save_path).write_text(json.dumps(normalizer, indent=2), encoding="utf-8")
    return normalizer


def apply_normalizer(
    descriptor: Mapping[str, object],
    normalizer: Mapping[str, object],
    *,
    group_weights: Mapping[str, float] | None = None,
) -> dict[str, object]:
    """Standardize groups and scale each by sqrt(weight / group dimension)."""
    groups = _as_groups(descriptor)
    if normalizer.get("version") != DESCRIPTOR_VERSION:
        raise ValueError("normalizer descriptor version mismatch")
    names = list(normalizer["groups"])
    if list(groups) != names:
        raise ValueError("descriptor groups do not match fitted normalizer")
    means = normalizer["mean"]
    stds = normalizer["std"]
    weights = dict(normalizer.get("group_weights", DEFAULT_GROUP_WEIGHTS))
    if group_weights:
        weights.update(group_weights)
    normalized_groups: dict[str, list[float]] = {}
    for name in names:
        raw = np.asarray(groups[name], dtype=np.float64)
        mean = np.asarray(means[name], dtype=np.float64)
        std = np.asarray(stds[name], dtype=np.float64)
        if raw.shape != mean.shape or raw.shape != std.shape or not np.isfinite(raw).all():
            raise ValueError(f"group {name!r} has inconsistent dimensions or non-finite values")
        weight = float(weights[name])
        if not np.isfinite(weight) or weight < 0:
            raise ValueError("group weights must be finite and non-negative")
        normalized_groups[name] = (((raw - mean) / std) * np.sqrt(weight / max(1, raw.size))).tolist()
    return {
        "version": DESCRIPTOR_VERSION,
        "groups": normalized_groups,
        "raw_groups": {name: list(groups[name]) for name in names},
        "raw_confidence": list(groups.get("confidence", ())),
        "vector": np.concatenate([normalized_groups[name] for name in names]).tolist(),
        "group_order": names,
    }
