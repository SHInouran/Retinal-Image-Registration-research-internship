"""Train-only retinal signature library with TPS displacement consensus."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import itertools
import json
import logging
import math
import os
import pickle
import sys
import zipfile
import io
import re
from collections import Counter
from pathlib import Path
from typing import Mapping, Sequence

import cv2
import numpy as np

try:  # Support both direct script execution and package imports.
    from .descriptor import DESCRIPTOR_VERSION, DEFAULT_GROUP_WEIGHTS, build_image_signature, make_library_entry, build_pair_signature, fit_normalizer, apply_normalizer
    from . import deformation
    from .process import mind_signature, extract_vessel_keypoints
except ImportError:
    from descriptor import DESCRIPTOR_VERSION, DEFAULT_GROUP_WEIGHTS, build_image_signature, make_library_entry, build_pair_signature, fit_normalizer, apply_normalizer
    import deformation
    from process import mind_signature, extract_vessel_keypoints

try:  # Support both direct script execution and package imports.
    from .descriptor import build_descriptor, fit_quadratic_shift
    from .process import (
        clean_local_shifts,
        compute_mind_pair,
        estimate_local_shift,
        make_common_grid,
        mind_ssd_stats,
        preprocess_image,
    )
except ImportError:
    from descriptor import build_descriptor, fit_quadratic_shift
    from process import (
        clean_local_shifts,
        compute_mind_pair,
        estimate_local_shift,
        make_common_grid,
        mind_ssd_stats,
        preprocess_image,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger(__name__)
MODELS_ROOT = PROJECT_ROOT / "models"
MODEL_ROOT = next(
    (path for path in MODELS_ROOT.iterdir() if path.is_dir() and path.name.lower() == "retinaregnet"),
    MODELS_ROOT / "RetinaregNet",
)
SCRIPTS_ROOT = MODEL_ROOT / "Scripts"
MODEL_SCRIPT_DIR = next(
    (path for path in SCRIPTS_ROOT.iterdir()
     if path.is_dir() and path.name.lower().replace("_", " ") == "python scripts"),
    SCRIPTS_ROOT / "Python Scripts",
)
REGISTRATION_SCRIPT = MODEL_SCRIPT_DIR / "retinareg_register.py"
if MODEL_SCRIPT_DIR.exists() and str(MODEL_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_SCRIPT_DIR))

try:
    from retinareg_conversion import core_to_moving_to_fixed
except Exception:
    core_to_moving_to_fixed = None
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_PAIR_CSV = DEFAULT_DATA_DIR / "all_image_pairs.csv"
DEFAULT_INVENTORY_CSV = DEFAULT_DATA_DIR / "image_inventory.csv"
DEFAULT_REGISTRATION_CSV = DEFAULT_DATA_DIR / "retinaregnet_pair_integrity.csv"
DEFAULT_LIBRARY_JSON = DEFAULT_DATA_DIR / "retinaregnet_library.json"
PAIR_WORK_SIZE = 920
PAIR_DESCRIPTOR_SIZE = (256, 256)

REJECTION_AUDIT: list[dict[str, object]] = []


def get_rejection_audit() -> list[dict[str, object]]:
    """Return records of all pairs rejected during library construction."""
    return list(REJECTION_AUDIT)


def clear_rejection_audit() -> None:
    """Clear rejection audit records."""
    REJECTION_AUDIT.clear()


def _record_library_rejection(image_m: object, image_f: object, reason: str, details: object = None) -> None:
    REJECTION_AUDIT.append({
        "image_m": str(image_m),
        "image_f": str(image_f),
        "reason": reason,
        "details": details,
    })


# ---------------------------------------------------------------------------
# Per-pair registration bookkeeping
#   * RetinaRegNet outputs are cached on disk, so re-gating costs no recomputation
#   * every attempted pair is appended to a JSONL log with all its diagnostics
#   * gates are configurable; ``calibration=True`` records what each gate WOULD
#     reject instead of rejecting, so thresholds can be chosen from data
# ---------------------------------------------------------------------------
# Laterality is guessed from the disc position, which is unreliable on wide-field
# infant images (the same eye received both OD and OS labels in the first library).
# Keep the canonical flip OFF until laterality comes from trustworthy metadata.
USE_FLIP = False
# Canonical frame anchor: "disc" (historical: detected optic disc) or "fov"
# (field-of-view circle, see process.fov_canonical_frame).  On cohorts where the
# disc detector is unreliable the FOV frame is far more consistent.
FRAME_MODE = "disc"
CACHE_VERSION = "v1"
RETINAREG_CACHE_DIR = DEFAULT_DATA_DIR / ".retinareg_cache"
COPH100_PAIR_LOG = DEFAULT_DATA_DIR / "coph100_pair_log.jsonl"

# ``None`` disables a gate. Defaults reproduce the previous behaviour: the
# conversion gate is the converter's own "ok" flag until refit_*/min_jacobian_det
# thresholds are given, and TRE limits are relative to the detected disc scale.
DEFAULT_GATES: dict[str, object] = {
    "disc_gate": True,
    "disc_min_confidence": 0.55,
    "cycle_p95_px": 3.0,
    "refit_mean_px": None,
    "refit_p95_px": None,
    "min_jacobian_det": None,
    "min_overlap_samples": 6,
    "tre_mean_rel": 0.12,
    "tre_max_rel": 0.25,
    "tre_mean_limit_px": None,
    "tre_max_limit_px": None,
}


def resolve_gates(gates: Mapping[str, object] | None = None) -> dict[str, object]:
    """Merge user gates over DEFAULT_GATES (unknown keys are an error)."""
    merged = dict(DEFAULT_GATES)
    if gates:
        unknown = set(gates) - set(DEFAULT_GATES)
        if unknown:
            raise ValueError(f"unknown gate(s): {sorted(unknown)}")
        merged.update(gates)
    return merged


class PairRejected(ValueError):
    """A pair was rejected; ``reason`` is a stable key and ``diag`` the diagnostics so far."""

    def __init__(self, reason: str, message: str, diag: dict | None = None):
        super().__init__(message)
        self.reason = reason
        self.diag = diag or {}


def _finite_or(value: object, default: float) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float(default)
    return value if math.isfinite(value) else float(default)


def _json_safe(value: object):
    """Recursively convert numpy/Path values; non-finite floats become None."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def append_pair_log(record: Mapping[str, object], path: str | Path | None = None) -> None:
    """Append one registration record (one line of JSON) to the pair log."""
    path = Path(path or COPH100_PAIR_LOG)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_json_safe(dict(record))) + "\n")


def read_pair_log(path: str | Path | None = None) -> list[dict[str, object]]:
    """Read a pair log written by append_pair_log."""
    path = Path(path or COPH100_PAIR_LOG)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class _CachedRunnerError(Exception):
    """Re-raised for a RetinaRegNet failure that was cached on an earlier run."""


def _retinareg_cache_path(first: object, second: object, img_size: int, cache_dir: Path) -> Path:
    def _sig(p: object) -> str:
        p = Path(p)
        return f"{p.name}:{p.stat().st_size}"

    key = hashlib.sha1(
        f"{CACHE_VERSION}|{_sig(first)}|{_sig(second)}|{img_size}".encode("utf-8")
    ).hexdigest()[:16]
    return cache_dir / f"{Path(first).stem}__{Path(second).stem}__{key}.pkl"


def _cached_retinareg_run(runner, first, second, *, img_size: int = 512,
                          use_cache: bool = True, cache_dir: str | Path | None = None):
    """Run RetinaRegNet(first=fixed, second=moving) or load the cached result.

    Returns (raw_model, matches, cache_hit). Failures are cached too, so a pair
    that RetinaRegNet cannot register (e.g. "too few RANSAC inliers") is not rerun.
    """
    cache_dir = Path(cache_dir or RETINAREG_CACHE_DIR)
    path = _retinareg_cache_path(first, second, img_size, cache_dir) if use_cache else None
    if path is not None and path.exists():
        try:
            with path.open("rb") as handle:
                payload = pickle.load(handle)
        except Exception as exc:  # corrupt/incompatible cache entry -> recompute
            LOGGER.warning("RetinaRegNet cache entry %s unreadable (%s); recomputing", path.name, exc)
            payload = None
        if payload is not None:
            if payload.get("status") == "error":
                raise _CachedRunnerError(payload.get("message", "cached RetinaRegNet failure"))
            return payload["raw"], payload["matches"], True

    def _store(payload: dict) -> None:
        if path is None:
            return
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as handle:
                pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, path)
        except Exception as exc:
            LOGGER.warning("could not cache RetinaRegNet output %s: %s", path.name, exc)

    try:
        raw, matches = runner(str(first), str(second), img_size=img_size, return_matches=True, verbose=False)
    except Exception as exc:
        _store({"status": "error", "message": f"{type(exc).__name__}: {exc}"})
        raise
    _store({"status": "ok", "raw": raw, "matches": matches})
    return raw, matches, False


def _make_canonical_frame(image: np.ndarray, mask: np.ndarray, eye: object = None,
                          use_flip: bool | None = None) -> dict[str, object]:
    """canonical_frame() with the laterality flip switched off unless requested."""
    try:
        from .process import canonical_frame, fov_canonical_frame
    except ImportError:
        from process import canonical_frame, fov_canonical_frame
    if FRAME_MODE == "fov":
        frame = fov_canonical_frame(image, mask, eye=eye)
    else:
        frame = canonical_frame(image, mask, eye=eye)
    if not (USE_FLIP if use_flip is None else use_flip):
        frame["flip"] = False
    return frame


def _conversion_gate(diagnostics: Mapping[str, object], gates: Mapping[str, object]) -> bool:
    """True if a RetinaRegNet conversion passes the configured gate.

    With no refit/Jacobian thresholds this is the converter's own ``ok`` flag
    (previous behaviour). With thresholds, those are used instead of ``ok``.
    """
    limits = (gates.get("refit_mean_px"), gates.get("refit_p95_px"), gates.get("min_jacobian_det"))
    if all(limit is None for limit in limits):
        return bool(diagnostics.get("ok", False))
    passed = True
    if gates.get("refit_mean_px") is not None:
        passed &= _finite_or(diagnostics.get("refit_mean_px"), math.inf) <= float(gates["refit_mean_px"])
    if gates.get("refit_p95_px") is not None:
        passed &= _finite_or(diagnostics.get("refit_p95_px"), math.inf) <= float(gates["refit_p95_px"])
    if gates.get("min_jacobian_det") is not None:
        passed &= _finite_or(diagnostics.get("min_jacobian_det"), -math.inf) > float(gates["min_jacobian_det"])
    return bool(passed)


def _groups(item: Mapping[str, object]) -> Mapping[str, Sequence[float]]:
    descriptor = item.get("descriptor", item)
    if not isinstance(descriptor, Mapping) or descriptor.get("version") != DESCRIPTOR_VERSION:
        raise ValueError("entry/query must contain a compatible versioned descriptor")
    groups = descriptor.get("groups")
    if not isinstance(groups, Mapping):
        raise ValueError("descriptor is missing its named groups")
    return groups  # type: ignore[return-value]

def _confidence_quality(groups: Mapping[str, Sequence[float]]) -> float:
    """Bounded quality weight derived from confidence features, not distance."""
    confidence = np.asarray(groups.get("confidence", ()), dtype=np.float64)
    if confidence.size != 6 or not np.isfinite(confidence).all():
        return 0.0
    inliers, spread, overlap, fit_residual, valid_count, condition = confidence
    inlier_score = min(max(inliers, 0.0) / 50.0, 1.0)
    spread_score = min(max(spread, 0.0) / 0.10, 1.0)
    overlap_score = min(max(overlap, 0.0) / 0.50, 1.0)
    residual_score = 1.0 / (1.0 + max(fit_residual, 0.0))
    point_score = min(max(valid_count, 0.0) / 100.0, 1.0)
    condition_score = 1.0 / (1.0 + max(np.log10(max(condition, 1.0)), 0.0)) 
    return float(np.mean([inlier_score, spread_score, overlap_score,
                          residual_score, point_score, condition_score]))

def build_library(
    train_pairs: Sequence[Mapping[str, object]],
    train_patients: set[str] | None = None,
    quality_threshold: float | None = None,
) -> list[dict[str, object]]:
    """Build a library from training pairs only.

    Each pair carries ``descriptor``, ``quadratic_coefficients`` (or
    ``retinaregnet_coefficients``), ``patient`` and optional ``metadata``.
    If ``train_patients`` is omitted, the set is inferred from the supplied
    training pairs; pass it explicitly to enforce a precomputed patient split.
    """
    if quality_threshold is not None and not 0.0 <= quality_threshold <= 1.0:
        raise ValueError("quality_threshold must be in [0,1]")
    if train_patients is None:
        train_patients = {str(pair["patient"]) for pair in train_pairs}
    library: list[dict[str, object]] = []
    for pair in train_pairs:
        patient = str(pair["patient"])
        if patient not in train_patients:
            raise ValueError(f"patient {patient} is outside the training split")
        descriptor = pair["descriptor"]
        groups = _groups({"descriptor": descriptor})
        raw_groups = descriptor.get("raw_groups", groups)
        quality = float(pair.get("quality_score", _confidence_quality(raw_groups)))
        if not np.isfinite(quality) or not 0.0 <= quality <= 1.0:
            raise ValueError("quality_score must be finite and in [0,1]")
        if quality_threshold is not None and quality < quality_threshold:
            continue
        coefficients = pair.get("retinaregnet_coefficients", pair.get("quadratic_coefficients"))
        if coefficients is None:
            raise ValueError("each pair must provide RetinaRegNet coefficients")
        coefficients = np.asarray(coefficients, dtype=np.float64).reshape(-1)
        if not coefficients.size or not np.isfinite(coefficients).all():
            raise ValueError("coefficient vectors must be non-empty and finite")
        coefficients = _promote_displacement_to_cubic(coefficients)
        library.append({
            "descriptor_version": DESCRIPTOR_VERSION,
            "coefficient_space": "fixed_frame_displacement",
            "descriptor": descriptor,
            "coefficients": coefficients.tolist(),
            "quality_score": quality,
            "patient": patient,
            "metadata": dict(pair.get("metadata", {})),
        })
    return library

def distance(
    query: Mapping[str, object],
    entry: Mapping[str, object],
    group_weights: Mapping[str, float] | None = None,
) -> float:
    """Euclidean distance between compact image signatures (pixel independent)."""
    qsig = query.get("signature", query.get("signature_m"))
    esig = entry.get("signature", entry.get("signature_m"))
    if isinstance(qsig, Mapping) and isinstance(esig, Mapping):
        q, e = np.asarray(qsig["vector"], float), np.asarray(esig["vector"], float)
        if q.shape != e.shape: raise ValueError("signature dimensions differ")
        return float(np.linalg.norm(q-e))
    q_groups, e_groups = _groups(query), _groups(entry)
    shared = [name for name in q_groups if name != "confidence"] #the conf li hna is about the inliners, sift , local thing not geometry or pairwise so we skip it
    weights = dict(DEFAULT_GROUP_WEIGHTS)
    if group_weights:
        weights.update(group_weights)
    contributions = []
    for name in shared:
        q = np.asarray(q_groups[name], dtype=np.float64)
        e = np.asarray(e_groups[name], dtype=np.float64)
        if q.shape != e.shape or not np.isfinite(q).all() or not np.isfinite(e).all():
            raise ValueError(f"group {name!r} has incompatible or non-finite values")
        weight = float(weights.get(name, 1.0))
        if weight < 0 or not np.isfinite(weight):
            raise ValueError("group weights must be finite and non-negative")
        contributions.append(weight * float(np.mean((q - e) ** 2)))
    q_desc = query.get("descriptor", {})
    e_desc = entry.get("descriptor", {})
    query_raw = query.get("raw_groups", q_desc.get("raw_groups") if isinstance(q_desc, Mapping) else None)
    entry_raw = entry.get("raw_groups", e_desc.get("raw_groups") if isinstance(e_desc, Mapping) else None)
    query_quality = _confidence_quality(query_raw if isinstance(query_raw, Mapping) else q_groups)
    entry_quality = float(entry.get("quality_score", _confidence_quality(entry_raw if isinstance(entry_raw, Mapping) else e_groups)))
    confidence_weight = max(0.05, np.sqrt(max(query_quality, 0.0) * max(entry_quality, 0.0)))
    return float(np.sqrt(sum(contributions)) / confidence_weight)

def retrieve(
    query: Mapping[str, object],
    library: Sequence[Mapping[str, object]],
    k: int,
    exclude_patient: str,
    group_weights: Mapping[str, float] | None = None,
    filter_laterality: bool = False,
    min_overlap: float = 0.0,
    normalizer: Mapping[str, object] | None = None,
    retrieval_mode: str = "descriptor",
    alpha_desc: float = 0.5,
) -> list[dict[str, object]]:
    """Return top-k candidates, always excluding the specified patient.
    
    Supports ablation over `retrieval_mode`:
      - "descriptor": 33D feature descriptor (affine, MIND, position, confidence).
      - "pair_signature": spatial grid-pooled MIND and canonical disc geometry.
      - "combined": linear combination of descriptor and pair_signature distances.
    
    Fits the normalizer strictly on the training split (excluding `exclude_patient`)
    if not provided externally, preventing patient data leakage.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    # Pair-signature vectors are not yet feature-compatible across query/library paths.
    retrieval_mode = "descriptor"
    candidates = []
    
    # Avoid data leakage: if normalizer not pre-fitted, fit strictly on training patients
    descriptor_normalizer = normalizer
    if descriptor_normalizer is None:
        training_descriptors = [
            e["descriptor"] for e in library
            if isinstance(e.get("descriptor"), Mapping) and str(e.get("patient", "")) != str(exclude_patient)
        ]
        descriptor_normalizer = fit_normalizer(training_descriptors) if training_descriptors else None

    query_sig = query.get("signature", query.get("signature_m"))
    query_lat = query.get("laterality", query.get("canonical_frame_f", {}).get("laterality") if isinstance(query.get("canonical_frame_f"), Mapping) else None)

    for entry in library:
        if str(entry.get("patient", "")) == str(exclude_patient):
            continue

        if filter_laterality and query_lat is not None:
            entry_lat = entry.get("laterality", entry.get("canonical_frame_f", {}).get("laterality") if isinstance(entry.get("canonical_frame_f"), Mapping) else None)
            if entry_lat is not None and str(entry_lat).upper() != str(query_lat).upper():
                continue

        if min_overlap > 0.0:
            entry_ov = float(entry.get("overlap_fraction", entry.get("metadata", {}).get("overlap_fraction", 1.0) if isinstance(entry.get("metadata"), Mapping) else 1.0))
            if entry_ov < min_overlap:
                continue

        # 1. Descriptor distance
        d_desc = None
        if isinstance(query.get("descriptor"), Mapping) and isinstance(entry.get("descriptor"), Mapping):
            qdesc = query["descriptor"]
            edesc = entry["descriptor"]
            try:
                if descriptor_normalizer is None:
                    raise ValueError("no training descriptor normalizer available")
                qdesc = apply_normalizer(qdesc, descriptor_normalizer)
                edesc = apply_normalizer(edesc, descriptor_normalizer)
                qwrap, ewrap = {"descriptor": qdesc}, {"descriptor": edesc}
                d_desc = distance(qwrap, ewrap, group_weights)
            except (ValueError, KeyError):
                d_desc = float("inf")

        # 2. Pair signature distance
        d_sig = None
        if retrieval_mode in {"pair_signature", "combined"}:
            query_pair = query.get("pair_signature", query.get("signature"))
            entry_pair = entry.get("pair_signature", entry.get("signature"))
            if isinstance(query_pair, Mapping) and isinstance(entry_pair, Mapping):
                d_sig = signature_distance(query_pair, entry_pair)
            elif isinstance(query.get("signature_m"), Mapping) and isinstance(entry.get("signature_m"), Mapping):
                d_sig = signature_distance(query["signature_m"], entry["signature_m"])

        # Decide distance based on retrieval_mode
        if retrieval_mode == "descriptor":
            d = d_desc if d_desc is not None else float("inf")
        elif retrieval_mode == "pair_signature":
            d = d_sig if d_sig is not None else (d_desc if d_desc is not None else distance(query, entry, group_weights))
        elif retrieval_mode == "combined":
            if d_desc is not None and d_sig is not None and np.isfinite(d_desc) and np.isfinite(d_sig):
                d = float(alpha_desc * d_desc + (1.0 - alpha_desc) * d_sig)
            elif d_desc is not None and np.isfinite(d_desc):
                d = d_desc
            elif d_sig is not None and np.isfinite(d_sig):
                d = d_sig
            else:
                d = float("inf")
        else:
            raise ValueError(f"unsupported retrieval_mode: {retrieval_mode!r}")

        candidates.append((d, entry))
    candidates.sort(key=lambda item: item[0])
    return [{**dict(entry), "distance": d} for d, entry in candidates[:k]]


def fuse(
    entries: Sequence[Mapping[str, object]],
    distances: Sequence[float] | None = None,
    *,
    bandwidth: float | None = None,
    training_distances: Sequence[float] | None = None,
    bandwidth_k: int = 5,
    method: str = "weighted_median",
) -> np.ndarray:
    """Consensus displacement vectors on a shared fixed-frame pixel grid."""
    if not entries:
        raise ValueError("at least one retrieved entry is required")
    if all("displacement_grid" in entry for entry in entries):
        grids = [entry["displacement_grid"] for entry in entries]
        points = np.asarray(grids[0]["points"], float)
        fields = [deformation.evaluate_displacement_grid(g["points"], g["displacements"], points, g.get("valid")) for g in grids]
        conf = np.asarray([max(float(e.get("confidence", e.get("quality_score", 1.0))), 1e-6) for e in entries])
        if distances is not None:
            dd = np.asarray(distances, float)
            if bandwidth is None and training_distances is not None and len(training_distances):
                bandwidth = float(np.median(np.asarray(training_distances, float)))
            scale = max(float(bandwidth if bandwidth is not None else np.median(dd)), 1e-6)
            conf *= np.exp(-dd / scale)
        fuse.last_points = points
        return deformation.consensus_displacement(fields, conf, method=method)
    if distances is None:
        distances = [float(entry["distance"]) for entry in entries]
    d = np.asarray(distances, dtype=np.float64)
    coeffs = [np.asarray(entry["coefficients"], dtype=np.float64).reshape(-1) for entry in entries]
    if len(d) != len(coeffs) or not np.isfinite(d).all() or (d < 0).any():
        raise ValueError("distances must be finite, non-negative, and match entries")
    if len({c.shape for c in coeffs}) != 1 or not all(np.isfinite(c).all() for c in coeffs):
        raise ValueError("all coefficient vectors must have equal finite dimensions")
    if bandwidth is None and training_distances is not None:
        train_d = np.asarray(training_distances, dtype=np.float64)
        if not len(train_d) or not np.isfinite(train_d).all() or (train_d < 0).any():
            raise ValueError("training_distances must be non-empty, finite, and non-negative")
        if bandwidth_k < 1:
            raise ValueError("bandwidth_k must be >= 1")
        if train_d.ndim == 1:
            kth_distances = np.partition(train_d, min(bandwidth_k - 1, len(train_d) - 1))[
                min(bandwidth_k - 1, len(train_d) - 1)
            ]
        elif train_d.ndim == 2 and train_d.shape[1] > 0:
            kth_distances = np.partition(train_d, min(bandwidth_k - 1, train_d.shape[1] - 1), axis=1)[
                :, min(bandwidth_k - 1, train_d.shape[1] - 1)
            ]
        else:
            raise ValueError("training_distances must be a vector or query-by-neighbor matrix")
        sigma = max(float(np.median(kth_distances)), 1e-6)
    else:
        sigma = float(bandwidth) if bandwidth is not None else max(float(np.median(d)), 1e-6)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("bandwidth must be positive and finite")
    weights = np.exp(-0.5 * (d / sigma) ** 2)
    weights /= max(float(weights.sum()), 1e-12)
    fuse.last_effective_sample_size = float(1.0 / np.sum(weights ** 2))
    fuse.last_bandwidth = sigma
    LOGGER.info("fusion bandwidth sigma=%.6g effective_sample_size=%.4f", sigma,
                fuse.last_effective_sample_size)
    return np.average(np.stack(coeffs), axis=0, weights=weights)


# RetinaRegNet coefficient layouts copied from its public transform helpers.
_POLY_BASES = {
    12: ((1, 0), (0, 1), (1, 1), (2, 0), (0, 2), (0, 0)),
    20: ((3, 0), (2, 1), (1, 2), (0, 3), (2, 0),
         (1, 1), (0, 2), (1, 0), (0, 1), (0, 0)),
}

def _coordinate_map_to_cubic_displacement(coefficients: Sequence[float]) -> np.ndarray:
    """Convert a pixel-space coordinate map to canonical 20-term displacement.

    Coordinates and outputs stay in the fixed registration frame; identity
    terms are removed so the stored payload represents R(x) - x.
    """
    source = np.asarray(coefficients, dtype=np.float64).reshape(-1)
    if len(source) not in _POLY_BASES or not np.isfinite(source).all():
        raise ValueError("coordinate-map coefficients must be finite 12- or 20-term values")
    basis_cubic = _POLY_BASES[20]
    converted = np.zeros(20, dtype=np.float64)
    for axis in range(2):
        src_basis = _POLY_BASES[len(source)]
        for i, power in enumerate(src_basis):
            converted[axis * 10 + basis_cubic.index(power)] = source[axis * len(src_basis) + i]
    converted[basis_cubic.index((1, 0))] -= 1.0
    converted[10 + basis_cubic.index((0, 1))] -= 1.0
    return converted


def _promote_displacement_to_cubic(coefficients: Sequence[float]) -> np.ndarray:
    """Promote a 12-term quadratic displacement to the canonical cubic layout."""
    source = np.asarray(coefficients, dtype=np.float64).reshape(-1)
    if len(source) == 20:
        return source
    if len(source) != 12 or not np.isfinite(source).all():
        raise ValueError("displacement coefficients must contain 12 or 20 finite values")
    quadratic_basis, cubic_basis = _POLY_BASES[12], _POLY_BASES[20]
    promoted = np.zeros(20, dtype=np.float64)
    for axis in range(2):
        for i, power in enumerate(quadratic_basis):
            promoted[axis * 10 + cubic_basis.index(power)] = source[axis * 6 + i]
    return promoted

def _poly_dict(coefficients: np.ndarray, axis: int) -> dict[tuple[int, int], float]:
    basis = _POLY_BASES[len(coefficients)]
    return {power: float(value) for power, value in
            zip(basis, coefficients[axis * len(basis):(axis + 1) * len(basis)])}

def _poly_add(a: dict[tuple[int, int], float], b: dict[tuple[int, int], float],
              scale: float = 1.0) -> dict[tuple[int, int], float]:
    result = dict(a)
    for power, value in b.items():
        result[power] = result.get(power, 0.0) + scale * value
    return result

def _poly_multiply(a: dict[tuple[int, int], float],
                   b: dict[tuple[int, int], float]) -> dict[tuple[int, int], float]:
    result: dict[tuple[int, int], float] = {}
    for (ax, ay), av in a.items():
        for (bx, by), bv in b.items():
            power = (ax + bx, ay + by)
            result[power] = result.get(power, 0.0) + av * bv
    return result


def _poly_power(poly: dict[tuple[int, int], float], exponent: int) -> dict[tuple[int, int], float]:
    result = {(0, 0): 1.0}
    for _ in range(exponent):
        result = _poly_multiply(result, poly)
    return result

# this function , since retinaregnet returns two types of polynomials hadi tkhdm out of them the Vandermonde matrixand dir la multiplication bah ta3tik the new points win lazem ykono 
def evaluate_polynomial(coefficients: Sequence[float], points: np.ndarray) -> np.ndarray:
    """Evaluate RetinaRegNet's 12-value quadratic or 20-value cubic warp."""
    coeffs = np.asarray(coefficients, dtype=np.float64).reshape(-1)
    if len(coeffs) not in _POLY_BASES or len(coeffs) % 2:
        raise ValueError("supported polynomial coefficient lengths are 12 and 20")
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if not np.isfinite(coeffs).all() or not np.isfinite(points).all():
        raise ValueError("polynomial coefficients and points must be finite")
    basis = _POLY_BASES[len(coeffs)]
    terms = np.column_stack([points[:, 0] ** x * points[:, 1] ** y for x, y in basis])
    half = len(coeffs) // 2
    return np.column_stack((terms @ coeffs[:half], terms @ coeffs[half:]))

# this one gives the residual from the coefficient " R = P(F-1(Xaffin))"
def compose_residual_with_inverse_affine(
    coefficients: Sequence[float], affine_source_to_fixed: np.ndarray,
) -> np.ndarray:
    """Return R=P o inverse(F), preserving the model's polynomial order.

    P is the model's full moving-to-fixed polynomial; F is the SIFT
    moving-to-fixed affine. R therefore acts in the fixed frame after F.
    The polynomial composition is exact (up to floating point arithmetic).
    """
    coeffs = np.asarray(coefficients, dtype=np.float64).reshape(-1)
    if len(coeffs) not in _POLY_BASES or not np.isfinite(coeffs).all():
        raise ValueError("coefficients must be finite and have supported length 12 or 20")
    affine = np.asarray(affine_source_to_fixed, dtype=np.float64)
    if affine.shape == (2, 3):
        affine_h = np.vstack((affine, [0.0, 0.0, 1.0])) #turn it to 3x3 matrix
    elif affine.shape == (3, 3):
        affine_h = affine
    else:
        raise ValueError("affine must have shape 2x3 or 3x3")
    if not np.isfinite(affine_h).all() or abs(np.linalg.det(affine_h)) < 1e-12:
        raise ValueError("affine must be finite and invertible")
    inv = np.linalg.inv(affine_h)
    x_poly = {(1, 0): inv[0, 0], (0, 1): inv[0, 1], (0, 0): inv[0, 2]}
    y_poly = {(1, 0): inv[1, 0], (0, 1): inv[1, 1], (0, 0): inv[1, 2]}
    basis = _POLY_BASES[len(coeffs)]
    converted_axes = []
    for axis in range(2):
        full = _poly_dict(coeffs, axis)
        composed: dict[tuple[int, int], float] = {}
        for (x_power, y_power), value in full.items():
            term = _poly_multiply(_poly_power(x_poly, x_power), _poly_power(y_poly, y_power))
            composed = _poly_add(composed, term, value)
        converted_axes.extend(composed.get(power, 0.0) for power in basis)
    return np.asarray(converted_axes, dtype=np.float64)

#standard the affine matrix ( scale cuz sift use a size and the RetinaRegNet uses different different one)
# saves the matrix in a csv form
def _parse_affine(value: object, source_size: int, target_size: int) -> np.ndarray:
    if isinstance(value, str):
        rows = [[float(item) for item in row.split(",")] for row in value.split(";")]
        affine = np.asarray(rows, dtype=np.float64)
    else:
        affine = np.asarray(value, dtype=np.float64)
    if affine.shape == (3, 3):
        affine = affine[:2]
    if affine.shape != (2, 3) or not np.isfinite(affine).all():
        raise ValueError("pair affine_matrix is missing or malformed")
    # Pair CSV affine is expressed in the SIFT working frame. RetinaRegNet
    # resizes both inputs to target_size, so scale x/y and translations there.
    sx = sy = (target_size - 1) / max(source_size - 1, 1)
    scale = np.diag([sx, sy, 1.0])
    affine_h = np.vstack((affine, [0.0, 0.0, 1.0]))
    return (scale @ affine_h @ np.linalg.inv(scale))[:2]


def _basis_jacobian(coefficients: np.ndarray, points: np.ndarray) -> np.ndarray:
    coeffs = np.asarray(coefficients, dtype=np.float64)
    basis = _POLY_BASES[len(coeffs)]
    half = len(coeffs) // 2
    jacobian = np.zeros((len(points), 2, 2), dtype=np.float64)
    x, y = points[:, 0], points[:, 1]
    for axis in range(2):
        for (px, py), value in zip(basis, coeffs[axis * half:(axis + 1) * half]):
            if px:
                jacobian[:, axis, 0] += value * px * x ** (px - 1) * y ** py
            if py:
                jacobian[:, axis, 1] += value * py * x ** px * y ** (py - 1)
    return jacobian


def _sample_mask_grid(mask: np.ndarray, n: int = 25) -> np.ndarray:
    height, width = mask.shape
    xs = np.linspace(0, width - 1, n).round().astype(int)
    ys = np.linspace(0, height - 1, n).round().astype(int)
    xx, yy = np.meshgrid(xs, ys)
    points = np.column_stack((xx.ravel(), yy.ravel())).astype(np.float64)
    keep = mask[yy.ravel(), xx.ravel()] > 0
    return points[keep]

# uses Newton-Raphson Method to invert the registration , the goal is to check wheather the retina reg is valid ( a->b = b->a)
def _invert_polynomial(coefficients: np.ndarray, targets: np.ndarray,
                       iterations: int = 15, tolerance: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    targets = np.asarray(targets, dtype=np.float64).reshape(-1, 2)
    estimates = targets.copy()
    for _ in range(iterations):
        residual = evaluate_polynomial(coefficients, estimates) - targets
        jacobians = _basis_jacobian(np.asarray(coefficients), estimates)
        try:
            step = np.linalg.solve(jacobians, residual[..., None])[..., 0]
        except np.linalg.LinAlgError:
            step = np.einsum("nij,nj->ni", np.linalg.pinv(jacobians), residual)
        finite_steps = np.isfinite(step).all(axis=1)
        estimates[finite_steps] -= step[finite_steps]
        if not np.isfinite(estimates).all():
            break
        if np.max(np.linalg.norm(residual, axis=1), initial=0.0) < tolerance:
            break
    errors = np.linalg.norm(evaluate_polynomial(coefficients, estimates) - targets, axis=1)
    return estimates, errors


def validate_registration_integrity(
    coefficients: Sequence[float],
    affine_source_to_fixed: np.ndarray,
    overlap_mask: np.ndarray,
    *,
    expected_lengths: Sequence[int] = (12, 20),
    conversion_tolerance_px: float = 0.5,
    jacobian_scale_range: tuple[float, float] = (0.8, 1.25),
) -> dict[str, object]:
    """Run numeric, conversion, physical, invertibility, and extrapolation checks."""
    coeffs = np.asarray(coefficients, dtype=np.float64).reshape(-1)
    report: dict[str, object] = {
        "coefficient_count": int(len(coeffs)),
        "coefficient_length_ok": len(coeffs) in set(expected_lengths),
        "finite_coefficients": bool(np.isfinite(coeffs).all()),
    }
    if not report["coefficient_length_ok"] or not report["finite_coefficients"]:
        report.update({
            "conversion_max_error_px": float("inf"), "conversion_ok": False,
            "jacobian_min_det": float("nan"), "jacobian_max_det": float("nan"),
            "positive_jacobian": False, "jacobian_min_scale": float("nan"),
            "jacobian_max_scale": float("nan"), "sensible_local_scale": False,
            "residual_mean_px": float("nan"), "residual_max_px": float("nan"),
            "inverse_roundtrip_max_px": float("inf"), "invertible": False,
            "extrapolation_growth_ratio": float("inf"), "extrapolation_risky": True,
        })
        return report

    mask = (np.asarray(overlap_mask) > 0).astype(np.uint8)
    height, width = mask.shape
    residual_coefficients = compose_residual_with_inverse_affine(coeffs, affine_source_to_fixed)
    affine_h = np.vstack((np.asarray(affine_source_to_fixed, dtype=np.float64), [0, 0, 1]))
    points_fixed = _sample_mask_grid(mask, n=31)
    if len(points_fixed) < 4:
        points_fixed = _sample_mask_grid(np.ones_like(mask), n=15)
    points_source = (np.linalg.inv(affine_h) @ np.column_stack((points_fixed, np.ones(len(points_fixed)))).T).T[:, :2]
    original_warp = evaluate_polynomial(coeffs, points_source)
    converted_warp = evaluate_polynomial(residual_coefficients, points_fixed)
    conversion_errors = np.linalg.norm(original_warp - converted_warp, axis=1)
    conversion_max = float(conversion_errors.max(initial=0.0))

    # Dense-enough grid on overlap for residual Jacobian and magnitude checks.
    points = _sample_mask_grid(mask, n=49)
    if not len(points):
        points = points_fixed
    mapped = evaluate_polynomial(residual_coefficients, points)
    displacement = mapped - points
    jacobians = _basis_jacobian(residual_coefficients, points)
    determinants = np.linalg.det(jacobians)
    singular = np.linalg.svd(jacobians, compute_uv=False)
    min_scale = float(singular.min()) if singular.size else float("nan")
    max_scale = float(singular.max()) if singular.size else float("nan")
    _, inverse_errors = _invert_polynomial(residual_coefficients, mapped)
    inverse_error_max = float(inverse_errors.max()) if inverse_errors.size else float("inf")

    # Slightly enlarge the overlap by 5% of the image while staying in-frame.
    expand = max(1, int(round(0.05 * min(height, width))))
    enlarged = cv2.dilate(mask, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * expand + 1, 2 * expand + 1)
    ))
    extra_points = _sample_mask_grid(enlarged, n=49)
    extra_magnitude = np.linalg.norm(evaluate_polynomial(residual_coefficients, extra_points) - extra_points, axis=1)
    overlap_max = float(np.linalg.norm(displacement, axis=1).max(initial=0.0))
    enlarged_max = float(extra_magnitude.max(initial=0.0))
    report.update({
        "residual_coefficients": residual_coefficients.tolist(),
        "conversion_max_error_px": conversion_max,
        "conversion_ok": conversion_max < conversion_tolerance_px,
        "jacobian_min_det": float(determinants.min(initial=np.inf)),
        "jacobian_max_det": float(determinants.max(initial=-np.inf)),
        "positive_jacobian": bool(np.isfinite(determinants).all() and (determinants > 0).all()),
        "jacobian_min_scale": min_scale,
        "jacobian_max_scale": max_scale,
        "sensible_local_scale": bool(min_scale >= jacobian_scale_range[0] and max_scale <= jacobian_scale_range[1]),
        "residual_mean_px": float(np.linalg.norm(displacement, axis=1).mean()),
        "residual_max_px": overlap_max,
        "inverse_roundtrip_max_px": inverse_error_max,
        "invertible": bool(np.isfinite(inverse_errors).all() and inverse_error_max < 0.5),
        "extrapolation_max_px": enlarged_max,
        "extrapolation_growth_ratio": enlarged_max / max(overlap_max, 1e-6),
        "extrapolation_risky": bool(enlarged_max > max(3.0 * overlap_max, overlap_max + 20.0)),
    })
    return report


def _load_retinaregnet_runner(script_path: str | Path = REGISTRATION_SCRIPT):
    path = Path(script_path)
    if not path.exists():
        raise FileNotFoundError(f"RetinaRegNet script not found: {path}")
    if path.name == "retinareg_register.py":
        spec = importlib.util.spec_from_file_location("retinareg_register", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load RetinaRegNet core wrapper: {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if not hasattr(module, "register_pair"):
            raise AttributeError(f"{path} does not define register_pair")
        return module.register_pair
    spec = importlib.util.spec_from_file_location("retinaregnet_fire_evaluation_script", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load RetinaRegNet script: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "register_image_pair"):
        raise AttributeError(f"{path} does not define register_image_pair")
    return module.register_image_pair


def _read_valid_pairs(pair_csv: str | Path, inventory_csv: str | Path) -> tuple[list[dict[str, str]], dict[str, Path]]:
    data_root = Path(inventory_csv).resolve().parent
    with Path(inventory_csv).open(newline="", encoding="utf-8-sig") as handle:
        inventory_rows = list(csv.DictReader(handle))
    image_paths = {row["image_id"]: data_root / Path(row["path"]) for row in inventory_rows}
    with Path(pair_csv).open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    valid = []
    for row in rows:
        decision = str(row.get("accepted", row.get("Is_Valid_Pair", "yes"))).strip().lower()
        if decision not in {"yes", "true", "1", "valid"}:
            continue
        image_a = row.get("img_A") or row.get("Image_1")
        image_b = row.get("img_B") or row.get("Image_2")
        if image_a not in image_paths or image_b not in image_paths:
            raise ValueError(f"Pair references images missing from inventory: {image_a}, {image_b}")
        row["img_A"], row["img_B"] = image_a, image_b
        valid.append(row)
    return valid, image_paths


def _compute_mind_for_quality(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    try:
        from .process import compute_mind
    except ImportError:
        from process import compute_mind
    return compute_mind(image, mask, radius=2, patch_radius=1,
                        output_size=PAIR_DESCRIPTOR_SIZE)


def _vessel_alignment_metrics(
    affine_image: np.ndarray,
    affine_mask: np.ndarray,
    fixed_image: np.ndarray,
    fixed_mask: np.ndarray,
    residual_image: np.ndarray,
    residual_mask: np.ndarray,
) -> dict[str, object]:
    """Compare vessel Dice, centerline distance, and branch counts pre/post residual."""
    from scipy.ndimage import distance_transform_edt, convolve
    from skimage.filters import frangi
    from skimage.morphology import skeletonize

    size = PAIR_DESCRIPTOR_SIZE

    def vessel_and_skeleton(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        gray = cv2.resize(image, size, interpolation=cv2.INTER_AREA).astype(np.float32)
        if gray.max(initial=0) > 1.0:
            gray /= 255.0
        valid = cv2.resize((mask > 0).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        response = np.nan_to_num(frangi(gray, sigmas=(1.0, 2.0, 3.0), black_ridges=True))
        values = response[valid]
        threshold = float(np.percentile(values, 88)) if values.size else float("inf")
        binary = (response >= threshold) & valid
        skeleton = skeletonize(binary)
        return binary, skeleton, valid

    fixed_binary, fixed_skeleton, fixed_valid = vessel_and_skeleton(fixed_image, fixed_mask)
    before_binary, before_skeleton, before_valid = vessel_and_skeleton(affine_image, affine_mask)
    after_binary, after_skeleton, after_valid = vessel_and_skeleton(residual_image, residual_mask)
    before_overlap = before_valid & fixed_valid
    after_overlap = after_valid & fixed_valid

    def dice(a: np.ndarray, b: np.ndarray, valid: np.ndarray) -> float:
        aa, bb = a & valid, b & valid
        denominator = int(aa.sum() + bb.sum())
        return float(2 * np.logical_and(aa, bb).sum() / denominator) if denominator else 1.0

    def centerline_distance(a: np.ndarray, b: np.ndarray, valid: np.ndarray) -> float:
        aa, bb = a & valid, b & valid
        if not aa.any() or not bb.any():
            return float("inf")
        to_b = distance_transform_edt(~bb)
        to_a = distance_transform_edt(~aa)
        return float((to_b[aa].mean() + to_a[bb].mean()) / 2.0)

    def branch_count(skeleton: np.ndarray, valid: np.ndarray) -> int:
        skel = skeleton & valid
        kernel = np.ones((3, 3), dtype=np.uint8)
        kernel[1, 1] = 0
        degree = convolve(skel.astype(np.uint8), kernel, mode="constant", cval=0)
        return int((skel & (degree >= 3)).sum())

    before_branches = branch_count(before_skeleton, before_overlap)
    after_branches = branch_count(after_skeleton, after_overlap)
    return {
        "vessel_dice_after_affine": dice(before_binary, fixed_binary, before_overlap),
        "vessel_dice_after_residual": dice(after_binary, fixed_binary, after_overlap),
        "centerline_distance_after_affine_px": centerline_distance(before_skeleton, fixed_skeleton, before_overlap),
        "centerline_distance_after_residual_px": centerline_distance(after_skeleton, fixed_skeleton, after_overlap),
        "branch_points_after_affine": before_branches,
        "branch_points_after_residual": after_branches,
        "branch_point_change_fraction": abs(after_branches - before_branches) / max(1, before_branches),
    }


def _pair_mind_features(
    image_a_path: Path,
    image_b_path: Path,
    affine: np.ndarray,
    row: Mapping[str, str],
    residual_coefficients: Sequence[float] | None = None,
    registration_size: int = PAIR_WORK_SIZE,
) -> tuple[dict[str, object], np.ndarray, dict[str, object]]:
    image_a, mask_a = preprocess_image(image_a_path, working_size=(512, 512))
    image_b, mask_b = preprocess_image(image_b_path, working_size=(512, 512))
    # Affine is supplied in registration coordinates; MIND images are 512 px.
    scale = 511.0 / max(registration_size - 1, 1)
    affine = np.asarray(affine, dtype=np.float64).copy()
    affine[:, 2] *= scale
    mind_a, mind_b, common, warped_a, warped_mask = compute_mind_pair(
        image_a, mask_a, image_b, mask_b, affine * 1.0,
        radius=2, patch_radius=1, output_size=PAIR_DESCRIPTOR_SIZE,
    )
    common_bool = common > 0
    grid = make_common_grid(13, margin=0.12)
    shifts, valid, confidence = estimate_local_shift(
        mind_a, mind_b, grid, search_radius=6, valid_mask=common_bool,
        window_size=20, min_confidence=0.02, structure_image=warped_a,
    )
    shifts, valid = clean_local_shifts(grid, shifts, valid)
    if valid.sum() >= 6:
        quadratic, condition = fit_quadratic_shift(grid, shifts, valid)
        basis = np.column_stack((grid[:, 0], grid[:, 1], grid[:, 0] * grid[:, 1],
                                 grid[:, 0] ** 2, grid[:, 1] ** 2, np.ones(len(grid))))
        prediction = np.column_stack((basis @ quadratic[:6], basis @ quadratic[6:]))
        fit_residual = float(np.median(np.linalg.norm(prediction[valid] - shifts[valid], axis=1)))
    else:
        quadratic = np.zeros(12, dtype=np.float64)
        # Finite sentinels: build_descriptor rejects non-finite values, which used to
        # discard otherwise valid pairs ("descriptor group 'mind' must be finite") after
        # all the expensive work. ``local_fit_ok`` records that the local fit failed.
        condition, fit_residual = 1.0e6, 50.0
    # Fit the MIND-only residual into a dense field and compute its independent
    # MIND-SSD after the affine plus local correction.
    if valid.sum() >= 6:
        h, w = mind_a.shape[:2]
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        x, y = xx / max(w - 1, 1), yy / max(h - 1, 1)
        dense_basis = np.stack((x, y, x*y, x*x, y*y, np.ones_like(x)), axis=-1)
        local_dx = np.sum(dense_basis * quadratic[:6], axis=-1)
        local_dy = np.sum(dense_basis * quadratic[6:], axis=-1)
        local_mind_a = np.stack([
            cv2.remap(mind_a[..., channel], (xx - local_dx).astype(np.float32),
                      (yy - local_dy).astype(np.float32),
                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            for channel in range(mind_a.shape[-1])
        ], axis=-1)
        local_valid = cv2.erode(common.astype(np.uint8),
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) > 0
    else:
        local_mind_a, local_valid = None, None
    stats = mind_ssd_stats(mind_a, mind_b, common_bool,
                           mind_a_local=local_mind_a, overlap_mask_local=local_valid)

    local_fit_ok = bool(valid.sum() >= 6) and bool(np.isfinite(quadratic).all())
    quadratic = np.nan_to_num(np.asarray(quadratic, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    condition = float(min(condition, 1.0e6)) if np.isfinite(condition) else 1.0e6
    fit_residual = float(min(fit_residual, 50.0)) if np.isfinite(fit_residual) else 50.0
    ssd_before = _finite_or(stats.get("after_affine_mean_ssd"), 1.0)
    ssd_after = _finite_or(stats.get("after_local_mean_ssd"), ssd_before)

    height, width = mind_a.shape[:2]

    def _safe_fov(name: object) -> int:
        s = str(name)
        if "fov" in s.lower():
            try:
                return int(s.lower().rsplit("fov", 1)[-1])
            except ValueError:
                pass
        # No digit fallback: image indices in file names (e.g. "..._S01_3") used to be
        # read as FOV labels 1-4 and leaked into the descriptor position group.
        return 0

    features = {
        "mind_quadratic_coefficients": quadratic,
        "mind_ssd_before": ssd_before,
        "mind_ssd_after": ssd_after,
        "overlap_mask": common,
        "fov_a": _safe_fov(row.get("img_A", "")),
        "fov_b": _safe_fov(row.get("img_B", "")),
        "n_inliers": int(float(row.get("n_inliers", 0))),
        "inlier_spread": float(row.get("inlier_spread", 0.0)),
        "overlap_fraction": float(row.get("overlap_fraction", 0.0)),
        "fit_residual": fit_residual,
        "valid_point_count": int(valid.sum()),
        "condition_number": condition,
        "disc_dx_norm": float(row.get("disc_dx_norm", 0.0)),
        "laterality_val": float(row.get("laterality_val", 0.0)),
    }
    descriptor_affine = np.asarray(affine, dtype=np.float64).copy()
    descriptor_affine[:, 2] *= (width - 1) / max(image_a.shape[1] - 1, 1)
    descriptor = build_descriptor({**features, "affine_matrix": descriptor_affine,
                                    "image_shape": (height, width)})
    descriptor["local_fit_ok"] = local_fit_ok
    if residual_coefficients is None:
        return descriptor, common, {}

    # Compare the RetinaRegNet displacement on the same normalized fixed frame.
    image_h, image_w = warped_a.shape[:2]
    yy_image, xx_image = np.mgrid[:image_h, :image_w].astype(np.float32)
    scale_to_model = (registration_size - 1) / max(image_w - 1, 1)
    target_model = np.column_stack((xx_image.ravel() * scale_to_model,
                                    yy_image.ravel() * scale_to_model))
    source_model, _ = _invert_polynomial(np.asarray(residual_coefficients), target_model)
    scale_to_image = (image_w - 1) / max(registration_size - 1, 1)
    map_x = (source_model[:, 0].reshape(image_h, image_w) * scale_to_image).astype(np.float32)
    map_y = (source_model[:, 1].reshape(image_h, image_w) * scale_to_image).astype(np.float32)
    # ``warped_a`` is the image after the SIFT affine. Applying inverse residual
    # coordinates to it yields the affine-plus-RetinaRegNet result in B's frame.
    retina_warped = cv2.remap(
        warped_a, map_x, map_y,
        cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
    )
    retina_mask = cv2.remap(
        warped_mask, map_x, map_y,
        cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
    )
    retina_mind_a, retina_valid = _compute_mind_for_quality(retina_warped, retina_mask)
    retina_common = (retina_valid > 0) & common_bool
    model_stats = mind_ssd_stats(
        mind_a, mind_b, common_bool,
        mind_a_local=retina_mind_a,
        overlap_mask_local=retina_common,
    )
    vessel_metrics = _vessel_alignment_metrics(warped_a, warped_mask, image_b, mask_b,
                                                retina_warped, retina_mask)
    high_confidence = valid & (confidence >= 0.5)
    if high_confidence.any():
        grid_x, grid_y = grid[:, 0], grid[:, 1]
        grid_basis = np.column_stack((grid_x, grid_y, grid_x * grid_y,
                                      grid_x**2, grid_y**2, np.ones(len(grid))))
        mind_vectors = np.column_stack((grid_basis @ quadratic[:6], grid_basis @ quadratic[6:]))
        model_points = grid * (registration_size - 1)
        residual_vectors = evaluate_polynomial(residual_coefficients, model_points) - model_points
        residual_vectors *= (w - 1) / max(registration_size - 1, 1)
        disagreement = np.linalg.norm(mind_vectors[high_confidence] - residual_vectors[high_confidence], axis=1)
        cross_method = {
            "cross_method_high_confidence_points": int(high_confidence.sum()),
            "cross_method_mean_disagreement_px": float(disagreement.mean()),
            "cross_method_agreement": bool(float(np.median(disagreement)) <= 3.0),
        }
    else:
        cross_method = {
            "cross_method_high_confidence_points": 0,
            "cross_method_mean_disagreement_px": float("nan"),
            "cross_method_agreement": "not_assessable",
        }
    return descriptor, common, {**model_stats, **vessel_metrics, **cross_method}


def run_valid_pairs(
    pair_csv: str | Path = DEFAULT_PAIR_CSV,
    inventory_csv: str | Path = DEFAULT_INVENTORY_CSV,
    output_csv: str | Path = DEFAULT_REGISTRATION_CSV,
    *,
    script_path: str | Path = REGISTRATION_SCRIPT,
    runner=None,
    registration_size: int = PAIR_WORK_SIZE,
    sift_working_size: int = 768,
    limit: int | None = None,
    start: int = 1,
    end: int | None = None,
    pair_ids: set[str] | None = None,
    runner_kwargs: Mapping[str, object] | None = None,
    run_reverse_checks: bool = False,
    run_chain_checks: bool = True,
    train_patients: set[str] | None = None,
    distribution_config: str | Path | None = None,
) -> list[dict[str, object]]:
    """Register each accepted pair and save per-entry integrity evidence.

    RetinaRegNet's current ``register_image_pair(fixed, moving, ...)`` returns
    a 20-value cubic full moving-to-fixed warp. Pair order is therefore passed
    as fixed=B, moving=A. Rows remain in the report even when registration or
    an integrity level fails.
    """
    if start < 1:
        raise ValueError("start must be >= 1 (pair positions are 1-based)")
    if end is not None and end < start:
        raise ValueError("end must be >= start")
    pairs, image_paths = _read_valid_pairs(pair_csv, inventory_csv)
    if pair_ids is not None:
        pairs = [row for row in pairs if row.get("pair_id") in pair_ids]
    # Slice by 1-based positions in the accepted pair list. The range is
    # inclusive so sequential batches can be written as 1-100, 101-200, etc.
    pairs = pairs[start - 1:end]
    if limit is not None:
        pairs = pairs[:limit]
    if runner is None:
        runner = _load_retinaregnet_runner(script_path)
    kwargs = dict(runner_kwargs or {})
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Keep previous batches so interruption/restart does not discard completed
    # work. A repeated pair ID is refreshed with its newest result.
    accumulated: dict[str, dict[str, object]] = {}
    if output_path.exists():
        try:
            for old_row in _read_registration_report(output_path):
                old_id = old_row.get("pair_id", "")
                if old_id:
                    accumulated[str(old_id)] = old_row
        except (OSError, csv.Error):
            accumulated = {}
    results: list[dict[str, object]] = []

    for index, row in enumerate(pairs, start=1):
        pair_id = row.get("pair_id", f"pair_{start + index - 1:06d}")
        path_a, path_b = image_paths[row["img_A"]], image_paths[row["img_B"]]
        result: dict[str, object] = {
            "pair_id": pair_id, "img_A": row["img_A"], "img_B": row["img_B"],
            "patient": row.get("patient", ""), "eye": row.get("eye", ""),
            "pair_type": row.get("pair_type", ""), "overlap_bin": row.get("overlap_bin", ""),
            "registration_backend": Path(script_path).name if runner_kwargs is not None or runner is not None else "retinaregnet",
            "status": "failed", "error": "", "level1_ok": False, "level2_ok": False,
            "level3_ok": False, "level4_ok": False, "level5_ok": "not_run",
        }
        try:
            raw_affine = _parse_affine(row.get("affine_matrix", ""), sift_working_size, registration_size)
            image_a, mask_a = preprocess_image(path_a, working_size=(registration_size, registration_size))
            image_b, mask_b = preprocess_image(path_b, working_size=(registration_size, registration_size))
            affine_mask = cv2.warpAffine(mask_a, raw_affine, (registration_size, registration_size),
                                         flags=cv2.INTER_NEAREST)
            overlap = ((affine_mask > 0) & (mask_b > 0)).astype(np.uint8) * 255
            if overlap.sum() == 0:
                raise ValueError("SIFT affine has no FOV-mask overlap")
            # Core wrapper returns fixed-to-moving coefficients in original
            # pixel frames. Convert once to the shared moving-to-fixed square frame.
            core_result = runner(
                str(path_b), str(path_a), img_size=registration_size,
                return_matches=True, **kwargs,
            )
            if isinstance(core_result, tuple) and len(core_result) == 2:
                raw_coefficients, match_details = core_result
            else:
                raw_coefficients, match_details = core_result, {}
            core_coefficients = np.asarray(raw_coefficients, dtype=np.float64).reshape(-1)
            coefficients, conversion_diagnostics = core_to_moving_to_fixed(
                core_coefficients, str(path_b), str(path_a), registration_size,
                mask_loader=lambda image_path: preprocess_image(
                    image_path, working_size=(registration_size, registration_size)
                )[1],
                # This converter estimates the inverse on the overlapping retinal
                # grid and returns diagnostics separately. Match-point keywords
                # belong to a newer API and are not supported by this version.
                return_diagnostics=True,
            )
            conversion_diagnostics["forward_folded"] = (
                conversion_diagnostics["min_jacobian_det"] <= 0
            )
            if "match_count" in match_details:
                conversion_diagnostics["runner_match_count"] = int(match_details["match_count"])
            result.update(conversion_diagnostics)
            result["retinaregnet_coefficients"] = coefficients.tolist()
            result["affine_matrix"] = raw_affine.tolist()
            report = validate_registration_integrity(coefficients, raw_affine, overlap)
            result.update({key: value for key, value in report.items() if key != "residual_coefficients"})
            result["residual_coefficients"] = report.get("residual_coefficients", [])
            result["level1_ok"] = bool(report["finite_coefficients"] and report["coefficient_length_ok"] and report["conversion_ok"])
            result["conversion_refit_ok"] = bool(
                conversion_diagnostics["refit_mean_px"] <= 1.0
                and conversion_diagnostics["refit_p95_px"] <= 3.0
            )
            result["conversion_refit_mean_limit_px"] = 1.0
            result["conversion_refit_p95_limit_px"] = 3.0
            result["conversion_refit_gate_note"] = "provisional_starting_point_pending_20_30_pair_calibration"
            result["level2_ok"] = bool(
                                        not conversion_diagnostics["forward_folded"]
                                        and result["conversion_refit_ok"]
                                        and report["positive_jacobian"] and report["sensible_local_scale"]
                                        and report["invertible"] and not report["extrapolation_risky"])
            result["retinaregnet_match_count"] = None  # Not returned by this API.
            result["retinaregnet_correspondence_diagnostics"] = "not_exposed_by_register_image_pair"
            result["sift_inlier_count"] = int(float(row.get("n_inliers", 0)))
            result["sift_inlier_spread"] = float(row.get("inlier_spread", 0.0))

            if run_reverse_checks:
                reverse_coefficients = np.asarray(
                    runner(str(path_a), str(path_b), img_size=registration_size, **kwargs),
                    dtype=np.float64,
                ).reshape(-1)
                fixed_points = _sample_mask_grid(overlap, n=25)
                source_points = (np.linalg.inv(np.vstack((raw_affine, [0, 0, 1]))
                                               ) @ np.column_stack((fixed_points, np.ones(len(fixed_points)))).T).T[:, :2]
                forward_points = evaluate_polynomial(coefficients, source_points)
                roundtrip = evaluate_polynomial(reverse_coefficients, forward_points)
                reverse_error = np.linalg.norm(roundtrip - source_points, axis=1)
                result["reverse_coefficients"] = reverse_coefficients.tolist()
                result["inverse_consistency_mean_px"] = float(reverse_error.mean()) if len(reverse_error) else float("inf")
                result["inverse_consistency_max_px"] = float(reverse_error.max()) if len(reverse_error) else float("inf")
                result["level5_inverse_ok"] = bool(np.isfinite(reverse_error).all()
                                                   and result["inverse_consistency_max_px"] <= 3.0)
            else:
                result["level5_inverse_ok"] = "not_run"

            descriptor, mind_overlap, quality_metrics = _pair_mind_features(
                path_a, path_b,
                _parse_affine(row.get("affine_matrix", ""), sift_working_size, registration_size),
                row, report["residual_coefficients"], registration_size,
            )
            result["descriptor"] = descriptor
            result.update(quality_metrics)
            result["mind_valid_overlap_pixels"] = int((mind_overlap > 0).sum())
            raw_confidence = descriptor.get("raw_groups", descriptor["groups"]).get("confidence", [])
            fit_error = float(raw_confidence[3]) if len(raw_confidence) > 3 else float("inf")
            valid_points = int(raw_confidence[4]) if len(raw_confidence) > 4 else 0
            fit_condition = float(raw_confidence[5]) if len(raw_confidence) > 5 else float("inf")
            result["level3_ok"] = bool(
                result["sift_inlier_count"] >= 20
                and result["sift_inlier_spread"] >= 0.01
                and valid_points >= 20
                and np.isfinite(fit_error)
                and np.isfinite(fit_condition)
                and fit_condition <= 1e4
                and descriptor["version"] == DESCRIPTOR_VERSION
            )
            # Level 4 image-based vessel topology and inverse/chain comparisons
            # are computed by validate_alignment_quality/run_consistency_checks.
            # Keep them explicitly pending when the optional checks are disabled.
            mind_improved = float(result.get("after_local_mean_ssd", np.inf)) <= float(result.get("after_affine_mean_ssd", -np.inf))
            vessel_dice_ok = float(result.get("vessel_dice_after_residual", -np.inf)) >= float(result.get("vessel_dice_after_affine", np.inf)) - 1e-6
            centerline_ok = float(result.get("centerline_distance_after_residual_px", np.inf)) <= float(result.get("centerline_distance_after_affine_px", -np.inf)) + 1e-6
            topology_ok = float(result.get("branch_point_change_fraction", np.inf)) <= 0.25
            result["level4_ok"] = bool(mind_improved and vessel_dice_ok and centerline_ok and topology_ok)
            result["level4_mind_ok"] = mind_improved
            result["level4_vessel_ok"] = vessel_dice_ok and centerline_ok
            result["level4_topology_ok"] = topology_ok
            if quality_metrics["cross_method_high_confidence_points"]:
                result["level5_cross_method_ok"] = quality_metrics["cross_method_agreement"]
            else:
                result["level5_cross_method_ok"] = "not_assessable"
            result["status"] = "registered"
        except Exception as exc:  # Preserve failed pair and a readable reason.
            result["error"] = f"{type(exc).__name__}: {exc}"
        results.append(result)
        print(f"Registered {start + index - 1}: {pair_id} ({result['status']})", flush=True)
        if index % 10 == 0 or index == len(pairs):
            accumulated.update({str(item["pair_id"]): item for item in results})
            _write_registration_report(list(accumulated.values()), output_path)

    accumulated.update({str(item["pair_id"]): item for item in results})
    all_results = list(accumulated.values())
    if train_patients:
        config_path = Path(distribution_config) if distribution_config else output_path.with_suffix(".distribution.json")
        config = _fit_library_distribution_checks(all_results, train_patients)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        _apply_library_distribution_checks(all_results, config=config)
    if run_chain_checks:
        _apply_chain_consistency_checks(all_results)
    _write_registration_report(all_results, output_path)
    return results


def _apply_chain_consistency_checks(results: list[dict[str, object]], max_error_px: float = 5.0) -> None:
    """Compare A->B->C with A->C for complete same-eye registration triplets."""
    by_eye: dict[str, list[dict[str, object]]] = {}
    for row in results:
        if row.get("status") == "registered" and "retinaregnet_coefficients" in row:
            by_eye.setdefault(str(row.get("eye", "")), []).append(row)
    pair_lookup: dict[frozenset[str], dict[str, object]] = {}
    for rows in by_eye.values():
        for row in rows:
            pair_lookup[frozenset((str(row["img_A"]), str(row["img_B"]))) ] = row
    pair_errors: dict[str, list[float]] = {}

    def transform(source: str, target: str, points: np.ndarray) -> np.ndarray | None:
        row = pair_lookup.get(frozenset((source, target)))
        if row is None:
            return None
        coefficients = np.asarray(row["retinaregnet_coefficients"], dtype=np.float64)
        if str(row["img_A"]) == source and str(row["img_B"]) == target:
            return evaluate_polynomial(coefficients, points)
        inverted, errors = _invert_polynomial(coefficients, points)
        if not np.isfinite(errors).all() or float(errors.max(initial=0.0)) > 3.0:
            return None
        return inverted

    def inside_fov(points: np.ndarray) -> np.ndarray:
        center = (PAIR_WORK_SIZE - 1) / 2.0
        radius = 0.47 * PAIR_WORK_SIZE
        return np.sum((points - center) ** 2, axis=1) <= radius * radius

    def affine_transform(row: Mapping[str, object], points: np.ndarray) -> np.ndarray:
        affine = np.asarray(row["affine_matrix"], dtype=np.float64)
        return points @ affine[:, :2].T + affine[:, 2]

    for eye_rows in by_eye.values():
        image_ids = sorted({str(row["img_A"]) for row in eye_rows} | {str(row["img_B"]) for row in eye_rows})
        sample_axis = np.linspace(0.2, 0.8, 5) * (PAIR_WORK_SIZE - 1)
        xx, yy = np.meshgrid(sample_axis, sample_axis)
        points = np.column_stack((xx.ravel(), yy.ravel()))
        for a, b, c in itertools.combinations(image_ids, 3):
            if any(frozenset(pair) not in pair_lookup for pair in ((a, b), (b, c), (a, c))):
                continue
            ab = transform(a, b, points)
            if ab is None:
                continue
            bc = transform(b, c, ab)
            ac = transform(a, c, points)
            if bc is None or ac is None:
                continue
            row_ab = pair_lookup[frozenset((a, b))]
            row_bc = pair_lookup[frozenset((b, c))]
            row_ac = pair_lookup[frozenset((a, c))]
            fov_overlap = (inside_fov(points)
                           & inside_fov(affine_transform(row_ab, points))
                           & inside_fov(ab)
                           & inside_fov(affine_transform(row_bc, ab))
                           & inside_fov(bc)
                           & inside_fov(affine_transform(row_ac, points))
                           & inside_fov(ac))
            if not fov_overlap.any():
                continue
            errors = np.linalg.norm(bc[fov_overlap] - ac[fov_overlap], axis=1)
            triplet_max = float(errors.max(initial=0.0))
            for pair in ((a, b), (b, c), (a, c)):
                row = pair_lookup[frozenset(pair)]
                pair_errors.setdefault(str(row["pair_id"]), []).append(triplet_max)

    for rows in results:
        values = pair_errors.get(str(rows.get("pair_id")), [])
        rows["chain_triplet_count"] = len(values)
        rows["chain_consistency_max_px"] = float(max(values)) if values else float("nan")
        rows["level5_chain_ok"] = bool(max(values) <= max_error_px) if values else "not_assessable"
        reverse_ok = rows.get("level5_inverse_ok")
        cross_ok = rows.get("level5_cross_method_ok", "not_assessable")
        rows["level5_ok"] = bool(rows["level5_chain_ok"] is not False
                                  and reverse_ok is not False
                                  and cross_ok is not False)


def _fit_library_distribution_checks(
    results: list[dict[str, object]], train_patients: set[str], mad_limit: float = 4.5,
) -> dict[str, object]:
    """Fit distribution limits using training-patient rows only."""
    training = [r for r in results if str(r.get("patient", "")) in train_patients]
    maxima = np.asarray([r.get("residual_max_px", np.nan) for r in training], dtype=np.float64)
    finite = maxima[np.isfinite(maxima)]
    threshold = float(np.percentile(finite, 99)) if finite.size else float("inf")
    groups: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in training:
        if "residual_coefficients" not in row:
            continue
        groups.setdefault((str(row.get("overlap_bin", "")), str(row.get("eye", ""))), []).append(row)
    fitted: dict[str, object] = {"version": 1, "train_patients": sorted(train_patients),
                                "mad_limit": mad_limit, "residual_p99_threshold_px": threshold,
                                "strata": {}}
    strata = fitted["strata"]
    for key, group_rows in groups.items():
        matrices = [np.asarray(r["residual_coefficients"], dtype=np.float64) for r in group_rows]
        if not matrices or len({m.shape for m in matrices}) != 1:
            continue
        matrix = np.stack(matrices)
        median = np.median(matrix, axis=0)
        mad = np.median(np.abs(matrix - median), axis=0)
        scale = np.maximum(1.4826 * mad, 1e-10)
        z_scores = np.abs(matrix - median) / scale
        strata["|".join(key)] = {"median": median.tolist(), "scale": scale.tolist()}
    return fitted


def _apply_library_distribution_checks(
    results: list[dict[str, object]], mad_limit: float = 4.5,
    config: Mapping[str, object] | None = None,
) -> None:
    """Apply frozen train-fitted p99 and stratified MAD thresholds."""
    if config is None:
        config = _fit_library_distribution_checks(results, {str(r.get("patient", "")) for r in results}, mad_limit)
    threshold = float(config.get("residual_p99_threshold_px", float("inf")))
    frozen_strata = config.get("strata", {})
    for row in results:
        row["residual_p99_threshold_px"] = threshold
        row["residual_magnitude_ok"] = bool(float(row.get("residual_max_px", np.inf)) <= threshold)
        key = f"{row.get('overlap_bin', '')}|{row.get('eye', '')}"
        params = frozen_strata.get(key) if isinstance(frozen_strata, Mapping) else None
        if params is None or "residual_coefficients" not in row:
            row["coefficient_robust_z_max"] = float("nan")
            row["coefficient_outlier"] = False
            continue
        vector = np.asarray(row["residual_coefficients"], dtype=np.float64)
        median = np.asarray(params["median"], dtype=np.float64)
        scale = np.asarray(params["scale"], dtype=np.float64)
        if vector.shape != median.shape or vector.shape != scale.shape:
            row["coefficient_robust_z_max"] = float("nan")
            row["coefficient_outlier"] = False
            continue
        z = np.abs(vector - median) / np.maximum(scale, 1e-10)
        row["coefficient_robust_z_max"] = float(z.max(initial=0.0))
        row["coefficient_outlier"] = bool((z > float(config.get("mad_limit", mad_limit))).any())


def _write_registration_report(results: Sequence[Mapping[str, object]], output_path: Path) -> None:
    fields = sorted({key for row in results for key, value in row.items()
                     if not isinstance(value, (dict, list, tuple, np.ndarray))})
    json_fields = {key for row in results for key, value in row.items()
                   if isinstance(value, (dict, list, tuple, np.ndarray))}
    fields.extend(sorted(json_fields))
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in results:
            writer.writerow({key: json.dumps(value, separators=(",", ":"))
                             if isinstance(value, (dict, list, tuple, np.ndarray)) else value
                             for key, value in row.items()})


def _read_registration_report(report_path: Path) -> list[dict[str, object]]:
    """Load a prior report and restore fields needed by cohort checks."""
    json_fields = {
        "descriptor", "affine_matrix", "residual_coefficients",
        "retinaregnet_coefficients", "reverse_coefficients",
    }
    bool_fields = {
        "finite_coefficients", "coefficient_length_ok", "conversion_ok",
        "ok", "forward_folded", "extrapolation_risky", "invertible",
        "positive_jacobian", "sensible_local_scale", "level1_ok",
        "level2_ok", "level3_ok", "level4_ok", "level4_mind_ok",
        "level4_vessel_ok", "level4_topology_ok", "level5_inverse_ok",
        "level5_cross_method_ok", "level5_chain_ok", "level5_ok",
        "conversion_refit_ok", "residual_magnitude_ok", "coefficient_outlier",
    }
    rows: list[dict[str, object]] = []
    with report_path.open(newline="", encoding="utf-8-sig") as handle:
        for raw in csv.DictReader(handle):
            row: dict[str, object] = dict(raw)
            for key in json_fields:
                value = row.get(key)
                if value:
                    try:
                        row[key] = json.loads(value)
                    except (TypeError, json.JSONDecodeError):
                        pass
            for key in bool_fields:
                value = row.get(key)
                if isinstance(value, str) and value.lower() in {"true", "false"}:
                    row[key] = value.lower() == "true"
            numeric_fields = {
                "residual_max_px", "chain_consistency_max_px", "inverse_consistency_max_px",
                "inverse_consistency_mean_px", "residual_mean_px", "residual_p99_threshold_px",
            }
            for key in numeric_fields:
                value = row.get(key)
                if isinstance(value, str) and value:
                    try:
                        row[key] = float(value)
                    except ValueError:
                        pass
            for key in ("chain_triplet_count",):
                value = row.get(key)
                if isinstance(value, str) and value:
                    try:
                        row[key] = int(value)
                    except ValueError:
                        pass
            rows.append(row)
    return rows


def build_library_from_valid_pairs(
    train_patients: set[str],
    *,
    pair_csv: str | Path = DEFAULT_PAIR_CSV,
    inventory_csv: str | Path = DEFAULT_INVENTORY_CSV,
    integrity_csv: str | Path = DEFAULT_REGISTRATION_CSV,
    library_json: str | Path = DEFAULT_LIBRARY_JSON,
    quality_threshold: float | None = None,
    **registration_options: object,
) -> list[dict[str, object]]:
    """Register accepted pairs, enforce patient split, then save train library.

    Integrity failures remain in the CSV audit report but are excluded from
    the retrieval library. Patient split is required to prevent leakage.
    """
    if not train_patients:
        raise ValueError("train_patients must be an explicit non-empty patient split")
    registration_options.setdefault("run_reverse_checks", True)
    registration_options["train_patients"] = train_patients
    results = run_valid_pairs(pair_csv, inventory_csv, integrity_csv, **registration_options)
    train_rows = []
    pairs, image_paths = _read_valid_pairs(pair_csv, inventory_csv)
    pair_by_id = {str(p.get("pair_id", "")): p for p in pairs}
    for row in results:
        if row.get("patient") not in train_patients:
            continue
        if (row.get("status") != "registered" or not row.get("level1_ok")
                or not row.get("level2_ok") or not row.get("level3_ok")
                or not row.get("level4_ok") or row.get("residual_magnitude_ok") is False
                or row.get("coefficient_outlier") is True or row.get("level5_chain_ok") is False):
            continue
        if row.get("level5_inverse_ok") is False or row.get("level5_cross_method_ok") is False:
            continue
        pair = pair_by_id.get(str(row.get("pair_id", "")))
        if pair is None: continue
        try:
            im, mm = preprocess_image(image_paths[row["img_A"]], working_size=(512,512))
            jf, mf = preprocess_image(image_paths[row["img_B"]], working_size=(512,512))
            mind_m, valid_m = _compute_mind_for_quality(im, mm)
            mind_f, valid_f = _compute_mind_for_quality(jf, mf)
            sm, sf = build_image_signature(mind_m, valid_m), build_image_signature(mind_f, valid_f)
            kp_m, desc_m = cv2.SIFT_create(nfeatures=3000).detectAndCompute(im, mm)
            kp_f, desc_f = cv2.SIFT_create(nfeatures=3000).detectAndCompute(jf, mf)
            candidates=[]
            if desc_m is not None and desc_f is not None and len(desc_m)>=2 and len(desc_f)>=2:
                for a,b in cv2.BFMatcher().knnMatch(desc_m,desc_f,k=2):
                    if a.distance < 0.75*b.distance:
                        candidates.append((kp_m[a.queryIdx].pt,kp_f[a.trainIdx].pt,float(a.distance)))
            # Use FOV intersection in fixed coordinates, with affine scaled from 768 to 512.
            affine = _parse_affine(pair.get("affine_matrix", ""), 768, 512)
            warped_mask = cv2.warpAffine(mm, affine, (512, 512), flags=cv2.INTER_NEAREST)
            overlap = ((warped_mask > 0) & (mf > 0)).astype(np.uint8) * 255
            corr = deformation.filter_correspondences(candidates, affine, overlap)
            if len(corr) < 3:
                continue
            # The accepted RetinaRegNet polynomial defines the atlas field.
            # Invert its moving->fixed map on a fixed-frame grid, then store
            # fixed->moving canonical displacements for GPO initialization.
            coefficients = np.asarray(row["retinaregnet_coefficients"], dtype=float).reshape(-1)
            registration_size = int(registration_options.get("registration_size", PAIR_WORK_SIZE))
            to_model = (registration_size - 1) / 511.0
            to_work = 1.0 / to_model
            fov_pts = _sample_mask_grid(mf, n=32)
            moving_model, inverse_errors = _invert_polynomial(coefficients, fov_pts * to_model)
            moving_pts = moving_model * to_work
            ix = np.clip(np.rint(moving_pts[:, 0]).astype(int), 0, mm.shape[1] - 1)
            iy = np.clip(np.rint(moving_pts[:, 1]).astype(int), 0, mm.shape[0] - 1)
            keep = (inverse_errors <= 3.0) & (mm[iy, ix] > 0)
            fixed_pts, moving_pts = fov_pts[keep], moving_pts[keep]
            if len(fixed_pts) < 6:
                continue
            eye = pair.get("eye") or pair.get("laterality")
            frame_m = canonical_frame(im, mm, eye=eye)
            frame_f = canonical_frame(jf, mf, eye=eye)
            sm = build_image_signature(mind_m, valid_m, grid_shape=(4,4), canonical_frame=frame_m)
            sf = build_image_signature(mind_f, valid_f, grid_shape=(4,4), canonical_frame=frame_f)
            tps=deformation.fit_tps(fixed_pts,moving_pts,np.ones(len(fixed_pts)),lambda_bend=0.05,
                                   source_frame=frame_f,target_frame=frame_m)
            pts,disp,grid_valid=deformation.sample_displacement_grid(tps,mf,canonical_frame=frame_f)
            mapped_work=deformation.evaluate_tps(tps, fov_pts)
            mix=np.clip(np.rint(mapped_work).astype(int),[0,0],[mm.shape[1]-1,mm.shape[0]-1])
            mapped_valid=(mm[mix[:,1],mix[:,0]]>0)
            grid_valid &= mapped_valid
            residual=np.linalg.norm(deformation.evaluate_tps(tps,fixed_pts)-moving_pts,axis=1)
            confidence=float(np.clip((len(fixed_pts)/100)*np.exp(-np.median(residual)/20),0,1))
            if quality_threshold is not None and confidence<quality_threshold: continue
            entry=make_library_entry(image_id_m=row["img_A"],image_id_f=row["img_B"],patient=row["patient"],
                signature_m=sm,signature_f=sf,keypoints_m=[{"xy":k.pt,"orientation":k.angle} for k in kp_m or []],
                keypoints_f=[{"xy":k.pt,"orientation":k.angle} for k in kp_f or []],correspondences=corr,tps_params=tps,
                displacement_grid={"points":pts,"displacements":disp,"valid":grid_valid,"size":[32,32]},overlap_mask=overlap,
                confidence=confidence,metadata={key:row.get(key) for key in ("pair_id","img_A","img_B","eye","pair_type","overlap_bin")},
                canonical_frame_m=frame_m,canonical_frame_f=frame_f,
                descriptor=row.get("descriptor") if isinstance(row.get("descriptor"), Mapping) else None,
                retinaregnet_coefficients=row.get("retinaregnet_coefficients"))
            if (frame_m.get("disc_method") == "fallback" or frame_f.get("disc_method") == "fallback"
                    or float(frame_m.get("disc_confidence", 1.0)) < 0.55
                    or float(frame_f.get("disc_confidence", 1.0)) < 0.55):
                continue
            train_rows.append(entry)
        except Exception as exc:
            LOGGER.warning("Could not build TPS library entry for %s: %s", row.get("pair_id"), exc)
    library = train_rows
    path = Path(library_json)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"descriptor_version": DESCRIPTOR_VERSION, "entries": library}, indent=2),
                    encoding="utf-8")
    return library


def signature_distance(query_sig: Mapping[str, object], entry_sig: Mapping[str, object]) -> float:
    """Euclidean distance between same-layout signature vectors."""
    a, b = np.asarray(query_sig["vector"], float), np.asarray(entry_sig["vector"], float)
    if a.shape != b.shape:
        raise ValueError(f"signature vectors must have identical shapes, got {a.shape} and {b.shape}")
    return float(np.linalg.norm(a - b))


def _training_distance_scale(library: Sequence[Mapping[str, object]], max_pairs: int = 512) -> float:
    """Estimate a retrieval-distance bandwidth from training-library pairs only."""
    entries = [e for e in library if isinstance(e.get("descriptor"), Mapping)]
    if len(entries) >= 2:
        descriptors = [e["descriptor"] for e in entries]
        normalizer = fit_normalizer(descriptors)
        normalized = [apply_normalizer(d, normalizer) for d in descriptors]
        pairs = []
        n = len(entries)
        rng = np.random.default_rng(0)
        attempts = 0
        while len(pairs) < max_pairs and attempts < max_pairs * 20:
            i, j = rng.choice(n, size=2, replace=False)
            attempts += 1
            if str(entries[i].get("patient")) == str(entries[j].get("patient")):
                continue
            pairs.append(distance({"descriptor": normalized[i]}, {"descriptor": normalized[j]}))
        positive = [x for x in pairs if np.isfinite(x) and x > 0]
        if positive:
            return max(float(np.median(positive)), 1e-6)
    signatures = [e.get("pair_signature", e.get("signature")) for e in library]
    signatures = [s for s in signatures if isinstance(s, Mapping)]
    if len(signatures) >= 2:
        distances = [signature_distance(signatures[i], signatures[i + 1]) for i in range(len(signatures) - 1)]
        positive = [x for x in distances if np.isfinite(x) and x > 0]
        if positive:
            return max(float(np.median(positive)), 1e-6)
    return 1.0


def gpo_init_from_consensus(consensus_points: np.ndarray, consensus_displacements: np.ndarray,
                            control_node_xy: np.ndarray) -> np.ndarray:
    """Interpolate fixed-frame pixel consensus displacement at GPO node locations."""
    return deformation.evaluate_displacement_grid(consensus_points,consensus_displacements,control_node_xy)


def _points_from_labelme(value: str) -> dict[str, list[float]]:
    """Decode COph100 LabelMe JSON points into a dictionary mapping label to (x, y)."""
    payload = json.loads(value)
    points = {}
    for shape in payload.get("shapes", []):
        pts = shape.get("points")
        if pts:
            points[str(shape.get("label"))] = pts[0]
    return points


def _make_pair_library_entry(image_m, image_f, patient, image_id_m, image_id_f,
                             manual_src, manual_dst, metadata, keypoints_cap=500,
                             gates=None, calibration=False, use_cache=True,
                             cache_dir=None, use_flip=None):
    """Create one landmark-verified annotated-pair entry.

    Manual landmarks are used strictly to verify TRE and are never used in the
    correspondence filtering or the TPS fit.

    ``gates`` (see DEFAULT_GATES) decide which pairs are rejected. With
    ``calibration=True`` a failing gate is only *recorded* in
    ``metadata["registration_diag"]["gate_failures"]`` and processing continues,
    so TRE and the registration diagnostics exist for every pair that can be
    processed. Stages that cannot continue always raise ``PairRejected``.

    Every rejection carries the diagnostics collected so far (``exc.diag``).
    RetinaRegNet outputs are cached under ``cache_dir`` (``use_cache``).
    """
    try:
        from .process import denormalize_points
    except ImportError:
        from process import denormalize_points

    gates = resolve_gates(gates)
    flip_enabled = USE_FLIP if use_flip is None else bool(use_flip)
    sess_m, sess_f = metadata.get("session_m"), metadata.get("session_f")
    diag: dict[str, object] = {
        "image_id_m": str(image_id_m), "image_id_f": str(image_id_f), "patient": str(patient),
        "eye_id": metadata.get("eye_id"), "session_m": sess_m, "session_f": sess_f,
        "session_gap": abs(int(sess_f) - int(sess_m)) if sess_m is not None and sess_f is not None else None,
        "calibration": bool(calibration), "use_flip": flip_enabled,
        "frame_mode": FRAME_MODE,
        "gate_failures": [], "stage": "start",
        "cache_hit_forward": None, "cache_hit_reverse": None,
    }

    def _reject(reason: str, message: str):
        """Stop processing this pair."""
        diag["reject_reason"] = reason
        diag["message"] = message
        _record_library_rejection(image_id_m, image_id_f, reason, {"message": message[:300], "stage": diag["stage"]})
        raise PairRejected(reason, message, diag)

    def _gate(reason: str, message: str) -> None:
        """Stop unless in calibration mode (then only record the failure)."""
        diag["gate_failures"].append(reason)
        if not calibration:
            _reject(reason, message)

    # ---- preprocessing, canonical frames, disc gate (before any RetinaRegNet run) ----
    diag["stage"] = "preprocess"
    im, mm, meta_m = preprocess_image(image_m, working_size=(512, 512), return_metadata=True)
    jf, mf, meta_f = preprocess_image(image_f, working_size=(512, 512), return_metadata=True)
    canon_m = _make_canonical_frame(im, mm, eye=metadata.get("eye_id"), use_flip=flip_enabled)
    canon_f = _make_canonical_frame(jf, mf, eye=metadata.get("eye_id"), use_flip=flip_enabled)
    for tag, frame in (("m", canon_m), ("f", canon_f)):
        diag[f"disc_conf_{tag}"] = float(frame.get("disc_confidence", 0.0))
        diag[f"disc_method_{tag}"] = str(frame.get("disc_method"))
        diag[f"disc_scale_{tag}"] = float(frame.get("scale", 0.0))
        diag[f"laterality_{tag}"] = frame.get("laterality")
        diag[f"flip_{tag}"] = bool(frame.get("flip", False))
    min_conf = float(gates["disc_min_confidence"])
    disc_ok = (diag["disc_conf_m"] >= min_conf and diag["disc_conf_f"] >= min_conf
               and diag["disc_method_m"] != "fallback" and diag["disc_method_f"] != "fallback")
    diag["disc_ok"] = bool(disc_ok)
    if gates["disc_gate"] and not disc_ok:
        _gate("disc_gate", f"optic disc not reliably detected (conf m={diag['disc_conf_m']:.2f}, "
                           f"f={diag['disc_conf_f']:.2f}, method m={diag['disc_method_m']}, f={diag['disc_method_f']})")

    # ---- signatures, SIFT, coarse affine, overlap (cheap) ----
    diag["stage"] = "signatures_and_sift"
    mind_m, vm = _compute_mind_for_quality(im, mm)
    mind_f, vf = _compute_mind_for_quality(jf, mf)
    sig_m = build_image_signature(mind_m, vm, grid_shape=(4, 4), canonical_frame=canon_m)
    sig_f = build_image_signature(mind_f, vf, grid_shape=(4, 4), canonical_frame=canon_f)

    kpm, dsm = cv2.SIFT_create(nfeatures=2500).detectAndCompute(im, mm)
    kpf, dsf = cv2.SIFT_create(nfeatures=2500).detectAndCompute(jf, mf)
    candidates = []
    if dsm is not None and dsf is not None and len(dsm) >= 2 and len(dsf) >= 2:
        for a, b in cv2.BFMatcher().knnMatch(dsm, dsf, k=2):
            if a.distance < 0.75 * b.distance:
                candidates.append((kpm[a.queryIdx].pt, kpf[a.trainIdx].pt, float(a.distance)))
    vpm = extract_vessel_keypoints(im, mm, max_points=keypoints_cap)
    vpf = extract_vessel_keypoints(jf, mf, max_points=keypoints_cap)

    # Rescale manual points safely without mutating caller arrays
    src_size = metadata.get("source_size_m", (im.shape[1], im.shape[0]))
    dst_size = metadata.get("source_size_f", (jf.shape[1], jf.shape[0]))
    manual_src_scaled = np.asarray(manual_src, dtype=np.float64).copy() * np.array([
        511.0 / max(int(src_size[0]) - 1, 1), 511.0 / max(int(src_size[1]) - 1, 1)
    ])
    manual_dst_scaled = np.asarray(manual_dst, dtype=np.float64).copy() * np.array([
        511.0 / max(int(dst_size[0]) - 1, 1), 511.0 / max(int(dst_size[1]) - 1, 1)
    ])

    # Coarse SIFT affine (moving -> fixed): overlap mask and descriptor geometry
    coarse_affine, inliers = None, None
    if len(candidates) >= 3:
        c_src = np.float32([c[0] for c in candidates]).reshape(-1, 1, 2)
        c_dst = np.float32([c[1] for c in candidates]).reshape(-1, 1, 2)
        aff_est, inliers = cv2.estimateAffine2D(c_src, c_dst, ransacReprojThreshold=10.0)
        if aff_est is not None:
            coarse_affine = aff_est

    if coarse_affine is not None:
        warped_mm = cv2.warpAffine(mm, coarse_affine, (512, 512), flags=cv2.INTER_NEAREST)
        overlap = ((warped_mm > 0) & (mf > 0)).astype(np.uint8) * 255
    else:
        overlap = ((mm > 0) & (mf > 0)).astype(np.uint8) * 255

    sift_inlier_count = int(inliers.sum()) if coarse_affine is not None and inliers is not None else len(candidates)
    diag["n_sift_candidates"] = len(candidates)
    diag["sift_inliers"] = sift_inlier_count
    diag["coarse_affine_found"] = coarse_affine is not None
    diag["tre_identity_mean_px"] = float(np.linalg.norm(manual_src_scaled - manual_dst_scaled, axis=1).mean())
    if coarse_affine is not None:
        affine_pred = cv2.transform(manual_src_scaled.reshape(-1, 1, 2), coarse_affine).reshape(-1, 2)
        diag["tre_sift_affine_mean_px"] = float(np.linalg.norm(affine_pred - manual_dst_scaled, axis=1).mean())
    else:
        diag["tre_sift_affine_mean_px"] = None

    # (legacy) SIFT correspondence filter; its output is not used downstream
    try:
        deformation.filter_correspondences(
            candidates, affine=coarse_affine, overlap_mask=overlap, moving_mask=mm, mind_a=mind_m, mind_b=mind_f
        )
    except Exception as exc:
        diag["sift_filter_error"] = f"{type(exc).__name__}: {exc}"

    # ---- RetinaRegNet forward run (cached) ----
    diag["stage"] = "retinaregnet_forward"
    runner = _load_retinaregnet_runner()
    try:
        raw_model, model_matches, hit = _cached_retinareg_run(
            runner, image_f, image_m, img_size=512, use_cache=use_cache, cache_dir=cache_dir)
    except Exception as exc:
        # includes RetinaRegNet's own "too few RANSAC inliers" / "too few matches after filtering"
        _reject("retinareg_runner_failed", f"RetinaRegNet forward run failed: {exc}")
    diag["cache_hit_forward"] = hit

    diag["stage"] = "conversion_forward"
    try:
        model_coeffs, model_diagnostics = core_to_moving_to_fixed(
            raw_model, str(image_f), str(image_m), 512,
            mask_loader=lambda path: preprocess_image(path, working_size=(512, 512))[1],
            return_diagnostics=True,
        )
    except Exception as exc:
        _reject("conversion_error", f"forward RetinaRegNet conversion raised: {exc}")
    for key in ("refit_mean_px", "refit_p95_px", "refit_max_px", "min_jacobian_det", "n_points"):
        diag[f"conv_fwd_{key}"] = model_diagnostics.get(key)
    diag["conv_fwd_ok"] = bool(model_diagnostics.get("ok", False))
    if not _conversion_gate(model_diagnostics, gates):
        _gate("conversion_failed", f"RetinaRegNet conversion failed: {model_diagnostics}")

    # ---- RetinaRegNet reverse run (cached) ----
    diag["stage"] = "retinaregnet_reverse"
    try:
        reverse_raw, _reverse_matches, hit = _cached_retinareg_run(
            runner, image_m, image_f, img_size=512, use_cache=use_cache, cache_dir=cache_dir)
    except Exception as exc:
        _reject("retinareg_runner_failed", f"RetinaRegNet reverse run failed: {exc}")
    diag["cache_hit_reverse"] = hit

    diag["stage"] = "conversion_reverse"
    try:
        reverse_coeffs, reverse_diagnostics = core_to_moving_to_fixed(
            reverse_raw, str(image_m), str(image_f), 512,
            mask_loader=lambda path: preprocess_image(path, working_size=(512, 512))[1],
            return_diagnostics=True,
        )
    except Exception as exc:
        _reject("conversion_error", f"reverse RetinaRegNet conversion raised: {exc}")
    for key in ("refit_mean_px", "refit_p95_px", "refit_max_px", "min_jacobian_det", "n_points"):
        diag[f"conv_rev_{key}"] = reverse_diagnostics.get(key)
    diag["conv_rev_ok"] = bool(reverse_diagnostics.get("ok", False))
    if not _conversion_gate(reverse_diagnostics, gates):
        _gate("reverse_conversion_failed", f"Reverse RetinaRegNet conversion failed: {reverse_diagnostics}")

    # ---- forward/backward consistency on RetinaRegNet's own matches ----
    diag["stage"] = "cycle_consistency"
    fixed_match_pts = np.asarray(model_matches.get("fixed_points", []), dtype=float).reshape(-1, 2)
    moving_match_pts = np.asarray(model_matches.get("moving_points", []), dtype=float).reshape(-1, 2)
    fixed_match_pts *= np.array([511.0 / max(int(dst_size[0]) - 1, 1), 511.0 / max(int(dst_size[1]) - 1, 1)])
    moving_match_pts *= np.array([511.0 / max(int(src_size[0]) - 1, 1), 511.0 / max(int(src_size[1]) - 1, 1)])
    try:
        predicted_fixed = evaluate_polynomial(np.asarray(model_coeffs), moving_match_pts)
        matched_inverse_errors = np.linalg.norm(predicted_fixed - fixed_match_pts, axis=1)
        roundtrip_moving = evaluate_polynomial(np.asarray(reverse_coeffs), predicted_fixed)
        forward_backward_errors = np.linalg.norm(roundtrip_moving - moving_match_pts, axis=1)
    except Exception as exc:
        _reject("cycle_evaluation_error", f"could not evaluate the RetinaRegNet polynomials on its matches: {exc}")
    fb_finite = bool(len(forward_backward_errors)) and bool(np.isfinite(forward_backward_errors).all())
    fb_p95 = float(np.percentile(forward_backward_errors, 95)) if fb_finite else float("inf")
    diag["n_matches"] = int(len(forward_backward_errors))
    diag["cycle_p95_px"] = fb_p95
    diag["cycle_mean_px"] = float(forward_backward_errors.mean()) if fb_finite else float("inf")
    diag["inverse_consistency_mean_px"] = float(matched_inverse_errors.mean()) if len(matched_inverse_errors) and np.isfinite(matched_inverse_errors).all() else float("inf")
    cycle_limit = gates["cycle_p95_px"]
    if cycle_limit is not None and (not fb_finite or fb_p95 > float(cycle_limit)):
        LOGGER.warning("RetinaRegNet cycle consistency rejected pair %s-%s (p95=%.2f px > %.2f px)",
                       image_id_m, image_id_f, fb_p95, float(cycle_limit))
        _gate("forward_backward_consistency_p95",
              f"RetinaRegNet forward/backward consistency failed: p95={fb_p95:.2f} px")
    model_correspondences = [
        {"fixed": f.tolist(), "moving": m.tolist(), "forward_error_px": float(e), "roundtrip_error_px": float(be)}
        for f, m, e, be in zip(fixed_match_pts, moving_match_pts, matched_inverse_errors, forward_backward_errors)
    ]

    # ---- TPS from the RetinaRegNet warp sampled over the overlap ----
    diag["stage"] = "tps_fit"
    fixed_grid = _sample_mask_grid(mf, n=32)
    try:
        moving_grid, inverse_errors = _invert_polynomial(np.asarray(model_coeffs), fixed_grid)
    except Exception as exc:
        _reject("polynomial_inversion_error", f"RetinaRegNet polynomial could not be inverted: {exc}")
    mx = np.clip(np.rint(moving_grid[:, 0]).astype(int), 0, mm.shape[1] - 1)
    my = np.clip(np.rint(moving_grid[:, 1]).astype(int), 0, mm.shape[0] - 1)
    model_valid = (inverse_errors <= 3.0) & (mm[my, mx] > 0)
    model_fixed_pts, model_moving_pts = fixed_grid[model_valid], moving_grid[model_valid]
    valid_sample_ratio = float(model_valid.sum() / max(len(fixed_grid), 1))
    diag["valid_sample_ratio"] = valid_sample_ratio
    diag["n_overlap_samples"] = int(len(model_fixed_pts))
    if len(model_fixed_pts) < int(gates["min_overlap_samples"]):
        _reject("insufficient_overlap_samples", "RetinaRegNet warp has too few valid overlap samples")
    try:
        tps_features = deformation.fit_tps(
            model_fixed_pts, model_moving_pts, np.ones(len(model_fixed_pts)), lambda_bend=0.05,
            source_frame=canon_f, target_frame=canon_m,
        )
    except Exception as exc:
        _reject("tps_fit_error", f"TPS fit failed: {exc}")

    # ---- UNBIASED TRE VERIFICATION on the manual landmarks ----
    diag["stage"] = "tps_verification"
    landmarks_eval = list(zip(manual_dst_scaled, manual_src_scaled))
    disc_diameter = max(float(canon_f.get("scale", 1.0)), 1.0)
    if gates.get("tre_mean_limit_px") is not None:
        mean_lim = float(gates["tre_mean_limit_px"])
        max_lim = float(gates["tre_max_limit_px"]) if gates.get("tre_max_limit_px") is not None else 2.0 * mean_lim
    else:
        mean_lim = float(gates["tre_mean_rel"]) * disc_diameter
        max_lim = float(gates["tre_max_rel"]) * disc_diameter
    try:
        verification = deformation.verify_tps(
            tps_features, landmarks_eval, overlap_mask=mf,
            mean_tre_limit=mean_lim, max_tre_limit=max_lim,
        )
    except Exception as exc:
        _reject("tps_verify_error", f"TPS verification failed to run: {exc}")
    diag.update({
        "tre_mean_px": verification.get("tre_mean"), "tre_max_px": verification.get("tre_max"),
        "lolo_tre_mean_px": verification.get("lolo_tre_mean"),
        "tre_mean_limit_px": mean_lim, "tre_max_limit_px": max_lim,
        "tre_mean_rel_disc": float(verification["tre_mean"]) / disc_diameter,
        "tps_min_jacobian_det": verification.get("min_jacobian_det"),
        "tps_jacobian_positive": verification.get("jacobian_positive"),
        "bending_energy": verification.get("bending_energy"),
        "landmark_count": verification.get("landmark_count"),
        "verification_passed": bool(verification.get("passed", False)),
    })
    if not verification["passed"]:
        _gate("tps_verification_failed", f"TPS verification failed: {verification}")

    # Confidence relative to the TRE limit in force (>= 0.5 for any verified pair)
    rel_tre = float(verification["tre_mean"]) / max(mean_lim, 1e-3)
    confidence = float(np.clip(1.0 / (1.0 + rel_tre), 0.0, 1.0))

    # ---- stored field (verification landmarks never enter the warp) ----
    diag["stage"] = "field_sampling"
    stored_tps = tps_features
    points, disp, grid_valid = deformation.sample_displacement_grid(stored_tps, mf, canonical_frame=canon_f)
    sampled_moving_pixels = denormalize_points(points + disp, canon_m)
    sample_x = np.clip(np.rint(sampled_moving_pixels[:, 0]).astype(int), 0, mm.shape[1] - 1)
    sample_y = np.clip(np.rint(sampled_moving_pixels[:, 1]).astype(int), 0, mm.shape[0] - 1)
    grid_valid &= mm[sample_y, sample_x] > 0

    # ---- pair-level descriptor (finite sentinels instead of failing) ----
    diag["stage"] = "descriptor"
    lat_f = canon_f.get("laterality")
    descriptor_row = {
        "img_A": image_id_m, "img_B": image_id_f,
        "n_inliers": sift_inlier_count,
        "inlier_spread": float(np.std(np.asarray([c[0] for c in candidates]), axis=0).mean() / 512.0) if candidates else 0.0,
        "overlap_fraction": float((overlap > 0).sum()) / max(float((mf > 0).sum()), 1.0),
        "disc_dx_norm": float((np.asarray(canon_f["center"])[0] - np.asarray(canon_f["fov_center"])[0]) / max(float(canon_f["fov_radius"]), 1.0)),
        # laterality is a heuristic guess: do not let it steer retrieval while the flip is off
        "laterality_val": ((1.0 if lat_f == "OD" else (-1.0 if lat_f == "OS" else 0.0)) if flip_enabled else 0.0),
    }
    try:
        desc, _, _ = _pair_mind_features(
            image_m, image_f, coarse_affine if coarse_affine is not None else np.eye(2, 3),
            descriptor_row, registration_size=512,
        )
    except Exception as exc:
        _reject("descriptor_failed", f"pair descriptor failed: {type(exc).__name__}: {exc}")
    diag["descriptor_local_fit_ok"] = bool(desc.get("local_fit_ok", True))
    diag["stage"] = "done"

    return make_library_entry(
        image_id_m=image_id_m,
        image_id_f=image_id_f,
        patient=patient,
        signature_m=sig_m,
        signature_f=sig_f,
        keypoints_m=vpm,
        keypoints_f=vpf,
        correspondences=model_correspondences,
        tps_params=stored_tps,
        displacement_grid={"points": points, "displacements": disp, "valid": grid_valid, "size": [32, 32]},
        overlap_mask=overlap,
        confidence=confidence,
        metadata={
            **metadata,
            "preprocess_m": meta_m,
            "preprocess_f": meta_f,
            "tre_mean": verification["tre_mean"],
            "tre_max": verification["tre_max"],
            "lolo_tre_mean": verification["lolo_tre_mean"],
            "jacobian_positive": verification["jacobian_positive"],
            "retinaregnet_match_count": len(model_correspondences),
            "sift_inlier_count": sift_inlier_count,
            "retinaregnet_inverse_consistency_mean_px": diag["inverse_consistency_mean_px"],
            "retinaregnet_inverse_consistency_max_px": float(matched_inverse_errors.max()) if len(matched_inverse_errors) else float("inf"),
            "retinaregnet_forward_backward_mean_px": diag["cycle_mean_px"],
            "retinaregnet_forward_backward_p95_px": fb_p95,
            "registration_diag": dict(diag),
        },
        canonical_frame_m=canon_m,
        canonical_frame_f=canon_f,
        verification=verification,
        descriptor=desc,
        retinaregnet_coefficients=np.asarray(model_coeffs).tolist(),
        pair_signature=build_pair_signature(
            sig_m, sig_f,
            np.r_[np.asarray(coarse_affine if coarse_affine is not None else np.eye(2, 3)).reshape(-1),
                  float(descriptor_row["overlap_fraction"]),
                  valid_sample_ratio,
                  float(verification["tre_mean"] / max(disc_diameter, 1.0)),
                  float(stored_tps["bending_energy"])],
        ),
    )


def build_library_from_coph100(*, library_json=DEFAULT_DATA_DIR/"coph100_tps_library.json", train_patients=None,
                               max_pairs=None, quality_threshold=0.35, dataset=None,
                               gates=None, calibration=False, max_session_gap=2, max_attempts=None,
                               use_cache=True, cache_dir=None, pair_log_path=None, append_log=False,
                               overwrite_log=False, use_flip=None):
    """Build the pair library from COph100 sessions and LabelMe manual landmarks.

    Loads ``MedOtter/COph100`` when ``dataset`` is omitted. Pairing is within an
    eye, across distinct sessions at most ``max_session_gap`` apart (``None`` or
    ``<= 0`` = unlimited). Patient IDs are subject IDs and stay wholly in one split.

    Bookkeeping
    -----------
    * every attempted pair is appended to ``pair_log_path`` (JSONL) with its status
      (``kept``, ``rejected``, ``calibration_only``, ``below_quality_threshold``,
      ``error``), the rejection reason and all registration diagnostics;
    * a run that is neither ``append_log`` nor ``overwrite_log`` refuses to replace an
      existing pair log, so a smoke test cannot silently destroy a calibration log;
    * RetinaRegNet outputs are cached (``use_cache``), so rerunning with different
      ``gates`` is cheap;
    * ``calibration=True`` never rejects on a gate: gate failures are recorded in
      the log (``gate_failures``) so thresholds can be chosen from data (see
      ``analyze_pair_log.py``); only pairs passing all gates enter the library;
    * a ``<library>_summary.json`` with counts per status/reason is written.
    """
    gates = resolve_gates(gates)
    log_path = Path(pair_log_path or COPH100_PAIR_LOG)
    if log_path.exists() and not append_log:
        if not overwrite_log:
            raise FileExistsError(
                f"pair log {log_path} already exists: pass append_log=True/--append-log to add to it, "
                f"overwrite_log=True/--overwrite-log to replace it, or choose another --pair-log"
            )
        log_path.unlink()
    if dataset is None:
        try: from datasets import load_dataset
        except ImportError as exc: raise ImportError("COph100 loading requires `pip install datasets`") from exc
        dataset = load_dataset("MedOtter/COph100")
    rows = list(dataset.values())[0] if isinstance(dataset, dict) else dataset
    grouped = {}
    for row in rows:
        grouped.setdefault((str(row["subject_id"]), str(row["eye_id"])), []).append(row)

    png_dir = DEFAULT_DATA_DIR / ".coph100_cache"
    png_dir.mkdir(parents=True, exist_ok=True)
    png_cache: dict[str, tuple[Path, tuple[int, int]]] = {}

    def _png_for(row) -> tuple[Path, tuple[int, int]]:
        """Write each image to the PNG cache once; return (path, (width, height))."""
        key = str(row["image_id"])
        if key not in png_cache:
            rgb = np.asarray(row["image"].convert("RGB"))
            path = png_dir / (key + ".png")
            if not path.exists():
                cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            png_cache[key] = (path, (rgb.shape[1], rgb.shape[0]))
        return png_cache[key]

    entries: list[dict] = []
    stats: Counter = Counter()
    reasons: Counter = Counter()
    attempts = 0
    stop = False
    for (subject, eye), samples in grouped.items():
        if stop:
            break
        # Early patient split filtering to avoid expensive unneeded processing
        if train_patients is not None and str(subject) not in train_patients:
            continue
        samples = sorted(samples, key=lambda r: (int(r["session"]), int(r["frame_idx"])))
        for i, a in enumerate(samples):
            if stop:
                break
            for b in samples[i + 1:]:
                if stop:
                    break
                sess_a, sess_b = int(a["session"]), int(b["session"])
                if sess_a == sess_b:
                    continue
                gap = abs(sess_b - sess_a)
                if max_session_gap is not None and max_session_gap > 0 and gap > max_session_gap:
                    stats["skipped_session_gap"] += 1
                    continue
                # Intersect common landmark labels between images
                pa_dict = _points_from_labelme(a["control_points"])
                pb_dict = _points_from_labelme(b["control_points"])
                common_labels = sorted(
                    set(pa_dict.keys()) & set(pb_dict.keys()),
                    key=lambda x: int(x) if x.isdigit() else x,
                )
                if len(common_labels) < 3:
                    stats["skipped_few_landmarks"] += 1
                    continue
                pa = np.asarray([pa_dict[k] for k in common_labels], dtype=np.float64)
                pb = np.asarray([pb_dict[k] for k in common_labels], dtype=np.float64)

                attempts += 1
                record: dict[str, object] = {
                    "patient": str(subject), "eye_id": str(eye),
                    "image_id_m": str(a["image_id"]), "image_id_f": str(b["image_id"]),
                    "session_m": sess_a, "session_f": sess_b, "session_gap": gap,
                    "n_landmarks": len(common_labels),
                }
                try:
                    p1, size_a = _png_for(a)
                    p2, size_b = _png_for(b)
                    entry = _make_pair_library_entry(
                        p1, p2, subject, a["image_id"], b["image_id"], pa, pb,
                        {
                            "dataset": "COph100",
                            "eye_id": eye,
                            "session_m": sess_a,
                            "session_f": sess_b,
                            "source_size_m": size_a,
                            "source_size_f": size_b,
                        },
                        gates=gates, calibration=calibration, use_cache=use_cache,
                        cache_dir=cache_dir, use_flip=use_flip,
                    )
                    diag = dict(entry["metadata"].get("registration_diag", {}))
                    record.update(diag)
                    record["confidence"] = entry["confidence"]
                    gate_failures = list(diag.get("gate_failures", []))
                    if gate_failures:
                        record["status"] = "calibration_only"
                        stats["calibration_only"] += 1
                        for failure in gate_failures:
                            reasons[f"would_reject:{failure}"] += 1
                    elif entry["confidence"] < quality_threshold:
                        record["status"] = "below_quality_threshold"
                        stats["below_quality_threshold"] += 1
                    else:
                        record["status"] = "kept"
                        stats["kept"] += 1
                        entries.append(entry)
                except PairRejected as exc:
                    record.update(exc.diag)
                    record.update({"status": "rejected", "reason": exc.reason, "message": str(exc)[:500]})
                    stats["rejected"] += 1
                    reasons[exc.reason] += 1
                    LOGGER.warning("COph100 pair %s/%s skipped [%s]: %s",
                                   a.get("image_id"), b.get("image_id"), exc.reason, str(exc)[:300])
                except Exception as exc:
                    record.update({"status": "error", "reason": "unexpected_error",
                                   "message": f"{type(exc).__name__}: {exc}"[:500]})
                    stats["error"] += 1
                    reasons["unexpected_error"] += 1
                    LOGGER.warning("COph100 pair %s/%s failed unexpectedly: %s", a.get("image_id"), b.get("image_id"), exc)
                append_pair_log(record, log_path)
                # --limit counts kept entries normally, but in calibration mode few pairs are
                # kept (gate failures are only logged), so count attempts instead.
                if max_pairs and (attempts >= max_pairs if calibration else len(entries) >= max_pairs):
                    stop = True
                if max_attempts and attempts >= max_attempts:
                    stop = True
    path = Path(library_json)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"descriptor_version": DESCRIPTOR_VERSION, "dataset": "COph100", "entries": entries}, indent=2), encoding="utf-8")
    summary = {
        "library_json": str(path), "pair_log": str(log_path), "n_entries": len(entries),
        "n_patients": len({e["patient"] for e in entries}), "attempts": attempts,
        "status_counts": dict(stats), "reasons": dict(reasons),
        "gates": gates, "calibration": bool(calibration), "max_session_gap": max_session_gap,
        "quality_threshold": quality_threshold, "use_flip": USE_FLIP if use_flip is None else bool(use_flip),
        "frame_mode": FRAME_MODE,
    }
    path.with_name(path.stem + "_summary.json").write_text(json.dumps(_json_safe(summary), indent=2), encoding="utf-8")
    LOGGER.info("COph100 library: %d entries from %d patients (%d pairs attempted). Status: %s. Reasons: %s",
                len(entries), summary["n_patients"], attempts, dict(stats), dict(reasons))
    return entries


def register_query_pair(
    query_m_path: str | Path,
    query_f_path: str | Path,
    library: Sequence[Mapping[str, object]],
    control_nodes: np.ndarray | None = None,
    k: int = 5,
    exclude_patient: str | None = None,
    group_weights: Mapping[str, float] | None = None,
    filter_laterality: bool = False,
    sign_convention: str = "backward",
    nodes_in_original_coords: bool | None = None,
    min_disc_confidence: float = 0.20,
    retrieval_mode: str = "descriptor",
    use_flip: bool | None = None,
) -> dict[str, object]:
    """Online registration initialization for an unseen query pair (Doc Section 3).

    Pipeline:
    1. Preprocesses query images and computes canonical frames N_m and N_f.
    2. Computes spatial MIND pair signature.
    3. Retrieves top-k library entries with hard laterality and patient filters.
    4. Maps each retrieved canonical-frame field into the query frame:
       u_q(x) = s_q * u_n(N_q(x)).
    5. Combines transferred fields with robust weighted median.
    6. Samples consensus displacement at GPO control nodes: t_j^(0) = d_hat(x_j).
    RetinaRegNet is NEVER run on the query.
    """
    try:
        from .process import canonical_frame, denormalize_points, normalize_points
    except ImportError:
        from process import canonical_frame, denormalize_points, normalize_points

    im, mm, meta_m = preprocess_image(query_m_path, working_size=(512, 512), return_metadata=True)
    jf, mf, meta_f = preprocess_image(query_f_path, working_size=(512, 512), return_metadata=True)

    frame_m = _make_canonical_frame(im, mm, use_flip=use_flip)
    frame_f = _make_canonical_frame(jf, mf, use_flip=use_flip)

    mind_m, vm = _compute_mind_for_quality(im, mm)
    mind_f, vf = _compute_mind_for_quality(jf, mf)

    sig_m = build_image_signature(mind_m, vm, grid_shape=(4, 4), canonical_frame=frame_m)
    sig_f = build_image_signature(mind_f, vf, grid_shape=(4, 4), canonical_frame=frame_f)

    # SIFT match for coarse relative geometry
    kpm, dsm = cv2.SIFT_create(nfeatures=2000).detectAndCompute(im, mm)
    kpf, dsf = cv2.SIFT_create(nfeatures=2000).detectAndCompute(jf, mf)
    coarse_aff = None
    inlier_count = 0
    overlap_frac = 0.5
    good = []
    if dsm is not None and dsf is not None and len(dsm) >= 2 and len(dsf) >= 2:
        good = [
            (kpm[m.queryIdx].pt, kpf[m.trainIdx].pt)
            for m, n in cv2.BFMatcher().knnMatch(dsm, dsf, k=2)
            if m.distance < 0.75 * n.distance
        ]
        if len(good) >= 3:
            s_arr = np.float32([g[0] for g in good]).reshape(-1, 1, 2)
            d_arr = np.float32([g[1] for g in good]).reshape(-1, 1, 2)
            aff, inliers = cv2.estimateAffine2D(s_arr, d_arr, ransacReprojThreshold=8.0)
            if aff is not None:
                coarse_aff = aff
                inlier_count = int(inliers.sum()) if inliers is not None else 0

    if coarse_aff is None:
        return {
            "ok": False,
            "reason": "insufficient_sift_matches",
            "fallback": "identity_initialization",
            "retrieved_entries": [],
            "control_node_displacements": np.zeros((len(control_nodes), 2), float) if control_nodes is not None else None,
            "disc_fallback_used": False,
            "nan_node_count": 0,
            "nan_node_fraction": 0.0,
        }
    warped_mm = cv2.warpAffine(mm, coarse_aff, (512, 512), flags=cv2.INTER_NEAREST)
    overlap = ((warped_mm > 0) & (mf > 0)).astype(np.uint8) * 255
    if (mf > 0).any():
        overlap_frac = float((overlap > 0).sum()) / max(float((mf > 0).sum()), 1.0)

    query_row = {
        "img_A": str(query_m_path), "img_B": str(query_f_path),
        "n_inliers": inlier_count,
        "inlier_spread": float(np.std(np.asarray([g[0] for g in good]), axis=0).mean() / 512.0) if good else 0.0,
        "overlap_fraction": overlap_frac,
        "disc_dx_norm": float((np.asarray(frame_f["center"])[0] - np.asarray(frame_f["fov_center"])[0]) / max(float(frame_f["fov_radius"]), 1.0)),
        "laterality_val": (
            (1.0 if frame_f.get("laterality") == "OD" else (-1.0 if frame_f.get("laterality") == "OS" else 0.0))
            if (USE_FLIP if use_flip is None else use_flip) else 0.0
        ),
    }
    try:
        query_descriptor, _, _ = _pair_mind_features(
            query_m_path, query_f_path, coarse_aff, query_row, registration_size=512,
        )
    except Exception as exc:  # never crash the evaluation on one bad pair
        LOGGER.warning("query descriptor failed (%s); falling back to the SIFT affine", exc)
        return {
            "ok": False,
            "reason": "descriptor_failed",
            "fallback": "affine_initialization",
            "coarse_affine": coarse_aff,
            "retrieved_entries": [],
            "control_node_displacements": np.zeros((len(control_nodes), 2), float) if control_nodes is not None else None,
            "disc_fallback_used": False,
            "nan_node_count": 0,
            "nan_node_fraction": 0.0,
        }

    query_pair_signature = build_pair_signature(sig_m, sig_f, np.r_[coarse_aff.reshape(-1), overlap_frac, inlier_count / max(len(good), 1)])
    query_entry = {
        "signature_m": sig_m,
        "signature_f": sig_f,
        "pair_signature": query_pair_signature,
        "signature": query_pair_signature,
        "descriptor": query_descriptor,
        "laterality": frame_f["laterality"],
        "canonical_frame_f": frame_f,
    }

    # Retrieve top-k
    retrieved = retrieve(
        query_entry,
        library,
        k=k,
        exclude_patient=exclude_patient or "",
        group_weights=group_weights,
        filter_laterality=filter_laterality,
        retrieval_mode=retrieval_mode,
    )

    if not retrieved:
        raise ValueError("no library entries matched query filters")

    # Common grid in query fixed-image coordinates over valid overlap
    ys, xs = np.nonzero(overlap > 0)
    if not len(xs):
        ys, xs = np.nonzero(mf > 0)
    gx = np.linspace(float(xs.min()), float(xs.max()), 32)
    gy = np.linspace(float(ys.min()), float(ys.max()), 32)
    xx, yy = np.meshgrid(gx, gy)
    query_grid_points = np.column_stack((xx.ravel(), yy.ravel()))

    # Check optic disc detection confidence (guard against FOV center fallback in peripheral pairs)
    disc_conf_m = float(frame_m.get("disc_confidence", 1.0))
    disc_conf_f = float(frame_f.get("disc_confidence", 1.0))
    low_disc = (
        disc_conf_m < min_disc_confidence
        or disc_conf_f < min_disc_confidence
        or frame_m.get("disc_method") == "fallback"
        or frame_f.get("disc_method") == "fallback"
    )

    disc_fallback_used = False
    if low_disc:
        LOGGER.info(
            "Disc confidence low (m=%.2f, f=%.2f). Canonical frame unanchored; falling back to SIFT affine.",
            disc_conf_m, disc_conf_f,
        )
        # Directly use coarse affine displacement as consensus field
        inv_coarse_aff = cv2.invertAffineTransform(np.asarray(coarse_aff, dtype=float)[:2])
        affine_pts = cv2.transform(query_grid_points.reshape(-1, 1, 2), inv_coarse_aff).reshape(-1, 2)
        consensus_field = affine_pts - query_grid_points
        disc_fallback_used = True
        weights_arr = np.ones(len(retrieved), dtype=np.float64) / max(len(retrieved), 1)
        fusion_bandwidth = 1.0
    else:
        # Map each retrieved field from canonical space into query fixed coordinates: u_q(x) = s_q * u_n(N_q(x))
        query_norm_points = normalize_points(query_grid_points, frame_f)
        transferred_fields = []
        weights = []
        fusion_bandwidth = _training_distance_scale(library)

        for entry in retrieved:
            g = entry.get("displacement_grid", {})
            if "points" in g and "displacements" in g:
                lib_pts = np.asarray(g["points"], dtype=np.float64)
                lib_disp = np.asarray(g["displacements"], dtype=np.float64)
                lib_valid = np.asarray(g.get("valid", np.ones(len(lib_pts), bool)), dtype=bool)
                canon_disp_at_query = deformation.evaluate_displacement_grid(lib_pts, lib_disp, query_norm_points, lib_valid)
                moving_canonical = query_norm_points + canon_disp_at_query
                moving_pixels = denormalize_points(moving_canonical, frame_m)
                u_query = moving_pixels - query_grid_points
                transferred_fields.append(u_query)
                dist = float(entry.get("distance", 1.0))
                conf = float(entry.get("confidence", 1.0))
                weights.append(conf * math.exp(-dist / fusion_bandwidth))

        if not transferred_fields:
            raise ValueError("could not transfer displacement fields from retrieved entries")

        weights_arr = np.asarray(weights, dtype=np.float64)
        consensus_field = deformation.consensus_displacement(
            transferred_fields, weights=weights_arr, method="weighted_median"
        )

        if sign_convention not in ("forward", "backward"):
            raise ValueError("sign_convention must be 'forward' or 'backward'")
        if sign_convention == "forward":
            forward_points = query_grid_points.copy()
            target_points = query_grid_points + consensus_field
            for _ in range(20):
                sampled = deformation.evaluate_displacement_grid(query_grid_points, consensus_field, forward_points)
                finite_mask = np.isfinite(sampled).all(axis=1)
                if not finite_mask.any():
                    break
                updated = forward_points.copy()
                updated[finite_mask] = target_points[finite_mask] - sampled[finite_mask]
                diff = np.linalg.norm(updated[finite_mask] - forward_points[finite_mask], axis=1)
                if len(diff) and np.max(diff) < 1e-3:
                    forward_points = updated
                    break
                forward_points = updated
            consensus_field = forward_points - target_points

    # Sample consensus at control nodes if provided
    node_displacements = None
    nan_node_count = 0
    nan_node_fraction = 0.0
    if control_nodes is not None:
        c_nodes = np.asarray(control_nodes, dtype=np.float64)
        if nodes_in_original_coords is None:
            original_nodes = bool(c_nodes.size and np.nanmax(c_nodes) > 512.0)
        else:
            original_nodes = bool(nodes_in_original_coords)

        c_nodes_working = c_nodes.copy()
        if original_nodes:
            c_nodes_working = c_nodes_working * np.array([meta_f["pixel_scale_x"], meta_f["pixel_scale_y"]], dtype=float)

        node_displacements = deformation.evaluate_displacement_grid(
            query_grid_points, consensus_field, c_nodes_working
        )

        # Count and fill NaNs outside valid coverage (fill with affine displacement)
        nan_mask = np.isnan(node_displacements).any(axis=1)
        nan_node_count = int(nan_mask.sum())
        nan_node_fraction = float(nan_node_count / max(len(c_nodes), 1))
        if nan_node_count > 0:
            LOGGER.debug("Filling %d NaN control nodes outside overlap with coarse affine displacement", nan_node_count)
            inv_coarse_aff = cv2.invertAffineTransform(np.asarray(coarse_aff, dtype=float)[:2])
            aff_pts = cv2.transform(c_nodes_working.reshape(-1, 1, 2), inv_coarse_aff).reshape(-1, 2)
            aff_disp = aff_pts - c_nodes_working
            node_displacements[nan_mask] = aff_disp[nan_mask]

        if original_nodes:
            node_displacements = node_displacements * np.array([1.0 / meta_m["pixel_scale_x"], 1.0 / meta_m["pixel_scale_y"]], dtype=float)

    return {
        "ok": True,
        "retrieved_entries": retrieved,
        "canonical_frame_moving": frame_m,
        "canonical_frame_fixed": frame_f,
        "query_grid_points": query_grid_points,
        "consensus_displacements": consensus_field,
        "control_nodes": control_nodes,
        "control_node_displacements": node_displacements,
        "weights": weights_arr.tolist(),
        "fusion_bandwidth": fusion_bandwidth,
        "query_descriptor": query_descriptor,
        "preprocess_metadata_m": meta_m,
        "preprocess_metadata_f": meta_f,
        "control_nodes_coordinate_frame": "original_pixels" if (control_nodes is not None and (nodes_in_original_coords or (nodes_in_original_coords is None and np.asarray(control_nodes).size and bool(np.nanmax(np.asarray(control_nodes)) > 512.0)))) else "working_512",
        "disc_fallback_used": disc_fallback_used,
        "disc_confidence_m": disc_conf_m,
        "disc_confidence_f": disc_conf_f,
        "nan_node_count": nan_node_count,
        "nan_node_fraction": nan_node_fraction,
    }



def build_library_from_fimd(*, zip_path=None, library_json=DEFAULT_DATA_DIR/"fimd_tps_library.json", train_patients=None,
                            max_pairs=None, quality_threshold=0.35):
    """Build FIMD library from the local ZIP; each numbered pair is one patient group."""
    if zip_path is None:
        zip_path=next(Path(DEFAULT_DATA_DIR/"Fundus Image Myopia Development (FIMD) dataset").rglob("FIMD.zip"))
    entries=[]
    with zipfile.ZipFile(zip_path) as archive:
        folders=sorted({m.split("/")[1] for m in archive.namelist() if re.match(r"FIMD/\d+_r_t/",m)})
        for folder in folders:
            match=re.match(r"(\d+)_r_t",folder); pid=match.group(1)
            if train_patients is not None and pid not in train_patients: continue
            base=f"FIMD/{folder}/"; stem=pid
            try:
                import tempfile
                with tempfile.TemporaryDirectory() as td:
                    pr=Path(td)/f"{stem}_r.jpg"; pt=Path(td)/f"{stem}_t.jpg"
                    pr.write_bytes(archive.read(base+f"{stem}_r.jpg")); pt.write_bytes(archive.read(base+f"{stem}_t.jpg"))
                    raw=np.loadtxt(io.BytesIO(archive.read(base+f"control_points_{stem}_r_t.txt")),dtype=float).reshape(-1,4)
                    image_r=cv2.imread(str(pr)); image_t=cv2.imread(str(pt))
                    src,dst=raw[:,:2],raw[:,2:]
                    e=_make_pair_library_entry(pr,pt,pid,stem+"_r",stem+"_t",src,dst,
                        {"dataset":"FIMD","pair_id":stem,"source_size_m":(image_r.shape[1],image_r.shape[0]),"source_size_f":(image_t.shape[1],image_t.shape[0])})
                    if e["confidence"]>=quality_threshold: entries.append(e)
            except Exception as exc: LOGGER.warning("FIMD pair %s skipped: %s",stem,exc)
            if max_pairs and len(entries)>=max_pairs: break
    path=Path(library_json); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps({"descriptor_version":DESCRIPTOR_VERSION,"dataset":"FIMD","entries":entries},indent=2),encoding="utf-8")
    return entries


def merge_gate_overrides(path: str | Path, explicit: Mapping[str, object] | None = None) -> dict[str, object]:
    """Load the ``gates`` block written by analyze_pair_log.py, then apply explicit CLI gates.

    Explicit values win over the file. Unknown gate names are ignored with a warning so a
    hand-edited file cannot make the builder crash on a typo.
    """
    path = Path(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SystemExit(f"cannot read --gates-json {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise SystemExit(f"--gates-json {path} is not valid JSON: {exc}") from exc
    file_gates = payload.get("gates") if isinstance(payload, dict) else None
    if not isinstance(file_gates, dict):
        raise SystemExit(f"--gates-json {path} has no 'gates' object")
    unknown = set(file_gates) - set(DEFAULT_GATES)
    if unknown:
        LOGGER.warning("ignoring unknown gate(s) in %s: %s", path, sorted(unknown))
    merged = {k: v for k, v in file_gates.items() if k in DEFAULT_GATES}
    merged.update(explicit or {})
    return merged


def _main() -> None:
    parser = argparse.ArgumentParser(description="Register accepted retinal pairs and audit integrity.")
    parser.add_argument("--source", choices=("pairs", "coph100", "fimd"), default="pairs",
                        help="Offline library source; COph100 is loaded from Hugging Face.")
    parser.add_argument("--library-output", type=Path, default=DEFAULT_LIBRARY_JSON)
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIR_CSV)
    parser.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY_CSV)
    parser.add_argument("--output", type=Path, default=DEFAULT_REGISTRATION_CSV)
    parser.add_argument("--script", type=Path, default=REGISTRATION_SCRIPT)
    parser.add_argument("--limit", type=int,
                        help="coph100: stop after this many kept entries (calibration: after this many attempts)")
    parser.add_argument("--start", type=int, default=1,
                        help="1-based first accepted-pair position to process (inclusive)")
    parser.add_argument("--end", type=int,
                        help="1-based last accepted-pair position to process (inclusive)")
    parser.add_argument("--pair-id", action="append", dest="pair_ids")
    parser.add_argument("--registration-size", type=int, default=PAIR_WORK_SIZE)
    parser.add_argument("--skip-reverse-checks", action="store_true",
                        help="Skip the second RetinaRegNet run used for inverse consistency.")
    parser.add_argument("--skip-chain-checks", action="store_true")
    # --- COph100 bookkeeping / gating (see build_library_from_coph100) ---
    parser.add_argument("--calibration", action="store_true",
                        help="coph100: do not reject on gates; log what each gate would reject")
    parser.add_argument("--max-attempts", type=int, help="coph100: stop after this many attempted pairs")
    parser.add_argument("--max-session-gap", type=int, default=2,
                        help="coph100: skip pairs more than this many sessions apart (<=0: no limit)")
    parser.add_argument("--cycle-p95", type=float, help="cycle-consistency p95 limit in px (inf disables)")
    parser.add_argument("--refit-mean", type=float, help="conversion refit mean limit in px")
    parser.add_argument("--refit-p95", type=float, help="conversion refit p95 limit in px")
    parser.add_argument("--min-jacobian", type=float, help="minimum Jacobian determinant of the conversion")
    parser.add_argument("--tre-mean-px", type=float, help="absolute mean-TRE limit in px (512 frame)")
    parser.add_argument("--tre-max-px", type=float, help="absolute max-TRE limit in px (512 frame)")
    parser.add_argument("--tre-mean-rel", type=float, help="mean-TRE limit relative to disc scale")
    parser.add_argument("--tre-max-rel", type=float, help="max-TRE limit relative to disc scale")
    parser.add_argument("--disc-min-confidence", type=float)
    parser.add_argument("--no-disc-gate", action="store_true")
    parser.add_argument("--frame-mode", choices=("disc", "fov"), default="disc",
                        help="canonical frame anchor: 'disc' = detected optic disc (historical), "
                             "'fov' = field-of-view circle (use when the disc detector is unreliable; "
                             "the disc gate is then not applied)")
    parser.add_argument("--quality-threshold", type=float, default=0.35)
    parser.add_argument("--no-cache", action="store_true", help="do not read/write the RetinaRegNet cache")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--pair-log", type=Path, help="JSONL log of every attempted pair")
    parser.add_argument("--append-log", action="store_true")
    parser.add_argument("--overwrite-log", action="store_true",
                        help="replace an existing --pair-log (default: refuse; use a new path)")
    parser.add_argument("--gates-json", type=Path,
                        help="suggested_gates.json from analyze_pair_log.py; explicit gate flags still win")
    parser.add_argument("--use-flip", action="store_true",
                        help="enable the (unreliable) laterality flip of the canonical frame")
    args = parser.parse_args()
    global FRAME_MODE
    FRAME_MODE = args.frame_mode
    if args.source == "coph100":
        def _limit(value):
            return None if value is not None and math.isinf(value) else value
        overrides = {
            "cycle_p95_px": args.cycle_p95, "refit_mean_px": args.refit_mean, "refit_p95_px": args.refit_p95,
            "min_jacobian_det": args.min_jacobian, "tre_mean_limit_px": args.tre_mean_px,
            "tre_max_limit_px": args.tre_max_px, "tre_mean_rel": args.tre_mean_rel,
            "tre_max_rel": args.tre_max_rel, "disc_min_confidence": args.disc_min_confidence,
        }
        gate_overrides = {k: _limit(v) for k, v in overrides.items() if v is not None}
        if args.gates_json:
            gate_overrides = merge_gate_overrides(args.gates_json, gate_overrides)
        if args.no_disc_gate or FRAME_MODE == "fov":
            gate_overrides["disc_gate"] = False
        if FRAME_MODE == "fov":
            gate_overrides["disc_min_confidence"] = 0.0
        try:
            build_library_from_coph100(
                library_json=args.library_output, max_pairs=args.limit, max_attempts=args.max_attempts,
                quality_threshold=args.quality_threshold, gates=gate_overrides, calibration=args.calibration,
                max_session_gap=args.max_session_gap, use_cache=not args.no_cache, cache_dir=args.cache_dir,
                pair_log_path=args.pair_log, append_log=args.append_log, overwrite_log=args.overwrite_log,
                use_flip=True if args.use_flip else None,
            )
        except FileExistsError as exc:
            raise SystemExit(str(exc)) from exc
        return
    if args.source == "fimd":
        build_library_from_fimd(library_json=args.library_output, max_pairs=args.limit)
        return
    run_valid_pairs(args.pairs, args.inventory, args.output, script_path=args.script,
                    registration_size=args.registration_size, limit=args.limit,
                    start=args.start, end=args.end,
                    pair_ids=set(args.pair_ids) if args.pair_ids else None,
                    run_reverse_checks=not args.skip_reverse_checks,
                    run_chain_checks=not args.skip_chain_checks)


if __name__ == "__main__":
    _main()
