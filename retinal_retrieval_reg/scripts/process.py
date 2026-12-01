"""Reusable fundus preprocessing and pair validation utilities."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np


WORKING_SIZE = (768, 768)
RATIO_TEST = 0.75
MIN_INLIERS = 20
MIN_SPREAD = 0.01
MIN_OVERLAP = 0.01
RANSAC_REPROJ_THRESHOLD = 4.0
MIND_DEFAULT_OFFSETS = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1))


def preprocess_image(
    path: str | Path,
    working_size: tuple[int, int] = WORKING_SIZE,
    clahe_clip_limit: float = 2.0,
    clahe_grid_size: tuple[int, int] = (8, 8),
    fov_threshold: int = 10,
    mask_scale: float = 0.97,
    return_metadata: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Load and preprocess an image into CLAHE green channel and FOV mask.

    The returned image and mask are resized to ``working_size``. The mask is
    8-bit with 255 inside the circular retinal field and 0 outside it.
    If ``return_metadata`` is True, also returns a dict with original dimensions,
    scale factors, and FOV circle parameters.
    """
    path = Path(path)
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    orig_h, orig_w = bgr.shape[:2]
    bgr = cv2.resize(bgr, working_size, interpolation=cv2.INTER_AREA)
    green = bgr[:, :, 1]

    foreground = (green > fov_threshold).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(foreground, 8)
    if count <= 1:
        raise ValueError(f"Could not detect FOV in {path}")
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    component = (labels == largest).astype(np.uint8) * 255
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    (cx, cy), radius = cv2.minEnclosingCircle(max(contours, key=cv2.contourArea))
    height, width = green.shape
    if radius < min(height, width) * 0.2:
        raise ValueError(f"FOV detection failed sanity check for {path}")

    mask = np.zeros((height, width), dtype=np.uint8)
    fov_r = max(1, round(radius * mask_scale))
    cv2.circle(mask, (round(cx), round(cy)), fov_r, 255, -1)
    clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit, tileGridSize=clahe_grid_size)
    enhanced = clahe.apply(green)
    enhanced[mask == 0] = 0

    if return_metadata:
        metadata: dict[str, object] = {
            "original_size": (orig_h, orig_w),
            "working_size": (height, width),
            "scale_x": float(width) / max(float(orig_w), 1.0),
            "scale_y": float(height) / max(float(orig_h), 1.0),
            "pixel_scale_x": float(max(width - 1, 1)) / max(float(orig_w - 1), 1.0),
            "pixel_scale_y": float(max(height - 1, 1)) / max(float(orig_h - 1), 1.0),
            "fov_center": (float(cx), float(cy)),
            "fov_radius": float(fov_r),
        }
        return enhanced, mask, metadata
    return enhanced, mask


def detect_optic_disc(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    blur_sigma: float = 12.0,
    min_radius_ratio: float = 0.04,
    max_radius_ratio: float = 0.20,
) -> dict[str, object]:
    """Detect the optic disc center and diameter within the retinal mask.

    Finds the bright roughly-circular region inside the valid retina.
    Falls back gracefully to a geometric prior if detection is ambiguous.
    """
    gray = image if image.ndim == 2 else image[:, :, 1]
    valid = mask > 0
    if not valid.any():
        return {"center": (0.0, 0.0), "diameter": 50.0, "confidence": 0.0, "method": "failed"}

    ys, xs = np.nonzero(valid)
    cx_fov, cy_fov = float(xs.mean()), float(ys.mean())
    fov_r = max(float(xs.max() - xs.min()), float(ys.max() - ys.min())) / 2.0

    # Blur heavily to eliminate thin vessels and enhance the disc blob
    ksize = 2 * int(round(blur_sigma * 2.5)) + 1
    blurred = cv2.GaussianBlur(gray.astype(np.float32), (ksize, ksize), blur_sigma)

    # Erode valid mask to avoid outer edge artifacts
    eroded_mask = cv2.erode(
        mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)), borderType=cv2.BORDER_CONSTANT, borderValue=0
    ) > 0
    search_mask = eroded_mask if eroded_mask.any() else valid

    vals = blurred[search_mask]
    v_mean = float(vals.mean()) if vals.size else 0.0
    v_std = float(vals.std()) if vals.size else 0.0
    p95 = float(np.percentile(vals, 95)) if vals.size else 0.0
    # Threshold strictly above average background
    thresh = max(p95, v_mean + 1.2 * v_std)
    if thresh <= v_mean + 1e-3 and vals.size:
        thresh = float(vals.max()) * 0.85
    bright = ((blurred >= thresh) & search_mask).astype(np.uint8)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(bright, 8)
    best_candidate = None
    best_score = -1.0

    min_area = math.pi * (fov_r * min_radius_ratio) ** 2
    max_area = math.pi * (fov_r * max_radius_ratio) ** 2

    for label in range(1, num_labels):
        area = float(stats[label, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        comp_mask = (labels == label).astype(np.uint8)
        cnts, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        (cand_x, cand_y), cand_r = cv2.minEnclosingCircle(cnts[0])
        circle_area = math.pi * max(cand_r, 1.0) ** 2
        circularity = min(area / circle_area, 1.0)
        mean_bright = float(blurred[labels == label].mean())
        dist_from_fov = math.hypot(cand_x - cx_fov, cand_y - cy_fov) / max(fov_r, 1.0)
        # Optic disc is usually 0.2 to 0.7 * fov_r from center
        pos_score = 1.0 - abs(dist_from_fov - 0.45)
        score = circularity * 0.4 + (mean_bright / 255.0) * 0.4 + max(0.0, pos_score) * 0.2
        if score > best_score:
            best_score = score
            best_candidate = ((float(cand_x), float(cand_y)), float(2.0 * cand_r))

    # A small Rodrep visual audit showed several peripheral bright blobs scoring
    # in the 0.35-0.54 range; keep only the stronger candidates for now.
    if best_candidate is not None and best_score >= 0.55:
        (dcx, dcy), diameter = best_candidate
        return {
            "center": (dcx, dcy),
            "diameter": max(diameter, 10.0),
            "confidence": float(best_score),
            "method": "blob_detector",
        }

    # Fallback to estimated disc position
    fallback_diameter = max(fov_r * 0.14 * 2.0, 20.0)
    return {
        "center": (cx_fov, cy_fov),
        "diameter": float(fallback_diameter),
        "confidence": 0.0,
        "method": "fallback",
    }


def detect_laterality(
    disc_center: tuple[float, float] | Sequence[float],
    fov_center: tuple[float, float] | Sequence[float],
    known_eye: str | None = None,
) -> str | None:
    """Determine eye laterality: 'OD' (Right Eye) or 'OS' (Left Eye).

    In standard fundus view (facing patient):
    - OD (Right Eye): Optic disc is positioned nasally (to the right of macula/center).
    - OS (Left Eye): Optic disc is positioned nasally (to the left of macula/center).
    """
    if known_eye is not None:
        eye_str = str(known_eye).strip().upper()
        if eye_str in ("OD", "R", "RIGHT"):
            return "OD"
        if eye_str in ("OS", "L", "LEFT"):
            return "OS"

    if not np.isfinite(disc_center).all() or np.linalg.norm(np.asarray(disc_center, float) - np.asarray(fov_center, float)) < 1e-6:
        return None
    dx = float(disc_center[0]) - float(fov_center[0])
    return "OD" if dx >= 0 else "OS"


def canonical_frame(
    image: np.ndarray,
    mask: np.ndarray,
    disc_info: dict[str, object] | None = None,
    eye: str | None = None,
) -> dict[str, object]:
    """Define canonical frame N(x) = (x - c) / s with normalized orientation.

    Normalizes coordinate space by disc center c and diameter s, flipping
    left eyes (OS) to a common right-eye (OD) canonical orientation.
    """
    if disc_info is None:
        disc_info = detect_optic_disc(image, mask)
    dcx, dcy = disc_info["center"]
    scale = float(disc_info.get("diameter", 50.0))

    valid = mask > 0
    if valid.any():
        ys, xs = np.nonzero(valid)
        fcx, fcy = float(xs.mean()), float(ys.mean())
        fov_radius = float(max(xs.max() - xs.min(), ys.max() - ys.min())) / 2.0
    else:
        fcx, fcy, fov_radius = float(image.shape[1]) / 2.0, float(image.shape[0]) / 2.0, float(min(image.shape[:2])) / 2.0

    disc_confidence = float(disc_info.get("confidence", 0.0))
    laterality = detect_laterality((dcx, dcy), (fcx, fcy), known_eye=eye)
    if disc_confidence <= 0.0 and eye is None:
        laterality = None
    flip = bool(laterality == "OS" and disc_confidence > 0.0 or str(eye).upper() == "OS")

    return {
        "center": np.array([float(dcx), float(dcy)], dtype=np.float64),
        "scale": max(scale, 1.0),
        "laterality": laterality,
        "flip": flip,
        "fov_center": np.array([fcx, fcy], dtype=np.float64),
        "fov_radius": fov_radius,
        "disc_confidence": disc_confidence,
        "disc_method": str(disc_info.get("method", "unknown")),
    }


def fov_canonical_frame(
    image: np.ndarray,
    mask: np.ndarray,
    eye: str | None = None,
    *,
    scale_ratio: float = 0.28,
) -> dict[str, object]:
    """Canonical frame anchored on the field-of-view circle instead of the disc.

    Coordinates are normalised by the FOV centre and by a fixed anatomical
    fraction of the FOV radius (``scale_ratio * fov_r``, i.e. a nominal disc
    diameter).  On single-camera cohorts such as COph100 the FOV radius is stable
    to ~0.1 % between visits, while the optic-disc detector is not reliable
    enough to anchor the frame (it misses ~18 % of the images and its confident
    detections scatter over the retina).  The returned frame is systematically
    identified by ``disc_method == "fov_anchor"`` so that downstream checks can
    tell it apart from a real disc detection.
    """
    valid = mask > 0
    if valid.any():
        ys, xs = np.nonzero(valid)
        fcx, fcy = float(xs.mean()), float(ys.mean())
        fov_radius = float(max(xs.max() - xs.min(), ys.max() - ys.min())) / 2.0
    else:
        fcx, fcy = float(image.shape[1]) / 2.0, float(image.shape[0]) / 2.0
        fov_radius = float(min(image.shape[:2])) / 2.0

    return {
        "center": np.array([fcx, fcy], dtype=np.float64),
        "scale": max(scale_ratio * fov_radius, 1.0),
        "laterality": None,
        "flip": False,
        "fov_center": np.array([fcx, fcy], dtype=np.float64),
        "fov_radius": fov_radius,
        "disc_confidence": 1.0,
        "disc_method": "fov_anchor",
    }


def normalize_points(points: np.ndarray, frame: dict[str, object]) -> np.ndarray:
    """Map pixel coordinates to canonical coordinates: x_n = (x - c) / s."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2).copy()
    center = np.asarray(frame["center"], dtype=np.float64)
    scale = float(frame["scale"])
    norm = (pts - center) / max(scale, 1e-6)
    if frame.get("flip", False):
        norm[:, 0] = -norm[:, 0]
    return norm


def denormalize_points(norm_points: np.ndarray, frame: dict[str, object]) -> np.ndarray:
    """Map canonical coordinates back to pixel coordinates."""
    pts = np.asarray(norm_points, dtype=np.float64).reshape(-1, 2).copy()
    if frame.get("flip", False):
        pts[:, 0] = -pts[:, 0]
    center = np.asarray(frame["center"], dtype=np.float64)
    scale = float(frame["scale"])
    return pts * scale + center


def normalize_displacement(displacements: np.ndarray, frame: dict[str, object]) -> np.ndarray:
    """Convert pixel displacements u(x) to canonical units u_n(x_n) = u(x) / s."""
    disp = np.asarray(displacements, dtype=np.float64).reshape(-1, 2).copy()
    scale = float(frame["scale"])
    disp_n = disp / max(scale, 1e-6)
    if frame.get("flip", False):
        disp_n[:, 0] = -disp_n[:, 0]
    return disp_n


def denormalize_displacement(norm_displacements: np.ndarray, target_frame: dict[str, object]) -> np.ndarray:
    """Convert canonical displacements u_n back to target query pixel units: u_q = s_q * u_n."""
    disp_n = np.asarray(norm_displacements, dtype=np.float64).reshape(-1, 2).copy()
    if target_frame.get("flip", False):
        disp_n[:, 0] = -disp_n[:, 0]
    scale = float(target_frame["scale"])
    return disp_n * scale


def preprocess_images(
    paths: dict[str, str | Path], **preprocess_options: object,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Preprocess a mapping of image IDs to paths using identical settings."""
    return {
        image_id: preprocess_image(path, **preprocess_options)
        for image_id, path in paths.items()
    }


def mind_signature(
    mind: np.ndarray,
    mask: np.ndarray,
    mode: str = "mean",
    grid_shape: tuple[int, int] = (1, 1),
    canonical_frame: dict[str, object] | None = None,
) -> np.ndarray:
    """Pool HxWxC MIND channels over a pixel-coordinate FOV mask into float32.

    If ``grid_shape`` is (1, 1), applies global pooling over the valid mask.
    If ``grid_shape`` is (Gh, Gw) (e.g. 4x4), divides the mask's bounding box
    into a regular spatial grid and pools each cell independently to preserve
    spatial structural layout.
    """
    mind = np.asarray(mind)
    valid = np.asarray(mask) > 0
    if canonical_frame is not None and canonical_frame.get("flip", False):
        mind = mind[:, ::-1].copy()
        valid = valid[:, ::-1].copy()
    if mind.ndim != 3 or mind.shape[:2] != valid.shape:
        raise ValueError("mind must be HxWxC and mask must match its spatial shape")
    if mode not in {"mean", "max", "mean_std"}:
        raise ValueError("mode must be 'mean', 'max', or 'mean_std'")
    c = mind.shape[-1]
    cell_dim = c * (2 if mode == "mean_std" else 1)

    if not valid.any():
        total_cells = int(grid_shape[0] * grid_shape[1])
        return np.zeros(total_cells * cell_dim, dtype=np.float32)

    gh, gw = int(grid_shape[0]), int(grid_shape[1])
    if gh <= 1 and gw <= 1:
        values = mind[valid].astype(np.float32, copy=False)
        pooled = values.mean(0) if mode == "mean" else values.max(0)
        if mode == "mean_std":
            pooled = np.concatenate((pooled, values.std(0)))
        return np.asarray(pooled, dtype=np.float32)

    ys, xs = np.nonzero(valid)
    min_x, max_x = int(xs.min()), int(xs.max())
    min_y, max_y = int(ys.min()), int(ys.max())
    box_w = max(max_x - min_x + 1, 1)
    box_h = max(max_y - min_y + 1, 1)

    cell_vectors: list[np.ndarray] = []
    for r in range(gh):
        y0 = min_y + int(r * box_h / gh)
        y1 = min_y + int((r + 1) * box_h / gh) if r < gh - 1 else max_y + 1
        for col in range(gw):
            x0 = min_x + int(col * box_w / gw)
            x1 = min_x + int((col + 1) * box_w / gw) if col < gw - 1 else max_x + 1

            cell_mask = valid[y0:y1, x0:x1]
            if cell_mask.any():
                cell_vals = mind[y0:y1, x0:x1][cell_mask].astype(np.float32, copy=False)
                c_pool = cell_vals.mean(0) if mode == "mean" else cell_vals.max(0)
                if mode == "mean_std":
                    c_pool = np.concatenate((c_pool, cell_vals.std(0)))
            else:
                c_pool = np.zeros(cell_dim, dtype=np.float32)
            cell_vectors.append(c_pool)

    return np.concatenate(cell_vectors).astype(np.float32)


def extract_vessel_keypoints(image: np.ndarray, mask: np.ndarray, *, max_points: int = 500) -> list[dict]:
    """Return pixel (x,y) vessel branch and curvature keypoints inside the FOV mask.

    Returns bifurcations (degree >= 3) and high-curvature centerline points,
    with local orientation angle in radians and point type.
    """
    try:
        from skimage.filters import frangi
        from skimage.morphology import skeletonize
    except ImportError as exc:
        raise ImportError("extract_vessel_keypoints requires scikit-image (Frangi and skeletonize)") from exc
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    vessel = frangi(gray.astype(np.float32) / 255.0, black_ridges=True)
    valid_mask = np.asarray(mask) > 0
    if not np.any(valid_mask):
        return []
    binary = (vessel > np.percentile(vessel[valid_mask], 75)) & valid_mask
    skel = skeletonize(binary)

    padded = np.pad(skel.astype(np.uint8), 1)
    degree = sum(
        padded[1 + dy:1 + dy + skel.shape[0], 1 + dx:1 + dx + skel.shape[1]]
        for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dx or dy
    )
    bifurc_ys, bifurc_xs = np.where(skel & (degree >= 3) & valid_mask)

    # Curvature points: degree == 2 skeleton points with sharp direction change
    curve_ys, curve_xs = np.where(skel & (degree == 2) & valid_mask)

    keypoints: list[dict[str, object]] = []

    def compute_orientation(y: int, x: int, r: int = 3) -> float:
        y0, y1 = max(0, y - r), min(skel.shape[0], y + r + 1)
        x0, x1 = max(0, x - r), min(skel.shape[1], x + r + 1)
        patch_skel = skel[y0:y1, x0:x1]
        ny, nx = np.nonzero(patch_skel)
        if len(nx) >= 2:
            dxs = nx - (x - x0)
            dys = ny - (y - y0)
            cov = np.cov(np.vstack((dxs, dys)))
            if cov.shape == (2, 2) and np.isfinite(cov).all():
                eigvals, eigvecs = np.linalg.eigh(cov)
                princ = eigvecs[:, -1]
                return float(math.atan2(princ[1], princ[0]))
        return 0.0

    for y, x in zip(bifurc_ys, bifurc_xs):
        ori = compute_orientation(int(y), int(x))
        keypoints.append({
            "xy": (int(x), int(y)),
            "orientation": ori,
            "type": "bifurcation",
            "strength": float(vessel[y, x]),
        })

    for y, x in zip(curve_ys, curve_xs):
        ori = compute_orientation(int(y), int(x))
        keypoints.append({
            "xy": (int(x), int(y)),
            "orientation": ori,
            "type": "curvature",
            "strength": float(vessel[y, x]),
        })

    keypoints.sort(key=lambda item: float(item["strength"]), reverse=True)
    return keypoints[:max_points]


def transform_metrics(
    matrix: np.ndarray,
    points_b: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
) -> tuple[float, float, bool]:
    """Compute overlap, inlier spread, and affine plausibility."""
    height, width = mask_b.shape # the b mask is the fov mask
    warped_mask = cv2.warpAffine(mask_a, matrix, (width, height), flags=cv2.INTER_NEAREST) # apply the affine matrix on the moving A
    valid_b = mask_b > 0
    intersection = (warped_mask > 0) & valid_b
    overlap_fraction = float(intersection.sum() / max(1, valid_b.sum()))
    overlap_area = max(1, int(intersection.sum())) # it will be later a ma9am so it has to be not 0
    hull_area = 0.0
    if len(points_b) >= 3: # these are the RANSAC inlier 
        hull = cv2.convexHull(points_b.astype(np.float32).reshape(-1, 1, 2))  # convex hull is a minimal enclosing polygone of those points
        hull_area = float(cv2.contourArea(hull)) # turns it into an area
    spread = hull_area / overlap_area

    linear = matrix[:, :2]
    singular = np.linalg.svd(linear, compute_uv=False) # the singular values gives infos about the comression/stretch
    scale = float(math.sqrt(abs(np.linalg.det(linear)))) # uses the determinant to sheck the zoom level
    col0, col1 = linear[:, 0], linear[:, 1]
    denominator = max(1e-8, float(np.linalg.norm(col0) * np.linalg.norm(col1)))
    shear = abs(float(np.dot(col0, col1) / denominator))
    plausible = (
        0.7 <= scale <= 1.4
        and float(singular.min()) >= 0.5
        and float(singular.max()) <= 1.6
        and shear <= 0.35
    )
    return overlap_fraction, spread, plausible


def validate_pair(
    image_a: np.ndarray,
    mask_a: np.ndarray,
    image_b: np.ndarray,
    mask_b: np.ndarray,
    *,
    ratio_test: float = RATIO_TEST,
    min_inliers: int = MIN_INLIERS,
    min_spread: float = MIN_SPREAD,
    min_overlap: float = MIN_OVERLAP,
    ransac_reproj_threshold: float = RANSAC_REPROJ_THRESHOLD,
    nfeatures: int = 6000,
) -> dict[str, object]:
    """SIFT match, affine RANSAC verify, and summarize an image pair.

    Inputs should come from :func:`preprocess_image` so pair statistics use
    the exact same image and FOV mask that registration will consume.
    """
    sift = cv2.SIFT_create(nfeatures=nfeatures, contrastThreshold=0.015, edgeThreshold=15)
    keypoints_a, descriptors_a = sift.detectAndCompute(image_a, mask_a)
    keypoints_b, descriptors_b = sift.detectAndCompute(image_b, mask_b)
    good_matches = []
    matrix = None
    inliers = np.zeros(0, dtype=bool)

    if (descriptors_a is not None and descriptors_b is not None
            and len(descriptors_a) >= 2 and len(descriptors_b) >= 2):
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        candidates = matcher.knnMatch(descriptors_a, descriptors_b, k=2)
        good_matches = [m for m, n in candidates if m.distance < ratio_test * n.distance]

    if len(good_matches) >= 3:
        source = np.float32([keypoints_a[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        destination = np.float32([keypoints_b[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        matrix, inlier_mask = cv2.estimateAffine2D(
            source, destination, method=cv2.USAC_MAGSAC,
            ransacReprojThreshold=ransac_reproj_threshold,
            maxIters=10000, confidence=0.999, refineIters=20,
        )
        if inlier_mask is not None:
            inliers = inlier_mask.ravel().astype(bool)

    n_inliers = int(inliers.sum())
    if matrix is None or not n_inliers:
        overlap, spread, plausible = 0.0, 0.0, False
        matrix_text = ""
    else:
        points_b = np.float32([
            keypoints_b[match.trainIdx].pt
            for match, keep in zip(good_matches, inliers) if keep
        ])
        overlap, spread, plausible = transform_metrics(matrix, points_b, mask_a, mask_b)
        matrix_text = ";".join(
            ",".join(f"{float(value):.8g}" for value in row) for row in matrix
        )

    accepted = (
        n_inliers >= min_inliers and spread >= min_spread
        and overlap >= min_overlap and plausible
    )
    if accepted:
        decision = "yes"
    elif overlap >= min_overlap and plausible:
        decision = "fallback"
    else:
        decision = "no"
    overlap_bin = "low" if overlap < 0.30 else "med" if overlap < 0.60 else "high"
    return {
        "n_inliers": n_inliers,
        "overlap_fraction": round(overlap, 6),
        "inlier_spread": round(spread, 6),
        "overlap_bin": overlap_bin,
        "affine_matrix": matrix_text,
        "transform_plausible": plausible,
        "accepted": decision,
    }


def _as_gray_float(image: np.ndarray) -> np.ndarray:
    """Convert a grayscale or color array to float32 grayscale in [0, 1]."""
    if image.ndim == 3:
        if image.shape[2] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = np.mean(image, axis=2)
    elif image.ndim == 2:
        gray = image
    else:
        raise ValueError("image must be HxW or HxWxC")
    gray = gray.astype(np.float32)
    if np.issubdtype(image.dtype, np.integer) or gray.max(initial=0) > 1.0:
        gray /= float(np.iinfo(image.dtype).max) if np.issubdtype(image.dtype, np.integer) else 255.0
    return np.clip(gray, 0.0, 1.0)


def compute_mind(
    image: np.ndarray,
    mask: np.ndarray,
    radius: int = 2,
    offsets: tuple[tuple[int, int], ...] | list[tuple[int, int]] = MIND_DEFAULT_OFFSETS,
    output_size: tuple[int, int] = (256, 256),
    patch_radius: int = 1,
    variance_floor: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute local MIND channels and a reduced-resolution validity mask.

    Each offset is a unit direction multiplied by ``radius`` (the dilation,
    in input pixels). Patch distances are Gaussian-weighted squared differences.
    Outputs are ``(height, width, channels)`` float32 MIND values and a uint8
    validity mask at ``output_size`` (width, height). The FOV is eroded by the
    patch radius plus the farthest offset before any descriptors are returned.
    """
    # MIND_DEFAULT_OFFSETS = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1)) ( defined in the TOP)
    ## MIND selects 6 neighbor directions around each pixel: up, down, left, right, and two diagonals. With radius = 2, the neighbor displacement is r=(radius⋅dy,radius⋅dx).

    if radius < 1 or patch_radius < 1: # patch radius is the local square window centred by ech pixel
        # whith it being =1 means [x−1,x,x+1] and [y−1,y,y+1].
        raise ValueError("radius and patch_radius must be >= 1")
    if variance_floor <= 0 or not np.isfinite(variance_floor):
        raise ValueError("variance_floor must be positive and finite")
    if not offsets:
        raise ValueError("offsets must contain at least one (dy, dx) pair")
    gray = _as_gray_float(image)
    valid = (mask > 0).astype(np.uint8)
    if valid.shape != gray.shape:
        raise ValueError("mask and image spatial dimensions must match")

    distances: list[np.ndarray] = []
    max_offset = max(int(math.ceil(radius * math.hypot(dy, dx))) for dy, dx in offsets) # it's the r=(radius⋅dy,radius⋅dx).
    erosion_radius = int(patch_radius + max_offset) # makes sure that every pixal has a complet patch that doest cross outside the FOV
    erosion_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * erosion_radius + 1, 2 * erosion_radius + 1)
    )
    eroded_valid = cv2.erode(valid, erosion_kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    patch_width = 2 * patch_radius + 1
    sigma = max(0.5, patch_radius / 1.5) # values for the gaussian blur
    for dy, dx in offsets:
        shift_y, shift_x = int(dy * radius), int(dx * radius)
        transform = np.float32([[1, 0, -shift_x], [0, 1, -shift_y]]) # defining the translation amtrix 
        shifted = cv2.warpAffine(gray, transform, (gray.shape[1], gray.shape[0]),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101) # the idea is instead of having a loop we created a matrix that shit the whole image's pixels
        pixel_ssd = (gray - shifted) ** 2  # the difference of intensity between original ixels and the shifte , if lil then bg and if big then point of care
        distance = cv2.GaussianBlur(
            pixel_ssd, (patch_width, patch_width), sigmaX=sigma, sigmaY=sigma,
            borderType=cv2.BORDER_REFLECT101,
        )
        distances.append(distance)

    distance_stack = np.stack(distances, axis=-1)
    local_variance = np.mean(distance_stack, axis=-1, keepdims=True)
    # Clamp variance to avoid unstable exponentials in flat or masked regions.
    scale = np.maximum(local_variance + variance_floor, variance_floor)
    mind = np.exp(-distance_stack / scale)
    mind /= np.maximum(mind.max(axis=-1, keepdims=True), 1e-8)
    mind[eroded_valid == 0] = 0.0

    out_w, out_h = output_size
    if (out_w, out_h) != (gray.shape[1], gray.shape[0]):
        mind = np.stack([
            cv2.resize(mind[..., channel], (out_w, out_h), interpolation=cv2.INTER_AREA)
            for channel in range(mind.shape[-1])
        ], axis=-1)
        out_mask = cv2.resize(eroded_valid, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
    else:
        out_mask = eroded_valid
    mind[out_mask == 0] = 0.0
    return mind.astype(np.float32), (out_mask * 255).astype(np.uint8)


def compute_mind_pair(
    image_a: np.ndarray,
    mask_a: np.ndarray,
    image_b: np.ndarray,
    mask_b: np.ndarray,
    affine_a_to_b: np.ndarray,
    **mind_options: object,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Warp A and its FOV mask, then compute MIND on both images.

    Returns ``(mind_a_warped, mind_b, common_valid_mask, warped_a, warped_mask)``.
    Descriptor channels are computed after image warping to avoid blurring them
    through descriptor interpolation. The common mask is the intersection of
    both descriptor-valid masks.
    """
    warped_a, warped_mask = warp_to_fixed_frame(image_a, affine_a_to_b, mask_a,
                                                 output_shape=image_b.shape[:2])
    mind_a, valid_a = compute_mind(warped_a, warped_mask, **mind_options)
    mind_b, valid_b = compute_mind(image_b, mask_b, **mind_options)
    common = ((valid_a > 0) & (valid_b > 0)).astype(np.uint8) * 255
    return mind_a, mind_b, common, warped_a, warped_mask


def warp_to_fixed_frame(
    image_a: np.ndarray,
    affine: np.ndarray,
    mask_a: np.ndarray,
    output_shape: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Warp A and its mask into B's frame using a 2x3 affine matrix.

    ``output_shape`` is ``(height, width)``; by default A's spatial size is used.
    The returned mask is uint8 with 255 in the valid warped field.
    """
    if image_a.shape[:2] != mask_a.shape[:2]:
        raise ValueError("image_a and mask_a spatial dimensions must match")
    if affine.shape != (2, 3):
        raise ValueError("affine must have shape (2, 3)")
    height, width = output_shape or image_a.shape[:2]
    warped_image = cv2.warpAffine(
        image_a, affine.astype(np.float32), (width, height),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
    )
    warped_mask = cv2.warpAffine(
        mask_a, affine.astype(np.float32), (width, height),
        flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
    )
    return warped_image, warped_mask


def make_common_grid(
    n: int,
    *,
    margin: float = 0.05,
    normalized: bool = True,
) -> np.ndarray:
    """Make a shared regular grid in normalized (or pixel) image coordinates.

    Normalized output ranges from 0 to 1 along each axis (with optional margin)
    and has shape ``(n*n, 2)`` in ``(x, y)`` order.
    """
    if n < 1 or not 0 <= margin < 0.5:
        raise ValueError("n must be >= 1 and margin must be in [0, 0.5)")
    axis = np.linspace(margin, 1.0 - margin, n, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis)
    grid = np.column_stack((xx.ravel(), yy.ravel()))
    return grid if normalized else grid * np.float32(max(1, n - 1))


def estimate_local_shift(
    mind_a_warped: np.ndarray,
    mind_b: np.ndarray,
    grid: np.ndarray,
    search_radius: int,
    *,
    valid_mask: np.ndarray | None = None,
    window_size: int = 32,
    min_confidence: float = 0.0,
    min_valid_fraction: float = 0.8,
    structure_image: np.ndarray | None = None,
    return_details: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Estimate local A-to-B residual shifts by searching MIND SSD windows.

    Grid points are normalized ``(x,y)`` coordinates. Displacement is returned
    in MIND-grid pixels, in ``(dx,dy)`` order, and describes the shift to apply
    to the warped-A sample location to reach the best B match. Confidence is
    Confidence combines the best/second-best cost ratio, local structure
    content, and structure-tensor conditioning. A minimum at the search-window
    boundary is invalidated. Costs for each displacement are box-filtered once
    over the full image, then sampled at the common grid (rather than looping
    over every grid window). Shifts are subpixel-refined with a parabola.
    """
    a = np.asarray(mind_a_warped, dtype=np.float32)
    b = np.asarray(mind_b, dtype=np.float32)
    if a.shape != b.shape or a.ndim != 3:
        raise ValueError("MIND inputs must have matching HxWxC shapes")
    if search_radius < 1 or window_size < 3:
        raise ValueError("search_radius must be >= 1 and window_size >= 3")
    if not 0.0 <= min_valid_fraction <= 1.0:
        raise ValueError("min_valid_fraction must be in [0, 1]")
    height, width, _ = a.shape
    if valid_mask is not None and valid_mask.shape != (height, width):
        raise ValueError("valid_mask must match MIND spatial dimensions")

    grid = np.asarray(grid, dtype=np.float32).reshape(-1, 2)
    grid_xs = np.rint(grid[:, 0] * (width - 1)).astype(int)
    grid_ys = np.rint(grid[:, 1] * (height - 1)).astype(int)

    displacements = np.zeros((len(grid), 2), dtype=np.float32)
    valid = np.zeros(len(grid), dtype=bool)
    boundary_hits = np.zeros(len(grid), dtype=bool)
    confidence = np.zeros(len(grid), dtype=np.float32)
    cost_volume = np.full((2 * search_radius + 1, 2 * search_radius + 1, len(grid)), np.inf, dtype=np.float32)
    window = (int(window_size), int(window_size))
    window_area = float(window[0] * window[1])
    # Derive structure-quality terms from a stable scalar image. Vesselness
    # input is preferred; callers can also pass enhanced green for more texture.
    if structure_image is not None:
        structure = _as_gray_float(np.asarray(structure_image))
        if structure.shape != (height, width):
            structure = cv2.resize(structure, (width, height), interpolation=cv2.INTER_AREA)
    else:
        structure = np.mean(a, axis=-1)
    gx = cv2.Sobel(structure, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(structure, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.boxFilter(gx * gx, -1, window, normalize=True)
    jyy = cv2.boxFilter(gy * gy, -1, window, normalize=True)
    jxy = cv2.boxFilter(gx * gy, -1, window, normalize=True)
    tensor_root = np.sqrt(np.maximum((jxx - jyy) ** 2 + 4 * jxy ** 2, 0.0))
    eig_min = np.maximum((jxx + jyy - tensor_root) * 0.5, 0.0)
    eig_max = np.maximum((jxx + jyy + tensor_root) * 0.5, 1e-12)
    tensor_score_map = np.clip(eig_min / eig_max, 0.0, 1.0)
    
    # eig_min =0 and eig_max= large  Aperture Problem: Shift along the line is ambiguous.
    # eig_min =0 and eig_max= 0 No Gradient: Purely ambiguous, flat bg
    # eig_min = Large and eig_max= large Unique 2D Landmark: Shift can be pinned down in both X,Y

    local_mean = cv2.boxFilter(structure, -1, window, normalize=True)
    local_sq_mean = cv2.boxFilter(structure * structure, -1, window, normalize=True)
    local_std = np.sqrt(np.maximum(local_sq_mean - local_mean * local_mean, 0.0))
    structure_score_map = np.clip(local_std / 0.04, 0.0, 1.0)

    # Box-filter each candidate SSD map; this amortizes the window cost across
    # all grid points and is considerably faster than per-point patch loops.
    for dy in range(-search_radius, search_radius + 1):
        for dx in range(-search_radius, search_radius + 1):
            shifted_b = np.stack([
                cv2.warpAffine(channel, np.float32([[1, 0, -dx], [0, 1, -dy]]),
                               (width, height), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT)
                for channel in np.moveaxis(b, -1, 0)
            ], axis=-1)
            squared = np.sum((a - shifted_b) ** 2, axis=-1)
            if valid_mask is None:
                candidate_valid = np.ones((height, width), dtype=np.float32)
            else:
                candidate_valid = cv2.warpAffine(
                    valid_mask.astype(np.float32),
                    np.float32([[1, 0, -dx], [0, 1, -dy]]), (width, height),
                    flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                )
            weighted_cost = cv2.boxFilter(squared * candidate_valid, -1, window, normalize=False)
            valid_count = cv2.boxFilter(candidate_valid, -1, window, normalize=False)
            cost_map = weighted_cost / np.maximum(valid_count, 1.0)
            counts_at_grid = valid_count[grid_ys, grid_xs]
            acceptable = counts_at_grid >= min_valid_fraction * window_area
            cost_volume[dy + search_radius, dx + search_radius, acceptable] = cost_map[grid_ys[acceptable], grid_xs[acceptable]]

    for index, (nx, ny) in enumerate(grid):
        x = int(round(float(nx) * (width - 1)))
        y = int(round(float(ny) * (height - 1)))
        half = window_size // 2
        y0, y1 = y - half, y + (window_size - half)
        x0, x1 = x - half, x + (window_size - half)
        if (x0 < 0 or y0 < 0 or x1 > width or y1 > height
                or (valid_mask is not None and not np.all(valid_mask[y0:y1, x0:x1]))):
            continue
        plane = cost_volume[:, :, index]
        if not np.isfinite(plane).any():
            continue
        best_y, best_x = np.unravel_index(np.argmin(plane), plane.shape)
        # A boundary minimum indicates the true displacement may be outside
        # the search range, so do not include this point in the fit.
        if best_x in (0, plane.shape[1] - 1) or best_y in (0, plane.shape[0] - 1):
            boundary_hits[index] = True
            continue

        # Ratio compares the minimum with the best hypothesis outside its
        # immediate 3x3 neighborhood; confidence is its complement.
        outside = plane.copy()
        outside[max(0, best_y - 1):best_y + 2, max(0, best_x - 1):best_x + 2] = np.inf
        second = float(np.min(outside))
        best = float(plane[best_y, best_x])
        if not np.isfinite(second):
            continue
        cost_ratio = float(np.clip(best / max(second, 1e-12), 0.0, 1.0))

        def parabola_delta(left: float, center: float, right: float) -> float:
            denom = left - 2.0 * center + right
            if not np.isfinite([left, center, right]).all() or abs(denom) < 1e-12:
                return 0.0
            return float(np.clip(0.5 * (left - right) / denom, -0.5, 0.5))

        sub_x = parabola_delta(plane[best_y, best_x - 1], best, plane[best_y, best_x + 1])
        sub_y = parabola_delta(plane[best_y - 1, best_x], best, plane[best_y + 1, best_x])
        dx, dy = best_x - search_radius + sub_x, best_y - search_radius + sub_y
        displacements[index] = (dx, dy)
        tensor_score = float(tensor_score_map[y, x])
        structure_score = float(structure_score_map[y, x])
        confidence[index] = (1.0 - cost_ratio) * np.sqrt(tensor_score * structure_score)
        valid[index] = confidence[index] >= min_confidence

    details = {
        "cost_ratio": np.zeros(len(grid), dtype=np.float32),
        "structure_score": np.zeros(len(grid), dtype=np.float32),
        "tensor_score": np.zeros(len(grid), dtype=np.float32),
        "boundary_hit": boundary_hits,
    }
    for index, (dx, dy) in enumerate(displacements):
        details["structure_score"][index] = structure_score_map[
            int(round(grid[index, 1] * (height - 1))), int(round(grid[index, 0] * (width - 1)))
        ]
        details["tensor_score"][index] = tensor_score_map[
            int(round(grid[index, 1] * (height - 1))), int(round(grid[index, 0] * (width - 1)))
        ]
        details["cost_ratio"][index] = 1.0 - confidence[index] / max(
            float(np.sqrt(details["structure_score"][index] * details["tensor_score"][index])), 1e-12
        ) if valid[index] else 1.0
    if return_details:
        return displacements, valid, confidence, details
    return displacements, valid, confidence


def clean_local_shifts(
    grid: np.ndarray,
    displacements: np.ndarray,
    valid: np.ndarray,
    *,
    mad_threshold: float = 3.5,
    neighbors: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Flag shifts far from the median of their nearest valid grid neighbors."""
    points = np.asarray(grid, dtype=np.float64).reshape(-1, 2)
    shifts = np.asarray(displacements, dtype=np.float64).reshape(-1, 2)
    keep = np.asarray(valid, dtype=bool).copy()
    if len(points) != len(shifts) or len(points) != len(keep):
        raise ValueError("grid, displacements, and valid must have equal lengths")
    original = keep.copy()
    for i in np.flatnonzero(original):
        others = np.flatnonzero(original & (np.arange(len(points)) != i))
        if len(others) < 3:
            continue
        nearest = others[np.argsort(np.sum((points[others] - points[i]) ** 2, axis=1))[:neighbors]]
        local_median = np.median(shifts[nearest], axis=0)
        residuals = np.linalg.norm(shifts[nearest] - local_median, axis=1)
        scale = max(1e-3, 1.4826 * float(np.median(np.abs(residuals - np.median(residuals)))))
        if float(np.linalg.norm(shifts[i] - local_median)) > mad_threshold * scale:
            keep[i] = False
    return shifts.astype(np.float32), keep


def mind_ssd_stats(
    mind_a: np.ndarray,
    mind_b: np.ndarray,
    overlap_mask: np.ndarray,
    *,
    mind_a_local: np.ndarray | None = None,
    overlap_mask_local: np.ndarray | None = None,
) -> dict[str, float | int]:
    """Report MIND-SSD after affine and after affine plus local shifts."""
    if mind_a.shape != mind_b.shape or mind_a.ndim != 3:
        raise ValueError("MIND inputs must have matching HxWxC shapes")
    valid_before = overlap_mask > 0
    if valid_before.shape != mind_a.shape[:2]:
        raise ValueError("overlap_mask must match MIND spatial dimensions")
    before_values = np.mean((mind_a - mind_b) ** 2, axis=-1)
    before = before_values[valid_before]
    result: dict[str, float | int] = {
        "after_affine_mean_ssd": float(before.mean()) if before.size else float("nan"),
        "after_affine_pixels": int(before.size),
    }
    if mind_a_local is not None:
        if mind_a_local.shape != mind_b.shape:
            raise ValueError("mind_a_local must match mind_b shape")
        valid_after = valid_before if overlap_mask_local is None else overlap_mask_local > 0
        if valid_after.shape != mind_b.shape[:2]:
            raise ValueError("overlap_mask_after must match MIND spatial dimensions")
        after_values = np.mean((mind_a_local - mind_b) ** 2, axis=-1)
        after = after_values[valid_after]
        result["after_local_mean_ssd"] = float(after.mean()) if after.size else float("nan")
        result["after_local_pixels"] = int(after.size)
        result["local_improvement_fraction"] = (
            float((result["after_affine_mean_ssd"] - result["after_local_mean_ssd"])
                  / max(float(result["after_affine_mean_ssd"]), 1e-12))
            if before.size and after.size else float("nan")
        )
    return result
