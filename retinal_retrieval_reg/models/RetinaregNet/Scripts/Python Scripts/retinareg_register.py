import gc
import random
import zlib

import cv2
import numpy as np
import torch

import retinareg_lib as L

L.ENSEMBLE = 2   # lower = less GPU memory, higher = slightly better features


class RegistrationFailed(RuntimeError):
    """Raised when a pair cannot be registered (too few matches, homography failed).
    The batch driver must catch this, record the pair as 'failed' and continue."""


def _seed_all(key):
    """Deterministic seeding derived from a string key (pair ids + optional seed).
    select_random_points uses Python's `random`, so this makes matches reproducible."""
    s = zlib.crc32(str(key).encode()) % (2 ** 31)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    cv2.setRNGSeed(s)


def register_pair(fixed_p, moving_p, img_size=480, N=1000, max_dist=10, timestep=1,
                  up=2, iccl=3, thresh=25, ransac_px=4.0, verbose=True,
                  return_matches=False, seed=None, min_matches=20):
    """Returns 20 pixel-space coefficients mapping FIXED coords -> MOVING coords,
    valid at full image resolution (the direction warp_image_third_order_polynomial expects).

    seed: None -> seed derived from the two paths (reruns reproduce the same result);
          an int/str -> mixed into the key (use different values to measure instability).
    """
    key = f"{fixed_p}|{moving_p}" if seed is None else f"{fixed_p}|{moving_p}|{seed}"
    _seed_all(key)

    src = trg = dft = imgs = None
    try:
        with torch.inference_mode():
            imgs, pts, dft = L.main_initialization([fixed_p, moving_p], N, img_size, max_dist, 0.01, 51, 0.0)
            src, trg = L.multi_resolution_features(imgs, img_size, N, 0.0, 0.01, 51, max_dist,
                                                   timestep, up, False, img_size, 1)
            l1, _, l2 = dft.feature_maps(src, trg, iccl)
    finally:
        del src, trg, dft, imgs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    l2, l1 = L.filter_outlier_cond(l2, l1, "affine", thresh)

    fp = np.array(l1, float)
    mp = np.array(l2, float)
    if len(fp) < min_matches:
        raise RegistrationFailed(f"too few matches after filtering: {len(fp)}")
    _, inl = cv2.findHomography(np.float32(fp), np.float32(mp), cv2.RANSAC, ransac_px)
    if inl is None:
        raise RegistrationFailed("homography RANSAC failed")
    keep = inl.ravel().astype(bool)
    if keep.sum() < min_matches:
        raise RegistrationFailed(f"too few RANSAC inliers: {int(keep.sum())}")
    fp, mp = fp[keep], mp[keep]

    fh, fw = cv2.imread(fixed_p).shape[:2]
    mh, mw = cv2.imread(moving_p).shape[:2]
    fp = fp * [fw / img_size, fh / img_size]
    mp = mp * [mw / img_size, mh / img_size]
    Sf, Sm = max(fh, fw), max(mh, mw)

    u, t = fp / Sf, mp / Sm
    x, y = u[:, 0], u[:, 1]
    A = np.stack([x**3, x**2*y, x*y**2, y**3, x**2, x*y, y**2, x, y, np.ones_like(x)], 1)
    cx = np.linalg.lstsq(A, t[:, 0], rcond=None)[0]
    cy = np.linalg.lstsq(A, t[:, 1], rcond=None)[0]

    powers = np.array([3, 3, 3, 3, 2, 2, 2, 1, 1, 0])
    coeffs = np.concatenate([cx * Sm / Sf**powers, cy * Sm / Sf**powers])

    pred = np.stack([A @ cx, A @ cy], 1) * Sm
    fit_mean_px = float(np.linalg.norm(pred - mp, axis=1).mean())
    if verbose:
        print(f"{keep.sum()} matches used, mean fit residual: {fit_mean_px:.2f} px "
              f"(original-image pixels)")
    if return_matches:
        return coeffs, {
            "fixed_points": fp,        # original fixed-image pixels
            "moving_points": mp,       # original moving-image pixels
            "fit_mean_px": fit_mean_px,
            "match_count": int(keep.sum()),
        }
    return coeffs


def register_and_warp(fixed_p, moving_p, **kw):
    """Convenience: returns (coeffs, warped_moving_image_uint8)."""
    coeffs = register_pair(fixed_p, moving_p, **kw)
    moving = cv2.imread(moving_p)
    warped = L.warp_image_third_order_polynomial(moving, coeffs).astype(np.uint8)
    return coeffs, warped
