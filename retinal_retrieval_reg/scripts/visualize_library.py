#!/usr/bin/env python
"""Quality-control figures for a built pair library (COph100 or FIMD json).

Checks the things that silently ruin retrieval/transfer experiments:
  * mirrored canonical fields: the two images of a pair got different flips
    (laterality guessed independently per image) -> huge |u| and std(dx)
  * disc-scale instability: canonical displacements are divided by the disc scale,
    so scales that differ a lot between entries make fields incomparable
  * library size / diversity: entries and patients (leave-one-patient-out needs >= ~20)
  * landmark TRE, cycle consistency, session gap of the kept entries
  * the stored fields themselves (quiver plots in canonical units)

Outputs in --out-dir: library_summary.png, library_fields.png, library_report.txt
(works with libraries from before and after the bookkeeping update).

Example:
  python visualize_library.py --library data/coph100_tps_library.json --out-dir audit/library
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def load_entries(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(
            f"{path} does not exist - build the library first, e.g.\n"
            f"  python scripts/build_library.py --source coph100 "
            f"--gates-json audit/calibration/suggested_gates.json "
            f"--pair-log data/calib_rebuild.jsonl --overwrite-log --library-output {path}"
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{path} is not valid JSON: {exc}") from exc
    entries = payload["entries"] if isinstance(payload, dict) else payload
    if not entries:
        raise SystemExit(f"{path} contains no entries - every pair was rejected; relax the gates "
                         "(see analyze_pair_log.py) and rebuild")
    return entries


def get(entry: dict, *keys, default=np.nan):
    cur = entry
    for key in keys:
        if not isinstance(cur, dict) or key not in cur or cur[key] is None:
            return default
        cur = cur[key]
    return cur


def field_stats(entry: dict) -> dict:
    grid = entry.get("displacement_grid", {})
    points = np.asarray(grid.get("points", []), float).reshape(-1, 2)
    disp = np.asarray(grid.get("displacements", []), float).reshape(-1, 2)
    valid = np.asarray(grid.get("valid", np.ones(len(points), bool)), bool)
    if not len(points):
        return {"points": points, "disp": disp, "valid": valid, "mag": np.nan, "std_dx": np.nan, "std_dy": np.nan, "coverage": 0.0}
    v = valid & np.isfinite(disp).all(axis=1)
    mag = float(np.linalg.norm(disp[v], axis=1).mean()) if v.any() else np.nan
    return {"points": points, "disp": disp, "valid": v, "mag": mag,
            "std_dx": float(disp[v, 0].std()) if v.any() else np.nan,
            "std_dy": float(disp[v, 1].std()) if v.any() else np.nan, "coverage": float(v.mean())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("library_audit"))
    parser.add_argument("--n-fields", type=int, default=12, help="entries drawn in library_fields.png")
    parser.add_argument("--scale-ratio-flag", type=float, default=1.5)
    parser.add_argument("--min-patients", type=int, default=20, help="target for leave-one-patient-out")
    parser.add_argument("--min-entries", type=int, default=40)
    args = parser.parse_args()

    entries = load_entries(args.library)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    n = len(entries)
    patients = [str(e.get("patient")) for e in entries]
    tre = np.array([get(e, "metadata", "tre_mean") for e in entries], float)
    cycle = np.array([get(e, "metadata", "retinaregnet_forward_backward_p95_px") for e in entries], float)
    conf = np.array([float(e.get("confidence", np.nan)) for e in entries])
    gap = np.array([abs(get(e, "metadata", "session_f", default=np.nan) - get(e, "metadata", "session_m", default=np.nan))
                    if np.isfinite(get(e, "metadata", "session_m", default=np.nan)) else np.nan for e in entries], float)
    scale_m = np.array([get(e, "canonical_frame_m", "scale") for e in entries], float)
    scale_f = np.array([get(e, "canonical_frame_f", "scale") for e in entries], float)
    flip_m = np.array([bool(get(e, "canonical_frame_m", "flip", default=False)) for e in entries])
    flip_f = np.array([bool(get(e, "canonical_frame_f", "flip", default=False)) for e in entries])
    lat_m = [get(e, "canonical_frame_m", "laterality", default=None) for e in entries]
    lat_f = [get(e, "canonical_frame_f", "laterality", default=None) for e in entries]
    disc_conf = np.array([min(get(e, "canonical_frame_m", "disc_confidence"), get(e, "canonical_frame_f", "disc_confidence"))
                          for e in entries], float)
    stats = [field_stats(e) for e in entries]
    mag = np.array([s["mag"] for s in stats]); std_dx = np.array([s["std_dx"] for s in stats])
    mismatch = flip_m != flip_f
    lat_conflict = np.array([(a is not None and b is not None and a != b) for a, b in zip(lat_m, lat_f)])
    scale_ratio = np.maximum(scale_m, scale_f) / np.maximum(np.minimum(scale_m, scale_f), 1e-6)

    # per-eye scale spread across all images the eye contributes
    eye_scales = defaultdict(list)
    for e, sm, sf in zip(entries, scale_m, scale_f):
        key = (str(e.get("patient")), str(get(e, "metadata", "eye_id", default="?")))
        eye_scales[key] += [sm, sf]
    eye_spread = {k: max(v) / max(min(v), 1e-6) for k, v in eye_scales.items() if len(v) >= 2 and np.isfinite(v).all()}

    # ---- summary figure ----------------------------------------------------------------------
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.5))
    ax = axes[0, 0]
    ax.hist(tre[np.isfinite(tre)], bins=15, color="#4477aa"); ax.set(title="landmark TRE of entries (512-frame px)", xlabel="mean TRE (px)", ylabel="entries")
    ax = axes[0, 1]
    counts = Counter(patients); names = sorted(counts, key=lambda k: -counts[k])
    ax.bar(range(len(names)), [counts[k] for k in names], color="#66aa77")
    ax.set(title=f"entries per patient ({len(names)} patients)", xlabel="patient (sorted)", ylabel="entries")
    ax.axhline(1, color="grey", lw=0.5)
    ax = axes[0, 2]
    ok = np.isfinite(scale_m) & np.isfinite(scale_f)
    colours = np.where(scale_ratio >= args.scale_ratio_flag, "#d1495b", "#2a9d4b")
    ax.scatter(scale_m[ok], scale_f[ok], c=colours[ok], s=28)
    lim = [np.nanmin(np.r_[scale_m, scale_f]) * 0.9, np.nanmax(np.r_[scale_m, scale_f]) * 1.1] if ok.any() else [0, 1]
    ax.plot(lim, lim, color="grey", lw=0.8); ax.set(title="disc scale: moving vs fixed image (red = ratio >= %.1f)" % args.scale_ratio_flag,
                                                       xlabel="moving (px)", ylabel="fixed (px)")
    ax = axes[0, 3]
    ax.scatter(cycle, tre, c=np.where(mismatch, "#d1495b", "#4477aa"), s=28)
    ax.set(title="cycle p95 vs TRE", xlabel="forward/backward p95 (px)", ylabel="mean TRE (px)")
    ax = axes[1, 0]
    ax.hist(mag[np.isfinite(mag)][~mismatch[np.isfinite(mag)]], bins=15, alpha=0.8, color="#2a9d4b", label="consistent flips")
    if mismatch.any():
        ax.hist(mag[np.isfinite(mag) & mismatch], bins=15, alpha=0.8, color="#d1495b", label="MISMATCHED flips (mirrored field)")
    ax.set(title="mean |u| of the stored canonical field", xlabel="canonical units (disc scale)", ylabel="entries"); ax.legend(fontsize=8)
    ax = axes[1, 1]
    ax.scatter(scale_f, mag, c=np.where(mismatch, "#d1495b", "#4477aa"), s=28)
    ax.set(title="field magnitude vs disc scale (|u| in canonical units)", xlabel="fixed-image disc scale (px)", ylabel="mean |u|")
    ax = axes[1, 2]
    labels = ["flips consistent", "flips MISMATCHED", "laterality guesses conflict"]
    vals = [int((~mismatch).sum()), int(mismatch.sum()), int(lat_conflict.sum())]
    ax.bar(labels, vals, color=["#2a9d4b", "#d1495b", "#e09f3e"]); ax.set(title="pair flip / laterality consistency", ylabel="entries")
    ax.tick_params(axis="x", labelsize=8)
    ax = axes[1, 3]
    if np.isfinite(gap).any():
        ax.hist(gap[np.isfinite(gap)], bins=np.arange(0.5, np.nanmax(gap) + 1.5), color="#8888cc")
        ax.set(title="session gap of the entries", xlabel="sessions apart", ylabel="entries")
    else:
        ax.text(0.5, 0.5, "no session info", ha="center"); ax.axis("off")
    fig.suptitle(f"{args.library.name}: {n} entries, {len(names)} patients", fontsize=12)
    fig.tight_layout(); fig.savefig(args.out_dir / "library_summary.png", dpi=110); plt.close(fig)

    # ---- fields figure ---------------------------------------------------------------------------
    order = list(np.argsort(-np.nan_to_num(mag, nan=-1)))[: args.n_fields]          # biggest fields first
    cols = 4; rows = int(np.ceil(len(order) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 4.4 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), order):
        ax.axis("on"); s = stats[i]; v = s["valid"]
        if v.any():
            ax.quiver(s["points"][v, 0], s["points"][v, 1], s["disp"][v, 0], s["disp"][v, 1], angles="xy", scale_units="xy",
                      scale=max(np.nanmax(np.linalg.norm(s["disp"][v], axis=1)) / 0.25, 1e-6), width=0.004,
                      color="#d1495b" if mismatch[i] else "#2a6fdb")
            ax.scatter(s["points"][~v, 0], s["points"][~v, 1], s=3, c="lightgrey")
        ax.set_aspect("equal"); ax.invert_yaxis()
        e = entries[i]
        ax.set_title(f"{e.get('patient')} s{get(e, 'metadata', 'session_m', default='?')}->s{get(e, 'metadata', 'session_f', default='?')}  "
                     f"|u|={mag[i]:.2f}  TRE={tre[i]:.1f}px\nscale m/f = {scale_m[i]:.0f}/{scale_f[i]:.0f}"
                     f"{'  MIRRORED' if mismatch[i] else ''}", fontsize=8, color="#d1495b" if mismatch[i] else "black")
        ax.tick_params(labelsize=6)
    fig.suptitle("stored canonical fields (arrows scaled to a common length; red = mismatched flips). Largest |u| first", fontsize=10)
    fig.tight_layout(); fig.savefig(args.out_dir / "library_fields.png", dpi=105); plt.close(fig)

    # ---- text report ---------------------------------------------------------------------------------
    lines = [f"library: {args.library}", f"entries: {n}   patients: {len(names)}   (targets: >= {args.min_entries} entries, >= {args.min_patients} patients)"]
    if n < args.min_entries or len(names) < args.min_patients:
        lines.append("  -> too small for leave-one-patient-out / meaningful retrieval; relax the gates (see analyze_pair_log.py)")
    lines += [f"entries per patient: max {max(counts.values())}, median {int(np.median(list(counts.values())))}",
              f"mean TRE (px, 512 frame): mean {np.nanmean(tre):.2f}  median {np.nanmedian(tre):.2f}  max {np.nanmax(tre):.2f}",
              f"cycle p95 (px): median {np.nanmedian(cycle):.2f}  max {np.nanmax(cycle):.2f}",
              f"confidence: min {np.nanmin(conf):.2f}  median {np.nanmedian(conf):.2f}",
              f"disc confidence (worse of the two images): min {np.nanmin(disc_conf):.2f}  median {np.nanmedian(disc_conf):.2f}",
              f"disc scale px: min {np.nanmin(np.r_[scale_m, scale_f]):.0f}  median {np.nanmedian(np.r_[scale_m, scale_f]):.0f}  max {np.nanmax(np.r_[scale_m, scale_f]):.0f}"]
    lines.append(f"flip enabled anywhere: {bool((flip_m | flip_f).any())}")
    lines.append(f"pairs with MISMATCHED flips between moving and fixed image: {int(mismatch.sum())} of {n}"
                 + ("   <-- their canonical fields are mirrored; rebuild with the flip off" if mismatch.any() else ""))
    if mismatch.any() and (~mismatch).any():
        lines.append(f"   mean |u|: mismatched {np.nanmean(mag[mismatch]):.2f} vs consistent {np.nanmean(mag[~mismatch]):.2f}   "
                     f"std(dx): {np.nanmean(std_dx[mismatch]):.2f} vs {np.nanmean(std_dx[~mismatch]):.2f}")
    lines.append(f"pairs whose two disc scales differ >= {args.scale_ratio_flag}x: {int((scale_ratio >= args.scale_ratio_flag).sum())}")
    unstable = sorted(((v, k) for k, v in eye_spread.items() if v >= args.scale_ratio_flag), reverse=True)
    lines.append(f"eyes whose disc scale varies >= {args.scale_ratio_flag}x across their images: {len(unstable)} of {len(eye_spread)}")
    lines += [f"   patient {k[0]} eye {k[1]}: {v:.1f}x" for v, k in unstable[:8]]
    lines.append(f"mean |u| range over entries: {np.nanmin(mag):.2f} .. {np.nanmax(mag):.2f}  (a ratio of {np.nanmax(mag) / max(np.nanmin(mag), 1e-6):.0f}x; "
                 "very large values usually mean mirroring or a wrong disc scale)")
    text = "\n".join(lines)
    (args.out_dir / "library_report.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\nwrote {args.out_dir}/library_summary.png, library_fields.png, library_report.txt")


if __name__ == "__main__":
    main()
