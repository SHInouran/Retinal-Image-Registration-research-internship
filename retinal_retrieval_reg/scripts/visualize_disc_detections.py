#!/usr/bin/env python
"""Visual audit of the optic-disc detector (which defines the canonical frame).

Why: canonical displacements are divided by the detected disc scale, so a wrong
disc (or a scale that jumps between two images of the same eye) corrupts every
library field. Look at the detections before trusting the library.

Sources of images (use one or more):
  --library  lib.json   images of the library entries (needs --image-dir)
  --pair-log log.jsonl  images of every attempted pair, incl. rejected ones
  --images   DIR        any folder of fundus images

Outputs in --out-dir:
  disc_montage_01.png ...  detection overlays, WORST (lowest confidence) first
  disc_summary.png         histograms of confidence, scale and scale/FOV ratio
  disc_detections.csv      one row per image
and a console report: detections that need review and eyes whose disc scale is
inconsistent between sessions/images.

Example:
  python visualize_disc_detections.py --library data/coph100_tps_library.json \
      --image-dir data/.coph100_cache --out-dir audit/disc
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from process import canonical_frame, detect_optic_disc, preprocess_image  # noqa: E402
except ImportError:  # run from the project root
    from scripts.process import canonical_frame, detect_optic_disc, preprocess_image  # type: ignore  # noqa: E402

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def collect_images(args) -> tuple[dict[str, dict], list[str]]:
    """image_id -> {"path", "group"} where group = (patient, eye) when known.

    Also returns the ids referenced by --library/--pair-log whose PNG is absent from
    --image-dir, so a wrong cache path is reported instead of silently skipped.
    """
    found: dict[str, dict] = {}
    missing: list[str] = []

    def add(image_id, path, group):
        path = Path(path)
        if not path.exists():
            if image_id not in missing:
                missing.append(image_id)
            return
        found.setdefault(image_id, {"path": path, "group": group})

    image_dir = Path(args.image_dir) if args.image_dir else None
    if args.library:
        if image_dir is None:
            raise SystemExit("--library needs --image-dir (where the PNGs are cached)")
        try:
            payload = json.loads(Path(args.library).read_text(encoding="utf-8"))
        except OSError as exc:
            raise SystemExit(f"cannot read --library {args.library}: {exc}") from exc
        for entry in payload.get("entries", payload) if isinstance(payload, dict) else payload:
            group = (str(entry.get("patient")), str(entry.get("metadata", {}).get("eye_id")))
            for key in ("image_id_m", "image_id_f"):
                image_id = entry.get(key)
                if image_id:
                    add(str(image_id), image_dir / f"{image_id}.png", group)
    if args.pair_log:
        if image_dir is None:
            raise SystemExit("--pair-log needs --image-dir (where the PNGs are cached)")
        try:
            lines = Path(args.pair_log).read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            raise SystemExit(f"cannot read --pair-log {args.pair_log}: {exc}") from exc
        for line in lines:
            if not line.strip():
                continue
            rec = json.loads(line)
            group = (str(rec.get("patient")), str(rec.get("eye_id")))
            for key in ("image_id_m", "image_id_f"):
                if rec.get(key):
                    add(str(rec[key]), image_dir / f"{rec[key]}.png", group)
    if args.images:
        for path in sorted(Path(args.images).rglob("*")):
            if path.suffix.lower() in IMAGE_SUFFIXES:
                add(path.stem, path, (path.parent.name, "?"))
    if not found:
        hint = f" ({len(missing)} referenced PNG(s) are missing from {image_dir})" if missing else ""
        raise SystemExit("no images found - check --library/--pair-log/--images and --image-dir" + hint)
    return found, missing


def analyse(path: Path, min_conf: float) -> dict:
    image, mask = preprocess_image(path, working_size=(512, 512))
    disc = detect_optic_disc(image, mask)
    frame = canonical_frame(image, mask, disc_info=disc)
    fov_r = float(frame["fov_radius"])
    ratio = float(frame["scale"]) / max(fov_r, 1.0)
    ok = frame["disc_method"] != "fallback" and float(frame["disc_confidence"]) >= min_conf
    return {"image": image, "mask": mask, "frame": frame, "ratio": ratio, "ok": bool(ok)}


def draw(ax, result: dict, title: str, ratio_lo: float, ratio_hi: float) -> None:
    frame = result["frame"]
    rgb = cv2.cvtColor(result["image"], cv2.COLOR_GRAY2RGB)
    ax.imshow(rgb, interpolation="nearest")
    cx, cy = frame["center"]
    plausible = ratio_lo <= result["ratio"] <= ratio_hi
    colour = "lime" if (result["ok"] and plausible) else ("orange" if result["ok"] else "red")
    ax.add_patch(plt.Circle((cx, cy), frame["scale"] / 2.0, fill=False, ec=colour, lw=1.6))
    ax.plot([cx], [cy], "+", color=colour, ms=9, mew=1.6)
    fx, fy = frame["fov_center"]
    ax.add_patch(plt.Circle((fx, fy), frame["fov_radius"], fill=False, ec="cyan", lw=0.5, ls=":"))
    ax.set_xlim(-0.5, rgb.shape[1] - 0.5); ax.set_ylim(rgb.shape[0] - 0.5, -0.5)   # keep the image frame
    ax.set_title(title, fontsize=6.5, color=colour)
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(colour); spine.set_linewidth(1.8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--pair-log", type=Path)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--image-dir", type=Path, help="folder with <image_id>.png (the builder's .coph100_cache)")
    parser.add_argument("--out-dir", type=Path, default=Path("disc_audit"))
    parser.add_argument("--min-confidence", type=float, default=0.55, help="the library's disc gate")
    parser.add_argument("--ratio-range", type=float, nargs=2, default=(0.10, 0.40), metavar=("LO", "HI"),
                        help="plausible disc-diameter / FOV-radius range (advisory, orange when outside)")
    parser.add_argument("--per-page", type=int, default=30)
    parser.add_argument("--cols", type=int, default=6)
    parser.add_argument("--max-images", type=int, default=0,
                        help="cap the montage at this many images (0 = all; every image is still analysed)")
    parser.add_argument("--order", choices=("worst", "id", "random"), default="worst")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scale-ratio-flag", type=float, default=1.5,
                        help="flag an eye whose max/min disc scale across its images exceeds this")
    args = parser.parse_args()

    images, missing = collect_images(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if missing:
        print(f"WARNING: {len(missing)} PNG(s) referenced by the log/library are missing from --image-dir "
              f"(e.g. {', '.join(missing[:3])})")
        print("  the builder writes them to data/.coph100_cache by default; check --image-dir")
    rows, results = [], {}
    for image_id, info in images.items():
        try:
            res = analyse(info["path"], args.min_confidence)
        except Exception as exc:  # unreadable image / FOV not found
            print(f"[skip] {image_id}: {exc}")
            continue
        results[image_id] = res
        frame = res["frame"]
        rows.append({
            "image_id": image_id, "patient": info["group"][0], "eye": info["group"][1],
            "disc_x": float(frame["center"][0]), "disc_y": float(frame["center"][1]),
            "disc_scale_px": float(frame["scale"]), "fov_radius_px": float(frame["fov_radius"]),
            "scale_over_fov_radius": res["ratio"], "confidence": float(frame["disc_confidence"]),
            "method": frame["disc_method"], "laterality_guess": frame["laterality"],
            "passes_gate": res["ok"],
            "implausible_scale": not (args.ratio_range[0] <= res["ratio"] <= args.ratio_range[1]),
        })
    if not rows:
        raise SystemExit("no image could be analysed")

    with (args.out_dir / "disc_detections.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

    # ---- montage pages -----------------------------------------------------------
    ordered = list(results)
    if args.order == "worst":
        ordered.sort(key=lambda k: (results[k]["ok"], results[k]["frame"]["disc_confidence"]))
    elif args.order == "random":
        np.random.default_rng(args.seed).shuffle(ordered)
    else:
        ordered.sort()
    if args.max_images:
        ordered = ordered[: args.max_images]
    per_page, cols = args.per_page, args.cols
    for page, start in enumerate(range(0, len(ordered), per_page), start=1):
        chunk = ordered[start:start + per_page]
        nrows = int(np.ceil(len(chunk) / cols))
        fig, axes = plt.subplots(nrows, cols, figsize=(2.6 * cols, 2.8 * nrows), squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")
        for ax, image_id in zip(axes.ravel(), chunk):
            ax.axis("on")
            res = results[image_id]
            f = res["frame"]
            draw(ax, res, f"{image_id[:3]}..{image_id[-9:]}\nconf {f['disc_confidence']:.2f} {f['disc_method']} "
                          f"s={f['scale']:.0f} ({res['ratio']:.2f}) {f['laterality'] or '?'}", *args.ratio_range)
        fig.suptitle("disc detection  (green ok | orange scale outside plausible range | red fails gate)   "
                     "cyan dotted = FOV", fontsize=9)
        fig.tight_layout()
        fig.savefig(args.out_dir / f"disc_montage_{page:02d}.png", dpi=110)
        plt.close(fig)

    # ---- summary histograms -----------------------------------------------------------
    conf = np.array([r["confidence"] for r in rows]); scale = np.array([r["disc_scale_px"] for r in rows])
    ratio = np.array([r["scale_over_fov_radius"] for r in rows])
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    axes[0].hist(conf, bins=20, color="#4477aa"); axes[0].axvline(args.min_confidence, color="r", ls="--", label="gate")
    axes[0].set(title="detector confidence", xlabel="confidence", ylabel="images"); axes[0].legend()
    axes[1].hist(scale, bins=25, color="#66aa77"); axes[1].set(title="disc scale (px, 512 frame)", xlabel="px")
    axes[2].hist(ratio, bins=25, color="#cc8844"); axes[2].axvspan(*args.ratio_range, color="g", alpha=0.15)
    axes[2].set(title="scale / FOV radius (green = plausible)", xlabel="ratio")
    fig.tight_layout(); fig.savefig(args.out_dir / "disc_summary.png", dpi=120); plt.close(fig)

    # ---- console report ---------------------------------------------------------------
    n = len(rows)
    fails = [r for r in rows if not r["passes_gate"]]
    implausible = [r for r in rows if r["implausible_scale"] and r["passes_gate"]]
    print(f"\n{n} images analysed")
    print(f"  fail the disc gate (conf < {args.min_confidence} or fallback): {len(fails)} ({100 * len(fails) / n:.0f}%)")
    print(f"  pass the gate but scale/FOV ratio outside {tuple(args.ratio_range)}: {len(implausible)}")
    print(f"  scale px: min {scale.min():.0f}  median {np.median(scale):.0f}  max {scale.max():.0f}"
          f"  (max/min = {scale.max() / max(scale.min(), 1):.1f}x)")
    by_group = defaultdict(list)
    for r in rows:
        by_group[(r["patient"], r["eye"])].append(r)
    unstable = []
    for key, items in by_group.items():
        if len(items) >= 2:
            spread = max(i["disc_scale_px"] for i in items) / max(min(i["disc_scale_px"] for i in items), 1.0)
            if spread >= args.scale_ratio_flag:
                unstable.append((spread, key, len(items)))
    print(f"  eyes whose disc scale varies >= {args.scale_ratio_flag}x between their own images: {len(unstable)}")
    for spread, key, count in sorted(unstable, reverse=True)[:10]:
        print(f"      patient {key[0]} eye {key[1]}: {spread:.1f}x over {count} images")
    lat_conflict = [k for k, items in by_group.items() if len({i["laterality_guess"] for i in items} - {None}) > 1]
    print(f"  eyes with conflicting laterality guesses (OD and OS): {len(lat_conflict)} of {len(by_group)}"
          + ("  -> laterality from disc position is not reliable; keep the flip off" if lat_conflict else ""))
    print(f"\nwrote {args.out_dir}/disc_montage_*.png, disc_summary.png, disc_detections.csv")


if __name__ == "__main__":
    main()
