"""Local evaluation harness for the optic-disc detector.

Runs ``process.preprocess_image`` + ``process.detect_optic_disc`` over a folder of
fundus images and reports the detection method / confidence distribution, plus
montages of the worst cases so the detections can be checked by eye.

Usage:
    python eval_disc.py --images DIR --out-dir DIR [--limit N] [--working-size 768]
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from process import detect_optic_disc, preprocess_image  # noqa: E402

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def collect_images(root: Path, limit: int | None) -> list[Path]:
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if limit:
        paths = paths[:limit]
    return paths


def montage(rows: list[dict], images: dict[str, np.ndarray], out: Path, cols: int = 4) -> None:
    if not rows:
        return
    tile = 320
    rows_n = math.ceil(len(rows) / cols)
    canvas = np.full((rows_n * tile, cols * tile, 3), 255, dtype=np.uint8)
    for i, row in enumerate(rows):
        r, c = divmod(i, cols)
        img = images[row["image_id"]].copy()
        h, w = img.shape[:2]
        scale = tile / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
        cx, cy = row["cx"] * scale, row["cy"] * scale
        rad = max(row["diameter"] * scale / 2.0, 2.0)
        colour = (0, 200, 0) if row["method"] != "fallback" else (0, 0, 255)
        cv2.circle(img, (int(round(cx)), int(round(cy))), int(round(rad)), colour, 2)
        cv2.drawMarker(img, (int(round(cx)), int(round(cy))), colour, cv2.MARKER_CROSS, 12, 2)
        label = f"{row['method'][:14]} {row['confidence']:.2f}"
        cv2.putText(img, label, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
        cv2.putText(img, row["image_id"][:22], (4, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 30, 30), 1, cv2.LINE_AA)
        h2, w2 = img.shape[:2]
        r0, c0 = r * tile, c * tile
        canvas[r0 : r0 + h2, c0 : c0 + w2] = img
        cv2.rectangle(canvas, (c0, r0), (c0 + tile - 1, r0 + tile - 1), (200, 200, 200), 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), canvas)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--working-size", type=int, default=768)
    ap.add_argument("--min-conf", type=float, default=0.55)
    args = ap.parse_args()

    root = Path(args.images)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = collect_images(root, args.limit)
    if not paths:
        raise SystemExit(f"no images under {root}")

    rows: list[dict] = []
    previews: dict[str, np.ndarray] = {}
    errors = 0
    for path in paths:
        try:
            image, mask = preprocess_image(path, working_size=(args.working_size, args.working_size))
        except Exception as exc:  # noqa: BLE001
            errors += 1
            print(f"preprocess failed {path.name}: {exc}")
            continue
        info = detect_optic_disc(image, mask)
        (cx, cy), diam = info["center"], float(info["diameter"])
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        bgr = cv2.resize(bgr, (args.working_size, args.working_size), interpolation=cv2.INTER_AREA)
        rows.append(
            {
                "image_id": path.stem,
                "method": str(info["method"]),
                "confidence": round(float(info["confidence"]), 4),
                "cx": round(float(cx), 2),
                "cy": round(float(cy), 2),
                "diameter": round(diam, 2),
                "ok": bool(info["method"] != "fallback" and float(info["confidence"]) >= args.min_conf),
            }
        )
        if len(previews) < 400:
            previews[path.stem] = bgr

    csv_path = out_dir / "disc_eval.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    n = len(rows)
    n_fallback = sum(r["method"] == "fallback" for r in rows)
    n_ok = sum(r["ok"] for r in rows)
    confs = [r["confidence"] for r in rows if r["method"] != "fallback"]
    print(f"images          : {n}  (preprocess errors: {errors})")
    print(f"fallback        : {n_fallback} ({100.0 * n_fallback / max(n, 1):.1f}%)")
    print(f"ok (>= {args.min_conf:.2f})     : {n_ok} ({100.0 * n_ok / max(n, 1):.1f}%)")
    if confs:
        print(
            "confidence      : min %.3f  median %.3f  max %.3f"
            % (min(confs), float(np.median(confs)), max(confs))
        )
    methods: dict[str, int] = {}
    for r in rows:
        methods[r["method"]] = methods.get(r["method"], 0) + 1
    print("methods         :", dict(sorted(methods.items(), key=lambda kv: -kv[1])))

    fallbacks = [r for r in rows if r["method"] == "fallback"][:8]
    low = sorted([r for r in rows if r["method"] != "fallback"], key=lambda r: r["confidence"])[:8]
    montage(fallbacks, previews, out_dir / "montage_fallback.png")
    montage(low, previews, out_dir / "montage_lowconf.png")
    print(f"wrote {csv_path} + montages in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
