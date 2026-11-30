#!/usr/bin/env python
"""Choose registration gates from data using the per-pair log of a calibration run.

Workflow
  1. python scripts/build_library.py --source coph100 --calibration --pair-log data/calib_log.jsonl
     (no gate rejects; every pair that can be processed gets its TRE and diagnostics)
  2. python scripts/analyze_pair_log.py --log data/calib_log.jsonl --out-dir audit/calibration
  3. run the rebuild command printed below (also written to rebuild_command.txt). RetinaRegNet
     outputs are cached, so the rebuild does not rerun it.

A pair is "good" when mean TRE <= --good-tre-px and max TRE <= --good-max-factor x that
(512-px working frame). For each diagnostic (cycle-consistency p95, conversion refit
mean/p95, minimum Jacobian) the script sweeps the threshold, and picks the most permissive
value that keeps precision (fraction of admitted pairs that are good) >= --min-precision on
a calibration half of the PATIENTS; the combined gates are then checked on the held-out half.

Outputs: status_counts.png, tre_vs_diagnostics.png, pair_table.csv, and - only when there
are enough pairs with a TRE - gate_sweeps.png, suggested_gates.json and rebuild_command.txt.
The disc gate is reported separately because it cannot be calibrated (it only rejects the
detector's fallback frames).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

GOOD, BAD = "#2a9d4b", "#d1495b"
# (gate name in build_library, derived column, direction: "le" keep value <= t, "ge" keep value >= t)
GATES = [
    ("cycle_p95_px", "cycle_p95_px", "le"),
    ("refit_mean_px", "refit_mean_worst", "le"),
    ("refit_p95_px", "refit_p95_worst", "le"),
    ("min_jacobian_det", "min_jac_worst", "ge"),
]


def load_log(path: Path) -> list[dict]:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        raise SystemExit(f"{path} is empty")
    return records


def column(records: list[dict], key: str) -> np.ndarray:
    out = np.full(len(records), np.nan)
    for i, rec in enumerate(records):
        value = rec.get(key)
        if value is not None:
            try:
                out[i] = float(value)
            except (TypeError, ValueError):
                pass
    return out


def derived(records: list[dict]) -> dict[str, np.ndarray]:
    cols = {k: column(records, k) for k in (
        "tre_mean_px", "tre_max_px", "cycle_p95_px", "session_gap", "tre_identity_mean_px", "tre_sift_affine_mean_px",
        "conv_fwd_refit_mean_px", "conv_rev_refit_mean_px", "conv_fwd_refit_p95_px", "conv_rev_refit_p95_px",
        "conv_fwd_min_jacobian_det", "conv_rev_min_jacobian_det", "disc_scale_m", "disc_scale_f")}
    # the builder applies one gate to BOTH conversions, so calibrate on the worse of the two
    with np.errstate(all="ignore"):
        cols["refit_mean_worst"] = np.fmax(cols["conv_fwd_refit_mean_px"], cols["conv_rev_refit_mean_px"])
        cols["refit_p95_worst"] = np.fmax(cols["conv_fwd_refit_p95_px"], cols["conv_rev_refit_p95_px"])
        cols["min_jac_worst"] = np.fmin(cols["conv_fwd_min_jacobian_det"], cols["conv_rev_min_jacobian_det"])
        hi = np.fmax(cols["disc_scale_m"], cols["disc_scale_f"]); lo = np.fmin(cols["disc_scale_m"], cols["disc_scale_f"])
        cols["disc_scale_ratio"] = hi / np.maximum(lo, 1e-6)
    return cols


def reason_label(rec: dict) -> str:
    reason = rec.get("reason") or ""
    message = rec.get("message") or ""
    if reason == "retinareg_runner_failed":
        if "RANSAC" in message:
            return "retinareg: too few RANSAC inliers"
        if re.search(r"matches after filtering", message):
            return "retinareg: too few matches"
        return "retinareg: other failure"
    return reason or rec.get("status", "?")


def status_chart(records: list[dict], out: Path) -> Counter:
    counts: Counter = Counter()
    for rec in records:
        status = rec.get("status")
        if status == "kept":
            counts["kept"] += 1
        elif status == "calibration_only":
            for failure in rec.get("gate_failures") or ["(none)"]:
                counts[f"would reject: {failure}"] += 1
            counts["pairs failing >= 1 gate"] += 1
        elif status == "below_quality_threshold":
            counts["below quality threshold"] += 1
        else:
            counts[f"rejected: {reason_label(rec)}"] += 1
    labels = sorted(counts, key=lambda k: -counts[k])
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(labels) + 1.6))
    ax.barh(labels[::-1], [counts[k] for k in labels][::-1], color="#4477aa")
    for y, k in enumerate(labels[::-1]):
        ax.text(counts[k], y, f" {counts[k]}", va="center", fontsize=8)
    ax.set_title(f"{len(records)} attempted pairs"); ax.set_xlabel("pairs")
    fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)
    return counts


def scatter_panels(cols: dict[str, np.ndarray], good: np.ndarray, limit: float, out: Path) -> None:
    tre = cols["tre_mean_px"]
    panels = [
        ("cycle_p95_px", "cycle-consistency p95 (px)", "log"),
        ("refit_mean_worst", "conversion refit mean, worse of fwd/rev (px)", "log"),
        ("refit_p95_worst", "conversion refit p95, worse of fwd/rev (px)", "log"),
        ("min_jac_worst", "min Jacobian det, worse of fwd/rev", "symlog"),
        ("session_gap", "session gap", "linear"),
        ("disc_scale_ratio", "disc scale ratio between the two images", "log"),
        ("tre_identity_mean_px", "TRE of doing nothing (identity), px", "log"),
        ("tre_sift_affine_mean_px", "TRE of the SIFT affine, px", "log"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    rng = np.random.default_rng(0)
    for ax, (key, label, scale) in zip(axes.ravel(), panels):
        x = cols[key].copy(); y = tre
        ok = np.isfinite(x) & np.isfinite(y)
        if key == "session_gap":
            x = x + rng.uniform(-0.12, 0.12, len(x))
        if scale == "log":
            ok &= x > 0
        ax.scatter(x[ok & good], y[ok & good], s=16, c=GOOD, alpha=0.75, label=f"good ({int((ok & good).sum())})")
        ax.scatter(x[ok & ~good], y[ok & ~good], s=16, c=BAD, alpha=0.75, label=f"bad ({int((ok & ~good).sum())})")
        ax.axhline(limit, color="k", ls="--", lw=0.8)
        if key in ("tre_identity_mean_px", "tre_sift_affine_mean_px") and ok.any():
            lo, hi = np.nanmin(np.r_[x[ok], y[ok]]), np.nanmax(np.r_[x[ok], y[ok]])
            ax.plot([lo, hi], [lo, hi], color="grey", lw=0.8)       # y = x: registration no better than baseline
        ax.set_xscale(scale, **({"linthresh": 0.1} if scale == "symlog" else {}))
        ax.set_yscale("log")
        ax.set_xlabel(label, fontsize=8); ax.set_ylabel("mean TRE of the RetinaRegNet TPS (px)", fontsize=8)
        ax.legend(fontsize=7)
    fig.suptitle("registration error vs. diagnostics (dashed = 'good' limit)", fontsize=11)
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def admitted(values: np.ndarray, threshold: float, direction: str) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return (values <= threshold) if direction == "le" else (values >= threshold)


def sweep(values: np.ndarray, good: np.ndarray, usable: np.ndarray, direction: str, n: int = 60):
    v = values[usable]
    if not len(v):
        return np.array([]), np.array([]), np.array([])
    candidates = np.unique(np.quantile(v, np.linspace(0.02, 1.0, n)))
    counts, precision = [], []
    for t in candidates:
        mask = usable & admitted(values, t, direction)
        counts.append(int(mask.sum())); precision.append(float(good[mask].mean()) if mask.any() else np.nan)
    return candidates, np.array(counts), np.array(precision)


def choose(values, good, usable, direction, min_precision, min_admit):
    candidates, counts, precision = sweep(values, good, usable, direction)
    best = None
    for t, c, p in zip(candidates, counts, precision):
        if c >= min_admit and np.isfinite(p) and p >= min_precision:
            if best is None or (direction == "le" and t > best) or (direction == "ge" and t < best):
                best = float(t)
    return best


def joint_mask(cols: dict[str, np.ndarray], chosen: dict[str, float]) -> np.ndarray:
    mask = np.ones(len(cols["tre_mean_px"]), bool)
    for name, column_name, direction in GATES:
        if chosen.get(name) is not None:
            mask &= admitted(cols[column_name], chosen[name], direction)
    return mask


def gate_curves(cols, good, usable, chosen, out: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(18, 7), sharex="col")
    for j, (name, column_name, direction) in enumerate(GATES):
        values = cols[column_name]
        t, counts, precision = sweep(values, good, usable, direction)
        axes[0, j].plot(t, counts, color="#4477aa"); axes[0, j].set_title(f"{name}", fontsize=10)
        axes[0, j].set_ylabel("pairs admitted")
        axes[1, j].plot(t, precision, color=GOOD); axes[1, j].set_ylabel("precision (fraction good)")
        axes[1, j].set_ylim(0, 1.02); axes[1, j].set_xlabel(f"threshold ({'<=' if direction == 'le' else '>='})")
        if chosen.get(name) is not None:
            for ax in axes[:, j]:
                ax.axvline(chosen[name], color="k", ls="--", lw=0.9)
        if column_name in ("cycle_p95_px", "refit_mean_worst", "refit_p95_worst"):
            for ax in axes[:, j]:
                ax.set_xscale("log")
    fig.suptitle("gate sweeps on all pairs with a TRE (dashed = suggested threshold)", fontsize=11)
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def describe(mask: np.ndarray, good: np.ndarray, patients: np.ndarray) -> dict:
    n = int(mask.sum())
    return {"pairs": n, "patients": int(len(set(patients[mask]))) if n else 0,
            "precision": round(float(good[mask].mean()), 3) if n else None}


def build_script_ref() -> str:
    """Path to build_library.py as seen from the current working directory."""
    script = Path(__file__).resolve().parent / "build_library.py"
    try:
        return str(script.relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(script)


def disc_gate_report(records: list[dict]) -> None:
    """Explain the disc gate: it rejects fallbacks, so no threshold can relax it."""
    def fell_back(rec: dict) -> bool:
        return (str(rec.get("disc_method_m")) in ("fallback", "failed")
                or str(rec.get("disc_method_f")) in ("fallback", "failed")
                or rec.get("disc_conf_m") in (0.0, "0.0") or rec.get("disc_conf_f") in (0.0, "0.0"))

    fallbacks = [rec for rec in records if fell_back(rec)]
    if not fallbacks:
        return
    print(f"\ndisc gate: {len(fallbacks)} of {len(records)} attempted pairs have at least one image where the "
          "optic-disc detector fell back")
    print("  this cannot be tuned with --disc-min-confidence: the detector only returns a detection when its")
    print("  score is >= 0.55 (the default gate), so any lower value just accepts the FOV-centred fallback frame")
    print("  -> inspect the detections, then either improve detect_optic_disc() or pass --no-disc-gate:")
    print("       python scripts/visualize_disc_detections.py --pair-log <log> --image-dir data/.coph100_cache "
          "--out-dir audit/disc")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("calibration_audit"))
    parser.add_argument("--good-tre-px", type=float, default=4.0,
                        help="a pair is good if its mean TRE <= this many px of the 512 working frame")
    parser.add_argument("--good-max-factor", type=float, default=2.5, help="and its max TRE <= factor x the mean limit")
    parser.add_argument("--min-precision", type=float, default=0.90)
    parser.add_argument("--min-admit", type=int, default=5, help="a threshold must admit at least this many pairs")
    parser.add_argument("--calib-fraction", type=float, default=0.5, help="fraction of PATIENTS used to choose thresholds")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    records = load_log(args.log)
    counts = status_chart(records, args.out_dir / "status_counts.png")
    written.append("status_counts.png")
    cols = derived(records)
    patients = np.array([str(r.get("patient")) for r in records])
    tre, tre_max = cols["tre_mean_px"], cols["tre_max_px"]
    usable = np.isfinite(tre) & np.isfinite(tre_max)
    good = usable & (tre <= args.good_tre_px) & (tre_max <= args.good_max_factor * args.good_tre_px)

    print(f"\n{len(records)} attempted pairs, {int(usable.sum())} with a TRE ({len(set(patients[usable]))} patients), "
          f"{int(good.sum())} good (mean TRE <= {args.good_tre_px} px)")
    print("outcomes: " + ", ".join(f"{k}={v}" for k, v in counts.most_common(8)))
    if not any(r.get("calibration") for r in records):
        print("\nWARNING: this log is not from a --calibration run. Pairs rejected by earlier gates have no TRE, so the "
              "thresholds below describe only the pairs that got that far (selection bias). Rerun with --calibration.")
    if usable.sum() < 12:
        print(f"\nToo few pairs with a TRE to calibrate: {int(usable.sum())} from "
              f"{len(set(patients[usable]))} patient(s), need >= 12 and enough patients for the "
              "calibration/validation split (about 8+).")
        print("gate_sweeps.png, suggested_gates.json and rebuild_command.txt were NOT written.")
        print("  next: rerun the calibration on more pairs/patients, e.g.")
        print(f"    python {build_script_ref()} --source coph100 --calibration "
              "--pair-log data/calib_v2.jsonl --max-attempts 200")
        print("  use a NEW --pair-log: an existing one is only reused with --append-log/--overwrite-log.")

    scatter_panels(cols, good, args.good_tre_px, args.out_dir / "tre_vs_diagnostics.png")
    written.append("tre_vs_diagnostics.png")
    disc_gate_report(records)

    chosen: dict[str, float | None] = {}
    split_note = "not enough data"
    if usable.sum() >= 12:
        unique_patients = sorted(set(patients[usable]))
        rng = np.random.default_rng(args.seed)
        rng.shuffle(unique_patients)
        n_cal = max(1, int(round(args.calib_fraction * len(unique_patients)))) if len(unique_patients) > 1 else len(unique_patients)
        cal_patients = set(unique_patients[:n_cal])
        cal = usable & np.isin(patients, list(cal_patients))
        val = usable & ~np.isin(patients, list(cal_patients))
        split_note = f"{len(cal_patients)} calibration patients / {len(unique_patients) - len(cal_patients)} validation patients"
        for name, column_name, direction in GATES:
            chosen[name] = choose(cols[column_name], good, cal, direction, args.min_precision, args.min_admit)
        gate_curves(cols, good, usable, chosen, args.out_dir / "gate_sweeps.png")
        written.append("gate_sweeps.png")

        print(f"\nthresholds chosen on the calibration split ({split_note}); precision >= {args.min_precision}:")
        for name, column_name, direction in GATES:
            t = chosen[name]
            if t is not None:
                note = f"{t:.3f}"
            else:
                _, c_, p_ = sweep(cols[column_name], good, cal, direction)
                ok_ = (c_ >= args.min_admit) & np.isfinite(p_)
                best = f"best precision with >= {args.min_admit} pairs: {np.nanmax(p_[ok_]):.2f}" if ok_.any() else "too few pairs"
                note = f"none reaches the precision target ({best}); gate left at its default - lower --min-precision or raise --good-tre-px"
            print(f"  {name:18s} {'<=' if direction == 'le' else '>='} {note}")
        joint = joint_mask(cols, chosen)
        report = {
            "all pairs with TRE": describe(usable, good, patients),
            "admitted by combined gates (calibration split)": describe(cal & joint, good, patients),
            "admitted by combined gates (VALIDATION split)": describe(val & joint, good, patients),
            "admitted by combined gates (everything)": describe(usable & joint, good, patients),
            "currently kept (status=kept)": describe(np.array([r.get("status") == "kept" for r in records]) & usable, good, patients),
        }
        print("\ncombined effect:")
        for label, stats in report.items():
            print(f"  {label:50s} pairs={stats['pairs']:4d} patients={stats['patients']:3d} precision={stats['precision']}")
        validation_pairs = int((val & joint).sum())
        if validation_pairs == 0:
            print("  (no validation pair is admitted: the thresholds may be over-fitted - collect more calibration pairs)")

        suggested = {k: v for k, v in chosen.items() if v is not None}
        suggested["tre_mean_limit_px"] = args.good_tre_px
        suggested["tre_max_limit_px"] = args.good_max_factor * args.good_tre_px
        (args.out_dir / "suggested_gates.json").write_text(json.dumps({
            "gates": suggested, "good_definition": {"mean_tre_px": args.good_tre_px, "max_factor": args.good_max_factor},
            "min_precision": args.min_precision, "split": split_note, "combined_effect": report}, indent=2), encoding="utf-8")
        written.append("suggested_gates.json")
        flag = {"cycle_p95_px": "--cycle-p95", "refit_mean_px": "--refit-mean", "refit_p95_px": "--refit-p95",
                "min_jacobian_det": "--min-jacobian", "tre_mean_limit_px": "--tre-mean-px", "tre_max_limit_px": "--tre-max-px"}
        cli = " ".join(f"{flag[k]} {v:.3f}" for k, v in suggested.items())
        rebuild_log = args.log.with_name(args.log.stem + "_rebuild.jsonl")
        command = (f"python {build_script_ref()} --source coph100 "
                   f"--gates-json {args.out_dir / 'suggested_gates.json'} "
                   f"--pair-log {rebuild_log} --overwrite-log")
        (args.out_dir / "rebuild_command.txt").write_text(command + "\n", encoding="utf-8")
        written.append("rebuild_command.txt")
        print("\nrebuild with (uses the RetinaRegNet cache, so it is fast):")
        print(f"  {command}")
        print(f"  (equivalent explicit flags: {cli})")
        print("notes: (1) once any refit/Jacobian threshold is given, conversions are judged on those instead of the converter's 'ok' flag;")
        print("       (2) gates without a suggested value keep the builder default (cycle p95 = 3.0 px, converter 'ok');")
        print("           add `--cycle-p95 inf` to switch the cycle gate off and let the TRE gate decide.")

    with (args.out_dir / "pair_table.csv").open("w", newline="", encoding="utf-8") as handle:
        keys = ["patient", "eye_id", "image_id_m", "image_id_f", "session_gap", "status", "reason", "tre_mean_px", "tre_max_px",
                "cycle_p95_px", "tre_identity_mean_px", "tre_sift_affine_mean_px", "disc_conf_m", "disc_conf_f"]
        writer = csv.writer(handle)
        writer.writerow(keys + ["refit_mean_worst", "refit_p95_worst", "min_jac_worst", "good"])
        for i, rec in enumerate(records):
            writer.writerow([rec.get(k) for k in keys] + [cols["refit_mean_worst"][i], cols["refit_p95_worst"][i],
                                                          cols["min_jac_worst"][i], bool(good[i])])
    written.append("pair_table.csv")
    print(f"\nwrote {args.out_dir}/ ({', '.join(written)})")


if __name__ == "__main__":
    main()
