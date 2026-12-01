"""Tests for the registration bookkeeping added to build_library.py.

RetinaRegNet and its converter are replaced by mocks with a known exact warp, so these
tests check the *plumbing*: per-pair log, RetinaRegNet cache (incl. cached failures),
configurable gates, calibration mode, session-gap filter, disc gate before RetinaRegNet,
finite descriptors and the no-flip default. They do not validate RetinaRegNet itself.

Run:  python -m unittest test_build_library_bookkeeping -v     (about 1 minute)
Place this file next to the ``scripts`` folder (or inside ``tests/``).
"""
import json, shutil, sys, tempfile, unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
SCRIPTS = next(p for p in (HERE / "scripts", HERE.parent / "scripts") if p.exists())
sys.path.insert(0, str(SCRIPTS))
import build_library as BL                      # noqa: E402


# ---- synthetic fundus image (orange retina, dark vessels, bright disc) ----
def make_fundus(path, disc_xy=(400, 230), seed=0, w=640, h=480):
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.uint8)
    cv2.circle(img, (w // 2, h // 2), 230, (40, 90, 190), -1)           # orange retina (BGR)
    noise = rng.normal(0, 6, (h, w, 3)); img = np.clip(img + noise * (img > 0), 0, 255).astype(np.uint8)
    for _ in range(40):                                                   # dark "vessels"
        p0 = (int(rng.uniform(120, 520)), int(rng.uniform(40, 440))); p1 = (int(p0[0] + rng.normal(0, 60)), int(p0[1] + rng.normal(0, 60)))
        cv2.line(img, p0, p1, (20, 40, 110), int(rng.integers(1, 4)))
    cv2.circle(img, disc_xy, 30, (110, 220, 245), -1)                    # bright disc
    img = cv2.GaussianBlur(img, (3, 3), 0)
    cv2.imwrite(str(path), img); return img


WORK = Path(tempfile.mkdtemp(prefix="bl_bookkeeping_"))
SHIFT = np.array([8.0, -5.0])                    # true moving->fixed shift in the 512 frame
CALLS = {"n": 0}


def identity_plus_shift(sx, sy):
    c = np.zeros(20)
    c[7], c[8], c[9] = 1.0, 0.0, sx             # x' = x + sx  (terms: ... (1,0)=7, (0,1)=8, (0,0)=9)
    c[10 + 8], c[10 + 9] = 1.0, sy              # y' = y + sy
    return c


def fake_runner(first, second, img_size=512, return_matches=True, verbose=False):
    CALLS["n"] += 1
    if "FAILRUN" in first or "FAILRUN" in second:
        raise RuntimeError("too few RANSAC inliers: 12")
    forward = Path(first).stem > Path(second).stem or True
    rng = np.random.default_rng(abs(hash(first + second)) % 2**32)
    moving = rng.uniform(80, 430, (60, 2))
    fixed = moving + SHIFT + rng.normal(0, 0.3, (60, 2))
    # matches are returned in source-image pixels (the builder rescales by 511/(size-1))
    sx, sy = (639.0 / 511.0), (479.0 / 511.0)
    scale = np.array([sx, sy])
    return {"stem_first": Path(first).stem}, {"fixed_points": fixed * scale, "moving_points": moving * scale}


CYCLE_DELTA = {"x": 1.0}
CONV_OK = {"ok": True}


def fake_convert(raw, fixed_path, moving_path, size, mask_loader=None, return_diagnostics=False):
    # forward run is called as (raw, image_f, image_m): moving->fixed shift = +SHIFT
    forward = Path(moving_path).stem < Path(fixed_path).stem      # true moving image = earlier session = smaller stem
    if forward:
        coeffs = identity_plus_shift(*SHIFT)
    else:
        coeffs = identity_plus_shift(*(-SHIFT + np.array([CYCLE_DELTA["x"], 0.0])))
    diagnostics = {"ok": CONV_OK["ok"], "refit_mean_px": 0.6, "refit_p95_px": 1.5, "refit_max_px": 3.0,
                   "min_jacobian_det": 1.0, "n_points": 900, "expansion_err_px": 1e-13, "units": "px"}
    return coeffs, diagnostics


def labelme(points):
    return json.dumps({"shapes": [{"label": str(i + 1), "points": [list(map(float, p))]} for i, p in enumerate(points)]})


class FakeDataset(list):
    pass


def build_dataset(img_dir):
    img_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    rng = np.random.default_rng(3)
    lm_fixed_512 = rng.uniform(100, 410, (10, 2))
    to_orig = np.array([639.0 / 511.0, 479.0 / 511.0])
    plan = [("P1", "E1", s) for s in (1, 2, 3, 5)] + [("P2", "E1", s) for s in (1, 2)] + [("P3", "E1", s) for s in (1, 2)]
    for subj, eye, sess in plan:
        for frame in (1,):
            image_id = f"{subj}_{eye}_S0{sess}_{frame}" + ("_FAILRUN" if subj == "P3" else "")
            path = img_dir / f"src_{image_id}.png"
            make_fundus(path, disc_xy=(400 + 3 * sess, 230 + frame), seed=sess * 10 + frame)
            pil = Image.open(path).convert("RGB")
            # landmark j: fixed position lm_fixed_512[j]; moving position = fixed - SHIFT (true mapping)
            pts_orig = (lm_fixed_512 - SHIFT) * to_orig if sess % 2 else lm_fixed_512 * to_orig
            rows.append({"subject_id": subj, "eye_id": eye, "session": sess, "frame_idx": frame,
                         "image_id": image_id, "image": pil, "control_points": labelme(pts_orig)})
    return FakeDataset(rows)


class TestBuilder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        WORK.mkdir(parents=True, exist_ok=True)
        BL.DEFAULT_DATA_DIR = WORK
        BL.RETINAREG_CACHE_DIR = WORK / ".retinareg_cache"
        BL.COPH100_PAIR_LOG = WORK / "pair_log.jsonl"
        BL._load_retinaregnet_runner = lambda *a, **k: fake_runner
        BL.core_to_moving_to_fixed = fake_convert
        BL.extract_vessel_keypoints = lambda *a, **k: []
        cls.dataset = build_dataset(WORK / "raw")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(WORK, ignore_errors=True)

    def setUp(self):
        BL.clear_rejection_audit()
        CALLS["n"] = 0
        CYCLE_DELTA["x"] = 1.0
        CONV_OK["ok"] = True
        shutil.rmtree(WORK / ".retinareg_cache", ignore_errors=True)

    def build(self, **kw):
        kw.setdefault("library_json", WORK / "lib.json")
        kw.setdefault("pair_log_path", WORK / "pair_log.jsonl")
        kw.setdefault("dataset", self.dataset)
        kw.setdefault("train_patients", {"P1", "P2"})
        kw.setdefault("overwrite_log", True)
        return BL.build_library_from_coph100(**kw)

    def log(self):
        return BL.read_pair_log(WORK / "pair_log.jsonl")

    def test_builds_logs_and_filters_session_gap(self):
        entries = self.build(max_session_gap=2)
        recs = self.log()
        self.assertGreater(len(entries), 0)
        self.assertTrue(all(r["session_gap"] <= 2 for r in recs))
        self.assertTrue(all(r["status"] in ("kept", "rejected", "calibration_only", "below_quality_threshold", "error") for r in recs))
        kept = [r for r in recs if r["status"] == "kept"]
        self.assertEqual(len(kept), len(entries))
        self.assertLess(np.mean([r["tre_mean_px"] for r in kept]), 2.0)           # fake mapping is exact
        self.assertIn("cycle_p95_px", kept[0]); self.assertIn("conv_fwd_refit_p95_px", kept[0])
        summ = json.loads((WORK / "lib_summary.json").read_text())
        self.assertEqual(summ["n_entries"], len(entries)); self.assertEqual(summ["use_flip"], False)
        # no flipping anywhere
        self.assertTrue(all(not e["canonical_frame_m"]["flip"] and not e["canonical_frame_f"]["flip"] for e in entries))

    def test_session_gap_none_adds_pairs(self):
        n2 = len(self.log()) if self.build(max_session_gap=1) is not None else 0
        n_all = (self.build(max_session_gap=None), len(self.log()))[1]
        self.assertGreater(n_all, n2)

    def test_cache_makes_second_run_free(self):
        self.build(max_session_gap=1)
        first_calls = CALLS["n"]
        self.assertGreater(first_calls, 0)
        CALLS["n"] = 0
        self.build(max_session_gap=1)
        self.assertEqual(CALLS["n"], 0, "second run must be served from the cache")
        self.assertTrue(all(r.get("cache_hit_forward") for r in self.log() if r["status"] == "kept"))
        CALLS["n"] = 0
        self.build(max_session_gap=1, use_cache=False)
        self.assertGreater(CALLS["n"], 0)

    def test_cycle_gate_rejects_then_calibration_records(self):
        CYCLE_DELTA["x"] = 5.0                                                   # cycle p95 == 5 px
        entries = self.build(max_session_gap=1)
        self.assertEqual(len(entries), 0)
        recs = self.log()
        self.assertTrue(all(r["reason"] == "forward_backward_consistency_p95" for r in recs))
        self.assertAlmostEqual(recs[0]["cycle_p95_px"], 5.0, delta=0.2)
        reasons = {a["reason"] for a in BL.get_rejection_audit()}
        self.assertIn("forward_backward_consistency_p95", reasons)
        # calibration: same data, nothing rejected, TRE recorded, library still empty
        entries = self.build(max_session_gap=1, calibration=True)
        recs = self.log()
        self.assertEqual(len(entries), 0)
        self.assertTrue(all(r["status"] == "calibration_only" for r in recs))
        self.assertTrue(all(r["tre_mean_px"] is not None for r in recs))
        self.assertIn("forward_backward_consistency_p95", recs[0]["gate_failures"])
        # relaxed gate admits them without recomputing RetinaRegNet
        CALLS["n"] = 0
        entries = self.build(max_session_gap=1, gates={"cycle_p95_px": 8.0})
        self.assertGreater(len(entries), 0)
        self.assertEqual(CALLS["n"], 0)

    def test_conversion_gate_ok_flag_vs_thresholds(self):
        CONV_OK["ok"] = False
        self.assertEqual(len(self.build(max_session_gap=1)), 0)
        self.assertTrue(all(r["reason"] == "conversion_failed" for r in self.log()))
        entries = self.build(max_session_gap=1, gates={"refit_p95_px": 10.0, "refit_mean_px": 3.0, "min_jacobian_det": 0.05})
        self.assertGreater(len(entries), 0)                                      # thresholds replace the 'ok' flag

    def test_runner_failure_is_a_named_reason_and_cached(self):
        entries = self.build(train_patients={"P3"}, max_session_gap=1)
        self.assertEqual(len(entries), 0)
        recs = self.log()
        self.assertTrue(recs and all(r["reason"] == "retinareg_runner_failed" for r in recs))
        self.assertIn("RANSAC", recs[0]["message"])
        CALLS["n"] = 0
        self.build(train_patients={"P3"}, max_session_gap=1)
        self.assertEqual(CALLS["n"], 0, "failures must be cached too")

    def test_disc_gate_rejects_before_retinaregnet(self):
        entries = self.build(max_session_gap=1, gates={"disc_min_confidence": 0.99})
        self.assertEqual(len(entries), 0)
        self.assertTrue(all(r["reason"] == "disc_gate" for r in self.log()))
        self.assertEqual(CALLS["n"], 0)

    def test_tre_gate_absolute_px(self):
        entries = self.build(max_session_gap=1, gates={"tre_mean_limit_px": 0.001})
        recs = self.log()
        kept = [r for r in recs if r["status"] == "kept"]
        failed = [r for r in recs if r.get("reason") == "tps_verification_failed"]
        self.assertEqual(len(kept), len(entries))
        self.assertTrue(all(r["tre_mean_px"] < 0.001 for r in kept))        # exact synthetic pairs pass
        self.assertTrue(failed and all(r["tre_mean_px"] >= 0.001 for r in failed))
        self.assertTrue(all(abs(r["tre_mean_limit_px"] - 0.001) < 1e-12 for r in recs if r.get("tre_mean_limit_px") is not None))

    def test_descriptor_is_finite_when_local_fit_fails(self):
        flat = WORK / "flat"
        flat.mkdir(exist_ok=True)
        import cv2
        for name in ("a", "b"):
            img = np.zeros((480, 640, 3), np.uint8)
            cv2.circle(img, (320, 240), 230, (40, 90, 190), -1)
            cv2.imwrite(str(flat / f"{name}.png"), img)
        desc, _, _ = BL._pair_mind_features(flat / "a.png", flat / "b.png", np.eye(2, 3),
                                            {"img_A": "x_S01_3", "img_B": "y_S02_4", "n_inliers": 0}, registration_size=512)
        self.assertTrue(np.isfinite(desc["vector"]).all())
        self.assertIn("local_fit_ok", desc)
        # file-name digits must no longer leak into the position group (fov labels -> 0)
        self.assertEqual(desc["groups"]["position"][4], 0.0)
        self.assertEqual(desc["groups"]["position"][5], 0.0)

    def test_flip_is_off_by_default_and_switchable(self):
        im, mm = BL.preprocess_image(WORK / "raw" / "src_P1_E1_S01_1.png", working_size=(512, 512))
        f_off = BL._make_canonical_frame(im, mm)
        self.assertFalse(f_off["flip"])
        im2, mm2 = BL.preprocess_image(WORK / "raw" / "src_P1_E1_S02_1.png", working_size=(512, 512))
        fr = BL._make_canonical_frame(im2, mm2, eye="OS", use_flip=True)
        self.assertTrue(fr["flip"])

    def test_refuses_to_overwrite_an_existing_pair_log(self):
        self.build(max_session_gap=1)
        before = len(self.log())
        with self.assertRaises(FileExistsError):
            self.build(max_session_gap=1, overwrite_log=False)
        self.assertEqual(len(self.log()), before, "the existing log must be untouched")

    def test_limit_bounds_attempts_in_calibration(self):
        # in calibration a pair without gate failures is still kept, so only the attempt count is bounded
        self.build(max_session_gap=None, calibration=True, max_pairs=3)
        self.assertGreater(len(self.log()), 0)
        self.assertLessEqual(len(self.log()), 3)

    def test_gates_json_merge_gives_explicit_flags_priority(self):
        path = WORK / "gates.json"
        path.write_text(json.dumps({"gates": {"cycle_p95_px": 5.0, "tre_mean_limit_px": 4.0,
                                              "not_a_gate": 1.0}}), encoding="utf-8")
        merged = BL.merge_gate_overrides(path, {"tre_mean_limit_px": 2.0})
        self.assertEqual(merged["cycle_p95_px"], 5.0)
        self.assertEqual(merged["tre_mean_limit_px"], 2.0)
        self.assertNotIn("not_a_gate", merged)
        with self.assertRaises(SystemExit):
            BL.merge_gate_overrides(WORK / "does_not_exist.json")

    def test_fov_frame_mode_anchors_on_the_fov_circle(self):
        im, mm = BL.preprocess_image(WORK / "raw" / "src_P1_E1_S01_1.png", working_size=(512, 512))
        disc_frame = BL._make_canonical_frame(im, mm)
        self.assertNotEqual(disc_frame["disc_method"], "fov_anchor")

        old = BL.FRAME_MODE
        try:
            BL.FRAME_MODE = "fov"
            frame = BL._make_canonical_frame(im, mm)
        finally:
            BL.FRAME_MODE = old

        valid = mm > 0
        ys, xs = np.nonzero(valid)
        fov_r = max(xs.max() - xs.min(), ys.max() - ys.min()) / 2.0
        self.assertEqual(frame["disc_method"], "fov_anchor")
        self.assertAlmostEqual(float(frame["center"][0]), float(xs.mean()), places=6)
        self.assertAlmostEqual(float(frame["center"][1]), float(ys.mean()), places=6)
        self.assertAlmostEqual(float(frame["scale"]), 0.28 * fov_r, places=6)
        self.assertFalse(frame["flip"])
        # the same eye at a different visit must get the same anchor (FOV, not disc)
        im2, mm2 = BL.preprocess_image(WORK / "raw" / "src_P1_E1_S02_1.png", working_size=(512, 512))
        try:
            BL.FRAME_MODE = "fov"
            frame2 = BL._make_canonical_frame(im2, mm2)
        finally:
            BL.FRAME_MODE = old
        self.assertAlmostEqual(float(frame2["scale"]), float(frame["scale"]), delta=1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

