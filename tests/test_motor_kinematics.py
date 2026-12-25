"""Comprehensive unit and end-to-end tests for Stage A motor kinematics (i46-06)."""

from __future__ import annotations

import math
from pathlib import Path
import time

import numpy as np
import pytest

from hw_score_sim import (
    expressive_glyphs,
    glyph_variants,
    motor_kinematics as mk,
    renderer,
    stroke_engine,
    structural_glyphs,
    styles,
)


def _make_single_note_xml(
    *,
    stem_dir_xml: str = "",
    note_type: str = "quarter",
    step: str = "C",
    octave: int = 5,
    n_notes: int = 4,
    accidental: str = "",
    slur: bool = False,
    beamed: bool = False,
    voices: int = 1,
) -> str:
    acc_tag = f"<accidental>{accidental}</accidental>" if accidental else ""
    stem_tag = f"<stem>{stem_dir_xml}</stem>" if stem_dir_xml else ""
    dur_map = {"whole": 16, "half": 8, "quarter": 4, "eighth": 2, "16th": 1}
    dur = dur_map[note_type]
    notes_xml: list[str] = []
    for i in range(n_notes):
        notations = ""
        if slur and i == 0:
            notations = '<notations><slur type="start" number="1"/></notations>'
        elif slur and i == n_notes - 1:
            notations = '<notations><slur type="stop" number="1"/></notations>'
        beam_tag = ""
        if beamed:
            if i == 0:
                beam_tag = '<beam number="1">begin</beam>'
            elif i == n_notes - 1:
                beam_tag = '<beam number="1">end</beam>'
            else:
                beam_tag = '<beam number="1">continue</beam>'
        step_i = ["C", "D", "E", "F", "G", "A", "B"][(i + 0) % 7] if n_notes > 1 else step
        notes_xml.append(
            f"<note><pitch><step>{step_i}</step><octave>{octave}</octave></pitch>"
            f"<duration>{dur}</duration><voice>1</voice><type>{note_type}</type>"
            f"{acc_tag}{stem_tag}{beam_tag}{notations}</note>"
        )
    if voices >= 2:
        notes_xml.append(
            "<backup><duration>16</duration></backup>"
            "<note><pitch><step>C</step><octave>4</octave></pitch>"
            "<duration>16</duration><voice>2</voice><type>whole</type></note>"
        )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="3.1">'
        '<part-list><score-part id="P1"><part-name>Test</part-name></score-part></part-list>'
        '<part id="P1"><measure number="1">'
        '<attributes><divisions>4</divisions><key><fifths>0</fifths></key>'
        '<time><beats>4</beats><beat-type>4</beat-type></time>'
        '<clef><sign>G</sign><line>2</line></clef></attributes>'
        f'{"".join(notes_xml)}'
        "</measure></part></score-partwise>"
    )


def _find_style(name: str) -> dict:
    return dict(styles.get_style(name))


def _estimate_ink_centroid_y(img_arr: np.ndarray, cx: float, cy: float, sp: float) -> float:
    h, w = img_arr.shape[:2]
    x0 = max(0, int(math.floor(cx - 0.85 * sp)))
    x1 = min(w, int(math.ceil(cx + 0.85 * sp)) + 1)
    y0 = max(0, int(math.floor(cy - 0.70 * sp)))
    y1 = min(h, int(math.ceil(cy + 0.70 * sp)) + 1)
    patch = img_arr[y0:y1, x0:x1].astype(np.float64) / 255.0
    lum = 0.299 * patch[..., 0] + 0.587 * patch[..., 1] + 0.114 * patch[..., 2]
    bg = float(np.percentile(lum, 95.0))
    ink = np.clip(bg - lum, 0.0, 1.0)
    # Exclude light staff lines
    ink = np.where(ink > 0.25, ink, 0.0)
    yy = np.arange(y0, y1, dtype=np.float64)[:, None]
    wsum = float(np.sum(ink))
    assert wsum > 1.0, "Expected dark notehead ink in patch"
    return float(np.sum(yy * ink) / wsum)


# ---------------------------------------------------------------------------
# 1. Pure-NumPy Abramowitz-Stegun erf & Sigma-Lognormal causality/finiteness
# ---------------------------------------------------------------------------

def test_erf_as_accuracy_and_odd_symmetry() -> None:
    xs = np.linspace(-6.0, 6.0, 2401)
    got = mk.erf_as(xs)
    ref = np.array([math.erf(float(v)) for v in xs], dtype=np.float64)
    assert np.all(np.isfinite(got))
    assert float(np.max(np.abs(got - ref))) <= 2e-7
    assert np.allclose(mk.erf_as(-xs), -mk.erf_as(xs), atol=0.0, rtol=0.0)
    assert float(mk.erf_as(0.0)) == 0.0


def test_sigma_lognormal_causal_finite_and_normalized() -> None:
    t = np.linspace(0.0, 1.5, 601)
    t0 = np.array([0.0, 0.25, 0.80])
    mu = np.array([-1.1, -1.3, -1.5])
    sigma = np.array([0.02, 0.08, 0.35])  # 0.02 must clamp to 0.08
    theta_s = np.array([0.2, -0.5, 1.0])
    theta_e = np.array([0.9, 0.4, -0.2])

    lam, theta = mk.sigma_lognormal_pulses(t, t0, mu, sigma, theta_s, theta_e, normalize_discrete=True)
    assert np.all(np.isfinite(lam))
    assert np.all(np.isfinite(theta))

    for i in range(len(t0)):
        pre_mask = t <= t0[i] + 1e-12
        assert np.all(lam[i, pre_mask] == 0.0)
        assert np.all(theta[i, pre_mask] == theta_s[i])

    # Discrete pulse mass normalization check
    dt = np.diff(t)
    w = np.empty_like(t)
    w[0] = 0.5 * dt[0]
    w[-1] = 0.5 * dt[-1]
    w[1:-1] = 0.5 * (dt[:-1] + dt[1:])
    masses = np.sum(lam * w[None, :], axis=1)
    assert np.allclose(masses, 1.0, atol=1e-10)

    pts, spd, _ = mk.sigma_lognormal_trajectory(
        t, t0, mu, sigma, np.array([10.0, 8.0, 6.0]), theta_s, theta_e, start_xy=(5.0, 7.0)
    )
    assert np.all(np.isfinite(pts))
    assert np.all(np.isfinite(spd))
    assert np.allclose(pts[0], [5.0, 7.0])


def test_zoh_spring_damper_unconditional_stability() -> None:
    rng = np.random.default_rng(7)
    waypoints = np.cumsum(rng.normal(0.0, 5.0, size=(32, 2)), axis=0)
    for omega_n in (0.1, 12.0, 120.0, 1e5):
        for dt in (1e-5, 0.02, 1.0, 50.0):
            for zeta in (0.45, 0.65, 0.85, 1.0, 2.5):
                out, vel = mk.zoh_spring_damper_filter(waypoints, omega_n=omega_n, zeta=zeta, dt=dt, pin_endpoints=True)
                assert out.shape == waypoints.shape
                assert vel.shape == waypoints.shape
                assert np.all(np.isfinite(out))
                assert np.all(np.isfinite(vel))
                assert np.allclose(out[0], waypoints[0])
                assert np.allclose(out[-1], waypoints[-1])
                # Never blows up far beyond waypoint envelope
                span = float(np.max(np.abs(waypoints))) + 1.0
                assert float(np.max(np.abs(out))) < span * 5.0


def test_lut_cache_bounded_and_closure_exact() -> None:
    mk._unit_open_stroke_lut.cache_clear()
    for d in np.linspace(0.06, 0.42, 6):
        for s in np.linspace(0.12, 0.48, 10):
            for z in np.linspace(0.45, 0.85, 6):
                mk.synthesize_open_stroke(
                    np.array([[0.0, 0.0], [30.0, 40.0]]),
                    {"motor_overlap_dt0": d, "motor_sigma": s, "motor_damping_zeta": z},
                )
    info = mk._unit_open_stroke_lut.cache_info()
    assert info.maxsize <= 128
    assert info.currsize <= 128

    # Open stroke endpoint-affine pinning
    p0 = np.array([12.5, 44.0])
    p1 = np.array([78.2, 11.3])
    out_open, wp = mk.synthesize_open_stroke(np.vstack((p0, p1)), {"motor_sigma": 0.08}, mk.make_motor_rng(1, 0, 0, "t"))
    assert np.allclose(out_open[0], p0)
    assert np.allclose(out_open[-1], p1)
    u = np.linspace(0.0, 1.0, 25)
    vals = wp(u)
    assert float(np.min(vals)) >= 0.72 - 1e-12
    assert float(np.max(vals)) <= 1.38 + 1e-12

    # Closed loop zero-mean centroid projection
    raw_loop = np.column_stack((np.cos(np.linspace(0, 2 * math.pi, 20)) * 5.0 + 3.0, np.sin(np.linspace(0, 2 * math.pi, 20)) * 3.0 - 2.0))
    proj = mk.project_zero_mean_centroid(raw_loop, (10.0, 20.0))
    assert np.allclose(np.mean(proj, axis=0), [10.0, 20.0], atol=1e-12)


# ---------------------------------------------------------------------------
# 2. Resolver balance, short-circuit, and profile exclusions
# ---------------------------------------------------------------------------

def test_resolver_short_circuit_and_exclusions() -> None:
    st = _find_style("baroque_quill_neat")
    res_off = mk.resolve_page_motor_kinematics(st, seed=123, motor_physics_prob=0.0)
    assert res_off["enabled"] is False
    assert res_off["active"] is False
    assert res_off["mode"] == "off"
    assert res_off["micro_v6_fields"] == {}

    excluded_variants = [
        {"name": "tablet", "is_tablet_stylus": True},
        {"name": "exact", "exact_archetype": True},
        {"name": "archival", "dense_archival": True},
        {"name": "hairline", "hairline_ink_mode": "light_quill"},
        {"name": "faint_pencil", "ink_contrast_mode": "dark_staff_faint_pencil"},
        {"name": "dark_staff_faint_pencil_custom"},
        {"name": "jazz_leadsheet", "modern_preset": "jazz_leadsheet"},
        {"name": "custom_jl", "base_style_name": "jazz_leadsheet_v2"},
    ]
    for ex_st in excluded_variants:
        res = mk.resolve_page_motor_kinematics(ex_st, seed=99, motor_physics_prob=1.0)
        assert res["active"] is False, f"Expected excluded for {ex_st}"
        assert res["micro_v6_fields"] == {"motor_physics_mode": "off"}


def test_resolver_mode_and_bin_balance() -> None:
    st = _find_style("baroque_quill_neat")
    mode_counts = {m: 0 for m in mk.MOTOR_PHYSICS_MODES}
    dt0_counts = {b: 0 for b in mk.MOTOR_BINS}
    sig_counts = {b: 0 for b in mk.MOTOR_BINS}
    zet_counts = {b: 0 for b in mk.MOTOR_BINS}
    n_pages = 300
    for s in range(n_pages):
        res = mk.resolve_page_motor_kinematics(st, seed=1000 + s, motor_physics_prob=1.0)
        assert res["active"] is True
        mv = res["micro_v6_fields"]
        assert set(mv.keys()) == {"motor_physics_mode", "motor_dt0_bin", "motor_sigma_bin", "motor_zeta_bin"}
        mode_counts[mv["motor_physics_mode"]] += 1
        dt0_counts[mv["motor_dt0_bin"]] += 1
        sig_counts[mv["motor_sigma_bin"]] += 1
        zet_counts[mv["motor_zeta_bin"]] += 1
    for m, cnt in mode_counts.items():
        assert cnt / n_pages >= 0.25, f"Mode {m} under-represented: {cnt}/{n_pages}"
    for counts in (dt0_counts, sig_counts, zet_counts):
        for b, cnt in counts.items():
            assert cnt / n_pages >= 0.22, f"Bin {b} under-represented: {cnt}/{n_pages}"


# ---------------------------------------------------------------------------
# 3. Control determinism & handoff_meta["micro_v6"] schema
# ---------------------------------------------------------------------------

def test_renderer_control_bit_identical_and_no_motor_keys(tmp_path: Path) -> None:
    xml_path = tmp_path / "score.musicxml"
    xml_path.write_text(_make_single_note_xml(n_notes=4, accidental="sharp", slur=True), encoding="utf-8")
    p1 = tmp_path / "c1.png"
    p2 = tmp_path / "c2.png"

    st_override = _find_style("baroque_quill_neat")
    st_override["motor_physics_prob"] = 1.0  # Explicit kwarg 0.0 must override!

    gt1 = renderer.render_score_handwritten(xml_path, "baroque_quill_neat", p1, seed=77, page_w=900, page_h=1100, motor_physics_prob=0.0)
    gt2 = renderer.render_score_handwritten(xml_path, st_override, p2, seed=77, page_w=900, page_h=1100, motor_physics_prob=0.0)

    assert p1.read_bytes() == p2.read_bytes()
    hm = gt1["handoff_meta"]
    assert "micro_v6" not in hm or not any(k.startswith("motor_") for k in hm["micro_v6"])
    assert not any(k.startswith("motor_") for k in hm)


def test_renderer_treatment_micro_v6_schema_active_and_off(tmp_path: Path) -> None:
    xml_path = tmp_path / "score.musicxml"
    xml_path.write_text(_make_single_note_xml(n_notes=4, accidental="flat", slur=True), encoding="utf-8")

    # Active page (motor_physics_prob=1.0 on non-excluded style)
    p_act = tmp_path / "act.png"
    gt_act = renderer.render_score_handwritten(xml_path, "baroque_quill_neat", p_act, seed=101, page_w=900, page_h=1100, motor_physics_prob=1.0)
    mv_act = gt_act["handoff_meta"]["micro_v6"]
    assert mv_act["motor_physics_mode"] in mk.MOTOR_PHYSICS_MODES
    assert mv_act["motor_dt0_bin"] in mk.MOTOR_BINS
    assert mv_act["motor_sigma_bin"] in mk.MOTOR_BINS
    assert mv_act["motor_zeta_bin"] in mk.MOTOR_BINS

    # Excluded / "off" page with motor_physics_prob=1.0
    p_tab = tmp_path / "tab.png"
    st_tab = _find_style("baroque_quill_neat")
    st_tab["is_tablet_stylus"] = True
    gt_tab = renderer.render_score_handwritten(xml_path, st_tab, p_tab, seed=101, page_w=900, page_h=1100, motor_physics_prob=1.0)
    mv_tab = gt_tab["handoff_meta"]["micro_v6"]
    assert mv_tab == {"motor_physics_mode": "off"}

    # Excluded dark_staff_faint_pencil
    p_ds = tmp_path / "ds.png"
    gt_ds = renderer.render_score_handwritten(
        xml_path,
        "baroque_quill_neat",
        p_ds,
        seed=101,
        page_w=900,
        page_h=1100,
        ink_contrast_mode="dark_staff_faint_pencil",
        motor_physics_prob=1.0,
    )
    assert gt_ds["handoff_meta"]["micro_v6"] == {"motor_physics_mode": "off"}

    # Excluded jazz_leadsheet
    p_jl = tmp_path / "jl.png"
    gt_jl = renderer.render_score_handwritten(
        xml_path,
        "jazz_leadsheet",
        p_jl,
        seed=101,
        page_w=900,
        page_h=1100,
        motor_physics_prob=1.0,
    )
    assert gt_jl["handoff_meta"]["micro_v6"] == {"motor_physics_mode": "off"}


# ---------------------------------------------------------------------------
# 4. End-to-end fused "9"/"d" cursive loop pitch centroid & step_to_y sync
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("stem_dir_xml,step,octave", [("", "C", 5), ("", "F", 4), ("up", "E", 4), ("down", "D", 5)])
def test_fused_cursive_loop_pitch_centroid_and_rng_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stem_dir_xml: str, step: str, octave: int
) -> None:
    xml_path = tmp_path / "single.musicxml"
    xml_path.write_text(
        _make_single_note_xml(stem_dir_xml=stem_dir_xml, note_type="quarter", step=step, octave=octave, n_notes=1),
        encoding="utf-8",
    )

    # Pick a seed that resolves to cursive_loop or full_kinematics
    st_base = _find_style("baroque_quill_neat")
    chosen_seed = None
    for s in range(50):
        info = mk.resolve_page_motor_kinematics(st_base, s, 1.0)
        if info["active"] and info["mode"] in ("cursive_loop", "full_kinematics"):
            chosen_seed = s
            break
    assert chosen_seed is not None

    st_treat = dict(st_base)
    st_treat["motor_cursive_loop_prob"] = 1.0
    st_treat["pitch_y_slop_sp"] = 0.0  # isolate motor loop error
    st_treat["clean_paper"] = True
    st_treat["scorestroke_blend"] = 0.0
    st_ctrl = dict(st_base)
    st_ctrl["pitch_y_slop_sp"] = 0.0
    st_ctrl["clean_paper"] = True
    st_ctrl["scorestroke_blend"] = 0.0

    fused_calls: list[dict] = []
    orig_fused = glyph_variants.draw_fused_cursive_notehead_stem

    def _spy_fused(*args, **kwargs):
        res = orig_fused(*args, **kwargs)
        fused_calls.append({"cx": kwargs["cx"], "cy": kwargs["cy"], "sp": kwargs["sp"], "res": res})
        return res

    monkeypatch.setattr(glyph_variants, "draw_fused_cursive_notehead_stem", _spy_fused)

    p_ctrl = tmp_path / "ctrl.png"
    p_treat = tmp_path / "treat.png"
    renderer.render_score_handwritten(xml_path, st_ctrl, p_ctrl, seed=chosen_seed, page_w=900, page_h=700, clean_paper=True, motor_physics_prob=0.0)
    assert len(fused_calls) == 0, "Control must never call draw_fused_cursive_notehead_stem"

    gt_treat = renderer.render_score_handwritten(xml_path, st_treat, p_treat, seed=chosen_seed, page_w=900, page_h=700, clean_paper=True, motor_physics_prob=1.0)

    assert gt_treat["handoff_meta"]["micro_v6"]["motor_physics_mode"] in ("cursive_loop", "full_kinematics")
    assert len(fused_calls) == 1, f"Expected 1 fused loop call, got {len(fused_calls)}"
    assert p_ctrl.read_bytes() != p_treat.read_bytes()

    fc = fused_calls[0]
    assert abs(float(fc["res"]["head_cy"]) - float(fc["cy"])) / float(fc["sp"]) <= 0.025 + 1e-9

    # Check direct synthesizer centroid invariant across both directions
    rng = mk.make_motor_rng(chosen_seed, 0, 0, "direct_loop")
    for sd in (-1, 1):
        for sp in (8.0, 12.0, 16.0):
            res = mk.synthesize_cursive_notehead_stem_loop(
                hx=100.0, ny=120.0, sp=sp, stem_dir=sd, stem_len=3.3 * sp, rng=rng, max_step_px=0.55
            )
            pts = res["pts"]
            assert np.all(np.isfinite(pts))
            head_c = np.mean(pts[res["head_slice"]], axis=0)
            assert abs(float(head_c[1]) - 120.0) / sp <= 0.025 + 1e-9
            assert abs(float(head_c[0]) - 100.0) / sp <= 0.025 + 1e-9
            assert abs(float(res["head_cy"]) - 120.0) / sp <= 0.025 + 1e-9

    # Verify full rendered pixel centroid stays within <= 0.17 * sp of ideal curved staff pitch y
    from PIL import Image

    arr_treat = np.asarray(Image.open(p_treat).convert("RGB"))
    st_gt = gt_treat["systems"][0]["staves"][0]
    sp_gt = float(st_gt["sp"])
    ctrl_pts = np.asarray(st_gt["ctrl_pts"], dtype=np.float64)
    head_cx = float(fc["res"]["head_cx"])
    # Evaluate staff Bezier curve y_mid at actual head_cx
    t_b = float(np.clip((head_cx - float(st_gt["x_left"])) / max(1.0, float(st_gt["x_right"]) - float(st_gt["x_left"])), 0.0, 1.0))
    if len(ctrl_pts) == 4:
        yc_gt = float(
            ((1.0 - t_b) ** 3) * ctrl_pts[0, 1]
            + 3.0 * ((1.0 - t_b) ** 2) * t_b * ctrl_pts[1, 1]
            + 3.0 * (1.0 - t_b) * (t_b ** 2) * ctrl_pts[2, 1]
            + (t_b ** 3) * ctrl_pts[3, 1]
        )
    elif len(ctrl_pts) == 3:
        yc_gt = float(((1.0 - t_b) ** 2) * ctrl_pts[0, 1] + 2.0 * (1.0 - t_b) * t_b * ctrl_pts[1, 1] + (t_b ** 2) * ctrl_pts[2, 1])
    else:
        yc_gt = float(np.interp(head_cx, ctrl_pts[:, 0], ctrl_pts[:, 1]))

    step_map = {"C": 0, "D": 1, "E": 2, "F": 3, "G": 4, "A": 5, "B": 6}
    # B4 is staff center line in G-clef
    diat = octave * 7 + step_map[step] - (4 * 7 + step_map["B"])
    ideal_ny = yc_gt - diat * (sp_gt * 0.5)
    assert abs(float(fc["res"]["head_cy"]) - ideal_ny) / sp_gt <= 0.17
    cy_est = _estimate_ink_centroid_y(arr_treat, head_cx, ideal_ny, sp_gt)
    total_dy_sp = abs(cy_est - ideal_ny) / sp_gt
    assert total_dy_sp <= 0.17, f"Pitch centroid drift {total_dy_sp:.4f} sp > 0.17 sp"


def test_fused_loop_strict_gating_and_scorestroke_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    st_base = _find_style("baroque_quill_neat")
    chosen_seed = next(
        s for s in range(50)
        if mk.resolve_page_motor_kinematics(st_base, s, 1.0)["active"]
        and mk.resolve_page_motor_kinematics(st_base, s, 1.0)["mode"] in ("cursive_loop", "full_kinematics")
    )
    st_treat = dict(st_base)
    st_treat["motor_cursive_loop_prob"] = 1.0
    st_treat["scorestroke_blend"] = 0.0

    fused_calls = 0
    orig_fused = glyph_variants.draw_fused_cursive_notehead_stem

    def _spy(*args, **kwargs):
        nonlocal fused_calls
        fused_calls += 1
        return orig_fused(*args, **kwargs)

    monkeypatch.setattr(glyph_variants, "draw_fused_cursive_notehead_stem", _spy)

    # Disallowed cases: half, whole, beamed, 2-voice
    for label, xml_str in (
        ("half", _make_single_note_xml(note_type="half", n_notes=1)),
        ("whole", _make_single_note_xml(note_type="whole", n_notes=1)),
        ("beamed", _make_single_note_xml(note_type="eighth", n_notes=2, beamed=True)),
        ("two_voice", _make_single_note_xml(note_type="quarter", n_notes=1, voices=2)),
    ):
        xp = tmp_path / f"{label}.musicxml"
        xp.write_text(xml_str, encoding="utf-8")
        fused_calls = 0
        renderer.render_score_handwritten(xp, st_treat, tmp_path / f"{label}.png", seed=chosen_seed, page_w=900, page_h=700, motor_physics_prob=1.0)
        assert fused_calls == 0, f"Fused loop should be gated off for {label}"

    # Verify draw_notehead scorestroke_override kwarg is respected cleanly
    c = stroke_engine.StrokeCanvas(80, 80, (1.0, 1.0, 1.0), rng=np.random.default_rng(1))
    st_ss = dict(st_base)
    st_ss["scorestroke_blend"] = 1.0
    glyph_variants.draw_notehead(c, "quarter", 40.0, 40.0, 12.0, (0.0, 0.0, 0.0), st_ss, np.random.default_rng(2), scorestroke_override=False)
    assert float(np.sum(np.mean(c.buf, axis=2) < 0.7)) > 5.0


def test_stem_overshoot_capped_under_motor_kinematics(monkeypatch: pytest.MonkeyPatch) -> None:
    st = _find_style("baroque_quill_neat")
    st["_motor_physics_active"] = True
    st["_motor_physics_mode"] = "stem_beam"
    st["_motor_seed"] = 7
    st["beam_junction_overshoot_sp"] = 3.0  # maliciously huge; must cap <= 0.42*sp
    st["beam_junction_gap_prob"] = 0.0
    recorded_y_ends: list[float] = []
    orig_dcp = stroke_engine.draw_calligraphic_polyline

    def _spy_dcp(canvas, pts, color_rgb, base_width, style, kind="generic", **kw):
        if kind == "stem":
            recorded_y_ends.append(float(pts[-1, 1]))
        return orig_dcp(canvas, pts, color_rgb, base_width, style, kind=kind, **kw)

    monkeypatch.setattr(glyph_variants, "draw_calligraphic_polyline", _spy_dcp)
    canvas = stroke_engine.StrokeCanvas(100, 120, (1.0, 1.0, 1.0), rng=np.random.default_rng(1))
    sp = 12.0
    glyph_variants.draw_stem_and_flag(
        canvas, 50.0, 80.0, 40.0, sp, 0, True, (0.0, 0.0, 0.0), st, np.random.default_rng(2), beamed=True, scale_length=False
    )
    assert len(recorded_y_ends) >= 1
    assert max(40.0 - y_end for y_end in recorded_y_ends) <= 0.42 * sp + 1e-6


# ---------------------------------------------------------------------------
# 5. Direct module integration: stems/flags, beams, slurs, accidentals
# ---------------------------------------------------------------------------

def test_stem_flag_beam_slur_accidental_motor_integration() -> None:
    st = _find_style("baroque_quill_neat")
    st["_motor_physics_active"] = True
    st["_motor_physics_mode"] = "full_kinematics"
    st["_motor_seed"] = 42
    st["_motor_sys_idx"] = 0
    st["_motor_ev_idx"] = 1
    st["_motor_physics_cfg"] = mk.resolve_page_motor_kinematics(_find_style("baroque_quill_neat"), 42, 1.0)
    st["_motor_physics_cfg"]["mode"] = "full_kinematics"

    canvas = stroke_engine.StrokeCanvas(320, 200, (1.0, 1.0, 1.0), rng=np.random.default_rng(1))
    rng = np.random.default_rng(2)
    glyph_variants.draw_stem_and_flag(canvas, 60.0, 120.0, 80.0, 12.0, 2, True, (0.05, 0.05, 0.05), st, rng)
    glyph_variants.draw_beam(canvas, 90.0, 70.0, 180.0, 75.0, 12.0, (0.05, 0.05, 0.05), st, rng, beam_level=0)
    expressive_glyphs.draw_slur_variant(canvas, 40.0, 150.0, 220.0, 145.0, 1, 12.0, (0.05, 0.05, 0.05), st, rng)
    structural_glyphs.draw_accidental_variant(canvas, 250.0, 100.0, 12.0, "sharp", "classic_neat", st, rng)
    structural_glyphs.draw_accidental_variant(canvas, 280.0, 100.0, 12.0, "flat", "classic_neat", st, rng)

    arr = canvas.buf
    assert np.all(np.isfinite(arr))
    dark_px = int(np.sum(np.mean(arr, axis=2) < 0.7))
    assert dark_px > 200


# ---------------------------------------------------------------------------
# 6. Pinhole safety & hollow counter contrast across sp in [6.5, 14.0]
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("sp", [6.5, 8.0, 10.9, 11.0, 12.5, 14.0])
def test_pinhole_safety_and_hollow_counter_contrast(sp: float) -> None:
    st_no_ph = _find_style("baroque_quill_neat")
    st_no_ph["_motor_physics_active"] = True
    st_no_ph["_motor_physics_mode"] = "full_kinematics"
    st_no_ph["motor_pinhole_prob"] = 0.0
    st_no_ph["_motor_fill_density"] = 1.0
    st_no_ph["ink_dropout"] = 0.0
    st_no_ph["grain_strength"] = 0.0

    st_with_ph = dict(st_no_ph)
    st_with_ph["motor_pinhole_prob"] = 1.0

    rx = sp * 0.62
    ry = sp * 0.45
    c_no = stroke_engine.StrokeCanvas(100, 100, (1.0, 1.0, 1.0), rng=np.random.default_rng(10))
    c_ph = stroke_engine.StrokeCanvas(100, 100, (1.0, 1.0, 1.0), rng=np.random.default_rng(10))
    stroke_engine.draw_filled_blob(c_no, 50.0, 50.0, rx, ry, -22.0, (0.0, 0.0, 0.0), st_no_ph, hollow=False, sp=sp, arch="oval")
    stroke_engine.draw_filled_blob(c_ph, 50.0, 50.0, rx, ry, -22.0, (0.0, 0.0, 0.0), st_with_ph, hollow=False, sp=sp, arch="oval")

    lum_no = np.mean(c_no.buf, axis=2)
    lum_ph = np.mean(c_ph.buf, axis=2)
    if sp < 11.0:
        assert np.allclose(lum_no, lum_ph, atol=1e-6), f"Unexpected pinhole below sp=11.0 (sp={sp})"
    else:
        diff = lum_ph - lum_no
        assert float(np.max(diff)) <= 0.10 + 1e-4, f"max_pinhole_alpha {np.max(diff):.4f} > 0.10"
        mask = lum_no < 0.5
        p95_diff = float(np.percentile(lum_ph[mask], 95.0) - np.percentile(lum_no[mask], 95.0))
        assert p95_diff <= 0.10 + 1e-4, f"p95_diff {p95_diff:.4f} > 0.10"

    # Hollow notehead counter contrast >= 0.22 across sp in [6.5, 14.0]
    c_hol = stroke_engine.StrokeCanvas(100, 100, (1.0, 1.0, 1.0), rng=np.random.default_rng(12))
    glyph_variants.draw_notehead(c_hol, "half", 50.0, 50.0, sp, (0.05, 0.05, 0.05), st_no_ph, np.random.default_rng(13))
    contrast = glyph_variants.measure_hollow_counter_contrast(c_hol.buf, 50.0, 50.0, rx, ry, -22.0)
    assert contrast >= 0.22, f"Hollow counter contrast {contrast:.3f} < 0.22 at sp={sp}"


# ---------------------------------------------------------------------------
# 7. Fast-path draw_calligraphic_polyline equivalence & fused stroke solidity
# ---------------------------------------------------------------------------

def test_motor_fast_path_and_fused_solid_fill() -> None:
    st = _find_style("baroque_quill_neat")
    pts, wp = mk.synthesize_open_stroke(
        np.array([[20.0, 30.0], [20.0, 80.0]]),
        {"motor_overlap_dt0": 0.22, "motor_sigma": 0.24, "motor_damping_zeta": 0.65},
        mk.make_motor_rng(9, 0, 0, "fp"),
        max_step_px=0.45,
    )
    c1 = stroke_engine.StrokeCanvas(120, 120, (1.0, 1.0, 1.0), rng=np.random.default_rng(5))
    c2 = stroke_engine.StrokeCanvas(120, 120, (1.0, 1.0, 1.0), rng=np.random.default_rng(5))
    stroke_engine.draw_calligraphic_polyline(c1, pts, (0.0, 0.0, 0.0), 1.8, st, kind="stem", width_profile=wp, motor_synthesized=True)
    # Non-motor-synthesized with zero wobble/tremor and capped pool must stay finite and close
    st_ref = dict(st)
    st_ref["wobble_px"] = 0.0
    st_ref["tremor_px"] = 0.0
    st_ref["ink_pooling"] = min(float(st.get("ink_pooling", 0.25)), 0.12)
    stroke_engine.draw_calligraphic_polyline(c2, pts, (0.0, 0.0, 0.0), 1.8, st_ref, kind="stem", width_profile=wp, motor_synthesized=False)
    assert np.all(np.isfinite(c1.buf))
    assert float(np.mean(np.abs(c1.buf - c2.buf))) < 0.02

    # Fused "9"/"d" stroke must render solidly inked at center (not hollow!)
    st_f = _find_style("baroque_quill_neat")
    st_f["_motor_physics_active"] = True
    st_f["_motor_physics_mode"] = "cursive_loop"
    c_f = stroke_engine.StrokeCanvas(160, 160, (1.0, 1.0, 1.0), rng=np.random.default_rng(8))
    loop = glyph_variants.draw_fused_cursive_notehead_stem(
        c_f, 80.0, 80.0, 12.0, 1, 40.0, 1, (0.0, 0.0, 0.0), st_f, mk.make_motor_rng(3, 0, 0, "solid")
    )
    cx, cy = int(round(loop["head_cx"])), int(round(loop["head_cy"]))
    center_lum = float(np.mean(c_f.buf[cy - 1 : cy + 2, cx - 1 : cx + 2]))
    assert center_lum < 0.45, f"Fused loop center looks hollow: lum={center_lum:.3f}"


def test_motor_synthesized_preserves_canvas_rng() -> None:
    st = _find_style("wild_rom_beethoven_op131_blots")
    pts = np.array([[20.0, 20.0], [20.0, 80.0]], dtype=np.float64)
    r1 = np.random.default_rng(123)
    c1 = stroke_engine.StrokeCanvas(120, 120, (0.96, 0.94, 0.90), rng=r1)
    stroke_engine.draw_calligraphic_polyline(c1, pts, (0.08, 0.08, 0.08), 2.5, st, kind="stem", motor_synthesized=False)
    a1 = r1.random(4).tolist()

    r2 = np.random.default_rng(123)
    c2 = stroke_engine.StrokeCanvas(120, 120, (0.96, 0.94, 0.90), rng=r2)
    stroke_engine.draw_calligraphic_polyline(c2, pts, (0.08, 0.08, 0.08), 2.5, st, kind="stem", motor_synthesized=True)
    a2 = r2.random(4).tolist()
    assert a1 == a2, f"canvas.rng desynced under motor_synthesized=True: {a1} != {a2}"


# ---------------------------------------------------------------------------
# 8. Performance overhead sanity check
# ---------------------------------------------------------------------------

def test_motor_kinematics_overhead_reasonable(tmp_path: Path) -> None:
    xml_path = tmp_path / "perf.musicxml"
    xml_path.write_text(_make_single_note_xml(n_notes=8, slur=True, beamed=True), encoding="utf-8")
    t0 = time.perf_counter()
    renderer.render_score_handwritten(xml_path, "baroque_quill_neat", tmp_path / "pc.png", seed=42, page_w=1200, page_h=1000, motor_physics_prob=0.0)
    t_ctrl = time.perf_counter() - t0
    t1 = time.perf_counter()
    renderer.render_score_handwritten(xml_path, "baroque_quill_neat", tmp_path / "pt.png", seed=42, page_w=1200, page_h=1000, motor_physics_prob=1.0)
    t_treat = time.perf_counter() - t1
    # Guard against accidental Python loops blowing up runtime (>2x)
    assert t_treat < max(t_ctrl * 1.75, t_ctrl + 0.5)
