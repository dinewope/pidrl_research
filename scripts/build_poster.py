"""Build the NHSJS poster from the provided PosterPresentations template.

    python scripts/build_poster.py path/to/Sample_2.pptx figures/ poster_out.pptx

Fills the template's three-column 32x18 layout. Every number is a clearly marked
PLACEHOLDER — replace them from your own results/summary_*.csv before submitting.
"""

from __future__ import annotations

import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

INK = RGBColor(0x1B, 0x1B, 0x1B)
ACCENT = RGBColor(0x0B, 0x4F, 0x6C)
MUTED = RGBColor(0x55, 0x5F, 0x66)
FLAG = RGBColor(0xB0, 0x2E, 0x1F)

# template geometry, inches
L_X, L_W = 0.66, 7.33
C_X, C_W = 8.45, 15.11
R_X, R_W = 24.03, 7.33
TOP, BOTTOM = 3.15, 16.85


def textbox(slide, x, y, w, h):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.08)
    tf.margin_top = tf.margin_bottom = Inches(0.04)
    return tf


def para(tf, text, size, bold=False, color=INK, space_after=6, first=False,
         align=PP_ALIGN.LEFT, italic=False, bullet=False):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.alignment = align
    p.space_after = Pt(space_after)
    r = p.add_run()
    r.text = ("•  " if bullet else "") + text
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = color
    r.font.name = "Calibri"
    return p


def heading(slide, x, y, w, text):
    tf = textbox(slide, x, y, w, 0.62)
    para(tf, text, 30, bold=True, color=ACCENT, first=True, space_after=0)
    return y + 0.64


def _measure(lines, w, size):
    """Estimate wrapped height in inches. Rough but conservative: PowerPoint has no
    layout engine available here, so under-estimating is what causes overlap."""
    char_w = 0.47 * size / 72.0
    line_h = 1.22 * size / 72.0
    total = 0.0
    for ln in lines:
        n = max(1, int(round(len(ln) / max(1.0, w / char_w) + 0.5)))
        total += n * line_h + 7 / 72.0
    return total + 0.12


def body(slide, x, y, w, lines, size=17, h=None):
    h = h or _measure(lines, w - 0.16, size)
    tf = textbox(slide, x, y, w, h)
    for i, ln in enumerate(lines):
        bullet = ln.startswith("- ")
        txt = ln[2:] if bullet else ln
        flag = txt.startswith("!")
        para(tf, txt.lstrip("!"), size, first=(i == 0), bullet=bullet,
             color=FLAG if flag else INK, bold=flag, space_after=7)
    return y + h + 0.18


def picture(slide, path, x, y, w):
    pic = slide.shapes.add_picture(path, Inches(x), Inches(y), width=Inches(w))
    return y + pic.height / 914400 + 0.20


def caption(slide, x, y, w, text):
    tf = textbox(slide, x, y, w, 0.42)
    para(tf, text, 14, italic=True, color=MUTED, first=True)
    return y + 0.50


def build(template, figdir, out):
    prs = Presentation(template)
    s = prs.slides[0]

    # ---------------- title strip ----------------
    WHITE = RGBColor(0xFF, 0xFF, 0xFF)
    PALE = RGBColor(0xDE, 0xEA, 0xF2)
    tf = textbox(s, 3.0, 0.30, 26.0, 1.10)
    para(tf, "Delay Margin Predicts Where PID Fails", 54, bold=True,
         color=WHITE, first=True, align=PP_ALIGN.CENTER, space_after=2)
    tf = textbox(s, 3.0, 1.28, 26.0, 1.30)
    para(tf, "A single-environment benchmark of classical PID, deep RL (TD3) and "
             "RL-tuned PID under sensor impulses, actuator slip and network latency",
         21, color=PALE, first=True, align=PP_ALIGN.CENTER, space_after=6)
    para(tf, "Alimzhan Zhandildauly   ·   [your school]   ·   "
             "Mentor: [full name], Brown University",
         19, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

    # ---------------- LEFT COLUMN ----------------
    y = TOP
    y = heading(s, L_X, y, L_W, "Question")
    y = body(s, L_X, y, L_W, [
        "Under which noise conditions does reinforcement learning outperform PID "
        "for mobile-robot path following, and where does RL-tuned PID sit between them?",
    ], size=19)

    y = heading(s, L_X, y, L_W, "Why it matters")
    y = body(s, L_X, y, L_W, [
        "- PID runs on most deployed mobile robots, but its gains are fixed at design time.",
        "- Deep RL adapts, but gives no stability guarantee and assumes fresh state.",
        "- Published comparisons use different robots, paths and metrics, so practitioners cannot choose between them.",
    ])

    y = heading(s, L_X, y, L_W, "Method")
    y = body(s, L_X, y, L_W, [
        "- Differential drive, TurtleBot3 Burger parameters, 100 Hz, with motor lag, rate limits and saturation.",
        "- Four path geometries; three disturbance classes plus a co-injection condition.",
        "- One simulator, one integrator, one metric implementation for every controller.",
        "- Metrics computed on ground-truth error, never on the noisy measurement.",
    ])

    y = heading(s, L_X, y, L_W, "Controllers compared")
    y = body(s, L_X, y, L_W, [
        "- PID (nominal) — filtered derivative, anti-windup, tuned once on the clean plant",
        "- PID (oracle) — retuned per condition, same search budget as the RL agents",
        "- PID + Smith predictor — the delay-aware classical baseline",
        "- TD3 direct — end-to-end policy, clean and domain-randomised",
        "- RL-tuned PID — TD3 emits bounded PID gains each step, plus a frozen-gain ablation",
    ], size=15)

    y = heading(s, L_X, y, L_W, "Key identity")
    body(s, L_X, y, L_W, [
        "d(cte)/dt = v · he, so the heading loop IS derivative action:",
        "Kd_eff = Kd_lat + Kp_head / v,  plant P(s) = v / s²,  τ_max = PM / ω_c",
    ], size=16)

    # ---------------- CENTRE COLUMN ----------------
    y = TOP
    y = heading(s, C_X, y, C_W, "Result 1 — the failure threshold is predictable")
    y = picture(s, f"{figdir}/F1_delay_margin.png", C_X + 0.55, y, 14.0)
    y = caption(s, C_X, y, C_W,
                "Fig 1.  Predicted delay margin (dashed) against measured onset of "
                "actuator saturation, for three PID tunings. PLACEHOLDER DATA — regenerate "
                "with  python -m pidrl.theory.")

    y = heading(s, C_X, y, C_W, "Result 2 — tracking error by condition")
    y = picture(s, f"{figdir}/F2_mcte_by_condition.png", C_X + 0.55, y, 14.0)
    caption(s, C_X, y, C_W,
            "Fig 2.  Every evaluation seed shown. Boxes span the interquartile range. "
            "PLACEHOLDER DATA — regenerate with  python -m pidrl.run_experiments --n-seeds 30.")

    # ---------------- RIGHT COLUMN ----------------
    y = TOP
    y = heading(s, R_X, y, R_W, "Findings")
    y = body(s, R_X, y, R_W, [
        "!REPLACE ALL THREE FROM results/summary_mcte.csv",
        "- 1. PID has no fixed latency limit. It fails once latency exceeds τ_max, which the tuning sets: XXX ms predicted vs XXX ms observed, three tunings.",
        "- 2. Under [condition], RL-tuned PID cut MCTE by XX% vs PID (95% CI XX–XX%, Holm-corrected Wilcoxon p = X.XXX, Cliff's δ = X.XX).",
        "- 3. TD3 reached the lowest MCTE under [condition] but at XX× the control effort, off the useful Pareto front.",
    ], size=15)

    y = heading(s, R_X, y, R_W, "Effort vs error")
    y = picture(s, f"{figdir}/F3_effort_vs_error_poster.png", R_X, y, R_W)
    y = caption(s, R_X, y, R_W,
                "Fig 3.  Lower-left is better. Crosses mark condition means.")

    y = heading(s, R_X, y, R_W, "What this means, and what is next")
    y = body(s, R_X, y, R_W, [
        "- Compute τ_max before blaming the controller class: a gently tuned PID is "
        "untroubled by latency that destroys an aggressive one.",
        "- Learned gain scheduling should be valued by the delay margin it buys back.",
        "- Next: hardware-in-the-loop on a physical TurtleBot3 Burger.",
    ], size=15)

    y = heading(s, R_X, y, R_W, "Limitations")
    y = body(s, R_X, y, R_W, [
        "- Simulation only; no hardware validation yet.",
        "- Linearisation holds for small errors; large impulses leave its region.",
        "- Multiplicative slip approximates a nonlinear contact process.",
    ], size=15)

    box = s.shapes.add_textbox(Inches(R_X), Inches(y), Inches(R_W), Inches(1.25))
    tfq = box.text_frame
    tfq.word_wrap = True
    para(tfq, "PASTE QR CODE HERE", 19, bold=True, color=FLAG, first=True,
         align=PP_ALIGN.CENTER, space_after=3)
    para(tfq, "Code + raw data: github.com/[your-username]/pidrl-bench", 14,
         color=MUTED, align=PP_ALIGN.CENTER)

    prs.save(out)
    print("wrote", out)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "sample.pptx",
          sys.argv[2] if len(sys.argv) > 2 else "figures",
          sys.argv[3] if len(sys.argv) > 3 else "poster_draft.pptx")
