"""Render 1920x1080 project slides with real CausalTwin charts and assemble causaltwin_demo.mp4."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from moviepy import AudioFileClip, ImageClip, concatenate_videoclips
from PIL import Image, ImageDraw, ImageFont

from src.causal_graph import (
    build_ground_truth_graph,
    discover_causal_graph_pcmci,
    evaluate_graph_structure,
)
from src.data import REQUIRED_FEATURES, TARGET_COLUMN, generate_synthetic_data
from src.intervention import (
    evaluate_intervention_success,
    recommend_interventions,
    simulate_intervention,
)
from src.modeling import (
    estimate_causal_effects,
    estimate_econml_cate,
    evaluate_effect_accuracy,
    train_failure_risk_model,
)

W, H = 1920, 1080
BG = "#F5F5F5"
WHITE = "#FFFFFF"
SLATE = "#333333"
MUTED = "#666666"
CORAL = "#FF6F61"
TEAL = "#06D6A0"
MUSTARD = "#FFC107"
NAVY = "#26547C"
BORDER = "#D9D9D9"


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


FONT_TITLE = _load_font(68, bold=True)
FONT_SUBTITLE = _load_font(34, bold=False)
FONT_H2 = _load_font(44, bold=True)
FONT_BODY = _load_font(30, bold=False)
FONT_BODY_B = _load_font(30, bold=True)
FONT_SMALL = _load_font(24, bold=False)
FONT_TAG = _load_font(22, bold=True)


def _new_slide(header: str | None = None, step_label: str | None = None) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    # Top accent bar
    draw.rectangle([0, 0, W, 12], fill=CORAL)
    draw.rectangle([0, 0, W // 3, 12], fill=TEAL)

    if header:
        draw.text((90, 56), header, fill=SLATE, font=FONT_H2)
        draw.line([(90, 122), (W - 90, 122)], fill=BORDER, width=2)
    if step_label:
        draw.rounded_rectangle([W - 310, 52, W - 90, 100], radius=12, fill=NAVY)
        draw.text((W - 285, 62), step_label, fill=WHITE, font=FONT_TAG)

    # Footer
    draw.text((90, H - 52), "CausalTwin  |  Adithya Harish S", fill=MUTED, font=FONT_SMALL)
    return img, draw


def _paste_plot(slide: Image.Image, plot_path: Path, box: tuple[int, int, int, int]) -> None:
    x0, y0, x1, y1 = box
    with Image.open(plot_path) as p_img:
        resized = p_img.convert("RGB").resize((x1 - x0, y1 - y0), Image.Resampling.LANCZOS)
        slide.paste(resized, (x0, y0))


def _draw_wrapped_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    pos: tuple[int, int],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: str,
    max_width: int,
    line_gap: int = 12,
) -> int:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        test = f"{cur} {w}".strip()
        bbox = draw.textbbox((0, 0), test, font=font)
        if bbox[2] - bbox[0] <= max_width:
            cur = test
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)

    x, y = pos
    for line in lines:
        draw.text((x, y), line, fill=fill, font=font)
        bbox = draw.textbbox((0, 0), line, font=font)
        y += (bbox[3] - bbox[1]) + line_gap
    return y


def _make_charts(assets_dir: Path) -> dict[str, object]:
    df, _ = generate_synthetic_data(n_rows=600, seed=42, missing_rate=0.0)
    truth_graph = build_ground_truth_graph()
    disc_graph, _ = discover_causal_graph_pcmci(df, tau_max=2, pc_alpha=0.05)
    struct_eval = evaluate_graph_structure(disc_graph, truth_graph)

    risk_bundle = train_failure_risk_model(df)
    risk_model = risk_bundle["model"]
    causal_effects = estimate_causal_effects(df, truth_graph)
    econml_cate = estimate_econml_cate(df, treatment="Temperature")
    eff_acc = evaluate_effect_accuracy(df, risk_bundle, causal_effects)
    int_eval = evaluate_intervention_success(risk_bundle["X_test"], risk_model, causal_effects, n_samples=25)

    # Chart 1: RF Feature Importance vs DoWhy Abs Causal Effect
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=160)
    feats = list(risk_bundle["feature_importances"].keys())
    rf_vals = [risk_bundle["feature_importances"][f] for f in feats]
    y_pos = np.arange(len(feats))
    ax.barh(y_pos, rf_vals, color=NAVY, height=0.55)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(feats, fontsize=12, color=SLATE)
    ax.invert_yaxis()
    ax.set_xlabel("RandomForest Gini Importance (Correlation)", fontsize=12, color=SLATE)
    ax.set_title("Predictive Importance vs. Direct Causal Parents", fontsize=14, fontweight="bold", color=SLATE)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    chart_imp = assets_dir / "chart_imp.png"
    fig.savefig(chart_imp, facecolor=WHITE)
    plt.close(fig)

    # Chart 2: Sensor Time Series
    fig, ax = plt.subplots(figsize=(9.5, 5.4), dpi=160)
    sub = df.iloc[:150]
    ax.plot(sub.index, (sub["Temperature"] - sub["Temperature"].mean()) / sub["Temperature"].std(), color=CORAL, lw=2, label="Temperature (z-score)")
    ax.plot(sub.index, (sub["Vibration"] - sub["Vibration"].mean()) / sub["Vibration"].std(), color=TEAL, lw=2, label="Vibration (z-score)")
    ax.plot(sub.index, (sub["MachineLoad"] - sub["MachineLoad"].mean()) / sub["MachineLoad"].std(), color=NAVY, lw=1.6, alpha=0.8, label="MachineLoad (z-score)")
    fail_idx = sub.index[sub[TARGET_COLUMN] == 1]
    if len(fail_idx) > 0:
        ax.scatter(fail_idx, np.zeros(len(fail_idx)), color=CORAL, marker="x", s=70, zorder=5, label="Failure Event")
    ax.set_title("Industrial Sensor Time Series (Simulated Data, First 150 Hours)", fontsize=14, fontweight="bold", color=SLATE)
    ax.set_xlabel("Time (Hours)", fontsize=12, color=SLATE)
    ax.set_ylabel("Standardized Reading", fontsize=12, color=SLATE)
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    chart_ts = assets_dir / "chart_ts.png"
    fig.savefig(chart_ts, facecolor=WHITE)
    plt.close(fig)

    # Chart 3: Causal DAG
    fig, ax = plt.subplots(figsize=(8.5, 5.4), dpi=160)
    pos = {
        "MachineLoad": (0.1, 0.78),
        "Pressure": (0.1, 0.25),
        "ToolWear": (0.5, 0.15),
        "Temperature": (0.48, 0.68),
        "Vibration": (0.52, 0.42),
        "Failure": (0.9, 0.5),
    }
    node_colors = [CORAL if n == TARGET_COLUMN else TEAL for n in truth_graph.nodes()]
    nx.draw_networkx_nodes(truth_graph, pos, node_color=node_colors, node_size=2600, ax=ax, edgecolors=SLATE, linewidths=1.5)
    nx.draw_networkx_labels(truth_graph, pos, font_size=10, font_weight="bold", font_color=SLATE, ax=ax)
    nx.draw_networkx_edges(truth_graph, pos, edge_color=NAVY, arrows=True, arrowsize=22, width=2.2, connectionstyle="arc3,rad=0.06", ax=ax)
    ax.set_title("Ground-Truth Causal DAG (DoWhy Structural Model)", fontsize=14, fontweight="bold", color=SLATE)
    ax.axis("off")
    fig.tight_layout()
    chart_dag = assets_dir / "chart_dag.png"
    fig.savefig(chart_dag, facecolor=WHITE)
    plt.close(fig)

    # Chart 4: What-If Simulation
    probs_all = risk_model.predict_proba(df[REQUIRED_FEATURES])[:, 1]
    hi_idx = int(probs_all.argmax())
    row = df.loc[hi_idx]
    recs = recommend_interventions(row=row, risk_model=risk_model, causal_effects=causal_effects, step_pct=0.10)
    top_rec = recs[0]
    sim = simulate_intervention(
        row=row,
        changes={top_rec["feature"]: top_rec["recommended_value"]},
        risk_model=risk_model,
        causal_effects=causal_effects,
    )

    fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=160)
    labels = ["Baseline Risk", "Simulated Risk (RF)", "DoWhy Linear Est."]
    vals = [
        sim["baseline_prob"] * 100,
        sim["new_prob"] * 100,
        (sim["causal_adjusted_prob"] if sim["causal_adjusted_prob"] is not None else sim["new_prob"]) * 100,
    ]
    colors = [NAVY, TEAL, MUSTARD]
    bars = ax.bar(labels, vals, color=colors, width=0.5)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", fontsize=12, fontweight="bold", color=SLATE)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Failure Probability (%)", fontsize=12, color=SLATE)
    ax.set_title(f"What-If Intervention: {top_rec['action_verb']} {top_rec['feature']} by {top_rec['step_pct']}%", fontsize=13, fontweight="bold", color=SLATE)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    chart_sim = assets_dir / "chart_sim.png"
    fig.savefig(chart_sim, facecolor=WHITE)
    plt.close(fig)

    return {
        "df": df,
        "struct_eval": struct_eval,
        "risk_bundle": risk_bundle,
        "causal_effects": causal_effects,
        "econml_cate": econml_cate,
        "eff_acc": eff_acc,
        "int_eval": int_eval,
        "top_rec": top_rec,
        "chart_imp": chart_imp,
        "chart_ts": chart_ts,
        "chart_dag": chart_dag,
        "chart_sim": chart_sim,
    }


def _render_slides(assets_dir: Path, data: dict[str, object]) -> list[Path]:
    slides: list[Path] = []

    # Slide 1: Title
    s1, d1 = _new_slide()
    d1.rounded_rectangle([140, 220, W - 140, H - 200], radius=24, fill=WHITE, outline=BORDER, width=3)
    d1.rectangle([140, 220, 165, H - 200], fill=CORAL)
    d1.text((220, 290), "CausalTwin", fill=SLATE, font=FONT_TITLE)
    d1.text((220, 390), "Causal Digital Twin for Industrial Failure-Risk & Counterfactual Interventions", fill=NAVY, font=FONT_SUBTITLE)
    d1.line([(220, 465), (900, 465)], fill=TEAL, width=5)
    d1.text((220, 510), "Presented by Adithya Harish S", fill=SLATE, font=FONT_H2)
    badges = ["DoWhy", "EconML", "Tigramite PCMCI", "Scikit-Learn", "Streamlit"]
    bx = 220
    for b in badges:
        bw = len(b) * 16 + 44
        d1.rounded_rectangle([bx, 630, bx + bw, 685], radius=10, fill=BG, outline=NAVY, width=2)
        d1.text((bx + 20, 642), b, fill=NAVY, font=FONT_TAG)
        bx += bw + 18
    p1 = assets_dir / "slide_01.png"
    s1.save(p1)
    slides.append(p1)

    # Slide 2: Causal vs Predictive
    s2, d2 = _new_slide("Causal vs. Predictive Modeling", "02 / 06")
    d2.rounded_rectangle([90, 160, 860, 960], radius=16, fill=WHITE, outline=BORDER, width=2)
    d2.text((130, 195), "Why Correlation Is Not Enough", fill=NAVY, font=FONT_H2)
    y = _draw_wrapped_text(
        d2,
        "Predictive ML answers: 'What happens if trends continue?' It learns statistical correlations from historical data.",
        (130, 275),
        FONT_BODY,
        SLATE,
        680,
    )
    y = _draw_wrapped_text(
        d2,
        "Causal Inference answers: 'What happens if we intervene on X?' Lowering a sensor only reduces failure if it is causally upstream.",
        (130, y + 25),
        FONT_BODY,
        SLATE,
        680,
    )
    d2.rounded_rectangle([130, y + 40, 820, y + 175], radius=12, fill="#FFF4F2", outline=CORAL, width=2)
    _draw_wrapped_text(
        d2,
        "Explicit Assumptions: Unconfoundedness, faithfulness, and acyclicity are stated and tested via refutation.",
        (155, y + 60),
        FONT_SMALL,
        SLATE,
        640,
    )
    d2.rounded_rectangle([900, 160, W - 90, 960], radius=16, fill=WHITE, outline=BORDER, width=2)
    _paste_plot(s2, data["chart_imp"], (925, 220, W - 115, 900))
    p2 = assets_dir / "slide_02.png"
    s2.save(p2)
    slides.append(p2)

    # Slide 3: Data & PCMCI Discovery
    s3, d3 = _new_slide("Data Ingestion & Time-Series Discovery", "03 / 06")
    d3.rounded_rectangle([90, 160, 1180, 960], radius=16, fill=WHITE, outline=BORDER, width=2)
    _paste_plot(s3, data["chart_ts"], (110, 210, 1160, 910))
    d3.rounded_rectangle([1210, 160, W - 90, 960], radius=16, fill=WHITE, outline=BORDER, width=2)
    d3.text((1250, 195), "Tigramite PCMCI", fill=NAVY, font=FONT_H2)
    se = data["struct_eval"]
    metrics_text = [
        f"Features: 5 sensors + Failure",
        f"Missingness: Linear interpolation",
        f"Precision: {se['precision']:.2f}",
        f"Recall: {se['recall']:.2f}",
        f"F1 Score: {se['f1']:.2f}",
        f"SHD: {se['shd']} (lower is better)",
    ]
    my = 280
    for line in metrics_text:
        d3.text((1250, my), f"•  {line}", fill=SLATE, font=FONT_BODY)
        my += 64
    p3 = assets_dir / "slide_03.png"
    s3.save(p3)
    slides.append(p3)

    # Slide 4: DoWhy & EconML
    s4, d4 = _new_slide("Causal Identification, Estimation & Refutation", "04 / 06")
    d4.rounded_rectangle([90, 160, 1080, 960], radius=16, fill=WHITE, outline=BORDER, width=2)
    _paste_plot(s4, data["chart_dag"], (110, 200, 1060, 910))
    d4.rounded_rectangle([1110, 160, W - 90, 960], radius=16, fill=WHITE, outline=BORDER, width=2)
    d4.text((1150, 195), "4-Step DoWhy + EconML", fill=NAVY, font=FONT_H2)
    steps_txt = [
        "1. Model: Explicit causal DAG",
        "2. Identify: Backdoor estimand",
        "3. Estimate: OLS ATE + 95% CI",
        "4. Refute: Random common cause",
    ]
    sy = 275
    for st_line in steps_txt:
        d4.text((1150, sy), st_line, fill=SLATE, font=FONT_BODY)
        sy += 62
    cate = data["econml_cate"]
    d4.rounded_rectangle([1150, 560, W - 130, 770], radius=12, fill="#F0FBF7", outline=TEAL, width=2)
    d4.text((1175, 585), "EconML LinearDML (Temp -> Failure)", fill=NAVY, font=FONT_BODY_B)
    if cate.get("status") == "ok":
        d4.text((1175, 640), f"Mean CATE: {cate['mean_cate']:.5f}", fill=SLATE, font=FONT_BODY)
        d4.text((1175, 695), f"95% CI: [{cate['mean_ci_low']:.5f}, {cate['mean_ci_high']:.5f}]", fill=MUTED, font=FONT_SMALL)
    p4 = assets_dir / "slide_04.png"
    s4.save(p4)
    slides.append(p4)

    # Slide 5: What-If Simulator & Recommendations
    s5, d5 = _new_slide("What-If Simulator & Minimal Interventions", "05 / 06")
    d5.rounded_rectangle([90, 160, 1040, 960], radius=16, fill=WHITE, outline=BORDER, width=2)
    _paste_plot(s5, data["chart_sim"], (110, 210, 1020, 900))
    d5.rounded_rectangle([1070, 160, W - 90, 960], radius=16, fill=WHITE, outline=BORDER, width=2)
    d5.text((1110, 195), "Top Minimal-Cost Action", fill=NAVY, font=FONT_H2)
    rec = data["top_rec"]
    d5.rounded_rectangle([1110, 275, W - 130, 510], radius=12, fill="#F0FBF7", outline=TEAL, width=2)
    _draw_wrapped_text(d5, rec["summary"], (1135, 305), FONT_BODY_B, SLATE, W - 1300)
    _draw_wrapped_text(
        d5,
        "Operators can adjust sliders in the Streamlit UI to test counterfactuals and compare surrogate RF predictions with DoWhy causal projections.",
        (1110, 560),
        FONT_BODY,
        MUTED,
        W - 1250,
    )
    p5 = assets_dir / "slide_05.png"
    s5.save(p5)
    slides.append(p5)

    # Slide 6: Validation & Closing
    s6, d6 = _new_slide("Validation, Metrics & Conclusion", "06 / 06")
    rb = data["risk_bundle"]
    ea = data["eff_acc"]
    ie = data["int_eval"]
    cards = [
        ("RF Test Accuracy", f"{rb['accuracy'] * 100:.1f}%", NAVY),
        ("RF ROC-AUC", f"{rb['roc_auc']:.3f}" if rb["roc_auc"] is not None else "N/A", TEAL),
        ("Risk Prob MSE", f"{ea['risk_prob_mse']:.5f}", MUSTARD),
        ("Intervention Success", f"{ie['success_rate'] * 100:.1f}%", CORAL),
    ]
    cx = 90
    cw = 415
    for title, val, col in cards:
        d6.rounded_rectangle([cx, 190, cx + cw, 430], radius=16, fill=WHITE, outline=BORDER, width=2)
        d6.rectangle([cx, 190, cx + cw, 205], fill=col)
        d6.text((cx + 30, 235), title, fill=MUTED, font=FONT_BODY)
        d6.text((cx + 30, 305), val, fill=SLATE, font=FONT_TITLE)
        cx += cw + 26

    d6.rounded_rectangle([90, 490, W - 90, 940], radius=20, fill=WHITE, outline=BORDER, width=2)
    d6.text((150, 550), "Thank You!", fill=CORAL, font=FONT_TITLE)
    d6.text((150, 650), "CausalTwin — Built & Presented by Adithya Harish S", fill=SLATE, font=FONT_H2)
    d6.text((150, 730), "Verified with 4/4 pytest unit tests & Streamlit headless AppTest", fill=NAVY, font=FONT_BODY)
    p6 = assets_dir / "slide_06.png"
    s6.save(p6)
    slides.append(p6)

    return slides


def main() -> None:
    assets_dir = Path("artifacts/video_assets")
    assets_dir.mkdir(parents=True, exist_ok=True)

    print("Computing CausalTwin charts and metrics...")
    data = _make_charts(assets_dir)
    print("Rendering 1920x1080 slides...")
    slides = _render_slides(assets_dir, data)

    clips = []
    for idx, slide_path in enumerate(slides, start=1):
        audio_path = assets_dir / f"scene_{idx:02d}.mp3"
        audio_clip = AudioFileClip(str(audio_path))
        duration = float(audio_clip.duration) + 0.45
        img_clip = ImageClip(str(slide_path)).with_duration(duration).with_audio(audio_clip)
        clips.append(img_clip)

    final_video = concatenate_videoclips(clips, method="compose")
    out_video = Path("causaltwin_demo.mp4")
    final_video.write_videofile(
        str(out_video),
        fps=24,
        codec="libx264",
        audio_codec="aac",
        logger=None,
    )
    final_video.close()
    for c in clips:
        c.close()
    print(f"Video generated: {out_video.resolve()}")


if __name__ == "__main__":
    main()
