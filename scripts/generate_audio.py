"""Generate male Indian-accented voiceover clips for CausalTwin demo video using edge-tts."""

from __future__ import annotations

import asyncio
from pathlib import Path

import edge_tts

VOICE = "en-IN-PrabhatNeural"

SCENES: list[tuple[str, str]] = [
    (
        "scene_01",
        "Hello everyone, I am Adithya Harish S. Welcome to CausalTwin, a causal digital twin prototype "
        "built for industrial failure-risk analysis, counterfactual simulation, and minimal-cost interventions.",
    ),
    (
        "scene_02",
        "Conventional machine learning models predict outcomes from historical correlations, "
        "but they cannot tell us what happens when we actively intervene. "
        "For example, high machine load correlates with failure, yet lowering temperature or tool wear "
        "only prevents failure if they are causally upstream.",
    ),
    (
        "scene_03",
        "CausalTwin ingests time-series sensor data, including machine load, pressure, tool wear, "
        "temperature, and vibration, interpolates missing values, and applies Tigramite's PCMCI algorithm "
        "to discover lagged causal links directly from data.",
    ),
    (
        "scene_04",
        "Using DoWhy, we encode explicit causal assumptions in a directed acyclic graph, "
        "identify the statistical estimand, estimate treatment effects with confidence intervals, "
        "and run random common cause refutations. We also use EconML's Linear Double Machine Learning "
        "to inspect heterogeneous effects.",
    ),
    (
        "scene_05",
        "In the interactive Streamlit dashboard, operators can adjust controllable sensor sliders in real time "
        "to simulate counterfactual outcomes. Our recommendation engine ranks minimal-cost interventions "
        "by risk reduction per unit cost, always reporting uncertainty and confidence levels.",
    ),
    (
        "scene_06",
        "Automated tests and holdout evaluations verify structural accuracy, effect estimation, "
        "and intervention success. Thank you for watching. I am Adithya Harish S, and this was CausalTwin.",
    ),
]


async def main() -> None:
    out_dir = Path("artifacts/video_assets")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in SCENES:
        out_path = out_dir / f"{name}.mp3"
        communicate = edge_tts.Communicate(text=text, voice=VOICE, rate="+0%")
        await communicate.save(str(out_path))
        print(f"Saved {out_path}")


if __name__ == "__main__":
    asyncio.run(main())

