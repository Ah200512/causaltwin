"""Generate Indian male voiceover clips for the 5 CausalTwin website screenshots."""

from __future__ import annotations

import asyncio
from pathlib import Path

import edge_tts

VOICE = "en-IN-PrabhatNeural"

WEB_SCENES: list[tuple[str, str]] = [
    (
        "web_voice_01",
        "Here is the live CausalTwin Risk Dashboard built with Streamlit. "
        "At the top, operators see the observed failure rate, mean temperature, and RandomForest baseline "
        "accuracy and ROC-AUC, alongside interactive sensor time-series plots and correlational feature importances.",
    ),
    (
        "web_voice_02",
        "Switching to the Causal Graph view, we inspect the interactive directed acyclic graph, "
        "compare Tigramite PCMCI discovery against the ground-truth structure using precision, recall, "
        "and structural Hamming distance, and review explicit model assumptions.",
    ),
    (
        "web_voice_03",
        "In the What-If Simulator, operators can adjust controllable sensor sliders in real time "
        "to test counterfactual interventions, comparing the baseline risk against both the surrogate model "
        "and the DoWhy linear causal projection.",
    ),
    (
        "web_voice_04",
        "The Recommendations and Validation view ranks minimal-cost interventions by risk reduction per unit cost, "
        "displaying DoWhy confidence intervals, random common cause refutations, EconML heterogeneous effects, "
        "and held-out evaluation metrics.",
    ),
    (
        "web_voice_05",
        "Finally, the Data View provides CSV upload, missing-value interpolation, and summary statistics "
        "for all industrial sensors. Thank you for watching. I am Adithya Harish S, and this was CausalTwin.",
    ),
]


async def main() -> None:
    out_dir = Path("artifacts/video_assets")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in WEB_SCENES:
        out_path = out_dir / f"{name}.mp3"
        communicate = edge_tts.Communicate(text=text, voice=VOICE, rate="+0%")
        await communicate.save(str(out_path))
        print(f"Saved {out_path}")


if __name__ == "__main__":
    asyncio.run(main())

