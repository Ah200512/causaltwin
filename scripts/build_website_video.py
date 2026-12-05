"""Assemble causaltwin_website_demo.mp4 from uploaded audio, real website screenshots, and Indian male voiceover."""

from __future__ import annotations

from pathlib import Path

from moviepy import AudioFileClip, ImageClip, concatenate_videoclips

UPLOADED_MEDIA = Path(
    r"C:\Users\LENOVO\.gemini\antigravity\brain\679d89de-4a29-48df-9676-a2758c68f635\.user_uploaded\media_1796474675449_6d331c00.mp4"
)


def main() -> None:
    assets_dir = Path("artifacts/video_assets")
    clips = []

    # Intro: Title slide (or dashboard) paired with the user's uploaded 15.8s audio
    intro_img = assets_dir / "slide_01.png"
    if not intro_img.exists():
        intro_img = assets_dir / "web_01_dashboard.png"
    uploaded_audio = AudioFileClip(str(UPLOADED_MEDIA))
    clips.append(
        ImageClip(str(intro_img))
        .with_duration(float(uploaded_audio.duration) + 0.3)
        .with_audio(uploaded_audio)
    )

    # 5 Website screenshots paired with Indian male voiceover
    scenes = [
        ("web_01_dashboard.png", "web_voice_01.mp3"),
        ("web_02_causal_graph.png", "web_voice_02.mp3"),
        ("web_03_simulator.png", "web_voice_03.mp3"),
        ("web_04_recommendations.png", "web_voice_04.mp3"),
        ("web_05_data_view.png", "web_voice_05.mp3"),
    ]
    for img_name, aud_name in scenes:
        aud = AudioFileClip(str(assets_dir / aud_name))
        dur = float(aud.duration) + 0.45
        clips.append(
            ImageClip(str(assets_dir / img_name))
            .with_duration(dur)
            .with_audio(aud)
        )

    final_video = concatenate_videoclips(clips, method="compose")
    out_video = Path("causaltwin_website_demo.mp4")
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

