"""Start CausalTwin Streamlit app, capture 1920x1080 screenshots of all 5 views, and stop server."""

from __future__ import annotations

import subprocess
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

CHROME_PATH = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
EDGE_PATH = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
PORT = 8503
URL = f"http://localhost:{PORT}"


def _wait_for_server(timeout_s: float = 45.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(URL, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"Streamlit server did not respond on {URL} within {timeout_s}s.")


def main() -> None:
    out_dir = Path("artifacts/video_assets")
    out_dir.mkdir(parents=True, exist_ok=True)

    exe = CHROME_PATH if Path(CHROME_PATH).exists() else EDGE_PATH
    proc = subprocess.Popen(
        [
            ".venv\\Scripts\\streamlit.exe",
            "run",
            "app.py",
            "--server.headless",
            "true",
            "--server.port",
            str(PORT),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_for_server()
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=exe, headless=True)
            page = browser.new_page(viewport={"width": 1920, "height": 1080})
            page.goto(URL, wait_until="networkidle", timeout=60000)

            # Wait for initial Risk Dashboard to finish computing
            page.get_by_text("Observed failure rate").wait_for(timeout=120000)
            time.sleep(2.5)
            page.screenshot(path=str(out_dir / "web_01_dashboard.png"))
            print("Captured web_01_dashboard.png")

            views = [
                ("Causal Graph", "Model assumptions", "web_02_causal_graph.png"),
                ("What-If Simulator", "Simulated outcome", "web_03_simulator.png"),
                ("Recommendations & Validation", "Top recommended actions", "web_04_recommendations.png"),
                ("Data View", "Dataset ingestion", "web_05_data_view.png"),
            ]
            for btn_label, wait_text, filename in views:
                page.get_by_text(btn_label, exact=True).click()
                page.get_by_text(wait_text).wait_for(timeout=45000)
                time.sleep(2.0)
                page.screenshot(path=str(out_dir / filename))
                print(f"Captured {filename}")

            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()

