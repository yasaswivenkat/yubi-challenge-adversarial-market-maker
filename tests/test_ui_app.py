"""Headless AppTest verification for the Streamlit Command Center UI."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parents[1] / "src" / "adversarial_mm" / "ui" / "app.py")


def test_streamlit_dashboard_renders_and_switches_views_without_error() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    assert not at.exception
    assert len(at.metric) >= 5
    assert len(at.echarts_chart) >= 2

    views = [
        ":material/shield: Toxicity defense",
        ":material/emoji_events: Tournament leaderboard",
        ":material/science: Stress & ablation lab",
        ":material/manage_search: Step & book replay",
        ":material/architecture: Architecture & export",
        ":material/show_chart: Execution & PnL",
    ]
    for view_name in views:
        at.segmented_control(key="active_view").set_value(view_name).run(timeout=20)
        assert not at.exception
