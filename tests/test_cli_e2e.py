"""End-to-end CLI execution test verifying report generation and exit status."""

from pathlib import Path

from adversarial_mm.cli import main


def test_cli_end_to_end_generates_reports(tmp_path: Path) -> None:
    html_path = tmp_path / "report.html"
    json_path = tmp_path / "summary.json"
    code = main(["--seeds", "42", "--report", str(html_path), "--json-out", str(json_path)])
    assert code == 0
    assert html_path.is_file() and html_path.stat().st_size > 1_000
    assert json_path.is_file() and '"total_invariant_violations": 0' in json_path.read_text(encoding="utf-8")
