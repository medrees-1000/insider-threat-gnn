"""deploy_data/ (the committed copy the deployed app reads) holds every file the app needs and, when results/ exists, is byte-identical to it."""
import hashlib
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = runpy.run_path(str(ROOT / "scripts" / "make_deploy_data.py"))["FILES"]


def _h(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_every_file_is_present_and_small():
    for f in FILES:
        p = ROOT / "deploy_data" / f
        assert p.exists() and p.stat().st_size < 5_000_000, f


def test_identical_to_results_when_results_exist():
    for f in FILES:
        r = ROOT / "results" / f
        if r.exists():
            assert _h(r) == _h(ROOT / "deploy_data" / f), f"{f} differs from results/ (re-run scripts/make_deploy_data.py)"


def test_app_reads_only_these_files():
    """Every results file name mentioned in the app and the UI modules is shipped (guards against a new file being forgotten)."""
    import re
    names = set()
    for p in [*(ROOT / "app").glob("*.py"), *(ROOT / "src" / "itgnn").glob("ui_*.py"), ROOT / "src" / "itgnn" / "whatif.py", ROOT / "src" / "itgnn" / "neo4j_ui.py"]:
        names |= set(re.findall(r'["\']((?:ui_|final_)[a-z_0-9]+\.(?:parquet|json))["\']', p.read_text()))
    names -= {"ui_edges_check.json", "ui_scores_check.json"}   # written by the exporter, never read by the app
    assert names <= set(FILES), names - set(FILES)
