"""Boot the app from the current directory (a clean copy of the committed files) and check that all seven tabs render with no exception or error.
    python scripts/smoke_tabs.py            # run from the repo root (or the clean copy) with the deploy venv"""
import resource
import sys
import time
from pathlib import Path

from streamlit.testing.v1 import AppTest

assert not Path("results/ui_scores.parquet").exists(), "results/ must not hold data: the deployed app has only deploy_data/"
t0 = time.time()
at = AppTest.from_file(str(Path("app/streamlit_app.py").resolve()), default_timeout=180).run()
cold = time.time() - t0
TABS = ["Overview", "Threat map", "Alerts", "Investigate", "What-if", "Rigor and limits", "New prediction"]
bad = []
for p in TABS:
    at.session_state["nav"] = p
    at.run()
    n = len(at.exception) + len(at.error)
    print(f"{p:18s} exceptions+errors={n}")
    bad += [p] if n else []
foot = [c.value for c in at.caption][-1]
print("footer:", foot)
print(f"cold start {cold:.1f}s, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")
assert not bad, f"tabs with errors: {bad}"
assert "precomputed graph files" in foot, "footer should say neighbourhoods come from the precomputed files (no neo4j package in the deploy venv)"
print("SMOKE TABS OK")
