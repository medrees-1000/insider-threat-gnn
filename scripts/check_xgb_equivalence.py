"""Does another xgboost build (e.g. xgboost-cpu in the deploy venv) give the same numbers as the dev environment?
    python scripts/check_xgb_equivalence.py dump  <data_dir> <out.pkl>     # run once per environment
    python scripts/check_xgb_equivalence.py compare <a.pkl> <b.pkl>        # prints the largest difference per output
It scores through the code the app uses (whatif.predict, sweep, knob_effects; ui_hypo.make_worker): all 1,265 saved top-alert weeks, 600 random
perturbations of real weeks, every What-if knob sweep and a set of hypothetical workers. Needs only the deploy files."""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from itgnn import ui_hypo as H  # noqa: E402
from itgnn import whatif as W  # noqa: E402


def dump(d, out):
    d = Path(d)
    meta, models = W.load_meta(d), W.load_models(d)
    rows = pd.read_parquet(d / "final_model_rows.parquet")
    feats = W.feature_columns()
    res = {}
    res["top_alert_weeks"] = W.predict(models, meta, rows).to_numpy()
    rng = np.random.default_rng(0)
    pert = rows.sample(600, replace=True, random_state=0)[feats].copy()
    pert = pert * rng.uniform(0.0, 3.0, size=pert.shape)       # arbitrary but deterministic: stresses split thresholds
    res["perturbed_weeks"] = W.predict(models, meta, pert).to_numpy()
    base = W.median_baseline(meta)
    cur = {k: base[k] for k in W.SLIDERS}
    res["knob_effects"] = W.knob_effects(models, meta, base, cur).set_index("knob")["effect"].sort_index().to_numpy()
    for k in W.SLIDERS:
        res[f"sweep_{k}"] = W.sweep(models, meta, base, cur, k)[["score", "score_generic", "pct", "pct_generic"]].to_numpy()
    scores = pd.read_parquet(d / "ui_scores.parquet")["score"].to_numpy()
    usual = {k: base[k] for k in W.SLIDERS}
    cases = [dict(this_week={}), dict(this_week={"wb_n_leak": 3, "n_after_hours": 8}), dict(this_week={"n_device": 12, "n_file": 40, "n_after_hours": 10}),
             dict(this_week={"wb_n_job": 15}, sites={"example.org": ("job", 4)}, pcs=["PC-1", "PC-2"], colleagues=["U1", "U2", "U3"]), dict(this_week={"n_logon": 300})]
    for i, c in enumerate(cases):
        tw = {**usual, **c["this_week"]}
        w = H.make_worker(models, meta, base, scores, f"w{i}", 30, "2010-08-02", usual, tw, c.get("sites", {}), c.get("pcs", ()), c.get("colleagues", ()))
        res[f"worker_{i}"] = np.array([w["score"], w["score_generic"], w["pct"], w["pct_generic"], w["rank"], *w["groups"].values()], dtype=float)
    # reference only: the final model is not the out-of-fold model behind ui_scores, so these two are NOT expected to be equal
    s = pd.read_parquet(d / "ui_scores.parquet")
    k = rows[["user", "week_start"]].merge(s[["user", "week_start", "score"]], on=["user", "week_start"], how="left")["score"].to_numpy()
    res["_oof_vs_final_top_weeks"] = np.c_[k, res["top_alert_weeks"][:, 0]]
    pickle.dump(res, open(out, "wb"))
    print(f"{sum(len(v) if v.ndim else 1 for v in res.values())} values in {len(res)} outputs; xgboost-side numbers written to {out}")


def compare(a, b):
    A, B = pickle.load(open(a, "rb")), pickle.load(open(b, "rb"))
    worst = 0.0
    for k in A:
        if k.startswith("_"):
            continue
        m = float(np.abs(A[k] - B[k]).max()); worst = max(worst, m)
        print(f"{k:28s} shape={A[k].shape} max abs diff = {m:.3e}")
    print(f"LARGEST DIFFERENCE over all outputs: {worst:.3e}  ->", "OK (<= 1e-6)" if worst <= 1e-6 else "DIFFERS")
    o = A["_oof_vs_final_top_weeks"]; ok = ~np.isnan(o[:, 0])
    print(f"reference only (not a pass/fail): final-model score vs saved out-of-fold ui_scores on {ok.sum()} top-alert weeks: max abs diff {np.abs(o[ok,0]-o[ok,1]).max():.3f}, correlation {np.corrcoef(o[ok,0], o[ok,1])[0,1]:.3f}")
    return worst


if __name__ == "__main__":
    dump(*sys.argv[2:4]) if sys.argv[1] == "dump" else compare(*sys.argv[2:4])
