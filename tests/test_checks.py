import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scorer  # noqa: E402


def test_claims_check():
    r = subprocess.run([sys.executable, "claims_check.py"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_run_all_offline_check():
    r = subprocess.run([sys.executable, "run_all.py", "--check"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_readme_in_sync():
    r = subprocess.run([sys.executable, "make_readme.py", "--check"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_persisted_joblib_scorer_parity():
    art = scorer.load_artifact()
    assert art["model_set"] == "C_plus_CD"
    sample_df = pd.DataFrame(art["sample_X"])
    scored = scorer.score_transactions(sample_df, review_cost=2.0, preencoded=True)
    expected = np.array(art["sample_calibrated_probs"], dtype=float)
    assert np.allclose(scored["p_fraud"].to_numpy(), expected, atol=1e-5)

    # Raw unencoded input with unseen categories and missing columns
    raw_input = pd.DataFrame(
        [
            {"TransactionAmt": 150.0, "ProductCD": "W", "P_emaildomain": "unseen_domain.example", "card1": 9999},
            {"TransactionAmt": 12.5, "ProductCD": "UNSEEN_PROD", "P_emaildomain": None, "card1": 1000},
        ]
    )
    out = scorer.score_transactions(raw_input, review_cost=5.0, preencoded=False)
    assert len(out) == 2
    assert (out["p_fraud"] > 0).all() and (out["p_fraud"] < 1).all()
    assert not out["p_fraud"].isna().any()
