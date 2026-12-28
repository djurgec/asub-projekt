"""Score trained models on Kaggle's test set and collect everything in results/.

We have no labels for the test images, only Kaggle does. So for every finished run in
runs/ that has a submission.csv (train.py --predict-test) this script uploads the
predictions as a late submission, waits for the score, and then writes

    results/results.csv          one row per run, incl. test_auc_public / test_auc_private
    results/history_<run>.csv    per-epoch training history

Kaggle scores two separate parts of the test set, "public" and "private"; both are AUC.
Smoke tests (--limit) are skipped. If no score arrives, the other results are still saved,
and running the script again picks up where it stopped without submitting twice.

Needs `pip install -U kaggle` and an API token in the KAGGLE_API_TOKEN variable.

    python scripts/score_test.py --check     # only test that the token works
    python scripts/score_test.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

COMPETITION = "histopathologic-cancer-detection"
REPO = Path(__file__).resolve().parents[1]


def connect():
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    api.competition_submissions(COMPETITION)     # fails here if the token is not accepted
    return api


def score(api, run_dir: Path, timeout: int) -> dict:
    """Submit one run (unless already submitted) and return its two test scores."""
    submission = run_dir / "submission.csv"
    digest = hashlib.sha256(submission.read_bytes()).hexdigest()
    saved = run_dir / "test_score.json"
    state = json.loads(saved.read_text()) if saved.exists() else {}
    if state.get("sha256") != digest:            # new predictions -> new submission
        response = api.competition_submit(str(submission), run_dir.name, COMPETITION, quiet=True)
        if not response.ref:
            raise RuntimeError(f"submission was not accepted: {response.message}")
        state = {"sha256": digest, "ref": response.ref}
        saved.write_text(json.dumps(state, indent=2))

    deadline = time.time() + timeout
    while "test_auc_private" not in state:
        try:
            sub = api.get_submission(state["ref"])
            status = sub.status.name
        except Exception as e:                   # a new submission can be missing for a moment
            if getattr(getattr(e, "response", None), "status_code", None) != 404:
                raise
            status = "PENDING"
        if status == "ERROR":
            raise RuntimeError(f"Kaggle could not score it: {sub.error_description}")
        if status == "COMPLETE" and sub.public_score and sub.private_score:
            state["test_auc_public"] = float(sub.public_score)
            state["test_auc_private"] = float(sub.private_score)
            saved.write_text(json.dumps(state, indent=2))
        elif time.time() > deadline:
            raise TimeoutError(f"no score after {timeout}s, run this script again later")
        else:
            time.sleep(10)
    return {k: round(state[k], 3) for k in ("test_auc_public", "test_auc_private")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=REPO / "runs")
    ap.add_argument("--results", type=Path, default=REPO / "results")
    ap.add_argument("--timeout", type=int, default=600, help="seconds to wait for each score")
    ap.add_argument("--check", action="store_true", help="only check the Kaggle login")
    args = ap.parse_args()

    if args.check:
        connect()
        print("Kaggle login OK")
        return

    table = pd.read_csv(args.runs / "results.csv").drop_duplicates("run", keep="last")
    is_real = [not json.loads((args.runs / r / "config.json").read_text())["limit"] for r in table["run"]]
    table = table[is_real].reset_index(drop=True)
    if table.empty:
        sys.exit("no finished runs to score (smoke tests are skipped)")

    api, failed = None, False
    for i, run in enumerate(table["run"]):
        if not (args.runs / run / "submission.csv").exists():
            print(f"{run}: no submission.csv, train with --predict-test to get a test score", flush=True)
            continue
        try:
            api = api or connect()
            scores = score(api, args.runs / run, args.timeout)
            for name, value in scores.items():
                table.loc[i, name] = value
            print(f"{run}: {scores}", flush=True)
        except (Exception, SystemExit) as e:     # keep going, so the other results are still saved
            failed = True
            print(f"{run}: NO TEST SCORE - {type(e).__name__}: {e}", flush=True)

    # a rerun replaces the old row of the same name; all other rows stay
    args.results.mkdir(parents=True, exist_ok=True)
    out = args.results / "results.csv"
    if out.exists():
        old = pd.read_csv(out)
        table = pd.concat([old[~old["run"].isin(table["run"])], table], ignore_index=True)
    table.to_csv(out, index=False, lineterminator="\n")
    for run in table["run"]:
        if (args.runs / run / "history.csv").exists():
            shutil.copy(args.runs / run / "history.csv", args.results / f"history_{run}.csv")
    print(f"wrote {out}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
