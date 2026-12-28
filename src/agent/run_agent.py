"""Run the agent over many subjects with resume support, and evaluate it against the fixed baseline.

run_split: writes one row per subject to a CSV right after it is done, so a Colab disconnect loses at most one case.
evaluate:  compares three policies on the same subjects
  - no triage:        report every prediction
  - fixed baseline:   report only confidence >= threshold (all low-confidence cases flagged, no LLM)
  - agent:            report ACCEPT; FLAG/ABSTAIN are not trusted
and checks whether the agent's decisions separate small from large errors among low-confidence cases.
"""
import os
import time

import numpy as np
import pandas as pd

from agent_graph import run_case


def run_split(agent, tools, subject_ids, out_csv, run_label="greedy"):
    done = set()
    if os.path.exists(out_csv):
        prev = pd.read_csv(out_csv)
        done = set(prev.loc[prev["run"] == run_label, "subject_id"])
    todo = [s for s in subject_ids if s not in done]
    print(f"{run_label}: {len(done)} already done, {len(todo)} to go")
    for i, sid in enumerate(todo, 1):
        t0 = time.time()
        r = run_case(agent, sid)
        f = r.get("faithfulness") or {}
        row = {"run": run_label, "subject_id": int(sid),
               "true_age": float(tools.df.loc[sid, "age"]), "brain_age": r["prediction"]["brain_age"],
               "confidence": r["prediction"]["confidence"], "low_confidence": r["prediction"]["low_confidence"],
               "decision": r["decision"], "reason": r["reason"],
               "mentioned": ";".join(f.get("mentioned", [])), "unsupported": ";".join(f.get("unsupported", [])),
               "faithful": f.get("faithful", np.nan), "llm_raw": r.get("llm_raw"),
               "seconds": round(time.time() - t0, 1)}
        pd.DataFrame([row]).to_csv(out_csv, mode="a", header=not os.path.exists(out_csv), index=False)
        print(f"  [{i}/{len(todo)}] IXI{sid}: {row['decision']} ({row['seconds']} s)")


def _risk(err):
    return (round(float(np.mean(err)), 2) if len(err) else np.nan)


def evaluate(out_csv, run_label="greedy"):
    d = pd.read_csv(out_csv)
    d = d[d["run"] == run_label].copy()
    d["abs_error"] = (d["brain_age"] - d["true_age"]).abs()
    n = len(d)
    rows = [
        ("No triage (report all)", n, _risk(d["abs_error"])),
        ("Fixed baseline (report if conf >= threshold)", int((~d["low_confidence"]).sum()),
         _risk(d.loc[~d["low_confidence"], "abs_error"])),
        ("Agent (report ACCEPT only)", int((d["decision"] == "ACCEPT").sum()),
         _risk(d.loc[d["decision"] == "ACCEPT", "abs_error"])),
        ("Agent (report ACCEPT + FLAG)", int(d["decision"].isin(["ACCEPT", "FLAG"]).sum()),
         _risk(d.loc[d["decision"].isin(["ACCEPT", "FLAG"]), "abs_error"])),
    ]
    policies = pd.DataFrame(rows, columns=["policy", "n_reported", "MAE_reported"])
    policies["coverage_%"] = (100 * policies["n_reported"] / n).round(1)

    low = d[d["low_confidence"]]
    by_decision = low.groupby("decision").agg(n=("abs_error", "size"), MAE=("abs_error", "mean"),
                                              median_err=("abs_error", "median")).round(2)
    faith = low["faithful"].astype(float)
    summary = {"subjects": n, "low_confidence_cases": len(low),
               "faithful_explanations_%": round(100 * faith.mean(), 1) if len(low) else np.nan,
               "mean_seconds_llm_case": round(low["seconds"].mean(), 1) if len(low) else np.nan}
    return policies, by_decision, summary
