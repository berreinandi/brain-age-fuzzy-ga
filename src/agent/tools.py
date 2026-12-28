"""Tools that the LLM agent can call, plus a fixed if-else baseline policy for comparison.

All values are recomputed from results/tables/predictions.csv, which holds, per subject,
the bias-corrected brain age of each modality (pred_T1/T2/PD) and its within-modality
spread across 9 slices (unc_T1/T2/PD). Brain age = mean of the modality ages, exactly as
in notebooks/01_brain_age_pipeline.ipynb (step 8), so removing a modality needs no retraining.
"""
import os
import numpy as np
import pandas as pd

from fuzzy_confidence import FuzzyConfidence

MODS = ["T1", "T2", "PD"]
DENSITY_WINDOW = 5.0  # years; training subjects within +-5 y of the predicted age (as in the notebook)


class BrainAgeTools:
    def __init__(self, predictions_csv, fis_path, low_conf_threshold=None):
        self.df = pd.read_csv(predictions_csv).set_index("IXI_ID")
        self.train_ages = self.df.loc[self.df["split"] == "train", "age"].to_numpy()
        self.fc = FuzzyConfidence(fis_path)
        # Threshold for "low confidence": 20th percentile of confidence on the TRAINING set (our pick)
        if low_conf_threshold is None:
            conf_tr = [self._summary(i, MODS)["confidence"] for i in self.df.index[self.df["split"] == "train"]]
            low_conf_threshold = float(np.percentile(conf_tr, 20))
        self.low_conf_threshold = low_conf_threshold

    # ---------- internal ----------
    def _summary(self, subject_id, mods):
        r = self.df.loc[subject_id]
        preds = np.array([r[f"pred_{m}"] for m in mods], dtype=float)
        uncs = np.array([r[f"unc_{m}"] for m in mods], dtype=float)
        brain_age = float(preds.mean())
        disagreement = float(preds.std()) if len(mods) > 1 else 0.0
        intra = float(uncs.mean())
        density = int(np.sum(np.abs(self.train_ages - brain_age) <= DENSITY_WINDOW))
        conf, x = self.fc.from_signals(density, disagreement, intra)
        return {
            "subject_id": int(subject_id),
            "modalities_used": list(mods),
            "modality_ages": {m: round(float(p), 1) for m, p in zip(mods, preds)},
            "brain_age": round(brain_age, 1),
            "signals": {"train_density": density,
                        "modality_disagreement": round(disagreement, 2),
                        "intra_uncertainty": round(intra, 2)},
            "confidence": round(conf, 3),
            "low_confidence": conf < getattr(self, "low_conf_threshold", -1),
            "reasons": self.fc.explain(x),
        }

    # ---------- tools for the agent ----------
    def predict_age(self, subject_id):
        """Brain age from T1, T2 and PD with its confidence score and the reasons behind it."""
        return self._summary(subject_id, MODS)

    def reanalyze_without(self, subject_id, modality):
        """Recompute brain age and confidence after removing one modality (T1, T2 or PD)."""
        if modality not in MODS:
            return {"error": f"modality must be one of {MODS}"}
        before = self._summary(subject_id, MODS)
        after = self._summary(subject_id, [m for m in MODS if m != modality])
        after["removed"] = modality
        after["confidence_change"] = round(after["confidence"] - before["confidence"], 3)
        return after

    def check_stability(self, subject_id):
        """Leave-one-modality-out check: how much does the brain age move if any single modality is dropped?
        Used for information only (dropping a modality did NOT reduce error on train/val), never to replace the estimate."""
        full = self._summary(subject_id, MODS)["brain_age"]
        loo = {m: self._summary(subject_id, [o for o in MODS if o != m])["brain_age"] for m in MODS}
        return {"subject_id": int(subject_id), "brain_age_all": full,
                "brain_age_without": loo,
                "max_shift_years": round(max(abs(v - full) for v in loo.values()), 1)}

    def write_report(self, result, decision_note=""):
        """Plain-text report for one subject from a predict_age or reanalyze_without result."""
        s, reasons = result["signals"], result["reasons"]
        level = "LOW" if result["confidence"] < self.low_conf_threshold else "acceptable"
        lines = [
            f"Subject IXI{result['subject_id']:03d}",
            f"Predicted brain age: {result['brain_age']} years (modalities: {', '.join(result['modalities_used'])})",
            f"Modality ages: " + ", ".join(f"{m} {a}" for m, a in result["modality_ages"].items()),
            f"Confidence: {result['confidence']} ({level}; threshold {self.low_conf_threshold:.3f})",
            f"Why: training scarcity {reasons['scarcity']['level']} ({s['train_density']} training subjects within +-5 y), "
            f"modality disagreement {reasons['disagreement']['level']} ({s['modality_disagreement']} y), "
            f"slice spread {reasons['intra']['level']} ({s['intra_uncertainty']} y)",
        ]
        if decision_note:
            lines.append(f"Agent decision: {decision_note}")
        if level == "LOW":
            lines.append("Caution: do not interpret this brain age gap clinically; the estimate is unreliable.")
        return "\n".join(lines)


def baseline_policy(tools, subject_id):
    """Fixed if-else policy (no LLM), the comparison for the agent.
    If confidence is low AND disagreement is 'high' or 'medium', drop the modality farthest
    from the other two and keep the result only if confidence improves. Otherwise keep the full prediction."""
    res = tools.predict_age(subject_id)
    action = "keep"
    if res["low_confidence"] and res["reasons"]["disagreement"]["level"] in ("medium", "high"):
        ages = res["modality_ages"]
        far = max(MODS, key=lambda m: abs(ages[m] - np.mean([ages[o] for o in MODS if o != m])))
        alt = tools.reanalyze_without(subject_id, far)
        if alt["confidence"] > res["confidence"]:
            res, action = alt, f"removed {far}"
    return res, action
