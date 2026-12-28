"""Python port of the GA-optimised Mamdani fuzzy confidence system (fis_ga_best.fis).

Reproduces MATLAB's evalfis (min AND, min implication, max aggregation,
centroid defuzzification on 101 points, 0.5 when no rule fires).
Checked against MATLAB: AURC train 4.980, val 5.202 (GA-A seed 3), identical.

Usage:
    from fuzzy_confidence import FuzzyConfidence
    fc = FuzzyConfidence("src/ga/fis_ga_best.fis")
    conf, x = fc.from_signals(train_density=40, modality_disagreement=5.2, intra_uncertainty=6.1)
"""
import re
import numpy as np

# Input scaling: 5th-95th percentile of the TRAINING set (MATLAB prctile == numpy method="hazen").
# Rebuilt from results/tables/predictions.csv; matches fis_inputs.mat exactly.
SCALE_LO = np.array([-86.0, 0.83132, 4.566765])   # scarcity (= -train_density), disagreement, intra
SCALE_HI = np.array([-9.0, 7.78897, 8.15631])
INPUT_NAMES = ["scarcity", "disagreement", "intra"]


def _trimf(x, p):
    """Triangular membership function with MATLAB's handling of degenerate edges."""
    a, b, c = p
    left = (x - a) / (b - a) if b > a else float(x >= b)
    right = (c - x) / (c - b) if c > b else float(x <= b)
    return float(np.clip(min(left, right), 0.0, 1.0))


def _parse_fis(path):
    txt = open(path).read()
    mf = lambda line: [float(v) for v in re.search(r"\[([^\]]*)\]", line.split(":", 1)[1]).group(1).split()]
    inputs = [[mf(l) for l in blk.splitlines() if l.startswith("MF")]
              for blk in re.findall(r"\[Input\d+\](.*?)(?=\n\[)", txt, re.S)]
    out_blk = re.search(r"\[Output1\](.*?)\n\[Rules\]", txt, re.S).group(1)
    outputs = [mf(l) for l in out_blk.splitlines() if l.startswith("MF")]
    rules = []
    for line in txt.split("[Rules]")[1].strip().splitlines():
        ante, rest = line.split(",")
        cons, weight = rest.split("(")
        rules.append(([int(v) for v in ante.split()], int(cons.split()[0]), float(weight.split(")")[0])))
    return inputs, outputs, rules


class FuzzyConfidence:
    MF_LABELS = ["low", "medium", "high"]

    def __init__(self, fis_path, n_points=101):
        self.inputs, self.outputs, self.rules = _parse_fis(fis_path)
        self.y = np.linspace(0.0, 1.0, n_points)
        self.out_mf = np.array([[_trimf(v, p) for v in self.y] for p in self.outputs])

    @staticmethod
    def scale(train_density, modality_disagreement, intra_uncertainty):
        raw = np.array([-train_density, modality_disagreement, intra_uncertainty], dtype=float)
        return np.clip((raw - SCALE_LO) / (SCALE_HI - SCALE_LO), 0.0, 1.0)

    def evaluate(self, x):
        """Confidence in [0, 1] for one scaled input vector x = [scarcity, disagreement, intra]."""
        agg = np.zeros_like(self.y)
        for ante, cons, w in self.rules:
            degrees = [_trimf(x[k], self.inputs[k][j - 1]) for k, j in enumerate(ante) if j > 0]
            fire = w * min(degrees)
            agg = np.maximum(agg, np.minimum(fire, self.out_mf[cons - 1]))
        return float((agg * self.y).sum() / agg.sum()) if agg.sum() > 0 else 0.5

    def explain(self, x):
        """Strongest membership label per input; the agent uses this to say WHY confidence is low."""
        out = {}
        for k, name in enumerate(INPUT_NAMES):
            mus = [_trimf(x[k], p) for p in self.inputs[k]]
            out[name] = {"value": round(float(x[k]), 3), "level": self.MF_LABELS[int(np.argmax(mus))]}
        return out

    def from_signals(self, train_density, modality_disagreement, intra_uncertainty):
        x = self.scale(train_density, modality_disagreement, intra_uncertainty)
        return self.evaluate(x), x
