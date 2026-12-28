"""LangGraph agent: triage and explain brain age predictions using the fuzzy confidence score.

Role (decided after train/val tests): the agent does NOT correct the estimate. It decides, for each case,
  ACCEPT   - report the brain age,
  FLAG     - report it with a caution and a reason, recommend expert review,
  ABSTAIN  - do not report a brain age gap,
and writes a plain-language explanation. High-confidence cases skip the LLM (fuzzy-driven conditional edge).

The LLM is any function llm(prompt: str) -> str (Qwen3.5-9B in Colab, or a stub for testing).
"""
import json
import re
from typing import Any, Optional, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

DECISIONS = ("ACCEPT", "FLAG", "ABSTAIN")

PROMPT = """You are a cautious assistant that reviews brain age predictions from brain MRI (T1, T2, PD).
A fuzzy logic system rated this prediction as LOW confidence. Decide what to do with it.

Prediction:
{prediction}

Leave-one-modality-out check (how much the brain age moves if one modality is dropped):
{stability}

Signals the fuzzy system rated MEDIUM or HIGH (the only possible causes): {elevated}
Signals rated LOW (NOT causes; do not mention them as problems): {low}

Background facts:
- Low "train_density" means few training subjects near this age, so the model is unreliable there.
- High "modality_disagreement" means T1, T2 and PD give different ages.
- Dropping a modality does NOT make the estimate more accurate; never propose a corrected age.

Choose exactly one decision:
- ACCEPT: the low confidence looks like a minor issue; report the brain age.
- FLAG: report the brain age with a caution and recommend expert review.
- ABSTAIN: the estimate is too unreliable; do not report a brain age gap.

Answer ONLY with JSON on one line, no other text:
{{"decision": "ACCEPT|FLAG|ABSTAIN", "reason": "<one short sentence naming the main cause, chosen only from the MEDIUM/HIGH signals>"}}"""

SIGNAL_TEXT = {"scarcity": "training data scarcity", "disagreement": "modality disagreement",
               "intra": "slice spread within a modality"}
# Words that show which signal an explanation talks about (used to check faithfulness)
SIGNAL_KEYWORDS = {
    "scarcity": ["scarc", "training data", "training subject", "few subject", "density", "sparse", "underrepresent", "rare age"],
    "disagreement": ["disagree", "modalit", "inconsisten", "conflict", "t1", "t2", "pd "],
    "intra": ["intra", "slice", "within-modal", "within modal", "spread"],
}


def elevated_signals(prediction):
    return [k for k, v in prediction["reasons"].items() if v["level"] in ("medium", "high")]


def check_faithfulness(reason, elevated):
    """Which signals the LLM's reason mentions, and whether all of them are truly elevated.
    'Faithful' = it names at least one elevated signal and no signal that the fuzzy system rated low."""
    text = (reason or "").lower()
    mentioned = [s for s, kws in SIGNAL_KEYWORDS.items() if any(k in text for k in kws)]
    # "slice spread within a modality" would also hit the disagreement keyword 'modalit': resolve that case
    if "intra" in mentioned and "disagreement" in mentioned and not any(
            k in text for k in ["disagree", "inconsisten", "conflict", "between modal", "across modal"]):
        mentioned.remove("disagreement")
    unfaithful = [s for s in mentioned if s not in elevated]
    return {"mentioned": mentioned, "unsupported": unfaithful,
            "faithful": bool(mentioned) and not unfaithful}


class AgentState(TypedDict, total=False):
    subject_id: int
    prediction: dict
    stability: dict
    decision: str
    reason: str
    llm_raw: Optional[str]
    faithfulness: dict
    report: str
    steps: list


def parse_decision(text):
    """Extract {"decision", "reason"} from the LLM output; fall back to FLAG if it cannot be parsed."""
    m = re.search(r"\{.*?\}", text or "", re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            d = str(obj.get("decision", "")).upper().strip()
            if d in DECISIONS:
                return d, str(obj.get("reason", "")).strip()
        except json.JSONDecodeError:
            pass
    for d in DECISIONS:                       # last resort: a bare keyword in the text
        if re.search(rf"\b{d}\b", text or "", re.I):
            return d, "unparsed LLM answer"
    return "FLAG", "LLM answer could not be parsed; flagged by default"


def build_agent(tools, llm):
    def assess(state: AgentState) -> AgentState:
        pred = tools.predict_age(state["subject_id"])
        return {"prediction": pred, "steps": ["predict_age"]}

    def route(state: AgentState) -> str:
        # Fuzzy-driven conditional edge: only low-confidence cases reach the LLM
        return "investigate" if state["prediction"]["low_confidence"] else "accept"

    def accept(state: AgentState) -> AgentState:
        return {"decision": "ACCEPT", "reason": "confidence above threshold", "llm_raw": None,
                "steps": state["steps"] + ["accept"]}

    def investigate(state: AgentState) -> AgentState:
        stab = tools.check_stability(state["subject_id"])
        pred = {k: v for k, v in state["prediction"].items() if k not in ("low_confidence",)}
        elev = elevated_signals(state["prediction"])
        low = [s for s in SIGNAL_TEXT if s not in elev]
        raw = llm(PROMPT.format(prediction=json.dumps(pred), stability=json.dumps(stab),
                                elevated=", ".join(SIGNAL_TEXT[s] for s in elev) or "none",
                                low=", ".join(SIGNAL_TEXT[s] for s in low) or "none"))
        decision, reason = parse_decision(raw)
        return {"stability": stab, "decision": decision, "reason": reason, "llm_raw": raw,
                "faithfulness": check_faithfulness(reason, elev),
                "steps": state["steps"] + ["check_stability", "llm_decide"]}

    def report(state: AgentState) -> AgentState:
        note = f"{state['decision']} - {state['reason']}"
        return {"report": tools.write_report(state["prediction"], decision_note=note),
                "steps": state["steps"] + ["write_report"]}

    g = StateGraph(AgentState)
    g.add_node("assess", assess)
    g.add_node("accept", accept)
    g.add_node("investigate", investigate)
    g.add_node("report", report)
    g.set_entry_point("assess")
    g.add_conditional_edges("assess", route, {"accept": "accept", "investigate": "investigate"})
    g.add_edge("accept", "report")
    g.add_edge("investigate", "report")
    g.add_edge("report", END)
    return g.compile(checkpointer=MemorySaver())     # checkpointer = case memory, lets us replay each run


def run_case(agent, subject_id):
    cfg = {"configurable": {"thread_id": f"IXI{subject_id}"}}
    return agent.invoke({"subject_id": int(subject_id)}, cfg)
