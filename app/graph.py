from typing import TypedDict, List, Dict
import re

from langgraph.graph import StateGraph, START, END

from .tools import tool_rag_qa, tool_web_fetch, tool_rules_hnc, tool_hybrid_qa


class S(TypedDict):
    question: str
    intent: str
    answer: str
    citations: List
    meta: Dict
    include_web: bool
    history: List[List[str]]


def detect_intent(s: S) -> S:
    q = s["question"].lower()
    if any(k in q for k in ["contingencia", "doble hoy no circula", "imca", "imeca", "aire"]):
        s["intent"] = "LIVE"
    elif any(k in q for k in ["hoy no circula", "puedo circular", "verificación", "holograma"]):
        s["intent"] = "RULES"
    else:
        s["intent"] = "RAG"
    return s


def _parse_rules_params(q: str):
    # terminación: última cifra que aparezca en la pregunta
    term = re.findall(r"(\d)", q)
    terminacion = term[-1] if term else "5"
    # holograma: 00|0|1|2|exento
    holo = re.findall(r"holograma\s*(00|0|1|2|exento)", q)
    holograma = (holo[0] if holo else "1").replace("exento", "0")
    # fecha ISO si aparece, si no hoy
    from datetime import date

    fecha_match = re.findall(r"(20\d{2}-\d{2}-\d{2})", q)
    fecha = fecha_match[0] if fecha_match else date.today().isoformat()
    return terminacion, holograma, fecha


def exec_tool(s: S) -> S:
    if s["intent"] == "LIVE":
        res = tool_web_fetch("CAMe contingencia ambiental hoy CDMX")
    elif s["intent"] == "RULES":
        t, h, f = _parse_rules_params(s["question"])
        res = tool_rules_hnc(t, h, f, fase="sin_fase")
    else:
        # Default intent RAG; if include_web flag is True, run hybrid
        if s.get("include_web", False):
            res = tool_hybrid_qa(s["question"], history=s.get("history"))
        else:
            res = tool_rag_qa(s["question"], history=s.get("history"))

    s["answer"] = res.get("text", "")
    s["citations"] = res.get("citations", [])
    s.setdefault("meta", {})
    s["meta"]["tool_used"] = res.get("tool")
    s["meta"]["cached"] = res.get("cached", False)
    return s


g = StateGraph(S)

g.add_node("detect", detect_intent)

g.add_node("tool", exec_tool)

g.add_edge(START, "detect")

g.add_edge("detect", "tool")

g.add_edge("tool", END)

app = g.compile()
