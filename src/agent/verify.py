"""Check every number, time, id, service and host in an answer against what the tools returned."""
import re

SERVICES = ("gateway", "auth", "order", "payment", "db", "queue", "worker")
RX = {"id": r"\bI\d{4}\b", "date": r"\b\d{4}-\d{2}-\d{2}\b", "time": r"\b\d{1,2}:\d{2}(?::\d{2})?\b",
      "host": r"\bR\d{2}(?:-M\d(?:-[NL][0-9A-Fa-f](?:-[CI]:J\d{2}-U\d{2})?)?)?\b|\b(?:%s)-\d\b" % "|".join(SERVICES)}
NUMBER = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)(\s*%)?")
LIST_MARK = re.compile(r"(?m)^\s*(?:\d+[.)]|[-*])\s+")


def _strip(text):
    for rx in RX.values():
        text = re.sub(rx, " ", text)
    return text


def _numbers(text):
    return [(m.group(1), bool(m.group(2))) for m in NUMBER.finditer(text)]


def claims(answer: str):
    text = LIST_MARK.sub("", answer)
    out = []
    for kind in ("id", "date", "time", "host"):
        out += [(kind, m) for m in re.findall(RX[kind], text)]
        text = re.sub(RX[kind], " ", text)
    out += [("number", n + ("%" if pct else "")) for n, pct in _numbers(text)]
    low = answer.lower()
    out += [("service", s) for s in SERVICES if re.search(rf"\b{s}\b", low)]
    return out


def check(answer: str, corpus: str) -> dict:
    """corpus: tool results, the question and the replay time, as text."""
    low = corpus.lower()
    values = [float(n.replace(",", "")) for n, _ in _numbers(_strip(corpus))]
    # numbers inside times and dates in the corpus also support plain minutes or hours quoted from them
    bad = []
    found = claims(answer)
    for kind, c in found:
        if kind in ("id", "host", "service"):
            ok = c.lower() in low
        elif kind == "date":
            ok = c in corpus
        elif kind == "time":
            hhmm = c[:5] if len(c.split(":")[0]) == 2 else "0" + c[:4]
            ok = hhmm in corpus
        else:
            pct = c.endswith("%")
            raw = c.rstrip("%").replace(",", "")
            x = float(raw)
            decimals = len(raw.split(".")[1]) if "." in raw else 0
            pool = values + ([v * 100 for v in values if v <= 1] if pct else [])
            ok = any(abs(v - x) <= max(0.01 * abs(v), 1e-9) or round(v, decimals) == x for v in pool)
        if not ok:
            bad.append(c)
    return {"claims": len(found), "supported": len(found) - len(bad), "unsupported": bad}


def drop_unsupported(answer: str, corpus: str):
    """Remove every line or sentence that carries an unsupported claim. Returns (text, removed count)."""
    kept, removed = [], 0
    for line in answer.split("\n"):
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", line) if line.strip() else [line]
        good = []
        for part in parts:
            if part.strip() and check(part, corpus)["unsupported"]:
                removed += 1
            else:
                good.append(part)
        if good or not line.strip():
            kept.append(" ".join(good))
    return "\n".join(kept).strip(), removed
