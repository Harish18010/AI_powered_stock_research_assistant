from __future__ import annotations

import re

_CITE_BLOCK = re.compile(r"\[\s*((?:[FD]\d+)(?:\s*[,;]\s*[FD]\d+)*)\s*\]")
_ID = re.compile(r"[FD]\d+")
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def extract_citations(text: str) -> list[str]:
    ids: list[str] = []
    for block in _CITE_BLOCK.findall(text):
        ids += _ID.findall(block)
    return list(dict.fromkeys(ids))


def strip_citations(text: str) -> str:
    return _CITE_BLOCK.sub("", text)


def numbers_in(text: str) -> list[tuple[float, int, str]]:
    out = []
    for raw in _NUM.findall(strip_citations(text)):
        clean = raw.replace(",", "").rstrip(".")
        if not clean:
            continue
        decimals = len(clean.split(".")[1]) if "." in clean else 0
        out.append((float(clean), decimals, raw))
    return out


def _trivial(value: float, decimals: int) -> bool:
    if decimals == 0 and (value < 10 or 1900 <= value <= 2100):
        return True
    return False


def check_grounding(answer: str, context: str, valid_ids: set[str]) -> dict:
    cited = extract_citations(answer)
    invalid = [c for c in cited if c not in valid_ids]
    ctx_nums = [v for v, _, _ in numbers_in(context)]

    unsupported, checked = [], 0
    for v, d, raw in numbers_in(answer):
        if _trivial(v, d):
            continue
        checked += 1
        if not any(round(c, d) == round(v, d) for c in ctx_nums):
            unsupported.append(raw)
    unsupported = list(dict.fromkeys(unsupported))
    score = 1.0 if checked == 0 else 1 - len(unsupported) / checked

    if not cited:
        status = "uncited"
    elif invalid or unsupported:
        status = "review"
    else:
        status = "grounded"
    return {"status": status, "citations_found": len(cited), "invalid_citations": invalid,
            "unsupported_numbers": unsupported, "numbers_checked": checked,
            "number_support_score": round(score, 3)}
