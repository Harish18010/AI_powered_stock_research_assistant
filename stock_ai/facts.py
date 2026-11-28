from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class Fact:
    id: str
    key: str
    group: str
    label: str
    value: float | None
    display: str
    note: str = ""


@dataclass
class FactSheet:
    currency: str = "INR"
    facts: list[Fact] = field(default_factory=list)
    _by_key: dict[str, Fact] = field(default_factory=dict)

    def money(self, v: float | None) -> str:
        if v is None or _nan(v):
            return "n/a"
        if self.currency == "INR":
            return f"Rs {v / 1e7:,.1f} Cr"
        return f"{v / 1e6:,.1f}M {self.currency}"

    @staticmethod
    def pct(v: float | None, signed: bool = False) -> str:
        if v is None or _nan(v):
            return "n/a"
        return f"{v * 100:+.1f}%" if signed else f"{v * 100:.1f}%"

    @staticmethod
    def num(v: float | None, d: int = 2, suffix: str = "") -> str:
        if v is None or _nan(v):
            return "n/a"
        return f"{v:,.{d}f}{suffix}"

    def add(self, key: str, group: str, label: str, value: float | None,
            display: str, note: str = "") -> str | None:
        if value is None or _nan(value):
            return None
        fid = f"F{len(self.facts) + 1}"
        f = Fact(fid, key, group, label, float(value), display, note)
        self.facts.append(f)
        self._by_key[key] = f
        return fid

    def get(self, key: str) -> Fact | None:
        return self._by_key.get(key)

    def value(self, key: str) -> float | None:
        f = self._by_key.get(key)
        return f.value if f else None

    def id_of(self, key: str) -> str | None:
        f = self._by_key.get(key)
        return f.id if f else None

    def ids(self) -> set[str]:
        return {f.id for f in self.facts}

    def render(self) -> str:
        lines, group = [], None
        for f in self.facts:
            if f.group != group:
                group = f.group
                lines.append(f"## {group}")
            note = f" ({f.note})" if f.note else ""
            lines.append(f"[{f.id}] {f.label}: {f.display}{note}")
        return "\n".join(lines)


def _nan(v: float) -> bool:
    try:
        return math.isnan(v) or math.isinf(v)
    except TypeError:
        return True
