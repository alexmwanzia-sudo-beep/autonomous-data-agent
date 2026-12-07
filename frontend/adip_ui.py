"""Reusable HTML helpers for the ADIP Analysis workbench."""

from html import escape
from pathlib import Path
from typing import Any

import streamlit as st


def load_theme(path: str | Path | None = None) -> None:
    css_path = Path(path) if path else Path(__file__).with_name("analysis_theme.css")
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def tag(kind: str, text: str) -> str:
    return f'<span class="adip-tag {escape(kind, quote=True)}">{escape(text)}</span>'


def kpi(value: str, label: str, tone: str = "") -> str:
    return (
        f'<div class="adip-kpi {escape(tone, quote=True)}"><b>{escape(value)}</b>'
        f'<span>{escape(label)}</span></div>'
    )


def card(title: str, note: str = "", body: str = "") -> str:
    return (
        f'<div class="adip-card"><h3>{escape(title)}</h3>'
        f'<div class="adip-nt">{escape(note)}</div>{body}</div>'
    )


def rec(bold: str, text: str = "") -> str:
    return f'<div class="adip-rec"><b>{escape(bold)}</b> {escape(text)}</div>'


def empty(text: str) -> str:
    return f'<div class="adip-em">{escape(text)}</div>'


def tile(label: str, value: str) -> str:
    return (
        f'<div class="adip-tile"><small>{escape(label)}</small>'
        f'<b>{escape(value)}</b></div>'
    )


def bar_row(label: str, pct: float, value: str, color: str = "var(--in)") -> str:
    bounded_pct = max(0.0, min(100.0, float(pct)))
    return (
        f'<div class="adip-br"><span>{escape(label)}</span><div class="adip-bb">'
        f'<i style="width:{bounded_pct:.2f}%;background:{escape(color, quote=True)}">'
        f'</i></div><span>{escape(value)}</span></div>'
    )


def table(headers: list[str], rows: list[list[Any]]) -> str:
    th = "".join(f"<th>{escape(str(header))}</th>" for header in headers)
    tr = "".join(
        "<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return (
        '<div style="overflow-x:auto"><table class="adip-table">'
        f"<tr>{th}</tr>{tr}</table></div>"
    )


def severity_counts(counts: dict[str, int]) -> str:
    colors = {
        "Critical": "var(--bd)",
        "High": "var(--wn)",
        "Medium": "var(--in)",
        "Low": "var(--vi)",
    }
    cells = "".join(
        f'<div style="--c:{colors[k]}"><b>{int(v)}</b><span>{escape(k)}</span></div>'
        for k, v in counts.items()
        if k in colors
    )
    return f'<div class="adip-sev">{cells}</div>'


def strip(stats: dict[str, float], log: bool = False) -> str:
    """Render a range strip from min, max, p1, p25, med, p75, and p99."""
    import math

    low, high = float(stats["min"]), float(stats["max"])
    if log and (low <= 0 or high <= 0):
        raise ValueError("Logarithmic range strips require positive minimum and maximum.")
    if high == low:
        raise ValueError("Range strips require distinct minimum and maximum values.")

    transform = math.log if log else float

    def position(value: float) -> float:
        result = (transform(float(value)) - transform(low)) / (
            transform(high) - transform(low)
        )
        return max(0.0, min(100.0, result * 100))

    p1, p25, median = (position(stats[key]) for key in ("p1", "p25", "med"))
    p75, p99 = (position(stats[key]) for key in ("p75", "p99"))
    return (
        '<div class="adip-strip"><i class="tr"></i>'
        f'<i class="wh" style="left:{p1:.2f}%;width:{p99-p1:.2f}%"></i>'
        f'<i class="bx" style="left:{p25:.2f}%;width:{p75-p25:.2f}%"></i>'
        f'<i class="md" style="left:{median:.2f}%"></i>'
        f'<span class="lb" style="left:0">{escape(str(stats["min"]))}</span>'
        f'<span class="lb" style="left:{median:.2f}%;color:var(--wn)">'
        f'median {escape(str(stats["med"]))}</span>'
        f'<span class="lb" style="left:100%">{escape(str(stats["max"]))}</span>'
        "</div>"
    )
