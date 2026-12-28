#!/usr/bin/env python3
"""python3 docs/img/make_charts.py : draws the pictures of README.md from the figures in docs/results/. No figure is typed in here."""
from __future__ import annotations

import json
import math
import statistics
from collections.abc import Callable
from html import escape
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
BASE = "1CatRT v2.1.0"


class Theme(NamedTuple):
    paper: str
    ink: str
    muted: str
    grid: str
    ours: str
    base: str
    cards: dict[int, str]   # one hue, darker (on dark paper: lighter) with more cards


THEMES = {
    "light": Theme("#fcfcfb", "#1a1a19", "#575954", "#e3e3df", "#d95728", "#a4a7a0", {1: "#eda184", 2: "#e07247", 4: "#b5421a", 8: "#6f2409"}),
    "dark": Theme("#1a1a19", "#fcfcfb", "#c2c3bc", "#424541", "#ff8754", "#7c7f78", {1: "#8a4a30", 2: "#c4623a", 4: "#ff8f5e", 8: "#ffc9b0"}),
}
KINDS = ("prose", "law", "code", "reasoning")
WORDS = {1: "1 card", 2: "2 cards", 4: "4 cards", 8: "8 cards"}
PANELS = {1: "One card", 2: "Two cards", 4: "Four cards"}
POWER = "V100-SXM2 32 GB at a power limit of 200 W a card"
BOTH = "The same cards at the same power limit, 200 W a card. Each panel has its own scale."


class Figures:
    """One arrangement's runs, as tools/bench.py wrote them. A figure is the mean of its passes."""

    def __init__(self, name: str) -> None:
        path = RESULTS / f"{name}.json"
        self.rows = json.loads(path.read_text())["figures"] if path.exists() else []

    def mean(self, name: str, value: str) -> float | None:
        got = [r["values"][value] for r in self.rows if r["name"] == name]
        return statistics.mean(got) if got else None

    def sizes(self, word: str) -> list[int]:
        """The sizes asked for in `read N`, `together N` and so on, smallest first."""
        return sorted({int(r["name"].split()[1]) for r in self.rows if r["name"].startswith(word + " ")})

    def contexts(self) -> list[int]:
        return sorted({int(r["name"].split()[2]) for r in self.rows if r["name"].startswith("write ")})


Engines = dict[int, Figures]   # by number of cards


def short(tokens: float) -> str:
    return f"{tokens / 1000:.0f}K" if tokens >= 900 else f"{tokens:.0f}"


class Chart:
    def __init__(self, theme: Theme, width: int, height: float, title: str, below: str, about: str) -> None:
        self.c, self.w, self.wide = theme, width, width > 600
        self.out = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height:.0f}" viewBox="0 0 {width} {height:.0f}" role="img" aria-labelledby="t d">',
            f'<title id="t">{escape(title)}</title><desc id="d">{escape(about)}</desc>',
            f'<rect width="100%" height="100%" fill="{theme.paper}"/>',
            '<g font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">',
        ]
        self.text(24, 34, title, 19 if self.wide else 16, bold=True)
        for i, line in enumerate(self.fold(below)):
            self.text(24, 54 + 17 * i, line, 13, muted=True)

    def fold(self, words: str) -> list[str]:
        """The line below the title, in two where the picture is narrow."""
        return [words] if self.wide else folded(words)

    def text(self, x: float, y: float, words: str, size: int = 14, *, bold: bool = False, muted: bool = False, anchor: str = "start") -> None:
        self.out.append(f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-size="{size}" font-weight="{600 if bold else 400}" fill="{self.c.muted if muted else self.c.ink}">{escape(words)}</text>')

    def bar(self, x: float, y: float, length: float, height: float, color: str, words: str = "") -> None:
        self.out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{length:.1f}" height="{height:.1f}" rx="2" fill="{color}">' + (f"<title>{escape(words)}</title>" if words else "") + "</rect>")

    def line(self, x: float, y: float, x2: float, y2: float, color: str = "", width: float = 1) -> None:
        self.out.append(f'<path d="M{x:.1f} {y:.1f} L{x2:.1f} {y2:.1f}" stroke="{color or self.c.grid}" stroke-width="{width}" fill="none"/>')

    def curve(self, places: list[tuple[float, float]], color: str) -> None:
        self.out.append(f'<path d="M{" L".join(f"{x:.1f} {y:.1f}" for x, y in places)}" stroke="{color}" stroke-width="2.5" stroke-linejoin="round" fill="none"/>')
        self.out.extend(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}" stroke="{self.c.paper}" stroke-width="2"/>' for x, y in places)

    def key(self, y: float, entries: list[tuple[str, str, bool]]) -> None:
        """The legend: color, words, whether this is what the picture is about."""
        x = 24.0
        for color, words, strong in entries:
            self.bar(x, y - 10, 14, 10, color)
            self.text(x + 21, y, words, 14 if self.wide else 13, bold=strong, muted=not strong)
            x += 40 + 7.6 * len(words)

    def save(self, name: str) -> None:
        (HERE / f"{name}.svg").write_text("\n".join([*self.out, "</g>", "</svg>", ""]))


def folded(words: str, most: int = 58) -> list[str]:
    lines = [""]
    for word in words.split():
        if len(lines[-1]) + len(word) >= most:
            lines.append("")
        lines[-1] = f"{lines[-1]} {word}".strip()
    return lines


def head(below: str, width: int) -> float:
    """Where the legend stands, below the title and its line."""
    return 78 + (0 if width > 600 else 17 * (len(folded(below)) - 1))


def by_cards(theme: Theme, cards: list[int]) -> list[tuple[str, str, bool]]:
    return [(theme.cards[n], WORDS[n], True) for n in cards]


# --- this build by itself

def reading(theme: Theme, width: int, ours: Engines, base: Engines) -> Chart:
    cards = [n for n in ours if ours[n].sizes("read")]
    rows = []
    for s in sorted({s for n in cards for s in ours[n].sizes("read")}):
        # A length that was measured on fewer cards only has no bar for more; one that no chat on so few cards can hold says so.
        bars = [(n, ours[n].mean(f"read {s}", "read_per_s")) for n in cards if s in ours[n].sizes("read") or s > max(ours[n].sizes("read"))]
        rows.append((next(v for n in cards if (v := ours[n].mean(f"read {s}", "tokens"))), bars))
    below = f"{POWER}, the second board of eight at 185 W"
    y = head(below, width)
    c = Chart(theme, width, y + 26 + sum(18 * len(b) + 14 for _, b in rows), "Reading a new prompt, tokens a second", below, "Tokens a second for each length of the prompt on one, two, four and eight cards.")
    c.key(y, by_cards(theme, cards))
    y += 24
    left = 132 if c.wide else 78
    room, top = width - left - 78, max(v for _, b in rows for _, v in b if v)
    for tokens, bars in rows:
        c.text(left - 14, y + 9 * len(bars) + 4, f"{short(tokens)} tokens" if c.wide else short(tokens), 14, anchor="end")
        for n, speed in bars:
            if speed:
                c.bar(left, y, room * speed / top, 15, theme.cards[n], f"{short(tokens)} tokens, {WORDS[n]}: {speed:,.0f} tokens a second")
                c.text(left + room * speed / top + 8, y + 12, f"{speed:,.0f}", 14, bold=True)
            else:
                c.text(left, y + 12, f"longer than a chat on {WORDS[n]} can be", 12, muted=True)
            y += 18
        y += 14
    return c


def writing(theme: Theme, width: int, ours: Engines, base: Engines) -> Chart:
    cards = [n for n in (1, 2, 4) if ours[n].contexts()]
    contexts, wide = ours[cards[0]].contexts(), width > 600
    get = lambda n, k, t: ours[n].mean(f"write {k} {t} 1", "write_per_s") or 0
    top = max(get(n, k, t) for n in cards for k in KINDS for t in contexts)
    panel = 34 + len(KINDS) * (18 * len(cards) + 14)
    below = f"{POWER}, temperature 1. Eight cards write as fast as four."
    y0 = head(below, width)
    c = Chart(theme, width, y0 + 18 + panel * (1 if wide else len(contexts)), "Writing in one chat, tokens a second", below, "Tokens a second by kind of text and length of the chat on one, two and four cards.")
    c.key(y0, by_cards(theme, cards))
    span = (width - 48 - 28) / 2 if wide else width - 48
    for p, t in enumerate(contexts):
        x, y = (24 + p * (span + 28), y0 + 32) if wide else (24, y0 + 32 + p * panel)
        c.text(x, y, f"In a chat of {short(ours[cards[0]].mean(f'write prose {t} 1', 'prompt_tokens') or t)} tokens", 15, bold=True)
        left, room, y = x + 86, span - 86 - 42, y + 14
        for k in KINDS:
            c.text(left - 12, y + 9 * len(cards) + 4, k.capitalize(), 14, anchor="end")
            for n in cards:
                c.bar(left, y, room * get(n, k, t) / top, 15, theme.cards[n], f"{k}, {WORDS[n]}: {get(n, k, t):,.0f} tokens a second")
                c.text(left + room * get(n, k, t) / top + 7, y + 12, f"{get(n, k, t):.0f}", 13, bold=True)
                y += 18
            y += 14
    return c


Line = tuple[str, bool, list[tuple[int, float]]]   # color, whether the picture is about it, (chats, speed)


def lines(c: Chart, box: tuple[float, float, float, float], ticks: list[int], every: list[Line], step: int, ends: Callable[[float], str]) -> None:
    """Curves over the number of chats in the box (left, right, bottom, top), with the last figure of each beside it."""
    x0, x1, y0, y1 = box
    top = step * math.ceil(max(v for _, _, points in every for _, v in points) / step)
    at = lambda s, v: (x0 + (x1 - x0) * ticks.index(s) / (len(ticks) - 1), y0 - (y0 - y1) * v / top)
    for v in range(0, top + 1, step):
        c.line(x0, at(ticks[0], v)[1], x1, at(ticks[0], v)[1])
        c.text(x0 - 10, at(ticks[0], v)[1] + 5, f"{v:,}", 13, muted=True, anchor="end")
    for s in ticks:
        c.text(at(s, 0)[0], y0 + 22, str(s), 13, muted=True, anchor="middle")
    c.text((x0 + x1) / 2, y0 + 44, "Chats at once", 13, muted=True, anchor="middle")
    marks = []
    for color, strong, points in every:
        places = [at(*p) for p in points]
        c.curve(places, color)
        marks.append((places[-1], strong, ends(points[-1][1])))
    last: dict[float, float] = {}
    for (x, y), strong, words in sorted(marks, key=lambda e: -e[0][1]):   # from below upwards, no label on another at the same place
        y = min(y, last.get(x, 1e9) - 17)
        c.text(x + 10, y + 5, words, 14, bold=strong, muted=not strong)
        last[x] = y


def nice(top: float) -> int:
    return next(s for s in (10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000) if top / s <= 5)


def chats(theme: Theme, width: int, ours: Engines, base: Engines) -> Chart:
    cards = [n for n in ours if ours[n].sizes("together")]
    ticks, wide = sorted({s for n in cards for s in ours[n].sizes("together")}), width > 600
    get = lambda n, s: ours[n].mean(f"together {s}", "write_per_s") or 0
    below = f"{POWER}. Eight cards are two servers of four, the second at 185 W."
    y0 = head(below, width)
    c = Chart(theme, width, y0 + (330 if wide else 630), "Several chats at once, tokens a second", below, "On one, two, four and eight cards: the writing speeds of all chats added up, and the speed of each chat, for 1 to 16 chats at once.")
    c.key(y0, by_cards(theme, cards))
    span = (width - 48 - 28) / 2 if wide else width - 48
    for p, (name, of) in enumerate((("All chats together", lambda v, s: v), ("Each chat", lambda v, s: v / s))):
        x, y = (24 + p * (span + 28), y0 + 32) if wide else (24, y0 + 32 + p * 300)
        c.text(x, y, name, 15, bold=True)
        every: list[Line] = [(theme.cards[n], True, [(s, of(get(n, s), s)) for s in ours[n].sizes("together")]) for n in cards]
        lines(c, (x + 44, x + span - 46, y + 224, y + 24), ticks, every, nice(max(v for _, _, pts in every for _, v in pts)), lambda v: f"{v:,.0f}")
    return c


# --- beside 1CatRT, one panel for each number of cards

def compare_bars(theme: Theme, width: int, title: str, about: str, panels: dict[int, list[tuple[str, float | None, float | None]]], label: float) -> Chart:
    """Two bars a row, this build and 1CatRT; each panel in a scale of its own."""
    wide, row = width > 600, 42
    y0, tall = head(BOTH, width), 36 + row * max(len(r) for r in panels.values())
    c = Chart(theme, width, y0 + 16 + (tall if wide else sum(36 + row * len(r) for r in panels.values())), title, BOTH, about)
    c.key(y0, [(theme.ours, "This build", True), (theme.base, BASE, False)])
    span, x, y = (width - 48 - 2 * 24) / 3 if wide else width - 48, 24.0, y0 + 32
    for n, rows in panels.items():
        c.text(x, y, PANELS[n], 15, bold=True)
        left, room, top = x + label, span - label - 48, max(v for _, *pair in rows for v in pair if v)
        for i, (name, *pair) in enumerate(rows):
            yy = y + 14 + row * i
            c.text(left - 10, yy + 19, name, 14 if wide else 13, anchor="end")
            for speed, color, dy, strong in ((pair[0], theme.ours, 0, True), (pair[1], theme.base, 16, False)):
                if speed:
                    c.bar(left, yy + dy, room * speed / top, 14, color, f"{PANELS[n]}, {name}: {speed:,.0f} tokens a second")
                    c.text(left + room * speed / top + 7, yy + dy + 12, f"{speed:,.0f}", 13, bold=strong, muted=not strong)
        if wide:
            x += span + 24
        else:
            y += 36 + row * len(rows)
    return c


def compare_writing(theme: Theme, width: int, ours: Engines, base: Engines) -> Chart:
    t = ours[4].contexts()[0]
    get = lambda f, k: f.mean(f"write {k} {t} 1", "write_per_s")
    return compare_bars(theme, width, f"Writing in one chat of {short(ours[4].mean(f'write prose {t} 1', 'prompt_tokens') or t)} tokens, tokens a second", "This build and 1CatRT v2.1.0 by kind of text, at temperature 1.",
                        {n: [(k.capitalize(), get(ours[n], k), get(base[n], k)) for k in KINDS] for n in PANELS}, 84)


def compare_reading(theme: Theme, width: int, ours: Engines, base: Engines) -> Chart:
    get = lambda f, s: f.mean(f"read {s}", "read_per_s")
    return compare_bars(theme, width, "Reading a new prompt, tokens a second", "This build and 1CatRT v2.1.0 for each length of the prompt.",
                        {n: [(short(ours[n].mean(f"read {s}", "tokens") or s), get(ours[n], s), get(base[n], s)) for s in ours[n].sizes("read")] for n in PANELS}, 52)


def compare_quoting(theme: Theme, width: int, ours: Engines, base: Engines) -> Chart:
    get = lambda f, s: f.mean(f"quote {s}", "write_per_s")
    return compare_bars(theme, width, "Repeating a passage of the chat, tokens a second", "This build and 1CatRT v2.1.0, the passage about 1,000 and 30,000 tokens back.",
                        {n: [(f"{short(ours[n].mean(f'quote {s}', 'prompt_tokens') or s)} back", get(ours[n], s), get(base[n], s)) for s in ours[n].sizes("quote")] for n in PANELS}, 84)


def compare_chats(theme: Theme, width: int, ours: Engines, base: Engines) -> Chart:
    wide = width > 600
    y0 = head(BOTH, width)
    c = Chart(theme, width, y0 + (300 if wide else 32 + 3 * 268), "Several chats together, tokens a second", BOTH, "The writing speeds of all chats added up, this build and 1CatRT v2.1.0, for 1 to 16 chats on one, two and four cards.")
    c.key(y0, [(theme.ours, "This build", True), (theme.base, BASE, False)])
    span = (width - 48 - 2 * 24) / 3 if wide else width - 48
    for p, (n, name) in enumerate(PANELS.items()):
        x, y = (24 + p * (span + 24), y0 + 32) if wide else (24, y0 + 32 + p * 268)
        c.text(x, y, name, 15, bold=True)
        ticks = ours[n].sizes("together")
        every: list[Line] = [(color, strong, [(s, v) for s in ticks if (v := f[n].mean(f"together {s}", "write_per_s"))]) for f, color, strong in ((base, theme.base, False), (ours, theme.ours, True))]
        lines(c, (x + 44, x + span - 46, y + 196, y + 24), ticks, every, nice(max(v for _, _, pts in every for _, v in pts)), lambda v: f"{v:,.0f}")
    return c


def main() -> None:
    ours, base = ({n: Figures(f"{name}-{n}") for n in (1, 2, 4, 8)} for name in ("this-build", "1catrt-2.1.0"))
    pairs = {**ours, 8: Figures("this-build-4+4")}   # eight cards read together in one server; several chats go to two servers
    for name, theme in THEMES.items():
        for narrow, width in (("", 880), ("-narrow", 420)):
            for draw in (reading, writing, chats, compare_writing, compare_reading, compare_quoting, compare_chats):
                draw(theme, width, pairs if draw is chats else ours, base).save(f"{draw.__name__.replace('_', '-')}{narrow}-{name}")


if __name__ == "__main__":
    main()
