"""
Text rendering shared by the tools: every table gets a title with its row count, a rule above and below, and
a lighter rule wherever the first index level changes (the categories of sum-sizes, the sub configs of a
checkpoint). Plain ``-`` so the output reads the same in a terminal, a batch log and through grep.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pandas as pd

RULE = "-"
INNER_RULE = "- "


def rule(width: int, inner: bool = False) -> str:
    """
    Args:
        width (int): Length of the line.
        inner (bool): Lighter dashed rule for a change inside a table instead of its frame.

    Returns:
        str: The rule.
    """
    return (INNER_RULE * width)[:width].rstrip() if inner else RULE * width


def fold_list(folds: Iterable[str]) -> str:
    """
    Args:
        folds (Iterable[str]): Fold labels as found in file or directory names, e.g. "0", "10".

    Returns:
        str: The folds space separated in numeric order (non-numeric labels last), ``-`` for none.
    """
    # numeric sort: as text "10" would come before "2"
    ordered = sorted(folds, key=lambda fold: (not fold.isdigit(), int(fold) if fold.isdigit() else 0, fold))
    return " ".join(ordered) or "-"


def table(frame: pd.DataFrame, title: str, **to_string: Any) -> str:
    """
    Render a DataFrame framed by rules, with an inner rule at every change of the first index level.

    Args:
        frame (pd.DataFrame): Table to render; a MultiIndex marks the groups by its first level.
        title (str): Shown above the frame with the row count.
        **to_string (Any): Passed to ``DataFrame.to_string`` (e.g. formatters).

    Returns:
        str: Title, rule, table with inner rules, rule.
    """
    lines = frame.to_string(**to_string).splitlines() if len(frame) else ["(empty)"]
    width = max(len(line) for line in lines)
    rows = f"{len(frame)} row" + ("" if len(frame) == 1 else "s")
    body_start = len(lines) - len(frame)  # header lines: column names and index names
    if isinstance(frame.index, pd.MultiIndex) and len(frame):
        groups = frame.index.get_level_values(0)
        rendered = lines[:body_start]
        for position, line in enumerate(lines[body_start:]):
            if position and groups[position] != groups[position - 1]:
                rendered.append(rule(width, inner=True))
            rendered.append(line)
        lines = rendered
    return "\n".join([f"{title} ({rows})", rule(width), *lines, rule(width)])


def block(title: str, lines: list[str]) -> str:
    """
    Render plain lines (not a table) under a title, framed the same way.

    Args:
        title (str): Shown above the frame.
        lines (list[str]): Content lines.

    Returns:
        str: Title, rule, lines, rule.
    """
    width = max([len(title), *(len(line) for line in lines)])
    return "\n".join([title, rule(width), *lines, rule(width)])
