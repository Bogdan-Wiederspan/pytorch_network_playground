"""
The prune flow shared by bbtt-cache, bbtt-models and bbtt-monitoring: a status per entry that says whether it
is a candidate and, if not, why; then the candidates are only deleted with --delete after a confirmation.
"""
from __future__ import annotations

import pathlib
import shutil
from collections.abc import Callable

import pandas as pd

from bbTT.tools import storage

STATUS_ORDER = {"current": 0, "protected": 1, "candidate": 2, "no criterion": 3, "too young": 4, "not listed": 5}


def status(
    key: str,
    age: int,
    protected: dict[str, dict[str, str]],
    listed: list[str] | None,
    older_than: int | None,
    listed_flag: str,
) -> tuple[str, str]:
    """
    Decide whether an entry may be pruned. Nothing is pruned "by default": an entry is a candidate only
    with an explicit selection (*listed*) or a minimum age (*older_than*). This holds for every kind,
    a cache can be rebuilt but the rebuild costs time.

    Args:
        key (str): Hash, training name or run directory.
        age (int): Days since the last modification.
        protected (dict[str, dict[str, str]]): Protected entries of this kind, key -> entry with reason.
        listed (list[str] | None): Explicit selection (--hashes/--names); None for no selection.
        older_than (int | None): Minimum age in days; None for any age.
        listed_flag (str): Name of the tool's selection flag for the notes, "--hashes" or "--names".

    Returns:
        tuple[str, str]: Status and the note that explains a non-candidate.
    """
    if key in protected:
        return "protected", protected[key].get("reason", "")
    if listed is not None and key not in listed:
        return "not listed", listed_flag
    if older_than is not None and age < older_than:
        return "too young", f"--older-than {older_than}"
    if listed is None and older_than is None:
        return "no criterion", f"give {listed_flag} or --older-than"
    return "candidate", ""


def order(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Args:
        frame (pd.DataFrame): With ``status`` and ``age_days`` columns.

    Returns:
        pd.DataFrame: Current and protected first, candidates oldest first, the excluded ones last.
    """
    return frame.assign(_order=frame["status"].map(STATUS_ORDER)).sort_values(["_order", "age_days"], ascending=[True, False]).drop(columns="_order")


def confirm(question: str) -> bool:
    """
    Args:
        question (str): Shown with ``[y/N]``.

    Returns:
        bool: True only on an explicit ``y``/``yes``.
    """
    return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")


def remove_path(path: pathlib.Path) -> None:
    """
    Args:
        path (pathlib.Path): File or directory to delete; a symlink is removed as a link, its target stays.
    """
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def prune(table: pd.DataFrame, what: str, delete: bool, yes: bool, paths_of: Callable[[str], list[pathlib.Path]]) -> int:
    """
    The tail of every prune mode: summarize the candidates, stop unless --delete, confirm, delete.

    There is no lock between this and running trainings: a candidate that a training rewrites between the
    table and the confirmation is deleted anyway; prune while nothing is being written, or use --older-than.

    Args:
        table (pd.DataFrame): Status table with ``status`` and ``bytes`` columns, index = key.
        what (str): Plural noun for the messages, e.g. "caches".
        delete (bool): The --delete flag.
        yes (bool): The --yes flag, skips the confirmation.
        paths_of (Callable[[str], list[pathlib.Path]]): The files or directories that make up one entry.

    Returns:
        int: Exit code, 0 on success, 1 when the deletion was declined.
    """
    candidates = table[table["status"] == "candidate"]
    total = int(candidates["bytes"].sum()) if len(candidates) else 0
    print(f"candidates: {len(candidates)}, {storage.human_size(total)}")
    if not len(candidates):
        return 0
    if not delete:
        print("nothing deleted, add --delete to remove the candidates")
        return 0
    if not yes and not confirm(f"delete {len(candidates)} {what}, {storage.human_size(total)}?"):
        print("declined, nothing deleted")
        return 1
    for key in candidates.index:
        for path in paths_of(key):
            remove_path(path)
            print(f"deleted {path}")
    print(f"freed {storage.human_size(total)}")
    return 0
