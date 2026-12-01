from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
import shutil
from typing import Any

import pandas as pd

from bbTT.cli import ParserBuilder
from bbTT.tools import render
from bbTT.tools.cache_ls import directory_size, human_size
from bbTT.tools.sum_sizes import ERAS

KINDS = ("cache", "model", "run")  # what the protected list can hold; prune handles caches so far
PROTECTED_FILE = "protected.json"  # in $STORE_DIR, next to the caches, models and runs it refers to


def protected_path() -> pathlib.Path:
    """
    Returns:
        pathlib.Path: ``$STORE_DIR/protected.json``.
    """
    return pathlib.Path(os.environ["STORE_DIR"]) / PROTECTED_FILE


def load_protected() -> dict[str, dict[str, dict[str, str]]]:
    """
    Returns:
        dict[str, dict[str, dict[str, str]]]: ``{kind + "s": {key: {"reason": ..., "added": ...}}}``, every kind present.
    """
    path = protected_path()
    content = json.loads(path.read_text()) if path.exists() else {}
    return {f"{kind}s": content.get(f"{kind}s", {}) for kind in KINDS}


def save_protected(protected: dict[str, dict[str, dict[str, str]]]) -> None:
    """
    Args:
        protected (dict[str, dict[str, dict[str, str]]]): As returned by :func:`load_protected`.
    """
    path = protected_path()
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(protected, indent=2, sort_keys=True))
    tmp.replace(path)


def exists(kind: str, key: str) -> bool:
    """
    Args:
        kind (str): cache, model or run.
        key (str): Hash, training name or run directory.

    Returns:
        bool: Whether the entry is on disk (a model: any ``<name>_fold*`` file).
    """
    if kind == "cache":
        return (pathlib.Path(os.environ["CACHE_DIR"]) / key).is_dir()
    if kind == "model":
        return any(pathlib.Path(os.environ["MODELS_DIR"]).glob(f"{key}_fold*"))
    return (pathlib.Path(os.environ["TENSORBOARD_DIR"]) / key).is_dir()


def protected_table(protected: dict[str, dict[str, dict[str, str]]]) -> pd.DataFrame:
    """
    Args:
        protected (dict[str, dict[str, dict[str, str]]]): As returned by :func:`load_protected`.

    Returns:
        pd.DataFrame: Index (kind, key); columns ``reason``, ``added``, ``exists``.
    """
    rows = {
        (kind, key): {"reason": entry.get("reason", ""), "added": entry.get("added", ""), "exists": "yes" if exists(kind, key) else "no"}
        for kind in KINDS
        for key, entry in sorted(protected[f"{kind}s"].items())
    }
    frame = pd.DataFrame.from_dict(rows, orient="index", columns=["reason", "added", "exists"])
    frame.index = pd.MultiIndex.from_tuples(list(rows), names=["kind", "key"]) if rows else pd.MultiIndex.from_tuples([], names=["kind", "key"])
    return frame


def cache_table(
    cache_root: pathlib.Path,
    current_hash: str,
    protected_caches: dict[str, dict[str, str]],
    hashes: list[str] | None,
    older_than: int | None,
) -> pd.DataFrame:
    """
    Every cache with a status that says whether it may be pruned and, if not, why.

    Args:
        cache_root (pathlib.Path): ``$CACHE_DIR``.
        current_hash (str): Hash of the current DataConfig, implicitly protected.
        protected_caches (dict[str, dict[str, str]]): The ``caches`` part of the protected list.
        hashes (list[str] | None): Restrict the candidates to these hashes; None for all.
        older_than (int | None): Candidates must be at least this many days unmodified; None for any age.

    Returns:
        pd.DataFrame: Index hash; columns ``status``, ``eras``, ``age_days``, ``bytes``, ``size``, ``modified``,
        ``note``; status one of current, protected, candidate, not listed (--hashes), too young (--older-than).
    """
    now = datetime.datetime.now()
    rows = {}
    for path in sorted(cache_root.iterdir()):
        if not path.is_dir():
            continue
        name = path.name
        modified = datetime.datetime.fromtimestamp(path.stat().st_mtime)
        age = (now - modified).days
        if name == current_hash:
            status, note = "current", ""
        elif name in protected_caches:
            status, note = "protected", protected_caches[name].get("reason", "")
        elif hashes is not None and name not in hashes:
            status, note = "not listed", "--hashes"
        elif older_than is not None and age < older_than:
            status, note = "too young", f"--older-than {older_than}"
        else:
            status, note = "candidate", ""
        size = directory_size(path)
        eras = sorted((file.stem for file in path.glob("*.pt")), key=lambda era: (era not in ERAS, ERAS.index(era) if era in ERAS else era))
        rows[name] = {
            "status": status,
            "eras": " ".join(eras) or "-",
            "age_days": age,
            "bytes": size,
            "size": human_size(size),
            "modified": modified.strftime("%Y-%m-%d %H:%M"),
            "note": note,
        }
    columns = ["status", "eras", "age_days", "bytes", "size", "modified", "note"]
    frame = pd.DataFrame.from_dict(rows, orient="index", columns=columns).rename_axis("hash")
    # current first, then protected, candidates oldest first, the excluded ones last
    order = {"current": 0, "protected": 1, "candidate": 2, "too young": 3, "not listed": 4}
    return frame.assign(_order=frame["status"].map(order)).sort_values(["_order", "age_days"], ascending=[True, False]).drop(columns="_order")


def confirm(question: str) -> bool:
    """
    Args:
        question (str): Shown with ``[y/N]``.

    Returns:
        bool: True only on an explicit ``y``/``yes``.
    """
    return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")


def build_parser() -> argparse.ArgumentParser:
    """
    Returns:
        argparse.ArgumentParser: The tool's parser, also read by ``bbtt-help``.
    """
    return ParserBuilder(
        "caches", "hashes", "older_than", "delete", "yes", "protect", "unprotect", "protected",
        prog="bbtt-prune",
        description=(
            "List the data caches with a status and delete the candidates. Without --delete nothing is deleted. "
            "The current config's cache and the entries of $STORE_DIR/protected.json are never candidates."
        ),
        epilog=(
            "examples:\n"
            "  bbtt-prune --caches                               # every cache with its status, nothing happens\n"
            "  bbtt-prune --caches --older-than 14 --delete      # asks before deleting\n"
            "  bbtt-prune --caches --hashes 7f3c0b19aa --delete --yes\n"
            "  bbtt-prune --protect cache 7f3c0b19aa baseline without regressor features\n"
            "  bbtt-prune --protect model monitoring_v2 best model for the note\n"
            "  bbtt-prune --unprotect cache 7f3c0b19aa\n"
            "  bbtt-prune --protected\n"
            "notes:\n"
            "  there is no lock between prune and running trainings: a candidate that a training rebuilds while you\n"
            "  answer the confirmation is deleted anyway; prune while no cache is being built, or use --older-than.\n"
            "  a symlinked cache directory is not followed and has to be removed by hand."
        ),
    ).parser


def main(argv: list[str] | None = None) -> int:
    """
    Entry point of ``bbtt-prune``.

    Args:
        argv (list[str] | None): Command line arguments without the program name.

    Returns:
        int: Exit code, 0 on success, 1 when a deletion was declined.
    """
    parser = build_parser()
    args = ParserBuilder.parse(parser, argv)
    protected = load_protected()

    # --- the protected list -------------------------------------------------------------------------------
    if args.protect is not None:
        if len(args.protect) < 2 or args.protect[0] not in KINDS:
            parser.error(f"--protect expects KIND KEY [REASON...], KIND one of {KINDS}")
        kind, key, *reason = args.protect
        protected[f"{kind}s"][key] = {"reason": " ".join(reason), "added": datetime.date.today().isoformat()}
        save_protected(protected)
        print(f"protected {kind} {key}" + ("" if exists(kind, key) else "  (note: does not exist on disk right now)"))
    if args.unprotect is not None:
        kind, key = args.unprotect
        if kind not in KINDS or key not in protected[f"{kind}s"]:
            parser.error(f"no protected {kind} '{key}'")
        del protected[f"{kind}s"][key]
        save_protected(protected)
        print(f"unprotected {kind} {key}")
    if args.protected:
        with pd.option_context("display.max_rows", None, "display.width", None, "display.max_colwidth", None):
            print(render.table(protected_table(protected), f"protected entries in {protected_path()}"))
    if not args.caches:
        if args.protect is None and args.unprotect is None and not args.protected:
            parser.error("nothing to do: give --caches, or --protect/--unprotect/--protected")
        return 0

    # --- caches ---------------------------------------------------------------------------------------------
    from bbTT.configs.io_config import DataConfig  # local import: only needed for the current hash

    cache_root = pathlib.Path(os.environ["CACHE_DIR"])
    current_hash = DataConfig().content_hash()
    table = cache_table(cache_root, current_hash, protected["caches"], args.hashes, args.older_than)
    candidates = table[table["status"] == "candidate"]
    total = int(candidates["bytes"].sum()) if len(candidates) else 0
    with pd.option_context("display.max_rows", None, "display.width", None, "display.max_colwidth", None):
        print(render.table(table.drop(columns="bytes"), f"caches in {cache_root}"))
    print(f"candidates: {len(candidates)}, {human_size(total)}")
    if not len(candidates):
        return 0
    if not args.delete:
        print("nothing deleted, add --delete to remove the candidates")
        return 0

    if not args.yes and not confirm(f"delete {len(candidates)} caches, {human_size(total)}?"):
        print("declined, nothing deleted")
        return 1
    # The table was built before the confirmation: a cache that a training (re)writes in the meantime is still
    # deleted if it was a candidate, there is no lock between prune and the trainings. Run prune while no
    # training builds a cache, or narrow the candidates with --older-than. A cache that is a symlink is not
    # followed (rmtree refuses), so a linked cache has to be removed by hand.
    for name in candidates.index:
        shutil.rmtree(cache_root / name)
        print(f"deleted {cache_root / name}")
    print(f"freed {human_size(total)}")
    return 0
