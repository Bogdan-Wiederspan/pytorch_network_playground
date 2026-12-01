from __future__ import annotations

import argparse
import os
import pathlib
import re

import pandas as pd

from bbTT.cli import ParserBuilder
from bbTT.tools import pruning, render, storage

KIND = "model"
# <name>_fold<k>.pt (checkpoint_path) and <name>_fold<k>.pt2 (export_pt2) share the naming scheme
FOLD_FILE_PATTERN = re.compile(r"^(?P<name>.+)_fold(?P<fold>\d+)$")


def model_files(models_dir: pathlib.Path) -> dict[str, list[pathlib.Path]]:
    """
    Args:
        models_dir (pathlib.Path): ``$MODELS_DIR``.

    Returns:
        dict[str, list[pathlib.Path]]: Training name -> its checkpoint and export files, sorted by name.
    """
    files: dict[str, list[pathlib.Path]] = {}
    for path in sorted(models_dir.iterdir()):
        if path.suffix not in (".pt", ".pt2") or not path.is_file():
            continue
        match = FOLD_FILE_PATTERN.match(path.stem)
        files.setdefault(match["name"] if match else path.stem, []).append(path)
    return files


def describe(paths: list[pathlib.Path]) -> dict[str, object]:
    """
    Args:
        paths (list[pathlib.Path]): Files of one training.

    Returns:
        dict[str, object]: ``checkpoints`` and ``exports`` (fold lists), ``age_days``, ``bytes``, ``size``, ``modified``
        (of the newest file).
    """
    folds = lambda suffix: " ".join(sorted(m["fold"] for p in paths if p.suffix == suffix for m in [FOLD_FILE_PATTERN.match(p.stem)] if m)) or "-"
    size = sum(path.stat().st_size for path in paths)
    newest = max(paths, key=lambda path: path.stat().st_mtime)
    return {
        "checkpoints": folds(".pt"),
        "exports": folds(".pt2"),
        "age_days": storage.age_days(newest),
        "bytes": size,
        "size": storage.human_size(size),
        "modified": storage.modified(newest).strftime("%Y-%m-%d %H:%M"),
    }


def overview(models_dir: pathlib.Path) -> pd.DataFrame:
    """
    Args:
        models_dir (pathlib.Path): ``$MODELS_DIR``.

    Returns:
        pd.DataFrame: Index training name; columns ``checkpoints``, ``exports``, ``size``, ``modified``; newest first.
    """
    rows = {name: describe(paths) for name, paths in model_files(models_dir).items()}
    columns = ["checkpoints", "exports", "size", "modified"]
    return pd.DataFrame.from_dict(rows, orient="index", columns=columns).rename_axis("name").sort_values("modified", ascending=False)


def prune_table(models_dir: pathlib.Path, protected: dict[str, dict[str, str]], names: list[str] | None, older_than: int | None) -> pd.DataFrame:
    """
    Every training with a status; a training is a candidate only with ``--names`` or ``--older-than``.

    Args:
        models_dir (pathlib.Path): ``$MODELS_DIR``.
        protected (dict[str, dict[str, str]]): Protected models, name -> entry with reason.
        names (list[str] | None): Explicit selection; None for none.
        older_than (int | None): Minimum age of the newest file in days; None for any.

    Returns:
        pd.DataFrame: Index name; columns ``status``, ``checkpoints``, ``exports``, ``age_days``, ``bytes``, ``size``, ``modified``, ``note``.
    """
    rows = {}
    for name, paths in model_files(models_dir).items():
        info = describe(paths)
        state, note = pruning.status(name, info["age_days"], protected, names, older_than, listed_flag="--names")
        rows[name] = {"status": state, **info, "note": note}
    columns = ["status", "checkpoints", "exports", "age_days", "bytes", "size", "modified", "note"]
    return pruning.order(pd.DataFrame.from_dict(rows, orient="index", columns=columns).rename_axis("name"))


def build_parser() -> argparse.ArgumentParser:
    """
    Returns:
        argparse.ArgumentParser: The tool's parser, also read by ``bbtt-help``.
    """
    return ParserBuilder(
        "prune_mode", "names", "older_than", "delete", "yes", "protect", "unprotect", "protected",
        prog="bbtt-models",
        description=(
            "The trainings in $MODELS_DIR, checkpoints (<name>_fold<k>.pt) and exports (.pt2) grouped by training name: "
            "a quick overview (--ls) or the prune view (--prune). A training is a candidate only when named with --names "
            "or older than --older-than; protected ones never. Deletion removes all folds and exports of the name."
        ),
        epilog=(
            "examples:\n"
            "  bbtt-models --ls\n"
            "  bbtt-models --prune                                # statuses only, nothing is a candidate without a criterion\n"
            "  bbtt-models --prune --older-than 60\n"
            "  bbtt-models --prune --names lrscan-lr1e-3 lrscan-lr3e-3 --delete\n"
            "  bbtt-models --protect monitoring_v2 best model for the note\n"
            "  bbtt-models --protected"
        ),
    ).parser


def main(argv: list[str] | None = None) -> int:
    """
    Entry point of ``bbtt-models``.

    Args:
        argv (list[str] | None): Command line arguments without the program name.

    Returns:
        int: Exit code, 0 on success, 1 when a deletion was declined.
    """
    parser = build_parser()
    args = ParserBuilder.parse(parser, argv)
    models_dir = pathlib.Path(os.environ["MODELS_DIR"])

    if args.protect is not None:
        key, *reason = args.protect
        storage.protect(KIND, key, " ".join(reason))
        print(f"protected {KIND} {key}")
    if args.unprotect is not None and not storage.unprotect(KIND, args.unprotect):
        parser.error(f"no protected {KIND} '{args.unprotect}'")
    elif args.unprotect is not None:
        print(f"unprotected {KIND} {args.unprotect}")
    protected = storage.protected_entries(KIND)
    if args.protected:
        existing = model_files(models_dir)
        rows = {key: {**entry, "exists": "yes" if key in existing else "no"} for key, entry in protected.items()}
        print(render.table(pd.DataFrame.from_dict(rows, orient="index", columns=["reason", "added", "exists"]).rename_axis("name"), f"protected models in {storage.protected_path()}"))
    if not (args.ls or args.prune):
        if args.protect is None and args.unprotect is None and not args.protected:
            parser.error("nothing to do: give --ls or --prune, or --protect/--unprotect/--protected")
        return 0

    with pd.option_context("display.max_rows", None, "display.width", None, "display.max_colwidth", None):
        if args.ls:
            print(render.table(overview(models_dir), f"trainings in {models_dir}"))
            return 0
        table = prune_table(models_dir, protected, args.names, args.older_than)
        print(render.table(table.drop(columns="bytes"), f"trainings in {models_dir}"))
    files = model_files(models_dir)
    return pruning.prune(table, "trainings", args.delete, args.yes, lambda name: files[name])
