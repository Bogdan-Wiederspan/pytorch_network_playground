from __future__ import annotations

import argparse
import fnmatch
import os
import pathlib

import pandas as pd

from bbTT.checkpoint.paths import (
    CHECKPOINT_SUFFIX,
    EXPORT_SUFFIX,
    CheckpointSource,
    checkpoint_seed,
    is_last_checkpoint,
    split_checkpoint_name,
)
from bbTT.cli import ParserBuilder
from bbTT.tools import pruning, render, storage
from bbTT.tools.checkpoint_info import flatten, load_checkpoint, stringify_keys

KIND = "model"
MISSING = "-"  # shown where a member has no best or no last checkpoint

# column titles carry their "unit" in square brackets, like an axis label: the cells read as fold(seeds),
# e.g. "0(1,2) 1(1,2)" are the folds 0 and 1 with the seeds 1 and 2 each, see members_of
CHECKPOINTS_COLUMN = "checkpoints [fold(seeds)]"
EXPORTS_COLUMN = "exports [fold(seeds)]"


def model_files(models_dir: pathlib.Path) -> dict[str, list[pathlib.Path]]:
    """
    Args:
        models_dir (pathlib.Path): ``$MODELS_DIR``.

    Returns:
        dict[str, list[pathlib.Path]]: Training name -> its checkpoint and export files, sorted by name.
    """
    files: dict[str, list[pathlib.Path]] = {}
    for path in sorted(models_dir.iterdir()):
        if path.suffix not in (CHECKPOINT_SUFFIX, EXPORT_SUFFIX) or not path.is_file():
            continue
        # checkpoints and exports share the naming scheme <name>_fold<k>_seed<s>
        name, _, _ = split_checkpoint_name(path)
        files.setdefault(name, []).append(path)
    return files


def members_of(paths: list[pathlib.Path], suffix: str) -> str:
    """
    Args:
        paths (list[pathlib.Path]): Files of one training.
        suffix (str): ``.pt`` for checkpoints, ``.pt2`` for exports.

    Returns:
        str: Folds that have a file with this suffix, each with its seeds in brackets: ``0(100,101) 1(100)``.
        The export of an ensemble is listed after the seeds as ``ens`` plus its members: ``0(100,101,ens100-101)``.
        A fold without brackets is a file written before the seed was part of the name. ``-`` for none.
        What comes from a "last" checkpoint has an ``L`` behind it: ``0(100,100L)`` is seed 100 with its best
        and its last file.
    """
    seeds_by_fold: dict[int, list[tuple[int, bool]]] = {}
    ensembles_by_fold: dict[int, list[tuple[tuple[int, ...], bool]]] = {}
    for path in paths:
        _, fold, seed = split_checkpoint_name(path)
        if path.suffix != suffix or fold is None:
            continue
        seeds = seeds_by_fold.setdefault(fold, [])
        ensembles = ensembles_by_fold.setdefault(fold, [])
        # sorted as pair (seed, is last): the best file of a seed comes first, its last file right behind it
        if isinstance(seed, tuple):
            ensembles.append((seed, is_last_checkpoint(path)))
        elif seed is not None:
            seeds.append((seed, is_last_checkpoint(path)))
    labels = []
    for fold, seeds in sorted(seeds_by_fold.items()):
        entries = [f"{seed}{'L' if last else ''}" for seed, last in sorted(seeds)]
        entries += [
            "ens" + "-".join(map(str, ensemble_seeds)) + ("L" if last else "")
            for ensemble_seeds, last in sorted(ensembles_by_fold[fold])
        ]
        labels.append(f"{fold}({','.join(entries)})" if entries else str(fold))
    return " ".join(labels) or "-"


def describe(paths: list[pathlib.Path]) -> dict[str, object]:
    """
    Args:
        paths (list[pathlib.Path]): Files of one training.

    Returns:
        dict[str, object]: ``CHECKPOINTS_COLUMN`` and ``EXPORTS_COLUMN`` (folds with their seeds), ``age_days``, ``bytes``, ``size``, ``modified``
        (of the newest file).
    """
    size = sum(path.stat().st_size for path in paths)
    newest = max(paths, key=lambda path: path.stat().st_mtime)
    return {
        CHECKPOINTS_COLUMN: members_of(paths, ".pt"),
        EXPORTS_COLUMN: members_of(paths, ".pt2"),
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
        pd.DataFrame: Index training name; columns ``CHECKPOINTS_COLUMN``, ``EXPORTS_COLUMN``, ``size``, ``modified``; newest first.
    """
    rows = {name: describe(paths) for name, paths in model_files(models_dir).items()}
    columns = [CHECKPOINTS_COLUMN, EXPORTS_COLUMN, "size", "modified"]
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
        pd.DataFrame: Index name; columns ``status``, ``CHECKPOINTS_COLUMN``, ``EXPORTS_COLUMN``, ``age_days``, ``bytes``, ``size``, ``modified``, ``note``.
    """
    rows = {}
    for name, paths in model_files(models_dir).items():
        info = describe(paths)
        state, note = pruning.status(name, info["age_days"], protected, names, older_than, listed_flag="--names")
        rows[name] = {"status": state, **info, "note": note}
    columns = ["status", CHECKPOINTS_COLUMN, EXPORTS_COLUMN, "age_days", "bytes", "size", "modified", "note"]
    return pruning.order(pd.DataFrame.from_dict(rows, orient="index", columns=columns).rename_axis("name"))


def results_table(models_dir: pathlib.Path, pattern: str) -> pd.DataFrame:
    """
    The outcome of a scan: every checkpoint of the trainings matching *pattern*, best first, next to the
    config fields in which the checkpoints differ (the scanned values), so the table explains the ranking.

    Args:
        models_dir (pathlib.Path): ``$MODELS_DIR``.
        pattern (str): Glob pattern on the training name, e.g. ``lrscan-*``; a bare name matches exactly.

    Returns:
        pd.DataFrame: Index (name, fold, seed); columns ``iteration``, ``best_loss``, ``last_iteration``,
        ``last_loss``, then one per differing config field. The first two come from the best checkpoint of a
        member, the next two from its last checkpoint; ``-`` where a member lacks the file.
    """
    rows: dict[tuple[str, int, int], dict[str, object]] = {}
    last_rows: dict[tuple[str, int, int], dict[str, object]] = {}
    configs: dict[tuple[str, int, int], dict[str, object]] = {}
    for name, paths in model_files(models_dir).items():
        if not fnmatch.fnmatchcase(name, pattern):
            continue
        for path in paths:
            if path.suffix != CHECKPOINT_SUFFIX:
                continue
            checkpoint = load_checkpoint(path)
            _, fold, _ = split_checkpoint_name(path)
            # the checkpoint knows its seed, also one written before the seed was part of the name
            seed = checkpoint_seed(checkpoint, CheckpointSource(path=path, name=name, requested_folds=None, requested_seeds=None))
            key = (name, checkpoint.get("fold", fold), seed)
            # best and last file of a member share one row and one config
            configs[key] = flatten(stringify_keys(checkpoint["full_config"]))
            if is_last_checkpoint(path):
                last_rows[key] = {"last_iteration": checkpoint["iteration"], "last_loss": checkpoint["loss"]}
                continue
            state = checkpoint.get("checkpoint_state_dict", {})
            rows[key] = {"iteration": checkpoint["iteration"], "best_loss": state.get("best_loss", checkpoint["loss"])}
    if not configs:
        return pd.DataFrame(
            columns=["iteration", "best_loss", "last_iteration", "last_loss"],
            index=pd.MultiIndex.from_tuples([], names=["name", "fold", "seed"]),
        )

    # one row per member, a member can lack one of its two files
    # ex. an old training has no last file, a resume that never beat the best loss of its origin has no best file
    for key in configs:
        best = rows.get(key, {"iteration": MISSING, "best_loss": float("nan")})
        last = last_rows.get(key, {"last_iteration": MISSING, "last_loss": float("nan")})
        rows[key] = {**best, **last}

    # a field belongs to the table when at least two checkpoints disagree on it
    fields = sorted({field for config in configs.values() for field in config})
    differing = [field for field in fields if len({str(config.get(field, "-")) for config in configs.values()}) > 1]
    for key, config in configs.items():
        rows[key].update({field: config.get(field, "-") for field in differing})
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index = pd.MultiIndex.from_tuples(list(rows), names=["name", "fold", "seed"])
    return frame.sort_values("best_loss")


def build_parser() -> argparse.ArgumentParser:
    """
    Returns:
        argparse.ArgumentParser: The tool's parser, also read by ``bbtt-help``.
    """
    return ParserBuilder(
        "models_mode", "names", "older_than", "delete", "yes", "protect", "unprotect", "protected",
        prog="bbtt-models",
        # the first line is what bbtt-help lists, keep it short
        description=(
            "List and prune the trainings in $MODELS_DIR, checkpoints and exports grouped by training name.\n\n"
            "Checkpoints are <name>_fold<k>_seed<s>.pt (best) and ..._last.pt (last validation, shown as <s>L), exports <name>_fold<k>_seed<s>.pt2.\n"
            "A quick overview (--ls), the prune view\n"
            "(--prune), or the results of a scan (--results PATTERN): best and last loss per member next to the config fields\n"
            "that differ. A training is a candidate only when named with --names or older than --older-than; protected\n"
            "ones never. Deletion removes all folds, seeds and exports of the name."
        ),
        epilog=(
            "examples:\n"
            "  bbtt-models --ls\n"
            "  bbtt-models --prune                                # statuses only, nothing is a candidate without a criterion\n"
            "  bbtt-models --prune --older-than 60\n"
            "  bbtt-models --prune --names lrscan-lr1e-3 lrscan-lr3e-3 --delete\n"
            "  bbtt-models --results 'lrscan-*'                   # loads the checkpoints (torch), best loss first\n"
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

    pruning.check_prune_flags(parser, args, listed=args.names, listed_flag="--names")

    files = model_files(models_dir)
    protected = pruning.protected_list(parser, args, KIND, exists=lambda key: key in files, index_name="name")
    if not (args.ls or args.prune or args.results):
        if not pruning.used_protected_list(args):
            parser.error("nothing to do: give --ls, --prune or --results, or --protect/--unprotect/--protected")
        return 0

    with pd.option_context("display.max_rows", None, "display.width", None, "display.max_colwidth", None):
        if args.ls:
            print(render.table(overview(models_dir), f"trainings in {models_dir}"))
            return 0
        if args.results:
            table = results_table(models_dir, args.results)
            # an iteration is a number, or MISSING where the member lacks the file
            format_iteration = lambda value: value if isinstance(value, str) else f"{value:_}"  # noqa: E731
            formatters = {
                "iteration": format_iteration,
                "best_loss": "{:.5f}".format,
                "last_iteration": format_iteration,
                "last_loss": "{:.5f}".format,
            }
            print(render.table(table, f"scan results of {args.results} in {models_dir}", formatters=formatters))
            return 0
        table = prune_table(models_dir, protected, args.names, args.older_than)
        print(render.table(table.drop(columns="bytes"), f"trainings in {models_dir}", highlight=pruning.HIGHLIGHT))
    pruning.check_listed(parser, table, listed=args.names, listed_flag="--names")
    return pruning.prune(table, "trainings", args.delete, args.yes, lambda name: files[name])
