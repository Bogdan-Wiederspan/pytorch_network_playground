from __future__ import annotations

import argparse
import dataclasses
import os
import pathlib

import pandas as pd

from bbTT.cli import ParserBuilder
from bbTT.tools import render, storage


def build_parser() -> argparse.ArgumentParser:
    """
    Returns:
        argparse.ArgumentParser: The tool's parser, also read by ``bbtt-help``.
    """
    return ParserBuilder(
        "build_selection", "rebuild_cache", "dry_run",
        prog="bbtt-build-cache",
        # the first line is what bbtt-help lists, keep it short
        description=(
            "Build the data cache of the current DataConfig without starting a training.\n\n"
            "Every era is built on its own, as one file per fold with k_fold of the TrainingConfig. An era that is\n"
            "already cached is skipped, an era that misses columns only gets these columns added, an era without\n"
            "input files is shown and skipped. A table shows what is done before anything is read."
        ),
        epilog=(
            "examples:\n"
            "  bbtt-build-cache --current                # the eras of the DataConfig\n"
            "  bbtt-build-cache --eras 23pre 23post\n"
            "  bbtt-build-cache --all --dry-run          # only the table\n"
            "  bbtt-build-cache --eras 24 -rc            # build 24 from scratch\n"
            "notes:\n"
            "  -rc deletes the fold files of the era first, columns of features that are not in the current\n"
            "  DataConfig are gone afterwards.\n"
            "  the statistics of the standardization are not built here, they belong to a fold of a training."
        ),
    ).parser


def era_table(config, eras: tuple[str, ...], k_fold: int, rebuild_cache: bool) -> pd.DataFrame:
    """
    State of the cache of every era and what a build would do with it.

    Args:
        config (DataConfig): The current DataConfig, its eras are replaced by one era at a time.
        eras (tuple[str, ...]): Eras to look at.
        k_fold (int): Number of folds the cache is stored in.
        rebuild_cache (bool): Whether existing fold files are built from scratch.

    Returns:
        pd.DataFrame: Index era; columns ``data`` (input files), ``cache`` (not built, misses n columns,
            complete), ``action`` (build, add columns, rebuild, skip) and ``size`` of the fold files.
    """
    from bbTT.data_handling.cache import DataCacher  # local import: torch
    from bbTT.data_handling.io.tensor_conversion import BASE_COLUMNS

    cache_dir = pathlib.Path(os.environ["CACHE_DIR"]) / config.content_hash()
    rows = {}
    for era in eras:
        # one era at a time: eras with different feature lists can not share a config, ex. 24 and 23pre
        era_config = dataclasses.replace(config, eras=(era,))

        # ---- input files ----
        era_dir = pathlib.Path(os.environ["INPUT_DATA_DIR"]) / era
        num_files = sum(1 for pattern in config.dataset_pattern for _ in era_dir.glob(f"{pattern}/*.{config.file_type}"))

        # ---- state of the cache ----
        # HINT: DataCacher creates the cache directory, so it is only used when the directory already exists
        # otherwise a dry run would leave an empty directory behind
        fold_files = [cache_dir / era / f"k{k_fold}_fold{fold}.pt" for fold in range(k_fold)]
        fold_files = [path for path in fold_files if path.exists()]
        state = "not built"
        if fold_files:
            columns = (*era_config.continuous_features, *era_config.categorical_features, *BASE_COLUMNS)
            missing = set().union(*DataCacher(era_config).missing_columns(era, k_fold, columns).values())
            state = f"misses {len(missing)} columns" if missing else "complete"

        # ---- what a build does ----
        if num_files == 0:
            action = "skip"
        elif rebuild_cache and fold_files:
            action = "rebuild"
        else:
            action = {"not built": "build", "complete": "skip"}.get(state, "add columns")

        rows[era] = {
            "data": f"{num_files} files" if num_files else "no data",
            "cache": state,
            "action": action,
            "size": storage.human_size(sum(path.stat().st_size for path in fold_files)) if fold_files else "-",
        }
    frame = pd.DataFrame.from_dict(rows, orient="index", columns=["data", "cache", "action", "size"])
    frame.index.name = "era"
    return frame


def main(argv: list[str] | None = None) -> int:
    """
    Entry point of ``bbtt-build-cache``.

    Args:
        argv (list[str] | None): Command line arguments without the program name.

    Returns:
        int: Exit code, 0 on success, 1 when an era named with --eras has no input files.
    """
    args = ParserBuilder.parse(build_parser(), argv)

    from bbTT.configs.io_config import DataConfig  # local import: keeps the bare call (help) fast
    from bbTT.configs.training_config import TrainingConfig
    from bbTT.data_handling.eras import ERAS

    config = DataConfig()
    k_fold = TrainingConfig().k_fold
    eras = tuple(args.eras) if args.eras else tuple(ERAS) if args.all else tuple(config.eras)
    title = f"cache {config.content_hash()} in {os.environ['CACHE_DIR']}, k_fold {k_fold}"

    table = era_table(config, eras, k_fold, args.rebuild_cache)
    with pd.option_context("display.max_rows", None, "display.width", None, "display.max_colwidth", None):
        print(render.table(table, title))
    # an era the user asked for by name must exist, with --all and --current a missing era is just skipped
    without_data = [era for era in eras if table.loc[era, "data"] == "no data"] if args.eras else []
    if without_data:
        print(render.note(f"no input files for {' '.join(without_data)} in {os.environ['INPUT_DATA_DIR']}", color="red"))

    # ---- build ----
    from bbTT.data_handling.cache import DataCacher  # local import: torch
    from bbTT.data_handling.io.era_pipeline import create_era_caches

    to_build = [] if args.dry_run else [era for era in eras if table.loc[era, "action"] != "skip"]
    for era in to_build:
        era_config = dataclasses.replace(config, eras=(era,))
        create_era_caches(
            config=era_config,
            cache=DataCacher(era_config),
            k_fold=k_fold,
            rebuild_cache=args.rebuild_cache,
            save_cache=True,
        )

    if to_build:
        with pd.option_context("display.max_rows", None, "display.width", None, "display.max_colwidth", None):
            print(render.table(era_table(config, eras, k_fold, rebuild_cache=False), f"after the build: {title}"))
    return 1 if without_data else 0
