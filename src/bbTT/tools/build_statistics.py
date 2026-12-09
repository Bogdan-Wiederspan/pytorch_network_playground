from __future__ import annotations

import argparse
import os
import pathlib

import pandas as pd

from bbTT.cli import ParserBuilder
from bbTT.tools import features, render


def build_parser() -> argparse.ArgumentParser:
    """
    Returns:
        argparse.ArgumentParser: The tool's parser, also read by ``bbtt-help``.
    """
    return ParserBuilder(
        "fold_selection", "override",
        prog="bbtt-build-statistics",
        # the first line is what bbtt-help lists, keep it short
        description=(
            "Compute the standardization statistics of the current config without starting a training.\n\n"
            "The statistics are per fold: they describe the training split of that fold, over the eras of the\n"
            "DataConfig. The file is $CACHE_DIR/<hash>/training_statistics_<fingerprint>.json, exactly the one a\n"
            "training of this config would write, so the training finds it and skips the computation. A fold whose\n"
            "file exists is loaded, not computed again (the fold data is still read, the fingerprint needs the\n"
            "sampler). An era cache that is missing is built on the way, like bbtt-train does it (prefer\n"
            "bbtt-build-cache for that, it builds the eras one by one)."
        ),
        epilog=(
            "examples:\n"
            "  bbtt-build-statistics --fold 0\n"
            "  bbtt-build-statistics --all                                     # fold 0 to k_fold-1\n"
            "  bbtt-build-statistics --all -o model_building_config.standardization.statistic=quantile\n"
            "  bbtt-features --statistics                                      # what is there afterwards\n"
            "notes:\n"
            "  the fingerprint contains the eras, the features, the split (k_fold, split_seed, train_ratio) and\n"
            "  the chosen statistic, so give the same -o overrides as the training that should use the file.\n"
            "  overrides of the optimizer, scheduler or model do not change the statistics."
        ),
    ).parser


def main(argv: list[str] | None = None) -> int:
    """
    Entry point of ``bbtt-build-statistics``.

    Args:
        argv (list[str] | None): Command line arguments without the program name.

    Returns:
        int: Exit code, 0 on success.
    """
    parser = build_parser()
    args = ParserBuilder.parse(parser, argv)

    # local imports: torch, only needed to run, the help stays fast
    from bbTT.checkpoint.resume import apply_overrides, parse_override
    from bbTT.configs.full_config import FullConfig
    from bbTT.train.setup import prepare_fold_data

    # ---- the config of the training that should find the statistics ----
    # same order as in bbtt-train: code config first, the overrides are the last truth
    full_config = FullConfig()
    apply_overrides(full_config, [parse_override(spec) for spec in args.overrides])

    k_fold = full_config.training_config.k_fold
    folds = list(range(k_fold)) if args.all else list(args.fold)
    unknown_folds = sorted(fold for fold in folds if not 0 <= fold < k_fold)
    if unknown_folds:
        parser.error(f"fold(s) {unknown_folds} do not exist: training_config.k_fold is {k_fold}, folds are 0 to {k_fold - 1}")

    cache_dir = pathlib.Path(os.environ["CACHE_DIR"]) / full_config.dataset_config.content_hash()
    print(f"statistics of cache {cache_dir}, eras {' '.join(full_config.dataset_config.eras)}, k_fold {k_fold}")

    # ---- one fold after another ----
    # prepare_fold_data loads the fold, splits it and builds the training sampler, the FeatureStatisticCache
    # at its end loads the file when it exists and computes and writes it otherwise.
    # The sampler is needed, the fingerprint holds the relative weights of the processes.
    # The seed only orders the batches and is not part of the fingerprint, so any value gives the same file.
    before = set(features.statistics_files(cache_dir)) if cache_dir.exists() else set()
    written = []
    for fold in folds:
        fold_data = prepare_fold_data(full_config, current_fold=fold, current_seed=0, rebuild_cache=False, save_cache=True)
        path = fold_data.feature_statistic_cache.path
        # HINT: the fold data holds the whole fold in RAM, release it before the next fold is loaded
        del fold_data
        written.append(path)
        print(f"fold {fold}: {path.name} ({'already present' if path in before else 'computed'})")

    # ---- what the files say ----
    with pd.option_context("display.max_rows", None, "display.width", None, "display.max_colwidth", None):
        print(render.table(features.overview(written), f"statistics files of this run in {cache_dir}"))
    return 0
