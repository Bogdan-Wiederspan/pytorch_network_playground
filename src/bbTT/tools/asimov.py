from __future__ import annotations

import argparse
import os
import pathlib

import pandas as pd

from bbTT.cli import ParserBuilder
from bbTT.tools import render


def build_parser() -> argparse.ArgumentParser:
    """
    Returns:
        argparse.ArgumentParser: The tool's parser, also read by ``bbtt-help``.
    """
    return ParserBuilder(
        "scores", "asimov_mode", "binning", "num_bins", "min_background_fraction", "yield_scale",
        prog="bbtt-asimov",
        # the first line is what bbtt-help lists, keep it short
        description=(
            "Asimov significance of a score file of bbtt-evaluate, per bin and in total.\n\n"
            "The hh score of every event is counted in hard bins, no kernels. The yields are built like in the\n"
            "Asimov training: all events of the file give the shape, and every process type (hh, tt, dy) is scaled\n"
            "to its weight of the evaluation space. hh is the signal, the other types are summed to the background.\n"
            "The score file must be written with the head 'probabilities', this is the default of bbtt-evaluate."
        ),
        epilog=(
            "examples:\n"
            "  bbtt-asimov --scores <data hash>_my_first_run_fold0_seed100_test.pt --binning linear   # file in ${EVALUATION_DIR}\n"
            "  bbtt-asimov --scores /abs/dir/<data hash>_my_first_run_fold0_seed100_test.pt --binning logit --num-bins 10\n"
            "  bbtt-asimov --scores lr_scan/<data hash>_my_first_run_fold0_seed100_test.pt --binning logit --asimov-mode no_unc\n"
            "notes:\n"
            "  the file holds only one split, --yield-scale brings its yields up to all events. A test fold of\n"
            "  k_fold = 5 is one fifth of the events, so the default 5 fits. The same holds for a validation file\n"
            "  with train_ratio 0.75: 4/5 of the events times 0.25 is again one fifth.\n"
            "  the order of the nodes is taken from the DataConfig of the code, the score file does not store it."
        ),
    ).parser


def main(argv: list[str] | None = None) -> int:
    """
    Entry point of ``bbtt-asimov``; the significance itself is computed in ``bbTT.evaluation.asimov``.

    Args:
        argv (list[str] | None): Command line arguments without the program name.

    Returns:
        int: Exit code, 0 on success.
    """
    parser = build_parser()
    args = ParserBuilder.parse(parser, argv)

    # a relative path is a file in EVALUATION_DIR, this is where bbtt-evaluate writes the scores by default
    scores_path = args.scores if args.scores.is_absolute() else pathlib.Path(os.environ["EVALUATION_DIR"]) / args.scores
    if not scores_path.is_file():
        parser.error(f"score file does not exist: {scores_path}")

    # local imports: torch, only needed to run, the help stays fast
    import torch

    from bbTT.configs.binning_config import BinningConfig
    from bbTT.configs.io_config import DataConfig
    from bbTT.evaluation.asimov import asimov_from_scores

    # ---- bin edges ----
    # the edges are the ones of a binned model with the same binning settings, see BinningLayer
    # they are equally spaced in the transformed space and then brought back to the score
    # ex. logit with 10 bins: -13.8 to 13.8 in steps of 2.76, as score 0, 1.5e-05, ..., 0.5, ..., 0.99998, 1
    binning_config = BinningConfig(num_bins=args.num_bins, binning_choice=args.binning)
    binning_fn, binning_cfg = binning_config.binning_fn, binning_config.binning_cfg
    lower, upper = binning_fn.forward(torch.tensor(binning_config.bounds, dtype=torch.float32), **binning_cfg)
    edges = binning_fn.inverse(torch.linspace(lower, upper, args.num_bins + 1), **binning_cfg)
    # HINT: the first and the last edge must be exactly the bounds 0 and 1
    # the way through forward and inverse leaves a rounding error, ex. logit gives -1.4e-13 instead of 0
    # an edge that ends up just inside of the bounds would lose every event with a score of exactly 0.0 or 1.0
    # a CE network gives many events exactly such a score
    edges[0], edges[-1] = binning_config.bounds

    # ---- scores ----
    # bbtt-evaluate writes one file per member and split, so the file holds exactly one fold
    # the layout is {fold: {uid: {column: tensor}}}, a uid is ex. ("tt", 1100)
    ((fold, events),) = torch.load(scores_path, weights_only=True).items()

    # ---- significance ----
    # HINT: the score file does not know the order of the nodes, it is taken from the DataConfig of the code
    # a network that was trained with another target_map would silently get the score of a wrong node
    try:
        z_per_bin, z_total, signal_yield, background_yield = asimov_from_scores(
            events=events,
            edges=edges,
            target_map=DataConfig().target_map,
            asimov_mode=args.asimov_mode,
            min_background_fraction=args.min_background_fraction,
            yield_scale=args.yield_scale,
        )
    except ValueError as error:
        # a score file of the wrong head is an input problem, no traceback needed
        parser.error(str(error))

    # ---- one row per bin ----
    table = pd.DataFrame(
        {
            "score_low": edges[:-1].tolist(),
            "score_high": edges[1:].tolist(),
            "s": signal_yield.tolist(),
            "b": background_yield.tolist(),
            "Z": z_per_bin.tolist(),
        }
    ).rename_axis("bin")
    with pd.option_context("display.max_rows", None, "display.width", None):
        print(render.table(table, f"Asimov ({args.asimov_mode}) of {scores_path.name}, fold {fold}", float_format="{:.6g}".format))
    print(f"Z_total = {z_total.item():.6g}")
    return 0
