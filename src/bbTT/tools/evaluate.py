from __future__ import annotations

import argparse

from bbTT.cli import ParserBuilder


def build_parser() -> argparse.ArgumentParser:
    """
    Returns:
        argparse.ArgumentParser: The tool's parser; ``bbTT.evaluation.evaluate.main`` parses with it.
    """
    return ParserBuilder(
        "load_checkpoint", "add_activation", "head", "save_dst", "evaluate_on", "batch_size", "num_threads", "data_source",
        prog="bbtt-evaluate",
        description=(
            "Run a trained checkpoint over its test, training or validation data and save the scores for the plots.\n\n"
            "The data is the cache of the checkpoint. With --data_src it is a foreign data set, --translator says how it is read."
        ),
        epilog=(
            "every member (fold and seed) is evaluated by its own checkpoint; the scores are saved as\n"
            "<save_dst>/<data hash>_<name>_fold<k>_seed<s>_<split>.pt, one file per member and split\n"
            "examples:\n"
            "  bbtt-evaluate -c_src my_first_run --fold 0,1,2 --seed 100 -bs 4096              # training name, into ${EVALUATION_DIR}\n"
            "  bbtt-evaluate -c_src my_first_run_fold0_seed100.pt -bs 4096 -s_dst lr_scan      # one file, into ${EVALUATION_DIR}/lr_scan\n"
            "  bbtt-evaluate -c_src my_first_run --fold 0 --seed 100 --last_checkpoint -bs 4096  # the last validation instead of the best\n"
            "  bbtt-evaluate -c_src /abs/dir/my_first_run_fold0_seed100.pt -bs 4096 -s_dst /abs/dir -e test,validation\n"
            "a foreign data set is named by the user, the scores are saved as <data name>_<name>_fold<k>_seed<s>_<split>.pt\n"
            "  bbtt-evaluate -c_src my_first_run --fold 0 --seed 100 -bs 4096 --data_src other_set --data_name other     # ${CACHE_DIR}/other_set, layout and names of the own cache\n"
            "  bbtt-evaluate -c_src my_first_run --fold 0 --seed 100 -bs 4096 --translator my_set --data_src /abs/set --data_name my_set  # read by data_handling/loading/<file of my_set>.py"
        ),
    ).parser


def main(argv: list[str] | None = None) -> int:
    """
    Entry point of ``bbtt-evaluate``; the evaluation logic stays in ``bbTT.evaluation.evaluate``.

    Args:
        argv (list[str] | None): Command line arguments without the program name.

    Returns:
        int: Exit code, 0 on success.
    """
    # parse first: the help and argument errors must not wait for the torch import
    parser = build_parser()
    args = ParserBuilder.parse(parser, argv)
    if args.path is None:
        parser.error("--checkpoint_src/-c_src is required")
    # the data hash in the file name stands for the own cache of the checkpoint, read as it is
    # another translator or another source changes what the network sees, so the user has to name it
    if (args.translator != "identity" or args.data_src is not None) and args.data_name is None:
        parser.error("--data_name is required with --translator or --data_src: it replaces the data hash in the name of the score files")
    # the name is a part of the file name, with a "/" the scores could not be saved after the whole evaluation
    if args.data_name is not None and "/" in args.data_name:
        parser.error(f"--data_name '{args.data_name}' must not contain '/', it is a part of the file name; the directory is --save_dst")

    from bbTT.checkpoint.paths import CheckpointNotFoundError
    from bbTT.data_handling.loading.loader import TRANSLATOR_REGISTRY, load_translators  # local import: torch
    from bbTT.evaluation.evaluate import run  # local import: torch, only needed to run

    # the translators register themselves when their files are imported
    load_translators()
    if args.translator not in TRANSLATOR_REGISTRY:
        parser.error(f"unknown --translator '{args.translator}', registered: {', '.join(sorted(TRANSLATOR_REGISTRY))}")

    try:
        return run(args)
    except CheckpointNotFoundError as error:
        parser.error(str(error))
