from __future__ import annotations

import argparse

from bbTT.cli import ParserBuilder


def build_parser() -> argparse.ArgumentParser:
    """
    Returns:
        argparse.ArgumentParser: The tool's parser; ``bbTT.evaluation.evaluate.main`` parses with it.
    """
    return ParserBuilder(
        "load_checkpoint", "add_activation", "head", "save_dst", "evaluate_on", "batch_size", "num_threads",
        prog="bbtt-evaluate",
        description="Run a trained checkpoint over its test, training or validation data and save the scores for the plots.",
        epilog=(
            "the scores are saved as <save_dst>/<data hash>_<checkpoint name>_<split>.pt, one file per split\n"
            "examples:\n"
            '  bbtt-evaluate -c_src "${MODELS_DIR}/my_first_run_fold0.pt" --fold 0 -bs 4096                     # into ${EVALUATION_DIR}\n'
            '  bbtt-evaluate -c_src "${MODELS_DIR}/my_first_run_fold0.pt" --fold 0 -bs 4096 -s_dst lr_scan      # into ${EVALUATION_DIR}/lr_scan\n'
            '  bbtt-evaluate -c_src "${MODELS_DIR}/my_first_run_fold0.pt" --fold 0 -bs 4096 -s_dst /abs/dir -e test,validation'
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
    args = ParserBuilder.parse(build_parser(), argv)

    from bbTT.evaluation.evaluate import run  # local import: torch, only needed to run

    return run(args)
