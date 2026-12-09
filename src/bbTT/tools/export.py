from __future__ import annotations

import argparse
import importlib.metadata
import os
import pathlib
import sys
from typing import NoReturn

from bbTT.cli import ParserBuilder

REEXEC_MARKER = "BBTT_EXPORT_REEXEC"  # set for the export interpreter, so it aborts instead of switching again


def exec_under_export_python(argv: list[str]) -> NoReturn:
    """
    Replace this process by ``python -m bbTT.tools.export argv`` under ``EXPORT_PYTHON``.

    Args:
        argv (list[str]): Export arguments without the program name.
    """
    # ---- Switch Python interpreter to the export virtualenv ----
    # find the correct python interpreter for the export virtualenv
    # the symlink is not resolved, otherwise the export interpreter would be the base python of the virtualenv, not the virtualenv itself
    python = os.environ.get("EXPORT_PYTHON", "")
    if not pathlib.Path(python).is_file():
        sys.exit(
            f"bbtt-export: error: EXPORT_PYTHON '{python}' does not exist. Set it in config.sh "
            "(see config.sh.template) and create the virtualenv with 'bash install_env.sh python3 export'."
        )

    # manage enviroment variables for the export interpreter
    env = dict(os.environ)
    env[REEXEC_MARKER] = "1" # set to something else to prevent infinite re-execution if the export interpreter has the wrong torch as well

    # bbTT is the local repo installed via -e
    # so that bbTT. related import still work we put it on PATH
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [f"{env['DNN_ROOT']}/src", env.get("PYTHONPATH")]))

    # setup.sh puts the CUDA libraries of the active virtualenv (sys.prefix) on LD_LIBRARY_PATH
    # a new process would inherit them, but export interpreter may have different CUDA libs
    # ex. torch 2.8.0 has different cuda than 2.5.1
    library_dirs = env.get("LD_LIBRARY_PATH", "").split(os.pathsep)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(path for path in library_dirs if not path.startswith(sys.prefix + os.sep))
    env.pop("VIRTUAL_ENV", None)  # names the active virtualenv, not the one the export runs in


    # ---- Restart the tool under the export virtualenv ----
    print(f"bbtt-export: running under {python}", flush=True)  # flush: execve drops buffered output
    os.execve(python, [python, "-m", "bbTT.tools.export", *argv], env)


def ensure_export_torch(argv: list[str]) -> None:
    """
    Return only if this interpreter has the torch release of ``EXPORT_TORCH_VERSION``. Otherwise the export
    is restarted under ``EXPORT_PYTHON``, and aborted if the release is wrong there as well.

    Args:
        argv (list[str]): Export arguments without the program name, handed to the export interpreter.
    """
    # no default on purpose: an export with an unchecked torch is what this check prevents
    expected = os.environ.get("EXPORT_TORCH_VERSION", "")
    if not expected:
        sys.exit("bbtt-export: error: EXPORT_TORCH_VERSION is not set in config.sh (see config.sh.template).")

    # comparison of torch versions, with out import torch, by read from the package metadata
    try:
        installed = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        installed = "none"

    # the release decides if a .pt2 can be loaded, the build suffix (+cpu, +cu128) only names the backend
    if installed.split("+")[0] == expected.split("+")[0]:
        return

    # second miss: this already is the export interpreter. Abort, never export with another torch
    if os.environ.get(REEXEC_MARKER):
        sys.exit(
            f"bbtt-export: error: {sys.executable} has torch {installed}, EXPORT_TORCH_VERSION asks for "
            f"{expected}. Nothing was exported. Rebuild the export virtualenv or correct config.sh."
        )
    exec_under_export_python(argv)


def build_parser() -> argparse.ArgumentParser:
    """
    Returns:
        argparse.ArgumentParser: The tool's parser; ``bbTT.evaluation.export.pt2.main`` parses with it.
    """
    return ParserBuilder(
        "load_checkpoint", "ensemble", "head", "add_activation",
        prog="bbtt-export",
        description=(
            "Export a trained checkpoint to torch-export (.pt2) with a dynamic batch dimension, one file per fold and seed.\n\n"
            "The export needs the torch release EXPORT_TORCH_VERSION (config.sh). With another torch in the active environment it runs under EXPORT_PYTHON."
        ),
        epilog=(
            "the export is named like its checkpoint: ${MODELS_DIR}/<name>_fold<k>_seed<s>.pt2\n"
            "examples:\n"
            "  bbtt-export -c_src my_first_run --fold 0,1 --seed 100     # training name, one export per fold and seed\n"
            "  bbtt-export -c_src my_first_run_fold0_seed100.pt          # one checkpoint file\n"
            "  bbtt-export -c_src my_first_run --fold 0 --seed 100 --last_checkpoint   # the last validation: ..._seed100_last.pt2\n"
            "with --ensemble one export per fold, the mean of the 'probabilities' over the seeds:\n"
            "${MODELS_DIR}/<name>_fold<k>_seeds<a>-<b>-....pt2\n"
            "  bbtt-export -c_src my_first_run --fold 0,1 --seed 0,1,2 --ensemble   # ..._fold0_seeds0-1-2.pt2, ..._fold1_seeds0-1-2.pt2"
        ),
    ).parser


def main(argv: list[str] | None = None) -> int:
    """
    Entry point of ``bbtt-export``; the export logic stays in ``bbTT.evaluation.export.pt2``.

    Args:
        argv (list[str] | None): Command line arguments without the program name.

    Returns:
        int: Exit code, 0 on success.
    """
    if argv is None:
        argv = sys.argv[1:]

    # parse first, with out heavy imports like torch
    parser = build_parser()
    args = ParserBuilder.parse(parser, argv)
    if args.path is None:
        parser.error("--checkpoint_src/-c_src is required")
    # the members of an ensemble are named explicitly, a single checkpoint file is no ensemble
    is_checkpoint_file = args.path.name.endswith(".pt")
    if args.ensemble and (is_checkpoint_file or args.seed is None or len(set(args.seed)) < 2):
        parser.error("--ensemble needs a training name and at least two different seeds in --seed")

    # returns only in an interpreter with the right torch, otherwise the export interpreter takes over
    ensure_export_torch(argv)

    # now export torch etc. to enable speedy cli runs
    from bbTT.checkpoint.paths import CheckpointNotFoundError
    from bbTT.evaluation.export.pt2 import run  # local import: torch, only needed to run

    try:
        return run(args)
    except CheckpointNotFoundError as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
