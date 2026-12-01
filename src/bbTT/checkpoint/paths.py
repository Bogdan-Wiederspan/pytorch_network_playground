from __future__ import annotations

import os
import pathlib

CHECKPOINT_SUFFIX = ".pt"


def models_dir() -> pathlib.Path:
    """
    Returns:
        pathlib.Path: Directory where checkpoints live, from the ``MODELS_DIR`` environment variable.
    """
    return pathlib.Path(os.environ["MODELS_DIR"])


def sanitize_name(name: str) -> str:
    """
    Make a training name safe as part of a file name: every "." becomes "p" (``weight_decay0.1`` ->
    ``weight_decay0p1``). pathlib reads everything after the last dot as the file suffix, so a dot in the
    name let ``<name>_fold<k>`` lose its tail and several trainings wrote to the same file.

    Call it once where a name is created (``train.train``, the scan), everything after that only sees
    names without a dot.

    Args:
        name (str): Training name as given by the user or built by a scan.

    Returns:
        str: The name without dots; unchanged if it had none.
    """
    return name.replace(".", "p")


def checkpoint_path(name: str, fold: int | str) -> pathlib.Path:
    """
    The one place that defines where a checkpoint of a training is stored.
    Multiple places in the codebase consume a checkpoint path. This function centralizes the logic of how to construct a checkpoint path.

    Args:
        name (str): Name of the training, the command line --save_model_name.
        fold (int | str): Fold the checkpoint belongs to.

    Returns:
        pathlib.Path: ``<MODELS_DIR>/<name>_fold<fold>.pt``
    """
    # built as text, not with with_suffix(): that would replace everything after a dot in the name.
    # Names are sanitized where they are created, this is the safety net for a name that slipped through.
    return models_dir() / f"{name}_fold{fold}{CHECKPOINT_SUFFIX}"
