"""
The one place that knows how checkpoints are named and found: ``<name>_fold<k>_seed<s>.pt`` in ``MODELS_DIR``.
A training name stands for many checkpoints, one per member: the pair of fold and seed it was trained with.
Every member has up to two checkpoints: the best one, and ``<name>_fold<k>_seed<s>_last.pt`` from its last validation.
Building a file name, splitting it again and turning a command line value (``-c_src``, ``--resume``) into
checkpoint files all happen here, so every tool reads a value the same way. Free of torch on purpose.
"""
from __future__ import annotations

import dataclasses
import os
import pathlib
import re
from collections.abc import Sequence
from typing import Any

from bbTT.monitoring.logger.logger import get_logger

logger_inst = get_logger(__name__)

CHECKPOINT_SUFFIX = ".pt"
EXPORT_SUFFIX = ".pt2"
DEFAULT_FOLDS: tuple[int, ...] = (0,)  # folds of a training name when --fold is not given

# "<name>_fold<k>_seed<s>": the part of a checkpoint or export file name in front of the suffix.
# The seed is optional only for reading: checkpoints written before the seed was part of the name have none.
# "<name>_fold<k>_seeds<a>-<b>-...": the export of an ensemble, the mean over these seeds of one fold.
# "..._last": the checkpoint of the last validation instead of the best one, and everything derived from it.
LAST_MARKER = "_last"
_MEMBER_PATTERN = re.compile(
    r"^(?P<name>.+)_fold(?P<fold>\d+)(?:_seed(?P<seed>\d+)|_seeds(?P<ensemble_seeds>\d+(?:-\d+)*))?(?P<last>_last)?$"
)
ENSEMBLE_SEED_SEPARATOR = "-"
# how many trainings the "not found" message lists before it points to bbtt-models
_MAX_LISTED_TRAININGS = 30


class CheckpointNotFoundError(FileNotFoundError):
    """A command line value names a checkpoint that does not exist; the tools report it as an argument error."""


@dataclasses.dataclass(frozen=True)
class CheckpointSource:
    """
    One checkpoint file a tool works on, as resolved from the command line.

    Args:
        path (pathlib.Path): The checkpoint file, it exists.
        name (str): Training name without ``_fold<k>_seed<s>``, used to name what is derived from the checkpoint.
        requested_folds (tuple[int, ...] | None): Folds asked for on the command line. For a training name
            this is the one fold of the file. For a checkpoint file it is the --fold value, None if not given;
            the fold of a file is decided by the checkpoint itself, see :func:`checkpoint_fold`.
        requested_seeds (tuple[int, ...] | None): Seeds asked for on the command line, with the same rules
            as *requested_folds*, see :func:`checkpoint_seed`.
        last (bool): Whether the file is the "last" checkpoint (``..._last.pt``) and not the best one.
            What is derived from it carries the same marker, so it never overwrites the files of the best one.
    """

    path: pathlib.Path
    name: str
    requested_folds: tuple[int, ...] | None
    requested_seeds: tuple[int, ...] | None
    last: bool = False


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
    name let ``<name>_fold<k>_seed<s>`` lose its tail and several trainings wrote to the same file.

    Call it once where a name is created (``train.train``, the scan), everything after that only sees
    names without a dot.

    Args:
        name (str): Training name as given by the user or built by a scan.

    Returns:
        str: The name without dots; unchanged if it had none.
    """
    return name.replace(".", "p")


def member_name(name: str, fold: int | str, seed: int | str, last: bool = False) -> str:
    """
    The name of one member of a training. Everything that belongs to a member (checkpoint, export, scores)
    carries it, so the files of a member are found by one pattern.

    Args:
        name (str): Name of the training.
        fold (int | str): Fold of the member.
        seed (int | str): Seed of the member.
        last (bool, optional): The state of the last validation instead of the best one. Defaults to False.

    Returns:
        str: ``<name>_fold<fold>_seed<seed>``, with *last* ``<name>_fold<fold>_seed<seed>_last``
    """
    return f"{name}_fold{fold}_seed{seed}{LAST_MARKER if last else ''}"


def checkpoint_file_name(name: str, fold: int | str, seed: int | str, last: bool = False) -> str:
    """
    Args:
        name (str): Name of the training.
        fold (int | str): Fold the checkpoint belongs to.
        seed (int | str): Seed the checkpoint was trained with.
        last (bool, optional): The checkpoint of the last validation instead of the best one. Defaults to False.

    Returns:
        str: ``<name>_fold<fold>_seed<seed>.pt``, with *last* ``<name>_fold<fold>_seed<seed>_last.pt``
    """
    # built as text, not with with_suffix(): that would replace everything after a dot in the name.
    # Names are sanitized where they are created, this is the safety net for a name that slipped through.
    return f"{member_name(name, fold, seed, last)}{CHECKPOINT_SUFFIX}"


def export_file_name(name: str, fold: int | str, seed: int | str, last: bool = False) -> str:
    """
    Args:
        name (str): Name of the training.
        fold (int | str): Fold the exported model belongs to.
        seed (int | str): Seed the exported model was trained with.
        last (bool, optional): Exported from the "last" checkpoint instead of the best one. Defaults to False.

    Returns:
        str: ``<name>_fold<fold>_seed<seed>.pt2``, the same scheme as the checkpoint it was exported from.
    """
    return f"{member_name(name, fold, seed, last)}{EXPORT_SUFFIX}"


def ensemble_export_file_name(name: str, fold: int | str, seeds: Sequence[int], last: bool = False) -> str:
    """
    Args:
        name (str): Name of the training.
        fold (int | str): Fold the members of the ensemble belong to.
        seeds (Sequence[int]): Seeds of the members. Their order does not matter, the mean is the same.
        last (bool, optional): The members are "last" checkpoints instead of the best ones. Defaults to False.

    Returns:
        str: ``<name>_fold<fold>_seeds<a>-<b>-....pt2`` with the seeds in ascending order, so one set of
        members always gives the same file name and the name says exactly which members are inside.
        With *last* the name ends in ``_last.pt2``.
    """
    seed_list = ENSEMBLE_SEED_SEPARATOR.join(str(seed) for seed in sorted(seeds))
    return f"{name}_fold{fold}_seeds{seed_list}{LAST_MARKER if last else ''}{EXPORT_SUFFIX}"


def checkpoint_path(name: str, fold: int | str, seed: int | str, last: bool = False) -> pathlib.Path:
    """
    The one place that defines where a checkpoint of a training is stored.
    Multiple places in the codebase consume a checkpoint path. This function centralizes the logic of how to construct a checkpoint path.

    Args:
        name (str): Name of the training, the command line --save_model_name.
        fold (int | str): Fold the checkpoint belongs to.
        seed (int | str): Seed the checkpoint was trained with.
        last (bool, optional): The checkpoint of the last validation instead of the best one. Defaults to False.

    Returns:
        pathlib.Path: ``<MODELS_DIR>/<name>_fold<fold>_seed<seed>.pt``, with *last* ``..._seed<seed>_last.pt``
    """
    return models_dir() / checkpoint_file_name(name, fold, seed, last)


def split_checkpoint_name(path: pathlib.Path) -> tuple[str, int | None, int | tuple[int, ...] | None]:
    """
    The reverse of :func:`checkpoint_file_name`, :func:`export_file_name` and :func:`ensemble_export_file_name`.
    The best and the "last" file of a member give the same result, see :func:`is_last_checkpoint` to tell them apart.

    Args:
        path (pathlib.Path): Checkpoint (``.pt``) or export (``.pt2``) file.

    Returns:
        tuple[str, int | None, int | tuple[int, ...] | None]: Training name, fold and seed. The seed is a tuple
        of seeds for the export of an ensemble, and None for a file written before the seed was part of the name
        (``<name>_fold<k>``). A file that follows no scheme gives its file name without the suffix, None and None.
    """
    stem = path.name
    # exactly the known suffix is removed, not "everything after the last dot" as path.stem would do
    for suffix in (EXPORT_SUFFIX, CHECKPOINT_SUFFIX):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    match = _MEMBER_PATTERN.match(stem)
    if match is None:
        return stem, None, None
    if match["ensemble_seeds"] is not None:
        ensemble_seeds = tuple(int(seed) for seed in match["ensemble_seeds"].split(ENSEMBLE_SEED_SEPARATOR))
        return match["name"], int(match["fold"]), ensemble_seeds
    seed = match["seed"]
    return match["name"], int(match["fold"]), None if seed is None else int(seed)


def is_last_checkpoint(path: pathlib.Path) -> bool:
    """
    Args:
        path (pathlib.Path): Checkpoint (``.pt``) or export (``.pt2``) file.

    Returns:
        bool: True for the "last" file of a member (``<name>_fold<k>_seed<s>_last``) and what was exported from it.
    """
    # the marker only counts at the end of a name of the scheme, a training called "my_last_fold0_seed1" is no last file
    _, fold, _ = split_checkpoint_name(path)
    return fold is not None and path.name.endswith((LAST_MARKER + CHECKPOINT_SUFFIX, LAST_MARKER + EXPORT_SUFFIX))


def available_trainings(directory: pathlib.Path) -> dict[str, dict[int, list[int | None]]]:
    """
    Args:
        directory (pathlib.Path): Directory with checkpoint files.

    Returns:
        dict[str, dict[int, list[int | None]]]: Training name -> fold -> seeds that have a checkpoint file,
        sorted by name, fold and seed. The seed None stands for a file without a seed in its name.
    """
    trainings: dict[str, dict[int, list[int | None]]] = {}
    if directory.is_dir():
        for path in sorted(directory.glob(f"*{CHECKPOINT_SUFFIX}")):
            name, fold, seed = split_checkpoint_name(path)
            # an ensemble exists only as export, a checkpoint always belongs to one seed
            if fold is None or isinstance(seed, tuple):
                continue
            # the best and the last file of a member are the same member, it is listed once
            seeds = trainings.setdefault(name, {}).setdefault(fold, [])
            if seed not in seeds:
                seeds.append(seed)
    return {
        name: {fold: sorted(seeds, key=lambda seed: (seed is not None, seed or 0)) for fold, seeds in sorted(folds.items())}
        for name, folds in trainings.items()
    }


def _format_members(folds: dict[int, list[int | None]]) -> str:
    """
    Args:
        folds (dict[int, list[int | None]]): Fold -> seeds of one training, see :func:`available_trainings`.

    Returns:
        str: E.g. ``fold 0: seeds 100 101, fold 1: no seed in the name``.
    """
    parts = []
    for fold, seeds in folds.items():
        named = " ".join(str(seed) for seed in seeds if seed is not None)
        # a file without a seed can only be given as file, so it is not offered as a --seed value
        parts.append(f"fold {fold}: seeds {named}" if named else f"fold {fold}: no seed in the name")
    return ", ".join(parts)


def _available_message(directory: pathlib.Path) -> list[str]:
    """
    Args:
        directory (pathlib.Path): Directory with checkpoint files.

    Returns:
        list[str]: Lines that list the trainings of *directory* with their folds and seeds, empty if there are none.
    """
    listed = [f"  {name}  ({_format_members(folds)})" for name, folds in available_trainings(directory).items()]
    if not listed:
        return []
    lines = ["available trainings:", *listed[:_MAX_LISTED_TRAININGS]]
    if len(listed) > _MAX_LISTED_TRAININGS:
        lines.append(f"  ... and {len(listed) - _MAX_LISTED_TRAININGS} more, see 'bbtt-models --ls'")
    return lines


def _not_found_message(given: str, missing: Sequence[pathlib.Path]) -> str:
    """
    Args:
        given (str): The command line value.
        missing (Sequence[pathlib.Path]): Files it was resolved to that do not exist, all in one directory.

    Returns:
        str: What was looked for, a hint for the common mix-up of name and file, and what exists instead.
    """
    directory = missing[0].parent
    lines = [f"no checkpoint for '{given}': missing {', '.join(path.name for path in missing)} in {directory}"]

    # a training name was given, but a file of exactly that name exists: the ".pt" was left out
    as_file = directory / f"{pathlib.Path(given).name}{CHECKPOINT_SUFFIX}"
    if not given.endswith(CHECKPOINT_SUFFIX) and as_file.is_file():
        name, fold, seed = split_checkpoint_name(as_file)
        # only a file of the full scheme can be named by training name, fold and seed
        by_name = f", or the training name '{name}' with --fold {fold} --seed {seed}" if seed is not None else ""
        lines.append(f"'{as_file.name}' exists: give the file with its '{CHECKPOINT_SUFFIX}' ending{by_name}")

    # the member was asked for by name, fold and seed, but its file was written before the seed was part of the name
    for path in missing:
        name, fold, _ = split_checkpoint_name(path)
        legacy_file = directory / f"{name}_fold{fold}{CHECKPOINT_SUFFIX}"
        if legacy_file.is_file():
            lines.append(f"'{legacy_file.name}' exists without a seed in its name: give it as file, it brings its own seed")

    # only the other checkpoint of the member exists
    # ex. a resume that never got below the best loss of its origin has a last file, but no best file
    for path in missing:
        name, fold, seed = split_checkpoint_name(path)
        if fold is None or seed is None:
            continue
        other_is_last = not is_last_checkpoint(path)
        other_file = directory / checkpoint_file_name(name, fold, seed, last=other_is_last)
        if other_file.is_file():
            hint = "add --last_checkpoint to load it" if other_is_last else "leave out --last_checkpoint to load it"
            lines.append(f"'{other_file.name}' exists: {hint}")

    lines.extend(_available_message(directory))
    return "\n".join(lines)


def _seed_required_message(given: str, name: str, directory: pathlib.Path) -> str:
    """
    Args:
        given (str): The command line value.
        name (str): Training name it was read as.
        directory (pathlib.Path): Directory the checkpoints are looked up in.

    Returns:
        str: That a training name needs --seed, which seeds the training has, and what exists instead.
    """
    lines = [f"training name '{given}' needs --seed: a checkpoint is {checkpoint_file_name(name, '<k>', '<s>')}"]
    folds = available_trainings(directory).get(name)
    if folds:
        lines.append(f"'{name}' has {_format_members(folds)}")
        if any(seed is None for seeds in folds.values() for seed in seeds):
            lines.append(f"a checkpoint without a seed in its name is given as file, with its '{CHECKPOINT_SUFFIX}' ending")
    else:
        lines.extend(_available_message(directory))
    return "\n".join(lines)


def resolve_checkpoints(
    source: str | pathlib.Path,
    folds: Sequence[int] | None,
    seeds: Sequence[int] | None,
    last: bool = False,
) -> list[CheckpointSource]:
    """
    Turn a command line value into checkpoint files, the same way for every tool:

    - a value ending in ``.pt`` is one checkpoint file; *folds*, *seeds* and *last* do not select anything, fold and
      seed of the file are read from the checkpoint (see :func:`checkpoint_fold`, :func:`checkpoint_seed`)
    - anything else is a training name and stands for ``<name>_fold<k>_seed<s>.pt``, one file per pair of
      *folds* and *seeds*; with *last* for ``<name>_fold<k>_seed<s>_last.pt``

    A relative value is looked up in ``MODELS_DIR``, an absolute one is used as is; this holds for files and
    names alike. Dots in a training name are read as "p", like the training wrote it (:func:`sanitize_name`).

    Args:
        source (str | pathlib.Path): Value of ``-c_src`` or ``--resume``.
        folds (Sequence[int] | None): Value of ``--fold``, None if it was not given (a name then means
            ``DEFAULT_FOLDS``).
        seeds (Sequence[int] | None): Value of ``--seed``, None if it was not given. A training name has no
            default seed: which member is loaded must be said explicitly.
        last (bool, optional): Value of ``--last_checkpoint``: the checkpoint of the last validation instead
            of the best one. Defaults to False.

    Returns:
        list[CheckpointSource]: One entry per checkpoint file, ordered by *folds*, then by *seeds*.

    Raises:
        CheckpointNotFoundError: If a resolved file does not exist, or a training name is given without
            *seeds*; the message lists what exists instead.
    """
    given = pathlib.Path(source)
    # pathlib keeps an absolute right hand side, so "relative below MODELS_DIR, absolute as is" is one expression
    directory = models_dir() / given.parent
    requested_folds = None if folds is None else tuple(folds)
    requested_seeds = None if seeds is None else tuple(seeds)

    if given.name.endswith(CHECKPOINT_SUFFIX):
        path = directory / given.name
        name, _, _ = split_checkpoint_name(path)
        # the file decides, like for fold and seed: its name says if it is the best or the last checkpoint
        file_is_last = is_last_checkpoint(path)
        if last and not file_is_last:
            logger_inst.i_info(f"--last_checkpoint is ignored: {path.name} was given as file and is no last checkpoint.")
        sources = [
            CheckpointSource(
                path=path, name=name, requested_folds=requested_folds, requested_seeds=requested_seeds, last=file_is_last
            )
        ]
    else:
        name = sanitize_name(given.name)
        if requested_seeds is None:
            raise CheckpointNotFoundError(_seed_required_message(str(source), name, directory))
        sources = [
            CheckpointSource(
                path=directory / checkpoint_file_name(name, fold, seed, last),
                name=name,
                requested_folds=(fold,),
                requested_seeds=(seed,),
                last=last,
            )
            for fold in (DEFAULT_FOLDS if requested_folds is None else requested_folds)
            for seed in requested_seeds
        ]

    missing = [checkpoint.path for checkpoint in sources if not checkpoint.path.is_file()]
    if missing:
        raise CheckpointNotFoundError(_not_found_message(str(source), missing))
    return sources


def checkpoint_fold(checkpoint: dict[str, Any], source: CheckpointSource) -> int:
    """
    The fold a loaded checkpoint belongs to. The checkpoint itself decides; when the command line asked for
    another fold the checkpoint's fold is used anyway and the mismatch is reported loudly, it is no error.

    Args:
        checkpoint (dict[str, Any]): Loaded checkpoint.
        source (CheckpointSource): Where it was loaded from, see :func:`resolve_checkpoints`.

    Returns:
        int: Fold from the checkpoint, or parsed from the file name for older checkpoints without a "fold" entry.

    Raises:
        ValueError: If neither the checkpoint nor the file name yields a fold.
    """
    if "fold" in checkpoint:
        fold = int(checkpoint["fold"])
    else:
        _, fold_in_name, _ = split_checkpoint_name(source.path)
        if fold_in_name is None:
            raise ValueError(f"cannot determine fold of checkpoint {source.path}: no 'fold' entry and no '_fold<k>' in the name")
        fold = fold_in_name

    if source.requested_folds is not None and source.requested_folds != (fold,):
        requested = ",".join(map(str, source.requested_folds))
        logger_inst.i_info(
            f"FOLD MISMATCH: checkpoint {source.path.name} was trained on fold {fold}, but fold {requested} was "
            f"requested. The checkpoint decides: continuing with fold {fold}."
        )
    return fold


def checkpoint_seed(checkpoint: dict[str, Any], source: CheckpointSource) -> int:
    """
    The seed a loaded checkpoint was trained with. The checkpoint itself decides, with the same rule as
    :func:`checkpoint_fold`: a differing seed of the command line is reported loudly, it is no error.

    Args:
        checkpoint (dict[str, Any]): Loaded checkpoint.
        source (CheckpointSource): Where it was loaded from, see :func:`resolve_checkpoints`.

    Returns:
        int: Seed from the checkpoint. Older checkpoints have no "seed" entry, their seed was a field of the
        training config and is read from the stored config.

    Raises:
        ValueError: If neither the checkpoint nor its stored config yields a seed.
    """
    if "seed" in checkpoint:
        seed = int(checkpoint["seed"])
    else:
        # legacy: the seed was training_config.seed until it became a property of the member
        stored_training_config = checkpoint.get("full_config", {}).get("training_config", {})
        if "seed" not in stored_training_config:
            raise ValueError(f"cannot determine seed of checkpoint {source.path}: no 'seed' entry and none in its config")
        seed = int(stored_training_config["seed"])

    if source.requested_seeds is not None and source.requested_seeds != (seed,):
        requested = ",".join(map(str, source.requested_seeds))
        logger_inst.i_info(
            f"SEED MISMATCH: checkpoint {source.path.name} was trained with seed {seed}, but seed {requested} was "
            f"requested. The checkpoint decides: continuing with seed {seed}."
        )
    return seed
