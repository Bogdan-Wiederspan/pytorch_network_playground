"""
Validators for argparse ``type=``: convert the raw string, raise ``ArgumentTypeError`` on bad input
(argparse turns that into ``usage: ... error: argument X: <message>`` and exits with code 2).
"""
from __future__ import annotations

import argparse
import os
import pathlib
from typing import Callable


def positive_int(value: str) -> int:
    """
    An integer >= 1.

    Args:
        value (str): Raw command line value.

    Returns:
        int: The integer, >= 1.

    Raises:
        argparse.ArgumentTypeError: If value is not an integer or smaller than 1.
    """
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer, got '{value}'")
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {number}")
    return number


def non_negative_int(value: str) -> int:
    """
    An integer >= 0.

    Args:
        value (str): Raw command line value.

    Returns:
        int: The integer, >= 0.

    Raises:
        argparse.ArgumentTypeError: If value is not an integer or negative.
    """
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer, got '{value}'")
    if number < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {number}")
    return number


def comma_separated(item_type: Callable[[str], object], allowed: tuple = ()) -> Callable[[str], list]:
    """
    Build a parser for comma separated lists, e.g. ``"0,1,2"`` or ``"test,validation"``.

    Args:
        item_type (Callable[[str], object]): Converter applied to each item, e.g. int or str.
        allowed (tuple, optional): If given, every converted item must be contained in it. Defaults to ().

    Returns:
        Callable[[str], list]: Function usable as argparse ``type=``.
    """

    def parse(value: str) -> list:
        items = []
        for raw in value.split(","):
            raw = raw.strip()
            try:
                item = item_type(raw)
            except ValueError:
                raise argparse.ArgumentTypeError(f"invalid item '{raw}' in '{value}'")
            if allowed and item not in allowed:
                raise argparse.ArgumentTypeError(f"'{item}' is not one of {allowed}")
            items.append(item)
        return items

    return parse


def output_path_in_evaluation_dir(value: str) -> pathlib.Path:
    """
    Resolve the destination of saved scores: a relative path is placed inside ``EVALUATION_DIR``, an absolute
    path is taken as is (its parent directory must exist). The suffix is always replaced by ``.pt``.

    Args:
        value (str): Raw command line value.

    Returns:
        pathlib.Path: Resolved path with ``.pt`` suffix.

    Raises:
        argparse.ArgumentTypeError: If the parent directory of an absolute path does not exist.
    """
    path = pathlib.Path(value)
    if path.is_absolute():
        if not path.parent.exists():
            raise argparse.ArgumentTypeError(f"parent directory does not exist: {path.parent}")
    else:
        path = pathlib.Path(os.environ["EVALUATION_DIR"]) / path
    return path.with_suffix(".pt")
