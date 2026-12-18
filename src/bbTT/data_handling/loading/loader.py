"""
Translators: the layer between a stored data set and the event pipeline.

The pipeline reads a data set fold by fold and expects the layout of the own cache:
{uid: {column: tensor}} with the column names of this framework, see ``DataCacher``.
A translator loads one fold of a data set and brings it into that layout.
The own cache needs no translation, a foreign data set does, ex. other column names.

This file holds the general code, the template ``LoaderTranslator`` and the registry.
A translator lives in its own file next to this one, ``identity.py`` is the example.
"""
from __future__ import annotations

import importlib
import pathlib
import pkgutil
from typing import Callable

import torch

from bbTT.data_handling.cache import fold_file_path

# name of the command line (--translator) -> translator class
TRANSLATOR_REGISTRY: dict[str, type[LoaderTranslator]] = {}


class LoaderTranslator:
    """
    Template of a translator. Used as it is, it reads a data set in the layout of the own cache
    and translates nothing.

    There are two places to change in a subclass:

    - ``rename``: the data set has the layout of the own cache, only columns are named differently.
    - ``load_fold``: everything else, ex. another file layout or columns that have to be calculated.

    Args:
        source (pathlib.Path): Directory of the data set, ex. ``$CACHE_DIR/<hash>`` for the own cache.
    """

    # name in the data set -> name in this framework
    # ex. {"b1_px": "bjet1_px", "evt": "event_id"}
    # HINT: two columns can swap their names, ex. {"bjet1_px": "bjet2_px", "bjet2_px": "bjet1_px"}
    rename: dict[str, str] = {}

    def __init__(self, source: pathlib.Path) -> None:
        self.source = source

    def load_fold(self, era: str, fold: int, k_fold: int) -> dict[tuple[str, int], dict[str, torch.Tensor]]:
        """
        Load the events of one fold of one era, with the column names of this framework.

        The pipeline needs every feature of the config and the base columns, see ``BASE_COLUMNS``.
        Other columns are ignored. The pipeline keeps only the events with ``event_id % k_fold == fold``,
        so a data set that is not stored per fold can return all its events here.

        Args:
            era (str): Era name, ex. "24".
            fold (int): Fold to load.
            k_fold (int): Number of folds.

        Returns:
            dict[tuple[str, int], dict[str, torch.Tensor]]: {uid: {column: tensor}}, ex.
                {("tt", 1100): {"bjet1_px": ..., "event_id": ...}}. All columns of a uid have the same events
                in the same order.

        Raises:
            FileNotFoundError: If the data set has no file for this era and fold.
            ValueError: If two columns have the same name after the renaming.
        """
        path = fold_file_path(self.source, era, fold, k_fold)
        if not path.exists():
            raise FileNotFoundError(
                f"Requested data for era: {era} fold: {fold} does not exist at {path}. "
                "A data set with another file layout needs a translator with its own load_fold."
            )

        # load a handle and access underlying array from disk when needed
        # HINT: weights_only is needed for foreign files, a .pt file is a pickle and could run code when loaded
        stored = torch.load(path, mmap=True, weights_only=True)
        if not self.rename:
            return stored

        translated = {}
        for uid, columns in stored.items():
            translated[uid] = {self.rename.get(name, name): tensor for name, tensor in columns.items()}

            # two columns with the same name would replace each other without a word
            # ex. {"fastsim_px": "bjet1_px"} while the data set has its own "bjet1_px"
            # the old column needs a new name too: {"fastsim_px": "bjet1_px", "bjet1_px": "fullsim_px"}
            if len(translated[uid]) != len(columns):
                new_names = [self.rename.get(name, name) for name in columns]
                twice = sorted({name for name in new_names if new_names.count(name) > 1})
                raise ValueError(f"{path}: after the renaming of {type(self).__name__} the columns {twice} exist twice in {uid}")
        return translated


def register_translator(name: str) -> Callable[[type[LoaderTranslator]], type[LoaderTranslator]]:
    """
    Class decorator that makes a translator known under *name*, the value of ``--translator``.

    Args:
        name (str): Name of the translator, ex. "identity".

    Returns:
        Callable[[type[LoaderTranslator]], type[LoaderTranslator]]: Decorator, returns the class unchanged.

    Raises:
        ValueError: If another translator already has this name.
    """

    def wrapper(cls: type[LoaderTranslator]) -> type[LoaderTranslator]:
        # with two translators of the same name the import order would decide which one is used
        if name in TRANSLATOR_REGISTRY:
            raise ValueError(f"translator '{name}' is registered twice: {TRANSLATOR_REGISTRY[name].__module__} and {cls.__module__}")
        TRANSLATOR_REGISTRY[name] = cls
        return cls

    return wrapper


def load_translators() -> None:
    """
    Import every file next to this one, so the translators in them register themselves.

    HINT: only tools that take ``--translator`` call this. The training never does,
    so a broken personal translator file can not stop a training.
    """
    for _, module_name, _ in pkgutil.iter_modules([str(pathlib.Path(__file__).parent)]):
        importlib.import_module(f"{__package__}.{module_name}")
