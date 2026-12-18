"""
The identity translator, and the example of how a translator file looks.

For an own translator copy this file, the copy is ignored by git:

1. Give the class and the name in ``register_translator`` a new name, ex. "my_set".
2. Fill ``rename`` if only columns are named differently.
   Overwrite ``load_fold`` if the data set has another layout, see ``LoaderTranslator``.
3. Use it: ``bbtt-evaluate ... --translator my_set --data_src <directory> --data_name <name>``

The file is found by itself, every file in this directory is imported by ``load_translators``.
"""
from __future__ import annotations

from bbTT.data_handling.loading.loader import LoaderTranslator, register_translator


@register_translator("identity")
class IdentityTranslator(LoaderTranslator):
    """
    Reads a data set that has the layout and the column names of the own cache. Nothing is translated.
    """

    # name in the data set -> name in this framework
    # empty here, all names are already the ones of this framework
    # ex. {"b1_px": "bjet1_px", "evt": "event_id"}
    rename: dict[str, str] = {}
