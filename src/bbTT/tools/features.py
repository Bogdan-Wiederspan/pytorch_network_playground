from __future__ import annotations

import argparse

import pandas as pd

from bbTT.cli import ParserBuilder
from bbTT.tools import render


def feature_table(names: list[str], prefix: str, used: set[str]) -> pd.DataFrame:
    """
    One row per feature of the registry.

    Args:
        names (list[str]): Feature names to list, in this order.
        prefix (str): Column prefix of the current production, see ``eras.column_prefix``.
        used (set[str]): Features the current config trains on, marked in the ``used`` column.

    Returns:
        pd.DataFrame: Index name; columns ``used``, ``kind``, ``dummy``, ``column``, ``unavailable_in``, ``values``.
    """
    from bbTT.data_handling.features import FEATURES

    rows = {}
    for name in names:
        spec = FEATURES[name]
        rows[name] = {
            "used": "*" if name in used else "",
            "kind": spec.kind,
            "dummy": "" if spec.dummy is None else spec.dummy,
            "column": spec.column_name(prefix) + (f"  <- {spec.jagged[0]}[{spec.jagged[1]}]" if spec.jagged else ""),
            "unavailable_in": " ".join(sorted(spec.unavailable_in)),
            "values": " ".join(map(str, spec.values)),
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("feature")


def build_parser() -> argparse.ArgumentParser:
    """
    Returns:
        argparse.ArgumentParser: The tool's parser, also read by ``bbtt-help``.
    """
    return ParserBuilder(
        "features_selection",
        prog="bbtt-features",
        description="Show the feature registry: kind, dummy marker, column, era availability, and which features the current config uses.",
        epilog="examples:\n  bbtt-features --current   # configured features in tensor column order\n  bbtt-features --all       # whole registry, configured ones marked with *",
    ).parser


def main(argv: list[str] | None = None) -> int:
    """
    Entry point of ``bbtt-features``.

    Args:
        argv (list[str] | None): Command line arguments without the program name.

    Returns:
        int: Exit code, 0 on success.
    """
    args = ParserBuilder.parse(build_parser(), argv)

    from bbTT.configs.io_config import DataConfig  # local import: keeps the bare call (help) fast
    from bbTT.data_handling.features import FEATURES

    config = DataConfig()
    used = [*config.continuous_features, *config.categorical_features]
    names = list(FEATURES) if args.all else used
    title = (
        f"{'configured features' if args.current else 'feature registry'}: eras {' '.join(config.eras)}, production {config.production}, "
        f"configured {len(config.continuous_features)} continuous + {len(config.categorical_features)} categorical"
    )

    table = feature_table(names, prefix=config.data_prefix, used=set(used))
    if args.current:
        table = table.drop(columns="used")  # every listed feature is used
    with pd.option_context("display.max_rows", None, "display.width", None, "display.max_colwidth", None):
        print(render.table(table, title))
    return 0
