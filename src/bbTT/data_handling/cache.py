from __future__ import annotations

import json
import os
import pathlib
from typing import TYPE_CHECKING

import torch

from bbTT.monitoring.logger.logger import get_logger

logger_inst = get_logger(__name__)

if TYPE_CHECKING:
    from bbTT.configs.io_config import DataConfig


def fold_file_path(root: pathlib.Path, era: str, fold: int, k_fold: int) -> pathlib.Path:
    """
    The one place that knows how the fold files of a data set are named.
    The cache writes with it and the translators read with it, see ``loading/loader.py``.

    Args:
        root (pathlib.Path): Directory of the data set, ex. ``$CACHE_DIR/<hash>``.
        era (str): Era name, ex. "24".
        fold (int): Fold the events belong to, ``event_id % k_fold``.
        k_fold (int): Number of folds.

    Returns:
        pathlib.Path: File of this era and fold, ex. ``<root>/24/k5_fold0.pt``.
    """
    return root / era / f"k{k_fold}_fold{fold}.pt"


class BaseCacher:
    def __init__(self, config):
        self.config = config
        self.hash = self.config.content_hash()
        self.cache_root = pathlib.Path(os.environ["CACHE_DIR"])

        self.path = self.cache_root / self.hash
        if not self.cache_root.exists():
            raise FileExistsError(f"Root directory does not exist at {self.cache_root} - create it")
        self.path.mkdir(parents=False, exist_ok=True)  # no automatic dir creation, want to prevent wrong paths


class DataCacher(BaseCacher):
    def __init__(self, config: DataConfig):
        """
        Defines a cache saved in location defined by CACHE_DIR variable.
        All data stored under a hash that is created by given *config* dataclass.
        The hash defines a unique set of events, where same conditions are applied.
        The data is stored per ERA and FOLD as torch .pt file: ``<hash>/<era>/k<k_fold>_fold<fold>.pt``.

        A fold file holds per uid one tensor per column, ex. {("tt", 1100): {"bjet1_px": ..., "event_id": ...}}.
        All columns of a uid have the same events in the same order.
        Columns can be added later (``add_columns``), so a new feature does not rebuild the whole cache.

        Args:
            config (DataConfig): DataConfig instance.
        """
        super().__init__(config=config)

    def fold_path(self, era: str, fold: int, k_fold: int) -> pathlib.Path:
        """
        Args:
            era (str): Era name, ex. "24".
            fold (int): Fold the events belong to, ``event_id % k_fold``.
            k_fold (int): Number of folds.

        Returns:
            pathlib.Path: File of this era and fold, ex. ``<hash>/24/k5_fold0.pt``.
        """
        return fold_file_path(self.path, era, fold, k_fold)

    def load_fold(self, era: str, fold: int, k_fold: int) -> dict[tuple[str, int], dict[str, torch.Tensor]]:
        """
        Memory-map one fold of one era. Nothing is read into RAM here: every tensor is backed by the cache
        file, pages are loaded on first access and can be dropped again by the OS.
        The mapping is copy-on-write, so the cache file is never modified through the returned tensors.

        Args:
            era (str): Era name.
            fold (int): Fold to load.
            k_fold (int): Number of folds.

        Returns:
            dict[tuple[str, int], dict[str, torch.Tensor]]: Same structure as saved, tensors file-backed.

        Raises:
            FileNotFoundError: If the fold was never cached.
        """
        path = self.fold_path(era, fold, k_fold)
        if not path.exists():
            raise FileNotFoundError(f"Requested cache for era: {era} fold: {fold} does not exist at {path}")

        # load a handle and access underlying array from disk when needed
        return torch.load(path, mmap=True, weights_only=True)

    def missing_columns(self, era: str, k_fold: int, columns: tuple[str, ...]) -> dict[int, set[str]]:
        """
        Check which of *columns* are not stored yet, for every fold of *era*.
        Only the content table of the files is read, no tensor.

        Args:
            era (str): Era name.
            k_fold (int): Number of folds.
            columns (tuple[str, ...]): Columns that are needed, ex. ("bjet1_px", "event_id").

        Returns:
            dict[int, set[str]]: Fold -> missing columns. All *columns* if the fold file does not exist,
                an empty set if nothing is missing.
        """
        missing = {}
        for fold in range(k_fold):
            if not self.fold_path(era, fold, k_fold).exists():
                missing[fold] = set(columns)
                continue

            # a column counts as stored only if every uid has it
            stored = self.load_fold(era, fold, k_fold)
            stored_columns = set.intersection(*(set(uid_columns) for uid_columns in stored.values())) if stored else set()
            missing[fold] = set(columns) - stored_columns

        num_missing = len(set().union(*missing.values()))
        logger_inst.debug(f"Checked the columns of era {era} in {k_fold} folds: {num_missing} of {len(columns)} missing")
        return missing

    def add_columns(self, era: str, fold: int, k_fold: int, columns: dict[tuple[str, int], dict[str, torch.Tensor]]) -> None:
        """
        Write *columns* into the file of one fold. If the file exists, its columns are kept and only
        new columns are added. Columns that are already stored are never overwritten.

        Args:
            era (str): Era name.
            fold (int): Fold the *columns* belong to.
            k_fold (int): Number of folds.
            columns (dict[tuple[str, int], dict[str, torch.Tensor]]): Columns of this fold, keyed by uid.
                Every uid needs "event_id" to check that the events match the stored ones.

        Raises:
            ValueError: If *columns* hold other uids or other events than the stored file.
        """
        path = self.fold_path(era, fold, k_fold)
        path.parent.mkdir(exist_ok=True)

        # --- merge with stored columns ---
        merged = columns
        if path.exists():
            stored = self.load_fold(era, fold, k_fold)
            if set(stored) != set(columns):
                raise ValueError(
                    f"{path} holds other processes than the new columns: "
                    f"only stored {sorted(set(stored) - set(columns))}, only new {sorted(set(columns) - set(stored))}. "
                    "Rebuild the cache with --rebuild_cache."
                )

            merged = {}
            for uid, new_columns in columns.items():
                # a new column is only valid if it has the same events in the same order as the stored ones
                # the event ids are the proof, without this check a shifted column would go unnoticed
                if not torch.equal(stored[uid]["event_id"], new_columns["event_id"]):
                    raise ValueError(
                        f"{path}: the events of {uid} differ from the stored ones, the new columns can not be added. "
                        "Rebuild the cache with --rebuild_cache."
                    )
                # stored columns win, so only columns that did not exist are added
                merged[uid] = {**new_columns, **stored[uid]}

        # --- write ---
        # save as tmp first, rename after successful save to prevent saving of corrupt files
        # HINT: the stored tensors are memory-mapped from *path*, so *path* must not be written directly
        tmp = path.with_suffix(".tmp")
        logger_inst.debug(f"Saving: {era} fold {fold} --> {path}:")
        torch.save(merged, tmp)
        tmp.rename(path)

    def _sizes_path(self, era, is_pid=True) -> pathlib.Path:
        if is_pid:
            return self.path / f"{era}_pid_sizes.json"
        return self.path / f"{era}_dataset_sizes.json"

    def save_sizes(self, era, sizes: dict, is_pid=True):
        path = self._sizes_path(era=era, is_pid=is_pid)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(sizes, f, indent=2)
        tmp.rename(path)

    def load_era_sizes(self, era, is_pid=True) -> dict:
        path = self._sizes_path(era, is_pid=is_pid)
        if not path.exists():
            return {}
        with open(path, "r") as f:
            return json.load(f)
