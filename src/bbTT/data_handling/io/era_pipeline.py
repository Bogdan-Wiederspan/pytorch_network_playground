from __future__ import annotations

import torch

from bbTT.data_handling.cache import DataCacher
from bbTT.data_handling.io.era_merging import merge_era_events
from bbTT.data_handling.io.find_datasets import structure_datasets_after_eras
from bbTT.data_handling.io.tensor_conversion import BASE_COLUMNS, combine_evaluation_mask, convert_to_torch_columns
from bbTT.data_handling.io.uid_streaming import stream_events_by_uid
from bbTT.monitoring.logger.logger import get_logger

logger_inst = get_logger(__name__)

def create_era_caches(config, cache: DataCacher, k_fold: int, rebuild_cache: bool, save_cache: bool) -> None:
    """
    Ensure every configured era exists in cache as one file per fold, holding all configured columns.
    Columns that are missing are read from the raw files and added to the fold files, nothing else is read.
    Does not merge or return any data — purely a cache-population step.

    Args:
        config (DataConfig): Dataset configuration, provides eras, features and cuts.
        cache (DataCacher): Cache the fold files are written to.
        k_fold (int): Number of folds, an event belongs to fold ``event_id % k_fold``.
        rebuild_cache (bool): Delete the fold files of the configured eras first and build them from scratch.
        save_cache (bool): Unused, the fold files are always written.

    Raises:
        ValueError: If base columns are missing in an existing fold file.
    """
    era_datasets = structure_datasets_after_eras(config)

    # feature name -> array column, ex. "bjet1_px" -> "reg_dnn_moe_bjet1_px"
    feature_names = (*config.continuous_features, *config.categorical_features)
    feature_columns = dict(zip(feature_names, config.uproot_continuous_columns + config.uproot_categorical_columns))

    for era in config.eras:
        # ---- check which columns are missing ----
        if rebuild_cache:
            for fold in range(k_fold):
                cache.fold_path(era, fold, k_fold).unlink(missing_ok=True)

        # the folds are always checked and written together, reading the raw files yields all folds at once
        missing_per_fold = cache.missing_columns(era, k_fold, columns=(*feature_names, *BASE_COLUMNS))
        missing = set().union(*missing_per_fold.values())
        if not missing:
            logger_inst.info(f"Cache already present for era {era}")
            continue

        missing_features = {name: column for name, column in feature_columns.items() if name in missing}
        if not missing_features:
            # base columns are written with the first feature, so this is a broken file
            raise ValueError(f"cache of era {era} misses the base columns {sorted(missing)}, rebuild it with --rebuild_cache")
        logger_inst.info(f"Cache of era {era} misses {len(missing_features)} features, reading them: {sorted(missing_features)}")

        # ---- read the missing columns from the raw files ----
        logger_inst.info(f"Start loading and filtering of data for era {era}")
        read_columns = list(missing_features.values())
        era_events, num_events_per_dataset, num_events_per_pid = stream_events_by_uid(
            era_datasets[era],
            columns=read_columns,
            cut=config.uproot_cuts,
            jagged={column: split for column, split in config.uproot_jagged_columns.items() if column in read_columns},
            flush_threshold_rows=config.flush_threshold,
            prefix=config.data_prefix,
        )
        cache.save_sizes(sizes=num_events_per_dataset, era=era, is_pid=False)
        cache.save_sizes(sizes=num_events_per_pid, era=era, is_pid=True)

        # ---- split into folds and convert to torch tensors ----
        logger_inst.info("Start splitting into folds and conversion to torch tensors")
        fold_events = {fold: {} for fold in range(k_fold)}
        for uid in list(era_events.keys()):
            array = era_events.pop(uid)
            fold_of_event = array["event"] % k_fold
            for fold in range(k_fold):
                in_fold = fold_of_event == fold
                # a small process can have no event in a fold, such a uid is not written to that fold
                if in_fold.any():
                    fold_events[fold][uid] = convert_to_torch_columns(array[in_fold], missing_features)
            del array

        # ---- write the fold files ----
        try:
            for fold in range(k_fold):
                cache.add_columns(era, fold, k_fold, columns=fold_events[fold])
            logger_inst.info(f"Finished cache for era {era}")
        except Exception as e:
            logger_inst.exception(f"Saving cache for era {era} failed")
            from IPython import embed
            embed(
                header=f"{e}\nSaving Cache did not work out - going debugging to manually save 'fold_events' with 'cache.add_columns'"
            )
        del fold_events


def load_unit(config, cache: DataCacher, era: str, fold: int, k_fold: int) -> dict[tuple[str, int], dict[str, torch.Tensor]]:
    """
    Load one fold of one era from the cache and bring it into the event layout of the pipeline:
    the feature columns are stacked to "continuous" and "categorical", the evaluation mask is built
    and events with a NaN in a configured feature are removed.

    Args:
        config (DataConfig): Dataset configuration, provides the features and their order.
        cache (DataCacher): Cache to map the fold from.
        era (str): Era name.
        fold (int): Fold to load.
        k_fold (int): Number of folds.

    Returns:
        dict[tuple[str, int], dict[str, torch.Tensor]]: {uid: {key: tensor}} with "continuous" [N, F],
            "categorical" [N, C], "evaluation_mask" and the base columns, see BASE_COLUMNS.
    """
    stored = cache.load_fold(era, fold, k_fold)

    events = {}
    num_nan_per_uid = {}
    for uid, columns in stored.items():
        # stack the single columns in config order, this reads them from the file into RAM
        unit = {
            "continuous": torch.stack([columns[f] for f in config.continuous_features], dim=1),
            "categorical": torch.stack([columns[f] for f in config.categorical_features], dim=1),
            "evaluation_mask": combine_evaluation_mask(columns),
        }
        for name in BASE_COLUMNS:
            unit[name] = columns[name]

        # ---- nan filter ----
        # remove events with a NaN in any feature of this config
        # HINT: the cache keeps these events, another feature list can have other NaN events
        has_nan = torch.isnan(unit["continuous"]).any(dim=1) | torch.isnan(unit["categorical"]).any(dim=1)
        if has_nan.any():
            num_nan_per_uid[uid] = int(has_nan.sum())
            unit = {key: tensor[~has_nan] for key, tensor in unit.items()}

        if len(unit["event_id"]) == 0:
            logger_inst.warning(f"Skipping {uid} due to zero elements - which can happen after filtering nans")
            continue
        events[uid] = unit

    # one line per file instead of one per process, a file is loaded for every era and fold
    if num_nan_per_uid:
        logger_inst.warning(f"Filtered Nan events from era {era} fold {fold}, events per uid: {num_nan_per_uid}")
    return events


def load_and_merge_eras(config, cache: DataCacher, k_fold: int) -> dict[str, torch.Tensor]:
    """
    Load every fold of every configured era and merge them into one event dict.
    Eras are merged in chronological order (``config.ordered_eras``), independent of
    how ``config.eras`` is written, the folds of an era in ascending order. That order fixes
    the event order inside each uid and therefore the split into training and validation.
    Assumes all eras are already cached.

    Args:
        config (DataConfig): Dataset configuration, provides ``eras``.
        cache (DataCacher): Cache to map the folds from.
        k_fold (int): Number of folds.

    Returns:
        dict[tuple[str, int], dict[str, torch.Tensor]]: Merged events, tensors fully in RAM.
    """
    units = {}
    for era in config.ordered_eras:
        logger_inst.info(f"Loading cached data for era {era}")
        for fold in range(k_fold):
            units[(era, fold)] = load_unit(config, cache, era=era, fold=fold, k_fold=k_fold)
    logger_inst.info("Merging eras and folds")
    logger_inst.memory("Memory before merge:")
    all_events = merge_era_events(units)
    logger_inst.memory("Memory after merge:")
    return all_events


def get_data(config, k_fold: int, save_cache: bool = False, rebuild_cache: bool = False) -> dict[str, torch.Tensor]:
    """
    Main function to combine all steps from loading root files to filter by
    process ids and finally convert to torch.

    Args:
        config (DataConfig): Dataset configuration.
        k_fold (int): Number of folds the cache is stored in.
        save_cache (bool): Unused, the cache is always written.
        rebuild_cache (bool): Build the cache of the configured eras from scratch.

    Returns:
        dict[tuple[str, int], dict[str, torch.Tensor]]: Events of all configured eras and folds, keyed by uid.
    """
    cache = DataCacher(config=config)
    create_era_caches(config=config, cache=cache, k_fold=k_fold, save_cache=save_cache, rebuild_cache=rebuild_cache)
    return load_and_merge_eras(config=config, cache=cache, k_fold=k_fold)
