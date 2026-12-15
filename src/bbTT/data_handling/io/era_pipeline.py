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
        missing_base = sorted(missing & set(BASE_COLUMNS))

        # say what is built: the whole cache, or single columns of a cache that already exists
        # ex. 58 features + 8 base columns (event id, weights, masks, channel) = 66 columns for a new cache
        # a base column that was added to BASE_COLUMNS later (ex. channel_id) is missing in older caches:
        # the base columns are always read with the files, add_columns only writes the ones not stored yet
        if missing.issuperset(BASE_COLUMNS):
            logger_inst.info(
                f"Cache of era {era} does not exist, building all {len(missing)} columns: "
                f"{len(missing_features)} features and {len(BASE_COLUMNS)} base columns"
            )
        else:
            logger_inst.info(f"Cache of era {era} misses columns, reading them: {sorted(missing_features) + missing_base}")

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
    the feature columns are stacked to "continuous" and "categorical" and the evaluation mask is built.
    Events with a NaN in a configured feature are only marked in "has_nan", see ``drop_nan_events``.

    Args:
        config (DataConfig): Dataset configuration, provides the features and their order.
        cache (DataCacher): Cache to map the fold from.
        era (str): Era name.
        fold (int): Fold to load.
        k_fold (int): Number of folds.

    Returns:
        dict[tuple[str, int], dict[str, torch.Tensor]]: {uid: {key: tensor}} with "continuous" [N, F],
            "categorical" [N, C], "evaluation_mask", "has_nan" and the base columns, see BASE_COLUMNS.
    """
    logger_inst.debug(f"Loading era {era} fold {fold} from: {cache.fold_path(era, fold, k_fold)}")
    stored = cache.load_fold(era, fold, k_fold)

    events = {}
    for uid, columns in stored.items():
        # stack the single columns in config order, this reads them from the file into RAM
        unit = {
            "continuous": torch.stack([columns[f] for f in config.continuous_features], dim=1),
            "categorical": torch.stack([columns[f] for f in config.categorical_features], dim=1),
            "evaluation_mask": combine_evaluation_mask(columns),
        }
        for name in BASE_COLUMNS:
            unit[name] = columns[name]

        # mark events with a NaN in any feature of this config
        # HINT: they are not removed here, the split into training and validation is done on all events of the file
        # so another feature list, with other NaN events, does not move events between training and validation
        unit["has_nan"] = torch.isnan(unit["continuous"]).any(dim=1) | torch.isnan(unit["categorical"]).any(dim=1)
        events[uid] = unit
    return events


def drop_nan_events(events: dict[tuple[str, int], dict[str, torch.Tensor]], name: str) -> dict[tuple[str, int], dict[str, torch.Tensor]]:
    """
    Remove the events that ``load_unit`` marked in "has_nan", and the marker column itself.

    Args:
        events (dict[tuple[str, int], dict[str, torch.Tensor]]): Events of ``load_unit``, changed in place.
        name (str): Name of the events for the log, ex. "era 24 fold 0".

    Returns:
        dict[tuple[str, int], dict[str, torch.Tensor]]: *events* without NaN events and without "has_nan".
            A uid that has no event left is removed.
    """
    num_nan_per_uid = {}
    for uid in list(events.keys()):
        has_nan = events[uid].pop("has_nan")
        if has_nan.any():
            num_nan_per_uid[uid] = int(has_nan.sum())
            events[uid] = {key: tensor[~has_nan] for key, tensor in events[uid].items()}

        if len(events[uid]["event_id"]) == 0:
            logger_inst.warning(f"Skipping {uid} due to zero elements - which can happen after filtering nans")
            events.pop(uid)

    # one line per file instead of one per process, a file is loaded for every era and fold
    if num_nan_per_uid:
        logger_inst.warning(f"Filtered Nan events from {name}, events per uid: {num_nan_per_uid}")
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
            unit = load_unit(config, cache, era=era, fold=fold, k_fold=k_fold)
            units[(era, fold)] = drop_nan_events(unit, name=f"era {era} fold {fold}")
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


def load_split_events(config, fold_split_coordinator, save_cache: bool = False, rebuild_cache: bool = False) -> dict[str, dict]:
    """
    Load the events for one fold of the cross-validation, already split into training and validation.
    Only the folds that are needed are read: the test fold is opened for its weights, its features are never kept.

    Every file (one era, one fold) is split on its own, see ``FoldAndSplitCoordinator.split_unit``.
    The parts are merged in chronological era order and ascending fold order.

    Args:
        config (DataConfig): Dataset configuration.
        fold_split_coordinator (FoldAndSplitCoordinator): Provides the number of folds, the test fold and the split.
        save_cache (bool): Unused, the cache is always written.
        rebuild_cache (bool): Build the cache of the configured eras from scratch.

    Returns:
        dict[str, dict]: "training" and "validation" hold {uid: {key: tensor}} with all columns of ``load_unit``.
            "test" holds per uid only "normalization_weights", "product_of_weights" and "evaluation_mask",
            which is what ``WeightAggregator`` needs to sum over all events of a process.
    """
    cache = DataCacher(config=config)
    k_fold, test_fold = fold_split_coordinator.k_fold, fold_split_coordinator.current_fold
    create_era_caches(config=config, cache=cache, k_fold=k_fold, save_cache=save_cache, rebuild_cache=rebuild_cache)

    # ---- test fold ----
    # the sums over all events of a process include the test fold, so its weights are needed
    # the features are loaded to find the NaN events and released right after
    # HINT: this runs first, so the test features are gone before the training data fills the memory
    logger_inst.info(f"Loading the weights of test fold {test_fold}")
    test_units = {}
    for era in config.ordered_eras:
        unit = drop_nan_events(load_unit(config, cache, era=era, fold=test_fold, k_fold=k_fold), name=f"era {era} fold {test_fold}")
        test_units[era] = {
            uid: {key: columns[key] for key in ("normalization_weights", "product_of_weights", "evaluation_mask")}
            for uid, columns in unit.items()
        }
        del unit
    test_events = merge_era_events(test_units)

    # ---- training and validation ----
    units = {"training": {}, "validation": {}}
    for era in config.ordered_eras:
        logger_inst.info(f"Loading cached data for era {era}")
        for fold in range(k_fold):
            if fold == test_fold:
                continue
            unit = load_unit(config, cache, era=era, fold=fold, k_fold=k_fold)

            num_nan_per_uid = {}
            for uid in list(unit.keys()):
                columns = unit.pop(uid)
                has_nan = columns.pop("has_nan")
                if has_nan.any():
                    num_nan_per_uid[uid] = int(has_nan.sum())

                # split on all events of the file, then drop the NaN events from both parts
                training_idx, validation_idx = fold_split_coordinator.split_unit(len(has_nan))
                for kind, idx in (("training", training_idx), ("validation", validation_idx)):
                    idx = idx[~has_nan[idx]]
                    # a small process can have no event in a part
                    if len(idx) > 0:
                        units[kind].setdefault((era, fold), {})[uid] = {key: tensor[idx] for key, tensor in columns.items()}
                del columns

            if num_nan_per_uid:
                logger_inst.warning(f"Filtered Nan events from era {era} fold {fold}, events per uid: {num_nan_per_uid}")

    logger_inst.info("Merging eras and folds")
    logger_inst.memory("Memory before merge:")
    split_events = {kind: merge_era_events(units[kind]) for kind in ("training", "validation")}
    logger_inst.memory("Memory after merge:")

    for kind, other in (("training", "validation"), ("validation", "training")):
        for uid in set(split_events[other]) - set(split_events[kind]):
            logger_inst.warning(f"{uid} has no {kind} events, zero elements left after k-fold split")

    split_events["test"] = test_events
    return split_events


def load_test_events(config, fold_split_coordinator, save_cache: bool = False, rebuild_cache: bool = False) -> dict[tuple[str, int], dict[str, torch.Tensor]]:
    """
    Load the test fold of one fold of the cross-validation with all columns. Only the test fold is read.

    Args:
        config (DataConfig): Dataset configuration.
        fold_split_coordinator (FoldAndSplitCoordinator): Provides the number of folds and the test fold.
        save_cache (bool): Unused, the cache is always written.
        rebuild_cache (bool): Build the cache of the configured eras from scratch.

    Returns:
        dict[tuple[str, int], dict[str, torch.Tensor]]: {uid: {key: tensor}} of the test fold over all configured eras.
    """
    cache = DataCacher(config=config)
    k_fold, test_fold = fold_split_coordinator.k_fold, fold_split_coordinator.current_fold
    create_era_caches(config=config, cache=cache, k_fold=k_fold, save_cache=save_cache, rebuild_cache=rebuild_cache)

    units = {}
    for era in config.ordered_eras:
        unit = load_unit(config, cache, era=era, fold=test_fold, k_fold=k_fold)
        units[era] = drop_nan_events(unit, name=f"era {era} fold {test_fold}")
    return merge_era_events(units)
