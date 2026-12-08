from __future__ import annotations

import numpy as np
import torch

from bbTT.monitoring.logger.logger import get_logger

logger_inst = get_logger(__name__)

# columns every fold file holds next to the features: stored name -> field of the structured array
BASE_COLUMNS = {
    "event_id": "event",
    "normalization_weights": "normalization_weight",
    "product_of_weights": "combined_weight",
    "mask_at_least_1_bjet": "at_least_1_bjet_mask",
    "mask_at_least_2_bjet": "at_least_2_bjet_mask",
    "mask_di_tau": "di_tau_mask",
    "mask_di_bjet": "di_bjet_mask",
}


def combine_evaluation_mask(columns: dict[str, torch.Tensor]) -> torch.Tensor:
    """
    Build the mask of the evaluation phase space from the single mask columns:
    at least one b-tagged jet, the di-tau mass window and the di-b-jet mass window.

    Args:
        columns (dict[str, torch.Tensor]): Columns holding "mask_at_least_1_bjet", "mask_di_tau" and "mask_di_bjet".

    Returns:
        torch.Tensor: Boolean mask per event.
    """
    return columns["mask_at_least_1_bjet"] & columns["mask_di_tau"] & columns["mask_di_bjet"]


def convert_to_torch_columns(array: np.ndarray, features: dict[str, str], features_only: bool = False) -> dict[str, torch.Tensor]:
    """
    Convert the fields of the structured numpy *array* into one torch tensor per column.
    Next to the *features* the base columns (event id, weights, masks) and the weight sums are created.
    No event is removed here, NaN values are filtered when the cache is loaded.

    Args:
        array (np.ndarray): Structured array of the events of one uid.
        features (dict[str, str]): Feature name -> field of *array*, ex. {"bjet1_px": "reg_dnn_moe_bjet1_px"}.
        features_only (bool, optional): *array* was read without weights and masks, so only the *features* and
            "event_id" are created. The event id is needed to check the events against the cache. Defaults to False.

    Returns:
        dict[str, torch.Tensor]: Column name -> tensor of shape [num_events], plus the 0-d sums "total_*".
    """
    # every column gets its own contiguous memory, so it can be saved and memory-mapped on its own
    columns = {name: torch.from_numpy(np.ascontiguousarray(array[field], dtype=np.float32)) for name, field in features.items()}
    columns["event_id"] = torch.from_numpy(np.ascontiguousarray(array[BASE_COLUMNS["event_id"]], dtype=np.int64))
    if features_only:
        return columns

    # weights and masks
    for name in ("normalization_weights", "product_of_weights"):
        columns[name] = torch.from_numpy(np.ascontiguousarray(array[BASE_COLUMNS[name]], dtype=np.float32))
    for name in ("mask_at_least_1_bjet", "mask_at_least_2_bjet", "mask_di_tau", "mask_di_bjet"):
        columns[name] = torch.from_numpy(np.ascontiguousarray(array[BASE_COLUMNS[name]], dtype=np.bool_))

    # sums of weights
    columns["total_product_of_weights"] = torch.sum(columns["product_of_weights"])
    columns["total_normalization_weights"] = torch.sum(columns["normalization_weights"])
    columns["total_evaluation_weight"] = torch.sum(columns["product_of_weights"][combine_evaluation_mask(columns)])
    return columns
