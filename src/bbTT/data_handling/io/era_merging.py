from __future__ import annotations

from typing import Any

import torch

from bbTT.monitoring.logger.logger import get_logger

logger_inst = get_logger(__name__)

# keys holding a per-uid scalar (0-d tensor) instead of a per-event tensor: summed instead of concatenated
SCALAR_KEYS = frozenset({"total_product_of_weights", "total_normalization_weights", "total_evaluation_weight"})

Uid = tuple[str, int]
EventDict = dict[Uid, dict[str, torch.Tensor]]


def merge_era_events(era_events: dict[Any, EventDict]) -> EventDict:
    """
    Merge event dicts, ex. one per era and fold, into one dict over all of them.

    Per uid and key, the per-event tensors are concatenated in the iteration
    order of *era_events*; scalar keys (see SCALAR_KEYS) are summed.
    The inputs are consumed: a uid is removed from *era_events* as soon as it is merged.
    So the peak memory is all inputs plus the output of the largest uid.

    Args:
        era_events (dict[Any, EventDict]): Mapping name -> {uid: {key: tensor}}, ex. name ("24", 0) for era and fold.
            Emptied by this function.

    Returns:
        EventDict: {uid: {key: tensor}} containing the events of all inputs.
    """
    # uids in order of first appearance, so the output order is deterministic
    uids: dict[Uid, None] = {}
    for events in era_events.values():
        uids.update(dict.fromkeys(events))

    merged: EventDict = {}
    for uid in uids:
        # pop: the inputs are in RAM, so they must be freed while the output grows
        chunks = [events.pop(uid) for events in era_events.values() if uid in events]
        merged[uid] = _merge_uid_chunks(chunks)
        logger_inst.debug(f"Merged {uid}: {len(merged[uid]['product_of_weights'])} events from {len(chunks)} parts")
        del chunks
    return merged


def _merge_uid_chunks(chunks: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """
    Merge the chunks (one per input) of a single uid.

    Args:
        chunks (list[dict[str, torch.Tensor]]): {key: tensor} dicts of one uid, all with the same keys.

    Returns:
        dict[str, torch.Tensor]: {key: tensor} with concatenated (or summed) tensors.
    """
    merged: dict[str, torch.Tensor] = {}
    for key in chunks[0]:
        parts = [chunk[key] for chunk in chunks]
        if key in SCALAR_KEYS:
            merged[key] = torch.stack(parts).sum()
        else:
            merged[key] = torch.cat(parts, dim=0)
    return merged
