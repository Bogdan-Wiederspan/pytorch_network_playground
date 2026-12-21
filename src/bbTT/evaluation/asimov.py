from __future__ import annotations

import torch

from bbTT.configs.loss_config import SignalEfficiencyLossConfig
from bbTT.monitoring.logger.logger import get_logger
from bbTT.statistics.asimov import asimov_functions

logger_inst = get_logger(__name__)


def asimov_from_scores(
    events: dict[tuple[str, int], dict[str, torch.Tensor]],
    edges: torch.Tensor,
    target_map: dict[str, int],
    asimov_mode: str,
    min_background_fraction: float,
    yield_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Asimov significance of the *events* of one score file of ``bbtt-evaluate``, counted in hard bins.
    The hh score of every event is sorted into the bins given by *edges*, no kernels are used.
    The yields are built like in the training (see YieldCalculator): all events give the shape,
    and every process type is moved to its weight of the evaluation space.

    Args:
        events (dict[tuple[str, int], dict[str, torch.Tensor]]): Events of one fold of a score file, {uid: {column: tensor}}.
            Needed columns are "scores" [event, node], "product_of_weights" [event] and "evaluation_mask" [event].
        edges (torch.Tensor): Bin edges of the hh score, shape [bin + 1], from the lowest to the highest score.
        target_map (dict[str, int]): Node of every process type in the scores, ex. {"hh": 0, "tt": 1, "dy": 2}.
        asimov_mode (str): Formula of the significance per bin: "approximation", "no_unc" or "full".
        min_background_fraction (float): Lower bound of the background per bin, as fraction of the total background.
        yield_scale (float): How many times all events are the events of the score file, ex. 5 for a test fold of k_fold = 5.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: Significance per bin [bin], total
            significance (scalar), signal yield per bin [bin] and background yield per bin [bin].
            The background is the one that went into the formula, so after the lower bound.

    Raises:
        NotImplementedError: For asimov_mode "full", it is not built yet.
        ValueError: If a process type has no events, or the scores are not probabilities inside of the edges.
    """
    # "full" needs the uncertainty of the background, how it is defined here is still open
    if asimov_mode == "full":
        raise NotImplementedError("asimov_mode 'full' is not built yet (work in progress), use 'approximation' or 'no_unc'")

    # hh is the signal, every other process type is background
    signal_type = "hh"
    signal_node = target_map[signal_type]

    # ---- yield of every process type ----
    yields = {}
    for process_type in target_map:
        # all processes of one type are counted together, ex. ("dy", 51718) and ("dy", 51695) are both dy
        columns = [events[uid] for uid in events if uid[0] == process_type]
        if not columns:
            raise ValueError(f"the score file holds no events of the process type {process_type!r}")
        # only the hh node is needed, once it is picked the events are the last axis
        score = torch.cat([column["scores"][..., signal_node] for column in columns], dim=-1)
        weight = torch.cat([column["product_of_weights"] for column in columns])
        evaluation_mask = torch.cat([column["evaluation_mask"] for column in columns])

        # HINT: torch.histogram drops every event outside of the edges without a word
        # the yield would just be smaller and nobody would notice
        # this happens for a score file that was not written with the head "probabilities"
        # ex. "logits" gives scores like -4.2 or 11.7, "binned" has one more axis and comes out as [bin, event]
        if score.ndim != 1 or not ((score >= edges[0]) & (score <= edges[-1])).all():
            raise ValueError(
                f"the scores of {process_type!r} are no probabilities between {edges[0].item():g} and {edges[-1].item():g}. "
                "The score file must be written by bbtt-evaluate with the head 'probabilities'."
            )

        # shape of the yield, a hard histogram: the sum of the weights of the events in every bin
        # all events count, also the ones outside of the evaluation space, like in the training
        histogram = torch.histogram(score, bins=edges, weight=weight).hist

        # transfer factor, it moves the yield from the events of the file to the evaluation space of ALL events
        # the training does the same: weight of the evaluation space divided by the weight of the given events
        # the file holds only one split, so it only sees a part of the evaluation space
        # yield_scale brings this part up to all events
        # ex. tt in a test fold of k_fold = 5: evaluation weight 1200 in the file, about 6000 over all events
        # HINT: every process type has its own factor, the types are summed afterwards
        evaluation_weight = yield_scale * weight[evaluation_mask].sum(dtype=torch.float64)
        transfer_factor = evaluation_weight / weight.sum(dtype=torch.float64)

        # HINT: the cast is needed, a float64 scalar times a float32 tensor stays float32 in torch
        # "no_unc" subtracts two almost equal numbers, in float32 too little is left of the difference
        # ex. s = 2e-3 and b = 5.26: float32 gives 1.13e-3, the right value is 8.72e-4
        yields[process_type] = transfer_factor * histogram.to(torch.float64)

    s = yields[signal_type]
    b = sum(yields[process_type] for process_type in target_map if process_type != signal_type)

    # ---- lower bound of the background per bin ----
    # every bin gets at least a small share of the total background, the loss does the same
    # a bin with few events can have b <= 0 from negative event weights
    # its significance is then nan or far too large, although the bin is only a fluctuation
    # ex. total b = 26300, fraction 1e-3: a bin with b = 3.1 is set to 26.3
    min_background = min_background_fraction * b.sum()
    raised_bins = torch.nonzero(b < min_background).flatten().tolist()
    if raised_bins:
        logger_inst.warning(f"background of bin(s) {raised_bins} is below the lower bound and set to {min_background.item():.6g}")
    b = torch.clamp(b, min=min_background)

    # ---- significance ----
    # the epsilons are the ones of the loss config, so the formulas get the same arguments as in the loss
    loss_config = SignalEfficiencyLossConfig()
    z_per_bin = asimov_functions[asimov_mode](
        s=s,
        b=b,
        eps=loss_config.epsilon_small_signal,
        eps_log=loss_config.epsilon_log,
        eps_sqrt=loss_config.epsilon_sqrt,
    )

    # HINT: "no_unc" can give nan for a bin with almost no signal
    # the formula subtracts two almost equal numbers, for a very small s / b only rounding noise is left
    # the noise can be negative and the square root of it is nan
    # ex. s = 1e-6 and b = 9703.69 gives sqrt(-8.4e-13), the true value would be 1e-8
    # such a bin contributes nothing, so it counts as 0 like in the asimov plot of the monitoring
    # without this one nan bin would turn the total into nan
    is_nan = torch.isnan(z_per_bin)
    if is_nan.any():
        logger_inst.warning(f"significance of bin(s) {torch.nonzero(is_nan).flatten().tolist()} is nan and counted as 0")
    z_per_bin = torch.where(is_nan, torch.zeros_like(z_per_bin), z_per_bin)

    # the total is the square root of the sum of the squared significances, see SignalEfficiency.total_asimov
    z_total = torch.sqrt(torch.square(z_per_bin).sum())
    return z_per_bin, z_total, s, b
