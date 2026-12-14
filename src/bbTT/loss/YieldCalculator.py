from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from bbTT.data_handling.sampling.sampler import ProcessSampler


class YieldCalculator:
    def __init__(self, sampler_inst: ProcessSampler, training: bool = True) -> None:
        # HINT: training changes nothing anymore, a batch and a full pass use the same transfer factor
        self.training = training
        self.total_product_of_weights = sampler_inst.weights_aggregator_inst("product", "whole")
        # weight of the evaluation phase space per process type, summed over all events of the process (all splits)
        self.eval_weights: dict[str, torch.Tensor] = sampler_inst.weights_aggregator_inst("product", "evaluation")

    def _compute_transfer_factor(self, event_weight: torch.Tensor, is_signal: bool) -> torch.Tensor:
        """
        Calculate the Transfer Factor which moves the yield of the given events to the total evaluation space.
        It is the weight of the evaluation space divided by the weight of the given events.
        The weight of the given events is always the sum of *event_weight*.
        The given events are a batch in training and a whole split (training or validation) in a full pass.
        The weight of the evaluation space is the sum over all events of the process, it is the same in both cases.
        With this factor the yields of a batch and of a full pass lie on the same scale.

        Args:
            event_weight (torch.Tensor): Filtered weight for Signal or Background, shape [event]
            is_signal (bool): Flag to indicate if event belongs to signal node or not.

        Returns:
            torch.Tensor: Transfer weight factor to describe movement from the given events to evaluation space.

        """
        # ---- weight of the given events ----
        # this is a batch in training mode and a whole split in a full pass
        # HINT: the same loss instance runs the full pass over the training AND over the validation split
        # a stored sum of one split is wrong for the other split, so the sum is taken from the events
        # ex. train_ratio 0.75: the training split has 3 times the weight of the validation split
        # with the validation sum the yields of the training pass were 3 times too large
        batch_yield = torch.sum(event_weight)  # term 2

        # ---- weight of the evaluation space ----
        # this is the total weight of the evaluation space, so over all events of the process and not only a batch
        # it is the same constant for a batch and for a full pass, where s is hh and b is dy + tt
        # HINT: the evaluation weight of the batch itself is NOT the weight of the evaluation space
        # "sum(event_weight * evaluation_mask) / batch_yield" is only the share of the batch that lies inside it
        # the yield then stays a sum over the batch and never reaches the scale of the whole space
        # ex. batch size 2048 and nothing separated yet: the batch gave Z = 0.015, the full pass gave Z = 0.122
        if is_signal:
            eval_yield = self.eval_weights["hh"]  # term 3
        else:
            eval_yield = self.eval_weights["dy"] + self.eval_weights["tt"]  # term 3

        return eval_yield / batch_yield

    def compute_yield(
        self,
        prediction: torch.Tensor,
        truth: torch.Tensor,
        event_weight: torch.Tensor,
        evaluation_mask: torch.Tensor,
        is_signal: bool,
    ) -> torch.Tensor:
        """
        Computes s or b yield depending on if *is_signal* is set true or false.
        The yield is the weighted prediction, summed over the events and moved to the evaluation space.

        Args:
            prediction (torch.Tensor): Prediction of the signal node, shape [bin, event] or [event]
            truth (torch.Tensor): Truth of the signal node, 1 for signal and 0 for background, shape [event]
            event_weight (torch.Tensor): Product of all weights per event, shape [event]
            evaluation_mask (torch.Tensor): Mask to describe evaluation events, shape [event]. Not used anymore,
                the weight of the evaluation space is a constant, see _compute_transfer_factor.
            is_signal (bool): Flag to indicate if the signal or the background yield is computed.

        Returns:
            torch.Tensor: Yield per bin, shape [bin]. A scalar for a prediction without bins.
        """

        if is_signal:
            selector = truth
        else:
            selector = 1 - truth

        selected_weight = selector * event_weight
        weighted_prediction = prediction * selected_weight

        transfer_factor = self._compute_transfer_factor(event_weight=selected_weight, is_signal=is_signal)
        reduced_prediction = weighted_prediction.sum(dim=-1)
        return transfer_factor * reduced_prediction

    def signal_yield(
        self,
        prediction: torch.Tensor,
        truth: torch.Tensor,
        event_weight: torch.Tensor,
        evaluation_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.compute_yield(
            prediction=prediction,
            truth=truth,
            event_weight=event_weight,
            evaluation_mask=evaluation_mask,
            is_signal=True,
        )

    def background_yield(
        self,
        prediction: torch.Tensor,
        truth: torch.Tensor,
        event_weight: torch.Tensor,
        evaluation_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.compute_yield(
            prediction=prediction,
            truth=truth,
            event_weight=event_weight,
            evaluation_mask=evaluation_mask,
            is_signal=False,
        )

    def __call__(self, prediction, truth, event_weight, evaluation_mask):
        s = self.signal_yield(
            prediction=prediction,
            truth=truth,
            event_weight=event_weight,
            evaluation_mask=evaluation_mask,
        )
        b = self.background_yield(
            prediction=prediction,
            truth=truth,
            event_weight=event_weight,
            evaluation_mask=evaluation_mask,
        )
        return s, b
