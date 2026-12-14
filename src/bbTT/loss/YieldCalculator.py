from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from bbTT.data_handling.sampling.sampler import ProcessSampler


class YieldCalculator:
    def __init__(self, sampler_inst: ProcessSampler, training: bool = True) -> None:
        self.training = training
        self.total_product_of_weights = sampler_inst.weights_aggregator_inst("product", "whole")
        self.eval_weights = self._get_eval_weights(sampler_inst=sampler_inst)

    def _get_eval_weights(self, sampler_inst: ProcessSampler) -> dict[str, torch.Tensor] | None:
        """
        Weight of the evaluation phase space per process type, summed over all events of the process (all splits).

        Args:
            sampler_inst (ProcessSampler): Sampler that holds the weight sums of all processes.

        Returns:
            dict[str, torch.Tensor] | None: Process type -> weight inside the evaluation space, None in training mode.
        """
        if self.training:
            return None
        # a full pass goes over a whole split and not only over a batch
        # this information is stored in the sampler instance.
        return sampler_inst.weights_aggregator_inst("product", "evaluation")

    def _compute_transfer_factor(
        self, event_weight: torch.Tensor, evaluation_mask: torch.Tensor, is_signal: bool
    ) -> torch.Tensor:
        """
        Calculate the Transfer Factor which moves result from batch space to total evaluation space.
        It is the weight of the evaluation space divided by the weight of the given events.
        The weight of the given events is always the sum of *event_weight*.
        The weight of the evaluation space changes in training and evaluation mode.
        During Training it is calculated on batch base.
        During a full pass no batch exist, the given events are a whole split (training or validation).
        The weight of the evaluation space is then the sum over all events of the process.

        Args:
            event_weight (torch.Tensor): Filtered weight for Signal or Background, shape [event]
            evaluation_mask (torch.Tensor): Mask to describe evaluation events, shape [event]
            is_signal (bool): Flag to indicate if event belongs to signal node or not.

        Returns:
            torch.Tensor: Transfer weight factor to describe movement from batch to evaluation space.

        """
        # ---- weight of the given events ----
        # this is a batch in training mode and a whole split in a full pass
        # HINT: the same loss instance runs the full pass over the training AND over the validation split
        # a stored sum of one split is wrong for the other split, so the sum is taken from the events
        # ex. train_ratio 0.75: the training split has 3 times the weight of the validation split
        # with the validation sum the yields of the training pass were 3 times too large
        batch_yield = torch.sum(event_weight)  # term 2

        if self.training:
            # when in trainings mode, calculate the evaluation weight on batch base
            eval_yield = torch.sum(event_weight * evaluation_mask)  # term 3
        else:
            # a full pass stands for the whole evaluation space, not just a batch
            # these reduces the evaluation weight to constants, where s is hh and b is dy + tt
            if is_signal:
                eval_yield = self.eval_weights["hh"]
            else:
                eval_yield = self.eval_weights["dy"] + self.eval_weights["tt"]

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

        Args:
            prediction (torch.Tensor): _description_
            truth (torch.Tensor): _description_
            event_weight (torch.Tensor): _description_
            evaluation_mask (torch.Tensor): _description_
            is_signal (bool): _description_

        Returns:
            _type_: _description_
        """

        if is_signal:
            selector = truth
        else:
            selector = 1 - truth

        selected_weight = selector * event_weight
        weighted_prediction = prediction * selected_weight

        transfer_factor = self._compute_transfer_factor(
            event_weight=selected_weight, evaluation_mask=evaluation_mask, is_signal=is_signal
        )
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
