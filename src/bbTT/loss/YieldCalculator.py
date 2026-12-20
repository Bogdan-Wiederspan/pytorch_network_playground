from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from bbTT.data_handling.sampling.sampler import ProcessSampler


class YieldCalculator:
    def __init__(self, sampler_inst: ProcessSampler) -> None:
        """
        The YieldCalculator does two things:
        1. Calculation of the signal and background yield.
        2. Calculate the transfer factor which moves the yield of a batch to the evaluation space.

        The first happens in _compute_yield, signal_yield, background_yield_combined and background_yield_per_type.
        The second happens in _compute_transfer_factor, which is called by _compute_yield.

        All constants are taken from the sampler instance: the evaluation weight per process type and the target map.
        Which events are given is decided by the loop. A training loop gives an oversampled batch, a full pass gives a whole split.

        Args:
            sampler_inst (ProcessSampler): The sampler instance that is involved
        """
        # weight of the evaluation phase space per process type, summed over all events of the process (all splits)
        self.eval_weights: dict[str, torch.Tensor] = sampler_inst.weights_aggregator_inst("product", "evaluation")

        # node of every process type in the one hot truth, ex. {"hh": 0, "tt": 1, "dy": 2}
        self.target_map: dict[str, int] = sampler_inst.target_map

        # hh is the signal, every other process type is background
        self.signal_types: tuple[str, ...] = ("hh",)
        self.background_types: tuple[str, ...] = tuple(name for name in self.target_map if name not in self.signal_types)

    def _compute_transfer_factor(self, event_weight: torch.Tensor, process_types: tuple[str, ...]) -> torch.Tensor:
        """
        Calculate the Transfer Factor which moves the yield of the given events to the total evaluation space.
        The transfer factor is the weight of the evaluation space divided by the weight of the given events.

        The weight of the given events is always the sum of *event_weight*.
        If given events are a batch in training mode then the transfer factor moves the yield of the oversampling batch to the evaluation space.
        If given events are a whole split in a full pass then the transfer factor moves the yield of the split to the evaluation space.

        For both cases, the weight of the evaluation space is the sum over all events of the process, it is a constant.
        Using this factor the yields of a batch and of a full pass lie on the same scale.

        Args:
            event_weight (torch.Tensor): Filtered weight of the events of *process_types*, shape [event]
            process_types (tuple[str, ...]): Process types the events belong to, ex. ("hh",) or ("dy", "tt").
                With more than one type they share this one factor.

        Returns:
            torch.Tensor: Transfer weight factor to describe movement from the given events to evaluation space.

        """
        # ---- weight of the given events ----
        # this is a batch in training mode and a whole split in a full pass

        # HINT: the sum is taken from the given events and not from a stored constant
        # the same loss instance runs the full pass over the training AND over the validation split
        # ex. train_ratio 0.75: the training split has 3 times the weight of the validation split
        batch_yield = torch.sum(event_weight)

        # ---- weight of the evaluation space ----
        # this is the total weight of the evaluation space, so over all events of the process and not only a batch
        # it is the same constant for a batch and for a full pass, summed over the given process types

        # HINT: the events of a batch that lie inside the evaluation space are NOT the evaluation space
        # their weight is only the share of the batch inside it, the yield would stay on the scale of a batch
        eval_yield = sum(self.eval_weights[name] for name in process_types)

        return eval_yield / batch_yield

    def _compute_yield(
        self,
        prediction: torch.Tensor,
        truth: torch.Tensor,
        event_weight: torch.Tensor,
        process_types: tuple[str, ...],
    ) -> torch.Tensor:
        """
        Computes the yield of the events that belong to *process_types*.
        The yield is the weighted prediction, summed over the events and moved to the evaluation space.
        All given types are summed first and then moved with one transfer factor.

        Args:
            prediction (torch.Tensor): Prediction of the signal node, shape [bin, event] or [event]
            truth (torch.Tensor): One hot truth of all nodes, shape [event, node]
            event_weight (torch.Tensor): Product of all weights per event, shape [event]
            process_types (tuple[str, ...]): Process types whose events are selected, ex. ("hh",) or ("dy", "tt").

        Returns:
            torch.Tensor: Yield per bin, shape [bin]. A scalar for a prediction without bins.
        """
        # select all event weight of given process types, ex ("hh",) or ("dy", "tt")
        columns = [self.target_map[name] for name in process_types]
        selector = truth[..., columns].sum(dim=-1)
        selected_weight = selector * event_weight

        # yield of batch of process type
        weighted_prediction = prediction * selected_weight

        # transfer factor to move the yield of the batch to the evaluation space
        transfer_factor = self._compute_transfer_factor(event_weight=selected_weight, process_types=process_types)
        reduced_prediction = weighted_prediction.sum(dim=-1)
        return transfer_factor * reduced_prediction

    def signal_yield(
        self,
        prediction: torch.Tensor,
        truth: torch.Tensor,
        event_weight: torch.Tensor,
    ) -> torch.Tensor:
        """
        Signal yield: the yield of all signal types, moved to the evaluation space with one transfer factor.

        Args:
            prediction (torch.Tensor): Prediction of the signal node, shape [bin, event] or [event]
            truth (torch.Tensor): One hot truth of all nodes, shape [event, node]
            event_weight (torch.Tensor): Product of all weights per event, shape [event]

        Returns:
            torch.Tensor: Signal yield per bin, shape [bin]. A scalar for a prediction without bins.
        """
        return self._compute_yield(
            prediction=prediction,
            truth=truth,
            event_weight=event_weight,
            process_types=self.signal_types,
        )

    def background_yield_combined(
        self,
        prediction: torch.Tensor,
        truth: torch.Tensor,
        event_weight: torch.Tensor,
    ) -> torch.Tensor:
        """
        Background yield of the OLD system: first sum over all background types, then transfer once.

        All background types share one transfer factor. The sum of the yield over the bins is the evaluation
        weight of the whole background. Inside this sum every type keeps the share it has over ALL events,
        not the share it has inside the evaluation space.
        ex. over all events dy = 100 and tt = 10, inside the evaluation space dy = 2 and tt = 3:
        the common factor is 5 / 110, so the yield holds dy = 4.5 and tt = 0.45.

        HINT: not in use, see __call__. It is kept to compare both systems.

        Args:
            prediction (torch.Tensor): Prediction of the signal node, shape [bin, event] or [event]
            truth (torch.Tensor): One hot truth of all nodes, shape [event, node]
            event_weight (torch.Tensor): Product of all weights per event, shape [event]

        Returns:
            torch.Tensor: Background yield per bin, shape [bin]. A scalar for a prediction without bins.
        """
        return self._compute_yield(
            prediction=prediction,
            truth=truth,
            event_weight=event_weight,
            process_types=self.background_types,
        )

    def background_yield_per_type(
        self,
        prediction: torch.Tensor,
        truth: torch.Tensor,
        event_weight: torch.Tensor,
    ) -> torch.Tensor:
        """
        Background yield of the NEW system: first transfer every background type on its own, then sum.

        Every background type has its own transfer factor, so it carries exactly its own weight of the
        evaluation space. The sum of the yield over the bins is the same as in background_yield_combined,
        only the share of every type inside this sum differs.
        ex. over all events dy = 100 and tt = 10, inside the evaluation space dy = 2 and tt = 3:
        the factors are 2 / 100 and 3 / 10, so the yield holds dy = 2 and tt = 3.

        Both systems give the same yield, if every type has the same share inside the evaluation space.

        Args:
            prediction (torch.Tensor): Prediction of the signal node, shape [bin, event] or [event]
            truth (torch.Tensor): One hot truth of all nodes, shape [event, node]
            event_weight (torch.Tensor): Product of all weights per event, shape [event]

        Returns:
            torch.Tensor: Background yield per bin, shape [bin]. A scalar for a prediction without bins.
        """
        # HINT: a type without any event in the given events has the weight 0, its transfer factor is then 0 / 0
        # the yield becomes nan and SignalEfficiency stops with "non finite significance"
        yield_per_type = [
            self._compute_yield(
                prediction=prediction,
                truth=truth,
                event_weight=event_weight,
                process_types=(name,),
            )
            for name in self.background_types
        ]
        return sum(yield_per_type)

    def __call__(
        self,
        prediction: torch.Tensor,
        truth: torch.Tensor,
        event_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        signal_yield_with_transfer_factor = self.signal_yield(
            prediction=prediction,
            truth=truth,
            event_weight=event_weight,
        )

        # TODO check which system is correct, talk with Marcel over this
        # HINT: two systems exist for the background, this line decides which one is used
        # background_yield_per_type: every type is moved to its own weight of the evaluation space (in use)
        # background_yield_combined: all types share one transfer factor (old system)
        background_yield_with_transfer_factor = self.background_yield_per_type(
            prediction=prediction,
            truth=truth,
            event_weight=event_weight,
        )
        return signal_yield_with_transfer_factor, background_yield_with_transfer_factor
