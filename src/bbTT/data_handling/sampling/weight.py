from dataclasses import dataclass

import torch


@dataclass
class WeightStatistics:
    """
    Typed replacement for the old nested
    {"normalization_weights": {"whole_sum": ...}, "product_of_weights": {...}} dict.
    Produced by WeightAggregator, consumed by Process / ProcessSampler.
    """

    normalization_whole_sum: torch.Tensor
    normalization_training_sum: torch.Tensor
    normalization_validation_sum: torch.Tensor
    normalization_test_sum: torch.Tensor
    normalization_evaluation_sum: torch.Tensor

    product_whole_sum: torch.Tensor
    product_training_sum: torch.Tensor
    product_validation_sum: torch.Tensor
    product_test_sum: torch.Tensor
    product_evaluation_sum: torch.Tensor

    @property
    def per_event_norm(self) -> float:
        """Total normalization weight of the whole process (scalar)."""
        return self.normalization_whole_sum.item()


class WeightAggregator:
    """
    Accumulates and aggregates process weights from events.
    Process type is always read from uid[0] — never re-derived from process_id.
    """

    _PHASES = ("training", "validation", "test")

    def __init__(self, training_events: dict, validation_events: dict, test_events: dict):
        """
        Args:
            training_events (dict): {uid: {column: tensor}} of the training split.
            validation_events (dict): {uid: {column: tensor}} of the validation split.
            test_events (dict): {uid: {column: tensor}} of the test fold.

        Every uid needs the columns "normalization_weights", "product_of_weights" and "evaluation_mask".
        The three splits together are all events of the process, so "whole" and "evaluation" include the test fold.
        """
        phase_events = dict(zip(self._PHASES, (training_events, validation_events, test_events)))
        self.weights: dict[tuple[str, str], WeightStatistics] = self._calculate_process_weights(phase_events)

    def _calculate_process_weights(self, phase_events: dict[str, dict]) -> dict[tuple[str, str], WeightStatistics]:
        weights = {}
        # a uid does not have to be in every phase, ex. a small process without events in the test fold
        uids = dict.fromkeys(uid for events in phase_events.values() for uid in events)
        for uid in uids:
            sums = {}
            for kind, column in (("normalization", "normalization_weights"), ("product", "product_of_weights")):
                whole_sum, evaluation_sum = torch.tensor(0.0), torch.tensor(0.0)
                for phase, events in phase_events.items():
                    # a missing phase counts as zero
                    phase_sum = torch.tensor(0.0)
                    if uid in events:
                        weight = events[uid][column]
                        phase_sum = weight.sum()
                        evaluation_sum = evaluation_sum + weight[events[uid]["evaluation_mask"]].sum()
                    sums[f"{kind}_{phase}_sum"] = phase_sum
                    whole_sum = whole_sum + phase_sum
                sums[f"{kind}_whole_sum"] = whole_sum
                sums[f"{kind}_evaluation_sum"] = evaluation_sum
            weights[uid] = WeightStatistics(**sums)
        return weights

    def sum_by_process_type(self, weight_kind: str, phase: str = "whole") -> dict[str, torch.Tensor]:
        """
        Replaces process_weights_sum_from_nested_weight + calculate_summary_statistics_from_process_weights.
        weight_kind: "normalization" or "product"
        phase: "whole", "training", "validation", "test", or "evaluation"
        Groups by uid[0] (the real process_type) instead of guessing from pid.
        """
        field_name = f"{weight_kind}_{phase}_sum"
        totals: dict[str, torch.Tensor] = {}
        for uid, stats in self.weights.items():
            process_type = uid[0]
            value = getattr(stats, field_name)
            totals[process_type] = totals.get(process_type, torch.tensor(0.0)) + value
        return totals

    def __call__(self, weight_kind: str, phase: str = "whole") -> dict[str, torch.Tensor]:
        return self.sum_by_process_type(weight_kind, phase)
