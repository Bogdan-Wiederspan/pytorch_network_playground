from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from bbTT.loss.YieldCalculator import YieldCalculator
from bbTT.monitoring import HookableMixin
from bbTT.statistics.asimov import asimov, asimov_no_background, asimov_small_signal_and_no_background

if TYPE_CHECKING:
    from bbTT.configs.loss_config import SignalEfficiencyLossConfig
    from bbTT.data_handling.sampling.sampler import ProcessSampler

asimov_functions = {
    "full": asimov,
    "no_unc": asimov_no_background,
    "approximation": asimov_small_signal_and_no_background,
}


class SignalEfficiency(HookableMixin, torch.nn.Module):
    def __init__(
        self,
        sampler_inst: ProcessSampler,
        device: torch.device,
        asimov_cfg: SignalEfficiencyLossConfig,
    ) -> None:
        """
        Loss built on the Asimov significance, see https://arxiv.org/abs/1806.00322.

        The loss does three things:
        1. Calculate the signal and background yield per bin, see YieldCalculator.
        2. Calculate the significance per bin with the formula chosen in *asimov_cfg*.
        3. Combine the bins to the total significance and return it with a minus sign.

        A batch and a full pass are calculated the same way.

        Args:
            sampler_inst (ProcessSampler): Sampler instance, it delivers the evaluation weights and the target map.
            device (torch.device): Device on which the tensors are placed.
            asimov_cfg (SignalEfficiencyLossConfig): Settings of the loss: formula, epsilons, background uncertainty and lower bound of the background.
        """
        super().__init__()
        self.yield_calculator = YieldCalculator(
            sampler_inst=sampler_inst,
        )

        self.target_map = sampler_inst.target_map

        self.asimov_name = asimov_cfg.asimov_mode
        self.asimov_fn = asimov_functions[self.asimov_name]
        self.uncertainty = asimov_cfg.background_uncertainty
        self.min_background_fraction = asimov_cfg.min_background_fraction
        self.asimov_epsilon = {
            "eps_log": asimov_cfg.epsilon_log,
            "eps_sqrt": asimov_cfg.epsilon_sqrt,
            "eps": asimov_cfg.epsilon_small_signal,
        }

        self.s_cls = self.target_map["hh"]  # definition of signal class
        self.device = device

    def _uncertainty(self, background_yield: torch.Tensor) -> float | torch.Tensor:
        """Uncertainty of the background yield: a constant from 1 on, below 1 relative to the yield plus 1."""
        if self.uncertainty >= 1:
            return self.uncertainty
        # TODO check if the "+ 1" is wanted, with the default 0 the uncertainty is 1 in every bin
        return self.uncertainty * background_yield + 1

    def stabilize(self, x: torch.Tensor, eps: float | torch.Tensor) -> torch.Tensor:
        """Limit *x* from below, every entry smaller than *eps* is set to *eps*."""
        return torch.clamp(x, min=eps)

    def loss(self, x: torch.Tensor) -> torch.Tensor:
        """
        Final Loss formulation.

        Args:
            x (torch.Tensor): Asimov significance per bin, shape [bin]

        Returns:
            torch.Tensor: Scalar loss value, the negative total significance
        """
        # 0 is unoptimal, - inf would be optimal for minimum problem
        return - self.total_asimov(x)

    def total_asimov(self, asimov_per_bin: torch.Tensor) -> torch.Tensor:
        """
        The total asimov is the square-root sum of all squared significances per bin

        Args:
            asimov_per_bin (torch.Tensor): Asimov Significance per bin, shape [bin]

        Returns:
            torch.Tensor: Scalar, the total Asimov over all bins
        """
        squared_asimov = torch.square(asimov_per_bin)
        total_asimov = squared_asimov.sum()
        return torch.sqrt(total_asimov)


    def monitored_gradient_names(self) -> list[str]:
        """The loss exposes no gradients for monitoring."""
        return []

    def monitored_tensor_names(self) -> list[str]:
        """Names of the tensors the loss exposes for monitoring, they are filled in forward."""
        return ["signal_yield", "background_yield", "binned_significance"]

    def forward(self, prediction: torch.Tensor, truth: torch.Tensor, product_of_weights: torch.Tensor) -> torch.Tensor:
        """
        Calculate the loss of the given events. The events are a batch in training and a whole split in a full pass.

        Args:
            prediction (torch.Tensor): Prediction of all nodes, shape [bin, event, node] or [event, node]
            truth (torch.Tensor): One hot truth of all nodes, shape [event, node]
            product_of_weights (torch.Tensor): Product of all weights per event, shape [event]

        Returns:
            torch.Tensor: Scalar loss value, the negative total significance

        Raises:
            RuntimeError: If the significance of a bin is not finite.
        """
        # prediction can be of shape [bin, event, node] or [event, node]
        # only signal node is necessary
        signal_node_prediction = prediction[..., self.s_cls]  # can be 2D or 1D

        # yield of signal and background per bin, already moved to the evaluation space
        # the yield calculator selects the events of every process type itself, so it gets the whole one hot truth
        signal_yield, background_yield = self.yield_calculator(
            prediction=signal_node_prediction,
            truth=truth,
            event_weight=product_of_weights,
        )

        # ---- lower bound of the background per bin ----
        # every bin gets at least a small share of the total background of this call
        # a bin with few events can have a background yield <= 0 from negative event weights
        # the significance of this bin is then nan (signal + background < 0) or far too large (signal + background close to 0)
        # the network would learn to push signal into such bins, although they are only a fluctuation
        # ex. total background = 5.26, fraction 1e-3: a bin with a background of -9e-4 is set to 5.26e-3
        # HINT: detach, the bound is a constant of this call and not a path for gradients
        min_background = self.min_background_fraction * background_yield.sum().detach()
        background_yield = self.stabilize(background_yield, min_background)

        significance = self.asimov_fn(
            s=signal_yield,
            b=background_yield,
            unc_b=self._uncertainty(background_yield),
            **self.asimov_epsilon,
        )
        self.monitor_tensor(name="binned_significance", tensor=significance)
        self.monitor_tensor(name="signal_yield", tensor=signal_yield)
        self.monitor_tensor(name="background_yield", tensor=background_yield)
        loss = self.loss(significance)
        if not torch.isfinite(significance).all():
            print(
                "signal_yield", signal_yield,
                "\nbackground_yield", background_yield,
                "\nnegative weights", (product_of_weights < 0).sum().item(),
            )
            raise RuntimeError("non finite significance")
        return loss
