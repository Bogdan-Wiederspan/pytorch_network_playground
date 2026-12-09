from __future__ import annotations

from collections.abc import Sequence
from typing import Callable, Literal

import torch

HEAD_CHOICE = Literal["logits", "probabilities", "binned"]


class SelectHead(torch.nn.Module):
    """
    Wraps a model so its forward returns one named head instead of the logits.
    Used for export and evaluation, where a single tensor output is wanted (e.g. torch.export).
    """

    def __init__(self, model: torch.nn.Module, head: HEAD_CHOICE, *args, **kwargs):
        """
        Args:
            model (torch.nn.Module): Model whose forward returns logits and that declares ``HEADS``.
            head (HEAD_CHOICE): Name of the head to return, must be in ``model.HEADS``.

        Raises:
            ValueError: If *model* does not offer *head*.
        """
        super().__init__(*args, **kwargs)
        if head not in model.HEADS:
            raise ValueError(f"Model {type(model).__name__} has no head {head!r}, available heads: {model.HEADS}")
        self.model = model
        self.head = head
        self.categorical_features = model.categorical_features
        self.continuous_features = model.continuous_features
        self.num_physics_parameters = model.num_physics_parameters

    def forward(
        self,
        categorical_inputs: torch.Tensor,
        continuous_inputs: torch.Tensor,
        physics_parameters: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits = self.model(categorical_inputs, continuous_inputs, physics_parameters)
        return self.model.head(self.head, logits)



class MeanEnsemble(torch.nn.Module):
    """
    Wraps several models into one whose forward returns the mean of their outputs.
    Used for the export of an ensemble: the members are the trainings of one fold with different seeds, and
    the consumer sees one model with the usual inputs and the usual output shape.

    Every member is called with the same raw inputs and keeps its own preprocessing (e.g. standardization),
    which is part of the member. The mean is the last step of the forward, taken over the member outputs as
    they are, so the members should return a bounded quantity (probabilities); see ``export_ensemble_pt2``.
    """

    def __init__(self, member_insts: Sequence[torch.nn.Module], *args, **kwargs):
        """
        Args:
            member_insts (Sequence[torch.nn.Module]): Models with the same input features and the same output
                shape, e.g. ``SelectHead`` wrapped models of one fold.

        Raises:
            ValueError: If no member is given, or the members do not expect the same input features or the same
                number of physics parameters.
        """
        super().__init__(*args, **kwargs)
        if not member_insts:
            raise ValueError("An ensemble needs at least one member")

        # the members are fed the same tensors, so they must agree on which column is which feature
        self.categorical_features = member_insts[0].categorical_features
        self.continuous_features = member_insts[0].continuous_features
        self.num_physics_parameters = member_insts[0].num_physics_parameters
        for index, member_inst in enumerate(member_insts[1:], start=1):
            for kind in ("categorical_features", "continuous_features"):
                if list(getattr(member_inst, kind)) != list(getattr(self, kind)):
                    raise ValueError(f"Ensemble member {index} expects other {kind} than member 0")
            if member_inst.num_physics_parameters != self.num_physics_parameters:
                raise ValueError(f"Ensemble member {index} expects another number of physics parameters than member 0")

        self.member_insts = torch.nn.ModuleList(member_insts)

    def forward(
        self,
        categorical_inputs: torch.Tensor,
        continuous_inputs: torch.Tensor,
        physics_parameters: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # [member, event, node] -> [event, node]
        member_outputs = [
            member_inst(categorical_inputs, continuous_inputs, physics_parameters) for member_inst in self.member_insts
        ]
        return torch.stack(member_outputs, dim=0).mean(dim=0)


class AddBinningLayer(torch.nn.Module):
    def __init__(self, model, binning_cls, kernel_cls, kernel_cfg, binning_edges, signal_cls=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.unbinned_model = model
        self.binning_layer = binning_cls(
            init_edges=binning_edges,
            kernel_cls=kernel_cls,
            kernel_cfg=kernel_cfg,
        )
        self.signal_cls = ... if signal_cls is None else signal_cls  # used for class slicing

    def forward(self, categorical_inputs, continuous_inputs, physics_parameters=None):
        x = self.unbinned_model(categorical_inputs, continuous_inputs, physics_parameters)[
            :, self.signal_cls
        ]  # normal prediction as probabilities
        x = self.binning_layer(x)
        return x


ACTIVATION_CHOICE = Literal["sigmoid", "softmax", "identity"]

class AddActFnToModel(torch.nn.Module):
    def __init__(self, model, act_fn, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model = model

        self.act_func = self.activation_layer(act_fn)
        self.categorical_features = model.categorical_features
        self.continuous_features = model.continuous_features
        self.num_physics_parameters = model.num_physics_parameters

    @staticmethod
    def activation_layer(name: ACTIVATION_CHOICE) -> torch.nn.Module:
        """
        Build the activation layer that belongs to *name*.

        Args:
            name (ACTIVATION_CHOICE): One of "sigmoid", "softmax" or "identity".

        Returns:
            torch.nn.Module: Fresh instance of the activation layer, softmax acts on the last dimension.

        Raises:
            KeyError: If *name* is not a known activation.
        """
        choices: dict[str, Callable[[], torch.nn.Module]] = {
            "sigmoid": torch.nn.Sigmoid,
            "softmax": lambda: torch.nn.Softmax(dim=-1),
            "identity": torch.nn.Identity,
        }
        return choices[name]()


    def forward(
        self,
        categorical_inputs: torch.Tensor,
        continuous_inputs: torch.Tensor,
        physics_parameters: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.model(categorical_inputs, continuous_inputs, physics_parameters)
        x = self.act_func(x)
        return x
