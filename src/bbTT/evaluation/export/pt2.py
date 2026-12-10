from __future__ import annotations

import argparse
import dataclasses
import os
import pathlib
import sys
from collections.abc import Sequence

import torch

from bbTT.checkpoint.loading import rebuild_checkpoint_information
from bbTT.checkpoint.paths import CheckpointSource, ensemble_export_file_name, export_file_name, resolve_checkpoints
from bbTT.configs.full_config import FullConfig
from bbTT.models.utils.append_layers import (
    ACTIVATION_CHOICE,
    HEAD_CHOICE,
    AddActFnToModel,
    MeanEnsemble,
    SelectHead,
)
from bbTT.monitoring.logger.logger import get_logger

logger_inst = get_logger(__name__)


def select_output(
    model_inst: torch.nn.Module,
    head: HEAD_CHOICE,
    add_activation: ACTIVATION_CHOICE,
) -> torch.nn.Module:
    """
    Wrap *model_inst* so its forward returns what the export should return.

    The model's forward returns logits; the wrapped model returns the selected *head* (see BaseModel.HEADS).
    An extra activation can be wrapped on top of that head (*add_activation*), which only makes sense on the
    "logits" head. Stacking it on an activated head is allowed, but logged as warning since it is rarely intended.

    Args:
        model_inst (torch.nn.Module): PyTorch model instance whose forward returns logits.
        head (HEAD_CHOICE): Head the wrapped model returns.
        add_activation (ACTIVATION_CHOICE): Extra activation applied on top of the selected head, "identity" adds nothing.

    Returns:
        torch.nn.Module: The wrapped model.
    """
    if head != "logits" and add_activation != "identity":
        logger_inst.warning(
            f"Head {head!r} is already activated, adding another activation on top: {add_activation}. "
            "This may lead to unexpected results."
            )

    model_inst = SelectHead(model_inst, head)

    if add_activation != "identity":
        model_inst = AddActFnToModel(model_inst, add_activation)
    return model_inst


def save_pt2(model_inst: torch.nn.Module, file_name: str, base_dir: str | None = None) -> pathlib.Path:
    """
    Export *model_inst* to pt2 format with dynamic batch dimension and store it as ``<base_dir>/<file_name>``.

    Args:
        model_inst (torch.nn.Module): Model whose forward takes the categorical and the continuous inputs and
            that knows its ``categorical_features`` and ``continuous_features``. A model with physics parameters
            (e.g. kappa lambda, ``num_physics_parameters`` > 0) gets them as third input.
        file_name (str): Name of the exported file, see ``bbTT.checkpoint.paths``.
        base_dir (str | None, optional): Directory where model is stored, if None take from MODELS_DIR environment. Defaults to None.

    Returns:
        pathlib.Path: Path to exported pt2 model.
    """
    # by default set CPU device, to enable most compatible export.
    DEVICE = torch.device("cpu")

    # prepare model_inst
    model_inst = model_inst.to(DEVICE)
    model_inst = model_inst.eval()

    # prepare model input signature, which requires the exact shape - using dummy inputs
    num_cat = len(model_inst.categorical_features)
    num_cont = len(model_inst.continuous_features)

    # HINT: batch size 1 is an edge case and overwrites dynamic batch size
    # batch size is set to 2 instead to prevent this.
    categorical_input = torch.zeros(2, num_cat).to(torch.int32).to(DEVICE)
    continuous_inputs = torch.zeros(2, num_cont).to(torch.float32).to(DEVICE)

    # specify the ranges of dimension so that the safeguard for export is statist
    dim = torch.export.Dim("batch", min = 2, max = 1_000_000)
    dynamic_shapes = {
        "categorical_inputs": {0: dim, 1: categorical_input.shape[-1]},
        "continuous_inputs": {0: dim, 1: continuous_inputs.shape[-1]},
    }
    inputs = (categorical_input, continuous_inputs)

    # networks with physics parameters (e.g. kappa lambda) get them as third input
    num_physics = getattr(model_inst, "num_physics_parameters", 0)
    if num_physics:
        physics_parameters = torch.zeros(2, num_physics).to(torch.float32).to(DEVICE)
        dynamic_shapes["physics_parameters"] = {0: dim, 1: num_physics}
        inputs = (*inputs, physics_parameters)

    # do actual export and saving
    exp = torch.export.export(
        model_inst,
        args=inputs,
        dynamic_shapes=dynamic_shapes,
    )

    if base_dir is None:
        base_dir = os.environ["MODELS_DIR"]

    dst = pathlib.Path(base_dir) / file_name
    torch.export.save(exp,dst)
    return dst


def export_pt2(
    model_inst: torch.nn.Module,
    name: str,
    fold: int | str,
    seed: int | str,
    base_dir: str | None = None,
    head: HEAD_CHOICE = "probabilities",
    add_activation: ACTIVATION_CHOICE = "identity",
    last: bool = False,
) -> pathlib.Path:
    """
    Takes *model_inst* and export it to pt2 format, with dynamic batch dimension.
    The exported model is stored as ``<base_dir>/<name>_fold<fold>_seed<seed>.pt2``, with *last* as ``..._seed<seed>_last.pt2``.

    The exported graph returns the selected *head*, optionally with *add_activation* on top, see :func:`select_output`.

    Args:
        model_inst (torch.nn.Module): PyTorch model instance, no path.
        name (str): Name of the model, used to name the result.
        fold (int | str): Current fold of the model. Is part of the naming scheme
        seed (int | str): Seed the model was trained with. Is part of the naming scheme
        base_dir (str | None, optional): Directory where model is stored, if None take from MODELS_DIR environment. Defaults to None.
        head (HEAD_CHOICE, optional): Head the exported model returns. Defaults to "probabilities".
        add_activation (ACTIVATION_CHOICE, optional): Extra activation applied on top of the selected head, "identity" adds nothing.
            Defaults to "identity".
        last (bool, optional): The model comes from a "last" checkpoint, the export is named after it. Defaults to False.
    Returns:
        pathlib.Path: Path to exported pt2 model.
    """
    model_inst = select_output(model_inst, head=head, add_activation=add_activation)
    return save_pt2(model_inst, file_name=export_file_name(name, fold, seed, last), base_dir=base_dir)


def export_ensemble_pt2(
    model_insts: Sequence[torch.nn.Module],
    name: str,
    fold: int | str,
    seeds: Sequence[int],
    base_dir: str | None = None,
    head: HEAD_CHOICE = "probabilities",
    add_activation: ACTIVATION_CHOICE = "identity",
    last: bool = False,
) -> pathlib.Path:
    """
    Export the members of one fold as one pt2 model that returns the mean of their outputs.
    The exported model is stored as ``<base_dir>/<name>_fold<fold>_seeds<a>-<b>-....pt2``.

    Every member returns the selected *head* (see :func:`select_output`), the mean over the members is the
    last step of the exported forward (see ``MeanEnsemble``). Inputs and output shape are the ones of a
    single model, so the consumer does not see a difference.

    The mean is meant for the "probabilities" head: probabilities are bounded and the mean is again a
    probability. Other outputs (logits) have no fixed scale, a single member with large values dominates
    their mean. This is allowed, but logged as warning.

    Args:
        model_insts (Sequence[torch.nn.Module]): The members, PyTorch model instances of one fold.
        name (str): Name of the training, used to name the result.
        fold (int | str): Fold of the members. Is part of the naming scheme
        seeds (Sequence[int]): Seeds of the members, in the order of *model_insts*. Are part of the naming scheme
        base_dir (str | None, optional): Directory where model is stored, if None take from MODELS_DIR environment. Defaults to None.
        head (HEAD_CHOICE, optional): Head every member returns. Defaults to "probabilities".
        add_activation (ACTIVATION_CHOICE, optional): Extra activation applied on top of the selected head of
            every member, "identity" adds nothing. Defaults to "identity".
        last (bool, optional): The members come from "last" checkpoints, the export is named after it. Defaults to False.

    Returns:
        pathlib.Path: Path to exported pt2 model.
    """
    if head != "probabilities" or add_activation != "identity":
        logger_inst.warning(
            f"The ensemble takes the mean over head {head!r} with activation {add_activation!r}. The mean is "
            "meant for the plain 'probabilities' head, on unbounded outputs it is dominated by single members."
        )

    member_insts = [select_output(model_inst, head=head, add_activation=add_activation) for model_inst in model_insts]
    ensemble_inst = MeanEnsemble(member_insts)
    return save_pt2(ensemble_inst, file_name=ensemble_export_file_name(name, fold, seeds, last), base_dir=base_dir)


@dataclasses.dataclass
class EnsembleMember:
    """
    One loaded checkpoint that becomes a member of an ensemble.

    Args:
        source (CheckpointSource): Where the checkpoint was loaded from.
        model_inst (torch.nn.Module): Model with the checkpoint weights.
        full_config (FullConfig): Config the member was trained with.
        seed (int): Seed the member was trained with.
    """

    source: CheckpointSource
    model_inst: torch.nn.Module
    full_config: FullConfig
    seed: int


def check_ensemble_members(fold: int, members: Sequence[EnsembleMember]) -> None:
    """
    Make sure the members of one fold can be averaged: there are several of them, and every member was
    trained on the same folds and returns the same nodes in the same order.

    Args:
        fold (int): Fold of the members, for the messages.
        members (Sequence[EnsembleMember]): Members of the fold.

    Raises:
        ValueError: If there are less than two different seeds, or the members differ in the training name,
            the number of folds or the target map.
    """
    seeds = [member.seed for member in members]
    if len(set(seeds)) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError(f"fold {fold}: an ensemble needs at least two different seeds, got {seeds}")

    reference = members[0]
    for member in members[1:]:
        differences = {
            # another name means another training, its members do not belong into this ensemble
            "training name": (reference.source.name, member.source.name),
            # another k_fold means another test fold: the ensemble would be evaluated on events a member was trained on
            "k_fold": (reference.full_config.training_config.k_fold, member.full_config.training_config.k_fold),
            # another target map means another meaning or order of the output nodes
            "target_map": (reference.full_config.dataset_config.target_map, member.full_config.dataset_config.target_map),
        }
        for what, (expected, found) in differences.items():
            if expected != found:
                raise ValueError(
                    f"fold {fold}: {member.source.path.name} and {reference.source.path.name} cannot be averaged, "
                    f"they differ in {what}: {found!r} vs {expected!r}"
                )


def run_ensemble(sources: Sequence[CheckpointSource], args: argparse.Namespace) -> None:
    """
    Export one ensemble per fold from the given checkpoints.

    Args:
        sources (Sequence[CheckpointSource]): Checkpoints as resolved by ``paths.resolve_checkpoints``.
        args (argparse.Namespace): Arguments of ``bbTT.tools.export.build_parser``.

    Raises:
        ValueError: If the members of a fold cannot be averaged, see :func:`check_ensemble_members`.
    """
    # grouped by the fold the checkpoint itself reports, in the order the folds were given
    members_by_fold: dict[int, list[EnsembleMember]] = {}
    for source in sources:
        model_inst, full_config, fold, seed = rebuild_checkpoint_information(source)
        members_by_fold.setdefault(fold, []).append(
            EnsembleMember(source=source, model_inst=model_inst, full_config=full_config, seed=seed)
        )

    # all folds are checked before the first one is written, so a bad fold does not leave half an export behind
    for fold, members in members_by_fold.items():
        check_ensemble_members(fold, members)

    for fold, members in members_by_fold.items():
        seeds = [member.seed for member in members]
        logger_inst.info(f"Export ensemble of fold {fold} with seeds {seeds}")
        dst = export_ensemble_pt2(
            [member.model_inst for member in members],
            name=members[0].source.name,
            fold=fold,
            seeds=seeds,
            head=args.head,
            add_activation=args.add_activation,
            # --ensemble only takes a training name, so all members are best or all are last checkpoints
            last=members[0].source.last,
        )
        logger_inst.info(f"Exported ensemble of fold {fold} to {dst}")


def run_pt2(pt2_path: str, cat: torch.tensor, cont: torch.tensor, phys: torch.tensor | None = None) -> torch.tensor:
    """
    Run a given model stored at *pt2_path* with *cat* and *cont* tensors.
    This is a method to check if exporting the model resulted in same results.

    Args:
        pt2_path (str): Path to Pt2 file.
        cat (torch.tensor): Tensor with categorical features.
        cont (torch.tensor): Tensor with continuous features.
        phys (torch.tensor, optional): Tensor with physics parameters, only for networks with physics parameters.

    Returns:
        torch.tensor: Tensor with model output.
    """
    exp = torch.export.load(pt2_path)
    inputs = (cat, cont) if phys is None else (cat, cont, phys)
    scores = exp.module()(*inputs)
    return scores


def compare_pt2_with_original(
    pt2_path: str,
    original_model: torch.nn.Module,
    cat: torch.tensor,
    cont: torch.tensor,
    phys: torch.tensor | None = None,
    atol: float = 1e-6,
) -> bool:
    """
    Compare the output of a pt2 model with the output of the original model for given *cat*, *cont* and *phys* tensors. Returns True if outputs are close within given *atol*, False otherwise.
    """
    pt2_output = run_pt2(pt2_path, cat, cont, phys)
    original_output = original_model(cat, cont, phys)
    return torch.allclose(pt2_output, original_output, atol=atol)


def run(args: argparse.Namespace) -> int:
    """
    Run ``bbtt-export`` with already parsed arguments: export the checkpoints of the given folds and seeds to .pt2,
    one file per checkpoint or with ``--ensemble`` one file per fold.
    The tool parses before it imports this module, so the help and argument errors do not wait for torch.

    Args:
        args (argparse.Namespace): Arguments of ``bbTT.tools.export.build_parser``.

    Returns:
        int: Exit code, 0 on success.
    """
    # the tool has checked the torch release (EXPORT_TORCH_VERSION), the log keeps the pair visible per export
    logger_inst.info(f"Export with python {sys.executable} and torch {torch.__version__}")
    # one checkpoint file per pair of fold and seed of a training name, or the one given file
    sources = resolve_checkpoints(args.path, args.fold, args.seed, last=args.last_checkpoint)
    if args.ensemble:
        run_ensemble(sources, args)
        return 0

    for source in sources:
        model_inst, _, fold, seed = rebuild_checkpoint_information(source)
        logger_inst.info(f"Export fold {fold}, seed {seed} with model checkpoint from {source.path}")

        # the export is named like its checkpoint: <name>_fold<k>_seed<s>.pt2, or ..._last.pt2
        dst = export_pt2(
            model_inst,
            name=source.name,
            fold=fold,
            seed=seed,
            head=args.head,
            add_activation=args.add_activation,
            last=source.last,
        )
        logger_inst.info(f"Exported fold {fold}, seed {seed} to {dst}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """
    Entry point of ``python -m bbTT.evaluation.export.pt2``, the same as ``bbtt-export``: parse the arguments,
    check the torch release (``EXPORT_TORCH_VERSION``) and call :func:`run`.

    Args:
        argv (list[str] | None): Arguments without the program name, ``None`` reads ``sys.argv``;
            an empty list prints the help and does nothing (convention of the bbtt-* tools).

    Returns:
        int: Exit code, 0 on success.
    """
    from bbTT.tools.export import main as tool_main  # the tool parses, checks and reports argument errors

    return tool_main(argv)


if __name__ == "__main__":
    sys.exit(main())
