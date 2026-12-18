from __future__ import annotations

# standard imports
import argparse
import logging
import sys
from typing import Callable, Literal

# package imports
import numpy as np
import torch

from bbTT.checkpoint.loading import rebuild_checkpoint_information
from bbTT.checkpoint.paths import member_name, resolve_checkpoints

# personal imports
from bbTT.data_handling import io
from bbTT.data_handling.io import era_merging
from bbTT.data_handling.loading.loader import TRANSLATOR_REGISTRY
from bbTT.data_handling.preprocessing import k_fold
from bbTT.models.utils.append_layers import HEAD_CHOICE
from bbTT.monitoring.logger.logger import get_logger

logger_inst = get_logger(__name__)


def last_fn_picker(last_fn: str) -> Callable[[torch.Tensor], torch.Tensor]:
    """
    Pick the activation function that is appended on the network output.

    Args:
        last_fn (str): One of "sigmoid", "softmax" or "identity".

    Returns:
        Callable[[torch.Tensor], torch.Tensor]: The activation function.

    Raises:
        KeyError: If ``last_fn`` is not a known activation name.
    """
    def sigmoid(x):
        return torch.sigmoid(x)

    def softmax(x):
        return torch.softmax(x, dim=-1)

    def identity(x):
        return x

    choices = {"sigmoid": sigmoid, "softmax": softmax, "identity": identity}
    return choices[last_fn]


def evaluate_model_on_fold(
    events: dict[torch.Tensor],
    model_inst: torch.nn.Module,
    full_config: Literal["DataClass"],
    fold: int,
    evaluate_on: str,
    head: HEAD_CHOICE = "probabilities",
    last_activation_fn: Literal["sigmoid", "softmax", "identity"] = "identity",
    batch_size=1,
) -> torch.tensor:
    """
    Function to evaluate the *events* of one *fold* with given *model_inst*.
    The configuration if handled by *full_config* and describes the network when it was trained.
    The *events* are already the split that is evaluated, see ``load_test_events`` and ``load_split_events``.

    Args:
        events (dict[torch.Tensor]): Events of the split *evaluate_on* of *fold*, {uid: {column: tensor}}.
        model_inst (torch.nn.Module): Loaded model instance, that is used to evaluate the data.
        full_config (Literal[&quot;DataClass&quot;]): Dataclass containing all other configs, is also located in the checkpoint and describes the network when it was trained.
        fold (int): Fold the *events* belong to. Careful: Network should match the fold it was trained on, no check is performed.
        evaluate_on (str): "test", "training" or "validation", the split the *events* hold. Only used for the status line.
        head (HEAD_CHOICE, optional): Head of the model that is evaluated, see BaseModel.HEADS. Defaults to "probabilities".
        last_activation_fn (Literal["sigmoid", "softmax", "identity"], optional): Extra activation on top of the
            selected head, only allowed on the "logits" head. Defaults to "identity".
        batch_size (int, optional): Events per model call. Defaults to 1.

    Raises:
        ValueError: When wrong value in evaluate_on is used, the model has no such head, or an extra activation
            is requested on an already activated head.

    Returns:
        torch.Tensor: Tensor with output scores of the network.
    """
    with torch.no_grad():
        model_inst.eval()

        # columns that are saved next to the scores
        columns_to_save = (
            "event_id",
            "normalization_weights",
            "product_of_weights",
            "evaluation_mask",
        )

        num_targets = len(full_config.dataset_config.target_map.values())
        last_fn = last_fn_picker(last_activation_fn)
        if head not in model_inst.HEADS:
            raise ValueError(f"Model {type(model_inst).__name__} has no head {head!r}, available: {model_inst.HEADS}")
        # an activation on top of an already activated head would silently produce wrong scores
        if head != "logits" and last_activation_fn != "identity":
            raise ValueError(
                f"Head {head!r} is already activated, but last_activation_fn='{last_activation_fn}' was requested. "
                "Use 'identity' or the 'logits' head to avoid a double activation."
            )

        # --- run model on the events ---
        dnn_scores = {fold: {}}

        # the status line counts events over all processes, the processes differ too much in size to count them
        # ex. ("dy", 51718) has 1.3 million events, ("dy", 51695) has 13
        num_events = sum(len(columns["event_id"]) for columns in events.values())
        num_done = 0
        next_status = 0

        for process_idx, uid in enumerate(events.keys(), start=1):
            total_n = len(events[uid]["event_id"])

            # the binned head carries a leading bin axis, so the output shape is fixed after the first batch
            uid_scores = None

            for start_idx in range(0, total_n, batch_size):
                end_idx = min(start_idx + batch_size, total_n)

                continuous_inputs = events[uid]["continuous"][start_idx:end_idx]
                categorical_inputs = events[uid]["categorical"][start_idx:end_idx]

                logits = model_inst(categorical_inputs=categorical_inputs, continuous_inputs=continuous_inputs)
                scores = last_fn(model_inst.head(head, logits))

                if uid_scores is None:
                    # event axis is always the second last one: [event, node] or [bin, event, node]
                    out_shape = (*scores.shape[:-2], total_n, num_targets)
                    uid_scores = torch.empty(out_shape, dtype=torch.float32)
                uid_scores[..., start_idx:end_idx, :] = scores.detach().cpu()

                # status line, written about every percent, it overwrites itself in the terminal
                # when a process is done its line is closed and stays, so the log shows the events of every process
                # the fields have a fixed width, a shorter line would leave the end of the longer one behind
                num_done += end_idx - start_idx
                process_done = end_idx == total_n
                if num_done >= next_status or process_done:
                    next_status = num_done + num_events / 100
                    width = len(str(num_events))
                    logger_inst.info_progress(
                        f"{evaluate_on}: process {process_idx:>{len(str(len(events)))}}/{len(events)} {str(uid):<16} | "
                        f"events {end_idx:>{width}}/{total_n:<{width}} | "
                        f"all {num_done:>{width}}/{num_events} ({num_done / num_events:4.0%})",
                        end_line=process_done,
                    )

            # the scores are in the order of the events, the columns are added next to them
            dnn_scores[fold][uid] = {"scores": uid_scores}
            for column in columns_to_save:
                dnn_scores[fold][uid][column] = events[uid][column]

        return dnn_scores


def run(args: argparse.Namespace) -> int:
    """
    Run ``bbtt-evaluate`` with already parsed arguments: run a checkpoint over its test/training/validation
    data and save the scores. The tool parses before it imports this module, so the help and argument
    errors do not wait for torch.

    The data is the own cache of the checkpoint, or a foreign data set (``--data_src``). It is read through
    a translator (``--translator``), see ``data_handling/loading/loader.py``.

    Args:
        args (argparse.Namespace): Arguments of ``bbTT.tools.evaluate.build_parser``. The translators are
            already registered, the tool calls ``load_translators`` to check ``--translator``.

    Returns:
        int: Exit code, 0 on success.
    """
    # one checkpoint file per pair of fold and seed of a training name, or the one given file
    sources = resolve_checkpoints(args.path, args.fold, args.seed, last=args.last_checkpoint)

    # created before anything is loaded: a bad destination must not cost the whole evaluation
    save_dir = args.save_dst
    save_dir.mkdir(parents=True, exist_ok=True)

    if args.num_threads > 0:
        torch.set_num_threads(args.num_threads)

    DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    logger_inst.info(f"DEVICE: {DEVICE}")

    # the loaders log one line per merged process, ex. "Merged ('dy', 51718): 1314417 events from 1 parts"
    # that is too much here, so their logger only shows info and above
    era_merging.logger_inst.setLevel(logging.INFO)

    # ---- which data is evaluated ----
    # the translator reads the folds, the default "identity" translates nothing
    # without --data_src the own cache of the checkpoint is read, with it a foreign data set
    translator_cls = TRANSLATOR_REGISTRY[args.translator]
    if args.translator != "identity" or args.data_src is not None:
        logger_inst.info(f"data is read by translator '{args.translator}' from {args.data_src or 'the own cache of the checkpoint'}")
        # HINT: the split is the same rule on every data set, but not the same events
        # the test fold is event_id % k_fold, this always holds
        # training and validation are split by position inside every era, fold and process
        # ex. swapped columns on the own cache keep the events of the training, another dataset does not
        if {"training", "validation"} & set(args.evaluate_on):
            logger_inst.warning(
                "training and validation follow the split rule of the checkpoint. They are the events of the "
                "training only if the data holds the same events in the same order as the cache of the training."
            )

    # only the folds that are evaluated are loaded, and they are kept as long as the next checkpoint needs the same data
    # ex. the seeds of one fold share their events, the next fold loads its own
    loaded_events = {}
    loaded_for = None
    for member_idx, source in enumerate(sources, start=1):
        logger_inst.info(f"\n===== member {member_idx}/{len(sources)}: {source.path.name} =====")

        # every member is evaluated by its own checkpoint, fold and seed are the ones the checkpoint was trained with
        model_inst, full_config, fold, seed = rebuild_checkpoint_information(source)
        # is part of the name so everybody knows which data the network was evaluated on
        # the hash stands for the own cache of the checkpoint, everything else is named by the user
        data_name = args.data_name or full_config.dataset_config.content_hash()
        torch.manual_seed(seed)
        np.random.seed(seed)

        fold_split_coordinator = k_fold.FoldAndSplitCoordinator(
            c_fold=fold,
            k_fold=full_config.training_config.k_fold,
            seed=full_config.training_config.split_seed,
            training_percentage=full_config.training_config.train_ratio,
            randomize=full_config.training_config.randomize,
        )

        # the data hash does not know the features, so the whole dataset config decides if the events can be reused
        needed_for = (full_config.dataset_config, fold_split_coordinator.fingerprint())
        if needed_for != loaded_for:
            loaded_events = {}
            loaded_for = needed_for

        # ---- load the splits that are not loaded yet ----
        if not set(args.evaluate_on) - set(loaded_events):
            logger_inst.info(f"data of fold {fold} is still loaded")
        if "test" in args.evaluate_on and "test" not in loaded_events:
            logger_inst.info(f"\n----- load test data of fold {fold} -----")
            loaded_events["test"] = io.load_test_events(
                full_config.dataset_config, fold_split_coordinator, translator_cls=translator_cls, source=args.data_src
            )
        if {"training", "validation"} & (set(args.evaluate_on) - set(loaded_events)):
            logger_inst.info(f"\n----- load training and validation data of fold {fold} -----")
            # training and validation come out of the same files, so they are loaded together
            split_events = io.load_split_events(
                full_config.dataset_config, fold_split_coordinator, translator_cls=translator_cls, source=args.data_src
            )
            for split in ("training", "validation"):
                # keep only what is evaluated, the other split would just fill the memory
                if split in args.evaluate_on:
                    loaded_events[split] = split_events[split]
            del split_events

        # same name for a training name and for its file: <name>_fold<k>_seed<s>, or ..._last for the last checkpoint
        model_name = member_name(source.name, fold, seed, source.last)
        # evaluate data on each part separate and then flush scores
        for split_idx, evaluate_on in enumerate(args.evaluate_on, start=1):
            logger_inst.info(f"\n----- evaluate {evaluate_on} ({split_idx}/{len(args.evaluate_on)}) -----")
            # the name says: on which data, which model, evaluated on which split; -s_dst only chooses the directory
            path = save_dir / f"{data_name}_{model_name}_{evaluate_on}.pt"

            evaluated_data = evaluate_model_on_fold(
                model_inst=model_inst,
                full_config=full_config,
                fold=fold,
                head=args.head,
                evaluate_on=evaluate_on,
                last_activation_fn=args.add_activation,
                events=loaded_events[evaluate_on],
                batch_size=args.batch_size,
            )

            torch.save(evaluated_data, path)
            logger_inst.info(f"Saved {evaluate_on} scores of fold {fold}, seed {seed} to {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """
    Entry point of ``python -m bbTT.evaluation.evaluate``: parse the arguments and call :func:`run`.

    Args:
        argv (list[str] | None): Arguments without the program name, ``None`` reads ``sys.argv``;
            an empty list prints the help and does nothing (convention of the bbtt-* tools).

    Returns:
        int: Exit code, 0 on success.
    """
    from bbTT.tools.evaluate import main as tool_main  # the tool parses, checks and reports argument errors

    return tool_main(argv)


if __name__ == "__main__":
    sys.exit(main())
