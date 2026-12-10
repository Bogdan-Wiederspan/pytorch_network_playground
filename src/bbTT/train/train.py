from __future__ import annotations

import argparse
import dataclasses
import itertools
import sys
from collections.abc import Sequence

import numpy as np
import torch

from bbTT.checkpoint.paths import DEFAULT_FOLDS, sanitize_name
from bbTT.checkpoint.resume import (
    apply_overrides,
    format_overrides,
    load_resume_state,
    parse_override,
    restore_training_state,
)
from bbTT.configs.full_config import FullConfig
from bbTT.data_handling.utils import hash_dictionary, markers_by_position
from bbTT.monitoring import (
    MONITOR_MODE_BATCH,
    MONITOR_MODE_TRAINING,
    MONITOR_MODE_VALIDATION,
    EvaluationReporter,
    EvaluationRunner,
    load_registers,
)
from bbTT.monitoring.context.batch_composition_context import BatchCompositionHistory
from bbTT.monitoring.context.checkpoint_history import CheckpointHistory
from bbTT.monitoring.context.eval_context import EvalContext
from bbTT.monitoring.logger.logger import get_logger
from bbTT.monitoring.logger.tensorboard_logger import TensorboardLogger
from bbTT.train.setup import FoldData, TrainingComponents, build_training_components, prepare_fold_data
from bbTT.train.train_utils import calibrate_batch_norms
from bbTT.utils.utils import DEVICE

logger_inst = get_logger(__name__)

DEFAULT_SEEDS: tuple[int, ...] = (100,)  # seeds of a fresh training when --seed is not given


def run_training_loop(
    full_config: FullConfig,
    training_components: TrainingComponents,
    fold_data: FoldData,
    reporter_inst: EvaluationReporter,
    tensorboard_writer: TensorboardLogger,
    start_iteration: int = 0,
) -> None:
    """
    Run the training of one member (fold and seed).
    Inside *training_components* one find all instances that are trained.
    *fold_data* describes all data of the training folds.


    Args:
        full_config (FullConfig): Complete configuration of the run.
        training_components (TrainingComponents): Model, optimizer, losses, scheduler, checkpoint and monitor of the fold.
        fold_data (FoldData): Samplers of the training and validation split.
        reporter_inst (EvaluationReporter): Turns loop results into tensorboard output.
        tensorboard_writer (TensorboardLogger): Writer for the per-batch scalars (loss, learning rate).
        start_iteration (int): First iteration to run, > 0 when resuming from a checkpoint.
    """
    sample_columns = full_config.sampler_config.sample_attributes
    record_config = full_config.record_config

    # running statistics live in the state_dict, a resume brings its own
    # thus this calibration WILL NEVER run on a resume
    if start_iteration == 0:
        calibrate_batch_norms(
            model_inst=training_components.model_inst,
            sampler=fold_data.training_sampler,
            sample_columns=sample_columns,
            num_batches=full_config.training_config.batch_norm_calibration_batches,
            device=DEVICE,
        )

    logger_inst.info("Start training loop")
    for current_iteration in range(start_iteration, full_config.training_config.max_train_iteration):
        batch_result = training_components.training_loop(
            model_inst=training_components.model_inst,
            monitor=training_components.training_monitor_inst,
            kind_of_data=MONITOR_MODE_BATCH,
            loss_fn=training_components.training_loss_inst,
            sampler=fold_data.training_sampler,
            device=DEVICE,
            sample_columns=sample_columns,
            scheduler_handler_inst=training_components.scheduler_handler_inst,
            optimizer_inst=training_components.optimizer_inst,
        )
        reporter_inst.record_batch_composition(step=current_iteration, cursors=fold_data.training_sampler.cursors)

        # histograms of all inputs exactly as they entered the network in the first batch
        # peek_batch returns the batch that was just sampled, including physics parameters
        if current_iteration == start_iteration and record_config.plot_input_features:
            training_sampler = fold_data.training_sampler
            first_batch = training_sampler.peek_batch(sample_from=("continuous", "categorical", "targets"))
            dataset_config = full_config.dataset_config
            ctx_inputs = EvalContext(
                model_evaluation_state=training_components.model_inst.evaluation_state(),
                predictions=batch_result["predictions"],
                targets=first_batch["targets"],
                target_map=dataset_config.target_map,
                event_weights=batch_result["event_weights"],
                global_step=current_iteration,
                mode="batch",
            )
            ctx_inputs.add_feature(
                "batch_inputs",
                {
                    "continuous": first_batch["continuous"],
                    "categorical": first_batch["categorical"],
                    "physics_parameters": first_batch.get("physics_parameters"),
                    "process_ids": training_sampler.peek_process_ids(),
                    # kappa lambda per signal process id, augmented points included
                    "signal_kl": (
                        {pid: values[0] for pid, values in training_sampler.physics_parameter_map.items()}
                        if dataset_config.physics_parameter_names == ("kl",) else {}
                    ),
                    "names": {
                        "continuous": dataset_config.continuous_features,
                        "categorical": dataset_config.categorical_features,
                        "physics_parameters": dataset_config.physics_parameter_names,
                    },
                    # per-feature marker of a missing value, e.g. 0 for missing jets
                    "missing_markers": {
                        "continuous": markers_by_position(dataset_config.continuous_features, dataset_config.dummy_values),
                    },
                },
            )
            reporter_inst.evaluation_runner_inst.run_plots(ctx_inputs, plots=["input_features"])

        # --- batch scalars ---
        if current_iteration % record_config.verbose_interval == 0:
            tensorboard_writer.log_lr(training_components.optimizer_inst, current_iteration, mode="batch")

            # norm before clipping, values above optimizer_config.max_grad_norm were clipped in this step
            batch_grad_norm = batch_result["grad_norm"].item()
            tensorboard_writer.log_scalar("GradNorm", batch_grad_norm, step=current_iteration, mode="batch")

            batch_loss = batch_result["loss"].item()
            tensorboard_writer.log_scalar("Loss", batch_loss, step=current_iteration, mode="batch")
            current_lr = training_components.optimizer_inst.param_groups[0]["lr"]
            logger_inst.training(f"T-It: {current_iteration} - LR: {current_lr} - batch loss: {batch_loss:.2E}")

        # ----
        #### Evaluation of training and validation data, logging and checkpointing
        # ----
        # the last iteration is always evaluated, so the final state has a loss and can become the best checkpoint
        # ex. interval 500 and 20000 iterations: without it the last validation is at 19500, the training ends at 19999
        is_last_iteration = current_iteration == full_config.training_config.max_train_iteration - 1
        evaluation_condition = current_iteration % record_config.validation_interval == 0 or is_last_iteration
        if not evaluation_condition:
            continue

        # --- evaluation training ---
        # optional - the full pass is pure monitoring, so it only runs every n-th validation, None when skipped
        validation_count = current_iteration // record_config.validation_interval
        training_evaluation_condition = validation_count % record_config.training_evaluation_interval == 0
        evaluation_training_result = None
        if training_evaluation_condition:
            logger_inst.info(f"Iteration {current_iteration}. Start evaluation of training data.")
            evaluation_training_result = training_components.validation_loop(
                model_inst=training_components.model_inst,
                monitor=training_components.training_monitor_inst,
                kind_of_data=MONITOR_MODE_TRAINING,
                loss_fn_inst=training_components.validation_loss_inst,
                sampler_inst=fold_data.training_sampler,
                sample_columns=sample_columns,
                device=DEVICE,
            )

        # --- evaluation validation ---
        logger_inst.info(f"Iteration {current_iteration}. Start evaluation of validation data.")
        evaluation_validation_result = training_components.validation_loop(
            model_inst=training_components.model_inst,
            monitor=training_components.training_monitor_inst,
            kind_of_data=MONITOR_MODE_VALIDATION,
            loss_fn_inst=training_components.validation_loss_inst,
            sampler_inst=fold_data.validation_sampler,
            sample_columns=sample_columns,
            device=DEVICE,
        )

        eval_t_loss = evaluation_training_result["loss"].item() if evaluation_training_result is not None else None
        eval_v_loss = evaluation_validation_result["loss"].item()
        eval_t_loss_text = f"{eval_t_loss:.2E}" if eval_t_loss is not None else "skipped"
        logger_inst.training(f"Iteration: {current_iteration} - TLoss: {eval_t_loss_text} VLoss: {eval_v_loss:.2E}")

        # --- monitoring ---
        if record_config.log_metrics:
            model_evaluation_state = training_components.model_inst.evaluation_state()
            reporter_inst.report(
                "batch", batch_result, global_step=current_iteration, model_evaluation_state=model_evaluation_state
            )
            if evaluation_training_result is not None:
                reporter_inst.report(
                    "training", evaluation_training_result, global_step=current_iteration,
                    model_evaluation_state=model_evaluation_state, loss=eval_t_loss,
                )
            reporter_inst.report(
                "validation", evaluation_validation_result, global_step=current_iteration,
                model_evaluation_state=model_evaluation_state, loss=eval_v_loss,
            )
            # monitors 'MonitoredBlocks' reports in Tensorboard
            reporter_inst.report_model_state(model_evaluation_state, global_step=current_iteration)
        else:
            # the losses are computed anyway (checkpoint, scheduler), so keep their curves even without metrics
            if eval_t_loss is not None:
                tensorboard_writer.log_scalar("Loss", eval_t_loss, step=current_iteration, mode="training")
            tensorboard_writer.log_scalar("Loss", eval_v_loss, step=current_iteration, mode="validation")

        # --- checkpoint criteria checks and saving ---
        written_checkpoints = training_components.checkpoint_inst.update(
            loss=eval_v_loss,
            model=training_components.model_inst,
            optimizer=training_components.optimizer_inst,
            scheduler=training_components.scheduler_inst,
            current_iteration=current_iteration,
            full_config=full_config,
        )
        # only the best checkpoint goes into the history, the last one is written at every validation anyway
        best_checkpoint_path = training_components.checkpoint_inst.save_path(last=False)
        if best_checkpoint_path in written_checkpoints:
            reporter_inst.record_checkpoint(
                name=best_checkpoint_path.stem,
                iteration=current_iteration,
                loss=eval_v_loss,
                step=current_iteration,
            )

        training_components.scheduler_handler_inst.step_metric(
            model_inst=training_components.model_inst,
            optimizer_inst=training_components.optimizer_inst,
            metric=eval_v_loss,
        )


def format_config_entry(
    full_config: FullConfig,
    run_name: str,
    tensorboard_name: str | None,
    resume: str | None,
) -> str:
    """
    Markdown for the tensorboard text tab that resolves a run: its hash, custom name, origin and full config.

    Args:
        full_config (FullConfig): Configuration of the run.
        run_name (str): Config hash, with resume suffix when resumed.
        tensorboard_name (str | None): Custom run name from the command line, None when generated.
        resume (str | None): Checkpoint the run was resumed from, None for a fresh training.

    Returns:
        str: Markdown with a header table and the config listing in a code block.
    """
    header = [
        "| | |", "|---|---|",
        f"| run | `{run_name}` |",
        f"| name | `{tensorboard_name}` |" if tensorboard_name else "| name | generated |",
        f"| resumed from | `{resume}` |" if resume else "| resumed from | - |",
    ]
    return "\n".join(header) + "\n\n```\n" + format_overrides(full_config) + "\n```"


def train(
    tensorboard_name: str,
    save_model_name: str | None,
    checkpoint_suffix: str | None,
    rebuild_cache: bool,
    save_cache: bool,
    resume: str | None = None,
    overrides: Sequence[str] = (),
    folds: Sequence[int] | None = None,
    seeds: Sequence[int] | None = None,
    last_checkpoint: bool = False,
    ) -> None:
    """
    Train the members of a training one after another. A member is one pair of fold and seed, the members are
    all pairs of *folds* and *seeds*. One call with a single fold and a single seed trains exactly one member,
    which is what a job on a batch system does; members do not depend on what ran before them in the same call.

    The tensorboard run carries the config, every member writes its curves to its own sub-run
    ``fold<k>/seed<s>`` below it (see TensorboardLogger.for_member). Fold and seed are not part of the config,
    so members started in separate calls with the same *tensorboard_name* share one run.

    With *resume* the config comes from the checkpoint, only the checkpoint's member is trained, and checkpoints
    and tensorboard run get a "-resume-<tag>" suffix so the original run stays untouched.
    The *overrides* are the last truth in both cases: "PATH=VALUE" sets a value on top of the code config (fresh)
    or the checkpoint config (resume), the plain "PATH" form copies the code value into a resumed config.

    Args:
        tensorboard_name (str): Sub directory of the tensorboard logs for this run.
        save_model_name (str | None): Name the checkpoints are written under. Required for a fresh training.
            On a resume None means "<resumed checkpoint name>-resume-<tag>", a given name is used as is.
        checkpoint_suffix (str | None): Free text appended to the checkpoint name as "<name>-<suffix>".
        rebuild_cache (bool): Rebuild the event cache instead of reading it.
        save_cache (bool): Write a rebuilt event cache to disk.
        resume (str | None): Training name or checkpoint file to continue from, see checkpoint.resume.load_resume_state.
        overrides (Sequence[str]): Raw --override arguments, "PATH" or "PATH=VALUE", see checkpoint.resume.
        folds (Sequence[int] | None): Folds to train, None for ``DEFAULT_FOLDS``. On a resume the fold of the
            training name given as *resume*, at most one.
        seeds (Sequence[int] | None): Seeds to train, None for ``DEFAULT_SEEDS``. On a resume the seed of the
            training name given as *resume*, at most one; a training name needs it, a checkpoint file brings its own.
        last_checkpoint (bool): On a resume of a training name, continue from the checkpoint of its last
            validation instead of its best one.

    Raises:
        ValueError: If a fresh training has no *save_model_name*, an override is invalid, a fold does not
            exist, or a resume names more than one fold or seed.

    """
    full_config = FullConfig()
    parsed_overrides = [parse_override(spec) for spec in overrides]

    # handle checkpoint resume loading
    # full config will be partly overwritten (merged), the overrides are applied last in both branches
    resume_state = None
    if resume is not None:
        if (folds is not None and len(folds) != 1) or (seeds is not None and len(seeds) != 1):
            raise ValueError("a resume continues exactly one member, give a single fold and a single seed")
        resume_state = load_resume_state(
            resume,
            current_config=full_config,
            overrides=parsed_overrides,
            fold=None if folds is None else folds[0],
            seed=None if seeds is None else seeds[0],
            last=last_checkpoint,
        )
        full_config = resume_state.full_config
        # the resume writes next to the original checkpoint, never over it
        if save_model_name is None:
            save_model_name = resume_state.run_name(resume_state.checkpoint_base_name)

    else:
        if save_model_name is None:
            raise ValueError("--save_model_name is required for a fresh training")
        apply_overrides(full_config, parsed_overrides)

    # a readable note next to the hash tag, e.g. what this run tries
    if checkpoint_suffix is not None:
        save_model_name = f"{save_model_name}-{checkpoint_suffix}"

    # the one place a checkpoint name is fixed: no dots, they would be read as a file suffix
    requested_name = save_model_name
    save_model_name = sanitize_name(requested_name)
    if save_model_name != requested_name:
        logger_inst.i_info(f"Checkpoint name '{requested_name}' contains dots, they are written as 'p'")

    logger_inst.i_info(f"Checkpoints are written under '{save_model_name}'")

    # a resume trains only the member of its checkpoint
    # mixing folds would mix their data splits (so a complete mess)
    if resume_state is not None:
        members = [(resume_state.fold, resume_state.seed)]
    else:
        members = list(itertools.product(DEFAULT_FOLDS if folds is None else folds, DEFAULT_SEEDS if seeds is None else seeds))
        k_fold = full_config.training_config.k_fold
        unknown_folds = sorted({fold for fold, _ in members if not 0 <= fold < k_fold})
        if unknown_folds:
            raise ValueError(f"fold(s) {unknown_folds} do not exist: training_config.k_fold is {k_fold}, folds are 0 to {k_fold - 1}")

    logger_inst.info(f"DEVICE: {DEVICE}")

    # create tensorboard instance to monitor plots for the training
    # the run directory is "<tensorboard_name or timestamp>-<config hash>"; a resume creates a NEW run whose
    # hash carries the resume suffix, so it sorts next to the original but keeps its own curves.
    # Fold and seed are no config fields, so all members of a training get the same hash and share the run.
    run_name = hash_dictionary(dataclasses.asdict(full_config.training_config))
    if resume_state is not None:
        run_name = resume_state.run_name(run_name)
    tensorboard_writer = TensorboardLogger(name=run_name, path=tensorboard_name)
    tensorboard_writer.log_text(
        tag="Config",
        text=format_config_entry(full_config, run_name=run_name, tensorboard_name=tensorboard_name, resume=resume),
        step=0,
    )


    load_registers()

    try:
        logger_inst.i_info(f"Tensorboard logs: {tensorboard_writer.path}")

        for member_index, (current_fold, current_seed) in enumerate(members, start=1):
            logger_inst.i_info(
                f"Member {member_index}/{len(members)}: fold {current_fold} of {full_config.training_config.k_fold}, seed {current_seed}"
            )

            # set per member, not once per call: the global generators are consumed by a training, so a
            # member would otherwise depend on which members ran before it in this process
            torch.manual_seed(current_seed)
            np.random.seed(current_seed)

            # --- data ---
            fold_data = prepare_fold_data(
                full_config=full_config,
                current_fold=current_fold,
                current_seed=current_seed,
                rebuild_cache=rebuild_cache,
                save_cache=save_cache,
            )
            # the standardization follows the training split of the fold. It is set per member since every member builds its own model config
            full_config.model_building_config.standardization.mean = fold_data.feature_statistic_cache.mean
            full_config.model_building_config.standardization.std = fold_data.feature_statistic_cache.std

            # --- model, optimizer, loss, scheduler, checkpoint, monitor hooks ---
            components = build_training_components(
                full_config=full_config,
                current_fold=current_fold,
                current_seed=current_seed,
                training_sampler=fold_data.training_sampler,
                checkpoint_name=save_model_name,
            )

            # --- monitoring state of this member ---
            # histories grow with the training and are rendered by the reporter. The batch composition history
            # grows with every iteration, so it is only created when requested; without it its plot is skipped.
            member_writer = tensorboard_writer.for_member(current_fold, current_seed)
            batch_composition_history_inst = BatchCompositionHistory() if full_config.record_config.batch_metrics else None
            reporter_inst = EvaluationReporter(
                evaluation_runner_inst=EvaluationRunner(member_writer),
                training_monitor_inst=components.training_monitor_inst,
                tensorboard_writer=member_writer,
                record_config=full_config.record_config,
                target_map=full_config.dataset_config.target_map,
                default_n_bins=full_config.binning_config.num_bins,
                checkpoint_history_inst=CheckpointHistory(),
                batch_composition_history_inst=batch_composition_history_inst,
            )

            # --- resume: load the checkpoint into the fresh components ---
            start_iteration = 0
            if resume_state is not None:
                start_iteration = restore_training_state(components, resume_state)

            # --- training ---
            try:
                run_training_loop(
                    full_config=full_config,
                    training_components=components,
                    fold_data=fold_data,
                    reporter_inst=reporter_inst,
                    tensorboard_writer=member_writer,
                    start_iteration=start_iteration,
                )
            finally:
                member_writer.close()
    finally:
        tensorboard_writer.close()

def run(args: argparse.Namespace) -> int:
    """
    Run ``bbtt-train`` with already parsed arguments. The tool parses before it imports this module,
    so the help and argument errors do not wait for torch.

    Args:
        args (argparse.Namespace): Arguments of ``bbTT.tools.train.build_parser``.

    Returns:
        int: Exit code, 0 on success.
    """
    # print every possible overwrite option
    if args.list_overrides:
        print(format_overrides(FullConfig()))
        return 0

    train(
        rebuild_cache=args.rebuild_cache,
        save_cache=args.save_cache,
        tensorboard_name=args.tensorboard_name,
        checkpoint_suffix=args.checkpoint_suffix,
        save_model_name=args.save_model_name,
        resume=args.resume,
        overrides=args.overrides,
        folds=args.fold,
        seeds=args.seed,
        last_checkpoint=args.last_checkpoint,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """
    Entry point of ``python -m bbTT.train.train``: parse the arguments and call :func:`run`.

    Args:
        argv (list[str] | None): Arguments without the program name, ``None`` reads ``sys.argv``;
            an empty list prints the help and does nothing (convention of the bbtt-* tools).

    Returns:
        int: Exit code, 0 on success.
    """
    from bbTT.tools.train import main as tool_main  # the tool parses, checks and reports argument errors

    return tool_main(argv)


if __name__ == "__main__":
    sys.exit(main())
