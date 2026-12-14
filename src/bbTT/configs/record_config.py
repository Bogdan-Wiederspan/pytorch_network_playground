from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RecordConfig:
    verbose_interval: int = 5  # interval between two logger training status print outs
    validation_interval: int = 500  # interval between two validation passes / plots are done during validation

    # Checkpoint settings, evaluated once per validation pass
    # The best checkpoint is written when the validation loss beats the best loss by more than `checkpoint_delta`.
    # The best loss is also the metric a ReduceLROnPlateau scheduler sees (see SchedulerHandler), so this
    # is the finer of the two thresholds: the scheduler's `threshold` decides on top of it what still counts as
    # progress. Keep checkpoint_delta <= scheduler threshold, otherwise checkpoints stop before the scheduler reacts.
    checkpoint_delta: float = 0.0  # minimum improvement of the validation loss to count as new best
    # Also write the state of every validation to "<name>_fold<k>_seed<s>_last.pt", next to the best checkpoint.
    # It is where a training stopped: the state to continue from after a crash, and the final state of the training.
    checkpoint_write_last: bool = True


    # --- Monitoring settings ---
    batch_metrics: bool = False  # if batch metrics should be tracked, this is only for debugging and not used in production
    log_metrics: bool = True  # log metrics to tensorboard during training

    # full pass over the training data is pure monitoring but costs ~4x a validation pass.
    training_evaluation_interval: int = 5 # 1 = every validation pass, 2 = every second etc.
    plot_input_features: bool = True  # plot signal and background histograms of all inputs of the first training batch

    # what plots and scalar should be monitored during training, validation and batch monitoring.
    # PLOTS are defined in PLOT_REGISTRY.
    # SCALAR map a tensorboard "tag/name" to an artifact the context can
    batch_plots: tuple[str, ...] = (
        # "kernels_monitor",
        # "batch_composition_history", # records the number of events per process in a batch, useful to see if the sampler is working as expected
    )
    training_plots: tuple[str, ...] = (
        "confusion_matrix",
        # "roc",  # roc computation is the long factor (14s)
        "output_score_hh_node",
        "output_score_hh_node_physics",

        "output_score_hh_node_untransformed",
        "kernels_monitor",
        "score_correlation_matrix",
        # "precision_recall",  # deactivated takes 40s to use
    )
    validation_plots: tuple[str, ...] = (
        "confusion_matrix",
        "token_angles",
        # "roc",  # roc computation is the long factor (4s)
        "output_score_hh_node",
        "output_score_hh_node_physics",

        "output_score_hh_node_untransformed",
        "kernels_monitor",
        "score_correlation_matrix",
        # "precision_recall",  # deactivated takes 12s to use
    )
    # tensorboard tag -> scalar artifact, logged for the evaluation of training and validation data.
    # Both go to their own sub-run, so the same tag puts training and validation into one panel.
    evaluation_scalars: dict[str, str] = field(
        default_factory=lambda: {
            "Loss": "loss",
            "CrossEntropy": "cross_entropy",
            "CrossEntropy_per_class": "cross_entropy_per_class",
        }
    )
