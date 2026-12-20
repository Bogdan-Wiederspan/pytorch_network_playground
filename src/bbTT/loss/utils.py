
from bbTT.loss import SignalEfficiency, WeightedCrossEntropy
from bbTT.monitoring.logger.logger import get_logger
from bbTT.utils.utils import CPU_DEVICE

logger_inst = get_logger(__name__)

def init_loss(full_config, device=CPU_DEVICE, **kwargs):
    logger_inst.info("Initialize Loss Function")
    cfg = full_config.loss_config

    if cfg.loss_fn == "cross_entropy":
        # the default trainings_loss_function
        train_loss_fn = WeightedCrossEntropy(
            weight=None, size_average=None, label_smoothing=full_config.training_config.label_smoothing
        )
        validation_loss_fn = WeightedCrossEntropy(
            weight=None, size_average=None, label_smoothing=full_config.training_config.label_smoothing
        )

    elif cfg.loss_fn == "signal_efficiency":
        loss_cfg = {
            "sampler_inst": kwargs["training_sampler"],
            "device": device,
            "asimov_cfg": cfg.active_config,
        }

        # both losses are built the same way, a batch and a full pass use the same calculation
        # two instances are needed, because every loss holds its own monitoring callbacks
        train_loss_fn = SignalEfficiency(**loss_cfg)
        validation_loss_fn = SignalEfficiency(**loss_cfg)
    else:
        raise ValueError(f"Chosen loss {cfg.loss_fn!r} has no initialization in init_loss")

    logger_inst.debug(f"Training Loss: {train_loss_fn}")
    logger_inst.debug(f"Validation Loss: {validation_loss_fn}")
    return train_loss_fn, validation_loss_fn
