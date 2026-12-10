from __future__ import annotations

import copy
import os
import pathlib
from collections.abc import Sequence
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

import torch

from bbTT.checkpoint.criteria import AlwaysCriterion, BestLossCriterion
from bbTT.checkpoint.paths import checkpoint_path
from bbTT.monitoring.logger.logger import get_logger

if TYPE_CHECKING:
    from bbTT.optimization.scheduler.warmup import WarmupScheduler

logger_inst = get_logger(__name__)


class CheckPoint:
    def __init__(
        self,
        checkpoint_name: str,
        checkpoint_fold: int | str,
        checkpoint_seed: int,
        rules: Sequence[tuple[BestLossCriterion | AlwaysCriterion, bool]],
    ):
        """
        Writes the training state to disk. When to write is not decided here: every rule is a pair of a
        criterion (see ``bbTT.checkpoint.criteria``) and the file its state goes to.

        - ``(BestLossCriterion(), False)`` writes ``<name>_fold<k>_seed<s>.pt`` when the validation loss is a new best
        - ``(AlwaysCriterion(), True)`` writes ``<name>_fold<k>_seed<s>_last.pt`` at every validation

        A checkpoint holds only data (state dicts and the config as dict), never model, optimizer or scheduler
        instances, so it loads with ``weights_only=True`` and survives renames in the code base. The model is
        rebuilt from the config, see ``bbTT.checkpoint.loading``.

        Args:
            checkpoint_name (str): Name of the training, defines the file name together with fold and seed.
            checkpoint_fold (int | str): Fold of the training.
            checkpoint_seed (int): Seed of the training.
            rules (Sequence[tuple[BestLossCriterion | AlwaysCriterion, bool]]): Pairs of criterion and whether it writes the "last" file
                (True) or the best file (False).
        """
        self.fold = checkpoint_fold
        self.seed = checkpoint_seed
        self.name = checkpoint_name
        self.rules = list(rules)

        # state of the best file, kept in memory so the scheduler can roll back to it after a learning rate drop
        self.best_checkpoint: dict[str, Any] | None = None

    def state_dict(self) -> dict[str, Any]:
        """
        Returns:
            dict[str, Any]: The state of all criteria in one dict, ex. {"best_loss": 0.2485}.
        """
        # HINT: the criteria share one dict, so two criteria must not use the same key
        state: dict[str, Any] = {}
        for criterion, _ in self.rules:
            state.update(criterion.state_dict())
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """
        Args:
            state (dict[str, Any]): As returned by ``state_dict``.
        """
        for criterion, _ in self.rules:
            criterion.load_state_dict(state)

    def save_path(self, last: bool = False) -> pathlib.Path:
        """
        Args:
            last (bool, optional): The "last" file instead of the best file. Defaults to False.

        Returns:
            pathlib.Path: Destination of the checkpoint file, see ``checkpoint_path``.
        """
        return checkpoint_path(self.name, self.fold, self.seed, last=last)

    def update(
        self,
        loss: float,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: WarmupScheduler | None,
        current_iteration: int,
        full_config: Any,
    ) -> list[pathlib.Path]:
        """
        Feed one validation result. Every rule whose criterion is true gets the current state written to its file.

        Args:
            loss (float): Current validation loss.
            model (torch.nn.Module): Model in its current state.
            optimizer (torch.optim.Optimizer): Optimizer in its current state.
            scheduler (WarmupScheduler | None): Scheduler in its current state.
            current_iteration (int): Training iteration the validation belongs to.
            full_config (Any): Full config dataclass, stored as dict.

        Returns:
            list[pathlib.Path]: The files written in this call, empty if no criterion was true.
        """
        # ---- Ask the criteria ----
        # all criteria are asked first and accepted together
        # the written state then holds the criteria state after this validation, ex. the new best loss
        triggered = [(criterion, last) for criterion, last in self.rules if criterion.check(loss, current_iteration)]
        if not triggered:
            return []
        for criterion, _ in triggered:
            criterion.accept(loss, current_iteration)

        # ---- Write the state ----
        # only data, no instances, see the class docstring
        checkpoint = {
            "iteration": current_iteration,
            "fold": self.fold,
            "seed": self.seed,
            "loss": loss,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "full_config": asdict(full_config),
            "checkpoint_state_dict": self.state_dict(),
        }

        written = []
        for _, last in triggered:
            path = self.save_path(last=last)
            # written to a temporary file first and then moved over the old one
            # a job that is killed while writing would otherwise leave a broken checkpoint behind
            temporary_path = path.with_name(f"{path.name}.tmp")
            torch.save(checkpoint, temporary_path)
            os.replace(temporary_path, path)
            written.append(path)

            if not last:
                logger_inst.info(f"Checkpoint criteria trigger at {loss:6E} (iteration {current_iteration})")
                # HINT: the state dicts are views on the live parameters, the training changes them with the next batch
                # the state that stays in memory must be a copy
                self.best_checkpoint = copy.deepcopy(checkpoint)
        return written
