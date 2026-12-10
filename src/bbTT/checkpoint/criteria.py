"""
Criteria of the checkpoint: a criterion only answers "write the current state, yes or no".
It never touches the model or the disk, writing is the job of ``CheckPoint``.

Every criterion has the same four methods, so ``CheckPoint`` can run a list of them:

- ``check`` asks, it changes nothing
- ``accept`` takes the loss over, it is called when the state is really written
- ``state_dict`` / ``load_state_dict`` carry the criterion through a resume

``check`` and ``accept`` are two steps on purpose. A later confirmation (ex. a window over several
validations) can sit between them and decide that a checked loss is not written after all.
Free of torch on purpose.
"""
from __future__ import annotations

from typing import Any


class BestLossCriterion:
    def __init__(self, delta: float = 0.0):
        """
        True when the validation loss is a new best.

        Args:
            delta (float, optional): Minimum improvement of the loss to count as new best. Defaults to 0.0.
        """
        self.delta = delta
        self.best_loss: float | None = None

    def check(self, loss: float, iteration: int) -> bool:
        """
        Args:
            loss (float): Current validation loss.
            iteration (int): Training iteration the validation belongs to.

        Returns:
            bool: True if *loss* is lower than the best loss by more than *delta*, or no best exists yet.
        """
        # ex. best 0.2500, delta 0.0010: a loss of 0.2495 is no new best, 0.2485 is
        return (self.best_loss is None) or (loss < self.best_loss - self.delta)

    def accept(self, loss: float, iteration: int) -> None:
        """
        Args:
            loss (float): Validation loss of the state that is written, the new best.
            iteration (int): Training iteration the validation belongs to.
        """
        self.best_loss = loss

    def state_dict(self) -> dict[str, Any]:
        """
        Returns:
            dict[str, Any]: The best loss, so a resume continues with the same reference.
        """
        return {"best_loss": self.best_loss}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """
        Args:
            state (dict[str, Any]): Criteria state of a checkpoint, see ``CheckPoint.state_dict``.
        """
        self.best_loss = state["best_loss"]


class AlwaysCriterion:
    """
    Always true: the state of every validation is written. Used for the "last" checkpoint.
    Has no state, the methods exist so it can be used like every other criterion.
    """

    def check(self, loss: float, iteration: int) -> bool:
        """
        Args:
            loss (float): Current validation loss.
            iteration (int): Training iteration the validation belongs to.

        Returns:
            bool: Always True.
        """
        return True

    def accept(self, loss: float, iteration: int) -> None:
        """
        Args:
            loss (float): Validation loss of the state that is written.
            iteration (int): Training iteration the validation belongs to.
        """

    def state_dict(self) -> dict[str, Any]:
        """
        Returns:
            dict[str, Any]: Empty, there is nothing to carry over.
        """
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """
        Args:
            state (dict[str, Any]): Criteria state of a checkpoint, see ``CheckPoint.state_dict``.
        """
