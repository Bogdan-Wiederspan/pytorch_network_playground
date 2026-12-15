from __future__ import annotations

import zlib
from collections import defaultdict
from typing import TYPE_CHECKING, Iterable, Optional

import torch
import torch.utils.data as t_data

from bbTT.data_handling.sampling.batch_size_calculation import BatchSizeAllocator
from bbTT.data_handling.sampling.epoch import EpochOverview, EpochStatistic
from bbTT.data_handling.sampling.kl_augmentation import augment_kl_points
from bbTT.data_handling.sampling.process import Process, ProcessSampleCursor
from bbTT.data_handling.sampling.sample_strategy import init_strategy
from bbTT.monitoring.logger.logger import get_logger
from bbTT.utils.utils import CPU_DEVICE

if TYPE_CHECKING:
    from bbTT.configs.full_config import FullConfig

logger_inst = get_logger(__name__)


class ProcessRegistry:
    """
    Flat storage + lookup for Process instances, keyed by uid = (process_type, process_id).
    Single source of truth — replaces the old nested {type: {id: Process}} dict plus its
    flattened processes() view.
    """

    def __init__(self):
        self._processes: dict[tuple[str, str], Process] = {}

    def add(self, process: Process):
        self._processes[process.uid] = process

    def __getitem__(self, uid: tuple[str, str]) -> Process:
        return self._processes[uid]

    def __len__(self) -> int:
        return sum(len(p) for p in self._processes.values())

    def __contains__(self, uid: tuple[str, str]) -> bool:
        return uid in self._processes

    def all(self) -> dict[tuple[str, str], Process]:
        return dict(self._processes)

    def by_type(self, process_type: str) -> dict[str, Process]:
        """process_id -> Process, restricted to one process_type."""
        return {uid[1]: p for uid, p in self._processes.items() if uid[0] == process_type}

    def get_attribute_of_datasets(self, attr: str) -> dict[tuple[str, str], object]:
        """
        Generic accessor for ad hoc inspection/debugging — e.g. printing sample_size
        or relative_weight across all processes without writing a dedicated method.
        Prefer a typed method (like total_weight_by_type) for anything used in
        actual control flow.
        """
        return {uid: getattr(proc, attr) for uid, proc in self._processes.items()}

    @property
    def process_types(self) -> list[str]:
        return sorted({uid[0] for uid in self._processes})

    def total_weight_by_type(self, weight_attr: str) -> dict[str, float]:
        """
        Sum a weight-producing attribute/callable across processes, grouped by each
        Process's own process_type. Replaces the pid-range guessing that used to live
        in sampler_total_weight_per_process_type / sampler_total_eval_weight_per_process_type.

        Args:
            weight_attr: Name of a Process attribute/method returning a per-uid summable value.
        """
        totals: dict[str, float] = defaultdict(float)
        for uid, proc in self._processes.items():
            value = getattr(proc, weight_attr)
            value = value() if callable(value) else value
            totals[uid[0]] += float(value)
        return dict(totals)


class ProcessSampler(t_data.Sampler):
    """
    Manager for Process instances that regulates sampling across multiple processes.
    Each Process knows how to sample itself; ProcessSampler orchestrates composition
    of a combined batch across processes.

    Batch composition happens in two stages:
        1. Desired events per process_type, from sample_ratio (must sum to 1.0).
        2. Desired events per process_id within a process_type, proportional to that
        process's total normalization weight (via BatchSizeAllocator).
    """

    shared_attributes = {
        "relative_weight",
        "post_relative_weight",
        "expected_sample_size",
    }

    def __init__(
        self,
        batch_size: int = 1,
        sample_ratio: Optional[dict[str, float]] = None,
        sub_sample_ratio: Optional[dict[str, float]] = None,
        target_map: Optional[dict[str, int]] = None,
        seed: int = 0,
        weight_aggregator_inst=None,
        kind="training",
        bs_allocator=None,
        physics_parameter_map: Optional[dict[int, tuple[float, ...]]] = None,
        physics_parameter_process_type: str = "hh",
    ):
        """
        Args:
            batch_size: Number of events per sampled batch.
            sample_ratio: process_type -> fraction of the batch. Defaults to
                {"dy": 0.25, "tt": 0.25, "hh": 0.5}.
            sub_sample_ratio: process_id -> relative importance multiplier within its type.
            min_size: Minimum number of events per process_id.
            target_map: process_type -> index in the one-hot target tensor. Defaults to
                {"hh": 0, "tt": 1, "dy": 2}.
            weight_aggregator_inst: Reference to the WeightAggregator that computed the
                weight statistics fed into this sampler's Processes. Not called directly
                by ProcessSampler — kept as a passive reference for downstream consumers.
            physics_parameter_map: process_id -> physics parameter values (e.g. kappa lambda) of
                the processes of *physics_parameter_process_type*. If empty or None, no physics
                parameters are attached to the batches.
            physics_parameter_process_type: Process type that carries the true physics parameter
                values. Processes of all other types get values drawn from its distribution.
        """
        self.registry = ProcessRegistry()
        self.cursors: dict[tuple[str, str], ProcessSampleCursor] = {}
        self.batch_size = batch_size
        self.sample_ratio = sample_ratio or {"dy": 0.25, "tt": 0.25, "hh": 0.5}
        self.sub_sample_ratio = sub_sample_ratio or {}
        self.target_map = target_map or {"hh": 0, "tt": 1, "dy": 2}
        self.weights_aggregator_inst = weight_aggregator_inst
        # self.allocator = BatchSizeAllocator(min_size=min_size)
        self.allocator = bs_allocator
        self.kind = kind
        self.seed = seed

        self.physics_parameter_map = physics_parameter_map or {}
        self.physics_parameter_process_type = physics_parameter_process_type
        # physics parameters of the last sampled batch per uid, so peek_batch returns the same values
        self._last_physics_parameters: dict[tuple[str, str], torch.Tensor] = {}

    @property
    def has_physics_parameters(self) -> bool:
        return bool(self.physics_parameter_map)

    def cursor_seed(self, uid: tuple[str, str]) -> int:
        """
        Derive a stable per-process seed from the sampler's base seed and the process uid.

        ``zlib.crc32`` is used instead of ``hash`` because string hashing is randomized per
        python process (PYTHONHASHSEED); the seed must be identical across runs, otherwise a
        restored cursor state would not match the cursor it is loaded into.

        Args:
            uid (tuple[str, str]): (process_type, process_id) of the process.

        Returns:
            int: Seed for the cursor of this process.
        """
        return self.seed + zlib.crc32(repr(uid).encode())

    def add_process_instance(self, process: Process, randomize: bool = False):
        """Register a Process with the sampler."""
        self.registry.add(process)
        # each process gets a unique seed by the sampler to decouple their random generators
        self.cursors[process.uid] = ProcessSampleCursor(process, randomize=randomize, seed=self.cursor_seed(process.uid))

    def state_dict(self) -> dict[tuple[str, str], dict]:
        """
        Iteration state of every registered cursor, keyed by uid. Only plain data
        (ints and tensors) ends up in here, so the result can go straight into torch.save.

        Returns:
            dict[tuple[str, str], dict]: uid -> cursor state, see ProcessSampleCursor.state_dict.
        """
        return {uid: cursor.state_dict() for uid, cursor in self.cursors.items()}

    def load_state_dict(self, state: dict[tuple[str, str], dict]) -> None:
        """
        Restore every cursor from a state produced by state_dict. The set of registered
        processes must match exactly: a cursor without state would silently continue at
        its own position and break the "same batches again" guarantee.

        Args:
            state (dict[tuple[str, str], dict]): Output of state_dict of a sampler over the same processes.

        Raises:
            ValueError: If the stored uids and the registered uids differ.
        """
        stored, registered = set(state), set(self.cursors)
        if stored != registered:
            raise ValueError(
                "Sampler state does not match registered processes.\n"
                f"Missing in state: {sorted(registered - stored)}\n"
                f"Unknown in state: {sorted(stored - registered)}"
            )
        for uid, cursor_state in state.items():
            self.cursors[uid].load_state_dict(cursor_state)

    def __contains__(self, uid: tuple[str, str]) -> bool:
        return uid in self.registry

    def __len__(self) -> int:
        return len(self.registry)

    def events_per_dataset(self) -> dict[tuple[str, str], int]:
        return {uid: len(p) for uid, p in self.registry.all().items()}

    def print_sample_rates(self):
        """Log the current sample_size of every registered process, grouped by process_type."""
        by_type: dict[str, list[str]] = defaultdict(list)
        for uid, proc in self.registry.all().items():
            process_type, pid = uid
            by_type[process_type].append(f"{pid} | {proc.sample_size}")

        msg = "\n".join(
            f"{process_type.upper()}:\n\t" + "\n\t".join(entries) for process_type, entries in by_type.items()
        )
        logger_inst.debug("Sample rates per process (PID | Sample Size)\n" + msg)

    def epoch_statistics(self) -> EpochOverview:
        """
        Collect how many iterations one epoch takes for every process and process_type.

        Uses the expected (non fluctuating) batch composition written by the
        BatchSizeAllocator, so the numbers are exact in expectation and independent of
        the rounding strategy. Requires that ``calculate_sample_size`` ran (training
        sampler) or that the sizes were copied in via ``load_process_weights_from``
        (validation sampler).

        Returns:
            EpochOverview: Per pid and per process_type statistics.

        Raises:
            RuntimeError: If called on a sampler that is not the training sampler.
        """
        unallocated = [uid for uid, proc in self.registry.all().items() if proc.expected_sample_size is None]
        if unallocated:
            raise RuntimeError(
                f"expected_sample_size not allocated for {unallocated}; "
                "run calculate_sample_size (training) or load_process_weights_from (validation) first"
            )
        per_pid: dict[tuple[str, str], EpochStatistic] = {}
        events_by_type: dict[str, int] = defaultdict(int)
        expected_by_type: dict[str, float] = defaultdict(float)
        for uid, proc in self.registry.all().items():
            per_pid[uid] = EpochStatistic(num_events=len(proc), expected_per_batch=proc.expected_sample_size)
            events_by_type[uid[0]] += len(proc)
            expected_by_type[uid[0]] += proc.expected_sample_size
        per_type = {
            process_type: EpochStatistic(num_events=events_by_type[process_type], expected_per_batch=expected)
            for process_type, expected in expected_by_type.items()
        }
        return EpochOverview(per_pid=per_pid, per_type=per_type)

    def print_epoch_statistics(self) -> None:
        """
        Log the epoch statistics as a table, processes sorted from most to least oversampled
        within their process_type, followed by the per type aggregation and the limiting pid.
        """
        overview = self.epoch_statistics()
        header = f"{'pid':>12} | {'events':>10} | {'per batch':>10} | {'it/epoch':>10}"
        lines: list[str] = []
        for process_type in self.registry.process_types:
            lines.append(f"{process_type.upper()}:\n\t{header}")
            pids = [uid for uid in overview.per_pid if uid[0] == process_type]
            for uid in sorted(pids, key=lambda u: overview.per_pid[u].iterations_per_epoch):
                stat = overview.per_pid[uid]
                lines.append(
                    f"\t{str(uid[1]):>12} | {stat.num_events:>10d} | {stat.expected_per_batch:>10.2f} | "
                    f"{stat.iterations_per_epoch:>10.1f}"
                )
            agg = overview.per_type[process_type]
            lines.append(
                f"\t{'total':>12} | {agg.num_events:>10d} | {agg.expected_per_batch:>10.2f} | "
                f"{agg.iterations_per_epoch:>10.1f}"
            )
        limiting = overview.limiting_pid
        lines.append(
            f"Limiting pid: {limiting} with {overview.per_pid[limiting].iterations_per_epoch:.1f} iterations per epoch"
        )
        logger_inst.info(f"Epoch statistics (batch size {self.batch_size})\n" + "\n".join(lines))

    def calculate_sample_size(self, process_type: str):
        """
        Draw the per-process event counts of the next batch for one process_type and
        write them into the processes. Called before every batch by ``sample_batch``.
        A stochastic rounding strategy gets a fresh draw each time.
        A deterministic strategy returns the same counts on every call.

        Args:
            process_type (str): Parent process whose sub-processes are allocated.

        Raises:
            ValueError: If the batch size is too small to be split.
        """
        if self.batch_size <= 1:
            raise ValueError("Batch size <= 1 is not supported. Try a number big enough to be representative.")

        procs_by_pid = self.registry.by_type(process_type)

        weights_by_pid = {
            pid: proc.weights_statistics.normalization_whole_sum.item() for pid, proc in procs_by_pid.items()
        }
        sub_batch_size = int(self.batch_size * self.sample_ratio[process_type])

        # allocate describes the actual algorithm, can be swapped out freely.
        sizes, expected_sizes, relative_weights, post_relative_weights = self.allocator.allocate(
            weights_by_pid=weights_by_pid,
            sub_sample_ratio=self.sub_sample_ratio,
            sub_batch_size=sub_batch_size,
            sample_ratio_for_type=self.sample_ratio[process_type],
        )
        for pid, size in sizes.items():
            procs_by_pid[pid].sample_size = size
        for pid, rel_w in relative_weights.items():
            procs_by_pid[pid].relative_weight = rel_w
        for pid, post_rel_w in post_relative_weights.items():
            procs_by_pid[pid].post_relative_weight = post_rel_w
        for pid, expected_size in expected_sizes.items():
            procs_by_pid[pid].expected_sample_size = expected_size

    def redraw_sample_sizes(self):
        """Redraw the batch composition of every process_type, see calculate_sample_size."""
        for process_type in self.registry.process_types:
            self.calculate_sample_size(process_type=process_type)

    def load_process_weights_from(self, other: "ProcessSampler"):
        """
        Copy attributes from every process in *other* into the matching process here
        (matched by uid). Other is another ProcessSampler, like Training.
        To define which attributes are shared, change the class attribute called 'shared_attributes'.
        """
        for uid, proc in self.registry.all().items():
            if uid in other:
                for shared_attribute in self.shared_attributes:
                    other_uid = other.registry[uid]
                    other_attr_value = getattr(other_uid, shared_attribute)
                    setattr(proc, shared_attribute, other_attr_value)

    # --- Physics Parameters ---
    def physics_parameter_distribution(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Distribution of the physics parameters within a batch, given by the processes of
        ``physics_parameter_process_type``. Each process contributes its values with its
        expected share of the batch (``post_relative_weight``).

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Values of shape (num_processes, num_parameters)
                and probabilities of shape (num_processes,).

        Raises:
            RuntimeError: If the shares are not calculated yet, e.g. a validation sampler before
                ``load_process_weights_from`` was called.
        """
        procs_by_pid = self.registry.by_type(self.physics_parameter_process_type)
        pids = sorted(procs_by_pid)
        values = torch.tensor([self.physics_parameter_map[pid] for pid in pids], dtype=torch.float32)
        probs = torch.tensor([procs_by_pid[pid].post_relative_weight for pid in pids], dtype=torch.float32)
        if probs.sum() <= 0:
            raise RuntimeError(
                f"{self.kind}: batch shares of '{self.physics_parameter_process_type}' processes are not set, "
                "physics parameters can not be drawn. Calculate sample sizes or load them from the training sampler."
            )
        return values, probs / probs.sum()

    def draw_physics_parameters(
        self,
        uid: tuple[str, int],
        n: int,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """
        Physics parameters for *n* events of the process *uid*.
        Processes of ``physics_parameter_process_type`` get their true values, all others get values
        drawn from ``physics_parameter_distribution``, so the physics parameters carry no class information.

        Args:
            uid (tuple[str, int]): (process_type, process_id) of the process.
            n (int): Number of events.
            generator (torch.Generator, optional): Generator used for the random draw. Defaults to None,
                which uses the global torch generator.

        Returns:
            torch.Tensor: Tensor of shape (n, num_parameters).
        """
        process_type, pid = uid
        if process_type == self.physics_parameter_process_type:
            values = torch.tensor(self.physics_parameter_map[pid], dtype=torch.float32)
            return values.expand(n, -1).clone()

        values, probs = self.physics_parameter_distribution()
        if n == 0:
            return values[:0]
        idx = torch.multinomial(probs, n, replacement=True, generator=generator)
        return values[idx]

    def _batch_physics_parameters(
        self,
        uid: tuple[str, int],
        n: int,
        cursor_method: str,
        device: torch.device = CPU_DEVICE,
    ) -> torch.Tensor:
        """
        Physics parameters of a sampled or peeked batch of process *uid*.
        Sampling draws new values and remembers them, peeking returns the remembered values.
        """
        if cursor_method == "peek":
            if uid not in self._last_physics_parameters:
                raise RuntimeError("No batch has been sampled yet. Call sample_batch() before peek_batch().")
            return self._last_physics_parameters[uid].to(device)

        parameters = self.draw_physics_parameters(uid, n)
        self._last_physics_parameters[uid] = parameters
        return parameters.to(device)

    # --- Sample Mechanism ---
    def sorted_pid_registry(self) -> Iterable[tuple[int, Process]]:
        """Small helper that returns an iterable of all registered processes, sorted by process id.

        Returns:
            Iterable[tuple[int, Process]]: Sorted Dictionary iterable, where process id is key and Process is value.
        """
        return sorted(self.registry.all(), key=lambda u: u[1])

    def _aggregate_batch(
        self,
        sample_from: list[str],
        cursor_method: str,
        device: torch.device = CPU_DEVICE,
    ) -> dict[str, torch.tensor]:
        """
        Shared aggregation logic for sample_batch/peek_batch: calls cursor_method
        (either "sample" or "peek") on every registered process's cursor, in pid order,
        and concatenates each attribute across processes.

        Args:
            sample_from: Attribute names to sample from each process (e.g.
                ["continuous", "categorical", "targets"]).
            cursor_method: Name of the ProcessSampleCursor method to call ("sample" or "peek").
            device: Device to move the final tensors to.
        Returns:
            dict[attribute, Tensor], keys from sample_from, values are concatenated across all processes.
            If physics parameters are configured, they are added under "physics_parameters".
        """
        events: dict[str, list[torch.Tensor]] = defaultdict(list)

        for uid in self.sorted_pid_registry():
            cursor = self.cursors[uid]
            method = getattr(cursor, cursor_method)
            batch = method(sample_from, device=device)
            if self.has_physics_parameters:
                batch["physics_parameters"] = self._batch_physics_parameters(
                    uid, n=len(batch["sample_weights"]), cursor_method=cursor_method, device=device,
                )
            for attribute, sampled in batch.items():
                events[attribute].append(sampled)

        return {attribute: torch.concatenate(tensors, dim=0).to(device) for attribute, tensors in events.items()}

    def sample_batch(self, sample_from: list[str], device: torch.device = CPU_DEVICE) -> dict[str, torch.Tensor]:
        """
        Redraw the batch composition, then sample ``sample_size`` events from every
        registered process and concatenate them.
        """
        self.redraw_sample_sizes()
        return self._aggregate_batch(cursor_method="sample", sample_from=sample_from, device=device)

    def peek_batch(self, sample_from: list[str], device: torch.device = CPU_DEVICE) -> dict[str, torch.Tensor]:
        """
        Reconstruct the last batch produced by sample_batch(), without advancing any
        cursor.

        Raises:
            RuntimeError: If sample_batch() hasn't been called yet for some process
                (propagated from ProcessSampleCursor.peek()).
        """
        return self._aggregate_batch(cursor_method="peek", sample_from=sample_from, device=device)

    def peek_process_ids(self) -> torch.Tensor:
        """
        Process id of every event of the last batch produced by sample_batch(), in the same
        order as the events returned by peek_batch().

        Raises:
            RuntimeError: If sample_batch() hasn't been called yet for some process.

        Returns:
            torch.Tensor: Tensor of shape (num_events,) with the process id per event.
        """
        process_ids = []
        for uid in self.sorted_pid_registry():
            last_idx = self.cursors[uid].last_idx
            if last_idx is None:
                raise RuntimeError("No batch has been sampled yet. Call sample_batch() before peek_process_ids().")
            process_ids.append(torch.full((len(last_idx),), uid[1], dtype=torch.int64))
        return torch.cat(process_ids)

    def full_pass(self, sample_from: list[str], batch_size: int = -1, device: torch.device = CPU_DEVICE):
        """
        Walk through every registered process's full data exactly once, process by
        process, using each process's own generator(). Batch composition is deactivated
        for this method.

        Args:
            sample_from: Attribute names to gather.
            batch_size: Chunk size per generator step (-1 = whole process at once).
            device: Device to move tensors to.

        Yields:
            (uid, batch_dict) tuples — uid tells you which process the batch came from.
        """
        # fresh generator with fixed seed, so every full pass sees the same physics parameters
        physics_parameter_rng = torch.Generator()
        physics_parameter_rng.manual_seed(self.seed)

        for uid in self.sorted_pid_registry():
            cursor = self.cursors[uid]
            for batch in cursor.generator(sample_from, batch_size, device):
                if self.has_physics_parameters:
                    batch["physics_parameters"] = self.draw_physics_parameters(
                        uid, n=len(batch["sample_weights"]), generator=physics_parameter_rng,
                    ).to(device)
                yield uid, batch

    def balance_physics_parameter_points(self):
        """
        Scale the sub sample ratio of every process of ``physics_parameter_process_type``, such that each
        physics parameter point gets the same share of the batch, independent of its cross section.
        Already configured sub sample ratios are kept as additional multiplier.
        """
        procs_by_pid = self.registry.by_type(self.physics_parameter_process_type)
        yields = {pid: proc.weights_statistics.normalization_whole_sum.item() for pid, proc in procs_by_pid.items()}
        mean_yield = sum(yields.values()) / len(yields)

        # copy, the ratios are shared with the config and other samplers
        self.sub_sample_ratio = dict(self.sub_sample_ratio)
        for pid, pid_yield in yields.items():
            self.sub_sample_ratio[pid] = self.sub_sample_ratio.get(pid, 1) * mean_yield / pid_yield

    def check_physics_parameter_map(self):
        """
        Every process of ``physics_parameter_process_type`` needs physics parameter values.

        Raises:
            KeyError: If a registered process has no physics parameter values.
        """
        pids = set(self.registry.by_type(self.physics_parameter_process_type))
        missing = sorted(pids - set(self.physics_parameter_map))
        if missing:
            raise KeyError(
                f"{self.kind}: process ids {missing} of type '{self.physics_parameter_process_type}' "
                "have no physics parameter values, add them to DataConfig.physics_parameters"
            )

    def missing_processes(self) -> bool:
        """
        Checks if all requested sub-samples actually are registed.
        When mismatch exist stem a warning.

        Returns (bool): True, if any requested sample is mising.
        """

        requested_sub_samples = set(self.sub_sample_ratio.keys())
        # pid of all registered processes
        registered_processes = set([pid[1] for pid in self.registry.all().keys()])
        # check if requested process ideas exist in sampler
        missing = sorted(requested_sub_samples - registered_processes)
        if missing:
            logger_inst.warning(f"requested pids {missing} are not within the sampler and get dummy weight of 1")
        return bool(missing)


def create_sampler(
    events: dict, weight_aggregator_inst, full_config: FullConfig, seed: int, train: bool = False
) -> ProcessSampler:
    """
    Build a ProcessSampler from raw per-uid event dicts, wrapping each into a Process
    and registering it. If train=True, also computes sample sizes for every process_type.

    Args:
        events: dict[uid, dict] with keys "continuous", "categorical", "normalization_weights", "product_of_weights", "evaluation_mask". Consumed (popped) during construction.
        weight_aggregator_inst: WeightAggregator whose .weights[uid] gives a WeightStatistics for each uid in events.
        full_config (FullConfig): FullConfig instance object. All necessary arguments a picked by the program itself.
        seed (int): Base seed of the sample cursors, the seed of the trained member.
        train (bool): Is a training or validation sampler created.
    Returns:
        A populated ProcessSampler.

    Raises:
        ValueError: If events is empty.
    """

    if not events:
        raise ValueError("Sampler is not created due to feeding empty events")

    batch_strategy = init_strategy(sampler_config=full_config.sampler_config)
    batch_size_allocator = BatchSizeAllocator(rounding=batch_strategy)

    kind = ("training" if train else "validation")

    dataset_config = full_config.dataset_config
    # process_id -> values of all physics parameters, e.g. {21101: (1.0,)}
    physics_parameter_map = {}
    if dataset_config.has_physics_parameters:
        pids = set.intersection(*(set(values) for values in dataset_config.physics_parameters.values()))
        physics_parameter_map = {pid: dataset_config.physics_parameter_values(pid) for pid in pids}

    process_sampler = ProcessSampler(
        batch_size=full_config.training_config.training_batch_size,
        sample_ratio=(full_config.sampler_config.sample_ratio or {"dy": 0.25, "tt": 0.25, "hh": 0.5}),
        target_map=full_config.dataset_config.target_map,
        weight_aggregator_inst=weight_aggregator_inst,
        sub_sample_ratio=full_config.sampler_config.sub_process_ratio_map,
        bs_allocator=batch_size_allocator,
        seed=seed,
        kind=kind,
        physics_parameter_map=physics_parameter_map,
        physics_parameter_process_type=dataset_config.physics_parameter_process_type,
    )

    # processes of the physics parameter type without values in DataConfig.physics_parameters are not trained on
    # they stay in the cache and are evaluated, ex. a kappa lambda point left out of the training of a pNN
    # by removing its process id from DataConfig.physics_parameters, while its events are scored by bbtt-evaluate
    left_out = []
    for uid in list(events.keys()):
        process_type, process_id = uid
        if (
            physics_parameter_map
            and process_type == dataset_config.physics_parameter_process_type
            and process_id not in physics_parameter_map
        ):
            del events[uid]
            left_out.append(process_id)
            continue

        logger_inst.debug(
            f"{kind}: Add {process_type} pid: {process_id}"
        )
        arrays = events.pop(uid)

        num_events = len(arrays["continuous"])
        target_value = full_config.dataset_config.target_map[process_type]
        num_of_targets = len(full_config.dataset_config.target_map)
        target = torch.zeros(size=(num_events, num_of_targets), dtype=torch.float32)
        target[:, target_value] = 1.0

        process = Process(
            continuous=arrays["continuous"],
            categorical=arrays["categorical"],
            target=target,
            normalization_weights=arrays["normalization_weights"],
            product_of_weights=arrays["product_of_weights"],
            weights_statistics=weight_aggregator_inst.weights[uid],
            evaluation_space_mask=arrays["evaluation_mask"],
            process_id=process_id,
            process_type=process_type,
        )
        process_sampler.add_process_instance(process, randomize=True)

    if left_out:
        logger_inst.info(
            f"{kind}: process ids {sorted(left_out)} of type '{dataset_config.physics_parameter_process_type}' have no "
            "values in DataConfig.physics_parameters, they are left out of the sampler (still evaluated)"
        )

    # extra kappa lambda points as mixtures of the simulated samples of this split, added before the
    # balancing so that every point (simulated or augmented) gets the same share of the batch
    if dataset_config.has_augmentation:
        if full_config.loss_config.loss_fn != "cross_entropy":
            # the augmented processes carry signal yield on top of the simulated ones, a loss on
            # physics yields (e.g. the Asimov significance) would count that signal twice
            raise ValueError(
                f"Augmented kappa lambda points are only supported for the cross_entropy loss, "
                f"got {full_config.loss_config.loss_fn}. Set DataConfig.augmented_physics_parameter_values = {{}}"
            )
        accepted = augment_kl_points(process_sampler, dataset_config, seed=seed)
        if train:
            # stored with the config in the checkpoint, e.g. for the default hypotheses of the evaluation
            dataset_config.accepted_augmented_physics_parameter_values = {"kl": accepted}

    if process_sampler.has_physics_parameters:
        process_sampler.check_physics_parameter_map()
        if dataset_config.balance_physics_parameter_points:
            process_sampler.balance_physics_parameter_points()

    if train:
        process_sampler.missing_processes()

        for process_type in process_sampler.registry.process_types:
            process_sampler.calculate_sample_size(process_type=process_type)

    return process_sampler
