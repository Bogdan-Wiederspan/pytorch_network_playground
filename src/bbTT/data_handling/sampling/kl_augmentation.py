"""
Augmented kappa lambda points for the kappa lambda conditioned network (pNN).

For ggF HH production the differential yield is quadratic in kappa lambda (box, interference, triangle):

    f(x; kl) = A(x) + kl * B(x) + kl^2 * C(x)

so the distribution at any kl is an exact linear combination of the simulated samples j (yield Y_j,
normalized shape p_j):

    f(x; kl) = sum_j lambda_j * Y_j * p_j(x)    with    sum_j lambda_j * (1, kl_j, kl_j^2) = (1, kl, kl^2)

Its normalized shape is the mixture sum_j c_j * p_j with shares c_j = lambda_j * Y_j / sum_k lambda_k * Y_k,
sum_j c_j = 1. Some shares are negative in general. Without signed loss weights they can not be represented,
so negative shares are clipped: the negative share s = sum_{c_j < 0} |c_j| is dropped and the positive shares
are renormalized by 1 + s. The clipped point equals the true shape mixed with a fraction s / (1 + s) of the
dropped samples' shapes. A point is only used if s is below a threshold.

With more than three simulated points the solution is not unique. The one with the smallest s is used, which
is the one with the smallest sum_j |c_j| = 1 + 2 s. That optimum of a linear program always uses at most three
samples, so all triples of simulated points are enumerated, which is exact and needs no solver.

An accepted point becomes an extra process of the signal process type in each sampler (training and validation,
each from its own split): a fixed random subset of rows of every source sample, with numbers of rows in the
ratio of the clipped shares. The training loss is unweighted within a batch, so the event counts define the shape
the network sees. The weights of every block are rescaled so that the weighted shares and the total yield match
the combination as well. The simulated samples stay in the sampler unchanged.

Run as script to print the yields of the simulated samples and the negative share of candidate points,
computed from the event cache of the current config:

    python -m bbTT.data_handling.sampling.kl_augmentation --kl -1 -0.5 0.5 6
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import math
import zlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from bbTT.data_handling.sampling.process import Process
    from bbTT.data_handling.sampling.sampler import ProcessSampler

# virtual process ids of augmented points, AUGMENTED_PID_OFFSET + round(1000 * kl), far away from all real ids
AUGMENTED_PID_OFFSET = 9_000_000


@dataclass(frozen=True)
class KlCombination:
    """
    Linear combination of simulated samples that reproduces one kappa lambda point.

    Attributes:
        target_kl (float): kappa lambda of the combination.
        lambdas (dict[int, float]): Coefficient per source process id, acting on the yield weighted distributions.
        shares (dict[int, float]): Signed share c_j of each source in the normalized shape, sums to 1.
        negative_share (float): s = sum of the negative shares.
        expected_yield (float): sum_j lambda_j * Y_j, the predicted yield at target_kl.
    """

    target_kl: float
    lambdas: dict[int, float]
    shares: dict[int, float]
    negative_share: float
    expected_yield: float

    @property
    def contamination(self) -> float:
        """Fraction of the clipped mixture that does not belong to the true shape, s / (1 + s)."""
        return self.negative_share / (1.0 + self.negative_share)

    @property
    def clipped_shares(self) -> dict[int, float]:
        """Shares after dropping the negative ones, renormalized to 1. Sources with zero share are left out."""
        positive = {pid: share for pid, share in self.shares.items() if share > 0}
        total = sum(positive.values())
        return {pid: share / total for pid, share in positive.items()}

    @property
    def dropped(self) -> tuple[int, ...]:
        """Source process ids whose negative share is dropped by the clipping."""
        return tuple(pid for pid, share in self.shares.items() if share < 0)


def _solve_triple(target_kl: float, kls: tuple[float, float, float]) -> np.ndarray:
    """Coefficients of the three points kls that reproduce (1, kl, kl^2), i.e. Lagrange interpolation."""
    vandermonde = np.array([[1.0, 1.0, 1.0], list(kls), [k**2 for k in kls]], dtype=np.float64)
    return np.linalg.solve(vandermonde, np.array([1.0, target_kl, target_kl**2], dtype=np.float64))


def kl_combination(target_kl: float, basis_kl: dict[int, float], yields: dict[int, float]) -> KlCombination:
    """
    Combination of simulated samples with the smallest negative share that reproduces *target_kl*.

    Args:
        target_kl (float): kappa lambda to reproduce.
        basis_kl (dict[int, float]): kappa lambda per simulated process id, at least three distinct values.
        yields (dict[int, float]): Post-selection yield per simulated process id.

    Returns:
        KlCombination: The combination, sources that are not used have coefficient 0.

    Raises:
        ValueError: If fewer than three distinct kappa lambda values are given, a yield is missing or not positive,
            or no combination with a positive expected yield exists.
    """
    pids = sorted(basis_kl, key=lambda pid: basis_kl[pid])
    if len({basis_kl[pid] for pid in pids}) != len(pids) or len(pids) < 3:
        raise ValueError(f"Need at least three distinct kappa lambda values, got {basis_kl}")
    for pid in pids:
        if pid not in yields or not yields[pid] > 0:
            raise ValueError(f"Missing or non-positive yield for process id {pid}: {yields.get(pid)}")

    best = None
    for triple in itertools.combinations(pids, 3):
        coefficients = _solve_triple(target_kl, tuple(basis_kl[pid] for pid in triple))
        lambdas = {pid: 0.0 for pid in pids}
        lambdas.update(zip(triple, coefficients.tolist()))
        expected_yield = sum(lambdas[pid] * yields[pid] for pid in pids)
        if not expected_yield > 0:
            continue
        shares = {pid: lambdas[pid] * yields[pid] / expected_yield for pid in pids}
        negative_share = -sum(share for share in shares.values() if share < 0)
        if best is None or negative_share < best.negative_share - 1e-12:
            best = KlCombination(
                target_kl=float(target_kl),
                lambdas=lambdas,
                shares=shares,
                negative_share=negative_share,
                expected_yield=expected_yield,
            )
    if best is None:
        raise ValueError(f"No combination with positive expected yield for kappa lambda {target_kl}")
    return best


def allowed_intervals(
    grid: np.ndarray,
    negative_shares: np.ndarray,
    max_negative_share: float,
) -> list[tuple[float, float]]:
    """
    Intervals of *grid* in which the negative share stays at or below *max_negative_share*.

    Args:
        grid (np.ndarray): Sorted kappa lambda values.
        negative_shares (np.ndarray): Negative share s at each grid value, see kl_combination.
        max_negative_share (float): Threshold.

    Returns:
        list[tuple[float, float]]: (first, last) grid value of every allowed interval.
    """
    intervals, start, previous = [], None, None
    for kl, share in zip(grid, negative_shares):
        ok = share <= max_negative_share + 1e-12
        if ok and start is None:
            start = kl
        if not ok and start is not None:
            intervals.append((start, previous))
            start = None
        previous = kl
    if start is not None:
        intervals.append((start, grid[-1]))
    return intervals


def quadratic_closure(basis_kl: dict[int, float], yields: dict[int, float]) -> dict[int, float]:
    """
    Relative deviation of each yield from the quadratic through the other samples (needs at least four samples).

    The post-selection yield is quadratic in kappa lambda, so large deviations point to a wrong normalization
    (e.g. cross section) of a sample. Deviations at the percent level are expected from the limited MC statistics.

    Returns:
        dict[int, float]: Process id -> (predicted - actual) / actual, predicted from the other samples.
    """
    closure = {}
    for pid in basis_kl:
        others = {other: basis_kl[other] for other in basis_kl if other != pid}
        combination = kl_combination(basis_kl[pid], others, yields)
        closure[pid] = combination.expected_yield / yields[pid] - 1.0
    return closure


def augmented_pid(kl: float) -> int:
    """
    Virtual process id of the augmented point at *kl*. Stable across runs, so checkpoints (sampler states)
    and monitoring refer to the same id, and an int like real ids, which are sorted and written into tensors.

    Raises:
        ValueError: If |kl| is too large to keep the id away from real process ids.
    """
    if not abs(kl) < 1000:
        raise ValueError(f"Augmented kappa lambda must satisfy |kl| < 1000, got {kl}")
    return AUGMENTED_PID_OFFSET + int(round(1000 * kl))


def mixture_counts(shares: dict[int, float], available: dict[int, int]) -> dict[int, int]:
    """
    Number of rows taken from every source, in the ratio of *shares* and as many as possible without
    taking a row twice: the source that runs out first is used completely.

    Args:
        shares (dict[int, float]): Positive share per source, summing to 1.
        available (dict[int, int]): Number of rows per source.

    Returns:
        dict[int, int]: Rows per source with a positive share.
    """
    total = min(available[pid] / share for pid, share in shares.items() if share > 0)
    return {
        pid: min(available[pid], int(math.floor(share * total + 1e-6)))
        for pid, share in shares.items()
        if share > 0
    }


def build_augmented_process(
    combination: KlCombination,
    sources: dict[int, Process],
    process_id: int,
    seed: int,
) -> Process:
    """
    Build the process of one augmented point from the source processes of one split.

    Every source with a positive clipped share contributes a fixed random subset of its rows (without
    replacement), with numbers of rows in the ratio of the clipped shares. The weights of each block are
    rescaled, such that block j carries w_j times the weight of the whole source in this split, with
    w_j = clipped share * expected yield / source yield. The weight statistics are combined with the same w_j,
    so the augmented process has the yield predicted at its kappa lambda.

    Args:
        combination (KlCombination): Combination of the point, see kl_combination.
        sources (dict[int, Process]): Simulated processes of this split by process id.
        process_id (int): Process id of the new process, see augmented_pid.
        seed (int): Seed of the row selection.

    Returns:
        Process: The augmented process, with the process type of the sources.
    """
    import torch

    from bbTT.data_handling.sampling.process import Process
    from bbTT.data_handling.sampling.weight import WeightStatistics

    shares = combination.clipped_shares
    yields = {pid: sources[pid].weights_statistics.product_whole_sum.item() for pid in shares}
    coefficients = {pid: share * combination.expected_yield / yields[pid] for pid, share in shares.items()}
    counts = mixture_counts(shares, {pid: len(sources[pid]) for pid in shares})

    generator = torch.Generator()
    generator.manual_seed(seed)
    columns = {"continuous": [], "categorical": [], "targets": [], "evaluation_space_mask": []}
    weights = {"normalization_weights": [], "product_of_weights": []}
    for pid in sorted(counts):
        source = sources[pid]
        idx = torch.randperm(len(source), generator=generator)[: counts[pid]]
        for column, blocks in columns.items():
            blocks.append(getattr(source, column)[idx])
        for column, blocks in weights.items():
            source_weights = getattr(source, column)
            block = source_weights[idx]
            block_sum = block.double().sum()
            # an all-zero block keeps zero weight, its events still shape the unweighted training mixture
            scale = coefficients[pid] * source_weights.double().sum() / block_sum if block_sum != 0 else 0.0
            blocks.append((block.double() * scale).to(source_weights.dtype))

    process_type = next(iter(sources.values())).process_type
    statistics = WeightStatistics(**{
        field.name: sum(coefficients[pid] * getattr(sources[pid].weights_statistics, field.name) for pid in coefficients)
        for field in dataclasses.fields(WeightStatistics)
    })
    return Process(
        continuous=torch.cat(columns["continuous"]),
        categorical=torch.cat(columns["categorical"]),
        target=torch.cat(columns["targets"]),
        normalization_weights=torch.cat(weights["normalization_weights"]),
        product_of_weights=torch.cat(weights["product_of_weights"]),
        weights_statistics=statistics,
        evaluation_space_mask=torch.cat(columns["evaluation_space_mask"]),
        process_id=process_id,
        process_type=process_type,
    )


def augment_kl_points(process_sampler: ProcessSampler, dataset_config, seed: int) -> tuple[float, ...]:
    """
    Add the configured augmented kappa lambda points that pass the threshold to *process_sampler*.

    The combinations use the yields of the whole datasets (``product_whole_sum``), which do not depend on
    the split: training and validation sampler accept the same points with the same mixtures and process ids,
    each built from the rows of its own split.

    Args:
        process_sampler (ProcessSampler): Sampler with the simulated processes already registered.
        dataset_config (DataConfig): Provides the simulated and augmented points and the threshold.
        seed (int): Base seed of the row selection.

    Returns:
        tuple[float, ...]: The accepted kappa lambda values, sorted.

    Raises:
        KeyError: If a simulated kappa lambda sample is missing in the sampler.
        ValueError: If the settings are invalid or an augmented process id is already taken.
    """
    from bbTT.monitoring.logger.logger import get_logger

    logger_inst = get_logger(__name__)
    if not dataset_config.has_augmentation:
        return ()
    dataset_config.check_augmentation()

    sources = process_sampler.registry.by_type(dataset_config.physics_parameter_process_type)
    basis_kl = {int(pid): float(kl) for pid, kl in dataset_config.physics_parameters["kl"].items()}
    missing = sorted(set(basis_kl) - set(sources))
    if missing:
        raise KeyError(f"{process_sampler.kind}: simulated kappa lambda samples {missing} are missing, can not augment")
    sources = {pid: sources[pid] for pid in basis_kl}
    yields = {pid: source.weights_statistics.product_whole_sum.item() for pid, source in sources.items()}
    threshold = dataset_config.augmentation_max_negative_share

    accepted, lines = [], []
    for kl in sorted(float(v) for v in dataset_config.augmented_physics_parameter_values["kl"]):
        combination = kl_combination(kl, basis_kl, yields)
        is_accepted = combination.negative_share <= threshold
        dropped = ", ".join(f"kl={basis_kl[pid]:g}" for pid in combination.dropped) or "-"
        mixture = ", ".join(f"kl={basis_kl[pid]:g}: {share:.3f}" for pid, share in combination.clipped_shares.items())
        lines.append(
            f"\t{kl:>6g} | {'accepted' if is_accepted else 'REJECTED':>8} | {combination.negative_share:>6.1%} | "
            f"{combination.contamination:>6.1%} | {dropped:>12} | {mixture}"
        )
        if not is_accepted:
            logger_inst.warning(
                f"{process_sampler.kind}: augmented kappa lambda {kl:g} rejected, negative share "
                f"{combination.negative_share:.1%} > {threshold:.1%}"
            )
            continue

        pid = augmented_pid(kl)
        if pid in process_sampler.physics_parameter_map or (dataset_config.physics_parameter_process_type, pid) in process_sampler:
            raise ValueError(f"Process id {pid} of augmented kappa lambda {kl:g} is already taken")
        row_seed = seed + zlib.crc32(repr(("kl_augmentation", kl)).encode())
        process = build_augmented_process(combination, sources, process_id=pid, seed=row_seed)
        process_sampler.add_process_instance(process, randomize=True)
        process_sampler.physics_parameter_map[pid] = (kl,)
        accepted.append(kl)

    logger_inst.info(
        f"{process_sampler.kind}: augmented kappa lambda points (threshold s <= {threshold:.1%})\n"
        f"\t{'kl':>6} | {'status':>8} | {'s':>6} | {'contam.':>6} | {'dropped':>12} | mixture after clipping\n"
        + "\n".join(lines)
    )
    return tuple(accepted)


def _format_intervals(intervals: list[tuple[float, float]]) -> str:
    parts = [f"{low:g}" if np.isclose(low, high) else f"[{low:.2f}, {high:.2f}]" for low, high in intervals]
    return ", ".join(parts) if parts else "none"


def load_signal_yields(dataset_config, process_type: str, pids: list[int], k_fold: int) -> dict[int, dict[str, float]]:
    """
    Sum the weights of the signal samples over all configured eras and all folds, read from the memory-mapped
    event cache.

    Args:
        dataset_config (DataConfig): Config of the cache.
        process_type (str): Process type of the signal samples.
        pids (list[int]): Process ids to sum.
        k_fold (int): Number of folds of the cache (``training_config.k_fold``).

    Returns:
        dict[int, dict[str, float]]: Process id -> {"events", "normalization", "product"} summed over eras and folds.

    Raises:
        FileNotFoundError: If a fold of an era is not cached for this config yet.
    """
    from bbTT.data_handling.cache import DataCacher

    cache = DataCacher(config=dataset_config)
    sums = {pid: {"events": 0.0, "normalization": 0.0, "product": 0.0} for pid in pids}
    for era in dataset_config.ordered_eras:
        for fold in range(k_fold):
            if not cache.fold_path(era, fold, k_fold).exists():
                raise FileNotFoundError(
                    f"No event cache for era {era}, fold {fold} at {cache.fold_path(era, fold, k_fold)}. "
                    "Build the cache with this config first (bbtt-build-cache or a training)."
                )
            events = cache.load_fold(era, fold, k_fold)
            for uid, columns in events.items():
                if uid[0] != process_type or int(uid[1]) not in sums:
                    continue
                entry = sums[int(uid[1])]
                entry["events"] += len(columns["normalization_weights"])
                entry["normalization"] += columns["normalization_weights"].double().sum().item()
                entry["product"] += columns["product_of_weights"].double().sum().item()
            del events
    missing = [pid for pid, entry in sums.items() if entry["events"] == 0]
    if missing:
        raise KeyError(f"Signal process ids {missing} not found in the cache of eras {dataset_config.eras}")
    return sums


# approximate inclusive ggF HH cross section in fb (NNLO, mH = 125 GeV), only to cross check the sample normalization
def _inclusive_xsec(kl: float) -> float:
    return 70.39 - 50.41 * kl + 11.06 * kl**2


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Print the yields of the simulated kappa lambda samples and, for candidate kappa lambda points, the share "
            "of negative coefficients (s) that clipping would drop. Yields are read from the event cache of the "
            "current config."
        )
    )
    parser.add_argument(
        "--kl",
        type=float,
        nargs="+",
        default=None,
        help="Candidate kappa lambda points (default: DataConfig.augmented_physics_parameter_values)",
    )
    parser.add_argument(
        "--max_negative_share",
        type=float,
        default=None,
        help="Threshold for accepting a point (default: DataConfig.augmentation_max_negative_share)",
    )
    parser.add_argument(
        "--weight",
        choices=("product", "normalization"),
        default="product",
        help="Weights that define the yields: product of all weights (default) or normalization weight only",
    )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.02, 0.05, 0.10, 0.15, 0.20],
        help="Thresholds for the table of allowed kappa lambda intervals",
    )
    args = parser.parse_args(argv)

    from bbTT.configs.full_config import FullConfig

    full_config = FullConfig()
    dataset_config = full_config.dataset_config
    if set(dataset_config.physics_parameters) != {"kl"}:
        raise ValueError(f"Augmentation needs exactly the physics parameter 'kl', got {dataset_config.physics_parameter_names}")
    basis_kl = {int(pid): float(kl) for pid, kl in dataset_config.physics_parameters["kl"].items()}
    pids = sorted(basis_kl, key=lambda pid: basis_kl[pid])
    if args.kl is None:
        args.kl = list(dataset_config.augmented_physics_parameter_values.get("kl", ()))
    if not args.kl:
        parser.error("No candidate points: augmentation is not configured, pass them with --kl")
    if args.max_negative_share is None:
        args.max_negative_share = dataset_config.augmentation_max_negative_share

    sums = load_signal_yields(
        dataset_config, dataset_config.physics_parameter_process_type, pids, k_fold=full_config.training_config.k_fold,
    )
    yields = {pid: sums[pid][args.weight] for pid in pids}

    # --- yields of the simulated samples ---
    sm_pid = next((pid for pid in pids if np.isclose(basis_kl[pid], 1.0)), pids[0])
    print(f"\nEras {', '.join(dataset_config.ordered_eras)}, yields from the '{args.weight}' weights\n")
    print("| pid | kl | events | sum normalization w. | sum product w. | yield / yield(kl=1) | incl. xsec / xsec(kl=1) | acceptance rel. to kl=1 |")
    print("|---|---|---|---|---|---|---|---|")
    for pid in pids:
        kl = basis_kl[pid]
        yield_ratio = yields[pid] / yields[sm_pid]
        xsec_ratio = _inclusive_xsec(kl) / _inclusive_xsec(basis_kl[sm_pid])
        print(
            f"| {pid} | {kl:g} | {sums[pid]['events']:.0f} | {sums[pid]['normalization']:.4g} | {sums[pid]['product']:.4g} "
            f"| {yield_ratio:.3f} | {xsec_ratio:.3f} | {yield_ratio / xsec_ratio:.3f} |"
        )
    print(
        "\nThe acceptance column should be of order 1: it differs from 1 only because the shapes differ "
        "(harder m_HH spectrum, higher acceptance). Far off values point to a wrong sample normalization."
    )

    # --- consistency of the yields with a quadratic ---
    if len(pids) >= 4:
        closure = quadratic_closure(basis_kl, yields)
        print("\nQuadratic closure: yield predicted from the other samples vs. actual yield")
        print("| pid | kl | deviation |")
        print("|---|---|---|")
        for pid in pids:
            print(f"| {pid} | {basis_kl[pid]:g} | {closure[pid]:+.2%} |")

    # --- candidate points ---
    print(f"\nCandidate points (accepted if s <= {args.max_negative_share:.0%})")
    header = " | ".join(f"share {pid} (kl={basis_kl[pid]:g})" for pid in pids)
    print(f"| kl | s | contamination | status | dropped | {header} |")
    print("|---|---|---|---|---|" + "---|" * len(pids))
    for kl in args.kl:
        combination = kl_combination(kl, basis_kl, yields)
        status = "accepted" if combination.negative_share <= args.max_negative_share else "REJECTED"
        dropped = ", ".join(f"{pid} (kl={basis_kl[pid]:g})" for pid in combination.dropped) or "-"
        clipped = combination.clipped_shares
        shares = " | ".join(f"{clipped.get(pid, 0.0):.3f}" for pid in pids)
        print(
            f"| {kl:g} | {combination.negative_share:.1%} | {combination.contamination:.1%} | {status} | {dropped} | {shares} |"
        )
    print("Shares are those after clipping, i.e. the mixture the augmented point would be built from.")

    # --- allowed intervals per threshold ---
    grid = np.round(np.arange(-10.0, 15.0 + 1e-9, 0.01), 2)
    negative_shares = np.array([kl_combination(kl, basis_kl, yields).negative_share for kl in grid])
    print(
        f"\nAllowed kappa lambda intervals per threshold (scanned from {grid[0]:g} to {grid[-1]:g} in steps of 0.01, "
        "an interval ending at a scan edge continues beyond it)"
    )
    print("| max. s | max. contamination | allowed kl |")
    print("|---|---|---|")
    for threshold in args.thresholds:
        intervals = allowed_intervals(grid, negative_shares, threshold)
        print(f"| {threshold:.0%} | {threshold / (1 + threshold):.1%} | {_format_intervals(intervals)} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
