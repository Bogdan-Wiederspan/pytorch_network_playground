from __future__ import annotations

import pathlib
from typing import Union

import awkward as ak
import numpy as np
import uproot

from bbTT.data_handling.eras import ERAS
from bbTT.data_handling.evaluation_phase_space import res1b_and_res2b_phase_space_mask
from bbTT.monitoring.logger.logger import get_logger

logger_inst = get_logger(__name__)


def read_root_file(file_path: str, required: set[str], optional: set[str]) -> ak.Array:
    """
    Read branches of the "events" tree of one root file. No cut is applied.

    Args:
        file_path (str): Path of the root file.
        required (set[str]): Branches that must exist.
        optional (set[str]): Branches that are read only if the file has them, e.g. dataset specific weights.

    Returns:
        ak.Array: All events of the file with the *required* and the existing *optional* branches.

    Raises:
        KeyError: If a *required* branch is not in the file.
    """
    with uproot.open(file_path, object_cache=None, array_cache=None) as file:
        tree = file["events"]
        available = set(tree.keys())

        # uproot reads an unknown name as an expression, ex. "abs" becomes the numpy function
        # the error would then be hard to read, so check here
        missing = required - available
        if missing:
            raise KeyError(f"branches {sorted(missing)} do not exist in {file_path}")

        columns = required.union(optional.intersection(available))
        return tree.arrays(sorted(columns), library="ak")


def read_parquet_file(file_path: str, required: set[str], optional: set[str]) -> ak.Array:
    """
    Read columns of one parquet file. The file has the same layout as the root files:
    one top level column per branch. No cut is applied.

    Args:
        file_path (str): Path of the parquet file.
        required (set[str]): Columns that must exist.
        optional (set[str]): Columns that are read only if the file has them, e.g. dataset specific weights.

    Returns:
        ak.Array: All events of the file with the *required* and the existing *optional* columns.

    Raises:
        KeyError: If a *required* column is not in the file.
    """
    # HINT: pyarrow is imported here and not on top, so reading root files works without pyarrow installed
    import pyarrow.parquet as pq

    available = set(pq.read_schema(file_path).names)

    # awkward skips unknown columns without a word
    # the error would then come much later as a missing field, so check here
    missing = required - available
    if missing:
        raise KeyError(f"columns {sorted(missing)} do not exist in {file_path}")

    columns = required.union(optional.intersection(available))
    return ak.from_parquet(file_path, columns=sorted(columns))


# file suffix -> reader, all readers share the same signature and return uncut events
READERS = {
    ".root": read_root_file,
    ".parquet": read_parquet_file,
}


def load_files_and_convert_to_numpy(
    files_path: Union[list[str], str],
    branches: Union[list[str], str, None] = None,
    cut: Union[list[str], str, None] = None,
    jagged: Union[dict[str, tuple[str, int, float]], None] = None,
    prefix: Union[str, None] = None,
    features_only: bool = False,
) -> tuple[list[np.ndarray], list[tuple[str, int, int]]]:
    """
    Load all files in *files_path* and return one structured numpy array per file.
    Root and parquet files are supported, the suffix of a file decides which reader is used.
    If only certain branches are needed, they can be specified in *branches*.
    Events that do not pass *cut* are dropped. The cut is applied here after reading, the same way for both file types.

    Args:
        files_path (list[str], str): list of files or single file, ex. ".../24/tt_sl_powheg/data_0.root"
        branches (list[str], str, optional): branches that should be loaded e.g. ["events", "run"]. If None loads all branches . Defaults to None.
        cut (list[str], str, optional): Cuts as python expressions of branch names, ex. "(leptons_os == 1)".
            Multiple cuts are combined by a logical and. Defaults to None.
        jagged (dict[str, tuple[str, int, float]], optional): Flat column -> (branch, index, fill): the column is
            created from entry *index* of the jagged *branch*, *fill* is used when the entry is missing.
            Such columns may be listed in *branches*, the branch itself is read instead. Defaults to None.
        prefix (str, optional): Prefix of the four-vector branches used for the evaluation masks, ex. "reg_dnn_moe".
            If None it is guessed from the first entry of *branches*. Defaults to None.
        features_only (bool, optional): Read only *branches*, the event number and the process id. The weights and
            the evaluation masks are not read and not built, which is about half of the work.
            Used when columns are added to a cache that already holds weights and masks. Defaults to False.

    Returns:
        tuple[list[np.ndarray], list[tuple[str, int, int]]]: Per file the selected events as structured array,
            and per file (path, number of events in file, number of events after cut).
            The array holds *branches*, "event" and "process_id", and without *features_only* also
            "normalization_weight", "combined_weight" and the four mask fields.

    Raises:
        ValueError: If a file has a suffix without reader.
    """
    # set of branches that are always extracted from the files
    meta_fields = {
        "process_id",  # filtering of sub-phase spaces
        "event",  # event number used for k-fold splitting
    }

    # the branches below are only needed for the weights and the evaluation masks
    # with *features_only* they are not read, ex. 18 mask branches and 15 weights for one new feature
    mask_fields = []
    if not features_only:
        meta_fields.add("normalization_weight")  # oversampling weight that defines the fraction within batch

        # columns necessary for evaluation masks, the era specific b-tag score is added per file below
        # HINT: the guess only works if the first branch is a prefixed feature, pass *prefix* when only single columns are read
        suffix = prefix or ("res_dnn_pnet" if branches[0].startswith("res_dnn_pnet") else "reg_dnn_moe")
        mask_fields = (
            [f"{suffix}_vis_tau{num}_{kin}" for num in ("1", "2") for kin in ("px", "py", "pz", "e")]
            + ["HHBJet_mass"]
            + [f"{suffix}_bjet{num}_{kin}" for num in ("1", "2") for kin in ("px", "py", "pz", "e")]
        )

    # training and evaluation phase space are not the same
    # a transfer weight can be calculated using the product of these weights
    # the b-tag weight depends on the era's tagger and is added per file below

    # handle edge cases for cuts and file paths
    if isinstance(cut, str):
        cut = [cut]
    cut = "&".join(cut) if cut else None
    if isinstance(files_path, str):
        files_path = [files_path]

    # the cut is a python expression, every name inside is a branch
    # HINT: readers do not apply cuts!
    # HINT: compile only translate into python objects, but done not evaluate the code yet.
    cut_code = compile(cut, "<cut>", "eval") if cut else None
    cut_fields = set(cut_code.co_names) if cut else set()

    # combine all branches to have only 1 file -> ak -> numpy chain;
    # columns split from jagged branches are not in the file, their source branch is read instead
    jagged = jagged or {}
    jagged_sources = {branch for branch, _, _ in jagged.values()}
    all_branches = (set(branches) - set(jagged)).union(meta_fields, mask_fields, jagged_sources, cut_fields)

    # conversion
    arrays = []
    num_events = []
    max_files = len(files_path)

    for current_file, file_path in enumerate(files_path, start=1):
        logger_inst.debug_progress(f"loading file: {current_file}/{max_files}")

        # path is ${INPUT_DATA_DIR}/ERA/dataset/file.root, the era decides tagger branches and working points
        era = ERAS[pathlib.Path(file_path).parents[1].stem]

        file_suffix = pathlib.Path(file_path).suffix
        if file_suffix not in READERS:
            raise ValueError(f"no reader for '{file_suffix}' files, known: {sorted(READERS)} ({file_path})")

        # some weights are dataset specific and needs to be extracted on uid base
        # e.x. muon_id_weight does not exist in dy datasets
        events = READERS[file_suffix](
            file_path,
            required=all_branches if features_only else all_branches.union({era.btag_score_branch}),
            optional=set() if features_only else set(era.transfer_weights),
        )
        num_entries = len(events)

        # --- cut ---
        # evaluate the cut with the branches as variables and keep the passing events
        # the builtins are removed, so only branches are known inside the cut
        if cut_code is not None:
            # HINT: eval takes no keyword arguments, the order is (source, globals, locals)
            passed = eval(
                cut_code,  # code that is evaluated, ex. "(leptons_os == 1) & (HHBJet_mass > 0)", returns bool array
                {"__builtins__": {}},  # globals
                {field: events[field] for field in cut_fields},  # locals, the branches of the cut
            )
            events = events[passed]

        # --- jagged splitting ---
        # split jagged branches into flat per-jet columns, e.g. the UParT score of the first and second b-jet
        for column, (branch, index, fill) in jagged.items():
            padded = ak.pad_none(events[branch], index + 1, axis=1)
            events[column] = ak.fill_none(padded[:, index], fill)

        # fields that are created here, next to the branches that were read
        created_fields = set()
        if not features_only:
            # calculate_monte_carlo_weight
            # this weight combines all corrections, but also over-sampling of mc generator
            combined_weight = events["normalization_weight"]

            # sorted, so the weights are multiplied in the same order in every run
            # HINT: a set of strings has another order in every python process, the product then differs in the last float digits
            for w in sorted(set(events.fields).intersection(era.transfer_weights)):
                combined_weight = combined_weight * events[w]
            events["combined_weight"] = combined_weight

            # calculate evaluation phase space mask
            di_tau_mask, di_bjet_mask, at_least1_btag_mask, at_least2_btag_mask = res1b_and_res2b_phase_space_mask(
                events=events, era=era, suffix=suffix
            )

            events["at_least_1_bjet_mask"] = at_least1_btag_mask
            events["at_least_2_bjet_mask"] = at_least2_btag_mask
            events["di_tau_mask"] = di_tau_mask
            events["di_bjet_mask"] = di_bjet_mask
            created_fields = {"combined_weight", "at_least_1_bjet_mask", "at_least_2_bjet_mask", "di_tau_mask", "di_bjet_mask"}

        # drop inputs, and keep only artifacts and results
        keep = set(branches).union(meta_fields, created_fields)

        events_np = events[list(keep)].to_numpy()
        del events

        num_events.append((file_path, num_entries, len(events_np)))
        arrays.append(events_np)
    return arrays, num_events
