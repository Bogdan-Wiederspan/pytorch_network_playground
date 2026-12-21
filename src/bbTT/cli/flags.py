"""
One function per command line flag. Each adds exactly one argument to *target*, which is a parser or a
mutually exclusive group (both offer ``add_argument``). A flag has one definition, one help text and one
validator, whatever tool uses it; groups.py bundles them, a tool only names what it takes.

Functions are named after the flag; a trailing underscore avoids shadowing a builtin (``all_`` for ``--all``)
or a module of this package (``types_``, ``flags_``, ``groups_``).
"""
from __future__ import annotations

import argparse
import pathlib

from bbTT.cli import types
from bbTT.data_handling.eras import ERAS

Target = argparse._ActionsContainer  # ArgumentParser or the object returned by add_mutually_exclusive_group


def add_activation(target: Target) -> None:
    target.add_argument(
        "--add_activation",
        default="identity",
        choices=["sigmoid", "softmax", "identity"],
        help=(
            "Extra activation function appended on the selected head. Only sensible on top of the "
            "'logits' head, otherwise the output is activated twice. (default: identity)"
        ),
    )


def all_(target: Target) -> None:
    target.add_argument("--all", action="store_true", help="Everything the tool can show instead of a selection.")


def asimov_mode(target: Target) -> None:
    target.add_argument(
        "--asimov-mode",
        default="approximation",
        choices=["approximation", "no_unc", "full"],
        help=(
            "Formula of the significance per bin, the names of loss_config.signal_efficiency.asimov_mode: "
            "'approximation' is s / sqrt(s + b), 'no_unc' the Asimov formula without an uncertainty of the "
            "background, 'full' the one with it. 'full' is not built yet and raises an error. (default: approximation)"
        ),
    )


def batch_size(target: Target) -> None:
    target.add_argument(
        "--batch_size",
        "-bs",
        type=types.positive_int,
        required=True,
        help="Batch size of the event loop. When memory is a problem reduce it first.",
    )


def before_cut(target: Target) -> None:
    target.add_argument("--before-cut", action="store_true", help="Dataset sizes: count the tree entries instead of the events after the cut.")


def bind_all(target: Target) -> None:
    target.add_argument("--bind-all", action="store_true", help="Tensorboard listens on all interfaces instead of localhost only.")


def binning(target: Target) -> None:
    target.add_argument(
        "--binning",
        required=True,
        choices=["linear", "logit"],
        help=(
            "How the bin edges are spaced between 0 and 1, like binning_config.binning_choice: 'linear' gives bins "
            "of equal width, 'logit' gives bins of equal width in the logit of the score, they get narrow towards 0 and 1."
        ),
    )


def checkpoint_src(target: Target) -> None:
    target.add_argument(
        "--checkpoint_src",
        "-c_src",
        dest="path",
        type=pathlib.Path,
        default=None,  # required for export, evaluate and checkpoint-info, checked by the tools after parsing
        help=(
            "Checkpoint(s) to load. A training name (--save_model_name) stands for "
            "${MODELS_DIR}/<name>_fold<k>_seed<s>.pt, one file per pair of --fold and --seed. A value ending in "
            ".pt is one checkpoint file, relative to ${MODELS_DIR} or absolute. See --last_checkpoint."
        ),
    )


def checkpoint_suffix(target: Target) -> None:
    target.add_argument(
        "--checkpoint_suffix",
        "-cs",
        default=None,
        help=(
            "Free text appended to the checkpoint name as '<name>-<suffix>', e.g. a note what this run tries. "
            "Works for fresh trainings and resumes, where the resume tag is kept. Dots are written as 'p'. (default: none)"
        ),
    )


def config(target: Target) -> None:
    target.add_argument("--config", action="store_true", help="Also list the stored full_config, one block per sub config.")


def compare(target: Target) -> None:
    target.add_argument(
        "--compare",
        metavar="FINGERPRINT",
        nargs="?",
        const="latest",
        default=None,
        help="The statistics of all folds of one training side by side, the training of this file, 'latest' (default) for the newest.",
    )


def current(target: Target) -> None:
    target.add_argument("--current", action="store_true", help="Use the DataConfig as it is in the code right now.")


def data_name(target: Target) -> None:
    target.add_argument(
        "--data_name",
        metavar="NAME",
        default=None,
        help=(
            "Name of the evaluated data in the score files, it takes the place of the data hash: "
            "<data name>_<checkpoint name>_<split>.pt. Required with --translator or --data_src. "
            "(default: the data hash of the checkpoint)"
        ),
    )


def data_src(target: Target) -> None:
    target.add_argument(
        "--data_src",
        type=types.input_dir_in_cache_dir,
        metavar="DIR",
        default=None,
        help=(
            "Directory of a foreign data set that is evaluated instead of the cache of the checkpoint. A relative "
            "path is looked up in CACHE_DIR, an absolute path is used as is. It is only read, nothing is built or "
            "changed. --translator says how it is read. (default: the cache of the checkpoint)"
        ),
    )


def delete(target: Target) -> None:
    target.add_argument("--delete", action="store_true", help="Really delete the listed candidates (after a confirmation); without it nothing is deleted.")


def diff(target: Target) -> None:
    target.add_argument(
        "--diff",
        metavar="OTHER",
        default=None,
        help=(
            "Config fields that differ from OTHER: 'current' (FullConfig of the code) or another checkpoint "
            "'name[:fold[:seed]]', fold and seed default to the ones of the reported checkpoint."
        ),
    )


def dry_run(target: Target) -> None:
    target.add_argument("--dry-run", action="store_true", help="Validate and list what would run, run nothing.")


def ensemble(target: Target) -> None:
    target.add_argument(
        "--ensemble",
        action="store_true",
        help=(
            "Export one model per fold that returns the mean over the seeds of --seed, instead of one model per "
            "fold and seed. Needs at least two seeds. The mean is meant for the 'probabilities' head. (default: off)"
        ),
    )


def entries(target: Target) -> None:
    target.add_argument("--entries", action="store_true", help="Also print the cache entries the hash is computed from (json).")


def eras(target: Target) -> None:
    target.add_argument("--eras", nargs="+", choices=tuple(ERAS), default=None, help="Eras to include. (default: all found)")


def evaluate_on(target: Target) -> None:
    target.add_argument(
        "--evaluate_on",
        "-e",
        default=["test"],
        type=types.comma_separated(str, allowed=("test", "training", "validation")),
        help="Comma separated list of datasets to evaluate on: test, training, validation. (default: test)",
    )


def file_(target: Target) -> None:
    target.add_argument("--file", type=pathlib.Path, default=None, help="Scan file with 'grid', 'points' and 'overrides' (json).")


def files(target: Target) -> None:
    target.add_argument("--files", metavar="HASH", default=None, help="The files of one cache; 'current' for the current config's hash.")


def filter_(target: Target) -> None:
    target.add_argument("--filter", metavar="TEXT", default=None, help="Only the runs whose directory name contains TEXT.")


def flags_(target: Target) -> None:
    target.add_argument("--flags", action="store_true", help="The flags: option strings, default and help text.")


def fold(target: Target) -> None:
    target.add_argument(
        "--fold",
        "-f",
        # None = not given: a training name then means fold 0, a checkpoint file brings its own fold
        default=None,
        type=types.comma_separated(int),
        help=(
            "Comma separated list of folds, e.g. '0' or '0,1,2'. A fresh training trains them one after another, "
            "with every seed of --seed. For a training name each fold loads its own checkpoint. A checkpoint file "
            "brings its own fold, a differing --fold is reported and ignored. (default: 0)"
        ),
    )


def groups_(target: Target) -> None:
    target.add_argument("--groups", action="store_true", help="The groups: which flags they bundle and whether they are a selection.")


def hash_(target: Target) -> None:
    target.add_argument("--hash", default=None, help="Cache hash under $CACHE_DIR; 'current' for the current DataConfig's hash. (default: current)")


def hashes(target: Target) -> None:
    target.add_argument("--hashes", nargs="+", metavar="HASH", default=None, help="Restrict to these cache hashes, glob patterns allowed ('7f3c*').")


def head(target: Target) -> None:
    target.add_argument(
        "--head",
        default="probabilities",
        choices=["logits", "probabilities", "binned"],
        help=(
            "Which head of the model is used as output. The model's forward returns logits, every head is a "
            "mapping of them (see BaseModel.HEADS); 'binned' exists only for binned models. (default: probabilities)"
        ),
    )


def last_checkpoint(target: Target) -> None:
    target.add_argument(
        "--last_checkpoint",
        action="store_true",
        help=(
            "Load the checkpoint of the last validation (<name>_fold<k>_seed<s>_last.pt) of a training name instead "
            "of the best one. What is derived from it (export, scores) carries '_last' in its name as well. A "
            "checkpoint file is the one it is, the flag is reported and ignored. (default: best checkpoint)"
        ),
    )


def ls(target: Target) -> None:
    target.add_argument("--ls", action="store_true", help="Quick overview, one line per entry.")


def list_overrides(target: Target) -> None:
    target.add_argument(
        "--list-overrides",
        dest="list_overrides",
        action="store_true",
        default=False,
        help="Print all config paths --override accepts, with their current code values, and exit.",
    )


def min_background_fraction(target: Target) -> None:
    target.add_argument(
        "--min-background-fraction",
        type=float,
        default=1e-3,
        metavar="FRACTION",
        help=(
            "Lower bound of the background per bin, as fraction of the total background, like "
            "loss_config.signal_efficiency.min_background_fraction. Without it a bin with almost no background "
            "gets a far too large significance. (default: 1e-3)"
        ),
    )


def names(target: Target) -> None:
    target.add_argument("--names", nargs="+", metavar="NAME", default=None, help="Restrict to these entries (training names, run directories), glob patterns allowed ('lrscan-*').")


def num_bins(target: Target) -> None:
    target.add_argument("--num-bins", type=types.positive_int, default=10, help="Number of bins between 0 and 1, like binning_config.num_bins. (default: 10)")


def num_threads(target: Target) -> None:
    target.add_argument(
        "--num_threads",
        "-nt",
        default=0,
        type=types.non_negative_int,
        help="Number of torch threads. 0 keeps the torch default (all available). (default: 0)",
    )


def older_than(target: Target) -> None:
    target.add_argument("--older-than", type=types.non_negative_int, metavar="DAYS", default=None, help="Only entries not modified for at least DAYS days.")


def optimizer(target: Target) -> None:
    target.add_argument("--optimizer", action="store_true", help="Also show the optimizer param groups and the scheduler state.")


def override(target: Target) -> None:
    target.add_argument(
        "--override",
        "-o",
        dest="overrides",
        # extend collects the values of every -o into one list
        # the default action would keep only the last -o and drop the others without a warning
        # ex. "-o a=1 -o b=2" and "-o a=1 b=2" both give ["a=1", "b=2"]
        action="extend",
        nargs="*",
        default=[],
        metavar="PATH[=VALUE]",
        help=(
            "Config overrides, applied last. 'PATH=VALUE' sets a field, e.g. 'optimizer_config.lr=3e-3' "
            "(fresh training and resume). A plain 'PATH', e.g. 'training_config.max_train_iteration' or a whole "
            "'record_config', takes the current code value instead of the checkpoint one (resume only). "
            "In a scan they are shared by all points, applied first. The flag can be given several times."
        ),
    )


def pid(target: Target) -> None:
    target.add_argument("--pid", action="store_true", help="The process id sizes instead of the dataset sizes.")


def point(target: Target) -> None:
    target.add_argument(
        "--point",
        action="append",
        nargs="+",
        default=[],
        metavar="PATH=VALUE",
        help="One explicit point (several PATH=VALUE), repeat for more; added to the grid points.",
    )


def port(target: Target) -> None:
    target.add_argument("--port", type=types.positive_int, default=6006, help="Port tensorboard listens on. (default: 6006)")


def print_commands(target: Target) -> None:
    target.add_argument("--print-commands", action="store_true", help="Validate and print one bbtt-train call per point (e.g. for a batch system), train nothing.")


def protect(target: Target) -> None:
    target.add_argument(
        "--protect",
        nargs="+",
        metavar=("KEY", "REASON"),
        default=None,
        help="Add an entry to the protected list, never pruned: the key (hash, training name, run directory) and an optional reason.",
    )


def prune(target: Target) -> None:
    target.add_argument("--prune", action="store_true", help="Prune view: every entry with a status (current, protected, candidate, why not), candidates deleted with --delete.")


def protected(target: Target) -> None:
    target.add_argument("--protected", action="store_true", help="Show the protected list with reasons and whether each entry still exists.")


def rebuild_cache(target: Target) -> None:
    target.add_argument(
        "--rebuild_cache",
        "-rc",
        action="store_true",
        default=False,
        help=(
            "Rebuild the preprocessed data instead of reading it from the cache. In a scan only the first point of "
            "every data config rebuilds, the others read it. (default: use cache)"
        ),
    )


def results(target: Target) -> None:
    target.add_argument(
        "--results",
        metavar="PATTERN",
        default=None,
        help="Scan results: best loss and iteration of every checkpoint whose training name matches the glob PATTERN ('lrscan-*', a bare name matches exactly), with the config fields that differ between them.",
    )


def resume(target: Target) -> None:
    target.add_argument(
        "--resume",
        "-r",
        default=None,
        help=(
            "Continue a training from this checkpoint: a training name plus --fold and --seed, or a file ending "
            "in .pt (relative to MODELS_DIR or absolute), like -c_src. Only the fold and seed of the "
            "checkpoint are trained. The checkpoint config is used; see --override. With --last_checkpoint the "
            "training continues where it stopped instead of at its best state. (default: fresh training)"
        ),
    )


def save_cache(target: Target) -> None:
    target.add_argument(
        "--no_save_cache",
        "-ns",
        dest="save_cache",
        action="store_false",
        help="Do not write the preprocessed data to the cache. (default: write cache)",
    )


def save_dst(target: Target) -> None:
    target.add_argument(
        "--save_dst",
        "-s_dst",
        type=types.output_dir_in_evaluation_dir,
        metavar="DIR",
        # argparse runs type= on a string default, so the empty string resolves to EVALUATION_DIR itself
        default="",
        help=(
            "Directory the scores are saved in. A relative path is a sub directory of EVALUATION_DIR (created if "
            "missing), an absolute path is used as is and must exist. The file names are fixed: "
            "<data hash>_<checkpoint name>_<split>.pt. (default: EVALUATION_DIR)"
        ),
    )


def save_model_name(target: Target) -> None:
    target.add_argument(
        "--save_model_name",
        "-sn",
        default=None,
        help=(
            "Name the checkpoints are written under: ${MODELS_DIR}/<name>_fold<k>_seed<s>.pt. Required for a fresh "
            "training. On a resume it defaults to '<resumed checkpoint name>-resume-<tag>'. In a scan it is the "
            "base name, every point gets '<name>-<tag>'. Dots are written as 'p' ('wd0.1' -> 'wd0p1'). (default: None)"
        ),
    )


def scan(target: Target) -> None:
    target.add_argument(
        "--scan",
        action="append",
        default=[],
        metavar="PATH=V1,V2,...",
        help="Values of one path, repeat for more paths; the points are the cartesian product. Commas inside brackets belong to the value: 'a.b=(1,2),(3,4)'.",
    )


def scores(target: Target) -> None:
    target.add_argument(
        "--scores",
        type=pathlib.Path,
        required=True,
        metavar="FILE",
        help="Score file written by bbtt-evaluate with the head 'probabilities', relative to ${EVALUATION_DIR} or absolute.",
    )


def seed(target: Target) -> None:
    target.add_argument(
        "--seed",
        # None = not given: a fresh training then uses its default seed, a training name has no default
        default=None,
        type=types.comma_separated(types.non_negative_int),
        help=(
            "Comma separated list of seeds, e.g. '100' or '0,1,2,3,4'. A seed sets the initial weights and the "
            "batch order, not the split into training and validation (training_config.split_seed). A fresh "
            "training trains them one after another, for every fold of --fold (default: 100). A training name needs the seed(s) to load, each "
            "pair of fold and seed has its own checkpoint. A checkpoint file brings its own seed, a differing "
            "--seed is reported and ignored."
        ),
    )


def show(target: Target) -> None:
    target.add_argument("--show", metavar="FINGERPRINT", default=None, help="Show one statistics file by its fingerprint, 'latest' for the newest.")


def statistics(target: Target) -> None:
    target.add_argument("--statistics", action="store_true", help="The cached standardization statistics files of a cache and what their fingerprints say.")


def tensorboard_name(target: Target) -> None:
    target.add_argument(
        "--tensorboard_name",
        "-tn",
        default=None,
        help="Name of the tensorboard run. If not given a name is generated. In a scan it is the base name. (default: generated)",
    )


def tool(target: Target) -> None:
    target.add_argument("tool", nargs="?", default=None, help="Tool name with or without the bbtt- prefix: show its full help.")


def tools(target: Target) -> None:
    target.add_argument("--tools", action="store_true", help="The tools: which groups and flags each one takes.")


def translator(target: Target) -> None:
    target.add_argument(
        "--translator",
        metavar="NAME",
        default="identity",
        help=(
            "Translator the data is read with: it brings a data set into the layout and the column names of the "
            "own cache, e.g. by renaming columns. 'identity' translates nothing. Translators live in "
            "data_handling/loading, one file each, identity.py is the example. (default: identity)"
        ),
    )


def unprotect(target: Target) -> None:
    target.add_argument("--unprotect", metavar="KEY", default=None, help="Remove an entry from the protected list.")


def types_(target: Target) -> None:
    target.add_argument("--types", action="store_true", help="The validators used as argparse type=.")


def yes(target: Target) -> None:
    target.add_argument("--yes", action="store_true", help="Skip the confirmation of --delete (for scripts).")


def yield_scale(target: Target) -> None:
    target.add_argument(
        "--yield-scale",
        type=float,
        default=5.0,
        metavar="FACTOR",
        help=(
            "How many times all events are the events of the score file. The file holds only one split, the "
            "yields are scaled by this factor to the evaluation space of all events. A test fold of k_fold = 5 "
            "holds one fifth of the events, so 5. (default: 5)"
        ),
    )
