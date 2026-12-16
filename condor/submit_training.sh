#!/usr/bin/env bash

# Submits a training to the HTCondor batch system of the NAF, one job per member (fold, seed).
#
# Usage (on a NAF login node, after 'source setup.sh'):
#   bash condor/submit_training.sh [options] <name> [-- <train.py arguments>]
#   bash condor/submit_training.sh --resubmit --fold LIST --seed LIST <name>
#
# The current state of src/ (configs and uncommitted changes included) is copied into the job directory
# ${CONDOR_JOB_ROOT}/<name>, all jobs train with this copy. Editing the configs after the submission
# therefore does not change queued or running jobs, so trainings can be prepared one after another:
# adapt the configs, submit, adapt the configs, submit, ...
#
# <name> names the job directory, the tensorboard run (-tn) and, unless --save-model-name is given,
# the checkpoints (-sn). A '-cs <suffix>' after '--' is appended to the checkpoint name as by train.py.
# The submission is refused if a checkpoint or another job directory already has one of the members
# (same checkpoint name, fold and seed). Job directories without members.txt block the whole name.
#
# Options:
#   --fold LIST    comma separated folds (default: 0)
#   --seed LIST    comma separated seeds (default: 100)
#                  every pair of fold and seed is one member and gets its own job, the jobs run side by side
#                  ex. --fold 0,1 --seed 100,101,102 submits 6 jobs
#   --gpus N       number of GPUs, 0 trains on CPU (default: 1)
#   --cpus N       number of CPU cores (default: 4)
#   --memory N     memory in GB per job (default: 12)
#   --runtime N    maximum runtime in hours (default: 24)
#   --save-model-name NAME
#                  name of the checkpoints instead of <name>
#   --save-cache   write the preprocessed data to the cache. By default jobs pass -ns to train.py, since
#                  parallel jobs would write the same cache files at the same time. Fill the cache once
#                  before (interactive training or one job with --save-cache), then submit the others.
#   --force        submit even if a member is already used by a checkpoint or another job
#   --resubmit     submit members of the existing job directory <name> again, e.g. after a failed job.
#                  Only --fold, --seed and --dry-run are allowed with it. Code copy, resources and train.py
#                  arguments stay those of the first submission. The old output of these members is kept
#                  as logs/fold<k>_seed<s>_old_<date>.out/.err, the training starts from scratch.
#   --dry-run      create the job directory and submit file, but do not submit
#   -h, --help     show this help
#
# Everything after '--' is passed on to train.py, e.g. '-- -rc' to rebuild the cache or
# '-- -o optimizer_config.lr=1e-3' to override config values without editing the configs.
# Every member gets the same arguments, folds and seeds are only set with --fold and --seed.
#
# CONDOR_JOB_ROOT (optional, e.g. in config.sh): directory of the job directories,
# defaults to ${STORE_DIR}/condor.

set -euo pipefail

usage() {
    # prints the comment block at the top of this file
    sed -n '3,/^$/s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"
}

condor_quote() {
    # Quotes one argument for the 'arguments' command of a submit file (new syntax: inside the
    # double quoted list, single quotes group an argument, quote characters are escaped by doubling).
    #
    # Args:
    #   $1 (str): argument to quote
    # quote characters in variables, backslashes in the replacement behave differently between bash versions
    local arg="$1" sq="'" dq='"'
    arg="${arg//${sq}/${sq}${sq}}"
    arg="${arg//${dq}/${dq}${dq}}"
    printf "'%s'" "${arg}"
}

# --- machines that are never used
# their CUDA setup is broken: a job starts there, stops at the first access to the GPU and writes no error
# it then blocks the GPU until its runtime is over
# ex. batchg002.desy.de: the log ends with "Initialize Model", after 3 h the job is held for its runtime
# HINT: remove a machine from this list as soon as it works again, the list is not checked against the cluster
excluded_machines=("batchg002.desy.de")

# --- arguments
gpus=1
cpus=4
memory=12
runtime=24
folds="0"
seeds="100"
save_cache=0
force=0
resubmit=0
dry_run=0
# set by every option that --resubmit takes from the first submission instead
settings_given=0
name=""
model_name=""
train_args=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpus) gpus="$2"; settings_given=1; shift 2 ;;
        --cpus) cpus="$2"; settings_given=1; shift 2 ;;
        --memory) memory="$2"; settings_given=1; shift 2 ;;
        --runtime) runtime="$2"; settings_given=1; shift 2 ;;
        --fold) folds="$2"; shift 2 ;;
        --seed) seeds="$2"; shift 2 ;;
        --save-model-name) model_name="$2"; settings_given=1; shift 2 ;;
        --save-cache) save_cache=1; settings_given=1; shift ;;
        --force) force=1; settings_given=1; shift ;;
        --resubmit) resubmit=1; shift ;;
        --dry-run) dry_run=1; shift ;;
        -h|--help) usage; exit 0 ;;
        --) shift; train_args=("$@"); break ;;
        -*) echo "[ERROR] Unknown option $1, see --help" >&2; exit 1 ;;
        *)
            if [[ -n "${name}" ]]; then
                echo "[ERROR] Got a second name '$1', train.py arguments go after '--'" >&2
                exit 1
            fi
            name="$1"
            shift
            ;;
    esac
done

for value in "${gpus}" "${cpus}" "${memory}" "${runtime}"; do
    if [[ ! "${value}" =~ ^[0-9]+$ ]]; then
        echo "[ERROR] --gpus, --cpus, --memory and --runtime expect integers, got '${value}'" >&2
        exit 1
    fi
done

for value in "${folds}" "${seeds}"; do
    if [[ ! "${value}" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
        echo "[ERROR] --fold and --seed expect comma separated integers like 0,1,2, got '${value}'" >&2
        exit 1
    fi
done

if [[ -z "${name}" ]]; then
    echo "[ERROR] No name given, see --help" >&2
    exit 1
fi
if [[ "${resubmit}" == "1" && ( "${settings_given}" == "1" || ${#train_args[@]} -gt 0 ) ]]; then
    echo "[ERROR] --resubmit only takes --fold, --seed and --dry-run, everything else comes from the first submission" >&2
    exit 1
fi
model_name="${model_name:-${name}}"
for value in "${name}" "${model_name}"; do
    if [[ ! "${value}" =~ ^[A-Za-z0-9._-]+$ ]]; then
        echo "[ERROR] Names may only contain letters, digits, '.', '_' and '-', got '${value}'" >&2
        exit 1
    fi
done

# the checkpoint name is set by this script (-sn), a '-cs' suffix is appended by train.py
model_name_base="${model_name}"
i=0
while [[ ${i} -lt ${#train_args[@]} ]]; do
    arg="${train_args[${i}]}"
    case "${arg}" in
        -sn|--save_model_name|--save_model_name=*)
            echo "[ERROR] Set the checkpoint name with --save-model-name before '--', not with ${arg}" >&2
            exit 1
            ;;
        -f|--fold|--fold=*|--seed|--seed=*)
            # a list here would train several members in one job, one after another
            echo "[ERROR] Set folds and seeds with --fold and --seed before '--', not with ${arg}" >&2
            exit 1
            ;;
        -cs|--checkpoint_suffix)
            i=$((i + 1))
            model_name="${model_name}-${train_args[${i}]:-}"
            ;;
        --checkpoint_suffix=*)
            model_name="${model_name}-${arg#*=}"
            ;;
    esac
    i=$((i + 1))
done

# --- members
# every pair of fold and seed is one member, ex. --fold 0,1 --seed 100,101 gives 4 members
# a line "0, 100" is what condor later reads as FOLD and SEED of one job
members=()
for fold in ${folds//,/ }; do
    for seed in ${seeds//,/ }; do
        members+=("${fold}, ${seed}")
    done
done
# a pair given twice would be two jobs that write the same checkpoint at the same time
duplicates="$(printf '%s\n' "${members[@]}" | sort | uniq -d)"
if [[ -n "${duplicates}" ]]; then
    echo "[ERROR] --fold or --seed name a value twice, see --help" >&2
    exit 1
fi

# --- environment
if [[ -z "${SETUP_COMPLETE:-}" ]]; then
    echo "[ERROR] Run 'source setup.sh' first" >&2
    exit 1
fi
# the job sets up the naf environment, so it must have been created on the naf
if [[ "${ML_SYSTEM}" != "naf" ]]; then
    echo "[ERROR] HTCondor jobs run on the NAF, but the environment is set up for '${ML_SYSTEM}'" >&2
    exit 1
fi
if [[ "${dry_run}" == "0" ]] && ! command -v condor_submit >/dev/null 2>&1; then
    echo "[ERROR] condor_submit not found, submit from a NAF login node" >&2
    exit 1
fi

job_root="${CONDOR_JOB_ROOT:-${STORE_DIR}/condor}"
job_dir="${job_root}/${name}"

# --- resubmit members of an existing job directory
if [[ "${resubmit}" == "1" ]]; then
    if [[ ! -f "${job_dir}/members.txt" || ! -f "${job_dir}/job.sub" ]]; then
        echo "[ERROR] ${job_dir} has no members.txt and job.sub, nothing to resubmit" >&2
        exit 1
    fi
    # only members of the first submission are allowed
    # the job directory records what was trained, a new pair would not show up in members.txt
    for member in "${members[@]}"; do
        if ! grep -qxF "${member}" "${job_dir}/members.txt"; then
            echo "[ERROR] Member (fold, seed) = (${member}) is not part of ${job_dir}/members.txt" >&2
            echo "        New members are a new submission with another <name>" >&2
            exit 1
        fi
    done

    # the submit file of the first submission, only the list of members is another one
    # so the code copy, the resources and the train.py arguments stay the same
    printf '%s\n' "${members[@]}" > "${job_dir}/resubmit_members.txt"
    sed "s|^queue .*|queue FOLD, SEED from ${job_dir}/resubmit_members.txt|" "${job_dir}/job.sub" > "${job_dir}/resubmit.sub"

    echo "[INFO] Job directory: ${job_dir}"
    echo "[INFO] Resubmit ${#members[@]} member(s), folds ${folds}, seeds ${seeds}"
    if [[ "${dry_run}" == "1" ]]; then
        echo "[INFO] Dry run, submit later with: condor_submit ${job_dir}/resubmit.sub"
        exit 0
    fi

    # keep the output of the old attempt, condor would overwrite it
    # ex. logs/fold2_seed103.out -> logs/fold2_seed103_old_20261209_141500.out
    stamp="$(date +%Y%m%d_%H%M%S)"
    for member in "${members[@]}"; do
        # "2, 103" -> fold 2 (text before the comma) and seed 103 (text after it)
        member_log="${job_dir}/logs/fold${member%%, *}_seed${member##*, }"
        for suffix in out err; do
            if [[ -f "${member_log}.${suffix}" ]]; then
                mv "${member_log}.${suffix}" "${member_log}_old_${stamp}.${suffix}"
            fi
        done
    done

    # HINT: nothing checks whether the old job of a member is still queued or running (see condor_q)
    # two jobs of one member would write the same checkpoint
    condor_submit "${job_dir}/resubmit.sub"
    exit 0
fi

if [[ -e "${job_dir}" ]]; then
    echo "[ERROR] ${job_dir} already exists, choose another name, remove it or use --resubmit" >&2
    exit 1
fi

# --- job directory with a copy of the code
mkdir -p "${job_dir}/logs"
# on errors below the incomplete job directory is removed again
trap 'rm -rf "${job_dir}"' ERR

rsync -a --exclude "__pycache__" --exclude "*.egg-info" "${DNN_ROOT}/src/" "${job_dir}/src/"
cp "${DNN_ROOT}/condor/run_training.sh" "${job_dir}/run_training.sh"
chmod +x "${job_dir}/run_training.sh"

# state of the repository, to know later which code a training used (the copy also contains it)
{
    echo "commit: $(git -C "${DNN_ROOT}" rev-parse HEAD)"
    echo "branch: $(git -C "${DNN_ROOT}" rev-parse --abbrev-ref HEAD)"
    echo "status:"
    git -C "${DNN_ROOT}" status --short
} > "${job_dir}/git_state.txt"
git -C "${DNN_ROOT}" diff HEAD > "${job_dir}/git_diff.patch"

# --- checkpoint name and members, recorded to find collisions with later submissions
echo "${model_name}" > "${job_dir}/save_model_name.txt"
printf '%s\n' "${members[@]}" > "${job_dir}/members.txt"

if [[ "${force}" == "0" ]]; then
    conflicts=()

    # checkpoints of the members that already exist
    # train.py replaces every '.' of the name by 'p' before it writes the file, ex. lr0.1 -> lr0p1
    for member in "${members[@]}"; do
        checkpoint="${MODELS_DIR}/${model_name//./p}_fold${member%%, *}_seed${member##*, }.pt"
        if [[ -e "${checkpoint}" ]]; then
            conflicts+=("checkpoint ${checkpoint}")
        fi
    done

    # other job directories with the same checkpoint name that have one of the members
    for other in "${job_root}"/*/save_model_name.txt; do
        if [[ ! -e "${other}" || "${other}" == "${job_dir}/save_model_name.txt" || "$(cat "${other}")" != "${model_name}" ]]; then
            continue
        fi
        other_dir="$(dirname "${other}")"
        # job directories from before members.txt existed do not say which folds and seeds they trained
        # so they block the whole name
        if [[ ! -f "${other_dir}/members.txt" ]]; then
            conflicts+=("job ${other_dir} (no members.txt, folds and seeds unknown)")
            continue
        fi
        for member in "${members[@]}"; do
            if grep -qxF "${member}" "${other_dir}/members.txt"; then
                conflicts+=("job ${other_dir} (fold, seed) = (${member})")
            fi
        done
    done
    if [[ ${#conflicts[@]} -gt 0 ]]; then
        echo "[ERROR] Members of checkpoint name '${model_name}' are already used by:" >&2
        printf '    %s\n' "${conflicts[@]}" >&2
        echo "        Choose another name (--save-model-name) or pass --force to overwrite" >&2
        rm -rf "${job_dir}"
        exit 1
    fi
fi

# --- submit file
# -sn without a possible -cs suffix, train.py appends it; it goes first, '-o' takes all values after it
# $(FOLD) and $(SEED) are filled by condor for every job with one line of members.txt
train_args=("-sn" "${model_name_base}" "--fold" '$(FOLD)' "--seed" '$(SEED)' ${train_args[@]+"${train_args[@]}"})
if [[ "${save_cache}" == "0" ]]; then
    train_args=("-ns" "${train_args[@]}")
fi

arguments=""
for arg in "${DNN_ROOT}" "${job_dir}" "${name}" ${train_args[@]+"${train_args[@]}"}; do
    arguments+="$(condor_quote "${arg}") "
done

# build the requirement that keeps the jobs away from the excluded machines, one condition per machine
# ex. two machines give: (Machine =!= "a.desy.de") && (Machine =!= "b.desy.de")
# HINT: "=!=" is also true for a machine that does not publish its name, "!=" would be undefined there
machine_requirements=""
for machine in ${excluded_machines[@]+"${excluded_machines[@]}"}; do
    machine_requirements+="${machine_requirements:+ && }(Machine =!= \"${machine}\")"
done

{
    echo "# created by condor/submit_training.sh"
    echo "executable      = ${job_dir}/run_training.sh"
    echo "arguments       = \"${arguments% }\""
    echo "initialdir      = ${job_dir}"
    echo "log             = ${job_dir}/job.log"
    echo "output          = ${job_dir}/logs/fold\$(FOLD)_seed\$(SEED).out"
    echo "error           = ${job_dir}/logs/fold\$(FOLD)_seed\$(SEED).err"
    echo "getenv          = false"
    echo "environment     = \"REQUESTED_GPUS=${gpus}\""
    echo "request_cpus    = ${cpus}"
    echo "request_memory  = ${memory} GB"
    if [[ "${gpus}" -gt 0 ]]; then
        echo "request_gpus    = ${gpus}"
    fi
    # HTCondor combines this line with its own requirements for GPU, memory and CPU
    if [[ -n "${machine_requirements}" ]]; then
        echo "requirements    = ${machine_requirements}"
    fi
    # NAF specific: maximum runtime in seconds
    echo "+RequestRuntime = $((runtime * 3600))"
    # one job per line of members.txt
    echo "queue FOLD, SEED from ${job_dir}/members.txt"
} > "${job_dir}/job.sub"

trap - ERR

echo "[INFO] Job directory: ${job_dir}"
echo "[INFO] Checkpoint name: ${model_name}, tensorboard name: ${name}"
echo "[INFO] Jobs: ${#members[@]}, one per member of folds ${folds} and seeds ${seeds}"
echo "[INFO] Excluded machines: ${excluded_machines[*]+${excluded_machines[*]}}"
echo "[INFO] Request per job: ${gpus} GPU, ${cpus} CPU, ${memory} GB, ${runtime} h; train.py arguments: ${train_args[*]+${train_args[*]}}"

if [[ "${dry_run}" == "1" ]]; then
    echo "[INFO] Dry run, submit later with: condor_submit ${job_dir}/job.sub"
    exit 0
fi
condor_submit "${job_dir}/job.sub"
