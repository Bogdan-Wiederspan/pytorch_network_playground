#!/usr/bin/env bash

# Creates a virtualenv configured in config.sh and installs its requirements file into it.
# Run once per target after creating config.sh:
#   bash install_env.sh [target]
#
# target: naf or maxwell: training environment of that system (default: detected from the hostname)
#         export: small CPU environment that bbtt-export runs in, see config.sh.template
#         statistical_inference: CPU environment of the statistical inference (jax, evermore), only on naf
#
# The python of every target comes from uv, never from the system.
# Each target has its own python version in config.sh, ex. NAF_PYTHON_VERSION, EXPORT_PYTHON_VERSION.
# The system python is only used once, to create the small virtualenv that holds uv (SETUP_ENV).

set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
target="${1:-}"

# detect host, config.sh needs ML_SYSTEM
# export and statistical_inference are no systems, so the hostname decides there
source "${root}/.setup/host.sh"
if [[ "${target}" == "export" || "${target}" == "statistical_inference" ]]; then
    detect_host ""
else
    detect_host "${target}"
fi

# source config
if [[ ! -f "${root}/config.sh" ]]; then
    echo "[ERROR] ${root}/config.sh not found, run 'source setup.sh' once to create it" >&2
    exit 1
fi
source "${root}/config.sh"

# name of the virtualenv, its requirement file and its python version depend on the target
if [[ "${target}" == "export" ]]; then
    env_name="${EXPORT_ENV:-}"
    env_variable="EXPORT_ENV"
    python_version_variable="EXPORT_PYTHON_VERSION"
    requirements="${root}/sandbox/requirements_export.txt"
    label="export"
elif [[ "${target}" == "statistical_inference" ]]; then
    env_name="${STATISTICAL_INFERENCE_ENV:-}"
    env_variable="STATISTICAL_INFERENCE_ENV"
    python_version_variable="STATISTICAL_INFERENCE_PYTHON_VERSION"
    requirements="${root}/sandbox/requirements_statistical_inference.txt"
    label="statistical_inference"
else
    env_name="${ML_ENV:-}"
    env_variable="ML_ENV"
    # ${ML_SYSTEM^^} is the system in upper case, ex. naf -> NAF_PYTHON_VERSION
    python_version_variable="${ML_SYSTEM^^}_PYTHON_VERSION"
    requirements="${root}/sandbox/requirements_${ML_SYSTEM}.txt"
    label="${ML_SYSTEM}"
fi

if [[ ! -f "${requirements}" ]]; then
    echo "[ERROR] ${requirements} not found" >&2
    exit 1
fi

if [[ -z "${VENV_ROOT:-}" || -z "${env_name}" ]]; then
    echo "[ERROR] VENV_ROOT and ${env_variable} must be set in config.sh, see config.sh.template" >&2
    exit 1
fi

# ${!name} expands the variable whose name is stored in name
python_version="${!python_version_variable:-}"
if [[ -z "${python_version}" || -z "${SETUP_ENV:-}" || -z "${UV_PYTHON_INSTALL_DIR:-}" ]]; then
    echo "[ERROR] ${python_version_variable}, SETUP_ENV and UV_PYTHON_INSTALL_DIR must be set in config.sh, see config.sh.template" >&2
    exit 1
fi

venv_dir="${VENV_ROOT}/${env_name}"
if [[ -f "${venv_dir}/bin/activate" ]]; then
    echo "[ERROR] ${venv_dir} already exists, remove it first to reinstall" >&2
    exit 1
fi

# ---- create the setup virtualenv that holds uv ----
# uv downloads the pythons, but uv itself needs a python to be installed with pip
# this is the only place where the system python is used
# the setup virtualenv is shared by all targets, so it is only created on the first call
# HINT: uv is one program that runs without python, so it keeps working whichever python3 created this virtualenv
setup_dir="${VENV_ROOT}/${SETUP_ENV}"
uv="${setup_dir}/bin/uv"
if [[ ! -x "${uv}" ]]; then
    if ! command -v python3 >/dev/null 2>&1; then
        echo "[ERROR] python3 not found, it is needed once to install uv" >&2
        exit 1
    fi
    echo "[INFO] Creating ${setup_dir} for uv with $(python3 --version)"
    mkdir -p "${VENV_ROOT}"
    python3 -m venv "${setup_dir}"
    "${setup_dir}/bin/pip" install -r "${root}/sandbox/requirements_setup.txt"
fi

# ---- get the python of the target from uv ----
# uv downloads a ready built python, nothing is compiled and no root is needed
# ex. naf has python 3.9.25 as system python, statistical_inference needs 3.13
# uv is only used for this step, the virtualenv and its packages are made by venv and pip
# the python is stored in UV_PYTHON_INSTALL_DIR, a second call finds it there and downloads nothing
# --no-bin: without it uv also puts ex. a python3.13 into ~/.local/bin, that would change the PATH of the user
"${uv}" python install --no-bin "${python_version}"
# --managed-python: only look at pythons from uv, never at a system python that happens to match
python_bin="$("${uv}" python find --managed-python "${python_version}")"

echo "[INFO] Creating ${venv_dir} for ${label} with $("${python_bin}" --version)"

mkdir -p "${VENV_ROOT}"
"${python_bin}" -m venv "${venv_dir}"
source "${venv_dir}/bin/activate"
pip install --upgrade pip
# naf and maxwell also install this package in editable mode (-e .)
# HINT: pip reads the "." as the current directory, not as the directory of the requirements file
# so go to the repository root first, otherwise a call from another directory fails
cd "${root}"
pip install -r "${requirements}"

if [[ "${target}" == "export" ]]; then
    echo "[INFO] Done. bbtt-export uses it through EXPORT_PYTHON, it is never activated by hand"
elif [[ "${target}" == "statistical_inference" ]]; then
    echo "[INFO] Done. Its python is STATISTICAL_INFERENCE_PYTHON (config.sh)"
else
    echo "[INFO] Done. Activate with 'source setup.sh'"
fi
