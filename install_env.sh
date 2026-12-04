#!/usr/bin/env bash

# Creates a virtualenv configured in config.sh and installs its requirements file into it.
# Run once per target after creating config.sh:
#   bash install_env.sh [python executable] [target]
#
# python executable: used to create the venv (default: python3), e.g. python3.11
# target:            naf or maxwell: training environment of that system (default: detected from the hostname)
#                    export: small CPU environment that bbtt-export runs in, see config.sh.template

set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${1:-python3}"
target="${2:-}"

# detect host, config.sh needs ML_SYSTEM; the export environment is no system, so the hostname decides there
source "${root}/.setup/host.sh"
if [[ "${target}" == "export" ]]; then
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

# name of the virtualenv and its requirement file depend on the target
if [[ "${target}" == "export" ]]; then
    env_name="${EXPORT_ENV:-}"
    env_variable="EXPORT_ENV"
    requirements="${root}/requirements_export.txt"
    label="export"
else
    env_name="${ML_ENV:-}"
    env_variable="ML_ENV"
    requirements="${root}/requirements_${ML_SYSTEM}.txt"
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

venv_dir="${VENV_ROOT}/${env_name}"
if [[ -f "${venv_dir}/bin/activate" ]]; then
    echo "[ERROR] ${venv_dir} already exists, remove it first to reinstall" >&2
    exit 1
fi

if ! command -v "${python_bin}" >/dev/null 2>&1; then
    echo "[ERROR] ${python_bin} not found" >&2
    exit 1
fi
echo "[INFO] Creating ${venv_dir} for ${label} with $("${python_bin}" --version)"

mkdir -p "${VENV_ROOT}"
"${python_bin}" -m venv "${venv_dir}"
source "${venv_dir}/bin/activate"
pip install --upgrade pip
pip install -r "${requirements}"   # naf and maxwell also install this package in editable mode (-e .)

if [[ "${target}" == "export" ]]; then
    echo "[INFO] Done. bbtt-export uses it through EXPORT_PYTHON, it is never activated by hand"
else
    echo "[INFO] Done. Activate with 'source setup.sh'"
fi
