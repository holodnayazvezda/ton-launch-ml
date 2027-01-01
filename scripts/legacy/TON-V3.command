#!/bin/zsh
set -eu
root="${0:A:h:h:h}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
if [[ -n "${TON_PYTHON:-}" ]]; then
    py="$TON_PYTHON"
elif [[ -x "$root/.venv/bin/python" ]]; then
    py="$root/.venv/bin/python"
elif [[ -x "$root/.venv-ton-tabular/bin/python" ]]; then
    py="$root/.venv-ton-tabular/bin/python"
elif [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
    py="$VIRTUAL_ENV/bin/python"
else
    py="$(command -v python3 || true)"
fi
if [[ ! -x "$py" ]]; then
    print -u2 "Укажите путь к Python 3.11 или новее в TON_PYTHON."
    exit 2
fi
exec "$py" -E -s -B "$root/model/ton_v3_start.py" "$@"
