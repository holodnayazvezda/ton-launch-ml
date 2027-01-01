#!/bin/zsh
# Run relative to this folder, while leaving --batch and --files paths relative to the caller.
set -eu
root="${0:A:h}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
if [[ -n "${TON_PYTHON:-}" ]]; then
    py="$TON_PYTHON"
elif [[ -x "$root/.venv/bin/python" ]]; then
    py="$root/.venv/bin/python"
elif [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
    py="$VIRTUAL_ENV/bin/python"
elif [[ -x "$HOME/.cache/uv/environments-v2/ton-day-3b56527a79b4499d/bin/python" ]]; then
    py="$HOME/.cache/uv/environments-v2/ton-day-3b56527a79b4499d/bin/python"
else
    py="$(command -v python3 || true)"
fi
if [[ ! -x "$py" ]] || ! "$py" -E -s -B -c 'import sys; sys.exit(sys.version_info < (3,11))'; then
    print -u2 "Укажите путь к Python 3.11 или новее в TON_PYTHON."
    exit 2
fi
if [[ $# -eq 0 ]]; then
    set -- --tour
fi
exec "$py" -E -s -B "$root/ton_v2_start.py" "$@"
