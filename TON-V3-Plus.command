#!/bin/zsh
set -eu
root="${0:A:h}"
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
    # Terminal opened by Finder may only see Apple's Python 3.9.
    py=""
    for candidate in "$(command -v python3 || true)" \
        /opt/homebrew/bin/python3 /usr/local/bin/python3 \
        /Library/Frameworks/Python.framework/Versions/Current/bin/python3; do
        if [[ -x "$candidate" ]] && "$candidate" -ISB -c \
            'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then
            py="$candidate"
            break
        fi
    done
fi
if [[ ! -f "$py" || ! -x "$py" ]]; then
    print -u2 "Укажите путь к Python 3.11 или новее в TON_PYTHON."
    exit 2
fi
if (( $# == 0 )); then
    set -- --mvp
fi
exec "$py" -I -B "$root/ton_v3_plus_start.py" "$@"
