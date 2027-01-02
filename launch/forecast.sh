#!/bin/sh
set -eu

root=$(CDPATH= cd -P "$(dirname "$0")/.." && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1

# Finder may omit Homebrew and framework paths. Prefer the project environment.
find_python() {
    if [ -n "${TON_PYTHON:-}" ]; then
        command -v "$TON_PYTHON"
        return
    fi
    for candidate in "$root/model/.venv/bin/python" "$root/.venv/bin/python" \
        "${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}" "$(command -v python3 || :)" \
        /opt/homebrew/bin/python3 /usr/local/bin/python3 \
        /Library/Frameworks/Python.framework/Versions/Current/bin/python3; do
        [ -x "$candidate" ] || continue
        if "$candidate" -IB -c 'import importlib.util, sys
sys.exit(sys.version_info < (3, 11) or importlib.util.find_spec("numpy") is None)' 2>/dev/null; then
            printf '%s\n' "$candidate"
            return
        fi
    done
    return 1
}

if ! py=$(find_python) || [ ! -f "$py" ] || [ ! -x "$py" ]; then
    echo "Нужен Python 3.11+ с NumPy. Установите model/requirements.txt или укажите TON_PYTHON." >&2
    exit 2
fi
exec "$py" -IB "$root/model" "$@"
