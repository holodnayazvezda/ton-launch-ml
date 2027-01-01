#!/bin/sh
# Double-click in Finder, or pass the same arguments as on Linux.
set -eu
here=$(CDPATH= cd -P "$(dirname "$0")" && pwd)
exec /bin/sh "$here/ton-v3-plus.sh" "$@"
