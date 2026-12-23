#!/bin/sh
set -eu

# System tools by full path: PATH may lead into the repository the agent works in.
program=$0
if [ -L "$program" ]; then
    program=$(/usr/bin/readlink "$program")
fi
root=$(CDPATH='' cd -P "$(/usr/bin/dirname "$program")/.." && pwd)
# Keep this process and the service it may start on the same bundled dependencies.
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1
PATH=$(/usr/bin/dirname "$0"):$PATH
export PATH
exec "$root/python/bin/python3.13" -I -c '
import sys
from importlib.metadata import distribution

sys.argv.pop(0)
command, = distribution("keepclue").entry_points.select(group="console_scripts", name=sys.argv[0])
sys.exit(command.load()())
' "${program##*/}" "$@"
