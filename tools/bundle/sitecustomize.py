"""Keep a shared lease for the lifetime of every bundled process, including the service."""

import fcntl
import sys

_runtime = open(sys.executable, "rb")
fcntl.flock(_runtime, fcntl.LOCK_SH)
