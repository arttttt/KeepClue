#!/bin/sh
# Run from a checkout or pipe to sh. The release includes the Python runtime.
set -eu

install_mnemo() {
    case "$#" in
        0) ;;
        1) if [ "$1" != "--clean" ]; then echo "Usage: install.sh [--clean]" >&2; exit 2; fi ;;
        *) echo "Usage: install.sh [--clean]" >&2; exit 2 ;;
    esac

    system=$(uname -s)
    machine=$(uname -m)
    case "$system-$machine" in
        Darwin-arm64) target=macos-arm64 ;;
        Linux-x86_64) target=linux-x86_64 ;;
        Linux-aarch64|Linux-arm64) target=linux-arm64 ;;
        *) echo "Unsupported platform: $system $machine" >&2; exit 1 ;;
    esac

    base=${MNEMO_RELEASE_URL:-https://github.com/arttttt/mnemo/releases/latest/download}
    archive=mnemo-$target.tar.gz
    prefix=${MNEMO_INSTALL_PREFIX:-${HOME:?}/.local}
    case "$prefix" in
        /*) ;;
        *) echo "MNEMO_INSTALL_PREFIX must be an absolute path" >&2; exit 1 ;;
    esac
    root=$prefix/share/mnemo
    mkdir -p "$root"
    stage=$(mktemp -d "$root/.install.XXXXXXXX")
    trap 'rm -rf "$stage"' EXIT
    trap 'exit 1' HUP INT TERM
    cd "$stage"
    echo "Downloading $archive" >&2
    curl -fsSL --retry 3 "$base/SHA256SUMS" -o SHA256SUMS
    digest=$(awk -v file="$archive" '$2 == file { print $1 }' SHA256SUMS)
    case "$digest" in
        ''|*[!0-9a-f]*) echo "Missing or invalid checksum for $archive" >&2; exit 1 ;;
    esac
    [ "${#digest}" -eq 64 ] || { echo "Invalid SHA-256 length" >&2; exit 1; }
    curl -fsSL --retry 3 "$base/$archive" -o "$archive"
    printf '%s  %s\n' "$digest" "$archive" > expected
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum -c expected >&2
    else
        shasum -a 256 -c expected >&2
    fi
    tar -xzf "$archive"
    mnemo/python/bin/python3.13 -I mnemo/activate.py "$digest" "$@"
}

install_mnemo "$@"
