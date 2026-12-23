#!/bin/sh
# Run from a checkout or pipe to sh. The release includes the Python runtime.
set -eu

fetch_asset() {
    if [ -n "$local_assets" ]; then
        cp "$local_assets/$1" "$1"
    else
        curl -fsSL --retry 3 "$base/$1" -o "$1"
    fi
}

install_keepclue() {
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

    # Keep the asset names and layout readable by the installer shipped in 2026.12.18.
    base=${KEEPCLUE_RELEASE_URL:-${MNEMO_RELEASE_URL:-https://github.com/arttttt/mnemo/releases/latest/download}}
    archive=mnemo-$target.tar.gz
    # An unpacked Actions artifact carries its own archive beside this script.
    # Never look for files in the caller's directory when piped to sh.
    local_assets=
    if [ -z "${KEEPCLUE_RELEASE_URL:-}${MNEMO_RELEASE_URL:-}" ] && [ "${0##*/}" = install.sh ]; then
        sibling=$(CDPATH='' cd -P "$(dirname "$0")" && pwd)
        if [ -f "$sibling/SHA256SUMS" ]; then
            local_assets=$sibling
        fi
    fi
    prefix=${KEEPCLUE_INSTALL_PREFIX:-${MNEMO_INSTALL_PREFIX:-${HOME:?}/.local}}
    case "$prefix" in
        /*) ;;
        *) echo "KEEPCLUE_INSTALL_PREFIX must be an absolute path" >&2; exit 1 ;;
    esac
    root=$prefix/share/mnemo
    mkdir -p "$root"
    stage=$(mktemp -d "$root/.install.XXXXXXXX")
    trap 'rm -rf "$stage"' EXIT
    trap 'exit 1' HUP INT TERM
    cd "$stage"
    echo "Installing $archive" >&2
    fetch_asset SHA256SUMS
    digest=$(awk -v file="$archive" '$2 == file { print $1 }' SHA256SUMS)
    case "$digest" in
        ''|*[!0-9a-f]*) echo "Missing or invalid checksum for $archive" >&2; exit 1 ;;
    esac
    [ "${#digest}" -eq 64 ] || { echo "Invalid SHA-256 length" >&2; exit 1; }
    fetch_asset "$archive"
    printf '%s  %s\n' "$digest" "$archive" > expected
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum -c expected >&2
    else
        shasum -a 256 -c expected >&2
    fi
    tar -xzf "$archive"
    mnemo/python/bin/python3.13 -I mnemo/activate.py "$digest" "$@"
}

install_keepclue "$@"
