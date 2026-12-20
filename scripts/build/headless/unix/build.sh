#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# Build the headless `hfs` CLI for macOS / Linux.
#
#     scripts/build/headless/unix/build.sh                      # host arch, release profile
#     scripts/build/headless/unix/build.sh --profile=dist --out=DIR
#     scripts/build/headless/unix/build.sh --universal --out=DIR  # macOS: lipo both slices
#     scripts/build/headless/unix/build.sh --target=aarch64-apple-darwin
#
# The packaging scripts call this so every distribution carries an `hfs` built
# from the same workspace revision as the App:
#   Linux   AppImage usr/bin/hifishifter-hfs, deb/rpm /usr/bin/hifishifter-hfs
#   macOS   HiFiShifter.app/Contents/MacOS/hfs (plus /usr/local/bin launcher in the pkg)
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

readonly SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
readonly REPO_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
readonly BACKEND_DIR="$REPO_ROOT/backend"

PROFILE="release"
OUT="$REPO_ROOT/dist"
TARGET=""
UNIVERSAL=0

log() { printf '[headless] %s\n' "$*"; }
die() { printf '[headless] ERROR: %s\n' "$*" >&2; exit 1; }

usage() {
    cat <<'USAGE'
Usage: scripts/build/headless/unix/build.sh [options]

  --profile=release|dist|dev   cargo profile (default release)
  --target=TRIPLE              cross-compile for TRIPLE
  --universal                  macOS only: build arm64 + x86_64 and lipo
  --out=DIR                    output directory for hfs (default dist/)
  -h, --help
USAGE
}

while [ $# -gt 0 ]; do
    case "$1" in
        --profile=*) PROFILE="${1#*=}"; shift ;;
        --profile)   [ $# -ge 2 ] || die "--profile requires a value"; PROFILE="$2"; shift 2 ;;
        --target=*)  TARGET="${1#*=}"; shift ;;
        --target)    [ $# -ge 2 ] || die "--target requires a value"; TARGET="$2"; shift 2 ;;
        --universal) UNIVERSAL=1; shift ;;
        --out=*)     OUT="${1#*=}"; shift ;;
        --out)       [ $# -ge 2 ] || die "--out requires a value"; OUT="$2"; shift 2 ;;
        -h|--help)   usage; exit 0 ;;
        *)           die "unknown option: $1 (see --help)" ;;
    esac
done

PROFILE_DIR="$PROFILE"
[ "$PROFILE" = "dev" ] && PROFILE_DIR="debug"
CARGO_TARGET_ROOT="${CARGO_TARGET_DIR:-$BACKEND_DIR/target}"

# <target-or-empty>: build and print the path of the produced hfs binary.
build_one() {
    local target="$1" bin
    local -a args=(build --manifest-path "$BACKEND_DIR/Cargo.toml" -p hifishifter-headless --profile "$PROFILE" --locked)
    [ -n "$target" ] && args+=(--target "$target")
    CARGO_TERM_COLOR=never cargo "${args[@]}" 1>&2 || die "cargo build failed (profile $PROFILE, target ${target:-host})"
    bin="$CARGO_TARGET_ROOT${target:+/$target}/$PROFILE_DIR/hfs"
    [ -f "$bin" ] || die "build succeeded but the hfs binary is missing: $bin"
    printf '%s\n' "$bin"
}

mkdir -p "$OUT"
if [ "$UNIVERSAL" = "1" ]; then
    [ "$(uname -s)" = "Darwin" ] || die "--universal is only valid on macOS"
    command -v lipo >/dev/null 2>&1 || die "lipo missing"
    arm="$(build_one aarch64-apple-darwin)"
    intel="$(build_one x86_64-apple-darwin)"
    rm -f "$OUT/hfs"
    lipo -create -output "$OUT/hfs" "$arm" "$intel" || die "lipo failed"
else
    bin="$(build_one "$TARGET")"
    cp -f "$bin" "$OUT/hfs" || die "failed to copy $bin -> $OUT/hfs"
fi
chmod 755 "$OUT/hfs"
log "artifact $OUT/hfs ($(du -h "$OUT/hfs" | cut -f1))"
log "done"
