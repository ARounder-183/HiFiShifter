#!/bin/bash
#
# HiFiShifter macOS uninstaller.
#
# [Why this is an app and not a shell script in a README] macOS has no "Add or Remove
# Programs". An app installed by a pkg is removed with pkgutil and rm by whoever knows the
# paths — which is nobody. Uninstall HiFiShifter.app gives the user what Windows users
# already have: a window with a list of exactly what will be removed, the elevation needed
# to write outside /Applications, and a clear result. The app is installed by the unified
# package (and published as -uninstaller.zip), so the person who deleted the download still
# has it.
#
# [Why the app exists at all] A pkg cannot say "Uninstall": Installer.app supplies the title
# prefix, the Standard Install page and the Install button, and no Distribution XML field
# changes them. This script is the one removal engine behind that app.
#
# [Why `set -e` is absent] Every step is "remove it if it exists". A missing path is the
# normal case (a user who never installed CLAP), and aborting halfway would leave a machine
# that is neither installed nor clean. Failures are counted instead: the script exits 1 when
# any path survived, which is what makes the app show its failure page and log.
#
# [Why the receipts are forgotten] A leftover receipt makes `pkgutil --pkgs` claim a
# package is still installed, and the next installer treats the machine as an upgrade. The
# uninstaller pkg of earlier releases also left its own receipt; forgetting it here cleans
# up after an upgrade.
#
# [Why this app goes last] This script lives inside Uninstall HiFiShifter.app. Deleting the
# bundle before the rest of the work is done would remove the script the running bash is
# still reading; the order costs nothing and removes the question.

set -u

failures=0

log() { printf '[HiFiShifter uninstall] %s\n' "$*"; }

remove() {
    [ -e "$1" ] || return 0
    if /bin/rm -rf "$1" 2>/dev/null; then
        log "removed $1"
    else
        log "could not remove $1"
        failures=$((failures + 1))
    fi
}

# ── The installed product ───────────────────────────────────────────────────
remove "/Applications/HiFiShifter.app"
remove "/usr/local/bin/hifishifter-hfs"
remove "/Library/Audio/Plug-Ins/VST3/HiFiShifter.vst3"
remove "/Library/Audio/Plug-Ins/CLAP/HiFiShifter.clap"

# ── Receipts ────────────────────────────────────────────────────────────────
# The first four are the component packages of the current product archive; the uninstaller
# receipt and the two single-package identifiers belong to earlier releases, forgotten so an
# upgrade does not leave receipts for packages that no longer exist.
for identifier in \
    com.arounder.hifishifter.app \
    com.arounder.hifishifter.models \
    com.arounder.hifishifter.hfs \
    com.arounder.hifishifter.vst3 \
    com.arounder.hifishifter.clap \
    com.arounder.hifishifter.uninstaller \
    com.hifishifter.unified \
    com.hifishifter.plugins ; do
    /usr/sbin/pkgutil --forget "$identifier" >/dev/null 2>&1 || true
done

# ── Per-user data ───────────────────────────────────────────────────────────
# [Why the console user instead of $HOME] This script runs as root (the app uses
# `do shell script ... with administrator privileges`), so $HOME is /var/root. The files to
# clean belong to the person who is logged in, and /dev/console names them. SUDO_USER is the
# CI path (`sudo bash .../uninstall.sh`), where /dev/console belongs to root.
target_user=""
if [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != "root" ]; then
    target_user="$SUDO_USER"
else
    target_user="$(/usr/bin/stat -f '%Su' /dev/console 2>/dev/null || true)"
fi
case "$target_user" in
    ""|root|loginwindow|_mbsetupuser) target_user="" ;;
esac

if [ -n "$target_user" ]; then
    home="$(/usr/bin/dscl . -read "/Users/$target_user" NFSHomeDirectory 2>/dev/null | /usr/bin/awk '{print $2}')"
    [ -n "${home:-}" ] || home="/Users/$target_user"
    if [ -d "$home" ]; then
        log "cleaning derived data under $home"
        # These names belong to backend/hifishifter-kernel/src/app_paths.rs; the static gate
        # check-macos-pkg.py fails if the two lists drift apart.
        #
        # [Why Library/Application Support is NOT in this list] That directory is not ours to
        # delete: it holds the user's settings, the plug-in notepad, and -- the decisive one --
        # "models-user", where someone who brought their own weights keeps them. Deleting a
        # multi-gigabyte file the installer never wrote is not "uninstalling the product".
        # Caches, logs, WebView data and the saved window state are derived, so they go.
        for relative in \
            "Library/Caches/HiFiShifter" \
            "Library/Logs/HiFiShifter" \
            "Library/Caches/com.arounder.hifishifter" \
            "Library/Logs/com.arounder.hifishifter" \
            "Library/WebKit/com.arounder.hifishifter" \
            "Library/HTTPStorages/com.arounder.hifishifter" \
            "Library/Saved Application State/com.arounder.hifishifter.savedState" ; do
            remove "$home/$relative"
        done
        kept="$home/Library/Application Support/HiFiShifter"
        if [ -e "$kept" ]; then
            log "kept $kept (settings, plug-in notes and your own model files)"
        fi
    fi
else
    log "no logged-in user found; per-user caches and settings were left alone"
fi

# ── The shared payload directory (models and licences) ────────────────────────
remove "/Library/Application Support/HiFiShifter"

# ── This app itself ──────────────────────────────────────────────────────────
# Last: the script lives inside this bundle, and bash is still reading it.
remove "/Applications/Uninstall HiFiShifter.app"

if [ "$failures" -gt 0 ]; then
    log "$failures path(s) could not be removed"
    exit 1
fi

exit 0
