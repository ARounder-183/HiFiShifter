#!/usr/bin/env python3
"""Verify the frontend invoke surface matches a real backend command.

The frontend reaches the backend through `frontend/src/services/invoke.ts`, whose
switch maps a method name to its named arguments. A method that no backend
dispatches is a *silent* dead control: the UI renders, the click produces a
promise rejection nobody surfaces. This check makes that class of drift fail in
CI instead of in a user's session.

Four surfaces exist, and all are legitimate:

  * the standalone app registers its commands in `backend/src-tauri/src/lib.rs`
    (`tauri::generate_handler![...]`);
  * the ARA plugin dispatches its own in `editor/commands.rs` (actor thread),
    `editor/gui/client.rs` (the embedded editor's policy table, shared by all
    platforms since the editor became a platform port - the former
    `editor/webview.rs` UI-thread surface lives there now), and
    `capture/commands.rs` (forwarded from the editor page via
    `is_capture_command()`).

A frontend method must appear in at least one of them. The reverse direction is
deliberately *not* checked: a backend command with no frontend caller is normal
(plugin-only control paths, diagnostic entry points).

MAINTENANCE RULE: a new dispatch surface (a module with its own
`"command" => ...` match) MUST be registered in the constants below — the same
obligation `check-ffi-guards.py` documents for its SCAN_ROOTS. An unregistered
surface makes this gate report live commands as dead ones, which trains people
to ignore the gate.

Exit code 0 when every method is accounted for, 1 otherwise.
"""

from __future__ import annotations

import pathlib
import re
import sys

# On Windows, stdout follows the ANSI code page (cp1252 on English systems, GBK
# on Chinese ones); printing characters outside it raises UnicodeEncodeError and
# kills the process -- not a single real finding reaches the log, and what shows
# red is the encoding, not the rule.
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT = pathlib.Path(__file__).resolve().parents[2]
INVOKE = ROOT / "frontend" / "src" / "services" / "invoke.ts"
APP_LIB = ROOT / "backend" / "src-tauri" / "src" / "lib.rs"
PLUGIN_ACTOR = ROOT / "backend" / "hifishifter-plugin" / "src" / "editor" / "commands.rs"
PLUGIN_EDITOR_UI = ROOT / "backend" / "hifishifter-plugin" / "src" / "editor" / "gui" / "client.rs"
PLUGIN_CAPTURE = ROOT / "backend" / "hifishifter-plugin" / "src" / "capture" / "commands.rs"
PLUGIN_LOCAL_EDIT = ROOT / "backend" / "hifishifter-plugin" / "src" / "editor" / "local_edit.rs"
# Comparisons in client.rs such as `request["command"] == protocol::PAGE_READY`
# use constants; the constant values are declared in protocol.rs (plugin_ready
# is the page's first sentence, plugin_heap its self-reported memory info).
PLUGIN_PROTOCOL = ROOT / "backend" / "hifishifter-plugin" / "src" / "editor" / "gui" / "protocol.rs"

# Commands that exist on only one of the two backends.
#
# [Why an explicit list] The frontend calls the same method name from both the
# standalone app and the ARA plugin. Before this list, the gate checked only
# "method is in app ∪ plugin": one side could be missing and still pass -- that
# is exactly how `history_step` / `history_seek` went missing in the app.
# New drift is now a failure: every method name that is present on only one side
# must be deliberately recorded here (and the list is checked both ways, so a
# stale entry cannot silently keep an old hole open).
APP_ONLY_COMMANDS = frozenset({
    "acknowledge_mcp_view",
    "add_clip",
    "add_clip_take_from_media",
    "add_track_tree",
    "analyze_clip_silence",
    "attach_midi_pitch_source",
    "cancel_background_render",
    "check_source_files_changed",
    "clear_gain_preview",
    "close_track_gaps",
    "close_window",
    "copy_timeline_tracks",
    "create_clips_bulk",
    "create_midi_clip",
    "cycle_clip_takes",
    "duplicate_clip_take",
    "duplicate_track",
    "explode_clip_takes",
    "get_auto_backup_settings",
    "get_mcp_guide_info",
    "get_mcp_status",
    "get_mcp_view",
    "get_onnx_diagnostic",
    "get_recording_apps",
    "get_recording_devices",
    "get_recording_settings",
    "get_recording_state",
    "get_render_cache_stats",
    "glue_clips",
    "has_reaper_clipboard",
    "host_link_list",
    "host_link_open",
    "host_link_refresh",
    "host_link_submit",
    "import_audio_bytes",
    "import_media_files_as_takes",
    "import_midi_as_clip",
    "import_project",
    "import_project_dialog",
    "import_reaper_project",
    "import_vocalshifter_project",
    "load_default_model",
    "load_model",
    "mark_frontend_ready",
    "new_project",
    "open_audio_dialog_for_source",
    "open_project",
    "open_project_dialog",
    "open_reaper_dialog",
    "open_render_cache_dir",
    "open_vocalshifter_dialog",
    "pack_clips_into_takes",
    "paste_reaper_clipboard",
    "pick_files_bytes",
    "pick_output_path",
    "pick_project_save_path",
    "process_audio",
    "record_param_selection_step",
    "remove_clip_silence",
    "remove_clip_take",
    "rename_clip_take",
    "replace_clip_source",
    "replace_midi_clip_data",
    "replace_midi_take",
    "reveal_export_paths",
    "run_timed_auto_backup",
    "save_auto_backup_settings",
    "save_output_to_location",
    "save_project",
    "save_project_as",
    "save_project_to_path",
    "save_recording_settings",
    "save_separated",
    "scan_and_convert_fake_stereo",
    "search_source_file_replacements",
    "set_clip_active_take",
    "set_gain_preview",
    "set_mcp_enabled",
    "set_mcp_permissions",
    "set_mcp_preferences",
    "set_metronome",
    "set_pitch_shift",
    "set_project_length",
    "set_project_save_undo_history",
    "set_system_bars",
    "start_background_render",
    "start_recording",
    "stop_recording",
    "synthesize",
    "test_mcp_connection",
    "toggle_group_disabled",
    "voicebank_audio",
    "voicebank_import",
    "voicebank_save",
    "voicebank_scan",
})

PLUGIN_ONLY_COMMANDS = frozenset({
    "capture_cancel",
    "capture_clear",
    "capture_delete_take",
    "capture_set_options",
    "capture_start",
    "capture_status",
    "capture_stop",
    "create_host_track",
    "create_midi_item",
    "emit_ui_event",
    "export_host_take_pitch",
    "host_key_focus",
    "host_key_owned_set",
    "host_key_relay",
    "host_link_export",
    "host_link_status",
    "import_host_take_pitch",
    "import_midi_as_host_take",
    "import_native_audio_file",
    "import_native_midi_file",
    "open_host_midi_editor",
    "plugin_get_apply_state",
    "plugin_health",
    "plugin_mcp_disable",
    "plugin_mcp_enable",
    "plugin_mcp_guide_info",
    "plugin_mcp_open_docs",
    "plugin_mcp_set_permissions",
    "plugin_mcp_set_preferences",
    "plugin_mcp_status",
    "plugin_mcp_test_connection",
    "plugin_mcp_undo_last_agent_step",
    "plugin_heap",
    "plugin_ready",
    "plugin_refresh",
    "plugin_ui_ready",
    "replace_midi_host_take",
    "reset_capture_arrangement",
    "resolve_native_file",
})


def read(path: pathlib.Path) -> str:
    if not path.is_file():
        raise SystemExit(f"check-command-gating: missing {path}")
    return path.read_text(encoding="utf-8")


def frontend_methods(source: str) -> set[str]:
    """Method names the frontend can ask for: switch arms + the no-arg allow-list."""
    methods = set(re.findall(r'^\s*case "([A-Za-z0-9_]+)":', source, re.MULTILINE))
    # `NO_ARG_COMMANDS` is a Set literal of bare string entries.
    block = re.search(
        r"NO_ARG_COMMANDS[^=]*=\s*new Set\(\[(.*?)\]\)", source, re.DOTALL
    )
    if block:
        methods |= set(re.findall(r'"([A-Za-z0-9_]+)"', block.group(1)))
    return methods


def app_commands(source: str) -> set[str]:
    """Commands registered with Tauri's `generate_handler!` macro."""
    block = re.search(r"generate_handler!\[(.*?)\]", source, re.DOTALL)
    if not block:
        return set()
    # Entries look like `commands::name` or `commands::sub::name`.
    return {entry.rsplit("::", 1)[-1] for entry in re.findall(r"([A-Za-z0-9_:]+)\s*,", block.group(1))}


def plugin_commands(*sources: str) -> set[str]:
    """Commands the plugin dispatches on either thread."""
    commands: set[str] = set()
    for source in sources:
        commands |= set(re.findall(r'"([A-Za-z0-9_]+)"\s*=>', source))
        # Multi-line match-arm alternations:
        #   "a" | "b"
        #   | "c" => ...
        for group in re.findall(r'((?:"[A-Za-z0-9_]+"\s*\|\s*)*"[A-Za-z0-9_]+")\s*=>', source):
            commands |= set(re.findall(r'"([A-Za-z0-9_]+)"', group))
        commands |= set(re.findall(r'Some\("([A-Za-z0-9_]+)"\)', source))
        commands |= set(re.findall(r'Some\(command @ \(([^)]*)\)\)', source))
        # The multi-arm forms above only capture the first alternative; collect the
        # quoted names inside every `Some(command @ (...))` group separately.
        for group in re.findall(r"Some\((?:command @ )?\(([^)]*)\)\)", source):
            commands |= set(re.findall(r'"([A-Za-z0-9_]+)"', group))
        commands |= set(re.findall(r'Some\("([A-Za-z0-9_]+)"\)\s*\|', source))
        # `request["command"] == protocol::NAME` constant comparison: use the
        # `const NAME: &str = "value"` declarations in protocol.rs to resolve
        # the constant name to a command name. The literal regexes above cannot
        # catch this form; without it, plugin_ready / plugin_heap would be
        # misreported as "not dispatched by any backend".
        for const_name in re.findall(r'request\["command"\]\s*==\s*protocol::([A-Za-z0-9_]+)', source):
            commands |= set(
                re.findall(
                    rf'const\s+{re.escape(const_name)}\s*:\s*&str\s*=\s*"([A-Za-z0-9_]+)"',
                    read(PLUGIN_PROTOCOL),
                )
            )
    return commands


def main() -> int:
    methods = frontend_methods(read(INVOKE))
    app = app_commands(read(APP_LIB))
    plugin = plugin_commands(
        read(PLUGIN_ACTOR), read(PLUGIN_EDITOR_UI), read(PLUGIN_CAPTURE)
    )
    # Local-timeline editing is dispatched inside `local_edit.rs` through match
    # arms like `"move_clip" | "split_clip" => ...`; scan its quoted command
    # names (the general regex only catches the final alternative).
    local_edit = read(PLUGIN_LOCAL_EDIT)
    plugin |= set(re.findall(r'"([A-Za-z0-9_]+)"(?=\s*(?:\||=>))', local_edit))
    known = app | plugin

    missing = sorted(methods - known)
    print(
        f"check-command-gating: {len(methods)} frontend method(s); "
        f"app={len(app)} plugin={len(plugin)}"
    )
    if missing:
        print("\nfrontend invokes commands no backend dispatches:")
        for name in missing:
            print(f"  - {name}")
        print(
            "\nEither wire the command into the plugin/app, or stop invoking it. "
            "A control that only rejects at runtime is worse than a disabled one."
        )
        return 1

    # Per-surface coverage: a method that only one backend answers is a silent
    # dead control on the other host. Every such method must be listed above.
    app_only = sorted((methods & app) - plugin)
    plugin_only = sorted((methods & plugin) - app)
    unexplained = sorted(set(app_only) - APP_ONLY_COMMANDS) + sorted(
        set(plugin_only) - PLUGIN_ONLY_COMMANDS
    )
    stale = sorted(APP_ONLY_COMMANDS - set(app_only)) + sorted(
        PLUGIN_ONLY_COMMANDS - set(plugin_only)
    )
    if unexplained:
        print("\ncommands present on only one backend, not in the explicit allowlist:")
        for name in unexplained:
            print(f"  - {name}")
        print(
            "\nAdd the missing backend command, or record why it is one-sided in "
            "APP_ONLY_COMMANDS / PLUGIN_ONLY_COMMANDS."
        )
        return 1
    if stale:
        print("\nallowlist entries that no longer describe a one-sided command:")
        for name in stale:
            print(f"  - {name}")
        print("\nRemove stale entries from APP_ONLY_COMMANDS / PLUGIN_ONLY_COMMANDS.")
        return 1
    # "Copy path / copy link" does not need transient user activation; the
    # WebView clipboard loses its gesture after a menu action goes through a
    # dynamic import plus several IPC hops. Both hosts must keep the native
    # plain-text channel, otherwise these two copy actions silently degrade
    # into guaranteed failures.
    clip = read(ROOT / "backend" / "hifishifter-clipboard" / "src" / "system_clipboard.rs")
    native = [
        "pub fn write_text(text: &str) -> Result<(), String>",
        "pub fn validate_clipboard_text(text: &str) -> Result<(), &'static str>",
    ]
    for declaration in native:
        if declaration not in clip:
            print(f"check-command-gating: native clipboard API missing: {declaration}")
            return 1
    for host, source in (("app", read(APP_LIB)), ("plugin", read(PLUGIN_ACTOR))):
        if "write_clipboard_text" not in source:
            print(f"check-command-gating: {host} has no write_clipboard_text command")
            return 1
    print("every frontend command is dispatched by the app or the plugin")
    return 0


if __name__ == "__main__":
    sys.exit(main())
