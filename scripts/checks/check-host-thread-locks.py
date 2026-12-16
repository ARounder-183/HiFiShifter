#!/usr/bin/env python3
"""Host-thread lock gate.

Why this exists
---------------
The host calls us synchronously on its own UI thread: WebView2 message callbacks,
IPlugView callbacks, plugin_register("timer"), ARA model callbacks. If one of those
returns late, the host stops pumping messages -- and the WebView2 delivery we are waiting
on only advances when it pumps. "We wait for a lock" and "the host waits for us to return"
can therefore bite each other.

The rule this gate enforces:

    the host UI thread must not take a lock that the session actor can hold
    for the duration of a projection.

Four shapes are checked:

  1. the body of on_message in editor/gui/client.rs must not mention a mutex at all;
  2. a helper that on_message calls must not reach for one of the *projection* locks
     (document.ui_tracks, a timeline, document.edits) either -- otherwise moving the
     lock one frame down the call stack would silently pass this gate;
  3. any function in ara/model.rs / render/extension/binding.rs that enters an
     AraCallbackGuard must not take self.timeline;
  4. the pending-import reconciler must take NO table lock at all (try_lock only),
     and present_host_inventory must not hold a ui_tracks guard across it (the table
     is a published Arc snapshot now, so taking `ui_tracks_snapshot()` is the safe shape).

Shape 4 is the one that cost a host freeze: the inventory pass held ui_tracks for its
whole body and the reconciler asked the same map a second time. std::sync::Mutex is
not reentrant, so the first inventory pass after an import never returned -- and the
status bar's plugin_get_apply_state error was only the 30 s timeout behind it.

Shape 2 exists because shape 1 alone is trivially satisfiable: wrap the lock in a method
and the callback looks innocent while the wait is unchanged. It resolves one call level
deep, which is exactly where that trick lives.

None of these mistakes is a compile error, and all of them look exactly like "the command
did nothing" in the field. The gate therefore also runs a self-test in both directions: a
planted violation must fail, and the real tree must pass.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLUGIN_SRC = ROOT / "backend" / "hifishifter-plugin" / "src"
CLIENT = PLUGIN_SRC / "editor" / "gui" / "client.rs"
ARA_MODEL = PLUGIN_SRC / "ara" / "model.rs"
BINDING = PLUGIN_SRC / "render" / "extension" / "binding.rs"
DOCUMENT = PLUGIN_SRC / "render" / "document.rs"
WORKSPACE = PLUGIN_SRC / "editor" / "workspace.rs"

# Anything that can block on another thread. lock_or_recover is the crate's own helper;
# Mutex covers a freshly created one. try_lock is deliberately allowed: it never waits.
MUTEX_PATTERN = re.compile(r"\.lock_or_recover\(\)|\.lock\(\)|\bMutex\b")

# The locks a projection holds while it is still calling into the host. A published
# snapshot (a Mutex<Arc<..>> swapped, or a table cloned in one statement) is NOT one of
# these: those critical sections never span a host callback.
LONG_LOCK_PATTERN = re.compile(
    r"\.ui_tracks\s*\.\s*lock"
    r"|ui_tracks_guard\(\)"
    r"|\.timeline\s*\.\s*lock"
    r"|\.edits\s*\.\s*lock"
)

# Known host-thread waits that predate this gate's shape 2. Every entry is DEBT, not a
# licence: the host thread blocks here on a lock the actor can hold across a host call.
# Deleting an entry (by fixing the call) always passes; adding one needs a reason here,
# in the same breath, so the next reader can see what was traded away.
HOST_THREAD_DEBT = {
    "render/extension/session.rs::audio_import_target": (
        "resolves the host track/item from the live inventory; a published snapshot would "
        "have to answer 'which item is this clip', which only the inventory knows"
    ),
    "render/extension/session.rs::host_edit_target": (
        "same inventory lookup, plus a take-FX identity check against the host itself"
    ),
    "render/extension/binding.rs::refresh_ui_inventory": (
        "this IS the inventory projection; it must run where the host may be called"
    ),
    "host/reaper/host_edit.rs::plan_host_edit": (
        "plans a host edit against the live timeline; deferring it to the actor is the fix"
    ),
    "host/reaper/host_split.rs::plan_host_split": (
        "plans a split against the live timeline; deferring it to the actor is the fix"
    ),
    "render/document.rs::workspace_view": (
        "reads the edit table, the timeline and the host facts as one consistent view"
    ),
    "editor/session/host.rs::seed_midi_pitch_source": (
        "one map insert, but into the same edit table a projection holds while it reads "
        "host facts"
    ),
}

# fn NAME( for a method named NAME. Methods are what on_message calls.
FN_HEADER = r"fn\s+{name}\s*(?:<[^>]*>)?\s*\("


def strip_comments(text):
    """Drop // and /* */ comments, keeping string literals intact.

    Without this the gate reads prose: a doc comment that mentions editor.state() counts
    as a call, and a commented-out lock counts as a lock.
    """
    out = []
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char == '"':
            out.append(char)
            index += 1
            while index < length:
                out.append(text[index])
                if text[index] == "\\":
                    index += 1
                    if index < length:
                        out.append(text[index])
                        index += 1
                        continue
                elif text[index] == '"':
                    index += 1
                    break
                index += 1
            continue
        if char == "/" and index + 1 < length:
            if text[index + 1] == "/":
                while index < length and text[index] != "\n":
                    index += 1
                continue
            if text[index + 1] == "*":
                index += 2
                while index + 1 < length and not (text[index] == "*" and text[index + 1] == "/"):
                    index += 1
                index += 2
                continue
        out.append(char)
        index += 1
    return "".join(out)


def _body_after(text, offset):
    """Brace-match the block that opens at or after offset."""
    open_brace = text.find("{", offset)
    if open_brace < 0:
        return None
    depth = 0
    for index in range(open_brace, len(text)):
        char = text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return open_brace, text[open_brace : index + 1]
    return None


def function_body(text, signature):
    """Return (first_line_number, body) for the first function whose header contains
    signature. The body is taken by brace matching so nested blocks are included."""
    index = text.find(signature)
    if index < 0:
        return None
    found = _body_after(text, index)
    if found is None:
        return None
    open_brace, body = found
    return text.count("\n", 0, open_brace) + 1, body


def function_bodies(text, name):
    """Every body defined as fn NAME(...) in text, with its first line number."""
    bodies = []
    for match in re.finditer(FN_HEADER.format(name=re.escape(name)), text):
        # Skip the argument list by paren matching, so a generic parameter or a default
        # value containing a brace cannot be mistaken for the body.
        cursor = text.index("(", match.end() - 1)
        depth = 0
        while cursor < len(text):
            if text[cursor] == "(":
                depth += 1
            elif text[cursor] == ")":
                depth -= 1
                if depth == 0:
                    break
            cursor += 1
        found = _body_after(text, cursor)
        if found is None:
            continue
        open_brace, body = found
        bodies.append((text.count("\n", 0, open_brace) + 1, body))
    return bodies


def check_client(text, label):
    found = function_body(strip_comments(text), "fn on_message(")
    if found is None:
        return [label + ": could not find on_message in the editor client"]
    first_line, body = found
    problems = []
    for match in MUTEX_PATTERN.finditer(body):
        line = first_line + body.count("\n", 0, match.start())
        problems.append(
            "%s:%d: on_message takes a lock (%s); "
            "the host UI thread must read a published snapshot instead"
            % (label, line, match.group(0))
        )
    return problems


def check_client_helpers(client_text, sources, label):
    """One call level down: a helper may not reach for a projection lock either."""
    found = function_body(strip_comments(client_text), "fn on_message(")
    if found is None:
        return [label + ": could not find on_message in the editor client"]
    _, body = found
    called = sorted(set(re.findall(r"\.([a-z_][a-z0-9_]*)\s*\(", body)))
    problems = []
    for relative, raw in sources.items():
        stripped = strip_comments(raw)
        for name in called:
            if ("fn " + name) not in stripped:
                continue
            if (relative + "::" + name) in HOST_THREAD_DEBT:
                continue
            for _, helper in function_bodies(stripped, name):
                hit = LONG_LOCK_PATTERN.search(helper)
                if hit is None:
                    continue
                problems.append(
                    "%s: fn %s takes %s and is called from on_message; "
                    "the host UI thread must read a published snapshot instead"
                    % (relative, name, hit.group(0).split()[-1])
                )
                break
    return problems


def check_ara_callbacks(text, label):
    """Every function that enters an ARA callback guard must stay off the timeline lock."""
    text = strip_comments(text)
    problems = []
    for match in re.finditer(r"AraCallbackGuard::enter\(", text):
        header = text.rfind("fn ", 0, match.start())
        if header < 0:
            continue
        name_end = text.find("(", header)
        name = text[header + 3 : name_end].strip()
        found = function_body(text, "fn " + name + "(")
        if found is None:
            continue
        first_line, body = found
        for hit in re.finditer(r"self\.timeline\s*\.\s*lock", body):
            line = first_line + body.count("\n", 0, hit.start())
            problems.append(
                "%s:%d: ARA callback %s takes the timeline lock; "
                "the host cannot pump while it runs" % (label, line, name)
            )
    return problems


def check_reconciler_takes_no_locks(text, label):
    """The reconciler may only TRY its ledger; taking anything else is the freeze again."""
    found = function_body(strip_comments(text), "fn take_resolved_imports(")
    if found is None:
        return [label + ": could not find take_resolved_imports (the reconciler)"]
    first_line, body = found
    problems = []
    for match in re.finditer(r"\.lock_or_recover\(", body):
        line = first_line + body.count("\n", 0, match.start())
        problems.append(
            "%s:%d: the pending-import reconciler takes a blocking lock; "
            "it runs from the inventory pass and from ARA publish, so it may only try"
            % (label, line)
        )
    return problems


def check_inventory_drops_the_guard(text, label):
    """present_host_inventory must release tracks before reconciling."""
    found = function_body(strip_comments(text), "fn present_host_inventory(")
    if found is None:
        return [label + ": could not find present_host_inventory"]
    first_line, body = found
    call = body.find("publish_pending_imports(")
    if call < 0:
        return [
            "%s:%d: present_host_inventory never reconciles the pending imports; "
            "an imported item would stay pending until some other publish"
            % (label, first_line)
        ]
    before_call = body[:call]
    holds_guard = re.search(r"ui_tracks_guard\(\)|\.ui_tracks\s*\.\s*lock", before_call)
    if holds_guard is not None:
        dropped = before_call.rfind("drop(tracks)")
        if dropped < 0:
            line = first_line + body.count("\n", 0, call)
            return [
                "%s:%d: present_host_inventory reconciles while the ui_tracks guard is still "
                "alive; std::sync::Mutex is not reentrant, so this is a host freeze"
                % (label, line)
            ]
    elif "ui_tracks_snapshot(" not in before_call:
        line = first_line + body.count("\n", 0, call)
        return [
            "%s:%d: present_host_inventory neither takes a ui_tracks snapshot nor shows a "
            "dropped guard before reconciling; the gate cannot prove the lock is released"
            % (label, line)
        ]
    return []


def plugin_sources(root=PLUGIN_SRC):
    """Every plugin source file, keyed by its path relative to src/."""
    return {
        path.relative_to(root).as_posix(): path.read_text(encoding="utf-8", errors="replace")
        for path in sorted(root.rglob("*.rs"))
    }


def run(root_client, root_ara, root_binding, root_document=DOCUMENT,
        root_workspace=WORKSPACE, sources=None):
    client_text = root_client.read_text(encoding="utf-8")
    problems = []
    problems += check_client(client_text, str(root_client))
    problems += check_client_helpers(
        client_text, plugin_sources() if sources is None else sources, str(root_client)
    )
    for path in (root_ara, root_binding):
        problems += check_ara_callbacks(path.read_text(encoding="utf-8"), str(path))
    problems += check_reconciler_takes_no_locks(
        root_document.read_text(encoding="utf-8"), str(root_document)
    )
    problems += check_inventory_drops_the_guard(
        root_workspace.read_text(encoding="utf-8"), str(root_workspace)
    )
    return problems


def self_test():
    """Two directions: a planted violation must fail, and the real tree must pass."""
    failures = []

    planted_client = """
pub(crate) fn on_message(state: &Rc<RefCell<EditorClient>>, text: &str) {
    let moves = editor.timeline.lock_or_recover().close_track_gaps_moves("t", 0.0);
}
"""
    if not check_client(planted_client, "planted"):
        failures.append("a planted timeline lock inside on_message was not reported")

    clean_client = """
pub(crate) fn on_message(state: &Rc<RefCell<EditorClient>>, text: &str) {
    let clips = editor.ui_clips();
}
"""
    if check_client(clean_client, "clean"):
        failures.append("a lock-free on_message was reported as a violation")

    commented_client = """
pub(crate) fn on_message(state: &Rc<RefCell<EditorClient>>, text: &str) {
    // The previous shape called editor.timeline.lock_or_recover() right here.
    let clips = editor.ui_clips();
}
"""
    if check_client(commented_client, "commented"):
        failures.append("a lock mentioned only in a comment was reported as a violation")

    helper_client = """
pub(crate) fn on_message(state: &Rc<RefCell<EditorClient>>, text: &str) {
    let target = editor.write_target("clip")?;
}
"""
    helper_hiding_source = {
        "editor/session/host.rs": """
impl EditorSession {
    pub(crate) fn write_target(&self, clip: &str) -> Result<Target, String> {
        let target = self.document().unwrap().ui_tracks.lock_or_recover().clone();
        Ok(target)
    }
}
"""
    }
    if not check_client_helpers(helper_client, helper_hiding_source, "planted"):
        failures.append("a projection lock one frame down from on_message was not reported")

    snapshot_source = {
        "editor/session/publish.rs": """
impl EditorSession {
    pub(crate) fn write_target(&self, clip: &str) -> Result<Target, String> {
        let tracks = self.host_tracks.lock_or_recover().clone();
        Ok(tracks)
    }
}
"""
    }
    if check_client_helpers(helper_client, snapshot_source, "clean"):
        failures.append("a published-snapshot helper was reported as a violation")

    allowlisted_source = {
        "editor/session/host.rs": """
impl EditorSession {
    pub(crate) fn seed_midi_pitch_source(&self, item: &str) {
        self.document().unwrap().edits.lock_or_recover().insert(item);
    }
}
"""
    }
    allowlisted_client = """
pub(crate) fn on_message(state: &Rc<RefCell<EditorClient>>, text: &str) {
    editor.seed_midi_pitch_source("item");
}
"""
    if check_client_helpers(allowlisted_client, allowlisted_source, "allowlisted"):
        failures.append("a documented host-thread debt entry was reported as a violation")

    planted_ara = """
    fn end_editing(&mut self) {
        let _callback = crate::host::AraCallbackGuard::enter("end_editing");
        let _ = self.timeline.lock_or_recover();
    }
"""
    if not check_ara_callbacks(planted_ara, "planted"):
        failures.append("a planted timeline lock inside an ARA callback was not reported")

    clean_ara = """
    fn end_editing(&mut self) {
        let _callback = crate::host::AraCallbackGuard::enter("end_editing");
        self.remap_and_log();
    }
"""
    if check_ara_callbacks(clean_ara, "clean"):
        failures.append("a lock-free ARA callback was reported as a violation")

    planted_reconciler = """
    fn take_resolved_imports(&self, claims: &ImportClaims) -> Option<Vec<ResolvedImport>> {
        let mut imports = self.pending_imports.lock_or_recover();
        None
    }
"""
    if not check_reconciler_takes_no_locks(planted_reconciler, "planted"):
        failures.append("a planted blocking lock in the reconciler was not reported")

    clean_reconciler = """
    fn take_resolved_imports(&self, claims: &ImportClaims) -> Option<Vec<ResolvedImport>> {
        let mut imports = try_lock_or_recover(&self.pending_imports)?;
        None
    }
"""
    if check_reconciler_takes_no_locks(clean_reconciler, "clean"):
        failures.append("a try-lock reconciler was reported as a violation")

    planted_inventory = """
    pub(crate) fn present_host_inventory(&self, timeline: &mut TimelineState, namespace: &str) {
        let tracks = self.ui_tracks.lock_or_recover();
        self.publish_pending_imports(&claims);
    }
"""
    if not check_inventory_drops_the_guard(planted_inventory, "planted"):
        failures.append("an inventory pass that reconciles under its guard was not reported")

    clean_inventory = """
    pub(crate) fn present_host_inventory(&self, timeline: &mut TimelineState, namespace: &str) {
        let tracks = self.ui_tracks.lock_or_recover();
        drop(tracks);
        self.publish_pending_imports(&claims);
    }
"""
    if check_inventory_drops_the_guard(clean_inventory, "clean"):
        failures.append("an inventory pass that drops the guard first was reported")

    clean_snapshot_inventory = """
    pub(crate) fn present_host_inventory(&self, timeline: &mut TimelineState, namespace: &str) {
        let tracks = self.ui_tracks_snapshot();
        self.publish_pending_imports(&claims);
    }
"""
    if check_inventory_drops_the_guard(clean_snapshot_inventory, "clean-snapshot"):
        failures.append("an inventory pass that uses a snapshot was reported")

    planted_unknown_inventory = """
    pub(crate) fn present_host_inventory(&self, timeline: &mut TimelineState, namespace: &str) {
        let tracks = self.other_table();
        self.publish_pending_imports(&claims);
    }
"""
    if not check_inventory_drops_the_guard(planted_unknown_inventory, "planted-unknown"):
        failures.append("an inventory pass without a proven snapshot/guard drop was not reported")

    for message in failures:
        print("self-test: " + message)
    if failures:
        return 1
    print("host-thread lock gate self-test: ok")
    return 0


def main(argv):
    if "--self-test" in argv:
        return self_test()
    problems = run(CLIENT, ARA_MODEL, BINDING)
    if problems:
        print("Host-thread lock gate failed:")
        for problem in problems:
            print("  " + problem)
        return 1
    print("host-thread lock gate: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
