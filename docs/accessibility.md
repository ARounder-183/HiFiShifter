# Accessibility & screen-reader interface

HiFiShifter's editing surfaces are canvas kernels, so they are invisible to UI
Automation and screen readers unless a semantic projection is mounted next to
them. This page describes that contract, its keyboard model, and the checks that
keep it from regressing. The version an Agent reads over MCP is
`hfs_get_guide(topic="computer-use")` (source: `skills/hfs-use/computer-use.md`).

## Semantic projection layer

The accessible tree is derived from the same Redux / kernel state as the canvas:
there is no second source of truth and no DOM measurement.

| Surface | File | Role |
| --- | --- | --- |
| Timeline | `frontend/src/components/layout/timeline/a11y/TimelineA11yLayer.tsx` | `tree` → `treeitem` (track → clip → take) |
| MIDI notes | `frontend/src/components/layout/midiEditor/a11y/MidiA11yLayer.tsx` | `listbox` → `option` |
| Parameter curves | `frontend/src/components/layout/pianoRoll/a11y/ParamA11yLayer.tsx` | `listbox` → `option` + one exact-value form |

The pure model builders (`buildTimelineA11yModel`, `buildMidiA11yModel`,
`buildParamA11yModel`) sort, window and describe nodes; the React layers only
render them and forward keyboard input to existing actions/events.

Rules:

- The layer is visually hidden until focused (`sr-only` + `focus:not-sr-only`),
  never `display:none` / `visibility:hidden` / `aria-hidden`.
- The timeline tree is `pointer-events: none`; the canvas stays the pointer surface.
  The exact-edit group becomes pointer-interactive while it has focus.
- The timeline gesture kernel ignores pointerdowns whose target is a semantic
  control or button (`data-hs-a11y`, `button`, ARIA widget). A UIA `Invoke` on an
  exact-edit button therefore cannot be mistaken for a canvas click.
- Large collections are windowed (`aria-setsize` / `aria-posinset` stay complete)
  around the active node instead of expanding every clip/note.
- Parameter curves are never exposed frame-by-frame (5 ms period). There is one
  option per parameter plus a value field for the exact value at the playhead,
  which writes through `withParamUndoGroup()` / `setParamFrames()`.
- Selection lives in Redux; keyboard activation dispatches the same
  `setClipSelection` / `selectClipRemote` / MIDI command actions as the pointer.
- Decorative canvases and icons carry `aria-hidden="true"`; named interactive
  controls keep their accessible name. `SlotText` hides its digit spans and
  exposes one complete text node.

## Exact editing for Computer Use

`frontend/src/components/layout/timeline/a11y/TimelineA11yInspector.tsx` mounts
a visually hidden, keyboard-focusable **Selected item editing** group next to the
timeline tree. It is a normal UIA surface with stable automationIds:
`hs-a11y-playhead-sec`, `hs-a11y-clip-start`, `hs-a11y-clip-length`,
`hs-a11y-track-name`, `hs-a11y-track-gain-db`, `hs-a11y-split-selection` and
`hs-a11y-delete-selection`. Fields use the same thunks/actions as canvas
gestures (no shadow state), giving a non-pixel path for seek, clip move and
right-edge trim, track rename/gain, split and delete. Semantic tree nodes keep
their 1×1 bounds and are not drag targets.

Track Mute/Solo/Compose buttons include the track name and `aria-pressed`. The
parameter exact-value field receives the panel's current range, so the pitch
curve's `hs-a11y-param-value` is enabled and localized even though pitch has no
processor descriptor. It reloads the value at the current playhead after
undo/redo/history jumps (`historyRevision`). The track gain field is entered in
dB and is derived from the linear track volume at the field boundary.

A single exact-value commit is serialized and idempotent: the value field stays
focusable while it loads (`readOnly` rather than `disabled`), and a focus echo
that repeats the same commit does not create a second undo step.

## Keyboard map

| Key | Timeline tree | MIDI listbox |
| --- | --- | --- |
| Tab | enters the tree once (roving tabindex) | enters the listbox once |
| ↑ / ↓ | previous / next node in tree order | previous / next note (time, pitch) |
| ← / → | previous / next clip on the same track | previous / next note |
| Home / End | first / last node | first / last note |
| Enter | select the focused item (clip: only this one) | open note properties |
| Space | toggle multi-selection | toggle note selection |
| Shift+Space | range selection | range selection |
| F2 | inline rename (clip: `hifi:beginClipInlineEdit`; track: `hifi:beginTrackInlineEdit`) | note properties |
| Delete / Backspace | delete through `hifi:timelineEditOp` | delete note |
| Ctrl/⌘+C, X, V | same clipboard as the menus | same clipboard as the menus |
| Shift+F10 / Menu | same context menu as right-click (`hifi:openClipContextMenu`) | same MIDI context menu |

Arrow keys move focus only; they never change the selection. The timeline
reveals the focused clip through `hifi:revealTimelineSec`.

## Names, landmarks, live region

- The app shell has `header` / `nav` / `main` / `footer` landmarks and one `h1`.
  The document title is `HiFiShifter — {projectName}` and is mirrored into the
  native window / plugin window title.
- One `A11yAnnouncer` (`frontend/src/a11y/announcer.tsx`) owns the only polite
  and assertive live regions. Save, undo/redo, Agent edits and errors call
  `announce()` / `announceError()` from `frontend/src/a11y/announcerStore.ts`;
  playhead time is not a live region.
- Toolbar toggles are in the Tab order again (`role=toolbar`, no `tabIndex={-1}`),
  BPM/time-signature fields only commit when the normalized value actually
  changed (`numericCommitChanged`), so Tab traversal creates no history entry.
- The Windows plugin editor window is created with the stable title
  `HiFiShifter ARA` and updated with `SetWindowTextW` when the page is ready.

## Checks

```powershell
npm --prefix frontend run typecheck
npm --prefix frontend run test -- src/ui/accessibilityGates.test.ts `
  src/components/layout/timeline/a11y src/components/layout/midiEditor/a11y `
  src/components/layout/pianoRoll/a11y src/components/layout/toolbar/commitGuards.test.ts
npm --prefix frontend run test -- src/i18n/catalogIntegrity.test.ts
```

`src/ui/accessibilityGates.test.ts` is a static gate: every `<canvas>` must be
`aria-hidden` or a named semantic control, the toolbar must keep its toggles in
the Tab order, the three a11y layers must stay mounted, and empty `aria-label`
literals are rejected.

Browser AXTree gate (needs a Vite dev server at `http://127.0.0.1:5199`):

```powershell
npm --prefix frontend run dev -- --host 127.0.0.1 --port 5199 --strictPort
npm --prefix frontend run verify:accessibility-ax
```

It reads Chromium's own accessibility tree through CDP and asserts the timeline
tree/clip names, toolbar/main/navigation landmarks, unnamed focusable count = 0,
no unnamed canvas nodes, the document title, and the MIDI/parameter listboxes.

On Windows, `scripts/checks/uia-smoke.ps1` (see its help text) inspects a running
app with UI Automation and writes a JSON report: Document present, timeline tree
contains clip nodes, unnamed focusable count (allow-list aware), and window name
is not stuck on `initializing`. It is opt-in because it needs a running GUI:

```powershell
pwsh scripts/checks/uia-smoke.ps1 -ProcessId <pid> -Output uia-report.json
```

The script polls for up to 30 seconds for the timeline semantic Tree (a debug
build's Vite page hydrates after the window appears) and reports WebView2's own
`EmbeddedBrowserTabRootView` separately as an allow-listed internal instead of
counting it as an unnamed product control.

See [`docs/accessibility-manual-test.md`](accessibility-manual-test.md) for the
manual screen-reader acceptance script (NVDA / VoiceOver / Orca).

## Known limits

- Only Windows 11 + WebView2 has been measured with UI Automation. macOS
  (WKWebView / Accessibility Inspector) and Linux (WebKitGTK / AT-SPI) have not
  been verified; do not extrapolate from Windows results.
- In a DAW plug-in, Tab can still leave the editor for the host FX window because
  focus belongs to the host; the semantic layer cannot trap it.
- A real screen-reader pass (NVDA) is still required before calling accessibility
  complete; the automated gates cover structure and keyboard routing only.
