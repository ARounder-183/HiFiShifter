# Computer Use and accessibility

When you must operate the HiFiShifter UI (for example there is no MCP tool for the action, or you must confirm visible UI state), use the semantic accessibility tree instead of guessing screenshot coordinates.

## Before you click

1. Prefer the MCP tools: `hfs_editor_view` selects tracks/clips/parameters and focuses time ranges; `hfs_transport` plays, stops and seeks. Use UI automation only for actions with no MCP equivalent.
2. Read the accessibility tree, locate a control by its accessible name, perform the action, then read the state again. Do not click by pixel position: the window may be scaled, scrolled or behind another window.
3. One action per read. Names include the track, time range and selection state, so the same row can be verified after it changes.

## Semantic surfaces

- Timeline: a `tree` whose `treeitem` nodes are tracks, clips and takes. Each name carries the track, time range and selection state. Large projects are windowed with `aria-setsize` / `aria-posinset`.
- MIDI notes: a `listbox` with one `option` per note (time and pitch).
- Parameter curves: a `listbox` with one `option` per parameter, plus an exact-value field at the playhead. The list never expands every 5 ms frame; edit the value field for an exact number.
- Canvas elements are visual only and are `aria-hidden`. The semantic layer above the canvas is the accessible interface.

## Keyboard model

| Key | Timeline tree | MIDI listbox |
| --- | --- | --- |
| Tab | enters the tree once (roving tabindex) | enters the listbox once |
| Arrow keys | move focus without changing the selection | move focus without changing the selection |
| Enter | select the focused item | open note properties |
| Space | toggle multi-selection | toggle note selection |
| Shift+Space | extend the range | extend the range |
| Home / End | first / last item | first / last note |
| F2 | inline rename | note properties |
| Delete | delete the focused item | delete the note |
| Ctrl/⌘+C, X, V | the same clipboard as the menus | the same clipboard as the menus |
| Shift+F10 / Menu key | the same context menu as right-click | the same MIDI context menu |

Arrow keys move focus only; they never change the selection. Selection stays in the same state the pointer uses.

## Announcements

Save, undo, redo and Agent edits are announced through one live region. Playhead time is readable on demand and is not announced continuously. Errors use an assertive announcement.

## Limits

- Only Windows 11 + WebView2 has been measured with UI Automation. macOS (WKWebView) and Linux (WebKitGTK) have not been verified; do not claim they work.
- In a DAW plug-in, Tab can still leave the editor for the host FX window because focus belongs to the host; the semantic layer cannot trap it.
- Prefer `hfs_editor_view` / `hfs_transport` over pixel clicks; a screenshot is never proof of state.

## Suggested loop

Read the tree → find the control by its accessible name → perform one action → re-read the state → verify the visible result. If the expected node is missing, report what you saw instead of guessing.
