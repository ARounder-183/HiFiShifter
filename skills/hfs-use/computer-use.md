# Computer Use and accessibility

When you must operate the HiFiShifter UI (for example there is no MCP tool for the action, or you must confirm visible UI state), use the semantic accessibility tree instead of guessing screenshot coordinates.

## Before you click

1. Prefer the MCP tools: `hfs_editor_view` selects tracks/clips/parameters and focuses time ranges; `hfs_transport` plays, stops and seeks. Use UI automation only for actions with no MCP equivalent.
2. Read the accessibility tree, locate a control by its accessible name or automationId, perform the action, then read the state again. Do not click by pixel position: the window may be scaled, scrolled or behind another window.
3. One action per read. Names include the track, time range and selection state, so the same row can be verified after it changes.
4. Use UIA patterns first: `SelectionItem.Select` for tree items, `Invoke.Invoke` for buttons, `Toggle.Toggle` for toggles, and the value pattern for inputs. If your computer-use provider offers both window-message input and OS-level/system input, prefer window-message input; system input can block while the desktop is busy. Do not retry a timed-out system-input click.

## Semantic surfaces

- Timeline: a `tree` whose `treeitem` nodes are tracks, clips and takes. Each name carries the track, time range and selection state. Large projects are windowed with `aria-setsize` / `aria-posinset`.
- MIDI notes: a `listbox` with one `option` per note (time and pitch).
- Parameter curves: a `listbox` with one `option` per parameter, plus an exact-value field at the playhead. The list never expands every 5 ms frame; edit the value field for an exact number.
- Canvas elements are visual only and are `aria-hidden`. The semantic layer above the canvas is the accessible interface.
- Semantic nodes are a screen-reader projection and can have 1×1 bounds by design. Never drag a treeitem by its reported bounds; use the exact-edit fields below.

## Exact editing without drag

The hidden **Selected item editing** group mirrors the current selection with ordinary inputs. Locate fields by automationId; visible labels are localized.

| automationId | Use |
| --- | --- |
| `hs-a11y-playhead-sec` | Set the playhead in seconds. Press Enter or leave the field to apply. |
| `hs-a11y-clip-start` | Move the selected clip to an exact start time (seconds). |
| `hs-a11y-clip-length` | Trim the selected clip to an exact length (seconds). |
| `hs-a11y-track-name` | Rename the selected track. |
| `hs-a11y-track-gain-db` | Set the selected track gain in dB. |
| `hs-a11y-split-selection` | Split the selected clip(s) at the current playhead. |
| `hs-a11y-delete-selection` | Delete the selected clip(s). |

Typical clip edit: select the clip in the timeline tree, set `hs-a11y-playhead-sec`, set `hs-a11y-clip-start` / `hs-a11y-clip-length` if needed, then invoke `hs-a11y-split-selection`. For a selected track, `hs-a11y-track-name` and `hs-a11y-track-gain-db` replace double-click and drag gestures. Track Mute/Solo/Compose buttons now carry the track name and an explicit pressed state.

The group is `sr-only` until a field receives focus, but its controls remain real UIA buttons and inputs: invoke them by automationId (`Invoke.Invoke`, `Value.SetValue`) rather than clicking at the reported bounds.

## Keyboard model

| Key | Timeline tree | MIDI listbox |
| --- | --- | --- |
| Tab | enters the tree once (roving tabindex) | enters the listbox once |
| Arrow keys | move focus without changing the selection | move focus without changing the selection |
| Enter | select the focused item | open note properties |
| Space | toggle multi-selection | toggle note selection |
| Shift+Space | extend the range | extend the range |
| Home / End | first / last item | first / last note |
| F2 | inline rename (clip or track) | note properties |
| Delete | delete the focused item | delete the note |
| Ctrl/⌘+C, X, V | the same clipboard as the menus | the same clipboard as the menus |
| Shift+F10 / Menu key | the same context menu as right-click | the same MIDI context menu |

Arrow keys move focus only; they never change the selection. Selection stays in the same state the pointer uses.

## Announcements

Save, undo, redo and Agent edits are announced through one live region. Playhead time is readable on demand and is not announced continuously. Errors use an assertive announcement.

## Expected state semantics

- **Lock Param Lines** and **Snap** are persistent view/editing preferences, not document edits. They are intentionally not in the undo stack; set them back explicitly if your task requires the original state. Lock Param Lines only controls whether curves move with clips; it does not block editing a value.
- Undo restores the edited document state but does not clear the dirty marker (`*` in the title) or the redo stack. After undoing to a baseline, verify the data rather than treating `*` as proof of an unsaved edit.
- To edit a parameter exactly, move the playhead with `hs-a11y-playhead-sec`, focus the parameter value field (`hs-a11y-param-value`), enter the number, and press Enter. This works for pitch without unlocking anything. After undo or redo the field reloads the value at the current playhead automatically. One committed value is one undo step; a repeated blur from focus movement is coalesced.

## Limits

- Only Windows 11 + WebView2 has been measured with UI Automation. macOS (WKWebView) and Linux (WebKitGTK) have not been verified; do not claim they work.
- In a DAW plug-in, Tab can still leave the editor for the host FX window because focus belongs to the host; the semantic layer cannot trap it.
- Prefer `hfs_editor_view` / `hfs_transport` over pixel clicks; a screenshot is never proof of state.

## Suggested loop

Read the tree → select the target with `SelectionItem.Select` or the keyboard → use the exact-edit fields or the focused item's keyboard action → re-read the state → verify the visible result. If the expected node is missing, report what you saw instead of guessing.
