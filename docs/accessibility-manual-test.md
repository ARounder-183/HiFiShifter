# Accessibility manual acceptance (screen reader)

Run this script on each platform before declaring accessibility complete.
Record the date, build, host and result below; leave the row empty until it was
actually performed.

## Matrix

| Platform | Reader | Host | Build | Date | Result | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| Windows 11 | NVDA | Standalone App |  |  | not run |  |
| Windows 11 | NVDA | REAPER VST3/ARA |  |  | not run |  |
| macOS | VoiceOver | Standalone App |  |  | not run |  |
| Linux | Orca | Standalone App |  |  | not run |  |

## Scenario (about 10 minutes)

1. Open a project with at least two tracks and three clips.
2. Use headings/landmarks to reach the timeline tree. Confirm the tree name and
   that the selected clip is announced with start/end/length.
3. Arrow through the tree: focus moves but selection does not change. Press
   Enter to select, Space to toggle, Shift+Space for a range.
4. Press F2 on a clip and rename it; confirm the new name is announced on return.
5. Press Shift+F10 (or the Menu key): the same context menu as right-click opens
   at the clip; run one command.
6. Press Delete, then undo from the keyboard. Confirm the undo announcement.
7. Open the MIDI editor. Arrow through notes, hear pitch/start/length/velocity,
   open note properties with Enter, change velocity, and confirm the read-back.
8. In the parameter editor choose a parameter option, edit the value field at the
   playhead, confirm the read-back and undo group.
9. Trigger an Agent edit over MCP and confirm it is announced once, without focus
   jumping and without scroll reset.
10. Tab out of the plug-in window and back; note whether focus returns to a named
    control (host-owned tab order may leave the editor).
11. Check the window title in the screen reader: it must not contain
    `initializing`.

## Pass criteria

- Every step can be completed without reading pixels.
- The focus node survives selection/playback/Agent updates.
- Only one live region speaks; playhead time never floods it.
- Unnamed focusable controls: 0 (allow-list exceptions are listed).

## Failures found

| Step | Expected | Actual | Severity |
| --- | --- | --- | --- |
