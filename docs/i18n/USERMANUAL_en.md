# HiFiShifter User Manual

[简体中文](USERMANUAL.md) | [繁體中文](USERMANUAL_zh-TW.md) | [English](USERMANUAL_en.md) | [日本語](USERMANUAL_ja.md) | [한국어](USERMANUAL_ko.md)

HiFiShifter is a graphical vocal editing and synthesis tool. It supports multi-track audio clip processing and uses various vocoders to achieve pitch correction and parameter adjustment for human voice, integrating splicing and tuning for human VOCALOID production.

This manual mainly covers the use of the standalone App. HiFiShifter can also be used as VST3 and CLAP plug-ins in a DAW, and provides the headless command-line tool `hifs`; see the final chapters of this manual for details.

## 1. Installation

Download the HiFiShifter installer corresponding to your operating system and architecture. By OS, there are `Windows`, `macOS`, and `Linux`. By architecture, there are `x86_64` and `arm64`.

- The Windows version comes in two editions: the NSIS installer (`installer`) and the portable archive (`portable`). For general users, simply choose the installer edition and install it.
  If you are a Windows user and do not know the difference between `x86_64` and `arm64`, choose the `x86_64` version. Only if you clearly understand what `arm64` is and actually own a Windows ARM device should you download the `arm64` version.
  The installer optionally installs the standalone App, the shared model library, shortcuts, project file association, the VST3 plug-in, the CLAP plug-in, and the Headless CLI (`hifs`). Close HiFiShifter and any DAW with the plug-ins loaded before installing.

- The macOS version provides a universal `pkg` installer, whose wizard installs the standalone App, the shared model library, the VST3 and CLAP plug-ins, and the optional `hifs` command. The model library is a required component; there is no separate model download inside the App. After installing, you can use `Uninstall HiFiShifter.app` in `/Applications` to uninstall in one step; it removes the App, plug-ins, model library and caches, while leaving your project files, audio files and settings untouched.
  Because it is not signed, installation requires a somewhat involved step to allow it. If you get a "file is damaged" prompt after installation, follow these steps:

1.  Enter `xattr -cr /Applications/HiFiShifter.app` in Terminal.
2.  Allow it to run via System Settings: `System Settings` -> `Privacy & Security` -> click `Open Anyway`.

- The Linux version provides native `deb` and `rpm` packages, as well as a portable AppImage and a user-directory install script. Debian / Ubuntu use `.deb`, Fedora / RHEL use `.rpm`. The native packages are split by purpose into the main application, the shared model library, the VST3 plug-in, the CLAP plug-in and `hifs`, and can all be installed at once with your package manager. If there is no package for your distribution, extract `-portable.tar.xz` and run `./install-user.sh`, or use the AppImage included in the package. The AppImage needs the `Allow launching as a program` option enabled in the file's `Properties -> Permissions` before it can run directly. Native packages declare their dependencies; the AppImage and portable packages require WebKitGTK 4.1 from the system.

All forms share the same model weights, stored only once. The NSF-HiFiGAN vocoder weights are licensed under CC BY-NC-SA 4.0 and are for non-commercial use only.

**About GPU Acceleration**: HiFiShifter provides multiple GPU acceleration options across platforms:

- **Windows (x86_64, arm64)**: DirectML (DirectX 12), supporting NVIDIA, AMD and Intel Arc GPUs
- **macOS (Apple Silicon)**: CoreML and WebGPU, with CoreML leveraging the Apple Neural Engine
- **macOS (Intel)**: CPU inference only
- **Linux (x86_64)**: WebGPU (Vulkan backend)
- **Linux (arm64)**: CPU inference only

In the `Options → Inference Device` menu you can select `Auto`, `CPU`, or `GPU`. When the inference device may use a GPU, the menu also lists `GPU Device`, where you can choose auto-select or specify a particular graphics card. `Options → Run Benchmark` tests each available device with about 12 seconds of audio, showing median latency and real-time factor, and marks the recommended device.

**About WebView**: HiFiShifter is built with the Rust + Tauri framework and requires a system WebView component to display its interface.

- **Windows**: Requires Edge WebView2. Windows 10 (version 1803 and later) and Windows 11 have it preinstalled, so no extra action is needed. If you are using an earlier Windows version or the component is not preinstalled, the installer will prompt you to download and install it. You can also refer to the [Tauri official documentation](https://tauri.app/start/prerequisites/#webview2) for details. General users need not worry; just run the installer.
- **macOS**: WebKit is provided by the system; no additional installation is required.
- **Linux**: Requires WebKitGTK 4.1. Mainstream distributions usually include it. If a component is reported missing, install it with your package manager (Arch: `webkit2gtk-4.1`, Ubuntu / Debian: `libwebkit2gtk-4.1-0`, Fedora: `webkit2gtk4.1`). Refer to your distribution's documentation for details.

The timeline and Parameter Editor are drawn with WebGL2. If WebGL2 is reported unavailable, check your hardware acceleration and software rasterization settings and GPU driver, or close other windows using graphics resources and restart the app.

Click the language button on the right side of the menu bar to switch between the five interface languages: English, 简体中文, 繁體中文, 日本語, 한국어. Menus, dialogs and prompts all follow the selected language.

## 2. Menu

The menu bar consists of six menus from left to right — `File`, `Edit`, `Track`, `View`, `Options`, `Help` — plus a language button at the far right.

### 1. File

The `File` menu lets you create, open and save HiFiShifter project files (`New Project`, `Open Project`, `Recent`, `Save`, `Save As`), as well as import media files, import MIDI, import a tempo map from MIDI, import external projects, export audio, configure auto backup, record, and more.

HiFiShifter project files have the extensions `.hshp` or `.hsp`. In addition, `Save As Other Format` supports saving the project as a plain-text `json` file, or packaging the current project together with all media files it uses into an archive `.zip`.

- `Recapture Missing Media`: When media files referenced by the project are moved, lost or changed in content, you can choose one by one to reload the original path, replace the file, or ignore it.
- `Import Media File`: Supports common audio formats (`wav`, `mp3`, `flac`, `ogg`, `m4a`, `aac`, etc.) and common video containers (`mp4`, `mov`, `mkv`, `webm`, `avi`, `wmv`, `ts`, `mpg`, etc.). When multiple media files are selected at once, an import-mode dialog appears where you can choose `Add Across Time` (laid out one after another along the timeline), `Add Across Tracks` (stacked vertically across multiple tracks), or `Add as Takes` (merged as multiple Takes of a single audio clip). If a media file contains multiple audio streams, you can also choose which stream to import.
- `Import Tempo Map from MIDI`: Select tempo, time signature and key signature events from a MIDI file and write them into the project tempo map.
- `Import External Projects`: Includes `Import HiFiShifter Project`, `Import Reaper Project` (`.rpp`) and `Import VocalShifter Project` (`.vshp` or `.vsp`). When importing a HiFiShifter project you can choose `Keep original timeline position` or `Place at playhead`, and import the tempo map as well if the current project has none yet.

The auto backup feature lets you set up automatic backups for project files, with two modes: `Backup on Save` and `Timed Backup`.

- `Backup on Save`: Each time you overwrite-save the project file, the old project file is automatically renamed to a backup file with a `-bak` suffix appended (for example `.hshp-bak` or `.hsp-bak`). Enabled by default.
- `Timed Backup`: Automatically creates backup project files at the interval and path template you set while you edit the project. Disabled by default. The path template supports `<ProjectFolder>`, `<ProjectName>` and time format strings such as `%Y-%m-%d-%H-%M-%S`. If you want a literal `%` character in the path, escape it as `%%`.

### 2. Edit

The `Edit` menu provides standard editing operations such as undo, redo, cut, copy, paste, select all and deselect, as well as `Paste as New Tracks`, `Add Clip Ranges to Param Selection` and `Remove Clip Ranges from Param Selection`.

Copy, cut and paste automatically act on the timeline audio clips, Parameter Editor parameter curves, or MIDI Editor notes according to the current focus. `Paste as New Tracks` pastes track data from the clipboard as a new track group.

- `Paste VocalShifter Clipboard`: Shown in the Windows standalone App. After copying parameter curves, audio clips or tracks in VocalShifter or VocalShifter LE, you can use this to quickly import VocalShifter clipboard data into HiFiShifter. When only parameter curves can be pasted, this item is displayed as `Paste VocalShifter Parameter Curves`.
- Parameter curve data: After selecting a parameter curve segment with the `Select` tool in the Parameter Editor in HiFiShifter, you can import VocalShifter clipboard parameter curve data into that segment.
- Audio clip data: Imported as note blocks in HiFiShifter, while preserving various parameter curve data.
- Track data: Imported as tracks in HiFiShifter along with the audio clips in them. Note that HiFiShifter currently cannot distinguish whether your last copied content was an audio clip or a track. If you intend to import a track, make sure no audio clip is selected in the VocalShifter project before performing the copy-track operation in VocalShifter; otherwise only the selected audio clips will be imported.

Items, tracks or MIDI notes copied from Reaper can be pasted into the corresponding editor.

- Item data: Imported as note blocks in HiFiShifter, while preserving tuning data from Reaper (both overall tuning and pitch envelopes).
- Track data: Imported as tracks and audio clips in HiFiShifter along with the items in them. Track groups can be preserved.
- MIDI note data: After exporting note data from another DAW (Reaper, FL Studio, etc.) to the clipboard as MIDI note data, use the `Select` tool in the Parameter Editor in HiFiShifter to select a pitch curve segment, then press `Ctrl + V` to import the clipboard MIDI note data into that pitch curve segment.

### 3. Track

The `Track` menu provides `Add Track`, `Clone Selected Track` and `Remove Selected Track`. In plug-in form it provides `Add Host Track`.

### 4. View

The `View` menu lets you adjust the interface layout, show or hide work panels, and configure time display and appearance.

- `Layout`: Includes saving, deleting, importing and exporting layout presets, `New empty panel`, `Dissolve panel`, `Reset layout`, `Layout settings`, and the `Panels in separate windows` list. Panels can be dragged to dock, floated, or detached into separate system windows.
- `Window`: Lists the work panels that can be shown or hidden, including `Timeline`, `Parameter Editor`, `MIDI Editor`, `File Browser`, `Notebook`, `Operation History`.
- `Command palette`: Opens the application-level command entry point; it can be opened in any editor with `Ctrl + K`. Type to search commands, with Chinese, pinyin, romaji, Korean choseong and fuzzy matching. By default it lists recently used and currently available commands in the current context, and you can switch to `All editors`. Greyed-out commands are still listed with an explanation of why they are currently unavailable.
- `Tempo Map`: Shows or hides the project tempo map. The tempo map is used to edit change points for tempo, time signature and scale.
- `Show all takes`: Displays all Takes in a clip as multiple Take rows on the timeline.
- `Clipboard Preview`: Previews clipboard parameter curves inside the Parameter Editor selection for easier paste positioning.
- `Popup Param Values`: Shows parameter values when the pointer approaches a parameter curve or while drawing.
- `Clip Pitch Curves`: Overlays clip pitch curves on the timeline.
- `Time Display`: Sets the primary and secondary time units and opens `Timeline Display Settings`.
- `Theme`: Choose Auto, Dark or Light. `Appearance Settings` adjusts the accent color, corner radius style, font and individual interface colors, and can also import and export theme files.
- `Voicebank calibration`: Opens the voicebank and calibration interface.
- `Open Host Workspace`: In the standalone App, opens a host workspace exported by the plug-in, where you can re-import, submit edits or disconnect.
- `Capture from Host`: In plug-in form, opens the capture settings.
- `Refresh` and `Clear Waveform Cache`: Clear generated waveform caches, which are regenerated the next time they are needed.

### 5. Options

The `Options` menu lets you modify various HiFiShifter options.

- `Project Stretch Override`: Lets you modify the current project's time-stretching algorithm and HiFiGAN Mel Stretch switch. Algorithms available: `Linear Interpolation`, `Signalsmith`, `SoundTouch`.
- `New project default`: Lets you modify the stretching algorithm and HiFiGAN Mel Stretch switch used for new projects.
- `Inference Device`: Lets you set the inference device used for rendering. Currently `Auto`, `CPU` and `GPU`; you can specify a `GPU Device` and run a benchmark to check the performance of each inference device.
- `Background Pre-render`: When enabled, every time you open a project or finish editing parameters, the edited parameters are automatically pre-rendered in the background, and you can play the already-rendered portions even while rendering is still in progress. When disabled, rendering only begins when you start playback, and you must wait for rendering to complete before the timeline plays normally. Enabled by default; available in the standalone App only.
- `Sync Edits Across Takes`: Edits to a clip are applied to all Takes of the same clip.
- `Automatically reload modified media files`: Automatically reloads media files when changes on disk are detected.
- `Enable loop for new clips`: Enables source looping by default for newly created clips.
- `Snap/Grid Settings`: Sets grid lines, grid spacing, Swing grid, the master snap switch and distance, snap targets, clip edge and content-start snapping, cross-track snapping, razor-edit snapping, etc.
- `Split Transition Settings`: Sets whether fades or extended overlaps are automatically added after splitting, as well as transition length, fade curve and overlap crossfade mode.
- `Search and matching`: Sets off, smart or fuzzy matching, plus pinyin, romaji and Korean choseong transliteration matching and match-reason display. Applies to the file browser, quick search, keybindings and the font list.
- `Render Cache Manager`: In the standalone App, manages the disk cache of synthesized clips; you can view usage and hit statistics, set limits and cleanup policies, or clear all entries, the current project, expired entries or entries at other sample rates.
- `Vibrato Preset Manager`: Manages built-in and custom vibrato presets; you can audition them, import/export preset files or extract presets from a selection.
- `Import Channel Handling`: Sets whether fake stereo material with identical left and right channel content is automatically folded to mono on import; choose smart conversion, convert all or off, and adjust the sampling window and tolerance.
- `Pointer & Pen Input`: Sets drag behavior for trackpads, drawing tablets and touchscreens, including pen pressure controlling drag speed, pen tilt controlling waveform skew, pinch zoom, touch precision ramp and contact readings.
- `Keyboard Shortcuts`: Lets you configure HiFiShifter's keybinding map. Several presets are available.
- `Agent MCP`: Configures permissions for local Agents to connect and modify the project, plus the access token and port.

### 6. Help

The `Help` menu provides log verbosity (None, Low, Medium, High), `Open Log Folder`, `Export Diagnostics` and `About HiFiShifter`. No log file is written when log verbosity is set to None. Exporting diagnostics includes build identity, runtime information and logs, plus an inference-device benchmark, and may take 20 to 60 seconds.

## 3. Track View

The general operation logic and shortcuts can be referenced from DAWs such as Reaper, VocalShifter and VEGAS Pro. You can customize your shortcut preferences via `Options -> Keyboard Shortcuts`. The following descriptions are based on default shortcuts.

The track view is one of HiFiShifter's core features, allowing you to crop and splice audio clips. Its operation logic is largely based on Reaper.

For view navigation, drag the middle mouse button (hold the scroll wheel) to pan. Horizontal/vertical zoom or scrolling can be done by holding modifiers such as `Ctrl`, `Alt`, `Shift` while scrolling the mouse wheel. These modifiers can be adjusted in the shortcut settings. Right-click-drag a marquee area to select multiple audio clips.

Common shortcuts:

- `Space`: Play / Pause (does not return to the play start point)
- `Enter`: Play / Stop (returns to the play start point)
- `K`: Toggle the metronome
- `F`: Toggle auto-scroll (switches between `Continuous` and `Page`)
- `S`: Split
- `G`: Group
- `U`: Ungroup
- `Ctrl + C`: Copy
- `Ctrl + X`: Cut
- `Ctrl + V`: Paste
- `Ctrl + Z`: Undo
- `Ctrl + Y`: Redo
- `Ctrl + A`: Select All
- `Ctrl + R`: Deselect
- `Delete`: Delete audio clip
- `Ctrl + K`: Open command palette
- `F6` / `Shift + F6`: Switch focus to the next / previous panel
- `-` / `=`: Shift parameter curves of selected audio clips down / up
- Modifier `Alt`: Hold while dragging the start/end of a clip to stretch it, drag the middle of a clip to adjust its internal offset, or drag the clip waveform vertically to adjust the pitch offset
- Modifier `Ctrl`: Hold while dragging a clip to copy it
- Modifier `Shift`: Hold to temporarily toggle snapping to the grid

The left side of the track view is the track header area, where you can add or delete tracks and adjust track parameters. The track header shows the track color, name, algorithm dropdown (shown when Compose is enabled on the root track), track gain, level meter, and the three buttons `C`, `M`, `S`. `C` is the Compose switch; only when it is enabled will pitch be analyzed and editable parameter curves generated. `M` mutes the track, and `S` solos the track. Double-click the track name to rename it, click the color dot to change the track color, and right-click the track to clone or delete it.

Like Reaper, HiFiShifter has the concept of track groups. In the track header area, drag one track header onto another to create a track group. Track groups share one set of parameter panels. In practice, it is recommended to organize by "one track group per voice part", with the lead vocal on the root track and harmonies on child tracks.

The small circle at the top-left of a clip is a volume knob; drag to adjust, double-click to restore the default. `M` mutes that individual clip, and `F` opens that clip's formant editing menu, where you can set the formant source, target, strength and bypass audition. Clips in the same group also have a chain button to temporarily disable or enable linked group editing. The left and right ends of a clip adjust the fade-in/fade-out envelope lengths; right-click a fade envelope line to cycle the fade shape, and hold `Alt` while dragging to adjust the curvature.

Right-click a clip to open the context menu, which includes `Reverse`, `Loop`, `Normalize`, `Silence Detection`, `Edit Playback Rate`, `Convert to Pitch Reference Clip`, `Update Pitch Reference`, `Export as MIDI`, `Quick Export`, `Fade In / Fade Out Envelope Type`, as well as Take, pitch reference and channel mode operations.

`Export as MIDI` opens the Export Pitch as MIDI window. First choose `Smart segmentation (recommended)` (segments with audio use GAME to determine note boundaries, while the rest use classic curve segmentation) or `Classic curve segmentation` (does not read audio), then optionally enable `Export slides as pitch bend` (off by default; no pitch bend is written when off) and `Move export region to MIDI start` (off by default; when on, the exported range starts at tick 0 of the MIDI, and tempo, time signature and scale changes inside the range are recalculated from the region start and written to the conductor track). Confirm the output file and click `Export` to start writing; progress is shown and the operation can be canceled. The window stays open after export so you can change options and export again, or use `Open folder` to locate the file. The segmentation mode, both switches and the output path remember the last selection. `Export MIDI` on a MIDI Take exports the original MIDI content directly without going through this window.

Take operations include switching the active Take, adding a Take from a media file, duplicating a Take, renaming a Take, deleting a Take, exploding Takes into individual clips, replacing the source or MIDI, splitting MIDI by track, etc. For MIDI Takes, the menu also offers `Use as pitch reference`, `Pitch reference settings`, `Take from MIDI clip` and MIDI monitoring. Channel modes support stereo, swap L/R, mono mix, left only, right only, and scanning for fake stereo and converting.

If you select multiple clips on the same track, the right-click context menu lets you `Glue` them into a single audio clip. `Silence Detection` supports RMS, peak or note-block detection, and can remove and close gaps, remove only, or split only.

Select multiple clips and choose `Group` in the right-click context menu (or press `G`) to group them. Similar to Reaper or VEGAS Pro, clips in the same group are edited in linkage when certain editing operations are performed. Click the chain button at the top-left of a clip to temporarily disable or enable the group's linked editing. Select grouped clips and choose `Ungroup` in the right-click context menu (or press `U`) to remove them from the group.

Some function buttons in the track view:

- `BPM`, `Time Sig.`, `Grid`, `Base Scale`: Adjust the project's overall tempo, time signature, grid spacing and base scale. If a tempo map exists, BPM reflects the nearest preceding tempo map point first. The base scale can be customized and is mainly related to `Pitch Snap` and other pitch adjustment features.
- `Stop` and `Play / Pause` buttons: Control whether playback is running.
- `Metronome`: Toggles the metronome; the right-click menu sets volume, subdivision (follow grid, beats only, downbeats only), sound (click, woodblock, beep) and accent downbeats.
- `Recording`: Records on the currently selected track. Right-click to set the recording source (input device, system sound loopback, application audio) and input device, or open detailed recording settings. Shortcut `Ctrl + R` starts or stops recording.
- `Undo` and `Redo`: Undo and redo operations on the current project. Next to them is the `Operation History` entry, which lists the last 100 operations, jumps to any historical state, and can save operation history with the project to a `-UNDO` file.
- `File Browser`: Opens HiFiShifter's File Browser window.
- `Notebook`: Opens HiFiShifter's Notebook window for recording and displaying Markdown-formatted text.
- `Auto Crossfade`: Like the similar feature in Reaper / VEGAS Pro; when enabled, moving clips automatically adjusts the fade-in/fade-out envelopes at overlapping positions.
- `Split Transition`: Controls whether a transition is automatically generated according to the split transition settings after splitting a clip. Right-click it to open detailed split transition settings.
- `Snap`: When enabled, all clip adjustments attempt to snap. Hold `Shift` to temporarily toggle snapping. Right-click it to open detailed snap and grid settings.
- `Ripple Editing (Auto Follow)`: When enabled, you can switch between `Per Track` and `All Tracks`, and subsequent content follows automatically when clips are moved or deleted.
- `Zoom at Playhead`: Scrolling the mouse wheel zooms the view horizontally. When disabled, the zoom center is the current mouse pointer position. When enabled, horizontal zoom follows Reaper / VEGAS Pro logic and is always anchored at the playhead position.
- `Auto Scroll`: When enabled, the view scrolls horizontally during playback to follow the playhead.
- `Allow Param Editor to Move Playhead`: When disabled, some clicks in the Parameter Editor's editing panel do not move the playhead; only clicking the track view or the Parameter Editor's timecode area can move it. Enabled by default.
- `Allow Timeline Clicks to Switch Track`: When enabled, clicking a clip or empty area in the timeline automatically switches the current track, and the Parameter Editor follows the corresponding track. Enabled by default.
- `Ignore Grouping`: When enabled, linked group editing is globally ignored when editing all grouped clips.

## 4. File Browser

The File Browser lets you open a specific folder, search and sort audio files in it by criteria, and drag them into HiFiShifter's track view. Search supports regular expressions as well as pinyin, romaji and Korean choseong matching. Clicking an audio file automatically plays an audition. Hold `Ctrl` and `Shift` to select multiple files. Left-drag files to add one or more audio files across time to the timeline in bulk. Right-drag files to bring up the `Add Across Time` / `Add Across Tracks` / `Add as Takes` menu. `Add Across Tracks` lets you add multiple clips vertically across multiple tracks on the timeline. You can also drag in a folder and choose in the dialog whether to include subfolders, the arrangement, and whether to create a track group for each folder.

When the track area has focus, press `Ctrl + F` to open the quick search window. This is a simplified version of the File Browser that lets you quickly search and audition audio files in a folder and finally add them to the timeline. After placing them you can choose auto-normalize and continue searching after placement.

## 5. Parameter Editor

The Parameter Editor is one of HiFiShifter's core features, allowing you to edit the various parameters of the currently selected track. Parameter curves are stored on the root track of the track group, and child tracks inherit the root track's parameters.

To enable parameter editing for a track, first press that track's Compose button `C` and wait for audio analysis to finish; you can then start editing parameters. HiFiShifter uses offline rendering, so after each parameter edit you must wait for re-rendering to finish before auditioning.

### 1. Algorithms and Parameters

The current version of HiFiShifter supports the following 4 pitch-correction algorithms and parameters:

- `nsf-hifigan` (default algorithm):
- `Pitch`: Adjusts the pitch of the voice.
- `Formant Shift`: Adjusts the formant shift of the voice.
- `Breath Gain`: After enabling `Harmonic Separation`, adjusts the breath gain of the voice. This parameter is based on the VR-hnsep model.
- `Tension`: After enabling `Harmonic Separation`, adjusts the tension of the voice. This parameter is based on the VR-hnsep model.
- `Growl`: After enabling `Harmonic Separation`, adjusts the growl of the voice. This parameter is based on the VR-hnsep model.
- `world`: An open-source, high-quality speech analysis and synthesis algorithm.
- `Pitch`: Adjusts the pitch of the voice.
- `vslib`: The official voice analysis and synthesis library from VocalShifter. The VsLib algorithm is available only in the Windows x86_64 build.
- `Pitch`: Adjusts the pitch of the voice.
- `Formant Shift`: Adjusts the formant shift of the voice.
- `Breathiness`: Adjusts the breathiness of the voice.
- `Synth Mode`: Adjusts the synthesis mode algorithm of the voice; some of the above parameters may have no effect in certain algorithms. Includes `Mono` (VocalShifter's M algorithm, a monophonic instrument algorithm), `Mono (Formant)` and `Chorus`.
- `None`: Disables vocoder synthesis.

In addition, there are common parameters `Volume`, `Dynamics` and `Pan` that take effect without enabling track Compose. `Volume` and `Dynamics` share one parameter button, switchable via a dropdown, and can be converted into each other. The eye icon next to the parameter button shows or hides the overlay curve of the other parameter.

A track can use only one algorithm; to use multiple algorithms at the same time, put them on separate tracks.

Track groups share one set of parameters, and child tracks inherit the root track's parameters. In particular, child tracks in a track group have three extra parameters — `Cents`, `Degrees` and `Formant` — for conveniently adjusting the child track's pitch and formant relative to the root track. The scale referenced by `Degrees` is the current project's scale setting.

After selecting a segment of `Pitch` with the selection tool and copying it, you can also paste it into `Cents` or `Degrees`; the appropriate `Cents` or `Degrees` values are calculated and applied automatically.

### 2. Selection Tool

The selection tool has two modes, `Range Selection` and `Block Selection`, allowing you to select a parameter curve or parameter block, drag it, or right-click to open the context menu for parameter adjustments.

Common shortcuts:

- `Ctrl + C`: Copy
- `Ctrl + X`: Cut Param Frames
- `Ctrl + V`: Paste
- `Ctrl + Z`: Undo
- `Ctrl + Y`: Redo
- `Ctrl + A`: Select All
- `Ctrl + R`: Deselect
- `BackSpace`: Initialize
- `[` / `]`: Shift parameter curves within the selected range down / up
- `Alt + 1` / `Alt + 2`: Switch between the two tool families / go directly to Range Selection
- `Alt + 3`: Toggle between Range Selection and Block Selection
- `Alt + 4` / `Alt + 5` / `Alt + 6`: Draw Tool / Line Tool / Vibrato Tool
- `D`: Cycle Drag Direction

Left-drag selected parameter curves to move them vertically, horizontally or freely. The drag direction depends on the current `Drag Direction` (`Free`, `X Only`, `Y Only`) setting. Press the right mouse button while left-dragging to quickly cycle the drag direction.

Right-drag selected parameter curves to adjust their amplitude: drag upward for a larger amplitude, downward for a smaller one.

Right-click in the Parameter Editor to open a context menu with various processing operations on the selected parameter curves, including `Initialize`, `Flip`, `Transpose by Cents`, `Transpose by Degrees`, `Set Pitch To`, `Set To`, `Average`, `Smooth`, `Add Vibrato`, `Quantize`, `Mean Quantize`, `Save as Pitch Reference Clip`, `Export as MIDI`, etc. In Block Selection mode, the right-click menu flattens block operations and standard parameter operations at the same level, with block operations first, followed by a `Standard Parameter Actions` group containing `Split at playhead`, `Create Parameter Block from Selection`, `Group`, `Ungroup`, `Restore Parameter Blocks`, `Restore Deleted Parameter Blocks`, `Normalize pitch`, `Delete Parameter Block`.

Right-clicking the pitch parameter and choosing `Export as MIDI` opens the same export window as for track audio clips: choose `Smart segmentation (recommended)` or `Classic curve segmentation`, optionally enable `Export slides as pitch bend` and `Move export region to MIDI start`, specify the output file and export. Classic curve segmentation is used automatically when there is no audio coverage, a MIDI pitch reference or GAME is unavailable. Progress is shown during export and it can be canceled; the window stays open afterward so you can change options and export again.

Select a pitch curve segment with the selection tool and right-click `Save as Pitch Reference Clip`; HiFiShifter converts that pitch curve into note data and places it on the track above or on a new track. It also produces a MIDI clip, which you can use with `Use as pitch reference` to make vocals in the same track group follow that pitch curve.

Hold `Alt` to enter four-point editing mode for the selected parameter curve. Similar to the corresponding feature in VocalShifter, dragging the 4 points bends the current parameter curve.

Hold `Alt` and drag the edge of a selection to stretch the parameter curves inside the selection.

### 3. Draw Tool

The Draw Tool lets you draw parameter curves.

Left-drag for free or horizontal parameter curve drawing. The drag direction depends on the current `Drag Direction` setting. Press the right mouse button while left-dragging to quickly cycle the drag direction.

Right-drag resets the current parameter curve.

### 4. Line Tool

Right-click the Draw Tool button to switch to the Line Tool. The Line Tool lets you draw straight lines.

Left-drag for free or horizontal straight-line drawing. The drag direction depends on the current `Drag Direction` setting. Press the right mouse button while left-dragging to quickly cycle the drag direction.

Scrolling the mouse wheel while dragging adds a horizontal sine wave to the line; the wheel adjusts the sine wave's amplitude. Hold `Alt` while scrolling to adjust the frequency. Hold the `Fine Adjust` modifier (default `Ctrl`) to fine-tune while scrolling. Right-drag resets the parameter curve in the current range.

### 5. Vibrato Tool

The Vibrato Tool lets you draw parameter curves with vibrato; its operation is basically the same as the Line Tool: scroll while dragging to adjust the sine wave amplitude, hold `Alt` while scrolling to adjust the frequency, and hold `Fine Adjust` to fine-tune.

You can customize your own vibrato presets through the Vibrato Preset Manager. Built-in presets include Natural, Soft, Deep, Fine, Fast, Trill, Enka, Opera, Breath, Drift, Synth and Straight. Presets can be auditioned, set as current, disabled, renamed, reordered by dragging, and imported or exported as preset files. Editing a system preset automatically copies it as a custom preset. In the `Add Vibrato` window you can adjust waveform, rate, depth, envelope, phase, skew, irregularity and placement, hand-draw a single-cycle waveform, and preview and A/B audition on the selection.

Press `Alt + 1` to switch the Parameter Editor's editing tool (selection tool / drawing-type tools).

### 6. Pitch Snap

When editing the pitch parameter with the various editing tools, Pitch Snap lets you snap pitch edits to semitones, the scale or MIDI notes. Hold `Shift` to temporarily toggle snapping.

Right-click the Pitch Snap button to open the Pitch Snap Settings menu, where you can adjust the quantize unit and tolerance.

- `Quantize Unit`: Semitones, Scale or MIDI Notes. When the quantize unit is Scale, the reference snap scale is the current project's scale setting.
- `Tolerance`: Adjusts the snapping tolerance range. Pitch edits inside the tolerance range are not snapped; edits outside it are snapped to the nearest tolerance edge.

For example, to create vocal harmonies, follow these steps:

1. Confirm and set the project scale.
2. Enable Pitch Snap and set the quantize unit to Scale.
3. Enable scale highlighting so you can see the transposition degrees.
4. Drag vertically with the selection tool.

Alternatively, you can use the `Cents` and `Degrees` parameters of the track group's child track feature and follow these steps:

1. Confirm and set the project scale.
2. Drag the harmony track's header onto the lead vocal track to form a track group, with the lead vocal track as the root track and the harmony track as a child track.
3. Switch the Parameter Editor to the harmony track's `Degrees` and draw the degree line as needed. Editing `Cents` and `Degrees` also supports Pitch Snap, snapping to integer semitones and integer degrees respectively; you can take advantage of this.

This quickly produces harmonies transposed by degree.

### 7. Pitch Reference Clip

A Pitch Reference Clip on a track is a special kind of audio clip that stores a pitch curve on the timeline and displays a pitch polyline when opened.

Via `File → Import MIDI` or by dragging a MIDI file onto the track view, you can import MIDI directly as a MIDI clip on the timeline. Select the imported MIDI clip, right-click and choose `Use as pitch reference`; the notes of this MIDI Take derive a pitch curve according to the selected channels and rules for the vocals in the same track group. If you also want to split it into multiple clips by MIDI track, right-click the MIDI clip and choose `Split MIDI Tracks`.

If you want to save a pitch curve drawn in the current Parameter Editor, select that pitch curve and right-click `Save as Pitch Reference Clip`. Right-clicking a regular audio clip and choosing `Convert to Pitch Reference Clip` also saves that clip's original pitch curve as a new Pitch Reference Clip.

When a Pitch Reference Clip is placed on a track, you can view its pitch curve in other tracks' Parameter Editors via `Reference Tracks`. When placed on the root track of a track group, it overrides the unedited pitch curve in that range and serves as the baseline after `Initialize`. A muted Pitch Reference Clip does not take part in overriding.

Select a Pitch Reference Clip and right-click `Update Pitch Reference` to write the current pitch parameter in that range back to the Pitch Reference Clip.

### 8. Other Features

Other convenient features of the Parameter Editor:

- `Clipboard Preview`: After copying parameter curve data with the selection tool, displays the clipboard parameter curve data in real time inside the selection area for easier paste positioning.
- `Popup Param Values`: Displays parameter values when the pointer approaches a parameter curve or while performing a drawing edit.
- `Lock Param Lines`: Whether to move all parameter curves corresponding to a clip along with it when dragging the clip on the track. All parameter curve editing features in HiFiShifter are track-based, so if parameter curves are not locked, edited curves will not follow the clip.
- `Smoothness`: Whether to automatically smooth parameter edits, and the strength of the automatic smoothing.
- `Reference Tracks`: When the parameter is `Pitch`, lets you select other tracks and display their track groups' pitch curves as a reference in the pitch parameter editing window.

## 6. MIDI Editor

The MIDI Editor can be opened via `View → MIDI Editor` or by double-clicking a MIDI clip on the timeline. The editor displays the target path (track, clip, Take), content length and ruler unit. When there is no editable MIDI clip, the toolbar provides an entry for creating a new MIDI clip.

The editor body contains the piano roll, velocity lane, controller lanes and piano keys on the left. Left-click to draw or drag notes, double-click empty space to create a note at the pointer, double-click a note to delete it, and double-click a velocity bar to insert a velocity point. The right-click menu provides copy, cut, paste, duplicate, delete, quantize, transpose, legato, humanize, reverse, remove overlaps, time stretch, chord stamp, note properties, channel and controller lane operations, organized by notes, empty area, piano keys and controller lanes.

A MIDI Take's pitch reference can be enabled directly from the timeline. For example, if you have imported MIDI onto the timeline and want the vocals in the same track group to follow that MIDI's pitch, right-click the MIDI Take, choose `Use as pitch reference`, then right-click and choose `Pitch reference settings` to adjust participating channels, whether to take the highest or lowest note when channels overlap, and filling gaps between notes. These settings are also shared in the MIDI Editor, where the window displays the root track name of the scope. To specify a single channel precisely, double-click the MIDI Take to enter the MIDI Editor, find a note on that channel in the piano roll, right-click it and choose an option like `Use channel 1 as reference`; this directly uses that note's channel as the reference and enables pitch reference at the same time.

In the MIDI Editor, right-clicking empty space also offers `Use as pitch reference`, `Pitch reference settings` and `Bake into a Separate Clip`. Once enabled, a pitch reference banner appears at the top with `Pitch reference settings` and `Turn off pitch reference`. The note right-click menu also offers `Use only selected notes (mute the rest)`, suitable when you want only a few selected notes to participate. When you need to select multiple channels or adjust the overlap strategy, use `Pitch reference settings`. When right-clicking a note, the menu shows the corresponding `Use channel 1 as reference` option based on the channel of the note under the pointer.

The pitch reference updates immediately as notes change; turning it off keeps the channel and flatten rules, which are restored the next time you enable it. Hold `Shift` to temporarily bypass the pitch reference and view the raw notes. To take a reference for an audio clip in another track group, right-click the target audio clip and choose `Take from MIDI clip`; in the "Pitch reference" window that opens, select the source clip and channels, and confirming copies the reference notes into the target clip and enables the reference. Later edits to the source MIDI will not sync automatically.

Common MIDI Editor shortcuts:

- `Ctrl + C` / `Ctrl + X` / `Ctrl + V`: Copy / Cut / Paste notes
- `Ctrl + D`: Duplicate notes
- `Delete` / `BackSpace`: Delete notes
- `Ctrl + A` / `Escape`: Select All / Deselect
- `[` / `]`: Select previous / next note
- `Q` / `T` / `L`: Quantize / Transpose / Legato
- `S` / `J`: Split at playhead / Join notes
- `←` / `→`: Nudge left / right
- `↑` / `↓`: Nudge up a semitone / down a semitone
- `Shift + ↑` / `Shift + ↓`: Nudge up an octave / down an octave
- `Alt + ↑` / `Alt + ↓`: Velocity up / down
- `M`: Mute notes
- `F2`: Note properties
- `Ctrl + K`: Command palette

## 7. Notebook and Operation History

The Notebook is for recording Markdown-formatted project notes, with Rich text, Markdown source and Split views. It can insert headings, lists, tables, images, playhead time and project info. Clip, track, project or parameter curve data from the clipboard can be staged as a block in the Notebook, then restored to the clipboard, inserted into the timeline or applied to the Parameter Editor. Images are stored as attachments inside the project and can be exported as Markdown or HTML.

The Operation History panel lists the last 100 operations and their names; you can click to jump to any historical state, and can save operation history with the project to a `-UNDO` file.

## 8. Export Audio

After all editing is done, use `Export Audio` in the `File` menu to export the HiFiShifter project as wav, mp3 or flac audio.

The following parameters are available:

- `Export Type`: `Project` / `Separated Tracks`.
- `Time Range`: `All` / `Custom`. `Custom` lets you set the start and end seconds of the export.
- `Output Format`: WAV, MP3 or FLAC.
- `Sample Rate`: WAV and FLAC support a range of sample rates from 8 kHz to 192 kHz; MP3 supports MPEG-table rates from 8 kHz to 48 kHz.
- `Bit Depth`: WAV offers 16-bit integer, 24-bit integer or 32-bit float; FLAC offers 16-bit or 24-bit integer. MP3 encodes from 16-bit-equivalent input internally.
- `Encoder Settings`: MP3 offers VBR or CBR, bitrate or VBR quality, and ID3 tags for title, artist, album and comment. FLAC offers a compression level from 0 to 8.
- `Dither`: Off or TPDF.
- `Channels`: Stereo or Mono (mixdown).
- `Output Folder`: Sets the folder where files are output. The following placeholders are allowed:
- `<ProjectFolder>`: The folder containing the current project. If the current project has never been saved, points to the `Documents` folder.
- `<ProjectName>`: The file name of the current project, without the extension.
- For project export, the default value of `Output Folder` is `<ProjectFolder>`. For separated track export, the default value of `Output Folder` is `<ProjectFolder>/<ProjectName>`.
- `Output File Name`: Sets the output file name. The following placeholders are allowed:
- `<ProjectName>`: The file name of the current project, without the extension.
- The default value of `Output File Name` is `<ProjectName>.wav`.
- `Track Name Pattern`: Sets the naming pattern for separated track output. The following placeholders are allowed:
- `<ProjectName>`: The file name of the current project, without the extension.
- `<ExportIndex>`: The sequential export number of the current separated track, starting from `0`.
- `<TrackIndex>`: The track number of the current separated track in the project, starting from `0`.
- `<TrackName>`: The track name of the current separated track in the project.
- `<TrackType>`: The track type of the current separated track in the project: root track `Root` / child track `Sub`.
- `<TrackId>`: The internal ID of the current separated track in the project. Not recommended for general users.
- The default value of `Track Name Pattern` is `<ExportIndex>_<TrackName>.wav`.
- `Separated Track Targets`: Choose which separated tracks to export; supports Select All, Exclude Muted, Select None and Select All Sub Tracks. By default, only unmuted normal tracks and root tracks in the project are selected.
- If you check a track that was originally muted, that track is exported normally regardless of its mute state.
- If you check a track group's root track, the track group it contains is exported as a single audio file separated track, and the exported root track audio does not include audio from currently muted child tracks.
- If you check a track group's child track, that track is exported normally regardless of whether it or its root track is muted.

While entering a file path, click the `Placeholders` button row to quickly insert the corresponding text into the text box. An example export path is shown as you type, and after export completes you can open the output in your file manager.

All file-path-related strings above support time format strings, such as `%Y-%m-%d-%H-%M-%S`. If you want a literal `%` character in an output path, escape it as `%%`.

Right-click a clip and choose `Quick Export` to export only the currently selected clips.

## 9. VST3/CLAP Plug-ins for DAW Hosts

The installers for all platforms include the VST3 and CLAP plug-ins, allowing you to open the same editing interface directly in a DAW host project such as REAPER. After selecting to install the plug-ins in the installer, open your DAW and rescan plug-ins. In ARA2 form, host audio item geometry, fade widths, tempo and playback are managed by the host, and some features are hidden according to host capabilities. Host MIDI items are shown as MIDI clips and edits are written back to the host item. Plug-in-local MIDI clips and local tracks exist only inside the plug-in and do not change host routing; they are stored in the plug-in state saved with the host project.

In hosts such as REAPER, the VST3 form reads host audio via ARA2 and syncs edit results directly back to the host project. In particular, for REAPER, the Parameter Editor or clip right-click menu also lets you import REAPER Take pitch or convert the pitch curve into a REAPER Take pitch envelope, with an option to auto-write Take pitch after editing.

If the host does not provide ARA, the plug-in can capture audio via the `Capture` button on the toolbar. The workflow is as follows:

1. Insert the HiFiShifter plug-in at the track-level effect insert position in the host, such as a REAPER track, FL Studio Channel Rack or VEGAS Pro track.

2. In the plug-in window, turn on the `Capture` button to put the plug-in in the capturing state.

3. Play the timeline in the host and play the passage you want to edit. The plug-in tries to obtain the audio stream from the playback content provided by the host.

4. When you are done capturing, stop playback in the host and click the `Capture` button again to turn off the capturing state. This saves what you just captured as an audio cache for HiFiShifter's offline analysis and processing.

5. If the host timeline content changes, you may need to capture again to reflect the latest audio; otherwise HiFiShifter can only play the old capture cache. The captured audio cache is stored locally on your computer and is not saved with the host project, so if you switch computers you need to capture again on the new one.

Capture is a local arrangement workflow: the host supplies transport and input audio, while HiFiShifter owns a multi-track local timeline built from the captured takes. You can move, trim, split, duplicate, mute, or delete captured clips, add local tracks, and create MIDI clips; these edits are stored in the plug-in's own project state. MIDI is always imported as a plug-in-local clip in Capture. External audio and video files cannot be imported in Capture; drag MIDI files instead. The Capture settings dialog offers Reset Capture Arrangement, which discards local edits to captured clips and follows the newest capture again while keeping local MIDI clips and local tracks. Capture edits use a newer save format; older plug-in versions may not see the local arrangement.

### Compatibility

The following hosts have been extensively tested for compatibility and support ordinary editing and rendering:

- ARA2 mode: REAPER (Windows & Linux)
- Capture mode: FL Studio (Windows), VEGAS Pro 20+ (Windows)

We cannot guarantee that untested hosts will work correctly; in particular, ARA2 capabilities vary between hosts, so HiFiShifter may not work correctly in ARA2 hosts other than REAPER.

### Known Issues

1. REAPER only supports HiFiShifter VST3 as an ARA2 plug-in. For the CLAP plug-in, only capture mode can be used in REAPER.

2. When HiFiShifter VST3 is used as a REAPER ARA2 plug-in, stretch markers cannot be mapped correctly. It is therefore not recommended to use it on Items containing stretch markers at this time.

3. In Capture mode, host MIDI items and host track routing are not used; only local tracks and local MIDI are available.
4. Capture local arrangement is saved in a newer plug-in state format; older plug-in versions may not display it.

## 10. Headless CLI and Agent MCP

The installer optionally installs the headless command-line tool `hifs`, for scripted editing, batch processing and a local MCP service. Common commands include:

- `hifs batch`: Executes tool steps in batch from a manifest, sharing models in a single process.
- `hifs flow`: Runs built-in or custom parameterized flows on one or more audio files, supporting `list`, `show`, `new` and `run`.
- `hifs edit` and `hifs query`: Perform project editing operations and queries.
- `hifs render` and `hifs preview`: Export mixed audio or render audition snippets.
- `hifs project`, `hifs validate`, `hifs probe`, `hifs verify`: Create, validate, probe and verify projects or audio files.
- `hifs describe`, `hifs capabilities`, `hifs guide`: View machine-readable capability manifests, project editing capabilities and the embedded guide.
- `hifs tool call hfs_export_pitch_midi`: Exports pitch MIDI using the same pitch curve export kernel as the App; you can first call `hfs_preview_pitch_midi_export` to inspect audio coverage and GAME window counts, or include it in a `hifs batch` step.
- `hifs mcp`: Provides the shared MCP service via stdio or local HTTP.
- `hifs completions`: Generates completion scripts for bash, zsh, PowerShell and fish.

The `Agent MCP` panel in the standalone App and plug-in lets local Agents connect, with separate controls for reading, modifying the project, controlling playback and selection, overwriting files, and allowed folders, as well as an access token and port.

For the headless CLI (hifs) and hifs scripting, refer to: [headless-cli.md](../headless-cli.md), [headless-scripting.md](../headless-scripting.md) and other documents.

For the Agent-specific SKILL, refer to: [SKILL](../../skills/hfs-use/SKILL.md) and other documents.

## 11. Keyboard Shortcuts

Open the shortcut settings window via `Options -> Keyboard Shortcuts`. You can search action names, keys or categories and add multiple shortcuts to any action. Presets include `Default`, `Space Returns Playhead`, `Touchpad`, `REAPER`, `VEGAS Pro` and `VocalShifter`; modifying any binding marks it as `Custom`. Left-click a shortcut to set it to None, right-click to restore the default. When a conflict occurs, you can choose to override or cancel.

The settings window organizes entries by Playback & Navigation, Mode & Tools, Edit, Project & Tracks, Timeline · Clips, Piano Roll, MIDI Note Editor, Param Edit Commands, Parameter blocks, Search Media Files, Layout, Host, and the various modifier categories. All modifier behaviors can also be rebound, including clip multi-select and range selection, Slip Edit, stretch, copy drag, temporarily toggling snap, fade curvature, pitch adjustment, param morph and selection stretch, wheel scrolling and zoom, and MIDI note copy drag, erase and velocity ramp.

On macOS, `Ctrl` corresponds to `⌘`, `Alt` to `⌥`, and `Shift` to `⇧`.
