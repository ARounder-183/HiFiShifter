import type { MidiEditorModelFlat } from "./midiEditorFlatModel";
import type { MidiDialogsApi } from "./midiDialogs";
import type { MidiReadoutApi } from "./useMidiReadout";

/**
 * 面板模型的四扇**显式窗口**。
 *
 * 【为什么不再是 `Pick<MidiEditorModelFlat, …>`】`Pick` + 字段名常量表把"哪个组件
 * 能读什么"藏在一张运行时数组里：新增字段只要忘了登记就编译失败，但读者仍然
 * 看不到边界。这里每个字段都写出来，`MidiEditorModelFlat` 只作为类型来源。
 */
export interface MidiShellModel {
    readonly clip: MidiEditorModelFlat["clip"];
    readonly itemTarget: MidiEditorModelFlat["itemTarget"];
    readonly takeId: MidiEditorModelFlat["takeId"];
    readonly snapshot: MidiEditorModelFlat["snapshot"];
    readonly isMidiTarget: MidiEditorModelFlat["isMidiTarget"];
    readonly phase: MidiEditorModelFlat["phase"];
    readonly loading: MidiEditorModelFlat["loading"];
    readonly busy: MidiEditorModelFlat["busy"];
    readonly showError: MidiEditorModelFlat["showError"];
    readonly canWrite: MidiEditorModelFlat["canWrite"];
    readonly takeReadonly: MidiEditorModelFlat["takeReadonly"];
    readonly releaseVelocityRoundTrip: MidiEditorModelFlat["releaseVelocityRoundTrip"];
    readonly caps: MidiEditorModelFlat["caps"];
    readonly isActive: MidiEditorModelFlat["isActive"];
    readonly playheadInClip: MidiEditorModelFlat["playheadInClip"];
    readonly readPlayheadInClip: MidiEditorModelFlat["readPlayheadInClip"];
    readonly readPlayheadSourceSec: MidiEditorModelFlat["readPlayheadSourceSec"];
    readonly readPlayheadPlacement: MidiEditorModelFlat["readPlayheadPlacement"];
    readonly noteCount: MidiEditorModelFlat["noteCount"];
    readonly selectedCount: MidiEditorModelFlat["selectedCount"];
    readonly selectedNotes: MidiEditorModelFlat["selectedNotes"];
    readonly notes: MidiEditorModelFlat["notes"];
    readonly midiSettings: MidiEditorModelFlat["midiSettings"];
    readonly patchMidiSettings: MidiEditorModelFlat["patchMidiSettings"];
    readonly noteClipboard: MidiEditorModelFlat["noteClipboard"];
    readonly menu: MidiEditorModelFlat["menu"];
    readonly setMenu: MidiEditorModelFlat["setMenu"];
    readonly menuEntries: MidiEditorModelFlat["menuEntries"];
    readonly commandState: MidiEditorModelFlat["commandState"];
    readonly laneMenu: MidiEditorModelFlat["laneMenu"];
    readonly setLaneMenu: MidiEditorModelFlat["setLaneMenu"];
    readonly laneMenuEntries: MidiEditorModelFlat["laneMenuEntries"];
    readonly closeLaneMenu: MidiEditorModelFlat["closeLaneMenu"];
    readonly runCommand: MidiEditorModelFlat["runCommand"];
    readonly runMenuCommand: MidiEditorModelFlat["runMenuCommand"];
    readonly openDialog: MidiEditorModelFlat["openDialog"];
    readonly dialogs: MidiEditorModelFlat["dialogs"];
    readonly readout: MidiEditorModelFlat["readout"];
    readonly commitNotes: MidiEditorModelFlat["commitNotes"];
    readonly commitOps: MidiEditorModelFlat["commitOps"];
    readonly insertNotesAt: MidiEditorModelFlat["insertNotesAt"];
    readonly pasteAnchorSec: MidiEditorModelFlat["pasteAnchorSec"];
    readonly applyPreview: MidiEditorModelFlat["applyPreview"];
    readonly setPitchSourceOptions: MidiEditorModelFlat["setPitchSourceOptions"];
    readonly setVelocityFixed: MidiEditorModelFlat["setVelocityFixed"];
    readonly stretchSelection: MidiEditorModelFlat["stretchSelection"];
    readonly copyMidiToClipboard: MidiEditorModelFlat["copyMidiToClipboard"];
    readonly copySelectionAsSmf: MidiEditorModelFlat["copySelectionAsSmf"];
    readonly pasteFromSmf: MidiEditorModelFlat["pasteFromSmf"];
    readonly zoomToFit: MidiEditorModelFlat["zoomToFit"];
    readonly zoomToSelection: MidiEditorModelFlat["zoomToSelection"];
    readonly quantizeNotesLocal: MidiEditorModelFlat["quantizeNotesLocal"];
    readonly transposeNotesLocal: MidiEditorModelFlat["transposeNotesLocal"];
    readonly legatoNotesLocal: MidiEditorModelFlat["legatoNotesLocal"];
    readonly scaleHighlightMode: MidiEditorModelFlat["scaleHighlightMode"];
    readonly toggleScaleHighlight: MidiEditorModelFlat["toggleScaleHighlight"];
    readonly primaryTimeUnit: MidiEditorModelFlat["primaryTimeUnit"];
    readonly timeContext: MidiEditorModelFlat["timeContext"];
    readonly gridSize: MidiEditorModelFlat["gridSize"];
    readonly stepSecFor: MidiEditorModelFlat["stepSecFor"];
    readonly musicalGrid: MidiEditorModelFlat["musicalGrid"];
    readonly consumption: MidiEditorModelFlat["consumption"];
    readonly shortcutLabels: MidiEditorModelFlat["shortcutLabels"];
    readonly selectNoteIndex: MidiEditorModelFlat["selectNoteIndex"];
    readonly readoutPosition: MidiEditorModelFlat["readoutPosition"];
    readonly readoutDuration: MidiEditorModelFlat["readoutDuration"];
    readonly scaleSegments: MidiEditorModelFlat["scaleSegments"];
    readonly scaleBands: MidiEditorModelFlat["scaleBands"];
    readonly pitchBake: MidiEditorModelFlat["pitchBake"];
    readonly selectionChannels: MidiEditorModelFlat["selectionChannels"];
    readonly preview: MidiEditorModelFlat["preview"];
    readonly isDark: MidiEditorModelFlat["isDark"];
    readonly isPlaying: MidiEditorModelFlat["isPlaying"];
    readonly locateClipStart: MidiEditorModelFlat["locateClipStart"];
    readonly t: MidiEditorModelFlat["t"];
    readonly tVars: MidiEditorModelFlat["tVars"];
}

export interface MidiToolbarModel {
    readonly grid: MidiEditorModelFlat["grid"];
    readonly pitchSourceMenuEntries: MidiEditorModelFlat["pitchSourceMenuEntries"];
    readonly midiSettings: MidiEditorModelFlat["midiSettings"];
    readonly followArrangeGrid: MidiEditorModelFlat["followArrangeGrid"];
    readonly snapEnabled: MidiEditorModelFlat["snapEnabled"];
    readonly snapModifierKeybinding: MidiEditorModelFlat["snapModifierKeybinding"];
    readonly preview: MidiEditorModelFlat["preview"];
    readonly patchPreview: MidiEditorModelFlat["patchPreview"];
    readonly laneSpecs: MidiEditorModelFlat["laneSpecs"];
    readonly laneVisible: MidiEditorModelFlat["laneVisible"];
    readonly setLaneVisible: MidiEditorModelFlat["setLaneVisible"];
    readonly addLane: MidiEditorModelFlat["addLane"];
    readonly removeLane: MidiEditorModelFlat["removeLane"];
    readonly setLaneSource: MidiEditorModelFlat["setLaneSource"];
    readonly setLaneChannel: MidiEditorModelFlat["setLaneChannel"];
    readonly setLaneHeight: MidiEditorModelFlat["setLaneHeight"];
    readonly expressionRoundTrip: MidiEditorModelFlat["expressionRoundTrip"];
    readonly laneReadonlyFor: MidiEditorModelFlat["laneReadonlyFor"];
    readonly laneReadonlyReasonFor: MidiEditorModelFlat["laneReadonlyReasonFor"];
    readonly toggleChannelFilter: MidiEditorModelFlat["toggleChannelFilter"];
    readonly canImportMidiAsClip: MidiEditorModelFlat["canImportMidiAsClip"];
    readonly isPlaying: MidiEditorModelFlat["isPlaying"];
    readonly locateClipStart: MidiEditorModelFlat["locateClipStart"];
    readonly runCommand: MidiEditorModelFlat["runCommand"];
    readonly runMenuCommand: MidiEditorModelFlat["runMenuCommand"];
    readonly openDialog: MidiEditorModelFlat["openDialog"];
    readonly readoutPosition: MidiEditorModelFlat["readoutPosition"];
    readonly readoutDuration: MidiEditorModelFlat["readoutDuration"];
    readonly readoutTakeLength: MidiEditorModelFlat["readoutTakeLength"];
    readonly primaryTimeUnit: MidiEditorModelFlat["primaryTimeUnit"];
    readonly noteClipboard: MidiEditorModelFlat["noteClipboard"];
    readonly takeDiff: MidiEditorModelFlat["takeDiff"];
    readonly selectedNotes: MidiEditorModelFlat["selectedNotes"];
    readonly patchMidiSettings: MidiEditorModelFlat["patchMidiSettings"];
    readonly takeLengthSec: MidiEditorModelFlat["takeLengthSec"];
    readonly commitTakeLength: MidiEditorModelFlat["commitTakeLength"];
    readonly selectedCount: MidiEditorModelFlat["selectedCount"];
    readonly noteCount: MidiEditorModelFlat["noteCount"];
    readonly expressionEvents: MidiEditorModelFlat["expressionEvents"];
    readonly t: MidiEditorModelFlat["t"];
    readonly tVars: MidiEditorModelFlat["tVars"];
}

export interface MidiRollModel {
    readonly viewportApi: MidiEditorModelFlat["viewportApi"];
    readonly readViewport: MidiEditorModelFlat["readViewport"];
    readonly subscribePaint: MidiEditorModelFlat["subscribePaint"];
    readonly readDisplayNotes: MidiEditorModelFlat["readDisplayNotes"];
    readonly readSelected: MidiEditorModelFlat["readSelected"];
    readonly readHoverIndex: MidiEditorModelFlat["readHoverIndex"];
    readonly readSelectionPreview: MidiEditorModelFlat["readSelectionPreview"];
    readonly canvasLengthSec: MidiEditorModelFlat["canvasLengthSec"];
    readonly takeLengthSec: MidiEditorModelFlat["takeLengthSec"];
    readonly commitTakeLength: MidiEditorModelFlat["commitTakeLength"];
    readonly takeLengthDisplayRef: MidiEditorModelFlat["takeLengthDisplayRef"];
    readonly runMenuCommand: MidiEditorModelFlat["runMenuCommand"];
    readonly primaryTimeUnit: MidiEditorModelFlat["primaryTimeUnit"];
    readonly marqueeRef: MidiEditorModelFlat["marqueeRef"];
    readonly snapGuideRef: MidiEditorModelFlat["snapGuideRef"];
    readonly readout: MidiEditorModelFlat["readout"];
    readonly readoutPosition: MidiEditorModelFlat["readoutPosition"];
    readonly readoutDuration: MidiEditorModelFlat["readoutDuration"];
    readonly colors: MidiEditorModelFlat["colors"];
    readonly isDark: MidiEditorModelFlat["isDark"];
    readonly fontFamily: MidiEditorModelFlat["fontFamily"];
    readonly grid: MidiEditorModelFlat["grid"];
    readonly gridSize: MidiEditorModelFlat["gridSize"];
    readonly stepSecFor: MidiEditorModelFlat["stepSecFor"];
    readonly musicalGrid: MidiEditorModelFlat["musicalGrid"];
    readonly scaleSegments: MidiEditorModelFlat["scaleSegments"];
    readonly scaleBands: MidiEditorModelFlat["scaleBands"];
    readonly snapEnabled: MidiEditorModelFlat["snapEnabled"];
    readonly midiSettings: MidiEditorModelFlat["midiSettings"];
    readonly timeContext: MidiEditorModelFlat["timeContext"];
    readonly editorTempoMap: MidiEditorModelFlat["editorTempoMap"];
    readonly ghostNotes: MidiEditorModelFlat["ghostNotes"];
    readonly pitchSourceNotes: MidiEditorModelFlat["pitchSourceNotes"];
    readonly readPitchSource: MidiEditorModelFlat["readPitchSource"];
    readonly readPlayheadSourceSec: MidiEditorModelFlat["readPlayheadSourceSec"];
    readonly readPlayheadPlacement: MidiEditorModelFlat["readPlayheadPlacement"];
    readonly expressionEvents: MidiEditorModelFlat["expressionEvents"];
    readonly onCanvasPointerDown: MidiEditorModelFlat["onCanvasPointerDown"];
    readonly onCanvasPointerMove: MidiEditorModelFlat["onCanvasPointerMove"];
    readonly onCanvasPointerLeave: MidiEditorModelFlat["onCanvasPointerLeave"];
    readonly onCanvasDoubleClick: MidiEditorModelFlat["onCanvasDoubleClick"];
    readonly onCanvasContextMenu: MidiEditorModelFlat["onCanvasContextMenu"];
    readonly onRulerPointerDown: MidiEditorModelFlat["onRulerPointerDown"];
    readonly seekClipEdge: MidiEditorModelFlat["seekClipEdge"];
    readonly itemTarget: MidiEditorModelFlat["itemTarget"];
    readonly consumption: MidiEditorModelFlat["consumption"];
    readonly quantizePreview: MidiEditorModelFlat["quantizePreview"];
    readonly takeDiff: MidiEditorModelFlat["takeDiff"];
    readonly scalePitchClassesAt: MidiEditorModelFlat["scalePitchClassesAt"];
    readonly selectedNotes: MidiEditorModelFlat["selectedNotes"];
    readonly selection: MidiEditorModelFlat["selection"];
    readonly notes: MidiEditorModelFlat["notes"];
    readonly selectedCount: MidiEditorModelFlat["selectedCount"];
    readonly commitOps: MidiEditorModelFlat["commitOps"];
    readonly commitNotes: MidiEditorModelFlat["commitNotes"];
    readonly isNoSnapEvent: MidiEditorModelFlat["isNoSnapEvent"];
    readonly isTransportSeekEvent: MidiEditorModelFlat["isTransportSeekEvent"];
    readonly isFineAdjustEvent: MidiEditorModelFlat["isFineAdjustEvent"];
    readonly loading: MidiEditorModelFlat["loading"];
    readonly preview: MidiEditorModelFlat["preview"];
    readonly audition: MidiEditorModelFlat["audition"];
    readonly inspectorOpen: MidiEditorModelFlat["inspectorOpen"];
    readonly setInspectorOpen: MidiEditorModelFlat["setInspectorOpen"];
    readonly inspectorTab: MidiEditorModelFlat["inspectorTab"];
    readonly setInspectorTab: MidiEditorModelFlat["setInspectorTab"];
    readonly setPitchSourceOptions: MidiEditorModelFlat["setPitchSourceOptions"];
    readonly snapshot: MidiEditorModelFlat["snapshot"];
    readonly clip: MidiEditorModelFlat["clip"];
    readonly selectNoteIndex: MidiEditorModelFlat["selectNoteIndex"];
    readonly centerOnNote: MidiEditorModelFlat["centerOnNote"];
    readonly releaseVelocityRoundTrip: MidiEditorModelFlat["releaseVelocityRoundTrip"];
    readonly midiKeysMenu: MidiEditorModelFlat["midiKeysMenu"];
    readonly t: MidiEditorModelFlat["t"];
    readonly tVars: MidiEditorModelFlat["tVars"];
}

export interface MidiLanesModel {
    readonly laneSpecs: MidiEditorModelFlat["laneSpecs"];
    readonly laneVisible: MidiEditorModelFlat["laneVisible"];
    readonly laneReadonlyFor: MidiEditorModelFlat["laneReadonlyFor"];
    readonly laneReadonlyReasonFor: MidiEditorModelFlat["laneReadonlyReasonFor"];
    readonly expressionEditChannelFor: MidiEditorModelFlat["expressionEditChannelFor"];
    readonly expressionRoundTrip: MidiEditorModelFlat["expressionRoundTrip"];
    readonly expressionEvents: MidiEditorModelFlat["expressionEvents"];
    readonly readExpressionEvents: MidiEditorModelFlat["readExpressionEvents"];
    readonly readSelectedPointIndex: MidiEditorModelFlat["readSelectedPointIndex"];
    readonly readHoverPointIndex: MidiEditorModelFlat["readHoverPointIndex"];
    readonly readDisplayNotes: MidiEditorModelFlat["readDisplayNotes"];
    readonly readSelected: MidiEditorModelFlat["readSelected"];
    readonly readViewport: MidiEditorModelFlat["readViewport"];
    readonly subscribePaint: MidiEditorModelFlat["subscribePaint"];
    readonly colors: MidiEditorModelFlat["colors"];
    readonly fontFamily: MidiEditorModelFlat["fontFamily"];
    readonly isDark: MidiEditorModelFlat["isDark"];
    readonly viewportApi: MidiEditorModelFlat["viewportApi"];
    readonly onLanePointerDown: MidiEditorModelFlat["onLanePointerDown"];
    readonly onLanePointerMove: MidiEditorModelFlat["onLanePointerMove"];
    readonly onLanePointerLeave: MidiEditorModelFlat["onLanePointerLeave"];
    readonly onLaneDoubleClick: MidiEditorModelFlat["onLaneDoubleClick"];
    readonly onLaneContextMenu: MidiEditorModelFlat["onLaneContextMenu"];
    readonly onLaneKeyDown: MidiEditorModelFlat["onLaneKeyDown"];
    readonly runMenuCommand: MidiEditorModelFlat["runMenuCommand"];
    readonly setLaneSource: MidiEditorModelFlat["setLaneSource"];
    readonly setLaneChannel: MidiEditorModelFlat["setLaneChannel"];
    readonly setLaneHeight: MidiEditorModelFlat["setLaneHeight"];
    readonly addLane: MidiEditorModelFlat["addLane"];
    readonly removeLane: MidiEditorModelFlat["removeLane"];
    readonly setLaneVisible: MidiEditorModelFlat["setLaneVisible"];
    readonly t: MidiEditorModelFlat["t"];
    readonly tVars: MidiEditorModelFlat["tVars"];
}

/** 面板模型暴露给组件的全部窗口。 */
export interface MidiEditorFacades {
    readonly shell: MidiShellModel;
    readonly toolbar: MidiToolbarModel;
    readonly roll: MidiRollModel;
    readonly lanes: MidiLanesModel;
    readonly dialogs: MidiDialogsApi;
    readonly readout: MidiReadoutApi;
}

/** 编译期断言：模型返回的字段都必须在某扇窗口里出现。 */
type ClaimedField =
    keyof MidiShellModel | keyof MidiToolbarModel | keyof MidiRollModel | keyof MidiLanesModel;
type OrphanField = Exclude<keyof MidiEditorModelFlat, ClaimedField>;
export type AssertNoOrphanField = OrphanField extends never ? true : OrphanField;
const _noOrphanField: AssertNoOrphanField = true;
void _noOrphanField;
