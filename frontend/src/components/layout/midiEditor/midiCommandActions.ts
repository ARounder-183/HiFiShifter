/**
 * MIDI 命令的**实现**（一条命令一个函数，全部接收同一个上下文）。
 *
 * # 为什么与注册表分开
 *
 * 注册表（`midiCommandSpecs`）回答"这条命令叫什么、出现在哪些菜单、什么时候可用"；
 * 这里回答"它到底改什么"。两者混在一个文件里，改一个禁用条件就要翻过两千行
 * 实现才能确认自己没有动到别的命令。
 *
 * # 为什么又分成七份
 *
 * 一千五百行同样读不完。实现按**主题**拆进 `midiCommandActions/`：
 * `context`（共享底座）、`notes`、`file`、`velocity`、`pitchSource`、
 * `expression`（控制器行）、`view`。本文件只做一件事：**再导出**。
 * 这样 `midiCommands/*` 与旧调用点的 import 一行都不用改，
 * 而"某个函数住在哪一份"仍然只有一处答案。
 *
 * # 为什么是"上下文参数"而不是闭包
 *
 * 旧实现是一堆 `useCallback` 闭包：每条命令各自捕获自己需要的十几个变量，于是
 * 依赖数组成了唯一的契约，漏一项就是一个只在特定顺序下复现的缺陷。现在上下文是
 * **一个显式对象**，函数只从里面取自己声明的那几个字段（每个函数的首行就是它的
 * 完整依赖表）。
 *
 * # 上下文是"稳定句柄"的集合
 *
 * 对象字面量每次渲染重建，但字段本身的 identity 不变（ref / useCallback / setter）。
 * 因此 `useMidiCommands` 可以把它放进一个 ref，再给出**恒定身份**的入口函数 ——
 * 工具条那些 `useMemo` 才不会被每次渲染打回重算（D-29）。
 */
export {
    MIDI_ARROW_SCROLL_PX,
    applyPreview,
    commitNotes,
    insertNotesAt,
    isLaneScope,
    nudgeStepSec,
    pasteAnchorSec,
    patchMidiSettings,
    patchPreview,
} from "./midiCommandActions/context";
export type { MidiCommandContext } from "./midiCommandActions/context";

export {
    copySelected,
    createNoteAt,
    cutSelected,
    deleteSelected,
    duplicateSelected,
    type MidiDuplicateMode,
    importMidiFile,
    joinSelected,
    lengthToNext,
    nudgeSelected,
    pasteFromSmf,
    selectAdjacentNote,
    splitAtPlayhead,
    stretchSelection,
} from "./midiCommandActions/notes";

export {
    copyMidiToClipboard,
    copySelectionAsSmf,
    exportMidi,
    exportSelectionMidi,
    openHostEditor,
} from "./midiCommandActions/file";

export {
    changeVelocity,
    setVelocityFixed,
    toggleMuteSelected,
} from "./midiCommandActions/velocity";

export {
    attachPitchReference,
    currentPitchSourceState,
    setPitchSourceAllChannels,
    setPitchSourceFlatten,
    setPitchSourceFromChannels,
    setPitchSourceFromSelection,
    setPitchSourceOptions,
    togglePitchSource,
    togglePitchSourceFillGaps,
} from "./midiCommandActions/pitchSource";

export {
    laneClearController,
    laneDeleteNotes,
    laneDeletePoint,
    laneInsertPoint,
    laneMenuBarIndices,
    laneMuteNotes,
    laneSelectChannelNotes,
    laneSelectNotes,
    laneSetPointValue,
    laneSetVelocity,
    laneSnapPoint,
} from "./midiCommandActions/expression";

export {
    addLane,
    commitTakeLength,
    fitPitchRange,
    hideUnselectedChannels,
    removeLane,
    seekByGridStep,
    setLaneChannel,
    setLaneHeight,
    setLaneSource,
    setLaneVisible,
    showAllChannels,
    takeLengthFromSelection,
    takeLengthToContent,
    takeLengthToPlayhead,
    toggleChannelFilter,
    zoomToFit,
    zoomToSelection,
} from "./midiCommandActions/view";
