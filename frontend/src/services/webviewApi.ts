// 注意：该文件作为“门面层（Facade）”保留历史接口 `webApi`，
// 以兼容现有调用方（例如 sessionSlice / 各类面板组件）。
//
// 新代码规范：
// - 具体后端命令调用应收口到 `frontend/src/services/api/*` 分组模块
// - 统一通过 `frontend/src/services/invoke.ts::invoke` 处理 Tauri/pywebview 兼容与错误包装

import { coreApi, paramsApi, projectApi, recordingApi, timelineApi, waveformApi } from "./api";

export const webApi = {
    // Core
    ping: coreApi.ping,
    getRuntimeInfo: coreApi.getRuntimeInfo,
    getPlaybackState: coreApi.getPlaybackState,
    openAudioDialog: coreApi.openAudioDialog,
    openAudioDialogMultiple: coreApi.openAudioDialogMultiple,
    openAudioDialogForSource: coreApi.openAudioDialogForSource,
    openMidiDialog: coreApi.openMidiDialog,
    pickOutputPath: coreApi.pickOutputPath,
    closeWindow: coreApi.closeWindow,
    getVslibStatus: coreApi.getVslibStatus,

    clearWaveformCache: coreApi.clearWaveformCache,

    // Render cache (persistent synth render cache)
    getRenderCacheStats: coreApi.getRenderCacheStats,
    clearRenderCache: coreApi.clearRenderCache,
    openRenderCacheDir: coreApi.openRenderCacheDir,

    // Model / processing
    loadDefaultModel: coreApi.loadDefaultModel,
    loadModel: coreApi.loadModel,
    processAudio: coreApi.processAudio,
    setPitchShift: coreApi.setPitchShift,
    synthesize: coreApi.synthesize,
    saveSynthesized: coreApi.saveSynthesized,
    importHostTakePitch: coreApi.importHostTakePitch,
    exportHostTakePitch: coreApi.exportHostTakePitch,
    saveSeparated: coreApi.saveSeparated,
    exportAudioAdvanced: coreApi.exportAudioAdvanced,
    playOriginal: coreApi.playOriginal,
    stopAudio: coreApi.stopAudio,
    setMetronome: coreApi.setMetronome,
    startBackgroundRender: coreApi.startBackgroundRender,
    cancelBackgroundRender: coreApi.cancelBackgroundRender,

    // Undo/Redo (backend-authoritative)
    undoTimeline: timelineApi.undoTimeline,
    redoTimeline: timelineApi.redoTimeline,
    beginUndoGroup: timelineApi.beginUndoGroup,
    endUndoGroup: timelineApi.endUndoGroup,
    getHistoryState: timelineApi.getHistoryState,
    setHistoryPosition: timelineApi.setHistoryPosition,

    // Project
    getProjectMeta: projectApi.getProjectMeta,
    newProject: projectApi.newProject,
    openProjectDialog: projectApi.openProjectDialog,
    openProject: projectApi.openProject,
    saveProject: projectApi.saveProject,
    listProjects: projectApi.listProjects,
    saveProjectAs: projectApi.saveProjectAs,
    pickProjectSavePath: projectApi.pickProjectSavePath,
    saveProjectToPath: projectApi.saveProjectToPath,
    setProjectSaveUndoHistory: projectApi.setProjectSaveUndoHistory,
    setProjectBaseScale: projectApi.setProjectBaseScale,
    setProjectCustomScale: projectApi.setProjectCustomScale,
    setProjectStretchSettings: projectApi.setProjectStretchSettings,
    setProjectTimelineSettings: projectApi.setProjectTimelineSettings,
    setProjectNotes: projectApi.setProjectNotes,

    getRecordingSettings: recordingApi.getSettings,
    saveRecordingSettings: recordingApi.saveSettings,
    getRecordingDevices: recordingApi.getDevices,
    getRecordingApps: recordingApi.getApps,
    startRecording: recordingApi.startRecording,
    stopRecording: recordingApi.stopRecording,
    getRecordingState: recordingApi.getState,

    openVocalShifterDialog: projectApi.openVocalShifterDialog,
    importVocalShifterProject: projectApi.importVocalShifterProject,

    openReaperDialog: projectApi.openReaperDialog,
    importReaperProject: projectApi.importReaperProject,
    importProjectDialog: projectApi.importProjectDialog,
    importProject: projectApi.importProject,

    // Waveform peaks (Mix)
    getRootMixWaveformPeaksSegment: waveformApi.getRootMixWaveformPeaksSegment,
    getTrackMixWaveformPeaksSegment: waveformApi.getTrackMixWaveformPeaksSegment,

    // Param curves (frame-based)
    getParamFrames: paramsApi.getParamFrames,
    setParamFrames: paramsApi.setParamFrames,
    restoreParamFrames: paramsApi.restoreParamFrames,
    stretchTrackLinkedParams: paramsApi.stretchTrackLinkedParams,
    pasteVocalShifterClipboard: paramsApi.pasteVocalShifterClipboard,
    pasteReaperClipboard: paramsApi.pasteReaperClipboard,

    // Timeline
    getTimelineState: timelineApi.getTimelineState,
    setGainPreview: timelineApi.setGainPreview,
    clearGainPreview: timelineApi.clearGainPreview,
    importAudioItem: timelineApi.importAudioItem,
    importAudioBytes: timelineApi.importAudioBytes,
    importMidiAsClip: paramsApi.importMidiAsClip,
    importMidiAsTake: paramsApi.importMidiAsTake,
    importMidiAsHostTake: paramsApi.importMidiAsHostTake,
    replaceMidiAsHostTake: paramsApi.replaceMidiAsHostTake,
    replaceMidiClipData: paramsApi.replaceMidiClipData,
    replaceMidiTake: paramsApi.replaceMidiTake,
    getMidiTake: paramsApi.getMidiTake,
    editMidiTake: paramsApi.editMidiTake,
    createMidiClip: paramsApi.createMidiClip,
    createMidiItem: paramsApi.createMidiItem,
    getMidiTracks: paramsApi.getMidiTracks,
    readMidiClipboardToMemory: paramsApi.readMidiClipboardToMemory,

    addTrack: timelineApi.addTrack,
    addTrackNested: timelineApi.addTrackNested,
    addTrackTree: timelineApi.addTrackTree,
    createHostTrack: timelineApi.createHostTrack,
    removeTrack: timelineApi.removeTrack,
    duplicateTrack: timelineApi.duplicateTrack,
    moveTrack: timelineApi.moveTrack,
    setTrackState: timelineApi.setTrackState,
    selectTrack: timelineApi.selectTrack,
    getTrackSummary: timelineApi.getTrackSummary,

    addClip: timelineApi.addClip,
    createClipsBulk: timelineApi.createClipsBulk,
    removeClip: timelineApi.removeClip,
    removeClips: timelineApi.removeClips,
    moveClip: timelineApi.moveClip,
    moveClips: timelineApi.moveClips,
    getClipLinkedParams: timelineApi.getClipLinkedParams,
    applyClipLinkedParams: timelineApi.applyClipLinkedParams,
    setClipState: timelineApi.setClipState,
    setClipsStateBulk: timelineApi.setClipsStateBulk,
    setClipActiveTake: timelineApi.setClipActiveTake,
    cycleClipTakes: timelineApi.cycleClipTakes,
    packClipsIntoTakes: timelineApi.packClipsIntoTakes,
    explodeClipTakes: timelineApi.explodeClipTakes,
    duplicateClipTake: timelineApi.duplicateClipTake,
    removeClipTake: timelineApi.removeClipTake,
    renameClipTake: timelineApi.renameClipTake,
    setClipTakeReversed: timelineApi.setClipTakeReversed,
    setClipTakeChannelMode: timelineApi.setClipTakeChannelMode,
    scanAndConvertFakeStereo: timelineApi.scanAndConvertFakeStereo,
    addClipTakeFromMedia: timelineApi.addClipTakeFromMedia,
    importMediaFilesAsTakes: timelineApi.importMediaFilesAsTakes,
    duplicateClipsBulk: timelineApi.duplicateClipsBulk,
    replaceClipSource: timelineApi.replaceClipSource,
    searchSourceFileReplacements: timelineApi.searchSourceFileReplacements,
    splitClip: timelineApi.splitClip,
    splitClipsAt: timelineApi.splitClipsAt,
    closeTrackGaps: timelineApi.closeTrackGaps,
    analyzeClipSilence: timelineApi.analyzeClipSilence,
    removeClipSilence: timelineApi.removeClipSilence,
    glueClips: timelineApi.glueClips,
    groupClips: timelineApi.groupClips,
    ungroupClips: timelineApi.ungroupClips,
    toggleGroupDisabled: timelineApi.toggleGroupDisabled,
    convertClipsToPitchReference: timelineApi.convertClipsToPitchReference,
    updatePitchReference: timelineApi.updatePitchReference,
    selectClip: timelineApi.selectClip,
    copyTimelineClips: timelineApi.copyTimelineClips,
    copyTimelineTracks: timelineApi.copyTimelineTracks,
    pasteTimelineClipboard: timelineApi.pasteTimelineClipboard,
    hasTimelineClipboard: timelineApi.hasTimelineClipboard,
    clipboardKind: timelineApi.clipboardKind,
    hasReaperClipboard: timelineApi.hasReaperClipboard,

    // 检查已导入媒体源文件是否被外部修改或删除
    checkSourceFilesChanged: timelineApi.checkSourceFilesChanged,

    setTransport: timelineApi.setTransport,
    setProjectLength: timelineApi.setProjectLength,
};
