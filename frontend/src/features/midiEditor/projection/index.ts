/**
 * MIDI 投影层的桶文件（只 re-export，不含逻辑）。
 *
 * 三个模块各回答一个问题，且**只有它**能回答：
 *
 * | 模块 | 回答 | 不变量 |
 * |---|---|---|
 * | `pitchLattice` | 音高落在哪一行、那一行的块有多高 | I41 / I42 / I43 / I50 |
 * | `previewWindow` | 时间落在哪一列、一列多宽 | I44 / I45 |
 * | `lodHysteresis` | 这一次该逐枚画 / 栅格 / 轮廓 | I46 |
 */
export {
    absolutePitchRange,
    resolvePitchLattice,
    resolveViewportPitchLattice,
    type PitchAxisMode,
    type PitchAxisSpec,
    type PitchLattice,
} from "./pitchLattice";
export {
    MIDI_PREVIEW_MAX_COLUMNS,
    MIDI_PREVIEW_OVERSCAN_PX,
    columnToLocalPx,
    localPxToColumn,
    resolvePreviewWindow,
    type PreviewWindow,
} from "./previewWindow";
export {
    MIDI_PREVIEW_LOD_BLOCKS_ENTER,
    MIDI_PREVIEW_LOD_BLOCKS_EXIT,
    MIDI_PREVIEW_LOD_PROFILE_ENTER_COLUMNS,
    MIDI_PREVIEW_LOD_PROFILE_EXIT_COLUMNS,
    resolvePreviewLod,
    type PreviewLodMode,
} from "./lodHysteresis";
