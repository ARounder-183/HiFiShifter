import type {
    ParamFramesPayload,
    PitchMidiExportPreviewPayload,
    PitchMidiExportRequest,
    PitchMidiExportResultPayload,
    PitchMidiExportTrack,
    ProcessorParamDescriptor,
    StaticParamValuePayload,
    TimelineResult,
} from "../../types/api";

import type { MidiBakeRequestPayload } from "../../features/midiEditor/pitchSourceBake";
import { invoke } from "../invoke";
import {
    decodeParamFramesFromBase64,
    paramFramesBinaryToArrays,
} from "../../components/layout/pianoRoll/paramFramesBinaryCodec";

/**
 * 空编辑器**第一次写入**的内容：与创建命令一起落地。
 *
 * 【为什么内容跟着创建命令走】它是**一个**用户动作（"画下第一枚音符"）。拆成
 * "建片段 + 写音符"两条命令，操作记录里就会出现两条撤销 —— 而用户只按了一次鼠标。
 */
export interface MidiTakeInit {
    readonly notes: Record<string, unknown>[];
    readonly expression: Record<string, unknown>[];
}

/** 新建 MIDI 片段 / item 的请求。 */
export interface MidiCreateRequest {
    readonly trackId: string | null;
    readonly startSec: number;
    readonly lengthSec: number;
    readonly name: string;
    readonly pitchSource?: boolean;
    /** 第一笔内容（空编辑器物化时给出）。 */
    readonly init?: MidiTakeInit;
}

/**
 * 新建 MIDI 片段的回包。
 *
 * 四个字段各自回答一个问题：**建到哪**（`clipId` / `takeId`）、**内容是什么**
 * （`snapshot`，与 `getMidiTake` 同形）、**时间线怎么变**（作用域 `payload`）。
 * 前端因此不需要 `fetchTimeline`、不需要轮询 `getMidiTake`、不需要按名字找片段。
 */
export interface MidiCreateResult {
    readonly ok: boolean;
    readonly error?: string;
    readonly clipId?: string;
    readonly takeId?: string;
    readonly snapshot?: Record<string, unknown>;
    readonly payload?: TimelineResult;
}

export const paramsApi = {
    /**
     * 取参数曲线段。
     *
     * `binary=true` 时后端把 orig/edit 编码成 Base64 二进制（见
     * `pianoRoll/paramFramesBinaryCodec.ts`），返回体里 `orig`/`edit` 为空数组、
     * `binary` 为编码串。相比 JSON number[] 体积约缩小 4 倍，解析不再阻塞主线程。
     *
     * 默认开启二进制：调用方拿到的 payload 已带解码后的 `orig`/`edit`。
     */
    getParamFrames: (
        trackId: string,
        param: string,
        startFrame: number,
        frameCount: number,
        stride?: number,
        binary = true,
        withSentinel = false,
    ) =>
        invoke<ParamFramesPayload>(
            "get_param_frames",
            trackId,
            param,
            startFrame,
            frameCount,
            stride,
            binary,
            withSentinel,
        ).then((res) => {
            // 在 API 层统一解码：调用方拿到的 payload 与二进制模式开启前结构一致，
            // 六处取数点无需感知传输格式。
            const encoded = res?.binary;
            if (!res || !encoded) return res;
            const decoded = decodeParamFramesFromBase64(encoded);
            if (!decoded) return res; // 解码失败 → 回退空数组，调用方按 not-ok 处理
            const { orig, edit, edited } = paramFramesBinaryToArrays(decoded);
            return { ...res, orig, edit, edited, binary: undefined };
        }),

    /**
     * 写参数曲线。
     *
     * `present` 是**显式编辑位图**：`present[i] === false` 的帧回到基线（不是"写一个
     * 等于基线的值"）。它现在是**必填**参数 —— 旧实现给了默认值 `all true`，于是任何
     * 新调用点只要忘了传，整段窗口里"用户没碰过的帧"都会被烘成硬编辑，之后分析更新 /
     * 几何变化都不再跟随基线。必填让每个调用点都必须表态。
     */
    setParamFrames: (
        trackId: string,
        param: string,
        startFrame: number,
        values: number[],
        checkpoint: boolean | undefined,
        present: boolean[],
    ) =>
        invoke<{ ok: boolean; authority_revision?: number }>(
            "set_param_frames",
            trackId,
            param,
            startFrame,
            values,
            checkpoint,
            present,
        ),

    /**
     * 把「参数编辑器边缘拉伸」带来的选区变化登记到**当前那一步**历史记录上。
     *
     * 必须在曲线回写（`set_param_frames`，首块打检查点）成功之后调用：后端据此
     * 把快照挂在刚产生的那一步上，撤销/重做该步时随载荷带回
     * （`param_selection_restore`）—— 前端因此不需要按撤销深度推断"我这一步是
     * 第几步"（那条路会因镜像滞后 / 分支裁剪而错位，见 state.rs 的说明）。
     *
     * 每一对是 `[startFrame, frameCount]`（**帧**单位，与选区的内部单位一致）。
     *
     * 后端只接受「参数曲线」步；写入被抑制等情况下返回 `ok = false`（忽略即可）。
     */
    recordParamSelectionStep: (before: [number, number][], after: [number, number][]) =>
        invoke<{ ok: boolean; reason?: string }>("record_param_selection_step", before, after),

    restoreParamFrames: (
        trackId: string,
        param: string,
        startFrame: number,
        frameCount: number,
        checkpoint?: boolean,
    ) =>
        invoke<{ ok: boolean }>(
            "restore_param_frames",
            trackId,
            param,
            startFrame,
            frameCount,
            checkpoint,
        ),

    /**
     * 音量 ↔ 动态 曲线互转（后端单事务）。
     *
     * 换算（基线补偿）与源参数归位都在后端完成：逐帧基线与曲线存在性只有
     * 后端权威，前端不做任何算术。`ranges` 为参数编辑器的多选区。
     * 原声基线分析未就绪时返回 `{ ok: false, reason: "analysis_pending" }`。
     */
    convertMixParam: (
        trackId: string,
        from: "volume" | "dyn",
        ranges: Array<{ startFrame: number; frameCount: number }>,
    ) =>
        invoke<{
            ok: boolean;
            reason?: string;
            convertedFrames?: number;
            skippedFrames?: number;
        }>("convert_mix_param", trackId, from, ranges),

    /**
     * "锁定参数线"：剪辑拉伸后把旧范围内的参数曲线时域映射到新范围。
     *
     * 由后端一次性完成 pitch（用户编辑过时）/ tension / 所有已存在的自动化
     * 曲线的批量映射与旧范围恢复——曲线清单只能由后端枚举，前端旧实现只
     * 覆盖 pitch+tension，导致其余参数线在拉伸后遗留在旧位置。
     */
    stretchTrackLinkedParams: (
        trackId: string,
        mappings: Array<{
            oldStartSec: number;
            oldLengthSec: number;
            newStartSec: number;
            newLengthSec: number;
        }>,
        checkpoint?: boolean,
    ) => invoke<{ ok: boolean }>("stretch_track_linked_params", trackId, mappings, checkpoint),

    /**
     * 按 clip id 读取源音高曲线。
     *
     * 独立窗口的 session 快照不含 clipPitchCurves；参数编辑器晚打开时通过这里
     * 补一次，避免“显示 Clip 音高参考线”永久空白。
     */
    getClipPitchData: (clipIds: string[]) =>
        invoke<{
            ok: boolean;
            payloads?: Array<{
                clip_id: string;
                curve_start_sec: number;
                /** 这条曲线描述的是哪一段源（源域秒）；旧后端没有。 */
                source_window_sec?: [number, number];
                midi_curve: number[];
                frame_period_ms: number;
                /** 生成这条曲线时的几何指纹（与推送通道同一个算法）；旧后端没有。 */
                geometry_key?: number;
                /** 推送序号（会话内单调）；旧后端没有。 */
                emit_seq?: number;
            }>;
            /** 这次请求里没能给出曲线的 clip（不存在 / 还没算完 / 超出预算）。 */
            missing?: string[];
        }>("get_clip_pitch_data", clipIds),

    getStaticParam: (trackId: string, param: string) =>
        invoke<StaticParamValuePayload>("get_static_param", trackId, param),

    setStaticParam: (trackId: string, param: string, value: number, checkpoint?: boolean) =>
        invoke<{ ok: boolean }>("set_static_param", trackId, param, value, checkpoint),

    /**
     * 粘贴 VocalShifter 剪贴板。
     * `selectionRanges` 为参数编辑器的多选区（每段 startFrame/frameCount）：
     * 后端把数据对齐到**首段起点**，且只写入落在任一段内的帧（断层不填充）。
     */
    pasteVocalShifterClipboard: (
        selectionRanges?: Array<{ startFrame: number; frameCount: number }>,
        activeParam?: string,
    ) =>
        invoke<{ ok: boolean; error?: string; updated?: number }>(
            "paste_vocalshifter_clipboard",
            selectionRanges,
            activeParam,
        ),

    pasteReaperClipboard: (selectionStartFrame?: number, selectionMaxFrames?: number) =>
        invoke<
            TimelineResult & {
                ok: boolean;
                error?: string;
                skipped_files?: string[];
            }
        >("paste_reaper_clipboard", selectionStartFrame, selectionMaxFrames),

    getProcessorParams: (algo: string) =>
        invoke<ProcessorParamDescriptor[]>("get_processor_params", algo),

    getMidiTracks: (midiPath: string, clipboardGuid?: string) =>
        invoke<{
            ok: boolean;
            error?: string;
            tracks?: Array<{
                index: number;
                name: string;
                note_count: number;
                min_note: number;
                max_note: number;
            }>;
            initial_bpm?: number;
            has_bpm?: boolean;
            has_time_signature?: boolean;
            has_key_signature?: boolean;
            tempo_point_count?: number;
            time_signature_count?: number;
            key_signature_count?: number;
        }>("get_midi_tracks", midiPath, clipboardGuid ?? null),

    readMidiClipboardToMemory: () =>
        invoke<{
            ok: boolean;
            error?: string;
            guid?: string;
            tracks?: Array<{
                index: number;
                name: string;
                note_count: number;
                min_note: number;
                max_note: number;
            }>;
            initial_bpm?: number;
            has_bpm?: boolean;
            has_time_signature?: boolean;
            has_key_signature?: boolean;
            tempo_point_count?: number;
            time_signature_count?: number;
            key_signature_count?: number;
        }>("read_midi_clipboard_to_memory"),

    /**
     * 导入 MIDI 到参数线（pitch）。
     * `selectionRanges` 为参数编辑器多选区（每段 startFrame/frameCount）：
     * 音符对齐首段起点，且只写入落在任一段内的帧（断层保持原值）。
     */
    importMidiToPitch: (
        midiPath: string,
        trackIndices: number[],
        selectionRanges?: Array<{ startFrame: number; frameCount: number }>,
        fillGaps?: boolean,
        noteBpmMode?: string,
        specifiedBpm?: number,
        importMidiBpmAsProject?: boolean,
        clipboardGuid?: string,
        closeLeadingGap?: boolean,
    ) =>
        invoke<{
            ok: boolean;
            error?: string;
            notes_imported?: number;
            frames_touched?: number;
        }>(
            "import_midi_to_pitch",
            midiPath,
            trackIndices,
            selectionRanges,
            fillGaps,
            noteBpmMode,
            specifiedBpm,
            importMidiBpmAsProject,
            clipboardGuid ?? null,
            closeLeadingGap,
        ),

    /**
     * 一个 MIDI 文件的**摘要**（拖放伪影只需要跨度，不要整份音符）。
     *
     * 与 `import_midi_as_clip` 共用同一个解析器与同一条长度定义：
     * `durationSec` = 内容跨度（导入默认 `closeLeadingGap`），因此伪影的宽度
     * 就是片段落地之后的宽度。
     */
    readMidiFileSummary: (midiPath: string, fallbackBpm?: number) =>
        invoke<{
            ok: boolean;
            error?: string;
            contentStartSec?: number;
            contentEndSec?: number;
            durationSec?: number;
            trackCount?: number;
            noteCount?: number;
            initialBpm?: number;
        }>("read_midi_file_summary", midiPath, fallbackBpm ?? null),

    importMidiAsClip: (
        midiPath: string,
        trackIndices: number[],
        trackId?: string,
        startSec?: number,
        fillGaps?: boolean,
        multiTrackMerge?: boolean,
        noteBpmMode?: string,
        specifiedBpm?: number,
        importMidiBpmAsProject?: boolean,
        clipboardGuid?: string,
        closeLeadingGap?: boolean,
        importMidiAsTempoMap?: boolean,
        importMidiTempo?: boolean,
        importMidiTimeSignature?: boolean,
        importMidiKeySignature?: boolean,
    ) =>
        invoke<TimelineResult & { ok: boolean; error?: string }>(
            "import_midi_as_clip",
            midiPath,
            trackIndices,
            trackId,
            startSec,
            fillGaps,
            multiTrackMerge,
            noteBpmMode,
            specifiedBpm,
            importMidiBpmAsProject,
            clipboardGuid ?? null,
            closeLeadingGap,
            importMidiAsTempoMap,
            importMidiTempo,
            importMidiTimeSignature,
            importMidiKeySignature,
        ),

    importMidiAsTake: (
        midiPath: string,
        trackIndices: number[],
        trackId?: string,
        startSec?: number,
        multiTrackMerge?: boolean,
        noteBpmMode?: string,
        specifiedBpm?: number,
        importMidiBpmAsProject?: boolean,
        clipboardGuid?: string,
        closeLeadingGap?: boolean,
        midiPitchSource?: boolean,
        importMidiAsTempoMap?: boolean,
        importMidiTempo?: boolean,
        importMidiTimeSignature?: boolean,
        importMidiKeySignature?: boolean,
    ) =>
        invoke<TimelineResult & { ok: boolean; error?: string }>(
            "import_midi_as_take",
            midiPath,
            trackIndices,
            trackId,
            startSec,
            multiTrackMerge,
            noteBpmMode,
            specifiedBpm,
            importMidiBpmAsProject,
            clipboardGuid ?? null,
            closeLeadingGap,
            midiPitchSource,
            importMidiAsTempoMap,
            importMidiTempo,
            importMidiTimeSignature,
            importMidiKeySignature,
        ),

    importMidiAsHostTake: (
        midiPath: string,
        trackIndices: number[],
        trackId?: string,
        startSec?: number,
        multiTrackMerge?: boolean,
        noteBpmMode?: string,
        specifiedBpm?: number,
        importMidiBpmAsProject?: boolean,
        clipboardGuid?: string,
        closeLeadingGap?: boolean,
        midiPitchSource?: boolean,
        importMidiAsTempoMap?: boolean,
        importMidiTempo?: boolean,
        importMidiTimeSignature?: boolean,
        importMidiKeySignature?: boolean,
    ) =>
        invoke<TimelineResult & { ok: boolean; error?: string; imported_clip_id?: string }>(
            "import_midi_as_host_take",
            midiPath,
            trackIndices,
            trackId,
            startSec,
            multiTrackMerge,
            noteBpmMode,
            specifiedBpm,
            importMidiBpmAsProject,
            clipboardGuid ?? null,
            closeLeadingGap,
            midiPitchSource,
            importMidiAsTempoMap,
            importMidiTempo,
            importMidiTimeSignature,
            importMidiKeySignature,
        ),

    replaceMidiAsHostTake: (
        clipId: string,
        midiPath: string,
        trackIndices: number[],
        clipboardGuid?: string,
        noteBpmMode?: string,
        specifiedBpm?: number,
        importBpmAsProject?: boolean,
        closeLeadingGap?: boolean,
    ) =>
        invoke<TimelineResult & { ok: boolean; error?: string }>(
            "replace_midi_host_take",
            clipId,
            midiPath,
            trackIndices,
            clipboardGuid ?? null,
            noteBpmMode,
            specifiedBpm,
            importBpmAsProject,
            closeLeadingGap,
        ),

    replaceMidiClipData: (
        clipId: string,
        midiPath: string,
        trackIndices: number[],
        fillGaps?: boolean,
        noteBpmMode?: string,
        specifiedBpm?: number,
        importMidiBpmAsProject?: boolean,
        clipboardGuid?: string,
        closeLeadingGap?: boolean,
    ) =>
        invoke<TimelineResult & { ok: boolean; error?: string }>(
            "replace_midi_clip_data",
            clipId,
            midiPath,
            trackIndices,
            fillGaps,
            noteBpmMode,
            specifiedBpm,
            importMidiBpmAsProject,
            clipboardGuid ?? null,
            closeLeadingGap,
        ),

    /**
     * 设置 / 取消一条 MIDI Take 的**音高来源**（I20）。
     *
     * `null` = 关掉来源；内容一个音符都不动。
     *
     * 【为什么合成一条命令】"打开来源 + 选好掩码与压平方式"是一次用户操作，必须
     * 落成一个撤销单元；分成两条命令会出现"来源已经打开、掩码还没写"的中间态，
     * 而那个中间态会被一次装配看见。
     */
    setMidiPitchSource: (
        clipId: string,
        takeId: string | null,
        /**
         * **补丁**：只写传入的字段。
         *
         * `enabled` 只翻开关（规则原样保留），`options` 只改规则（开关不变）。
         * 旧形状"传 null 表示关闭"已被删除 —— 它把"关闭"与"忘掉规则"绑成一次写入。
         */
        update: {
            enabled?: boolean;
            options?: { channels: number; flatten: "highest" | "lowest"; fill_gaps: boolean };
        },
        /**
         * 只让这些音符参与派生（其余静音）。
         *
         * 【为什么与来源同一条命令】一次菜单点击 = 一个撤销步。分开两次 IPC 会留下
         * "来源已开、其余音符还没静音"的中间态，而那一刻派生线是整条 take 的。
         */
        keepIndices?: readonly number[],
        /** 内容哈希 CAS：菜单打开之后内容被改过就拒绝（否则会静音错音符）。 */
        expectedContentHash?: string,
    ) =>
        invoke<TimelineResult & { ok: boolean; error?: string }>(
            "set_midi_pitch_source",
            clipId,
            takeId,
            update,
            keepIndices,
            expectedContentHash,
        ),

    /**
     * 把**另一条片段**的一条 take 挂成本片段的音高参考（独立 App 的「取自」）。
     *
     * 【为什么不是"复制一份音符"】复制之后改源不再联动，而用户以为它们是一份数据。
     * 这一条写的是**目标 take 自己**（音频 + MIDI 同一 take，与 ARA 同构，I707）：
     * 不新建片段、不新建轨道、不新建 take。
     *
     * 【为什么规则要一起传】用户可能已经调过通道掩码与压平方式；换一条来源不该
     * 把它重置成出厂默认。
     */
    attachMidiPitchSource: (
        clipId: string,
        sourceClipId: string,
        /** **源**片段的 take；`null` = 源片段的 active take。目标 take 由后端取 active。 */
        takeId: string | null,
        /** 必须显式传：省略会在后端重置为默认规则（见 invoke.ts 的说明）。 */
        options: { channels: number; flatten: "highest" | "lowest"; fill_gaps: boolean },
    ) =>
        invoke<TimelineResult & { ok: boolean; error?: string }>(
            "attach_midi_pitch_source",
            clipId,
            sourceClipId,
            takeId,
            options ?? null,
        ),

    setMidiPreview: (
        clipId: string,
        takeId: string | null,
        enabled: boolean,
        gainDb?: number,
        timbre?: string,
        polyphony?: number,
        channels?: number,
    ) =>
        invoke<TimelineResult & { ok: boolean; error?: string }>(
            "set_midi_preview",
            clipId,
            takeId,
            enabled,
            gainDb,
            timbre,
            polyphony,
            channels,
        ),

    /**
     * 读一个 MIDI **文件**，解析成可并入当前 take 的音符（不写时间线）。
     *
     * 【为什么与 `pasteMidiNotes` 分开】后者读系统剪贴板，要求用户先在别处
     * "复制为 MIDI 文件"；"把这个 .mid 的第二段并进来"没有入口。
     */
    readMidiFileNotes: (path: string, fallbackBpm?: number) =>
        invoke<{ ok: boolean; error?: string; data?: Record<string, unknown> }>(
            "read_midi_file_notes",
            path,
            fallbackBpm,
        ),

    /**
     * 把音高来源烘焙成一条独立片段。
     *
     * 【为什么是一条命令】建片段 + 建轨道 + 写内容必须落在**一个** checkpoint 里；
     * 拆成多次 IPC 就变成多个撤销步。
     */
    bakeMidiPitchSource: (request: MidiBakeRequestPayload) =>
        invoke<TimelineResult & { ok: boolean; error?: string }>("bake_midi_pitch_source", request),

    /**
     * 导出某个 MIDI Take。
     *
     * `noteIndices` 省略 = 整条；给了 = 只导出这些下标（"导出选中"）。
     */
    exportMidiTake: (clipId: string, outputPath: string, noteIndices?: readonly number[]) =>
        invoke<{ ok: boolean; error?: string; path?: string }>(
            "export_midi_take",
            clipId,
            outputPath,
            noteIndices ?? null,
        ),

    /**
     * 在宿主自己的 MIDI 编辑器里打开这条 item（插件模式专用）。
     *
     * 宿主 MIDI 里有一部分语义（MPE、articulation、item 级量化、take FX 链）
     * 不在 HiFiShifter 的模型里；这条命令是"回到宿主改"的出口。
     */
    openHostMidiEditor: (clipId: string) =>
        invoke<{ ok: boolean; error?: string }>("open_host_midi_editor", clipId),

    /**
     * 把一条 MIDI Take 以 Standard MIDI File 写进系统剪贴板。
     *
     * 与 exportMidiTake 共用同一份编码器（内核 build_midi_take_bytes），
     * 所以"导出 .mid"和"复制到 DAW"的字节完全一致。
     */
    copyMidiTake: (clipId: string, takeId?: string | null) =>
        invoke<{ ok: boolean; error?: string; bytes?: number; notes?: number }>(
            "copy_midi_take",
            clipId,
            takeId ?? null,
        ),

    copyMidiNotes: (clipId: string, takeId: string | null, indices: readonly number[]) =>
        invoke<{ ok: boolean; error?: string; bytes?: number; notes?: number }>(
            "copy_midi_notes",
            clipId,
            takeId,
            indices,
        ),

    pasteMidiNotes: (fallbackBpm?: number | null) =>
        invoke<{ ok: boolean; error?: string; data?: Record<string, unknown> }>(
            "paste_midi_notes",
            fallbackBpm ?? null,
        ),

    getMidiTake: (clipId: string, takeId?: string | null) =>
        invoke<{
            ok: boolean;
            error?: string;
            snapshot?: {
                clipId: string;
                takeId: string;
                role: "midi_take" | "pitch_reference";
                contentHash: string;
                data: Record<string, unknown>;
            };
        }>("get_midi_take", clipId, takeId ?? null),

    /**
     * 提交一次 MIDI 编辑。
     *
     * 【三种回包】
     * - 成功：`data` + `contentHash` + `snapshot`（整份回读），以及**作用域**
     *   `payload`（只描述被写的这一条片段，其余由前端按 id 合并）；
     * - 成功但没有载荷（插件宿主）：只有 `data` + `contentHash`，前端退回节流刷新；
     * - **冲突**：`ok:false, error:"midi_take_conflict", snapshot` —— 那是一份与
     *   `getMidiTake` 同形的快照，前端直接应用即可，不必再往返一次。冲突是
     *   **用户可恢复**状态，不是命令失败（失败才走 `BackendInvokeError`）。
     */
    editMidiTake: (clipId: string, takeId: string | null, patch: Record<string, unknown>) =>
        invoke<{
            ok: boolean;
            error?: string;
            data?: Record<string, unknown>;
            contentHash?: string;
            expressionRoundTrip?: "full" | "notesAndControllersOnly";
            payload?: TimelineResult;
            snapshot?: {
                clipId: string;
                takeId: string;
                role: "midi_take" | "pitch_reference";
                contentHash: string;
                expressionRoundTrip?: "full" | "notesAndControllersOnly";
                data: Record<string, unknown>;
            };
        }>("edit_midi_take", clipId, takeId, patch),

    /**
     * 新建 MIDI 片段。
     *
     * 【为什么收**一个对象**而不是五个位置参数】`init` 是这一轮新增的第六个字段，
     * 而位置参数加到第六个时，调用点读起来已经是一串没有名字的字面量（谁记得第五个
     * 是 `pitchSource` 还是 `init`）。对象形状让"这次要建什么"自带字段名，
     * 也让后续再加字段不破坏任何调用点。
     */
    createMidiClip: (request: MidiCreateRequest) =>
        invoke<MidiCreateResult>("create_midi_clip", request),

    /**
     * 在宿主（插件模式）里新建 MIDI item。
     *
     * 回包带 `imported_clip_id`：那是"刚建出来的那一条"的**唯一**身份。
     * 曾经这里只声明 `{ ok, error }`，于是调用方只能靠"名字 + 起点"去时间线里
     * 猜 —— 猜错就会把用户的编辑写进一条同名的旧片段。
     */
    createMidiItem: (request: MidiCreateRequest) =>
        invoke<{
            ok: boolean;
            error?: string;
            imported_clip_id?: string;
            imported_item?: string;
        }>("create_midi_item", request),

    replaceMidiTake: (payload: {
        clipId: string;
        midiPath: string;
        trackIndices: number[];
        noteBpmMode?: string;
        specifiedBpm?: number;
        importMidiBpmAsProject?: boolean;
        clipboardGuid?: string;
        closeLeadingGap?: boolean;
        multiTrackMerge?: boolean;
    }) =>
        invoke<TimelineResult & { ok: boolean; error?: string }>(
            "replace_midi_take",
            payload.clipId,
            payload.midiPath,
            payload.trackIndices,
            payload.noteBpmMode,
            payload.specifiedBpm,
            payload.importMidiBpmAsProject,
            payload.clipboardGuid ?? null,
            payload.closeLeadingGap,
            payload.multiTrackMerge,
        ),

    /**
     * 把一条 MIDI 片段按**原始文件里的轨道**拆成多条。
     *
     * 「按轨道」的权威是源文件，而不是片段里合并后的音符：一次多轨合并导入之后，
     * 音符已经没有"来自第几条轨道"的标记。片段保留了 `midiSourcePath`（见
     * `MidiTakeData::source_path`），后端据此重读文件 —— 与导入时同一份解析器，
     * 因此拆分结果与"当初不合并、直接导入"逐字相同。
     */
    splitMidiClipTracks: (clipId: string, trackIndices: number[]) =>
        invoke<TimelineResult & { ok: boolean; error?: string }>(
            "split_midi_clip_tracks",
            clipId,
            trackIndices,
        ),

    exportPitchToMidi: (request: PitchMidiExportRequest) =>
        invoke<PitchMidiExportResultPayload>("export_pitch_to_midi", request),

    /** 只读预览：返回音频覆盖 / GAME 窗口预计，不跑 FCPE 或 GAME。 */
    previewPitchMidiExport: (tracks: PitchMidiExportTrack[]) =>
        invoke<PitchMidiExportPreviewPayload>("preview_pitch_midi_export", { tracks }),
};
