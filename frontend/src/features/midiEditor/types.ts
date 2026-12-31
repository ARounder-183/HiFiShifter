import {
    normalizeMidiPitchReference,
    normalizePitchSourceState,
    type MidiPitchReferenceInfo,
    type MidiPitchSourceState,
} from "./pitchSource";
import { clampMidiChannel, clampNoteVelocity, clampPitchValue } from "./clamps";

export interface MidiNote {
    startSec: number;
    endSec: number;
    note: number;
    velocity: number;
    channel: number;
    muted: boolean;
    releaseVelocity: number;
}
export type MidiExpressionKind =
    | { type: "control_change"; channel: number; controller: number; value: number }
    | { type: "pitch_bend"; channel: number; value: number }
    | { type: "program_change"; channel: number; program: number }
    | { type: "channel_aftertouch"; channel: number; value: number }
    | { type: "poly_aftertouch"; channel: number; key: number; value: number }
    | { type: "sys_ex"; data: number[] }
    | { type: "meta"; kind: number; data: number[] }
    /**
     * 宿主事件表里无法语义化、但必须**逐字节原样写回**的 message。
     *
     * 【为什么前端也要有这一支】后端从这一轮起把"读不懂的 message"保存成
     * `Raw { data }`，而不是丢掉（见 `midi_event_table.rs`）。前端若不认识
     * `"raw"`，它在写回前的去重/排序里就会落进"没有键"的分支 —— 同一时刻的
     * 两条未知消息会被合并成一条，用户看到的是"宿主里的一段私有状态自己没了"。
     */
    | { type: "raw"; data: number[] };
export interface MidiExpressionEvent {
    timeSec: number;
    kind: MidiExpressionKind;
}
export interface MidiTempoEvent {
    timeSec: number;
    bpm: number;
}
export interface MidiTimeSignatureEvent {
    timeSec: number;
    numerator: number;
    denominator: number;
}
export interface MidiKeySignatureEvent {
    timeSec: number;
    sharpsFlats: number;
    minor: boolean;
}
export interface MidiPreviewSettings {
    enabled: boolean;
    gainDb: number;
    timbre: "soft_sine" | "triangle" | "saw";
    polyphony: number;
    /** 试听通道掩码：bit i 置位 = 通道 i 参与试听。0xFFFF = 全开。 */
    channels: number;
}
export interface MidiTakeData {
    /**
     * 音高来源（`null` = 只是音符内容）。派生规则，**不是**内容。
     *
     * 【为什么不叫 role】角色是互斥的：一条 take 要么是内容、要么是参考。而
     * "这条贝斯既是我要编辑的 MIDI，也是人声音高线的来源"是最常见的需求。
     */
    pitchSource: MidiPitchSourceState;
    notes: MidiNote[];
    expression: MidiExpressionEvent[];
    lengthSec: number;
    sourceBpm: number;
    ticksPerBeat: number;
    pitchBendRanges: number[];
    tempoMap: MidiTempoEvent[];
    timeSignatures: MidiTimeSignatureEvent[];
    keySignatures: MidiKeySignatureEvent[];
    name: string;
    preview: MidiPreviewSettings;
}
/**
 * 控制器事件能否**无损**写回宿主。
 *
 * `notesAndControllersOnly` = 这条 take 里含 sys_ex / meta，宿主写回会丢事件，
 * 因此控制器行只读（见 `midi_lane_roundtrip_partial`）。
 */
export type ExpressionRoundTrip = "full" | "notesAndControllersOnly";
export interface MidiTakeSnapshot {
    clipId: string;
    takeId: string;
    /** 音高来源状态（开关 + 规则）。 */
    pitchSource: MidiPitchSourceState;
    /**
     * 「取自 MIDI 片段」的出处（只有 id；显示名由 Clip 投影解析）。
     *
     * 【为什么在快照里】重读判据要比较 store 与屏幕上的派生状态 —— 出处与开关 /
     * 规则一样不是内容，不进哈希。`null` = 音高线来自自己的音符。
     */
    pitchReference?: MidiPitchReferenceInfo | null;
    /**
     * 已经压平的派生行。
     *
     * 【为什么由后端给】卷帘要画派生线、设置对话框要预览、时间轴要画曲线，
     * 三处都要同一份结果。内核算一次（唯一一份 flatten 实现），前端拿现成的。
     */
    pitchSourceNotes: MidiNote[];
    contentHash: string;
    /** 缺省按 `full` 处理：独立 App 与旧后端都不返回这个字段。 */
    expressionRoundTrip: ExpressionRoundTrip;
    data: MidiTakeData;
}
/**
 * 一条编辑补丁操作。
 *
 * 【键名契约】`type` 是 snake_case（serde 的 `rename_all` 作用在**变体名**上），
 * 变体自身的字段是 camelCase（serde 的 `rename_all_fields`）。两个名字空间由两个
 * 不同的属性控制，少写后者时**只有字段名含下划线的那一个变体**会坏 —— 历史上
 * 正是 `set_length` 发 `lengthSec` 而后端要 `length_sec`，于是"改内容长度完全
 * 没反应"。契约由 `midiEditOp.contract.test.ts`（前端）与
 * `tests/midi_edit_op_json.rs`（后端）两侧同时钉住。
 *
 * `notes` / `expression` 里的**载荷**是后端结构体形状（`start_sec` / `time_sec`），
 * 由 `toBackendNote` / `toBackendExpression` 换算，与上面的键名规则无关。
 */
export type MidiEditOp =
    | { type: "insert_notes"; notes: Record<string, unknown>[] }
    | { type: "remove_notes"; indices: number[] }
    | { type: "update_notes"; updates: Array<{ index: number; note: Record<string, unknown> }> }
    | { type: "replace_notes"; notes: Record<string, unknown>[] }
    | { type: "set_expression"; expression: Record<string, unknown>[] }
    | { type: "set_length"; lengthSec: number }
    | { type: "set_name"; name: string };
/**
 * 这一步编辑的**语义种类**（只影响撤销列表的名字，不参与编辑本身）。
 *
 * 【为什么由前端标注】后端从 op 反推不出来：量化、移调、连奏、人性化、时值伸缩
 * 发出去的都是 `replace_notes`，形状一模一样。只有发起命令的那一层知道
 * "我刚才做的是量化"。
 *
 * 取值与内核 `MidiEditStep` 的 `snake_case` 序列化名逐字对应
 * （`midi_edit.rs`）—— 拼错会让后端拒绝整份 patch，因此由
 * `midiEditStep.contract.test.ts` 与 Rust 侧的单测两侧同时钉住。
 */
export type MidiEditStep =
    "notes" | "velocity" | "expression" | "transform" | "quantize" | "pitch_source";

export interface MidiEditPatch {
    expectedHash: string;
    ops: MidiEditOp[];
    /**
     * 这一步的种类。
     *
     * 省略（而不是 `null`）= 未标注：后端按 `notes` 记账，与加入这个字段之前
     * 的行为完全一致。这也是"老前端仍能写"的兼容口径。
     */
    step?: MidiEditStep;
}

const num = (value: unknown, fallback: number): number =>
    typeof value === "number" && Number.isFinite(value) ? value : fallback;
const rec = (value: unknown): Record<string, unknown> =>
    value && typeof value === "object" ? (value as Record<string, unknown>) : {};

function normalizeNote(raw: Record<string, unknown>): MidiNote {
    return {
        startSec: num(raw.start_sec ?? raw.startSec, 0),
        endSec: num(raw.end_sec ?? raw.endSec, 0.1),
        note: num(raw.note, 60),
        velocity: clampNoteVelocity(num(raw.velocity, 100)),
        channel: clampMidiChannel(num(raw.channel, 0)),
        muted: raw.muted === true,
        // 释放力度是**音符力度**的同域字段（0..127），走同一个夹取。
        releaseVelocity: clampNoteVelocity(num(raw.release_velocity ?? raw.releaseVelocity, 0)),
    };
}

function normalizeExpression(raw: Record<string, unknown>): MidiExpressionEvent | null {
    const kind = rec(raw.kind);
    const type = String(kind.type ?? "");
    const timeSec = num(raw.time_sec ?? raw.timeSec, 0);
    switch (type) {
        case "control_change":
            return {
                timeSec,
                kind: {
                    type,
                    channel: num(kind.channel, 0),
                    controller: num(kind.controller, 0),
                    value: num(kind.value, 0),
                },
            };
        case "pitch_bend":
            return {
                timeSec,
                kind: { type, channel: num(kind.channel, 0), value: num(kind.value, 0) },
            };
        case "program_change":
            return {
                timeSec,
                kind: { type, channel: num(kind.channel, 0), program: num(kind.program, 0) },
            };
        case "channel_aftertouch":
            return {
                timeSec,
                kind: { type, channel: num(kind.channel, 0), value: num(kind.value, 0) },
            };
        case "poly_aftertouch":
            return {
                timeSec,
                kind: {
                    type,
                    channel: num(kind.channel, 0),
                    key: num(kind.key, 0),
                    value: num(kind.value, 0),
                },
            };
        case "sys_ex":
            return {
                timeSec,
                kind: { type, data: Array.isArray(kind.data) ? kind.data.map(Number) : [] },
            };
        case "meta":
            return {
                timeSec,
                kind: {
                    type,
                    kind: num(kind.kind, 0),
                    data: Array.isArray(kind.data) ? kind.data.map(Number) : [],
                },
            };
        default:
            return null;
    }
}

export function normalizeMidiTakeSnapshot(raw: unknown): MidiTakeSnapshot {
    const value = rec(raw);
    const data = rec(value.data);
    const notes = (Array.isArray(data.notes) ? data.notes : [])
        .map((note) => normalizeNote(rec(note)))
        .sort((a, b) => a.startSec - b.startSec || a.note - b.note || a.channel - b.channel);
    const expression = (Array.isArray(data.expression) ? data.expression : [])
        .map((event) => normalizeExpression(rec(event)))
        .filter((event): event is MidiExpressionEvent => event !== null);
    const preview = rec(data.preview);
    return {
        clipId: String(value.clipId ?? value.clip_id ?? ""),
        takeId: String(value.takeId ?? value.take_id ?? ""),
        pitchSource: normalizePitchSourceState(value.pitchSource ?? value.pitch_source),
        pitchReference: normalizeMidiPitchReference(data.pitch_target ?? data.pitchTarget),
        pitchSourceNotes: (() => {
            const raw = value.pitchSourceNotes ?? value.pitch_source_notes;
            return (Array.isArray(raw) ? raw : [])
                .map((note) => normalizeNote(rec(note)))
                .sort((a, b) => a.startSec - b.startSec || a.note - b.note);
        })(),
        contentHash: String(value.contentHash ?? value.content_hash ?? ""),
        expressionRoundTrip:
            (value.expressionRoundTrip ?? value.expression_round_trip) === "notesAndControllersOnly"
                ? "notesAndControllersOnly"
                : "full",
        data: {
            pitchSource: normalizePitchSourceState(data.pitchSource ?? data.pitch_source),
            notes,
            expression,
            lengthSec: num(
                data.length_sec ?? data.lengthSec,
                notes.reduce((max, note) => Math.max(max, note.endSec), 0),
            ),
            sourceBpm: num(data.source_bpm ?? data.sourceBpm, 0),
            ticksPerBeat: num(data.ticks_per_beat ?? data.ticksPerBeat, 0),
            pitchBendRanges: Array.isArray(data.pitch_bend_ranges)
                ? (data.pitch_bend_ranges as unknown[]).map((entry) => num(entry, 2))
                : Array.from({ length: 16 }, () => 2),
            tempoMap: (Array.isArray(data.tempo_map) ? data.tempo_map : []).map((event) => ({
                timeSec: num(rec(event).time_sec ?? rec(event).timeSec, 0),
                bpm: num(rec(event).bpm, 120),
            })),
            timeSignatures: (Array.isArray(data.time_signatures) ? data.time_signatures : []).map(
                (event) => ({
                    timeSec: num(rec(event).time_sec ?? rec(event).timeSec, 0),
                    numerator: num(rec(event).numerator, 4),
                    denominator: num(rec(event).denominator, 4),
                }),
            ),
            keySignatures: (Array.isArray(data.key_signatures) ? data.key_signatures : []).map(
                (event) => ({
                    timeSec: num(rec(event).time_sec ?? rec(event).timeSec, 0),
                    sharpsFlats: num(rec(event).sharps_flats ?? rec(event).sharpsFlats, 0),
                    minor: rec(event).minor === true,
                }),
            ),
            name: String(data.name ?? "MIDI"),
            preview: {
                enabled: preview.enabled !== false,
                gainDb: num(preview.gain_db ?? preview.gainDb, -12),
                timbre:
                    preview.timbre === "triangle" || preview.timbre === "saw"
                        ? preview.timbre
                        : "soft_sine",
                polyphony: num(preview.polyphony, 32),
                channels: (() => {
                    const raw = num(preview.channels, 0xffff);
                    return Math.max(0, Math.min(0xffff, Math.round(raw)));
                })(),
            },
        },
    };
}

/**
 * 后端音符对象 → 前端音符。
 *
 * 【为什么需要导出版】乐观层要在本地把编辑补丁套用一遍（见
 * `midiEditorState.applyMidiOpsLocally`）。补丁里的音符是后端形状（snake_case），
 * 不换算就直接塞进画布会让所有字段变成 undefined。换算规则必须与快照读取
 * **同一份**（`normalizeNote`），否则「刚画完的音符」与「重读回来的音符」
 * 会在细节上分叉。
 */
export function fromBackendNote(raw: Record<string, unknown>): MidiNote {
    return normalizeNote(raw);
}

export function toBackendNote(note: MidiNote): Record<string, unknown> {
    return {
        start_sec: note.startSec,
        end_sec: note.endSec,
        note: note.note,
        velocity: note.velocity,
        channel: note.channel,
        muted: note.muted,
        release_velocity: note.releaseVelocity,
    };
}

/** 表情事件 → 后端形状（`kind` 的 serde tag 已经是 `type`，原样传）。 */
export function toBackendExpression(event: MidiExpressionEvent): Record<string, unknown> {
    return { time_sec: event.timeSec, kind: event.kind };
}

export function noteName(pitch: number): string {
    const names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
    const safe = Math.round(pitch);
    return `${names[((safe % 12) + 12) % 12]}${Math.floor(safe / 12) - 1}`;
}
export function isBlackKey(pitch: number): boolean {
    return [1, 3, 6, 8, 10].includes(((Math.round(pitch) % 12) + 12) % 12);
}
/*
 * 【这里曾经有 MIDI_NOTE_COLORS / channelColor / velocityAlpha】
 *
 * 16 个硬编码 hex 是按深色底调的：浅色主题下对比度全部不足，且与主题强调色打架
 * （用户改强调色，时间轴与参数编辑器跟着变，只有 MIDI 音符不变）。
 * 现在通道身份由 components/layout/midiEditor/midiEditorColors 的 16 色身份
 * 调色板表达（两套主题同色相、只差明度）；velocityAlpha 从未被使用。
 */
export function clampPitch(pitch: number): number {
    return clampPitchValue(pitch);
}
