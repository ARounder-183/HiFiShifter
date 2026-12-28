import type {
    PhraseIndexEntry,
    PhraseMarks,
    ReviewState,
    ScopedTag,
    TransitionSegment,
    VoicebankManifest,
} from "../features/voicebank/model";

/**
 * mockBackend — 纯浏览器开发模式下的后端替身（仅 dev，仅显式开启）。
 *
 * 【主要内容】
 * 在 `window.pywebview.api` 上安装一套假后端实现：启动路径（运行时信息 / UI 设置 /
 * 时间轴状态 / 播放状态）返回构造好的假工程数据，其余未显式实现的方法由 Proxy
 * 兜底返回 `{ ok: true }`，避免任何一次 invoke 抛错中断启动。
 * `select_clip` / `select_track` 与 `get_timeline_state` 同形：三者都返回全量时间轴
 * 快照，并共享一份模块级的"记住的选中"（选中 clip / 当前轨道）——这是复现
 * 「点空白切轨时选中被后端快照复活」类缺陷的前提。
 *
 * 【作用】
 * 本项目前端依赖 pywebview / Tauri 后端（`services/invoke.ts` 的 pywebview 分支），
 * 直接 `npm run dev` 在浏览器里打开会因 `Python API not available` 而无法进入界面，
 * 使得「改渲染 / 调样式」这类纯前端工作无法在浏览器里快速迭代与截图验证。
 * 本模块提供最小可用的后端替身，让时间轴面板能在浏览器里完整渲染。
 * 已显式实现的方法必须与真实后端的**载荷形状**保持一致：返回 `{ ok: true }` 这类
 * 缺字段的替身会让依赖具体字段的前端分支永不触发，从而把真实缺陷掩盖成"已修好"。
 *
 * 【开启方式】
 * URL 追加 `?mock=1`（`main.tsx` 在 dev 下按该参数动态 import 本模块）。
 *
 * 【与其他模块的关系】
 * - 被 `main.tsx` 动态加载（生产构建完全不打包）。
 * - 依赖契约：`services/invoke.ts` 的 pywebview 分支——`window.pywebview.api[method]`
 *   按**位置参数**调用，返回 Promise。
 *
 * 【边界】
 * 只保证「界面能起来 + 时间轴有内容可看」；不模拟真实音频处理、不模拟文件对话框、
 * 不模拟导出。未实现的方法返回 `{ ok: true }`，调用方若依赖具体字段会走各自的兜底分支。
 */

/** 假工程总时长（秒）。 */
const MOCK_PROJECT_SEC = 120;

/** 假工程 BPM。 */
const MOCK_BPM = 120;

/** 合成参数曲线的中心值（pitch 为 MIDI）。 */
const MOCK_PITCH_CENTER = 72;

/** 轨道配色（与生产默认调色板同量级，便于视觉对比）。 */
const TRACK_COLORS = ["#4b8fd1", "#5fb27a", "#d19a4b", "#c25f8f", "#7a6fd1", "#4bb0b0"];

// ── 假波形数据 ────────────────────────────────────────────────────────
// 波形走 `get_waveform_mipmap_binary` 返回的 Base64 二进制（协议见
// `utils/waveformBinaryCodec`：20B header "WFPK" + min f32[] + max f32[]）。
// 这里按同一协议合成随机但有「音频感」的包络，使浏览器里也能验证波形层的
// 渲染、级别切换与滚动复用。

/** 假波形源采样率（与 clip 的 source_sample_rate 一致）。 */
const MOCK_WAVEFORM_SAMPLE_RATE = 44100;

/** 假波形源时长（秒）：覆盖最长 clip。 */
const MOCK_WAVEFORM_DURATION_SEC = 30;

/**
 * 三个 mipmap 级别的除数因子。
 *
 * 与 `waveformMipmapStore` 的级别阈值对齐（`SPP_THRESHOLDS = [512, 1024]`，
 * `spp = sampleRate / pxPerSec`）：默认缩放下 spp ≈ 300–450 → 命中 L0，
 * 因此 L0 取 512 既贴合真实数据量级，又让点数为「时长 × 采样率 / 512」——
 * 30 秒仅 2584 点（约 20KB），浏览器里生成与传输都无压力。
 */
const MOCK_DIVISION_FACTORS = [512, 1024, 2048] as const;

/**
 * 合成一段「像音频」的 min/max 包络。
 *
 * 结构：慢速乐句包络（段落强弱）× 中频音符起伏 × 高频细节毛刺 + 微小直流偏移。
 * 用线性同余伪随机（确定性，不引入依赖）：同一路径每次生成一致，不同路径形状不同。
 *
 * @param peakCount 峰值点数量。
 * @param seed 随机种子。
 * @returns min / max 数组（值域 [-1, 1]）。
 */
function buildMockPeaks(
    peakCount: number,
    seed: number,
): {
    min: Float32Array;
    max: Float32Array;
} {
    const min = new Float32Array(peakCount);
    const max = new Float32Array(peakCount);
    let state = (seed * 2654435761) >>> 0;
    const random = () => {
        state = (state * 1664525 + 1013904223) >>> 0;
        return state / 0xffffffff;
    };
    for (let index = 0; index < peakCount; index += 1) {
        const t = peakCount <= 1 ? 0 : index / (peakCount - 1);
        const phrase = 0.35 + 0.5 * Math.abs(Math.sin(t * Math.PI * 4 + seed));
        const note = 0.75 + 0.25 * Math.sin(t * Math.PI * 60 + seed * 2);
        const detail = 0.85 + 0.15 * random();
        const amplitude = Math.min(1, phrase * note * detail);
        const center = (random() - 0.5) * 0.06;
        max[index] = Math.min(1, Math.max(-1, center + amplitude));
        min[index] = Math.min(1, Math.max(-1, center - amplitude * (0.85 + random() * 0.3)));
    }
    return { min, max };
}

/**
 * 把 peaks 编码为后端协议一致的 Base64 字符串。
 *
 * 协议：`[magic "WFPK" 4B][sample_rate u32][division_factor u32][peak_count u32]
 * [level u32][min f32 × n][max f32 × n]`，全部小端。
 *
 * @param args 级别、除数因子与 peaks。
 * @returns Base64 编码的二进制。
 */
function encodeWaveformMipmap(args: {
    level: number;
    divisionFactor: number;
    min: Float32Array;
    max: Float32Array;
}): string {
    const peakCount = args.min.length;
    const buffer = new ArrayBuffer(20 + peakCount * 8);
    const view = new DataView(buffer);
    view.setUint8(0, 0x57); // W
    view.setUint8(1, 0x46); // F
    view.setUint8(2, 0x50); // P
    view.setUint8(3, 0x4b); // K
    view.setUint32(4, MOCK_WAVEFORM_SAMPLE_RATE, true);
    view.setUint32(8, args.divisionFactor, true);
    view.setUint32(12, peakCount, true);
    view.setUint32(16, args.level, true);
    new Float32Array(buffer, 20, peakCount).set(args.min);
    new Float32Array(buffer, 20 + peakCount * 4, peakCount).set(args.max);

    // Base64：分块拼接（一次展开过多参数会爆栈）。
    const bytes = new Uint8Array(buffer);
    let binary = "";
    const CHUNK = 8192;
    for (let offset = 0; offset < bytes.length; offset += CHUNK) {
        binary += String.fromCharCode(...bytes.subarray(offset, offset + CHUNK));
    }
    return btoa(binary);
}

/** 已生成的波形（按源路径缓存：同一文件重复请求不重复合成）。 */
const mockWaveformCache = new Map<string, [string, string, string]>();

/**
 * 取得某个源路径的三级波形（懒生成 + 缓存）。
 *
 * @param sourcePath 源文件路径（clip 的 source_path）。
 * @returns `[L0, L1, L2]` 的 Base64 数组。
 */
function getMockWaveformLevels(sourcePath: string): [string, string, string] {
    const cached = mockWaveformCache.get(sourcePath);
    if (cached !== undefined) return cached;
    let seed = 0;
    for (let index = 0; index < sourcePath.length; index += 1) {
        seed = (seed * 31 + sourcePath.charCodeAt(index)) >>> 0;
    }
    const levels = MOCK_DIVISION_FACTORS.map((divisionFactor, level) => {
        const peakCount = Math.max(
            1,
            Math.floor((MOCK_WAVEFORM_DURATION_SEC * MOCK_WAVEFORM_SAMPLE_RATE) / divisionFactor),
        );
        const { min, max } = buildMockPeaks(peakCount, seed + level * 7);
        return encodeWaveformMipmap({ level, divisionFactor, min, max });
    }) as [string, string, string];
    mockWaveformCache.set(sourcePath, levels);
    return levels;
}

/**
 * 假后端**记住的** clip 选中（`None` 用 `null` 表示）。
 *
 * 存在的理由：真实后端把选中态记在自己的 TimelineState 里，`to_payload()` **总是**
 * 带上 `selected_clip_id`，且 `select_track` 刻意**不**清它。若 mock 不维护该字段，
 * 前端的 `selectTrackRemote.fulfilled` 会因为载荷里没有 `selected_clip_id` 而永远
 * 不进"恢复后端记住的选中"分支，从而**掩盖**"点空白切轨时选中被复活"的缺陷。
 */
let mockSelectedClipId: string | null = null;

/** 假后端**记住的**轨道焦点；由 `select_track` 改写。 */
let mockSelectedTrackId: string | null = null;

/**
 * 假后端**记住的** Take 声道模式（takeId → channel_mode）。
 *
 * mock 的 take 集合是每次重建的静态数据；若不记住 `set_clip_take_channel_mode`
 * 的写入，乐观更新会被**下一次权威快照打回原形**——与真实后端（快照携带刚
 * 写入的字段）行为不一致，会让"改声道模式"在浏览器里表现为时灵时不灵。
 */
const mockTakeChannelModes = new Map<string, number>();

/**
 * mock 的参数写入覆盖：`track|param` → 稀疏帧值。
 *
 * `get_param_frames` 由确定性函数现场生成曲线。若 `set_param_frames` 不保存写入，
 * 拖块 / 画笔一旦触发权威刷新，曲线会瞬间回到原值，看起来像手势没有生效。
 * 这里保存写过的帧，读取时叠加到合成曲线上，使 mock 的编辑闭环与真实后端一致。
 */
const mockParamWrites = new Map<string, Map<number, number>>();

/** mock 的 v7 音节块分析：按固定 0.55s 切片，仅浏览器实验用。 */
const mockSyllableSpans = new Map<string, Array<{ startSec: number; endSec: number }>>();
/**
 * Mock analyses cover the whole source; avoids an infinite reanalysis loop.
 *
 * 窗口从 spans 派生：此前这里调用 `buildMockTimeline()` 反查 clip，而 timeline
 * 又嵌入 `syllable_analysis_window_sec: mockSyllableWindow(...)`——一旦 spans
 * 存在就互为调用，`RangeError: Maximum call stack size exceeded`。
 * 未分析时返回 `[0, 0]`，与真实后端"未分析窗口为零"的口径一致。
 */
const mockSyllableWindow = (clipId: string): [number, number] => {
    const spans = mockSyllableSpans.get(clipId);
    if (!spans || spans.length === 0) {
        return [0, 0];
    }
    return [0, spans[spans.length - 1].endSec];
};

/** mock 的参数块派生视图（root track → view）。 */
const mockParamBlockViews = new Map<
    string,
    {
        editRevision: number;
        blocks: unknown[];
        edits: { schemaVersion: 2; revision: number; blocks: unknown[] };
    }
>();

// ── 音源校准 mock 数据 ─────────────────────────────────────────────
// 这组数据专门服务 `?mock=1` 的音源校准与搜索链路。它不读写真实文件，所有
// 标记保存在内存里，因此可以在浏览器中反复拖动、创建、保存、搜索和放置。
const MOCK_VOICEBANK_DIRECTORY = "/mock/voicebank";
const MOCK_VOICEBANK_SAMPLE_RATE = 22050;
const MOCK_VOICEBANK_DURATION = 3.2;
const MOCK_VOICEBANK_HASH = "0".repeat(64);
const mockVoicebankDocuments = new Map<string, PhraseMarks>();
let mockVoicebankManifest: VoicebankManifest;
let mockVoicebankRevision = 1;
let mockVoicebankAudioBase64: string | null = null;

function cloneMock<T>(value: T): T {
    return JSON.parse(JSON.stringify(value)) as T;
}

const MOCK_VOICEBANK_PHRASES: Array<{
    id: string;
    lyric: string;
    labels: string[];
    tags: string[];
    review: ReviewState;
}> = [
    { id: "line01", lyric: "kata", labels: ["ka", "ta"], tags: ["clear"], review: "confirmed" },
    {
        id: "line02",
        lyric: "kano",
        labels: ["ka", "no"],
        tags: ["clear", "front"],
        review: "confirmed",
    },
    {
        id: "line03",
        lyric: "shiro",
        labels: ["shi", "ro"],
        tags: ["bright", "steady"],
        review: "auto_draft",
    },
    {
        id: "line04",
        lyric: "mizu",
        labels: ["mi", "zu"],
        tags: ["soft", "breathy"],
        review: "needs_review",
    },
    {
        id: "line05",
        lyric: "aoi",
        labels: ["a", "o", "i"],
        tags: ["open", "long"],
        review: "confirmed",
    },
    {
        id: "line06",
        lyric: "kaze",
        labels: ["ka", "ze"],
        tags: ["clear", "tail"],
        review: "disabled",
    },
];

function makeMockMarks(index: number): PhraseMarks {
    const phrase = MOCK_VOICEBANK_PHRASES[index];
    const labels = phrase.labels;
    const phones: PhraseMarks["phones"] = [];
    const syllables: PhraseMarks["syllables"] = [];
    const transitions: TransitionSegment[] = [];
    const duration = MOCK_VOICEBANK_DURATION;
    const step = duration / labels.length;
    let phoneIndex = 0;
    for (let i = 0; i < labels.length; i += 1) {
        const syllableStart = i * step;
        const syllableEnd = (i + 1) * step;
        const label = labels[i];
        const hasOnset = label.length > 1 && !"aeiou".includes(label[0].toLowerCase());
        const onsetEnd = hasOnset ? syllableStart + step * 0.28 : syllableStart;
        const nucleusStart = onsetEnd;
        const hasCoda = i === 0 && labels.length === 2 && phrase.lyric !== "kata";
        const nucleusEnd = syllableEnd - (hasCoda ? step * 0.08 : 0);
        const ids: string[] = [];
        let onsetLabel = "";
        if (hasOnset) {
            const id = `p${index + 1}-${phoneIndex++}`;
            ids.push(id);
            onsetLabel = label[0];
            phones.push({
                id,
                label: label[0],
                role: "onset",
                start_sec: syllableStart,
                end_sec: onsetEnd,
                provenance: "auto",
            });
        }
        const vowel = label.at(-1) ?? label;
        const vowelId = `p${index + 1}-${phoneIndex++}`;
        ids.push(vowelId);
        phones.push({
            id: vowelId,
            label: vowel,
            role: "nucleus",
            start_sec: nucleusStart,
            end_sec: nucleusEnd,
            provenance: "auto",
        });
        if (hasCoda) {
            const codaId = `p${index + 1}-${phoneIndex++}`;
            ids.push(codaId);
            phones.push({
                id: codaId,
                label: "n",
                role: "coda",
                start_sec: nucleusEnd,
                end_sec: syllableEnd,
                provenance: "auto",
            });
        }
        const syllableId = `s${index + 1}-${i}`;
        syllables.push({
            id: syllableId,
            reading: label,
            start_sec: syllableStart,
            end_sec: syllableEnd,
            phone_ids: ids,
            vowel_onset_sec: nucleusStart + (nucleusEnd - nucleusStart) * 0.62,
            stable_vowel_regions_sec: [
                [
                    nucleusStart + (nucleusEnd - nucleusStart) * 0.2,
                    nucleusStart + (nucleusEnd - nucleusStart) * 0.8,
                ],
            ],
            f0_median_midi: 60 + index * 2 + i * 3,
            review_state: phrase.review,
            provenance: "auto",
        });
        if (hasOnset && i > 0) {
            const previous = syllables[i - 1];
            const previousVowel = phones.find(
                (phone) => previous.phone_ids.includes(phone.id) && phone.role === "nucleus",
            );
            if (previousVowel) {
                transitions.push({
                    id: `tr${index + 1}-${i}`,
                    reading: `${previousVowel.label}${onsetLabel}`,
                    kind: "cross_syllable_vc",
                    from_syllable_id: previous.id,
                    to_syllable_id: syllableId,
                    start_sec: Math.max(previous.start_sec, onsetEnd - 0.14),
                    boundary_sec: onsetEnd,
                    end_sec: Math.min(syllableEnd, onsetEnd + 0.08),
                    review_state: phrase.review,
                    provenance: "auto",
                });
            }
        }
    }
    const tags: ScopedTag[] = phrase.tags.map((tag, tagIndex) => ({
        tag,
        scope:
            tagIndex === 0
                ? { kind: "phrase" }
                : { kind: "syllable", syllable_id: syllables.at(-1)!.id },
        provenance: "auto",
    }));
    return {
        schema_version: 1,
        phrase_id: phrase.id,
        wav_rel_path: `phrases/${phrase.id}.wav`,
        content_sha256: MOCK_VOICEBANK_HASH,
        sample_rate: MOCK_VOICEBANK_SAMPLE_RATE,
        duration_sec: duration,
        language: "ja",
        lyric: phrase.lyric,
        review_state: phrase.review,
        phones,
        syllables,
        transitions,
        tags,
    };
}

function rebuildMockVoicebankManifest() {
    const phrases: PhraseIndexEntry[] = [];
    for (const phrase of [...mockVoicebankDocuments.values()].sort((a, b) =>
        a.phrase_id.localeCompare(b.phrase_id),
    )) {
        phrases.push({
            phrase_id: phrase.phrase_id,
            wav_rel_path: phrase.wav_rel_path,
            marks_rel_path: phrase.wav_rel_path.replace(/\.wav$/i, ".marks.json"),
            content_sha256: phrase.content_sha256,
            duration_sec: phrase.duration_sec,
            lyric_summary: phrase.lyric ?? null,
            review_state: phrase.review_state,
            tags: [...new Set(phrase.tags.map((tag) => tag.tag))],
        });
    }
    mockVoicebankManifest = {
        schema_version: 1,
        library_id: "mock-ja",
        name: "Mock voicebank",
        singer: "Mock",
        default_language: "ja",
        aligner_revision: "mock-1",
        phrases,
    };
}

for (let index = 0; index < MOCK_VOICEBANK_PHRASES.length; index += 1) {
    const marks = makeMockMarks(index);
    mockVoicebankDocuments.set(marks.phrase_id, marks);
}
rebuildMockVoicebankManifest();

function mockVoicebankLibrary(directory: string): Record<string, unknown> {
    return {
        directory,
        manifest: cloneMock(mockVoicebankManifest),
        manifest_path: `${directory}/voicebank.json`,
        library_revision: `mock-rev-${mockVoicebankRevision}`,
        files: mockVoicebankManifest.phrases.map((entry) => ({
            index: cloneMock(entry),
            wav_path: `${directory}/${entry.wav_rel_path}`,
            document: cloneMock(mockVoicebankDocuments.get(entry.phrase_id) ?? null),
            error: null,
        })),
        errors: [],
    };
}

function mockPcmBase64(): string {
    if (mockVoicebankAudioBase64) return mockVoicebankAudioBase64;
    const samples = Math.floor(MOCK_VOICEBANK_SAMPLE_RATE * 3.2);
    const pcm = new Float32Array(samples);
    for (let i = 0; i < samples; i += 1) {
        const t = i / MOCK_VOICEBANK_SAMPLE_RATE;
        const envelope = Math.min(1, t * 18) * Math.min(1, (3.2 - t) * 18);
        pcm[i] =
            envelope *
            (0.34 * Math.sin(2 * Math.PI * 220 * t) +
                0.17 * Math.sin(2 * Math.PI * 330 * t) +
                0.08 * Math.sin(2 * Math.PI * 660 * t));
    }
    const bytes = new Uint8Array(pcm.buffer);
    let binary = "";
    for (let offset = 0; offset < bytes.length; offset += 8192)
        binary += String.fromCharCode(...bytes.subarray(offset, offset + 8192));
    mockVoicebankAudioBase64 = btoa(binary);
    return mockVoicebankAudioBase64;
}

function mockParamWriteKey(trackId: string, param: string): string {
    return `${trackId}\u0000${param}`;
}

/**
 * 假 UI 设置（内存里的"配置文件"），默认值与 sessionSlice 的出厂初始值同口径。
 *
 * 此前兜底返回 `{ ok: true }`，所有读设置的面板（MIDI 导入对话框、参数编辑器、
 * 记事本、停靠布局）在浏览器里永远拿到"无设置"，各自的归一化/回填分支无法
 * 被验证。`get_ui_settings` 返回整份对象，`save_ui_settings` 合并部分字段
 * ——与真实后端的读-改-写语义一致，保存后的重读也能观察到写入。
 */
const mockUiSettings: Record<string, unknown> = {
    autoCrossfade: true,
    showAllTakes: true,
    syncEditsAcrossTakes: true,
    loopNewClips: true,
    splitTransitionEnabled: true,
    splitTransitionMode: "overlap",
    splitTransitionDurationUnit: "seconds",
    splitTransitionDurationSec: 0.01,
    splitTransitionOverlapCrossfade: "auto",
    snapEnabled: true,
    tempoMapVisible: true,
    primaryTimeUnit: "seconds",
    secondaryTimeUnit: "none",
    pitchSnap: false,
    pitchSnapUnit: "semitone",
    pitchSnapScale: "C",
    playheadZoom: false,
    autoScroll: false,
    autoScrollMode: "scroll",
    rippleEnabled: false,
    rippleMode: "track",
    showClipboardPreview: true,
    showParamValuePopup: true,
    lockParamLines: true,
    paramEditorSeekPlayhead: true,
    paramEditorSyncTimeline: true,
    // 参数编辑器上次使用的工具（与拖动方向同属"本地记忆"，见 `UiSettings`）。
    paramEditorTool: "draw",
    autoReloadModifiedMedia: true,
    // MIDI 导入对话框的出厂默认（与 App.tsx 的本地初始状态一致）。
    midiImportPosition: "selection",
    midiFillGaps: false,
    midiMultiTrackMerge: true,
    midiImportBpmAsProject: false,
    midiNoteBpmMode: "midi",
    midiSpecifiedBpm: 120,
    midiCloseLeadingGap: true,
    midiImportAsTempoMap: false,
    midiImportTempoMapTempo: true,
    midiImportTempoMapTimeSignature: true,
    midiImportTempoMapKeySignature: false,
    pitchMidiExportSegmentationMode: "auto",
    pitchMidiExportSlidesAsPitchBend: false,
    pitchMidiExportMoveRegionToStart: false,
    pitchMidiExportOutputPath: null,
};

/** 内存附件（字节以 base64 形式留在模块变量里，仅本次 dev 会话有效）。 */
interface MockNotebookAsset {
    kind: "image" | "clip_payload";
    ext: string;
    mime: string;
    dataBase64: string;
    meta: unknown;
}

/**
 * 假记事本附件库。
 *
 * 真实后端把字节随工程文件内嵌落盘；mock 没有磁盘，但"插入图片 → 立刻读回"
 * 是记事本的核心路径，返回空库会让该路径在浏览器里无法验证。
 */
const mockNotebookAssets = new Map<string, MockNotebookAsset>();

/** base64 字节数的近似换算（供 byteLen 展示用，mock 不追求精确）。 */
function base64ByteLen(dataBase64: string): number {
    return Math.max(0, Math.floor((dataBase64.length * 3) / 4));
}

/**
 * 构造假的时间轴状态。
 *
 * 数据刻意覆盖渲染器的各条视觉分支：淡入淡出（含不同形状 / 方向）、增益与速率
 * 标签、静音徽标、编组徽标、首尾相接的分隔缝、超长名称截断、多 take 展开。
 *
 * 特殊说明：每次调用**重新构造** tracks / clips，但 `selected_track_id` /
 * `selected_clip_id` 取模块级的"记住值"（首次调用回落到首个轨道 / 无选中），
 * 使 `select_clip` / `select_track` 与 `get_timeline_state` 返回同一个可变会话态
 * ——与真实后端 `to_payload()` 的行为一致。
 *
 * @returns 与后端 `TimelineState` 结构一致的假状态。
 */
/**
 * 浏览器验收里新建的 MIDI 片段（导入 / 草稿物化 / 长片段缩放）。
 *
 * 【为什么要可变】静态夹具无法表达"导入之后时间线上多了一条片段"。这些条目
 * 由 mock 的 MIDI 命令写入，buildMockTimeline() 每次重建时把它们接在静态
 * 夹具后面 —— 与真实后端"命令返回全量时间轴"同形。
 */
const mockAddedClips: Record<string, unknown>[] = [];
let mockAddedClipSeq = 0;

/** 提取音高参考时新建的轨道（与 `mockAddedClips` 同一条思路：夹具是静态的，命令会加东西）。 */
const mockAddedTracks: Record<string, unknown>[] = [];

function buildMockTimeline(): Record<string, unknown> {
    const tracks: Record<string, unknown>[] = Array.from({ length: 6 }, (_, index) => ({
        id: `track-${index + 1}`,
        name: `Track ${index + 1}`,
        parent_id: null,
        depth: 0,
        child_track_ids: [],
        muted: index === 2,
        solo: false,
        volume: 1,
        compose_enabled: true,
        pitch_analysis_algo: "rmvpe",
        color: TRACK_COLORS[index % TRACK_COLORS.length],
    }));

    const clips: Record<string, unknown>[] = [];
    for (let trackIndex = 0; trackIndex < tracks.length; trackIndex += 1) {
        const trackId = tracks[trackIndex].id;
        const clipCount = 3 + (trackIndex % 3);
        /**
         * 轨道 0 刻意做成**重叠 + 交叉淡化**，用于验证内核的重叠区交互
         * （前一个 clip 的右缘 / 淡出控件在重叠区内是否可达）。
         * 其余轨道保持 0.5s 间隔，覆盖「不重叠」这条常规路径。
         */
        const overlaps = trackIndex === 0;
        const gapSec = overlaps ? -0.8 : 0.5;
        let cursor = 2 + trackIndex * 1.5;
        for (let index = 0; index < clipCount; index += 1) {
            const lengthSec = 4 + ((index * 3 + trackIndex) % 9);
            const isFirst = index === 0;
            const isLast = index === clipCount - 1;
            clips.push({
                id: `${trackId}-clip-${index + 1}`,
                track_id: trackId,
                name:
                    index === 1 && trackIndex === 0
                        ? "一个非常长的音频片段名称用于验证截断行为"
                        : `Take ${index + 1}`,
                start_sec: cursor,
                length_sec: lengthSec,
                color: TRACK_COLORS[trackIndex % TRACK_COLORS.length],
                source_path: `/mock/audio-${trackIndex + 1}.wav`,
                source_start_sec: 0,
                source_end_sec: lengthSec,
                duration_sec: lengthSec + 8,
                duration_frames: Math.round((lengthSec + 8) * 44100),
                source_sample_rate: 44100,
                gain: index % 3 === 0 ? 0 : index % 3 === 1 ? -3.5 : 4.2,
                muted: index === 2 && trackIndex === 1,
                playback_rate: index === 1 ? 1.5 : 1,
                clip_playback_rate: index === 1 ? 1.5 : 1,
                reversed: false,
                loop_enabled: false,
                fade_in_sec: isFirst ? 0.6 : 0,
                fade_out_sec: isLast ? 0.8 : 0,
                fade_in_shape: trackIndex % 7,
                fade_out_shape: (trackIndex + 3) % 7,
                fade_in_dir: trackIndex % 3 === 0 ? -0.5 : 0,
                fade_out_dir: trackIndex % 3 === 1 ? 0.4 : 0,
                // 重叠轨道用自动交叉淡化覆盖重叠长度（与真实工程一致：重叠处
                // 通常就是交叉淡化），从而在重叠区内产生淡入 / 淡出控件。
                auto_fade_in_sec: overlaps && !isFirst ? 0.8 : 0,
                auto_fade_out_sec: overlaps && !isLast ? 0.8 : 0,
                snap_offset_sec: index === 1 ? 0.25 : 0,
                // 编组覆盖两条轨道（轨道 4 与轨道 5 的首个 clip 同属 group-a）：
                // 只有单成员编组时无法验证「同组联动」——拖动一个成员必须带动
                // 另一个，是内核参与集合展开的关键回归点。
                group_id:
                    (trackIndex === 3 && index === 0) ||
                    (trackIndex === 4 && index === 0) ||
                    (trackIndex === 3 && index === 1)
                        ? "group-a"
                        : undefined,
                // `midi_note_count` **只在 MIDI clip 上出现**（前端以
                // `midiNoteCount != null` 判定，0 也算 MIDI）。音频 clip 必须省略该
                // 字段：写成 0 会让它们被判成 MIDI clip，从而走 pitch 分支的
                // header 布局（隐藏增益旋钮与共振峰徽标），浏览器里就验证不到
                // 音频 clip 的完整控件。
                //
                // **必须同时给 `midi_note_data`**：`midi_note_count` 只决定"这是不是
                // MIDI clip"（header 走 pitch 布局），折线内容完全来自音符数据。
                // 此前只写 count 时该 clip 在时间线上渲染为空白 —— 与真实工程里
                // 「音高参考块内部为空」的缺陷**视觉上无法区分**，因此这个回归
                // 在浏览器里一直复现不出来（排查时曾因此误判为渲染层没画）。
                //
                // `pitch_range` 取 `0..127`（**绝对音高域**）：与后端
                // `convert_clips_to_pitch_reference` 给音高参考块写入的值一致。
                // 音频 clip 的 `-24..24` 是半音偏移语义，套到音高折线上会把
                // 所有音符顶到上边距（折线被压成一条直线）。
                ...(trackIndex === 2 && index === clipCount - 1
                    ? {
                          midi_note_count: 8,
                          pitch_range: { min: 0, max: 127 },
                          midi_note_data: [
                              { start_sec: 0, end_sec: 0.5, note: 60, velocity: 100, channel: 0 },
                              { start_sec: 0.5, end_sec: 1.0, note: 64, velocity: 100, channel: 0 },
                              { start_sec: 1.0, end_sec: 1.6, note: 67, velocity: 100, channel: 0 },
                              { start_sec: 1.6, end_sec: 2.2, note: 72, velocity: 100, channel: 0 },
                              { start_sec: 2.2, end_sec: 2.8, note: 69, velocity: 100, channel: 0 },
                              { start_sec: 2.8, end_sec: 3.4, note: 65, velocity: 100, channel: 0 },
                              { start_sec: 3.4, end_sec: 4.0, note: 62, velocity: 100, channel: 0 },
                              { start_sec: 4.0, end_sec: 4.6, note: 60, velocity: 100, channel: 0 },
                          ],
                      }
                    : {}),
                // 多 Take：轨道 0 的首个 clip 平铺两条 Take（其余保持单 Take）——
                // 内核的 lane 分界线绘制与「点击 inactive lane 切换活跃 Take」
                // 需要多 Take 数据才能验证。
                takes:
                    trackIndex === 0 && index === 0
                        ? [
                              {
                                  id: `${trackId}-take-1`,
                                  name: "Take 1",
                                  source_path: `/mock/audio-${trackIndex + 1}.wav`,
                                  channel_mode: mockTakeChannelModes.get(`${trackId}-take-1`) ?? 0,
                                  syllable_spans_sec: mockSyllableSpans.has(`${trackId}-clip-1`)
                                      ? mockSyllableSpans
                                            .get(`${trackId}-clip-1`)!
                                            .map(
                                                (span) =>
                                                    [span.startSec, span.endSec] as [
                                                        number,
                                                        number,
                                                    ],
                                            )
                                      : undefined,
                                  syllable_notes: mockSyllableSpans
                                      .get(`${trackId}-clip-1`)
                                      ?.map(() => null),
                                  syllable_analysis_window_sec: mockSyllableSpans.has(
                                      `${trackId}-clip-1`,
                                  )
                                      ? mockSyllableWindow(`${trackId}-clip-1`)
                                      : undefined,
                              },
                              {
                                  id: `${trackId}-take-2`,
                                  name: "Take 2",
                                  source_path: `/mock/audio-${trackIndex + 1}-alt.wav`,
                                  channel_mode: mockTakeChannelModes.get(`${trackId}-take-2`) ?? 0,
                              },
                          ]
                        : [
                              // 旧 mock 只给多 Take 的首条 clip 造 Take；其它 clip 的
                              // `takes` 为空时，前端会走 flat 投影，音节块永远读不到
                              // 区间，自动分析因此永远判成“还没有区间”。
                              // 这里给每条音频 clip 补一个与 flat 投影一致的 Take；
                              // 它不改变时间轴几何，只让缓存有地方挂。
                              {
                                  id: `${trackId}-clip-${index + 1}-take-1`,
                                  name: "Take 1",
                                  source_path: `/mock/audio-${trackIndex + 1}.wav`,
                                  source_start_sec: 0,
                                  source_end_sec: lengthSec,
                                  syllable_spans_sec: mockSyllableSpans.has(
                                      `${trackId}-clip-${index + 1}`,
                                  )
                                      ? mockSyllableSpans
                                            .get(`${trackId}-clip-${index + 1}`)!
                                            .map(
                                                (span) =>
                                                    [span.startSec, span.endSec] as [
                                                        number,
                                                        number,
                                                    ],
                                            )
                                      : undefined,
                                  syllable_notes: mockSyllableSpans
                                      .get(`${trackId}-clip-${index + 1}`)
                                      ?.map(() => null),
                                  syllable_analysis_window_sec: mockSyllableSpans.has(
                                      `${trackId}-clip-${index + 1}`,
                                  )
                                      ? mockSyllableWindow(`${trackId}-clip-${index + 1}`)
                                      : undefined,
                              },
                          ],
                active_take_id:
                    trackIndex === 0 && index === 0
                        ? `${trackId}-take-1`
                        : `${trackId}-clip-${index + 1}-take-1`,
            });
            cursor += lengthSec + gapSec;
        }
    }

    for (const extra of mockAddedTracks) tracks.push({ ...extra });
    for (const extra of mockAddedClips) clips.push({ ...extra });

    /*
     * 把 MIDI Take 的**当前内容 / 角色 / 压平结果**合并回时间轴夹具。
     *
     * 真实后端的时间轴载荷里，`midi_note_data` 是角色派生的（音高参考块用压平后的
     * 单声部事件），`midi_take_note_data` 才是原始复调内容。假后端此前只给静态
     * 夹具，于是"切角色后曲线变化"在浏览器里没有观察面。
     */
    for (const clip of clips) {
        const clipId = String(clip.id);
        const notes = mockMidiNotes.get(clipId);
        if (!notes) continue;
        const meta = mockMidiMetaFor(clipId);
        mockClipNames.set(clipId, String(clip.name ?? clipId));
        clip.midi_note_count = notes.length;
        clip.midi_take_note_data = notes.map((note) => ({ ...note }));
        clip.midi_take_note_count = notes.length;
        clip.midi_take_length_sec = mockMidiLengthSec(clipId, notes);
        clip.midi_take_content_hash = mockMidiHash(notes);
        clip.midi_content_kind = "midi_take";
        clip.midi_pitch_source = {
            enabled: meta.pitchSource.enabled,
            options: { ...meta.pitchSource.options },
        };
        clip.midi_pitch_reference =
            meta.pitchSource.enabled && meta.pitchReference
                ? { ...meta.pitchReference }
                : undefined;
        const preview = mockMidiPreviewFor(clipId);
        clip.midi_preview_enabled = preview.enabled;
        clip.midi_monitor_gain_db = preview.gainDb;
        clip.midi_note_data = meta.pitchSource.enabled
            ? mockMidiFlatten(notes, meta.pitchSource.options)
            : notes.map((note) => ({ ...note }));
    }

    return {
        ok: true,
        tracks,
        clips,
        selected_track_id: mockSelectedTrackId ?? tracks[0].id,
        selected_clip_id: mockSelectedClipId,
        bpm: MOCK_BPM,
        playhead_sec: 12.5,
        project_sec: MOCK_PROJECT_SEC,
        project: {
            name: "Mock Project",
            path: "/mock/project.hsp",
            dirty: false,
            recent: [],
            beats_per_bar: 4,
            time_signature_denominator: 4,
            grid_size: "1/4",
        },
        missing_files: [],
        skipped_files: [],
        disabled_group_ids: [],
        tempo_map: null,
    };
}

/**
 * ── 假后端的 MIDI Take ────────────────────────────────────────────────
 *
 * 【为什么假后端必须有这一层】没有它，MIDI 编辑器在 `?mock=1` 下只能走到
 * "快照不可用" —— 于是这个面板的**几何**（工具条高度、标尺与参数编辑器的对齐、
 * 画布尺寸是否等于绘制尺寸）在纯浏览器里一条都验不了，而它恰恰是最靠几何吃饭的
 * 面板。更糟的是兜底代理对 `get_midi_take` 会返回 `{ ok: true }`：前端看到
 * `ok` 却没有 `snapshot`，最终只显示一条错误提示 —— 一个**假成功**。
 *
 * 音符从时间线夹具里那条 MIDI clip 自己的 `midi_note_data` 播种，因此"时间线上
 * 的音符折线"与"编辑器里的音符"同源：改夹具不会出现两处不一致。
 *
 * 覆盖范围：读取、编辑（含哈希 CAS）。角色切换 / 导出 / 宿主编辑器仍走兜底
 * `{ ok: true }` —— 它们在浏览器里没有可观察的结果，不假装支持。
 */
const mockMidiNotes = new Map<string, Array<Record<string, unknown>>>();

/**
 * Take 级音符（混合 Take 夹具用）：key = `clipId::takeId`。
 *
 * 现有假后端按 clip 存一条 MIDI；混合 Take 的 Clip 需要"同一条 Clip 下两条
 * MIDI Take 各自一份内容"，而 active 那条又可能是音频。take 级键让
 * `get_midi_take(clipId, takeId)` 能回答正确的音符，同时不改变 clip 级路径。
 */
const mockMidiTakeNotes = new Map<string, Array<Record<string, unknown>>>();

/**
 * MIDI Take 的**显式内容长度**（`data.length_sec`）。
 *
 * 【为什么必须记住它】长度是 take 上的一个**字段**，不是音符的派生量：标尺手柄
 * 拖长之后内容长度可以**超过**最后一个音符的末端，用户也会把长度收口到更短。
 * 假后端此前把这个字段当成 `max(end_sec)`，于是 `set_length` 变成一条空操作 ——
 * 浏览器门禁量"拖长之后长度真的变了"时，前后读到的永远是同一个派生数。
 */
const mockMidiLength = new Map<string, number>();

/**
 * 一条 take 的内容长度：**显式写入过就用它**，否则按内容末端推。
 *
 * 【为什么两处都要读它】时间轴载荷里的 `midi_take_length_sec` 与快照里的
 * `length_sec` 是同一个量的两个出口；只改一处会让"拖长之后时间轴上的片段长度
 * 变了、编辑器里的读数没变"这种假分叉出现在假后端里，而它并不存在于真实后端。
 */
function mockMidiLengthSec(clipId: string, notes: Array<Record<string, unknown>>): number {
    const explicit = mockMidiLength.get(clipId);
    if (explicit != null) return explicit;
    const derived = notes.reduce((max, note) => Math.max(max, Number(note.end_sec ?? 0)), 0);
    // 空 take 的长度不能是 0（空内容仍是 MIDI take），至少给一个 4 秒窗口。
    return derived > 0 ? derived : 4;
}

/**
 * MIDI Take 的**角色与音高参考选项**。
 *
 * 【为什么假后端要记住它】角色切换此前走兜底 `{ ok: true }`，浏览器里因此
 * 永远看不到"音高参考 · 通道 3"这类可观察结果，G-PITCH 只能靠源码门禁。
 * 这里按真实后端的形状保存一份最小状态：角色 + 压平方式 + 填充空隙。
 */
interface MockMidiPitchSource {
    channels: number;
    flatten: "highest" | "lowest";
    fillGaps: boolean;
}

/** 音高来源状态：开关与规则是两个字段（与内核 `PitchSourceState` 同形）。 */
interface MockMidiPitchState {
    enabled: boolean;
    options: MockMidiPitchSource;
}

const MOCK_PITCH_OPTIONS_DEFAULT: MockMidiPitchSource = {
    channels: 0xffff,
    flatten: "highest",
    fillGaps: false,
};

interface MockMidiTakeMeta {
    /** 关闭时 `options` 仍然保留（重开不需要重新选规则）。 */
    pitchSource: MockMidiPitchState;
    /**
     * 「取自 MIDI 片段」的出处（`null` = 音高线来自本 take 自己的音符）。
     *
     * 【为什么假后端要记它】横幅的「取自「Bass」」与片段头部的徽标都读它；
     * 不记的话，"挂上参考之后界面有什么变化"在浏览器里没有观察面。
     */
    pitchReference: { clipId: string; takeId?: string; sourceName?: string } | null;
}

const mockMidiTakeMeta = new Map<string, MockMidiTakeMeta>();

/**
 * 上一次构造出的 MIDI 片段名。
 *
 * 【为什么需要它】「取自「Bass」」里的那个名字来自**源片段**，而这条命令的参数只有
 * 一个 id。真实后端由内核解析名字；假后端只能记住它自己刚构造过的那份夹具。
 */
const mockClipNames = new Map<string, string>();

/** 片段 id → 显示名（未知 id 退回 id 本身，横幅不会写出空名字）。 */
function mockClipName(clipId: string): string {
    return mockClipNames.get(clipId) ?? clipId;
}

/** MIDI Take 的**试听设置**（监听状态；与角色/音符内容正交）。 */
interface MockMidiPreview {
    enabled: boolean;
    gainDb: number;
    timbre: "soft_sine" | "triangle" | "saw";
    polyphony: number;
    channels: number;
}

const mockMidiPreview = new Map<string, MockMidiPreview>();

/** 取（或惰性创建）某条 MIDI Take 的试听设置。 */
function mockMidiPreviewFor(clipId: string): MockMidiPreview {
    const existing = mockMidiPreview.get(clipId);
    if (existing) return existing;
    const created: MockMidiPreview = {
        enabled: false,
        gainDb: 0,
        timbre: "soft_sine",
        polyphony: 8,
        channels: 0xffff,
    };
    mockMidiPreview.set(clipId, created);
    return created;
}

/** 取（或惰性创建）某条 MIDI Take 的角色状态。 */
function mockMidiMetaFor(clipId: string): MockMidiTakeMeta {
    const existing = mockMidiTakeMeta.get(clipId);
    if (existing) return existing;
    const created: MockMidiTakeMeta = {
        pitchSource: { enabled: false, options: { ...MOCK_PITCH_OPTIONS_DEFAULT } },
        pitchReference: null,
    };
    mockMidiTakeMeta.set(clipId, created);
    return created;
}

/**
 * MIDI Take 的**音乐时间**（速度 / 拍号 / 调号，源域秒）。
 *
 * 【为什么假后端要记它】编辑器的网格与音阶都从 take 自己的速度图来：
 * Swing / Tempo Map / 转调三条门禁（G-TEMPO-GRID / G-SCALE-TIME）必须能让
 * 一份 take 在 4 秒处换速度、换调。只给静态夹具的话，这些行为在浏览器里
 * 没有任何观察面。
 */
interface MockMidiTakeTempo {
    sourceBpm: number;
    tempoMap: Array<{ time_sec: number; bpm: number }>;
    timeSignatures: Array<{ time_sec: number; numerator: number; denominator: number }>;
    keySignatures: Array<{ time_sec: number; sharps_flats: number; minor: boolean }>;
}

const mockMidiTakeTempo = new Map<string, MockMidiTakeTempo>();

/**
 * 撤销历史里的**一条记录**（与后端 `HistoryRecordSummary` 同形）。
 *
 * 【为什么假后端也要有它】「这一步在撤销列表里叫什么」是**后端**决定的事实
 * （`history_op_for(patch.step)` → `HistoryOp::key()`）。门禁 G-UNDO-LABEL-NAMED
 * 要断言"量化这一笔带的是 quantize 种类"：只读前端发出去的 patch 只能证明一半
 * （前端确实标了 step），另一半（后端把它翻成 `edit_midi_quantize`）在浏览器里
 * 没有任何观察面。假后端因此照抄同一张映射表 —— 它模拟的是**后端**，不是前端。
 */
interface MockHistoryRecord {
    label: string | null;
    atMs: number | null;
}

/**
 * `MidiEditStep` → `HistoryOp::key()`。
 *
 * 与 `backend/src-tauri/src/commands/midi.rs` 的 `history_op_for` 逐项一致。
 * 【为什么默认是 notes】不带 step 的调用方只有老前端与内核测试，它们改的都是音符。
 */
function mockHistoryLabelForStep(step: unknown): string {
    switch (typeof step === "string" ? step : "") {
        case "velocity":
            return "edit_midi_velocity";
        case "expression":
            return "edit_midi_expression";
        case "transform":
            return "edit_midi_transform";
        case "quantize":
            return "edit_midi_quantize";
        case "pitch_source":
            return "edit_midi_pitch_source";
        case "notes":
        default:
            return "edit_midi_notes";
    }
}

/** 撤销历史（第一条恒为"初始状态"，与真实后端的记录表同构）。 */
const mockHistoryRecords: MockHistoryRecord[] = [{ label: null, atMs: null }];

/** 记一步（时间戳取当下，供「操作记录」的时间列使用）。 */
function pushMockHistory(label: string): void {
    mockHistoryRecords.push({ label, atMs: Date.now() });
}

/** 归一一份 take 音乐时间（缺省 120 BPM、无变化）。 */
function mockMidiTempoFrom(input: {
    sourceBpm?: number;
    tempoMap?: Array<{ time_sec: number; bpm: number }>;
    timeSignatures?: Array<{ time_sec: number; numerator: number; denominator: number }>;
    keySignatures?: Array<{ time_sec: number; sharps_flats: number; minor?: boolean }>;
}): MockMidiTakeTempo {
    return {
        sourceBpm:
            Number.isFinite(input.sourceBpm) && (input.sourceBpm as number) > 0
                ? (input.sourceBpm as number)
                : 120,
        tempoMap: (input.tempoMap ?? []).map((event) => ({
            time_sec: Number(event.time_sec) || 0,
            bpm: Number(event.bpm) || 120,
        })),
        timeSignatures: (input.timeSignatures ?? []).map((event) => ({
            time_sec: Number(event.time_sec) || 0,
            numerator: Number(event.numerator) || 4,
            denominator: Number(event.denominator) || 4,
        })),
        keySignatures: (input.keySignatures ?? []).map((event) => ({
            time_sec: Number(event.time_sec) || 0,
            sharps_flats: Number(event.sharps_flats) || 0,
            minor: Boolean(event.minor),
        })),
    };
}

/** 取（或惰性创建）某条 take 的音乐时间。 */
function mockMidiTempoFor(clipId: string): MockMidiTakeTempo {
    const existing = mockMidiTakeTempo.get(clipId);
    if (existing) return existing;
    const created = mockMidiTempoFrom({});
    mockMidiTakeTempo.set(clipId, created);
    return created;
}

/** 把后端可能传来的**规则**归一成假后端认识的形状。 */
function mockMidiPitchOptionsFrom(value: unknown): MockMidiPitchSource {
    if (value == null || typeof value !== "object") return { ...MOCK_PITCH_OPTIONS_DEFAULT };
    const record = value as { channels?: unknown; flatten?: unknown; fill_gaps?: unknown };
    const rawChannels = Number(record.channels ?? 0xffff);
    return {
        channels: Number.isFinite(rawChannels)
            ? Math.max(0, Math.min(0xffff, Math.round(rawChannels)))
            : 0xffff,
        flatten: record.flatten === "lowest" ? "lowest" : "highest",
        fillGaps: record.fill_gaps === true,
    };
}

/**
 * 把后端可能传来的**状态**归一成假后端认识的形状。
 *
 * 同时接受三种历史形状：`{ enabled, options }`、旧规则对象（= 已启用）、
 * `true` / `false` / `null`。
 */
function mockMidiPitchStateFrom(value: unknown): MockMidiPitchState {
    if (value == null || value === false) {
        return { enabled: false, options: { ...MOCK_PITCH_OPTIONS_DEFAULT } };
    }
    if (value === true) {
        return { enabled: true, options: { ...MOCK_PITCH_OPTIONS_DEFAULT } };
    }
    if (typeof value !== "object") {
        return { enabled: false, options: { ...MOCK_PITCH_OPTIONS_DEFAULT } };
    }
    const record = value as { enabled?: unknown; options?: unknown };
    if (typeof record.enabled === "boolean") {
        return { enabled: record.enabled, options: mockMidiPitchOptionsFrom(record.options) };
    }
    return { enabled: true, options: mockMidiPitchOptionsFrom(value) };
}

/** 与内核同一排序：起点升序，同起点按音高。下标操作依赖这个顺序。 */
function sortMockNotes(notes: Array<Record<string, unknown>>): void {
    notes.sort((left, right) => {
        const start = Number(left.start_sec ?? 0) - Number(right.start_sec ?? 0);
        if (start !== 0) return start;
        return Number(left.note ?? 0) - Number(right.note ?? 0);
    });
}

/** 取（或惰性播种）某条 clip 的音符表；不是 MIDI clip 时返回 null。 */
function mockMidiNotesFor(
    clipId: string,
    takeId?: string | null,
): Array<Record<string, unknown>> | null {
    const takeKey = takeId ? clipId + "::" + takeId : null;
    if (takeKey) {
        const takeNotes = mockMidiTakeNotes.get(takeKey);
        if (takeNotes) return takeNotes;
    }
    const existing = mockMidiNotes.get(clipId);
    if (existing) return existing;
    const timeline = buildMockTimeline() as {
        clips?: Array<{ id: string; midi_note_data?: Array<Record<string, unknown>> }>;
    };
    const clip = timeline.clips?.find((item) => item.id === clipId);
    if (!clip?.midi_note_data) return null;
    const notes = clip.midi_note_data.map((note) => ({ ...note }));
    sortMockNotes(notes);
    mockMidiNotes.set(clipId, notes);
    return notes;
}

/**
 * 内容哈希（CAS 用）。
 *
 * 不是真哈希，但**同职责**：音符一变就变。于是"拿着旧哈希提交"在假后端上也会被
 * 拒 —— 与真实路径同一形状，前端处理冲突的那条分支因此在浏览器里可复现。
 */
function mockMidiHash(notes: Array<Record<string, unknown>>): string {
    let hash = 2166136261;
    for (const note of notes) {
        const text = [note.start_sec, note.end_sec, note.note, note.velocity, note.channel].join(
            ":",
        );
        for (let index = 0; index < text.length; index += 1) {
            hash ^= text.charCodeAt(index);
            hash = Math.imul(hash, 16777619);
        }
    }
    return (hash >>> 0).toString(16);
}

/**
 * 按角色把复调音符压平成不重叠的单声部事件。
 *
 * 与内核 `MidiTakeData::flatten_to_note_events` 同一算法（最高 / 最低 / 指定通道），
 * 只服务浏览器验收：时间轴预览与音高折线必须能观察到角色/选项的变化。
 */
function mockMidiFlatten(
    notes: Array<Record<string, unknown>>,
    options: MockMidiPitchSource,
): Array<Record<string, unknown>> {
    const source = notes
        .filter((note) => !note.muted)
        .map((note) => ({
            start_sec: Number(note.start_sec ?? 0),
            end_sec: Number(note.end_sec ?? 0),
            note: Number(note.note ?? 0),
            velocity: Number(note.velocity ?? 100),
            channel: Number(note.channel ?? 0),
            release_velocity: Number(note.release_velocity ?? 0),
        }))
        .filter((note) => note.end_sec > note.start_sec + 1e-9);
    if (source.length === 0) return [];
    const bounds = [...new Set(source.flatMap((note) => [note.start_sec, note.end_sec]))].sort(
        (left, right) => left - right,
    );
    const out: Array<Record<string, unknown>> = [];
    for (let index = 0; index + 1 < bounds.length; index += 1) {
        const start = bounds[index]!;
        const end = bounds[index + 1]!;
        if (end <= start + 1e-9) continue;
        let active = source.filter(
            (note) => note.start_sec < end - 1e-9 && note.end_sec > start + 1e-9,
        );
        // 掩码是"只要哪几路"的唯一表达方式（旧实现的 Channel(n) 只是单通道的特例）。
        active = active.filter((note) => (options.channels & (1 << note.channel)) !== 0);
        if (active.length === 0) continue;
        const selected =
            options.flatten === "lowest"
                ? active.reduce((left, right) => (right.note < left.note ? right : left))
                : active.reduce((left, right) => (right.note > left.note ? right : left));
        const last = out[out.length - 1];
        if (
            last &&
            Number(last.channel) === selected.channel &&
            Math.abs(Number(last.end_sec) - start) <= 1e-6 &&
            Math.abs(Number(last.note) - selected.note) <= 1e-6
        ) {
            last.end_sec = end;
            continue;
        }
        out.push({
            start_sec: start,
            end_sec: end,
            note: selected.note,
            velocity: selected.velocity,
            channel: selected.channel,
            muted: false,
            release_velocity: selected.release_velocity,
        });
    }
    return out;
}

/** 应用一条编辑 op（只覆盖前端实际会发的几种）。 */
function applyMockMidiOp(
    clipId: string,
    notes: Array<Record<string, unknown>>,
    op: Record<string, unknown>,
): void {
    switch (op.type) {
        /*
         * 内容长度：与真实内核一样写进 take 自己的字段（`MidiTakeData.length_sec`），
         * 而不是靠音符末端推出来。门禁因此读得到"拖动之后长度真的变了"。
         */
        case "set_length": {
            const next = Number(op.lengthSec);
            if (Number.isFinite(next)) mockMidiLength.set(clipId, Math.max(0, next));
            return;
        }
        case "insert_notes": {
            const incoming = (op.notes ?? []) as Array<Record<string, unknown>>;
            notes.push(...incoming.map((note) => ({ ...note })));
            return;
        }
        case "remove_notes": {
            // 从后往前删：下标是相对提交时的快照算的，正序删会串位。
            const indices = [...new Set((op.indices ?? []) as number[])].sort((a, b) => b - a);
            for (const index of indices) notes.splice(index, 1);
            return;
        }
        case "update_notes": {
            const updates = (op.updates ?? []) as Array<{
                index: number;
                note: Record<string, unknown>;
            }>;
            for (const update of updates) {
                if (notes[update.index]) notes[update.index] = { ...update.note };
            }
            return;
        }
        case "replace_notes": {
            const incoming = (op.notes ?? []) as Array<Record<string, unknown>>;
            notes.length = 0;
            notes.push(...incoming.map((note) => ({ ...note })));
            return;
        }
        default:
            // set_expression / set_name：假后端里没有可观察结果。
            return;
    }
}

/** 组装一条快照（字段名用后端的 snake_case，前端归一化器两种都认）。 */
function mockMidiSnapshot(clipId: string, takeId: string): Record<string, unknown> | null {
    const notes = mockMidiNotesFor(clipId, takeId);
    if (!notes) return null;
    const meta = mockMidiMetaFor(clipId);
    const preview = mockMidiPreviewFor(clipId);
    const tempo = mockMidiTempoFor(clipId);
    const lengthSec = mockMidiLengthSec(clipId, notes);
    const derived = meta.pitchSource.enabled
        ? mockMidiFlatten(notes, meta.pitchSource.options)
        : [];
    const pitchSourcePayload = {
        enabled: meta.pitchSource.enabled,
        options: {
            channels: meta.pitchSource.options.channels,
            flatten: meta.pitchSource.options.flatten,
            fill_gaps: meta.pitchSource.options.fillGaps,
        },
    };
    return {
        clipId,
        takeId,
        pitch_source: pitchSourcePayload,
        pitch_source_notes: derived,
        contentHash: mockMidiHash(notes),
        data: {
            pitch_source: pitchSourcePayload,
            notes,
            expression: [],
            // 长度已经由 mockMidiLengthSec 归一（含「空 take 至少 4 秒」）。
            length_sec: lengthSec,
            source_bpm: tempo.sourceBpm,
            ticks_per_beat: 480,
            pitch_bend_ranges: Array.from({ length: 16 }, () => 2),
            tempo_map: tempo.tempoMap.map((event) => ({ ...event })),
            time_signatures: tempo.timeSignatures.map((event) => ({ ...event })),
            key_signatures: tempo.keySignatures.map((event) => ({ ...event })),
            name: "MIDI 1",
            preview: {
                enabled: preview.enabled,
                gain_db: preview.gainDb,
                timbre: preview.timbre,
                polyphony: preview.polyphony,
                channels: preview.channels,
            },
        },
    };
}

/**
 * 拖放伪影夹具：路径 → MIDI 文件摘要（由 `__mockMidi.setFileSummary` 注册）。
 *
 * 【为什么按路径注册，而不是按扩展名编一个数】`read_midi_file_summary` 的载荷是
 * 内核的 `MidiFileSummary`（`midi_import.rs`）—— 六个数，其中 `durationSec`
 * 才是伪影宽度。只有让两个路径给出**不同**的跨度，门禁才能断言"伪影宽度随文件
 * 跨度变化"；一个常数只能断言"伪影有一个宽度"，那正是旧的字面量 2 秒也能通过的判据。
 */
const mockFileSummaries = new Map<string, Record<string, unknown>>();

/**
 * 在 mock 时间线里新建一条 MIDI 片段。
 *
 * 【与真实后端的共同点】片段长度是 `clip.length_sec`，音符长度是 take 的内容
 * 长度 —— 两者刻意可以不同（长片段 + 短内容正是"缩放下限"与"片段末端"两条
 * 门禁需要的夹具）。
 */
function mockAddMidiClip(args: {
    trackId?: string | null;
    startSec: number;
    lengthSec: number;
    name?: string;
    pitchSource?: MockMidiPitchState | null;
    notes?: Array<Record<string, unknown>>;
    /**
     * 消费窗口（源域）。缺省 = 未裁剪、未变速的正放片段。
     *
     * 【为什么验收需要它】消费换算（周期 / 一遍跨度 / 锚点 / 播放头落点）的全部
     * 行为只在 rate ≠ 1、sourceStart > 0、倒放、Loop 时才与"工程长度"不同。
     * 没有这些字段，那几条门禁在浏览器里根本搭不出夹具。
     */
    sourceStartSec?: number;
    sourceEndSec?: number;
    playbackRate?: number;
    reversed?: boolean;
    loopEnabled?: boolean;
    loopPeriodSec?: number | null;
    /** take 自带的速度 / 拍号 / 调号（源域秒）。缺省 120 BPM、无变化。 */
    tempo?: {
        sourceBpm?: number;
        tempoMap?: Array<{ time_sec: number; bpm: number }>;
        timeSignatures?: Array<{ time_sec: number; numerator: number; denominator: number }>;
        keySignatures?: Array<{ time_sec: number; sharps_flats: number; minor?: boolean }>;
    };
}): string {
    mockAddedClipSeq += 1;
    const id = `mock-midi-${mockAddedClipSeq}`;
    const lengthSec = Math.max(0.1, Number(args.lengthSec) || 4);
    const notes = args.notes ?? [];
    sortMockNotes(notes);
    mockMidiNotes.set(id, notes);
    mockMidiMetaFor(id).pitchSource = mockMidiPitchStateFrom(args.pitchSource);
    if (args.tempo) mockMidiTakeTempo.set(id, mockMidiTempoFrom(args.tempo));
    const playbackRate =
        Number.isFinite(args.playbackRate) && (args.playbackRate as number) > 0
            ? (args.playbackRate as number)
            : 1;
    const sourceStartSec = Math.max(0, Number(args.sourceStartSec) || 0);
    const sourceEndSec =
        args.sourceEndSec != null && Number.isFinite(Number(args.sourceEndSec))
            ? Number(args.sourceEndSec)
            : sourceStartSec + lengthSec * playbackRate;
    mockAddedClips.push({
        id,
        track_id: args.trackId ?? "track-1",
        name: args.name ?? "Mock MIDI",
        start_sec: Math.max(0, Number(args.startSec) || 0),
        length_sec: lengthSec,
        color: "blue",
        source_start_sec: sourceStartSec,
        source_end_sec: sourceEndSec,
        duration_sec: Math.max(sourceEndSec, lengthSec),
        gain: 0,
        clip_gain: 0,
        muted: false,
        playback_rate: playbackRate,
        clip_playback_rate: playbackRate,
        reversed: Boolean(args.reversed),
        loop_enabled: Boolean(args.loopEnabled),
        loop_period_sec: args.loopPeriodSec ?? null,
        snap_offset_sec: 0,
        fade_in_sec: 0,
        fade_out_sec: 0,
        fade_in_shape: 0,
        fade_out_shape: 0,
        fade_in_dir: 0,
        fade_out_dir: 0,
        auto_fade_in_sec: 0,
        auto_fade_out_sec: 0,
        active_take_id: `${id}-take-1`,
    });
    mockSelectedClipId = id;
    return id;
}

/** 显式实现的 mock 方法表；未命中的方法由 Proxy 兜底。 */
function mockAnalyzeClipSyllables(clipId: string): Record<string, unknown> {
    const mockTimeline = buildMockTimeline() as {
        clips?: Array<{ id: string; duration_sec?: number; length_sec?: number }>;
    };
    const clip = mockTimeline.clips?.find((item) => item.id === clipId);
    // mock 源文件比 clip 长（见 buildMockTimeline 的 duration_sec = length + 8）。
    // 音节区间按 clip 可见长度生成，避免把不可见尾部也画成块。
    const duration = Number(clip?.length_sec ?? 0) || 4;
    const spans: Array<{ startSec: number; endSec: number }> = [];
    // 浏览器实验用：把每个 clip 切成 4 个等长音节，保证块数可数、可拖动。
    const count = Math.max(1, Math.min(4, Math.ceil(duration / 1.2)));
    const step = duration / count;
    for (let index = 0; index < count; index += 1) {
        const startSec = index * step;
        spans.push({ startSec, endSec: Math.min(duration, startSec + step) });
    }
    mockSyllableSpans.set(clipId, spans);
    return {
        ok: true,
        clipId,
        takeId: `${clipId}_take_1`,
        sourceSpansSec: spans,
        sourceNotes: spans.map(() => null),
        sourceEventIds: spans.map(
            (span) => `${span.startSec.toFixed(9)}:${span.endSec.toFixed(9)}`,
        ),
        analyzedWindowSec: mockSyllableWindow(clipId),
        algorithm: "level_vad+pitch_stability+spectral_onset",
        algorithmVersion: 1,
        analyzed: spans.length > 0,
    };
}

function buildHandlers(): Record<string, (...args: unknown[]) => unknown> {
    /**
     * 静态 clips（供 `analyze_clip_silence` 这类只读几何查询使用）。
     *
     * 选中态（`mockSelectedClipId` / `mockSelectedTrackId`）**不**缓存进来：
     * 它们随 `select_clip` / `select_track` 变化，快照必须每次重建才能反映最新值。
     */
    const timeline = buildMockTimeline();
    return {
        // ── 音源校准 / 搜索（内存闭环）──────────────────────────────
        // 让 `?mock=1` 可以直接打开校准器，不需要准备真实 WAV 或 marks.json。
        pick_directory: () => ({ ok: true, path: MOCK_VOICEBANK_DIRECTORY }),
        voicebank_scan: (...args: unknown[]) =>
            mockVoicebankLibrary(String(args[0] || MOCK_VOICEBANK_DIRECTORY)),
        voicebank_save: (...args: unknown[]) => {
            const phraseId = String(args[1] ?? "");
            const document = cloneMock((args[2] ?? {}) as PhraseMarks);
            const expectedRevision = String(args[3] ?? "");
            const currentRevision = `mock-rev-${mockVoicebankRevision}`;
            if (expectedRevision && expectedRevision !== currentRevision) {
                throw new Error("library revision conflict");
            }
            if (phraseId !== document.phrase_id) {
                throw new Error("phrase id does not match document");
            }
            mockVoicebankDocuments.set(phraseId, cloneMock(document));
            mockVoicebankRevision += 1;
            rebuildMockVoicebankManifest();
            const entry = mockVoicebankManifest.phrases.find(
                (phrase) => phrase.phrase_id === phraseId,
            )!;
            return {
                library_revision: `mock-rev-${mockVoicebankRevision}`,
                document: cloneMock(document),
                manifest: cloneMock(mockVoicebankManifest),
                index_entry: cloneMock(entry),
            };
        },
        voicebank_audio: () => ({
            sampleRate: MOCK_VOICEBANK_SAMPLE_RATE,
            channels: 1,
            pcmBase64: mockPcmBase64(),
        }),
        voicebank_import: (...args: unknown[]) => {
            const parts = Array.isArray(args[0]) ? args[0] : [];
            const first = parts[0] as { path?: unknown } | undefined;
            const selected = first?.path ? String(first.path).split("/").at(-1) : null;
            if (selected) mockSelectedClipId = selected;
            return buildMockTimeline();
        },
        /*
         * ── MIDI Take（见上方 mockMidiNotes 的说明）─────────────────────────
         */
        set_midi_preview: (...args: unknown[]) => {
            const clipId = String(args[0] ?? "");
            const notes = mockMidiNotesFor(clipId);
            if (!notes) return { ok: false, error: "clip_not_found" };
            const preview = mockMidiPreviewFor(clipId);
            preview.enabled = Boolean(args[2]);
            if (args[3] != null) preview.gainDb = Number(args[3]);
            if (args[4] != null) {
                const timbre = String(args[4]);
                preview.timbre = timbre === "triangle" || timbre === "saw" ? timbre : "soft_sine";
            }
            if (args[5] != null) preview.polyphony = Number(args[5]);
            if (args[6] != null) preview.channels = Number(args[6]) & 0xffff;
            return { ok: true };
        },
        set_midi_pitch_source: (...args: unknown[]) => {
            const clipId = String(args[0] ?? "");
            const notes = mockMidiNotesFor(clipId);
            if (!notes) return { ok: false, error: "clip_not_found" };
            const update = (args[2] ?? {}) as {
                enabled?: unknown;
                options?: unknown;
                keepIndices?: number[];
                expectedContentHash?: string;
            };
            /*
             * 位置参数是 clipId / takeId / update / keepIndices / expectedContentHash；
             * 后两者是顶层字段（见 `services/invoke.ts`），不能只从 update 里找。
             */
            const keepIndices = (args[3] as number[] | undefined) ?? update.keepIndices;
            const expectedContentHash =
                (args[4] as string | undefined) ?? update.expectedContentHash;
            if (expectedContentHash && expectedContentHash !== mockMidiHash(notes)) {
                return { ok: false, error: "midi_pitch_source_stale" };
            }
            if (keepIndices) {
                const wanted = new Set(keepIndices);
                if (keepIndices.some((index) => index >= notes.length)) {
                    return { ok: false, error: "midi_pitch_source_invalid_index" };
                }
                notes.forEach((note, index) => {
                    note.muted = !wanted.has(index);
                });
            }
            // 补丁语义：只改传入的字段（开关与规则互不牵连）。
            const meta = mockMidiMetaFor(clipId);
            const state = meta.pitchSource;
            if (typeof update.enabled === "boolean") {
                state.enabled = update.enabled;
                // 关掉来源 = 回到自己的音符；出处随之消失（与内核 normalize 同口径）。
                if (!state.enabled) meta.pitchReference = null;
            }
            if (update.options !== undefined) {
                state.options = mockMidiPitchOptionsFrom(update.options);
            }
            // 音高来源开关在后端是**独立的一步**（`EditMidiPitchSource`），不是音符编辑。
            pushMockHistory("edit_midi_pitch_source");
            return { ok: true };
        },
        /**
         * 取自 MIDI 片段：把源片段的音符写进目标片段（音频 + MIDI 同一 take）。
         *
         * 【为什么假后端要答这一条】它与 `set_midi_pitch_source` 是两条不同的写入：
         * 这一条**搬内容**（源 take 的音符 → 目标 take），那一条只改派生规则。混成
         * 一条的话，"换一条来源"在假后端里会静默变成"什么都不变"。
         */
        attach_midi_pitch_source: (...args: unknown[]) => {
            const clipId = String(args[0] ?? "");
            const sourceClipId = String(args[1] ?? "");
            const targetNotes = mockMidiNotesFor(clipId);
            const sourceNotes = mockMidiNotesFor(sourceClipId);
            if (!targetNotes || !sourceNotes) return { ok: false, error: "clip_not_found" };
            const options = args[3];
            targetNotes.splice(0, targetNotes.length, ...sourceNotes.map((note) => ({ ...note })));
            const meta = mockMidiMetaFor(clipId);
            const state = meta.pitchSource;
            state.enabled = true;
            if (options !== undefined && options !== null) {
                state.options = mockMidiPitchOptionsFrom(options);
            }
            meta.pitchReference = {
                clipId: sourceClipId,
                sourceName: mockClipName(sourceClipId),
            };
            pushMockHistory("edit_midi_pitch_source");
            return { ok: true };
        },
        /**
         * 撤销 / 重做深度 + 「操作记录」。
         *
         * 【为什么假后端要答这一条】`useHistoryStateListener` 在挂载时同步一次，
         * 「操作记录」面板与撤销按钮的置灰都读它。不实现的话 `Proxy` 兜底返回
         * `{ ok: true }`，记录表永远是空的 —— 门禁因此没有观察面。
         */
        get_history_state: () => ({
            ok: true,
            backend: "local",
            undoDepth: Math.max(0, mockHistoryRecords.length - 1),
            redoDepth: 0,
            position: Math.max(0, mockHistoryRecords.length - 1),
            records: mockHistoryRecords.map((record) => ({
                label: record.label,
                atMs: record.atMs,
                backend: "local",
            })),
        }),
        get_midi_take: (...args: unknown[]) => {
            const clipId = String(args[0] ?? "");
            const takeId = args[1] == null ? "" : String(args[1]);
            const snapshot = mockMidiSnapshot(clipId, takeId);
            return snapshot ? { ok: true, snapshot } : { ok: false, error: "clip_not_found" };
        },
        edit_midi_take: (...args: unknown[]) => {
            const clipId = String(args[0] ?? "");
            const takeId = args[1] == null ? "" : String(args[1]);
            const patch = (args[2] ?? {}) as {
                expectedHash?: string;
                ops?: Array<Record<string, unknown>>;
                /** 前端标注的"这一步是什么"（见 `mockHistoryLabelForStep`）。 */
                step?: string;
            };
            const notes = mockMidiNotesFor(clipId, takeId);
            if (!notes) return { ok: false, error: "clip_not_found" };
            // 与内核同一判据：哈希不符就**整体拒绝**，绝不部分应用。
            if (patch.expectedHash && patch.expectedHash !== mockMidiHash(notes)) {
                return { ok: false, error: "midi_take_conflict" };
            }
            for (const op of patch.ops ?? []) applyMockMidiOp(clipId, notes, op);
            sortMockNotes(notes);
            // 与后端同一件事：这一笔按 patch 自报的 step 记进撤销列表。
            pushMockHistory(mockHistoryLabelForStep(patch.step));
            const snapshot = mockMidiSnapshot(clipId, takeId);
            return { ok: true, data: snapshot?.data, contentHash: snapshot?.contentHash };
        },
        get_midi_tracks: () => ({
            ok: true,
            tracks: [
                { index: 0, name: "Mock Piano", note_count: 4, min_note: 60, max_note: 72 },
                { index: 1, name: "Mock Bass", note_count: 2, min_note: 36, max_note: 48 },
            ],
            initial_bpm: 120,
            has_bpm: true,
            has_time_signature: true,
            has_key_signature: false,
            tempo_point_count: 1,
            time_signature_count: 1,
            key_signature_count: 0,
        }),
        /*
         * 拖放伪影的宽度：一个 MIDI 文件的**摘要**（与内核 `midi_file_summary_payload`
         * 同形：camelCase 六字段 + `ok`）。
         *
         * 未注册的路径回 `{ ok: false }` —— 与真实后端"读不到文件"同形，前端据此
         * 走 fallback 宽度（1 秒）。这使"探测失败"与"探测到 8 秒"在门禁里可区分。
         */
        read_midi_file_summary: (...args: unknown[]) => {
            const path = String(args[0] ?? "");
            const summary = mockFileSummaries.get(path);
            if (!summary) return { ok: false, error: "io_error: mock file not found" };
            return { ok: true, ...summary };
        },
        bake_midi_pitch_source: (...args: unknown[]) => {
            const request = (args[0] ?? {}) as {
                sourceClipId?: string;
                target?: string;
                name?: string | null;
                expectedContentHash?: string;
            };
            const clipId = String(request.sourceClipId ?? "");
            const notes = mockMidiNotesFor(clipId);
            if (!notes) return { ok: false, error: "clip_not_found" };
            if (
                request.expectedContentHash &&
                request.expectedContentHash !== mockMidiHash(notes)
            ) {
                return { ok: false, error: "midi_pitch_source_stale" };
            }
            const meta = mockMidiMetaFor(clipId);
            if (!meta.pitchSource.enabled) {
                return { ok: false, error: "midi_pitch_source_missing" };
            }
            const derived = mockMidiFlatten(notes, meta.pitchSource.options);
            if (derived.length === 0) return { ok: false, error: "midi_pitch_source_empty" };
            const source = (
                buildMockTimeline() as { clips?: Array<Record<string, unknown>> }
            ).clips?.find((clip) => clip.id === clipId);
            if (!source) return { ok: false, error: "clip_not_found" };

            const createdTrackIds: string[] = [];
            let trackId = String(source.track_id ?? "track-1");
            if (request.target && request.target !== "same_track") {
                const id = "mock-ref-track-" + String(mockAddedTracks.length + 1);
                mockAddedTracks.push({
                    id,
                    name: String(request.name ?? "Pitch Source"),
                    parent_id: null,
                    depth: 0,
                    child_track_ids: [],
                    muted: false,
                    solo: false,
                    volume: 1,
                    compose_enabled: true,
                    pitch_analysis_algo: "rmvpe",
                    color: "cyan",
                });
                createdTrackIds.push(id);
                trackId = id;
            }
            const created = mockAddMidiClip({
                trackId,
                startSec: Number(source.start_sec ?? 0),
                lengthSec: Number(source.length_sec ?? 4),
                name: String(request.name ?? "Pitch Source"),
                // 烘焙出来的片段**自己也是来源**：它的派生行与源片段完全重合。
                pitchSource: {
                    enabled: true,
                    options: { ...meta.pitchSource.options },
                },
                notes: derived.map((note) => ({ ...note })),
            });
            return {
                ...buildMockTimeline(),
                created_clip_ids: [created],
                created_track_ids: createdTrackIds,
            };
        },
        /*
         * 导出 / 选择保存路径（G-EXPORT-SELECTION 的观察面）。
         *
         * 真实实现会弹系统对话框；浏览器里没有文件系统，这里给一条固定路径，
         * 并把**实际传进来的 note_indices** 记下来 —— 门禁要断言的正是"只导出
         * 选中的那些音符"，而不是"导出成功"。
         */
        pick_midi_output_path: () => ({
            ok: true,
            canceled: false,
            path: "/mock/out/midi.mid",
        }),
        preview_pitch_midi_export: (requestArg: unknown) => {
            const request = (requestArg ?? {}) as { tracks?: Array<Record<string, unknown>> };
            const tracks = Array.isArray(request.tracks) ? request.tracks : [];
            const totalSec = tracks.reduce((sum, track) => {
                const start = Number(track.startSec ?? 0);
                const end = Number(track.endSec ?? start);
                return sum + Math.max(0, end - start);
            }, 0);
            return {
                ok: true,
                gameAvailable: false,
                gameUnavailableReason: "mock backend",
                totalSec,
                audioCoveredSec: 0,
                audioUncoveredSec: totalSec,
                gameWindowCount: 0,
                gameUnitCount: 0,
                legacyUnitCount: tracks.length,
                tracks: tracks.map((track, index) => {
                    const start = Number(track.startSec ?? 0);
                    const end = Number(track.endSec ?? start);
                    return {
                        name: String(track.name ?? `Track ${index + 1}`),
                        startSec: start,
                        endSec: end,
                        audioCoveredSec: 0,
                        audioUncoveredSec: Math.max(0, end - start),
                        gameWindowCount: 0,
                    };
                }),
            };
        },
        export_pitch_to_midi: (requestArg: unknown) => {
            const request = (requestArg ?? {}) as {
                outputPath?: string;
                tracks?: Array<Record<string, unknown>>;
                segmentationMode?: string;
                exportSlidesAsPitchBend?: boolean;
                moveExportRegionToStart?: boolean;
            };
            const tracks = Array.isArray(request.tracks) ? request.tracks : [];
            const holder = window as unknown as {
                __mockPitchMidiExports?: Array<Record<string, unknown>>;
            };
            holder.__mockPitchMidiExports = [
                ...(holder.__mockPitchMidiExports ?? []),
                {
                    outputPath: String(request.outputPath ?? ""),
                    segmentationMode: request.segmentationMode === "legacy" ? "legacy" : "auto",
                    exportSlidesAsPitchBend: request.exportSlidesAsPitchBend === true,
                    moveExportRegionToStart: request.moveExportRegionToStart === true,
                    trackCount: tracks.length,
                },
            ];
            const noteCount = tracks.length;
            return {
                ok: true,
                outputPath: String(request.outputPath ?? ""),
                noteCount,
                gameNoteCount: 0,
                legacyNoteCount: noteCount,
                gameWindowCount: 0,
                fallbackRangeCount: tracks.length,
                warnings: [],
                elapsedMs: 1,
            };
        },
        get_pitch_midi_export_progress: () => ({
            active: false,
            stage: "",
            completedWindows: 0,
            totalWindows: 0,
            message: null,
        }),
        cancel_pitch_midi_export: () => ({ ok: true }),
        export_midi_take: (...args: unknown[]) => {
            const holder = window as unknown as {
                __mockExports?: Array<Record<string, unknown>>;
            };
            const record = {
                clipId: String(args[0] ?? ""),
                path: String(args[1] ?? ""),
                noteIndices: args[2] ?? null,
            };
            holder.__mockExports = [...(holder.__mockExports ?? []), record];
            return { ok: true, path: record.path };
        },
        /*
         * 非 ARA 的"新建宿主 MIDI item"。
         *
         * 【为什么与 `create_midi_clip` 分开】回包形状不同：宿主自己造 item，身份只有
         * 它知道 —— `imported_clip_id` 是**唯一**能指向"刚建出来的那一条"的字段。
         * 缺了它，前端只能靠"名字 + 起点"去时间线里猜（见 `NewMidiClipDialog` 的注释）。
         */
        create_midi_item: (...args: unknown[]) => {
            const request = (args[0] ?? {}) as Record<string, unknown>;
            const init = request.init as { notes?: Array<Record<string, unknown>> } | undefined;
            const clipId = mockAddMidiClip({
                trackId: request.trackId == null ? null : String(request.trackId),
                startSec: Number(request.startSec ?? 0),
                lengthSec: Number(request.lengthSec ?? 4),
                name: request.name == null ? undefined : String(request.name),
                pitchSource:
                    request.pitchSource === true
                        ? { enabled: true, options: { ...MOCK_PITCH_OPTIONS_DEFAULT } }
                        : null,
                notes: init?.notes ?? [],
            });
            return {
                ...buildMockTimeline(),
                ok: true,
                imported_clip_id: clipId,
                imported_item: `mock-item-${clipId}`,
                created_clip_ids: [clipId],
            };
        },
        create_midi_clip: (...args: unknown[]) => {
            const request = (args[0] ?? {}) as Record<string, unknown>;
            const init = request.init as { notes?: Array<Record<string, unknown>> } | undefined;
            const clipId = mockAddMidiClip({
                trackId: request.trackId == null ? null : String(request.trackId),
                startSec: Number(request.startSec ?? 0),
                lengthSec: Number(request.lengthSec ?? 4),
                name: request.name == null ? undefined : String(request.name),
                pitchSource:
                    request.pitchSource === true
                        ? { enabled: true, options: { ...MOCK_PITCH_OPTIONS_DEFAULT } }
                        : null,
                // 第一笔内容随创建一起落地（一次命令 = 一条撤销）。
                notes: init?.notes ?? [],
            });
            const takeId = `${clipId}-take-1`;
            return {
                ok: true,
                clipId,
                takeId,
                snapshot: mockMidiSnapshot(clipId, takeId),
                payload: {
                    ...buildMockTimeline(),
                    created_clip_ids: [clipId],
                    scope_clip_ids: [clipId],
                },
            };
        },
        import_midi_as_host_take: (...args: unknown[]) => {
            const clipId = mockAddMidiClip({
                trackId: args[2] == null ? null : String(args[2]),
                startSec: Number(args[3] ?? 0),
                lengthSec: 4,
                name: "Imported MIDI",
                pitchSource:
                    args[10] === true
                        ? { enabled: true, options: { ...MOCK_PITCH_OPTIONS_DEFAULT } }
                        : null,
                notes: [
                    { start_sec: 0, end_sec: 1, note: 60, velocity: 100, channel: 0 },
                    { start_sec: 1, end_sec: 2, note: 64, velocity: 100, channel: 0 },
                    { start_sec: 2, end_sec: 3, note: 67, velocity: 100, channel: 0 },
                    { start_sec: 3, end_sec: 4, note: 72, velocity: 100, channel: 0 },
                ],
            });
            return {
                ...buildMockTimeline(),
                imported_clip_id: clipId,
                created_clip_ids: [clipId],
            };
        },
        import_midi_as_take: (...args: unknown[]) => {
            const clipId = mockAddMidiClip({
                trackId: args[2] == null ? null : String(args[2]),
                startSec: Number(args[3] ?? 0),
                lengthSec: 4,
                name: "Imported MIDI",
                pitchSource:
                    args[10] === true
                        ? { enabled: true, options: { ...MOCK_PITCH_OPTIONS_DEFAULT } }
                        : null,
                notes: [
                    { start_sec: 0, end_sec: 1, note: 60, velocity: 100, channel: 0 },
                    { start_sec: 1, end_sec: 2, note: 64, velocity: 100, channel: 0 },
                    { start_sec: 2, end_sec: 3, note: 67, velocity: 100, channel: 0 },
                    { start_sec: 3, end_sec: 4, note: 72, velocity: 100, channel: 0 },
                ],
            });
            return { ...buildMockTimeline(), created_clip_ids: [clipId] };
        },
        split_midi_clip_tracks: (...args: unknown[]) => {
            const clipId = String(args[0] ?? "");
            const source = mockAddedClips.find((clip) => clip.id === clipId);
            const startSec = Number(source?.start_sec ?? 0);
            mockAddedClips.splice(
                mockAddedClips.findIndex((clip) => clip.id === clipId),
                1,
            );
            mockMidiNotes.delete(clipId);
            const created = [0, 1].map((index) =>
                mockAddMidiClip({
                    startSec,
                    lengthSec: 2,
                    name: `Split ${index + 1}`,
                    notes: [
                        {
                            start_sec: 0,
                            end_sec: 2,
                            note: 60 + index * 7,
                            velocity: 100,
                            channel: 0,
                        },
                    ],
                }),
            );
            return { ...buildMockTimeline(), created_clip_ids: created };
        },
        get_clip_syllable_spans: (...args: unknown[]) => {
            const clipId = String(args[0] ?? "");
            const spans = mockSyllableSpans.get(clipId) ?? [];
            return {
                ok: true,
                clipId,
                takeId: `${clipId}_take_1`,
                sourceSpansSec: spans,
                sourceNotes: spans.map(() => null),
                sourceEventIds: spans.map(
                    (span) => `${span.startSec.toFixed(9)}:${span.endSec.toFixed(9)}`,
                ),
                analyzedWindowSec: mockSyllableWindow(clipId),
                algorithm: "level_vad+pitch_stability+spectral_onset",
                algorithmVersion: 1,
                analyzed: spans.length > 0,
            };
        },
        analyze_clip_syllables: (...args: unknown[]) => {
            if (Array.isArray(args[0])) {
                return {
                    results: args[0].map((id) => mockAnalyzeClipSyllables(String(id))),
                };
            }
            return mockAnalyzeClipSyllables(String(args[0] ?? ""));
        },
        get_param_block_view: (...args: unknown[]) => {
            const root = String(args[0] ?? "");
            const stored = mockParamBlockViews.get(root) ?? {
                editRevision: 0,
                blocks: [],
                edits: { schemaVersion: 2, revision: 0, blocks: [] },
            };
            return {
                ok: true,
                editRevision: stored.editRevision,
                layoutKey: "",
                framePeriodMs: 5,
                blocks: stored.blocks,
                orphanCount: 0,
                analysisPending: false,
                curveRevision: 0,
                edits: stored.edits,
            };
        },
        set_param_block_edits: (...args: unknown[]) => {
            const input = (args[0] ?? {}) as {
                rootTrackId?: string;
                expectedEditRevision?: number;
                edits?: unknown[];
            };
            const root = String(input.rootTrackId ?? "");
            const current = mockParamBlockViews.get(root);
            const expected = input.expectedEditRevision ?? 0;
            if (current && current.editRevision !== expected) {
                throw new Error("Conflict: parameter block edits changed");
            }
            const edits = {
                schemaVersion: 2 as const,
                revision: expected + 1,
                blocks: Array.isArray(input.edits) ? input.edits : [],
            };
            mockParamBlockViews.set(root, { editRevision: edits.revision, blocks: [], edits });
            return {
                ok: true,
                editRevision: edits.revision,
                layoutKey: "",
                framePeriodMs: 5,
                blocks: [],
                orphanCount: 0,
                analysisPending: false,
                curveRevision: 0,
                edits,
            };
        },
        restore_game_param_blocks: (...args: unknown[]) => {
            const input = (args[0] ?? {}) as { rootTrackId?: string };
            const root = String(input.rootTrackId ?? "");
            const current = mockParamBlockViews.get(root);
            const edits = {
                schemaVersion: 2 as const,
                revision: (current?.editRevision ?? 0) + 1,
                blocks: [],
            };
            mockParamBlockViews.set(root, { editRevision: edits.revision, blocks: [], edits });
            return {
                ok: true,
                editRevision: edits.revision,
                layoutKey: "",
                framePeriodMs: 5,
                blocks: [],
                orphanCount: 0,
                analysisPending: false,
                curveRevision: 0,
                edits,
            };
        },
        ping: () => ({ ok: true }),
        get_runtime_info: () => ({
            ok: true,
            device: "mock",
            model_loaded: false,
            audio_loaded: false,
            has_synthesized: false,
            is_playing: false,
            playback_target: null,
            gpuBackend: "CPU",
        }),
        /**
         * 取时间轴全量快照。
         *
         * 与 `select_clip` / `select_track` 返回**同一形状**：真实后端这三个命令都
         * 返回 `to_payload()`，其中**总是**带 `selected_clip_id` /
         * `selected_track_id`。前端的 `selectTrackRemote.fulfilled` 正是在
         * `selected_clip_id !== undefined` 时才会用后端记住的选中覆盖前端状态，
         * 因此 mock 若省略该字段就会**掩盖**"点空白切轨时选中被复活"的缺陷。
         */
        get_timeline_state: () => buildMockTimeline(),
        /**
         * 静音检测（干跑）：返回**固定几何**的假静音区。
         *
         * 真实后端做的是能量分析（浏览器里无法复现），而内核的「静音预览红色覆盖层」
         * 只消费区域几何——给固定区域即可在 mock 下验证绘制与钳制路径。
         * 区域取每个 clip 的中段 30% 与后段 15%（全部落在 clip 本体之内）。
         */
        analyze_clip_silence: (...args: unknown[]) => {
            const clipIds = Array.isArray(args[0]) ? (args[0] as unknown[]).map(String) : [];
            const clips = (timeline.clips ?? []) as Array<Record<string, unknown>>;
            const reports = clipIds.flatMap((clipId) => {
                const clip = clips.find((item) => item.id === clipId);
                if (clip === undefined) return [];
                const startSec = Number(clip.start_sec) || 0;
                const lengthSec = Number(clip.length_sec) || 0;
                const regions = [
                    {
                        startSec: startSec + lengthSec * 0.25,
                        endSec: startSec + lengthSec * 0.55,
                    },
                    {
                        startSec: startSec + lengthSec * 0.8,
                        endSec: startSec + lengthSec * 0.95,
                    },
                    // 第三段**故意越界**（后端区域越过 clip 末端）：用于验证渲染端
                    // 把区间钳制在 clip 本体内——不钳制会把红色画到相邻 clip 上。
                    {
                        startSec: startSec + lengthSec * 1.05,
                        endSec: startSec + lengthSec * 1.2,
                    },
                ];
                return [
                    {
                        clipId,
                        ok: true,
                        fullySilent: false,
                        totalSilentSec: regions.reduce(
                            (sum, region) => sum + (region.endSec - region.startSec),
                            0,
                        ),
                        regions,
                    },
                ];
            });
            return { ok: true, reports };
        },
        get_playback_state: () => ({
            ok: true,
            is_playing: false,
            playhead_sec: 12.5,
            playback_anchor_sec: 12.5,
            bpm: MOCK_BPM,
            project_sec: MOCK_PROJECT_SEC,
            duration_sec: MOCK_PROJECT_SEC,
        }),
        get_ui_settings: () => ({ ...mockUiSettings }),
        get_auto_backup_settings: () => ({ ok: true, enabled: false, intervalMinutes: 10 }),
        get_recording_settings: () => ({ ok: true }),
        get_recording_state: () => ({ ok: true, isRecording: false }),
        get_recording_devices: () => ({ ok: true, devices: [] }),
        get_recording_apps: () => ({ ok: true, apps: [] }),
        get_export_audio_defaults: () => ({ ok: true }),
        get_gpu_devices: () => ({ ok: true, devices: [] }),
        get_onnx_status: () => ({ ok: true, available: false }),
        // 浏览器 mock 里 vslib 永远不可用 —— 与"没有 Windows 原生 DLL"一致，
        // 也让算法列表的隐藏分支在 `?mock=1` 下始终可被看到。
        get_vslib_status: () => ({
            compiled: false,
            available: false,
            version: null,
            error: "mock: vslib unavailable",
        }),
        get_dml_adapters: () => ({ ok: true, adapters: [] }),
        // ── 波形（假数据）────────────────────────────────────────────
        get_waveform_mipmap_binary: (...args: unknown[]) => {
            const sourcePath = String(args[0] ?? "");
            const level = Number(args[1] ?? 0);
            const levels = getMockWaveformLevels(sourcePath);
            return levels[level] ?? "";
        },
        // 逐源结果数组：一条源出错只影响它自己那条（与真实后端同一契约）。
        batch_get_waveform_mipmap: (...args: unknown[]) => {
            const paths = Array.isArray(args[0]) ? (args[0] as unknown[]) : [];
            return paths.map((path) => {
                const key = String(path);
                return {
                    path: key,
                    ok: true,
                    pending: false,
                    data: getMockWaveformLevels(key),
                    error: null,
                };
            });
        },
        preload_waveform_mipmap: () => ({ ok: true }),
        /**
         * 处理器参数清单（dev-only）。
         *
         * 【为什么必须有它】`getVisibleSecondaryParamIds` 依赖后端返回的处理器参数
         * 才能列出副参数曲线。此前 mock 未实现本方法，参数编辑器里**只有主参数一条
         * 曲线**——而"未选中的其它参数线被染色"这类缺陷的前提就是**有多条曲线**。
         *
         * 【为什么必须含 volume / pan / dyn】混音级参数是所有算法共通的
         * （见后端 `renderer/common_params.rs` 的 `COMMON_MIX_PARAMS`），前端据此
         * 渲染工具栏最右侧的「音量 / 动态」药丸。mock 若只给算法专有参数，音量 /
         * 动态面板在浏览器里**根本无法进入**，而「可听结果波形」（响度映射）正是
         * 只在这两个面板下才挂载的路径 —— 与它相关的性能与渲染缺陷都无法验证。
         * 这里按后端同一份值域（volume 0..2、pan −1..1、dyn 0..2）列出。
         */
        get_processor_params: () => [
            {
                id: "tension",
                display_name: "Tension",
                group: "Voice",
                kind: {
                    type: "automation_curve",
                    unit: "",
                    default_value: 0.5,
                    min_value: 0,
                    max_value: 1,
                },
            },
            {
                id: "breathiness",
                display_name: "Breathiness",
                group: "Voice",
                kind: {
                    type: "automation_curve",
                    unit: "",
                    default_value: 0.5,
                    min_value: 0,
                    max_value: 1,
                },
            },
            {
                id: "volume",
                display_name: "Volume",
                group: "Mix",
                kind: {
                    type: "automation_curve",
                    unit: "×",
                    default_value: 1.0,
                    min_value: 0.0,
                    max_value: 2.0,
                },
            },
            {
                id: "pan",
                display_name: "Pan",
                group: "Mix",
                kind: {
                    type: "automation_curve",
                    unit: "",
                    default_value: 0.0,
                    min_value: -1.0,
                    max_value: 1.0,
                },
            },
            {
                id: "dyn",
                display_name: "Dynamics",
                group: "Mix",
                kind: {
                    type: "automation_curve",
                    unit: "×",
                    default_value: 1.0,
                    min_value: 0.0,
                    max_value: 2.0,
                },
            },
        ],
        /**
         * 参数曲线（dev-only 合成数据）。
         *
         * 【为什么必须有它】此前 mock 未实现本方法，Proxy 兜底返回 `{ ok: true }`
         * ——而 `usePianoRollData` 需要 `orig` / `edit` 才能画出任何曲线。结果是
         * **参数编辑器里根本没有曲线可看**，任何与曲线渲染相关的缺陷（例如"选区
         * 存在时未选中的线被染色"）在浏览器里都无法复现，只能靠读代码推断。
         * 这里合成一条有真实形态的曲线（长趋势 + 颤音 + 跳变），使曲线层与生产
         * 环境一样被实际绘制。
         *
         * 【混音级参数走各自的量纲】volume / pan / dyn 的值域与语义都和音高不同
         * （见后端 `renderer/common_params.rs`）：音量是 0..2 的乘性增益、动态是
         * 0..2 的**目标电平**（其 `orig` 是原声基线 —— 正是响度映射用来算增益的
         * 分母）。若沿用音高曲线，音量面板会画出 −6..+10 的越界值，且动态基线为 0
         * 会走"真静音"分支，波形的可听结果映射形同未验证。
         */
        get_param_frames: (...args: unknown[]) => {
            const trackId = String(args[0] ?? "");
            const param = String(args[1] ?? "pitch");
            const startFrame = Math.max(0, Math.floor(Number(args[2] ?? 0)));
            const frameCount = Math.max(1, Math.floor(Number(args[3] ?? 1)));
            const stride = Math.max(1, Math.floor(Number(args[4] ?? 1)));
            const fpMs = 5;
            const orig: number[] = new Array(frameCount);
            const edit: number[] = new Array(frameCount);
            const writes = mockParamWrites.get(mockParamWriteKey(trackId, param));
            for (let i = 0; i < frameCount; i += 1) {
                const frame = startFrame + i * stride;
                const written = writes?.get(frame);
                const t = (frame * fpMs) / 1000;
                if (param === "volume") {
                    // 0..2 的乘性音量曲线（含缓慢起伏与一小段静音）。
                    const v = 1 + 0.45 * Math.sin(t * 0.35) + 0.15 * Math.sin(t * 2.1);
                    orig[i] = v;
                    edit[i] = written ?? v;
                    continue;
                }
                if (param === "dyn") {
                    // 原声基线（0.2..0.9 缓慢起伏）+ 目标电平（基线 × 0.4..1.6）。
                    const base = 0.5 + 0.35 * Math.sin(t * 0.21) + 0.1 * Math.sin(t * 1.3);
                    const baseline = Math.max(0.05, base);
                    orig[i] = baseline;
                    edit[i] = written ?? baseline * (1 + 0.6 * Math.sin(t * 0.17));
                    continue;
                }
                // 长趋势 + 颤音 + 周期性跳变：让曲线有真实的拐角与折返
                const base =
                    MOCK_PITCH_CENTER +
                    Math.sin(t * 0.55) * 6 +
                    Math.sin(t * 7.9) * 0.9 +
                    (Math.floor(t / 6) % 2 === 0 ? 0 : 4);
                orig[i] = base;
                edit[i] = written ?? base + Math.sin(t * 1.7) * 1.2;
            }
            return {
                ok: true,
                root_track_id: trackId,
                param,
                frame_period_ms: fpMs,
                start_frame: startFrame,
                orig,
                edit,
                reference_kind: "source_curve",
                analysis_pending: false,
                analysis_progress: 1,
                pitch_edit_user_modified: false,
                pitch_edit_backend_available: true,
            };
        },
        set_param_frames: (...args: unknown[]) => {
            const trackId = String(args[0] ?? "");
            const param = String(args[1] ?? "");
            const startFrame = Math.max(0, Math.floor(Number(args[2] ?? 0)));
            const values = Array.isArray(args[3]) ? (args[3] as unknown[]) : [];
            if (!trackId || !param) return { ok: false, error: "mock: track/param required" };
            const key = mockParamWriteKey(trackId, param);
            let writes = mockParamWrites.get(key);
            if (writes === undefined) {
                writes = new Map<number, number>();
                mockParamWrites.set(key, writes);
            }
            for (let index = 0; index < values.length; index += 1) {
                const value = Number(values[index]);
                if (!Number.isFinite(value)) continue;
                writes.set(startFrame + index, value);
            }
            return { ok: true };
        },
        set_transport: () => ({ ok: true }),
        set_project_length: () => ({ ok: true }),
        /**
         * 选中 clip：记住选中并返回全量快照。
         *
         * 与真实后端同形（`select_clip` → `tl.select_clip(...)` → `to_payload()`）：
         * - 传 `null` 表示清空选中（前端"点空白"用的是**本地** reducer，不会走到
         *   这里，所以后端会一直记着旧值——这正是需要保真的语义）；
         * - 选中一条存在的 clip 时，真实后端还会把 `selected_track_id` 跟到该
         *   clip 所在轨道（`state.rs::select_clip`）；前端以此决定参数编辑器的
         *   编辑目标，不保真会让"点 clip 切轨"这条路径在 mock 下失真。
         */
        select_clip: (...args: unknown[]) => {
            const clipId = args[0] == null ? null : String(args[0]);
            mockSelectedClipId = clipId;
            if (clipId !== null) {
                const clips = buildMockTimeline().clips as Array<Record<string, unknown>>;
                const trackId = clips.find((clip) => clip.id === clipId)?.track_id;
                if (trackId != null) mockSelectedTrackId = String(trackId);
            }
            return buildMockTimeline();
        },
        /**
         * 切换当前轨道：记住轨道焦点并返回全量快照，**刻意不修改
         * `mockSelectedClipId`**——真实后端的 `select_track` 也只改
         * `selected_track_id`，快照里的 `selected_clip_id` 仍是上次选中的 clip。
         * 前端 `selectTrackRemote.fulfilled` 会据此"恢复"该 clip，因此这条路径
         * 必须能真正观察到该字段，否则缺陷不可复现。
         */
        select_track: (...args: unknown[]) => {
            const trackId = args[0] == null ? null : String(args[0]);
            if (trackId !== null) mockSelectedTrackId = trackId;
            return buildMockTimeline();
        },
        // 与真实后端同语义：部分字段合并进内存"配置文件"。pywebview 通道的
        // 调用形状是 invoke("save_ui_settings", { settings })，第一参即包裹对象。
        save_ui_settings: (...args: unknown[]) => {
            const wrapper = (args[0] ?? {}) as { settings?: Record<string, unknown> };
            Object.assign(mockUiSettings, wrapper.settings ?? {});
            return { ok: true };
        },
        // ── 渲染缓存 ────────────────────────────────────────────────
        // mock 没有磁盘缓存：返回全零但字段齐全的统计（enabled=true 保持面板
        // 可见），清理/打开目录按"无事发生"成功返回。
        get_render_cache_stats: () => ({
            ok: true,
            enabled: true,
            dir: "/mock/render-cache",
            writable: true,
            totalBytes: 0,
            entries: 0,
            byKind: [],
            sessionHits: 0,
            sessionMisses: 0,
            sessionStored: 0,
            sessionWriteErrors: 0,
            sessionAccepted: 0,
            maxSizeBytes: 4096 * 1024 * 1024,
            maxAgeDays: 90,
        }),
        clear_render_cache: () => ({ ok: true, removedFiles: 0, removedBytes: 0 }),
        open_render_cache_dir: () => ({ ok: true, path: "/mock/render-cache" }),
        // ── Take 声道模式 / 假立体声扫描 ────────────────────────────
        // 与真实后端同形：返回**携带刚写入字段**的全量时间轴快照（写入由
        // mockTakeChannelModes 记住，buildMockTimeline 写进 take 载荷）。
        set_clip_take_channel_mode: (...args: unknown[]) => {
            const takeId = String(args[1] ?? "");
            if (takeId) mockTakeChannelModes.set(takeId, Number(args[2] ?? 0));
            return buildMockTimeline();
        },
        scan_and_convert_fake_stereo: () => {
            // mock 数据里没有可折叠素材：scanned 报全部 clip，converted 恒 0
            //（真实转换在浏览器里无法复现，字段齐全即可让状态栏分支走到）。
            const clips = (buildMockTimeline().clips ?? []) as Array<Record<string, unknown>>;
            return { ok: true, scanned: clips.length, converted: 0 };
        },
        // ── 工程笔记 / 参数手势 ─────────────────────────────────────
        set_project_notes: (...args: unknown[]) => ({
            ok: true,
            project: { notes_markdown: String(args[0] ?? "") },
        }),
        record_param_selection_step: () => ({ ok: true }),
        // 真实转换在浏览器里无法复现：字段齐全的"零转换"结果让调用方走成功分支。
        convert_mix_param: () => ({ ok: true, convertedFrames: 0, skippedFrames: 0 }),
        // ── 记事本（内存附件库 / 剪贴板暂存）────────────────────────
        notebook_put_asset: (...args: unknown[]) => {
            const assetId = String(args[0] ?? "");
            const dataBase64 = String(args[4] ?? "");
            if (!assetId || !dataBase64) {
                return { ok: false, error: "mock: assetId / dataBase64 required" };
            }
            mockNotebookAssets.set(assetId, {
                kind: args[1] === "clip_payload" ? "clip_payload" : "image",
                ext: String(args[2] ?? ""),
                mime: args[3] == null ? "" : String(args[3]),
                dataBase64,
                meta: args[5] ?? null,
            });
            return { ok: true, assetId, byteLen: base64ByteLen(dataBase64) };
        },
        notebook_read_asset: (...args: unknown[]) => {
            const asset = mockNotebookAssets.get(String(args[0] ?? ""));
            if (!asset) return { ok: true, missing: true };
            return { ok: true, mime: asset.mime || undefined, base64: asset.dataBase64 };
        },
        notebook_list_assets: () => ({
            ok: true,
            assets: [...mockNotebookAssets.entries()].map(([id, asset]) => ({
                id,
                kind: asset.kind,
                ext: asset.ext,
                mime: asset.mime,
                byteLen: base64ByteLen(asset.dataBase64),
                createdAtMs: Date.now(),
                meta: asset.meta,
                hasData: true,
            })),
        }),
        notebook_remove_asset: (...args: unknown[]) => ({
            ok: true,
            removed: mockNotebookAssets.delete(String(args[0] ?? "")),
        }),
        notebook_prune_assets: () => {
            const removed = mockNotebookAssets.size;
            mockNotebookAssets.clear();
            return { ok: true, removed };
        },
        // mock 里没有本地文件系统：读文件按失败返回（调用方有各自的错误兜底）。
        notebook_read_file_base64: () => ({ ok: false, error: "mock: fs read not supported" }),
        // 剪贴板载荷是 MessagePack 字节流，mock 无法解析出摘要；按"暂存不可读"
        // 返回（写入成功、读取空），界面显示为空暂存而非报错。
        notebook_write_clipboard_payload: () => ({ ok: true }),
        notebook_read_clipboard_payload: () => ({ ok: true, available: false }),
        notebook_read_clipboard_image: () => ({ ok: true, available: false }),
        // 涉及系统对话框的导出 / 另存：按"用户取消"返回，调用方当作无害 no-op。
        notebook_export_document: () => ({ ok: true, canceled: true }),
        notebook_save_asset_as: () => ({ ok: true, canceled: true }),
        begin_undo_group: () => ({ ok: true }),
        end_undo_group: () => ({ ok: true }),
    };
}

/**
 * 安装 mock 后端。
 *
 * 流程：构造方法表 → 用 Proxy 包一层（未实现的方法返回 `{ ok: true }`）→ 挂到
 * `window.pywebview.api`。`services/invoke.ts` 会优先命中已存在的 `window.pywebview.api`，
 * 因此不会进入 1.5s 的等待分支。
 *
 * 特殊说明：`{ ok: true }` 而不是 `null`——前端多数调用点会读 `result.ok` 或直接
 * 解构字段，返回对象比返回 null 更不容易触发空指针。
 *
 * @returns 无返回值。
 */
/**
 * 记录写操作的入参（截断深拷贝）到 `window.__mockArgs`。
 *
 * 用途：调几何相关手势（trim / 拖拽）时需要核对**实际提交的数值**——截图只能看
 * 趋势，方向与数值必须读参数。只记 `set_ / move_ / update_ / save_` 前缀的方法，
 * 避免把只读查询的参数也堆进来。
 *
 * @param method 被调用的后端方法名。
 * @param args 位置参数。
 */
function recordWriteArgs(method: string, args: unknown[]): void {
    /*
     * `edit_midi_take` 也记：它是"一笔写"里唯一携带 `step` 的命令，
     * 是「撤销列表里这一步叫什么」的第一段证据（第二段是 `get_history_state`）。
     */
    if (!/^(set_|move_|update_|save_|edit_)/.test(method) || args.length === 0) return;
    const holder = window as unknown as {
        __mockArgs?: Record<string, unknown>;
        __mockArgsAll?: Record<string, unknown[]>;
    };
    const record = holder.__mockArgs ?? {};
    try {
        record[method] = JSON.parse(JSON.stringify(args[0]));
    } catch {
        record[method] = String(args[0]);
    }
    holder.__mockArgs = record;
    // 完整位置参数（`__mockArgs` 只记第一个参数，多参数命令——如
    // `set_clip_active_take(clipId, takeId, checkpoint)`——无法只靠它核对）。
    const all = holder.__mockArgsAll ?? {};
    try {
        all[method] = JSON.parse(JSON.stringify(args)) as unknown[];
    } catch {
        all[method] = args.map((arg) => String(arg));
    }
    holder.__mockArgsAll = all;
}

export function installMockBackend(): void {
    const handlers = buildHandlers();
    /** 调用轨迹（本文件内诊断用；不暴露到 window）。 */
    const calls: string[] = [];
    const api = new Proxy(handlers, {
        get(target, property) {
            if (typeof property !== "string") return undefined;
            // 关键：绝不能把 then / catch / finally 暴露成函数。invoke 层会
            // `await` 本对象，Promise 解析协议检测到 thenable 就会调用 `then`
            // 等待其回调——而假实现不会回调 resolve，导致 await 永久挂起
            // （表现为所有 invoke 卡死、界面停在"正在刷新运行时…"）。
            if (property === "then" || property === "catch" || property === "finally") {
                return undefined;
            }
            const existing = target[property];
            if (existing !== undefined) {
                return (...args: unknown[]) => {
                    calls.push(property);
                    recordWriteArgs(property, args);
                    return existing(...args);
                };
            }
            // 未实现的方法：返回一个恒为 `{ ok: true }` 的假实现。
            return (...args: unknown[]) => {
                calls.push(`${property}(fallback)`);
                recordWriteArgs(property, args);
                return { ok: true };
            };
        },
    });

    (window as unknown as { pywebview?: { api: unknown } }).pywebview = { api };

    /*
     * 验收脚本的**夹具入口**（dev-only，仅 `?mock=1`）。
     *
     * 【为什么需要它】浏览器门禁要造"rate = 2 / 倒放 / 转调 / 换速度"这类片段，
     * 而它们只能由后端状态决定。让脚本走一条 dev 出口，比在 UI 里模拟十几次
     * 拖动可靠得多 —— 门禁验证的是**编辑器如何读这份状态**，不是"如何造出它"。
     * 生产构建不打包本模块（见 main.tsx 的 `import.meta.env.DEV`）。
     */
    (window as unknown as { __mockMidi?: unknown }).__mockMidi = {
        addClip: (args: Parameters<typeof mockAddMidiClip>[0]) => mockAddMidiClip(args),
        /**
         * 直接注入一条**完整后端形状**的 clip（混合 Take 夹具）。
         *
         * 【为什么不能复用 addClip】addClip 只建"一条 MIDI Take"的片段；
         * 混合 Take 需要 takes[] 里同时有音频与多条 MIDI，且 active 是音频。
         * 这里只把 take 级音符登记进 `mockMidiTakeNotes`，其余字段原样透传。
         */
        addRawClip: (clip: Record<string, unknown>) => {
            const id = String(clip.id ?? "");
            if (!id) throw new Error("addRawClip: id required");
            const takes = Array.isArray(clip.takes) ? clip.takes : [];
            for (const take of takes) {
                const entry = take as Record<string, unknown>;
                const takeId = String(entry.id ?? "");
                const notes = entry.midi_take_note_data;
                if (!takeId || !Array.isArray(notes)) continue;
                mockMidiTakeNotes.set(
                    id + "::" + takeId,
                    notes.map((note) => ({ ...(note as Record<string, unknown>) })),
                );
            }
            mockAddedClips.push({ ...clip });
            mockSelectedClipId = id;
            return id;
        },
        setNotes: (clipId: string, notes: Array<Record<string, unknown>>) => {
            const next = notes.map((note) => ({ ...note }));
            sortMockNotes(next);
            mockMidiNotes.set(String(clipId), next);
            return true;
        },
        setTempo: (clipId: string, tempo: Parameters<typeof mockMidiTempoFrom>[0]) => {
            mockMidiTakeTempo.set(String(clipId), mockMidiTempoFrom(tempo));
            return true;
        },
        /** 注册一个"磁盘上存在的 .mid"及其内容跨度（拖放伪影门禁的夹具）。 */
        setFileSummary: (path: string, summary: Record<string, unknown>) => {
            mockFileSummaries.set(String(path), { ...summary });
            return true;
        },
        timeline: () => buildMockTimeline(),
        /** 把夹具恢复到静态基线（门禁之间互不污染）。 */
        reset: () => {
            mockAddedClips.length = 0;
            mockAddedTracks.length = 0;
            mockMidiNotes.clear();
            mockMidiTakeNotes.clear();
            mockMidiTakeMeta.clear();
            mockMidiPreview.clear();
            mockMidiTakeTempo.clear();
            mockFileSummaries.clear();
            mockHistoryRecords.length = 1;
        },
    };
}
