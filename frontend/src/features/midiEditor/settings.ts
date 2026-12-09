/**
 * MIDI 编辑器的**独立**网格 / 吸附 / 默认值设置片。
 *
 * # 为什么必须是独立的一份
 *
 * 时间轴的吸附服务于「clip 边界 / 光标」，MIDI 的吸附服务于「音符起止 / 网格」：
 * 常用划分不同（时间轴常驻 1/4，MIDI 常驻 1/16）、作用对象不同。此前 MIDI 直接读
 * session.snapEnabled / session.grid / session.timelineSnap，于是：
 *
 * - 用户为了把音符对到 1/16，必须把整个工程的吸附网格改成 1/16；
 * - 关掉时间轴吸附（想让 clip 自由摆放）会连带让 MIDI 音符不再吸附；
 * - 工具条的网格下拉写的是**全局** grid —— 改 MIDI 网格等于改时间轴网格。
 *
 * 这三条都是「同一个词在两个地方指两件事」的症状。本模块把 MIDI 的这一份单独拿出来，
 * 随 UI 设置落盘（`persistUiSettings`），与全局吸附互不影响。
 *
 * # 默认值
 *
 * - grid = 1/16：MIDI 编辑最常见的划分（16 分音符 = 一格）；
 * - snapEnabled = true：能画就对格，是 DAW 的出厂手感；
 * - swingEnabled = false：不让新用户莫名其妙画歪；
 * - noteLength = 1/16：与 grid 同步，随后可独立设置；
 * - defaultVelocity = 100、defaultChannel = 0：与旧实现的硬编码值一致，
 *   因此迁移不会改变既有用户的画音符结果。
 */

import type { GridSize, TimeUnit } from "../session/sessionTypes";
import { VALID_TIME_UNITS } from "../session/sessionSlice/settings";
import { VALID_GRID_SIZES } from "../session/sessionSlice/settings";
import { DEFAULT_MIDI_SNAP_TARGETS, type MidiSnapTargets } from "./snapTargets";
import { normalizeNoteColorMode, type MidiNoteColorMode } from "./noteColor";
import { clampChannelMask } from "./clamps";
import {
    DEFAULT_MIDI_LANES,
    migrateLegacyMidiLanes,
    normalizeMidiLanes,
    type MidiLaneSpec,
} from "./lanes";

/** MIDI 编辑器自己的设置片（持久化到 UI 设置）。 */
export interface MidiEditorSettings {
    /** 显示网格 / 吸附划分。 */
    grid: GridSize;
    /** MIDI 吸附总开关（与时间轴 session.snapEnabled 无关）。 */
    snapEnabled: boolean;
    /** 是否启用 swing 网格（只影响显示与吸附位置）。 */
    swingEnabled: boolean;
    /** Swing 强度（0..100）。 */
    swingPercent: number;
    /** 新音符的默认长度。 */
    noteLength: GridSize;
    /** 新音符的默认力度（0..127）。 */
    defaultVelocity: number;
    /** 新音符的默认通道（0..15）。 */
    defaultChannel: number;
    /**
     * **试听总开关**（点击 / 绘制 / 拖动时发一个短音）。
     *
     * 【为什么与监听分开】监听（preview.enabled）决定「时间轴播放时这条 MIDI 响不响」，
     * 试听决定「我点它的时候响不响」。合成一个开关的后果是：关掉监听（很常见的操作，
     * 因为你在听音频轨）之后，点音符**一声不响** —— 用户以为编辑器坏了。
     * 两条语义必须两条开关。
     */
    auditionEnabled: boolean;
    /**
     * **编辑时试听**：画音符、拖音符的音高时各发一个短音。
     *
     * 【为什么是一个字段而不是两个】"绘制试听"与"拖动试听"曾经是两个开关，而它们
     * 回答的是同一个问题 —— "我改内容的时候要不要听见它"。分成两个的后果是：
     * 想安静地排版的人要关两次，而只关掉其中一个的人得到的是**一半有声音**的
     * 编辑器，界面上没有任何东西解释为什么。
     *
     * 两条粒度仍然各自存在（画 = 每一枚新音符响一次；拖 = 只在主音符音高真的变了
     * 时响，去重 + 60ms 节流，见 `useMidiAudition`），只是它们共用一个开关。
     */
    auditionWhileEditing: boolean;
    /** 是否显示同片段其他 take 的鬼影音符。 */
    showGhosts: boolean;
    /**
     * 显示网格是否跟随工程全局网格。
     *
     * 【为什么默认 false】它只影响**显示**，不影响吸附；默认关闭意味着 MIDI 网格
     * 永远是用户自己设定的那一份。打开它是给「我希望 MIDI 网格跟时间轴一致」的人
     * 一个显式开关 —— 而不是像旧实现那样暗中用 session.grid 覆盖。
     */
    followArrangeGrid: boolean;
    /**
     * 时间轴上选中 MIDI 片段时，编辑器是否自动换源。
     *
     * 【为什么默认关】REAPER 的 "Sync to selection" 也是默认关：打开它意味着
     * 在时间轴上点任何一条 MIDI 片段都会把当前编辑器从 A 换到 B —— 用户正在 A 上
     * 排音符时点了一下 B 看长度，工作区就换了。换源永远是显式行为，除非用户要求跟随。
     */
    followSelection: boolean;
    /**
     * 控制器**行栈**：0..4 条行（见 `features/midiEditor/lanes`）。
     *
     * 【为什么是一个数组而不是一个枚举】同时看两条（力度 + CC11）是同一次编辑的
     * 常态；"哪一条"与"多高"也必须是同一份数据 —— 分成两个字段时，任何一方都能
     * 单独把行栈压成一条缝。空数组 = 行栈里没有行（与 `laneVisible` 正交：
     * 隐藏行栈不丢配置）。
     */
    lanes: MidiLaneSpec[];
    /** 行栈是否展开（工具条按钮左键）。与 `lanes` 正交 —— 隐藏不丢配置。 */
    laneVisible: boolean;
    /** 新音符是否吸附到当前音阶（±1 半音内才修正）。 */
    scaleSnap: boolean;
    /**
     * **卷帘标尺的单位**。
     *
     * 【为什么 MIDI 有自己的一份】卷帘的网格是**音乐**时值（十六分音符、小节线），
     * 而工程的主单位默认是秒 —— 于是同一根标尺上"格子是小节、刻度是秒"，两个
     * 坐标系并排。钢琴卷帘的标尺默认应当是 `小节.拍`：用户在这一格里画的是
     * 音符，不是秒数。
     *
     * 【为什么不提供"跟随工程"】一个开关两个来源就是分叉；想用秒就选秒。
     */
    rulerUnit: TimeUnit;
    /**
     * 音符块上的**标签**：不写 / 通道号 / 时值 / 两者都写。
     *
     * 【为什么是一个四值枚举而不是两个开关】"通道号"与"时值"写在同一枚音符的
     * 右端，两个开关能造出四种状态，其中"都关"与"都开"是清楚的，而"只开时值"
     * 与"只开通道"要靠用户自己记住哪个开关对应哪个数字。一个下拉把四种状态
     * 变成四个**名字**。
     *
     * 默认 `both`：16 个色相在色觉障碍用户眼里可能塌缩成 3–4 组，两位通道号是
     * **唯一**与色觉无关的冗余编码；而"这枚是十六分还是八分"正是数像素永远数不
     * 准的那件事。两者都只在"放得下"时出现（宽 ≥ 44px、行高阈值见画布）。
     */
    noteLabels: MidiNoteLabels;
    /**
     * 与其他 take 的**差异高亮**（F-07）。
     *
     * 【为什么与 `showGhosts` 分开】"显示鬼影"回答"另一个 take 里有什么"，
     * 差异高亮回答"我们差在哪"。前者是背景，后者是结论 —— 想要后者的人通常
     * 也希望看到前者，但反过来不成立（只想看着参考弹）。
     */
    highlightTakeDiff: boolean;
    /**
     * 音符**着色模式**（F-06）：通道身份 / 力度 / 音高。
     *
     * 【为什么是一个模式而不是三个叠加层】一块像素只能有一种含义。通道色回答
     * "谁在响"，力度色回答"多强"，音高色回答"走到哪" —— 同时开三种等于三种都不
     * 回答。默认 `channel`：它是既有的身份编码，也是 16 路 take 最需要的那一维。
     */
    noteColorMode: MidiNoteColorMode;
    /**
     * 上一次用过的**试听掩码**（16 位）：工具条通道按钮左键的"全开 ↔ 回到上次"记忆位。
     *
     * 【它不是"试听通道"本身】试听通道住在快照的 `preview.channels`（后端持久化、
     * 与时间轴播放共用）。这个字段只记住"我上一次把过滤关掉时是哪几路"，让左键
     * 一次点击就能回到那组。
     *
     * 改名前它叫 `channelMask`，注释写的是"试听通道掩码（1 = 试听该通道）" —— 一个
     * 不存在的语义：试听控制器根本不看通道（`audition.start(pitch, 100, null)`）。
     *
     * 【为什么与 `visibleChannels` 是两个字段】后者回答"我想**看**哪几路"。把"我不想听
     * 弦乐"静默升级成"我看不见弦乐"是一次语义升级 —— 用户会以为音符丢了。
     */
    lastAudibleChannels: number;
    /**
     * **可见**通道掩码（16 位，1 = 画出来 / 可选）。
     *
     * 【为什么与 `lastAudibleChannels` 是两个字段】后者是"上一次那组试听掩码"的
     * 记忆位，它回答"我想**看**哪几路"。把"我不想听弦乐"静默升级成"我看不见弦乐"
     * 是一次语义升级 —— 用户会以为音符丢了。两个开关、两个字段，但共用同一个 16 位矩阵。
     *
     * 【隐藏即不参与】被隐藏的音符不画、不参与框选与全选 —— 否则用户会"看不见地"
     * 改到它们。这是"隐藏"与"静音"的分界：静音仍然可见、可编辑，只是不发声。
     */
    visibleChannels: number;
    /**
     * 参数编辑器的预览是否跟随 {@link visibleChannels}（N-01）。
     *
     * 【为什么是一个开关】"我把弦乐藏了"是**编辑器**里的意图：背景层若照样画它们，
     * 用户会看到点不到、选不中的音符块，以为界面坏了。但"隐藏"也可能是为了在密集
     * 段落里看清当前这一轨 —— 那时背景层留着全貌反而是有用的。默认跟随（与编辑器
     * 同一掩码），需要全貌的人关掉它。
     */
    previewFollowsChannelFilter: boolean;
    /**
     * 吸附**目标集合**（网格 / 内容长度末端 / 播放头 / 音符）。
     *
     * 【为什么默认只开网格】音符吸附在密集处会"到处吸"—— 用户想挪半格，结果吸到了
     * 隔壁音符的尾巴；内容长度末端只对"内容比片段短"的 take 有意义；播放头吸附会
     * 让"在光标附近画一枚"变成"画在光标上"。三者都存在，但默认关。
     *
     * 【为什么没有"片段边界"】它曾经在这里。而编辑器的 x 轴是 take 源域秒、片段长度
     * 是工程域秒 —— 两者只在 rate = 1、未裁剪、不 Loop 时恰好相等。"吸附到片段边界"
     * 因此是一条**指向另一个时间域**的目标，它在变速片段上吸到的位置与用户看到的
     * 边界差一截。这条目标已删除（见 `snapTargets`）。
     */
    snapTargets: MidiSnapTargets;
    /**
     * 命令带（`Ctrl+K`）的**最近使用**：最多 `MIDI_PALETTE_RECENT_MAX` 条。
     *
     * 【为什么是字符串而不是 `MidiEditCommand[]`】设置片是**持久化格式**，它不该
     * 依赖组件层的命令联合 —— 那个联合每加一条命令都会让"读一份旧设置"多一个
     * 类型边界。这里只存字符串，读出时由命令带用 `isMidiEditCommand` 过滤：
     * 已删除的命令**自然消失**，不需要迁移。
     *
     * 【为什么它算设置而不是会话状态】"我常用哪几条命令"是跨工程、跨重启的偏好，
     * 与"我上次滚到第几秒"不是一类东西。
     */
    paletteRecent: string[];
    /**
     * 打开 MIDI 编辑器时，面板太矮就**自动最大化一次**（I300 / I311）。
     *
     * 【为什么默认开】默认布局给这个面板 296px，而卷帘只剩 90px。要求每个新用户
     * 先去设置里打开一个开关，等于让"打开就能用"变成"配一次才能用"。
     * 关掉它的人得到的是"打开时不改我的布局"，那是明确的偏好，必须尊重。
     */
    maximizeOnOpen: boolean;
}

/**
 * 音符块上的**标签**。
 *
 * 四个值而不是两个开关：两个开关能造出四种状态，其中两种（"只开通道" / "只开时值"）
 * 要靠用户自己记住哪个开关对应哪个数字。一个下拉把四种状态变成四个**名字**。
 */
export type MidiNoteLabels = "none" | "channel" | "length" | "both";

/** 标签的合法值（下拉与归一化共用同一份清单）。 */
export const MIDI_NOTE_LABELS: readonly MidiNoteLabels[] = ["none", "channel", "length", "both"];

/** 是不是一个合法的标签值（坏值一律退回上一次的值）。 */
export function isMidiNoteLabels(value: unknown): value is MidiNoteLabels {
    return typeof value === "string" && MIDI_NOTE_LABELS.includes(value as MidiNoteLabels);
}

/** 标签里要不要写通道号。 */
export function noteLabelsShowsChannel(labels: MidiNoteLabels): boolean {
    return labels === "channel" || labels === "both";
}

/** 标签里要不要写时值。 */
export function noteLabelsShowsLength(labels: MidiNoteLabels): boolean {
    return labels === "length" || labels === "both";
}

/**
 * 片段长度的可拖范围（秒）。
 *
 * `min` = 50ms（比最细网格还短，但仍是"一个片段"）；`max` = 10 分钟
 * （防一次误拖把长度拖成天文数字 —— 长度会写回宿主，改回来要再拖一次）。
 */
export const MIDI_ITEM_LENGTH = {
    min: 0.05,
    max: 600,
} as const;

/**
 * 把任意长度夹进 `MIDI_ITEM_LENGTH` 并去掉浮点尾巴（1ms 取整）。
 *
 * 【为什么取整在这里】长度会写回宿主（`D_LENGTH`）。`0.30000000000000004`
 * 这种尾巴在 REAPER 里表现为"item 右缘比网格差一点点"，而用户永远调不回来。
 *
 * 【为什么住在 `settings` 而不是组件层】它只依赖 `MIDI_ITEM_LENGTH` 这一组
 * 常量，而常量在这里。此前它住在 `components/.../midiItemTarget`，于是
 * `features` 层任何需要"一个合法的片段长度"的纯函数（循环区写回、内容长度
 * 收口）都只能绕开它、自己写一遍 `Math.max/Math.min` —— 两份夹取就是两个
 * 上界，迟早在某条分支上不一致。
 */
export function clampMidiItemLength(lengthSec: number): number {
    if (!Number.isFinite(lengthSec)) return MIDI_ITEM_LENGTH.min;
    const clamped = Math.max(MIDI_ITEM_LENGTH.min, Math.min(MIDI_ITEM_LENGTH.max, lengthSec));
    return Math.round(clamped * 1000) / 1000;
}

/** 出厂默认值。 */
export const DEFAULT_MIDI_EDITOR_SETTINGS: MidiEditorSettings = {
    grid: "1/16",
    snapEnabled: true,
    swingEnabled: false,
    swingPercent: 0,
    noteLength: "1/16",
    defaultVelocity: 100,
    defaultChannel: 0,
    auditionEnabled: true,
    auditionWhileEditing: true,
    showGhosts: false,
    followArrangeGrid: false,
    followSelection: false,
    lanes: [...DEFAULT_MIDI_LANES],
    laneVisible: true,
    scaleSnap: false,
    rulerUnit: "barBeats",
    noteLabels: "both",
    highlightTakeDiff: false,
    noteColorMode: "channel",
    lastAudibleChannels: 0xffff,
    visibleChannels: 0xffff,
    previewFollowsChannelFilter: true,
    snapTargets: DEFAULT_MIDI_SNAP_TARGETS,
    paletteRecent: [],
    maximizeOnOpen: true,
};

/**
 * 「恢复默认设置」的作用范围：**设置片里的字段**，不含行栈。
 *
 * 【为什么不含行栈】行栈是用户一条一条搭出来的布局（源 + 通道 + 高度），它是
 * **工作区**而不是**偏好** —— 它没有"出厂值"可言。把它一起重置等于用一次点击丢掉
 * 一个布局，而设置对话框里根本没有"行栈"这一节，用户没有任何地方可以预期这件事。
 * 行栈的删改在行头菜单里，一条一行，可撤销。
 *
 * 【为什么是一个函数而不是 `{...DEFAULT}`】"哪些字段算设置、哪些算工作区"是一条
 * 需要写下来的判据。散在调用点的展开表达式里，下一个人加字段时不会知道这里还有个
 * 例外清单；写成一个函数之后，它就是唯一的那份清单。
 */
export function midiSettingsDefaultsForReset(current: MidiEditorSettings): MidiEditorSettings {
    return {
        ...DEFAULT_MIDI_EDITOR_SETTINGS,
        lanes: current.lanes,
        laneVisible: current.laneVisible,
    };
}

/** 合法的网格划分（与 session 同一份词表，避免两处枚举漂移）。 */
export function isGridSize(value: unknown): value is GridSize {
    return typeof value === "string" && VALID_GRID_SIZES.has(value as GridSize);
}

/** 标尺单位：只接受工程认识的那四个（坏值退回上一次的值）。 */
export function isTimeUnit(value: unknown): value is TimeUnit {
    return typeof value === "string" && VALID_TIME_UNITS.has(value as TimeUnit);
}

/**
 * MIDI 编辑器**自己能选出来**的网格划分（见 {@link MIDI_GRID_SIZE_CHOICES}）。
 *
 * 【为什么不是 `isGridSize`】session 的词表有 21 档，MIDI 的控件只摆 13 档（去掉
 * 1/1d、1/2t 之类在音符编辑里没人用的划分）。用宽词表做归一化，手改过的配置可以
 * 写进一个 **UI 选不出来**的值：下拉框当场显示空白，用户再也调不回来。
 *
 * 判据只有一条：**UI 能选出的值 = 归一化接受的值**。
 */
export function isMidiGridChoice(value: unknown): value is GridSize {
    return typeof value === "string" && MIDI_GRID_SIZE_CHOICES.includes(value as GridSize);
}

function clampInt(value: unknown, fallback: number, min: number, max: number): number {
    const n = Number(value);
    if (!Number.isFinite(n)) return fallback;
    return Math.max(min, Math.min(max, Math.round(n)));
}

function clampNumber(value: unknown, fallback: number, min: number, max: number): number {
    const n = Number(value);
    if (!Number.isFinite(n)) return fallback;
    return Math.max(min, Math.min(max, n));
}

function bool(value: unknown, fallback: boolean): boolean {
    return typeof value === "boolean" ? value : fallback;
}

/**
 * 归一化：把任意输入（旧设置 / 损坏的 JSON / 局部 patch）收敛成完整设置片。
 *
 * 【为什么不在 reducer 里写字段级 if】持久化载荷来自磁盘，任何字段都可能是
 * 旧类型 / 缺失 / 被手改过。逐字段归一化让「读进来一份坏设置」永远退化成
 * 「用默认值」，而不是让某个字段变成 undefined 后在渲染期崩掉。
 */
export function normalizeMidiEditorSettings(
    base: MidiEditorSettings,
    patch:
        | (Partial<MidiEditorSettings> & LegacyMidiLaneSettings & LegacyMidiSettingFields)
        | null
        | undefined,
): MidiEditorSettings {
    const input = patch ?? {};
    return {
        grid: isMidiGridChoice(input.grid) ? input.grid : base.grid,
        snapEnabled: bool(input.snapEnabled, base.snapEnabled),
        swingEnabled: bool(input.swingEnabled, base.swingEnabled),
        swingPercent: clampNumber(input.swingPercent, base.swingPercent, 0, 100),
        noteLength: isMidiGridChoice(input.noteLength) ? input.noteLength : base.noteLength,
        defaultVelocity: clampInt(input.defaultVelocity, base.defaultVelocity, 0, 127),
        defaultChannel: clampInt(input.defaultChannel, base.defaultChannel, 0, 15),
        auditionEnabled: bool(input.auditionEnabled, base.auditionEnabled),
        auditionWhileEditing: resolveAuditionWhileEditing(input, base),

        showGhosts: bool(input.showGhosts, base.showGhosts),
        followArrangeGrid: bool(input.followArrangeGrid, base.followArrangeGrid),
        followSelection: bool(input.followSelection, base.followSelection),
        lanes: resolveLanes(input, base),
        laneVisible: bool(input.laneVisible, base.laneVisible),
        scaleSnap: bool(input.scaleSnap, base.scaleSnap),
        rulerUnit: isTimeUnit(input.rulerUnit) ? input.rulerUnit : base.rulerUnit,
        highlightTakeDiff: bool(input.highlightTakeDiff, base.highlightTakeDiff),
        noteColorMode: normalizeNoteColorMode(input.noteColorMode ?? base.noteColorMode),
        noteLabels: resolveNoteLabels(input, base),
        lastAudibleChannels: clampMask(input.lastAudibleChannels, base.lastAudibleChannels),
        visibleChannels: clampMask(input.visibleChannels, base.visibleChannels),
        previewFollowsChannelFilter: bool(
            input.previewFollowsChannelFilter,
            base.previewFollowsChannelFilter,
        ),
        snapTargets: resolveSnapTargets(input.snapTargets, base.snapTargets),
        paletteRecent: resolvePaletteRecent(input.paletteRecent, base.paletteRecent),
        maximizeOnOpen: bool(input.maximizeOnOpen, base.maximizeOnOpen),
    };
}

/**
 * 旧版本落盘过的**试听 / 标签**字段（**只读**，用于迁移）。
 *
 * 【为什么单独一个类型】它们已经从 `MidiEditorSettings` 里删掉了；留在这里是为了
 * 让"读旧载荷"这件事在类型上可见，而不是在 normalize 里用 `as any` 抹过去。
 */
interface LegacyMidiSettingFields {
    readonly auditionWhileDrawing?: unknown;
    readonly auditionWhileDragging?: unknown;
    readonly showChannelBadge?: unknown;
    readonly showNoteLength?: unknown;
}

/**
 * 编辑时试听：新字段优先；否则把**两个旧粒度**折叠成一个。
 *
 * 【为什么是"任一为 true ⇒ true"】两个旧开关是同一个动作的两个粒度。用户把它们
 * 关掉一个，说明他想要"安静一点的编辑"，而不是"一半有声音" —— 折叠成"都关"会
 * 让他丢掉另一个还开着的意图；折叠成"任一为 true"保留的是"他至少想要一种试听"。
 * 两者都缺省时沿用 base（不是 false：缺省 ≠ 关掉）。
 */
function resolveAuditionWhileEditing(
    input: Partial<MidiEditorSettings> & LegacyMidiSettingFields,
    base: MidiEditorSettings,
): boolean {
    if (typeof input.auditionWhileEditing === "boolean") return input.auditionWhileEditing;
    if (input.auditionWhileDrawing === undefined && input.auditionWhileDragging === undefined) {
        return base.auditionWhileEditing;
    }
    return input.auditionWhileDrawing === true || input.auditionWhileDragging === true;
}

/**
 * 音符标签：新字段优先；否则把**两个旧开关**映射成四值枚举的笛卡尔积。
 */
function resolveNoteLabels(
    input: Partial<MidiEditorSettings> & LegacyMidiSettingFields,
    base: MidiEditorSettings,
): MidiNoteLabels {
    if (isMidiNoteLabels(input.noteLabels)) return input.noteLabels;
    if (input.showChannelBadge === undefined && input.showNoteLength === undefined) {
        return base.noteLabels;
    }
    const channel = input.showChannelBadge === true;
    const length = input.showNoteLength === true;
    if (channel && length) return "both";
    if (channel) return "channel";
    if (length) return "length";
    return "none";
}

/**
 * 归一化行栈，并把**旧版本落盘过的 lane 字段**迁移过来。
 *
 * 旧载荷里有 `lane: "velocity" | "expression"` 与 `laneHeightPx`，没有 `lanes`。
 * 迁移只在 `lanes` **缺失**时发生：一旦用户有了行栈，旧字段就该被忽略，
 * 而不是每次读设置都把它拼回去。
 */
function resolveLanes(
    input: Partial<MidiEditorSettings> & LegacyMidiLaneSettings,
    base: MidiEditorSettings,
): MidiLaneSpec[] {
    if (input.lanes !== undefined) return normalizeMidiLanes(input.lanes, base.lanes);
    if (input.lane !== undefined || input.laneHeightPx !== undefined) {
        return migrateLegacyMidiLanes({
            lane: input.lane,
            laneHeightPx: input.laneHeightPx,
        });
    }
    return base.lanes;
}

/**
 * 旧版本落盘过的 lane 字段（**只读**，用于迁移）。
 *
 * 【为什么单独一个类型】它们已经从 `MidiEditorSettings` 里删掉了；留在这里是为了
 * 让"读旧载荷"这件事在类型上可见，而不是在 normalize 里用 `as any` 抹过去。
 */
interface LegacyMidiLaneSettings {
    readonly lane?: unknown;
    readonly laneHeightPx?: unknown;
}

/**
 * 吸附目标：逐位布尔归一化（缺字段 = 沿用 base）。
 *
 * 【旧载荷里的 `item` 去哪了】它吸的是一个幻影数（画布长度 = 内容 + 1 小节），
 * 那个目标已经被删除。旧载荷里的 `item` 被**忽略**（不是迁移到 `contentEnd`：
 * 用户打开的是"片段边界"，不是"内容末端"，替他改写意图比丢掉一个已经不存在的
 * 目标更糟）。`contentEnd` 自己的出厂默认已经改成 **true**。
 */
function resolveSnapTargets(value: unknown, fallback: MidiSnapTargets): MidiSnapTargets {
    if (value == null || typeof value !== "object") return fallback;
    const record = value as Record<string, unknown>;
    return {
        grid: bool(record.grid, fallback.grid),
        contentEnd: bool(record.contentEnd, fallback.contentEnd),
        playhead: bool(record.playhead, fallback.playhead),
        note: bool(record.note, fallback.note),
    };
}

/**
 * 命令带「最近使用」最多记几条。
 *
 * 【为什么是 8】命令带的默认视图是「最近 + 全部（按组）」；最近那一段必须短到
 * 一屏能看完，否则它就不是"最近"而是第二份全表。8 条约等于"我这两天在反复用的
 * 那几件事"。
 */
export const MIDI_PALETTE_RECENT_MAX = 8;

/**
 * 把一条命令提到最近使用表的最前（去重 + 截断）。
 *
 * 【为什么是纯函数】写入口有两处（命令带执行后、将来菜单执行后若也要记），
 * 而"去重 + 截断"两件事写两遍必然有一处漏掉截断 —— 那会让设置文件随使用无限增长。
 */
export function pushPaletteRecent(recent: readonly string[], command: string): string[] {
    const next = [command, ...recent.filter((entry) => entry !== command)];
    return next.slice(0, MIDI_PALETTE_RECENT_MAX);
}

/**
 * 最近使用表的归一化：只留**非空字符串**、去重、截断。
 *
 * 【为什么不在这里校验"是不是一条真命令"】那需要命令联合，而它在组件层。
 * 已删除的命令在读出时由 `midiCommandPaletteModel` 过滤 —— 顺序反了的话，
 * 每删一条命令都要给设置片加一条迁移。
 */
function resolvePaletteRecent(value: unknown, fallback: readonly string[]): string[] {
    if (!Array.isArray(value)) return [...fallback];
    const seen = new Set<string>();
    const out: string[] = [];
    for (const entry of value) {
        if (typeof entry !== "string" || entry.length === 0) continue;
        if (seen.has(entry)) continue;
        seen.add(entry);
        out.push(entry);
        if (out.length >= MIDI_PALETTE_RECENT_MAX) break;
    }
    return out;
}

/**
 * 通道掩码：坏值退回 `fallback`（**这一次合并**的语义），数值域交给唯一夹取。
 *
 * 【为什么这里还要一层】`clampChannelMask` 回答"这个数作为掩码是什么意思"
 * （坏值 ⇒ 全部通道）；而这里是**补丁合并**：一个坏值应当"保持原样"，不是
 * "变成全部通道"—— 否则改一个无关字段会把用户的通道过滤悄悄打开。
 */
function clampMask(value: unknown, fallback: number): number {
    const n = Number(value);
    if (!Number.isFinite(n)) return fallback;
    return clampChannelMask(n);
}

/**
 * 读一份可能来自持久化的设置载荷。
 *
 * 与 normalize 的差别：这里没有 base，缺失字段一律取出厂默认值。
 */
export function readMidiEditorSettings(value: unknown): MidiEditorSettings {
    if (value == null || typeof value !== "object") return { ...DEFAULT_MIDI_EDITOR_SETTINGS };
    return normalizeMidiEditorSettings(
        DEFAULT_MIDI_EDITOR_SETTINGS,
        value as Partial<MidiEditorSettings> & LegacyMidiLaneSettings & LegacyMidiSettingFields,
    );
}

/** 显示用的网格划分清单（工具条与吸附菜单共用）。 */
export const MIDI_GRID_SIZE_CHOICES: readonly GridSize[] = [
    "1/1",
    "1/2",
    "1/4",
    "1/8",
    "1/16",
    "1/32",
    "1/64",
    "1/4t",
    "1/8t",
    "1/16t",
    "1/4d",
    "1/8d",
    "1/16d",
];
