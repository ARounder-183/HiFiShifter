/**
 * MIDI 音符编辑器的**编辑器 chrome 配色**：字段表 + 令牌表 + 兜底值。
 *
 * # 这里只留"数据"，不留"取色过程"
 *
 * 取色（读 CSS 变量 → 归一化 → 落到 Canvas2D 能用的写法）住在 `midiCanvasStyle`。
 * 本文件因此是纯数据：一个字段表、一张"字段 → 令牌"的映射，以及三层兜底值。
 * 拆开之前，"某个颜色是不是令牌"只能靠通读 193 行常量表来判断。
 *
 * # 这里不存放"通道颜色"
 *
 * 通道身份色（16 个通道、两套主题、含文字与描边）只有一份，在
 * `features/midiEditor/channelIdentity.ts`。此前这里还有一套 16 色 hex 板，
 * 参数编辑器的只读 MIDI 层消费它 —— 于是同一枚音符在卷帘与 overlay 里是两种颜色。
 * 那份调色板已删除；本文件只保留与**通道无关**的编辑器 chrome：
 * 黑键带、静音、越界、播放头、lane、框选、吸附提示。
 *
 * # 取值约定
 *
 * 除 `playheadLine`（必须是 CSS 变量，见 `PLAYHEAD_COLOR_TOKEN`）之外，
 * 全部是可直接喂给 Canvas2D 的 `rgba()` 字面量。**不要**改成 hex：
 * Canvas2D 的 `strokeStyle` 不解析 `var(...)`，而 hex 会丢掉 alpha 通道的
 * 可调性（本表大量依赖 alpha 做分层）。
 */

import { PLAYHEAD_COLOR_TOKEN } from "../pianoRoll/colors";

/** MIDI 编辑器画布配色。 */
export interface MidiEditorColors {
    /** 黑键行背景带（复刻钢琴黑白交替；方向恒为压暗）。 */
    readonly blackKeyRowBand: string;
    /** 音符底色（静音）：灰，另叠加斜线。 */
    readonly noteMutedFill: string;
    /** 静音音符内的音名（灰底上的深色字，与通道 fill 上的文字分开取）。 */
    readonly noteMutedText: string;
    /** 音符描边（目前只用于静音斜线；音符主体描边来自通道身份色）。 */
    readonly noteBorder: string;
    /**
     * **悬停**描边：比选中柔和一档。
     *
     * 【为什么不能复用 selectedBorder】那个是"已经被选中"的白色高对比边。用它画悬停，
     * 用户只要把鼠标放上去就觉得"这枚被选中了"。悬停是"指针在哪"的提示，必须明显
     * 弱于选中。
     */
    readonly noteHoverBorder: string;
    /**
     * 鬼影音符的填充：**中性灰**，不属于任何通道。
     *
     * 【为什么不能用 noteFill】鬼影是"同片段的其他 take"，它不与当前编辑内容争夺
     * 通道身份；用蓝色填充会让用户以为那条也是当前 take 的音符。
     */
    readonly ghostFill: string;
    /** 通道不可听时的整体 alpha 乘数（0–1）。 */
    readonly noteInaudibleAlpha: number;
    /** 鬼影音符 alpha 乘数（0–1）。 */
    readonly ghostAlpha: number;
    /** 框选区域的填充。 */
    readonly selectionBand: string;
    /** 框选区域的边框。 */
    readonly selectionBorder: string;
    /** 吸附落点提示线（实时 / 终点）。 */
    readonly snapGuide: string;
    /** 吸附起点提示线（锁定，比 `snapGuide` 暗）。 */
    readonly snapGuideLocked: string;
    /** 音阶行高亮带（叠在黑键带之上、音符之下）。 */
    readonly scaleRowBand: string;
    /**
     * 琴键列**键盘焦点行**的底色。
     *
     * 【为什么必须画出来】琴键列可以 Tab 进去、用 ↑/↓ 移动试听焦点、Enter 发声，
     * 但那条"我现在停在哪一行"的位置此前只存在于读数气泡里 —— 而读数受
     * 「弹出展示参数」开关控制。关掉开关之后，键盘用户按 ↑/↓ 只听到声音，
     * 屏幕上没有任何变化。这一条带子就是那个位置本身。
     */
    readonly keyboardFocusRow: string;
    /**
     * 播放窗口**之外**的背景洗色（只作用于背景，音符保持全对比）。
     *
     * 【为什么它是一个独立的字段而不是给音符加 alpha】窗口之外的音符仍然属于用户：
     * 可编辑、会导出。洗背景说的是"这一块背景不会被这条片段播放"，压音符说的是
     * "这块内容不属于你" —— 后者是错的。
     */
    readonly outsideWindowWash: string;
    /** 播放窗口的两条边界线（1 物理像素）。 */
    readonly windowEdge: string;
    /** 播放头竖线（必须是 CSS 变量，与标尺同源）。 */
    readonly playheadLine: string;
    /** 力度柱（默认）。 */
    readonly velocityBar: string;
    /** 力度柱（选中）。 */
    readonly velocityBarSelected: string;
    /** 表情折线。 */
    readonly expressionLine: string;
    /** 表情折线拐点。 */
    readonly expressionPoint: string;
    /**
     * 拐点的**悬停**光晕：比选中弱一档。
     *
     * 【为什么需要它】控制器点只有 3px，没有光晕时"指针在点上"与"指针在空白"
     * 在屏幕上没有区别 —— 用户不知道按下去会抓到一个点还是开始画。
     */
    readonly expressionPointHover: string;
    /**
     * 拐点的**选中**环。
     *
     * 【为什么是环而不是换颜色】点本身就是值的位置；换掉它的填充色会让"值"与
     * "被选中"共用同一个视觉通道。环在点的外面，两个事实各占一处。
     */
    readonly expressionPointSelected: string;
    /** lane 底色（比卷帘略深/略浅，区分带区）。 */
    readonly laneBackground: string;
    /** lane 内的横向参考线。 */
    readonly laneGrid: string;
    /**
     * 控制器行**值轴**的文字色（行带左侧 56px 那一列）。
     *
     * 【为什么几乎不透明】它的 alpha 由 `LANE_AXIS_ALPHA`（0.55）在绘制时统一乘上；
     * 这里再压一次会让两种主题的对比度差出一倍。
     */
    readonly laneScaleText: string;
    /**
     * 派生音高线（音高来源画在音符**之下**的那条 2px 线）。
     *
     * 【为什么是青色】时间轴上"这条 MIDI 在当参考"用的就是青色；两处同色，
     * 用户才能在时间轴与卷帘之间认出"这是同一条线"。
     */
    readonly pitchSourceLine: string;
}

/** 深色主题配色。 */
const DARK: MidiEditorColors = {
    // 深色底接近黑（31），压暗余量小，故 alpha 明显大于浅色主题才能同样看得见
    blackKeyRowBand: "rgba(0,0,0,0.25)",
    noteMutedFill: "rgba(148,163,184,0.50)",
    noteMutedText: "rgba(15,23,42,0.90)",
    noteBorder: "rgba(0,0,0,0.35)",
    // 与选中边（rgba(255,255,255,0.92)）同色相、明显更低对比：看得出"指着"，看不出"选中"。
    noteHoverBorder: "rgba(255,255,255,0.52)",
    ghostFill: "rgba(203,213,225,0.75)",
    noteInaudibleAlpha: 0.35,
    ghostAlpha: 0.18,
    selectionBand: "rgba(100,200,255,0.10)",
    selectionBorder: "rgba(100,200,255,0.45)",
    snapGuide: "rgba(255,200,80,0.85)",
    snapGuideLocked: "rgba(255,200,80,0.40)",
    scaleRowBand: "rgba(255,200,80,0.10)",
    // 与焦点环同一个强调色系（蓝），比音阶带更强一档：它是"光标"，不是"提示"。
    keyboardFocusRow: "rgba(96,165,250,0.28)",
    // 深色底压暗余量小，8% 才看得出"这块不播"；再深就会盖住黑键带。
    outsideWindowWash: "rgba(0,0,0,0.08)",
    windowEdge: "rgba(255,255,255,0.28)",
    playheadLine: PLAYHEAD_COLOR_TOKEN,
    velocityBar: "rgba(96,165,250,0.85)",
    velocityBarSelected: "rgba(147,197,253,1)",
    expressionLine: "rgba(120,200,255,0.90)",
    expressionPoint: "rgba(190,225,255,1)",
    expressionPointHover: "rgba(190,225,255,0.35)",
    expressionPointSelected: "rgba(255,255,255,0.95)",
    laneBackground: "rgba(0,0,0,0.18)",
    laneGrid: "rgba(255,255,255,0.08)",
    laneScaleText: "rgba(255,255,255,0.92)",
    // 与时间轴"这条 MIDI 在当参考"的青色同源：两处同色才是同一条线。
    pitchSourceLine: "rgba(34,211,238,0.95)",
};

/** 浅色主题配色。 */
const LIGHT: MidiEditorColors = {
    blackKeyRowBand: "rgba(0,0,0,0.06)",
    noteMutedFill: "rgba(120,130,145,0.55)",
    noteMutedText: "rgba(15,23,42,0.90)",
    noteBorder: "rgba(255,255,255,0.55)",
    noteHoverBorder: "rgba(15,23,42,0.52)",
    ghostFill: "rgba(71,85,105,0.75)",
    noteInaudibleAlpha: 0.35,
    ghostAlpha: 0.18,
    selectionBand: "rgba(0,116,200,0.10)",
    selectionBorder: "rgba(0,116,200,0.45)",
    snapGuide: "rgba(200,120,20,0.90)",
    snapGuideLocked: "rgba(200,120,20,0.42)",
    scaleRowBand: "rgba(200,120,20,0.12)",
    keyboardFocusRow: "rgba(37,99,235,0.22)",
    outsideWindowWash: "rgba(0,0,0,0.06)",
    windowEdge: "rgba(0,0,0,0.18)",
    playheadLine: PLAYHEAD_COLOR_TOKEN,
    velocityBar: "rgba(37,99,235,0.85)",
    velocityBarSelected: "rgba(29,78,216,1)",
    expressionLine: "rgba(0,116,200,0.90)",
    expressionPoint: "rgba(12,74,140,1)",
    expressionPointHover: "rgba(0,116,200,0.30)",
    expressionPointSelected: "rgba(37,99,235,1)",
    laneBackground: "rgba(0,0,0,0.04)",
    laneGrid: "rgba(0,0,0,0.08)",
    laneScaleText: "rgba(15,23,42,0.85)",
    pitchSourceLine: "rgba(8,145,178,0.95)",
};

/**
 * 每个颜色字段读**哪一个**主题令牌。
 *
 * 【为什么令牌与兜底分开】令牌是"用户换主题时应该跟着变的那一份"；兜底只在
 * 读取不到时（测试环境、被裁掉的样式表）才用。两者写在一起时，很容易把兜底
 * 当成真值 —— 于是画布又变成一个不跟主题的私有调色板。
 */
export type MidiEditorColorField = Exclude<
    keyof MidiEditorColors,
    "noteInaudibleAlpha" | "ghostAlpha"
>;

export interface MidiEditorColorToken {
    /** CSS 变量名（`--qt-*`）。 */
    readonly token: string;
    /** 令牌本身带 alpha 时不需要它；需要额外压透明时给一个 0–1 的乘数。 */
    readonly alpha?: number;
}

export const MIDI_EDITOR_COLOR_TOKENS: Readonly<
    Record<MidiEditorColorField, MidiEditorColorToken>
> = {
    blackKeyRowBand: { token: "--qt-midi-black-key-band" },
    noteMutedFill: { token: "--qt-midi-note-muted-fill" },
    noteMutedText: { token: "--qt-midi-note-muted-text" },
    noteBorder: { token: "--qt-graph-grid-strong" },
    noteHoverBorder: { token: "--qt-text" },
    ghostFill: { token: "--qt-midi-ghost-fill" },
    selectionBand: { token: "--qt-midi-selection-band" },
    selectionBorder: { token: "--qt-midi-selection-border" },
    snapGuide: { token: "--qt-snap-clip" },
    snapGuideLocked: { token: "--qt-snap-clip", alpha: 0.4 },
    scaleRowBand: { token: "--qt-snap-clip", alpha: 0.12 },
    keyboardFocusRow: { token: "--qt-midi-focus-row" },
    outsideWindowWash: { token: "--qt-midi-outside-window" },
    windowEdge: { token: "--qt-midi-window-edge" },
    playheadLine: { token: "--qt-playhead" },
    velocityBar: { token: "--qt-accent", alpha: 0.85 },
    velocityBarSelected: { token: "--qt-accent" },
    expressionLine: { token: "--qt-accent", alpha: 0.9 },
    expressionPoint: { token: "--qt-accent" },
    expressionPointHover: { token: "--qt-accent", alpha: 0.3 },
    expressionPointSelected: { token: "--qt-text", alpha: 0.95 },
    laneBackground: { token: "--qt-midi-lane-bg" },
    laneGrid: { token: "--qt-graph-grid-weak" },
    laneScaleText: { token: "--qt-text", alpha: 0.9 },
    pitchSourceLine: { token: "--qt-snap-selection" },
};

/**
 * 兜底值：**按令牌**给一份（不是按字段）。
 *
 * 【为什么按令牌】同一个令牌会被多个字段读（`--qt-accent` 服务力度柱 / 折线 / 拐点），
 * 而读取器的缓存键就是令牌名 —— 按字段给兜底会出现"第二个字段拿到第一个字段的兜底"。
 * 同一个令牌只有一个兜底，缓存与兜底才自洽。
 *
 * 【为什么只有一套（深色）】兜底只在"令牌读不到"时生效（测试、被裁掉的样式表）；
 * 真正决定深浅的是 `index.css` 里的两套变量。测试要覆盖两套主题时，由测试自己把
 * 令牌装到 `documentElement` 上（见 `midiEditorColors.test.ts`）。
 */
/**
 * 两套主题的**完整调色板**（兜底 + 测试的安装源）。
 *
 * 令牌表是"字段 → 令牌"，这张表是"主题 → 每个字段应该是什么颜色"。两者都只有一份，
 * 于是"某个字段漏了令牌"在类型上就红（`MIDI_EDITOR_COLOR_TOKENS` 是完整 Record）。
 */
export const MIDI_EDITOR_COLOR_PALETTES: Readonly<Record<"dark" | "light", MidiEditorColors>> = {
    dark: DARK,
    light: LIGHT,
};

export const MIDI_EDITOR_TOKEN_FALLBACKS: Readonly<Record<string, string>> = {
    "--qt-midi-black-key-band": MIDI_EDITOR_COLOR_PALETTES.dark.blackKeyRowBand,
    "--qt-midi-note-muted-fill": MIDI_EDITOR_COLOR_PALETTES.dark.noteMutedFill,
    "--qt-midi-note-muted-text": MIDI_EDITOR_COLOR_PALETTES.dark.noteMutedText,
    "--qt-midi-ghost-fill": MIDI_EDITOR_COLOR_PALETTES.dark.ghostFill,
    "--qt-midi-selection-band": MIDI_EDITOR_COLOR_PALETTES.dark.selectionBand,
    "--qt-midi-selection-border": MIDI_EDITOR_COLOR_PALETTES.dark.selectionBorder,
    "--qt-midi-lane-bg": MIDI_EDITOR_COLOR_PALETTES.dark.laneBackground,
    "--qt-midi-focus-row": MIDI_EDITOR_COLOR_PALETTES.dark.keyboardFocusRow,
    "--qt-midi-outside-window": MIDI_EDITOR_COLOR_PALETTES.dark.outsideWindowWash,
    "--qt-midi-window-edge": MIDI_EDITOR_COLOR_PALETTES.dark.windowEdge,
    // 这几个是**不透明**的兜底：字段会在它们之上再乘一个 alpha（力度柱 0.85、
    // 折线 0.9…）。兜底本身带 alpha 会让"选中 / 未选中"算出同一个值。
    "--qt-graph-grid-strong": "rgba(255, 255, 255, 0.22)",
    "--qt-text": "#d0d0d0",
    "--qt-snap-clip": "#f59e0b",
    "--qt-playhead": "#f05a5a",
    "--qt-accent": "#3b82f6",
    "--qt-graph-grid-weak": "rgba(255, 255, 255, 0.1)",
    "--qt-snap-selection": "#22d3ee",
};
