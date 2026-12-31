/**
 * 工具栏的**工具图标注册表**。
 *
 * 【为什么是一张注册表，而不是几个散落的常量】这些图标原本夹在 Pitch Snap 弹窗状态
 * 与返回对象之间（原在面板模型里，紧挨着工具按钮的渲染处），按需各自命名。于是
 * "哪枚图标是什么"只存在于**变量名**里：复制一段 SVG、改个变量名，就得到两枚
 * 长得一模一样但名字不同的图标，而没有任何东西会反对 —— 本轮报告 2 就是这样来的
 * （「MIDI 吸附」直接复用了「半音吸附」的阶梯图）。
 *
 * 收进注册表之后：
 *   1. 每个图标都带 `data-tool-icon={name}`，于是"这枚图标是什么"在 DOM 里可读，
 *      浏览器验收与排查都不必靠猜；
 *   2. 一条渲染断言把"两两不等"钉死（见 `toolIcons.test.tsx`），像素事实由测试
 *      守护，而不是由命名规范守护 —— 命名规范管不到像素；
 *   3. 缺一枚新图标时，键集合与消费者集合的比对会立刻失败（抽象层不许空转）。
 *
 * 【每个值都是零参纯函数】图标是"按当前状态画一个 SVG"，不是组件实例。做成函数
 * 让"渲染"这件事显式发生一次 —— 传同一个元素实例给两个地方，React 会因为 key
 * 缺失而给出难读的告警，而这里每处都各画一次，谁也不欠谁。
 *
 * 【注册表里没有 pitchSourceOn / pitchSourceOff】音高来源按钮的开关状态由
 * `active`（实心 / 强调色）表达，图标只表达"这是音高来源"。给它画两枚图标等于
 * 把开关塞进图标 —— 与 PitchSnapMenu 头注里"图标画模式，不画开关"是同一条纪律。
 */
import { CursorArrowIcon, Pencil1Icon } from "@radix-ui/react-icons";
import type { ReactElement } from "react";
import type {
    DrawToolMode,
    PitchSnapUnit,
    SelectToolMode,
} from "../../../../features/session/sessionTypes";

/** 三条分段条的几何：两种状态共用，保证切换时轮廓不跳、宽度不漂移。 */
const PARAM_BLOCK_ALWAYS_SHOW_BARS = [
    { x: 1.6, y: 2.9, width: 11.0 },
    { x: 1.6, y: 6.25, width: 8.8 },
    { x: 1.6, y: 9.6, width: 11.6 },
] as const;

/**
 * 工具图标的**唯一**定义处。
 *
 * 键名同时是 `data-tool-icon` 的取值：改名会同时改掉 DOM 事实，因此改名是一次
 * 可被搜索、可被门禁发现的操作，而不是一次无声的重构。
 */
export const TOOL_ICONS = {
    /** 选择族 · 参数线范围选择：光标箭头。 */
    selectCursor: () => <CursorArrowIcon data-tool-icon="selectCursor" />,

    /**
     * 选择族 · 参数块选择：横向分栏的圆角矩形。
     *
     * 与参数组药丸的旧块图标同形，但现在只属于"选择族 → 块选择"这一种子模式，
     * 不再附带眼睛，也不再是第三个工具按钮。
     */
    selectBlock: () => (
        <svg width="14" height="14" viewBox="0 0 15 15" fill="none" data-tool-icon="selectBlock">
            <rect
                x="1.5"
                y="3.5"
                width="12"
                height="8"
                rx="1.5"
                stroke="currentColor"
                strokeWidth="1.2"
            />
            <path d="M5.75 4V11" stroke="currentColor" strokeWidth="1.2" />
            <path d="M9.25 4V11" stroke="currentColor" strokeWidth="1.2" />
        </svg>
    ),

    /** 绘制族 · 自由绘制：铅笔。 */
    drawPencil: () => <Pencil1Icon data-tool-icon="drawPencil" />,

    /**
     * 绘制族 · 直线：一条斜线。
     *
     * 与颤音工具的波形图区分开 —— 两者若共用图标，工具栏上就只剩 tooltip 能说明
     * "现在按下去画的是直线还是颤音"，而 tooltip 需要悬停才看得见。
     */
    drawLine: () => (
        <svg width="15" height="15" viewBox="0 0 15 15" fill="none" data-tool-icon="drawLine">
            <path d="M2 12L13 3" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" />
        </svg>
    ),

    /** 绘制族 · 颤音：一条正弦曲线。 */
    drawVibrato: () => (
        <svg width="15" height="15" viewBox="0 0 15 15" fill="none" data-tool-icon="drawVibrato">
            <path
                d="M1.5 7.5C3 7.5 3 3.5 4.5 3.5C6 3.5 6 11.5 7.5 11.5C9 11.5 9 3.5 10.5 3.5C12 3.5 12 7.5 13.5 7.5"
                stroke="currentColor"
                strokeWidth="1.2"
                strokeLinecap="round"
                strokeLinejoin="round"
            />
        </svg>
    ),

    /**
     * 音高吸附 · 半音：一条四级**阶梯**折线。
     *
     * 阶梯是"按半音一格一格地落"的形状语言：无封闭面、无曲线。
     */
    snapSemitone: () => (
        <svg width="15" height="15" viewBox="0 0 15 15" fill="none" data-tool-icon="snapSemitone">
            <path
                d="M2.5 12.5H6.5V9.5H10.5V5.5H12.5"
                stroke="currentColor"
                strokeWidth="1.3"
                strokeLinecap="round"
                strokeLinejoin="round"
            />
        </svg>
    ),

    /**
     * 音高吸附 · 音阶：三枚**升序矩形**。
     *
     * 三块高度递增 = "落到音阶里的某几个音级上"，纯直角块，与阶梯折线不同族。
     */
    snapScale: () => (
        <svg width="15" height="15" viewBox="0 0 15 15" fill="none" data-tool-icon="snapScale">
            <rect x="2.5" y="10.5" width="4" height="2" rx="0.5" fill="currentColor" />
            <rect x="6.5" y="7.5" width="4" height="2" rx="0.5" fill="currentColor" />
            <rect x="10.5" y="4.5" width="2.5" height="2" rx="0.5" fill="currentColor" />
        </svg>
    ),

    /**
     * 音高吸附 · MIDI 吸附：**一枚音符 + 一条对齐虚线**。
     *
     * 语义是"把音高吸到片段里已有的音符上"，所以画音符（椭圆符头 + 符干 + 符尾），
     * 而不是"再画一条阶梯"。底部三段虚线是"对齐到某一条线"的记号。
     *
     * 【为什么它绝不会与别的图标重复】全仓唯一带**椭圆**的图标：阶梯是折线、
     * 音阶是矩形、颤音是正弦、直线是斜线、块选择是直角矩形、参数块常显是横条。
     * 这条由 `toolIcons.test.tsx` 的"两两不等"断言钉死。
     */
    snapMidiNote: () => (
        <svg width="15" height="15" viewBox="0 0 15 15" fill="none" data-tool-icon="snapMidiNote">
            <ellipse
                cx="5.4"
                cy="9.8"
                rx="2.5"
                ry="1.85"
                transform="rotate(-20 5.4 9.8)"
                fill="currentColor"
            />
            <path d="M7.7 9.6V3.4" stroke="currentColor" strokeWidth="1.15" strokeLinecap="round" />
            <path
                d="M7.7 3.4c1.15.45 2.25.85 3.4 1.1"
                stroke="currentColor"
                strokeWidth="1.15"
                strokeLinecap="round"
            />
            <path
                d="M1.4 13.1h3.1M6.3 13.1h3.1M11.2 13.1h2.4"
                stroke="currentColor"
                strokeWidth="0.9"
                strokeOpacity="0.55"
                strokeLinecap="round"
            />
        </svg>
    ),

    /**
     * 「永远显示参数块」：三条**堆叠的横向分段条**。
     *
     * 【为什么手绘而不是取图标库】参数块的形状语言是"横向被切开的条"（见块工具
     * 图标）。图标库里没有这个语义（RowsIcon 是四条通栏细线，读起来像文本行 /
     * 汉堡菜单）；手绘可以引用同一套形状语言，同时保证**不与任何现有图标重复**。
     * 三个条的宽度不等（11.0 / 8.8 / 11.6）是有意的：等宽会读成"列表"。
     *
     * 【激活态画在图标里】实心 = 常显设置开启、空心 = 关闭，与按钮的 `aria-pressed`
     * 同源。按钮自己还会切 solid / ghost，所以这里只让三条的填充换形式，不另加斜杠、
     * 眼睛等第三套状态语言。两种状态共用同一份几何，切换时不会位移。
     * 空心态用 0.8px 细描边：1.1px 的轮廓在 15px 图标里几乎把三条糊成实心。
     */
    paramBlocksAlwaysShow: (alwaysShow = true) => {
        const fill = alwaysShow ? "currentColor" : "none";
        const stroke = alwaysShow ? undefined : "currentColor";
        return (
            <svg
                width="15"
                height="15"
                viewBox="0 0 15 15"
                fill="none"
                data-tool-icon="paramBlocksAlwaysShow"
                data-hs-param-blocks-always-show-icon={alwaysShow ? "solid" : "outline"}
                aria-hidden="true"
            >
                {PARAM_BLOCK_ALWAYS_SHOW_BARS.map((bar) => (
                    <rect
                        key={bar.y}
                        x={bar.x}
                        y={bar.y}
                        width={bar.width}
                        height="2.5"
                        rx="1.0"
                        fill={fill}
                        stroke={stroke}
                        strokeWidth={stroke ? "0.8" : undefined}
                    />
                ))}
            </svg>
        );
    },
} as const satisfies Record<string, (...args: never[]) => ReactElement>;

/** 注册表里的图标名。`data-tool-icon` 的取值集合与它逐字相同。 */
export type ToolIconName = keyof typeof TOOL_ICONS;

/**
 * 音高吸附模式 → 图标名。
 *
 * 【为什么是一张表而不是三元式】按钮本体与菜单项都要"按当前模式画图标"，
 * 两处各写一次三元式就是两次机会让某一支走错（报告 2 的第二半正是按钮那处：
 * 三元式只有 `scale` 与"其它"两支，于是 `midi_note` 落进了半音图标）。
 * 表是穷尽的：新增模式时 TypeScript 会要求这里补一行。
 *
 * 【为什么 MIDI 编辑器的 MidiSnapMenu 不走这张表】它是**网格吸附**（1/4、1/8…），
 * 没有"吸附到什么音高"这一维，因此它只有一枚网格图标。名字像，语义不同 ——
 * 别把两者合并。
 */
export function snapIconFor(unit: PitchSnapUnit): ToolIconName {
    return unit === "scale" ? "snapScale" : unit === "midi_note" ? "snapMidiNote" : "snapSemitone";
}

/** 选择族当前子模式的图标。 */
export function selectToolIconFor(mode: SelectToolMode): ReactElement {
    return mode === "block" ? TOOL_ICONS.selectBlock() : TOOL_ICONS.selectCursor();
}

/** 绘制族当前工具的图标。 */
export function drawToolIconFor(mode: DrawToolMode): ReactElement {
    return mode === "vibrato"
        ? TOOL_ICONS.drawVibrato()
        : mode === "line"
          ? TOOL_ICONS.drawLine()
          : TOOL_ICONS.drawPencil();
}

/**
 * 生成工具栏要用的图标。
 *
 * 保留这个函数（而不是让调用方各自 `TOOL_ICONS.x()`）是因为两个工具族按钮的
 * 图标是**派生**的：按钮画"当前 / 上次子模式"，菜单画全部选项，两者必须同源。
 *
 * @param currentDrawTool 当前绘制族记忆（决定绘制族按钮图标）。
 * @param selectToolMode 选择族当前 / 上次子模式（决定选择族按钮图标）。
 */
export function buildToolIcons(currentDrawTool: DrawToolMode, selectToolMode: SelectToolMode) {
    return {
        currentDrawToolIcon: drawToolIconFor(currentDrawTool),
        currentSelectToolIcon: selectToolIconFor(selectToolMode),
    };
}
