/**
 * 16 位通道矩阵：**一份实现，三列**（I305）。
 *
 * 【为什么必须只有一份】同一个 16 位掩码此前有两套 UI：工具条右键菜单里 16 个
 * `AppMenuItemSpec`，试听设置对话框里 16 个手写 `<button className="h-6 w-7 …">`。
 * 两份的取值、顺序、`aria` 语义必然漂移，而"第 13 个通道是哪一位"这种错位在
 * 截图上根本看不出来（它只是把 13 拨成了 12）。
 *
 * 【为什么是 N 列而不是写死三列】三列（听 / 看 / 写）来自 `MidiChannelState`，
 * 而音高来源对话框要的是**同一张通道表的一列**（"这条规则用哪几路"）。写死三列
 * 会逼出第二份组件 —— 于是又回到"两份 UI"。
 *
 * 【为什么不再整颗刷强调色】旧实现 `intent={on ? "primary" : "default"}`：16 颗按钮
 * 全部点亮时是一片同样的强调色，通道身份（16 种色相）在这块唯一的"查表"界面里
 * 完全消失。现在**激活 = 通道色描边 + 左侧 2px 通道色条**，填充保持透明 ——
 * 颜色只表达"是哪个通道"，不表达"开没开"（后者由 `aria-pressed` 与描边承担）。
 *
 * 【为什么"写"列是单选】听与看是集合（16 位掩码），写是**一个值**（新音符落到
 * 哪一路）。同一个矩阵里前两列是多选、第三列是单选 —— 这不是实现细节，是语义。
 * 单选列的每一格因此是 `role="radio"`，多选列是 `aria-pressed`。
 */
import { AppButton } from "../../../ui";
import type { MessageKey } from "../../../i18n/messages";
import {
    midiChannelPaint,
    type MidiChannelTheme,
} from "../../../features/midiEditor/channelIdentity";
import {
    MIDI_CHANNEL_INDICES,
    midiChannelBit,
    type MidiChannelColumn,
} from "../../../features/midiEditor/channels";

/** 一列。 */
export interface MidiChannelMatrixColumn {
    readonly key: MidiChannelColumn;
    /** 列头文案（已翻译）。 */
    readonly label: string;
    /** `multi` = 16 位掩码里的若干位；`single` = 一个通道号。 */
    readonly mode: "multi" | "single";
    /** 多选列：当前掩码。单选列：当前通道号（0–15）。 */
    readonly value: number;
    readonly onToggle: (channel: number) => void;
    /** 「全部」行：只有多选列有（单选列那一格写 `—`）。 */
    readonly onAll?: () => void;
    readonly onNone?: () => void;
}

export interface MidiChannelMatrixProps {
    readonly columns: readonly MidiChannelMatrixColumn[];
    /**
     * 这一枚矩阵的**无障碍名**。
     *
     * 【为什么必须能覆盖】设置对话框里曾经并排两枚（可见 / 试听），它们此前共用一个
     * 名字 —— 屏幕阅读器读到的是两个同名分组，用户分不清哪一个是哪一个。
     */
    readonly label: string;
    readonly t: (key: MessageKey) => string;
    /** 模板文案（「通道 {channel}」这类需要插值的标签）。 */
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
    /**
     * 当前主题（决定色块取哪一套身份色）。
     *
     * 【为什么必填】两套主题同色相、不同明度：拿错一套不会报错，只会让矩阵里的
     * 色块与卷帘里的音符"看起来是两个颜色"。必填把这次判断留给调用方（它知道主题）。
     */
    readonly theme: MidiChannelTheme;
}

/** 一格是不是"亮着"。 */
function cellOn(column: MidiChannelMatrixColumn, channel: number): boolean {
    return column.mode === "multi"
        ? (column.value & midiChannelBit(channel)) !== 0
        : column.value === channel;
}

export function MidiChannelMatrix(props: MidiChannelMatrixProps) {
    const { columns, label, t, tVars, theme } = props;
    const chip = (channel: number) => midiChannelPaint(channel, theme).chip;

    return (
        <div
            role="group"
            aria-label={label}
            data-hs-midi-channel-matrix
            /*
             * 三列宽度固定：通道号 28px + 每列 26px。用 grid 而不是 flex，
             * 因为行与列必须逐格对齐（一个 flex 行在小数宽度下会错开 1px）。
             */
            className="inline-grid items-center gap-x-1 gap-y-0.5"
            style={{
                gridTemplateColumns: "1.75rem repeat(" + String(columns.length) + ", 1.5rem)",
            }}
        >
            {/* 列头：高度与行带头部同档（24px）。 */}
            <span aria-hidden />
            {columns.map((column) => (
                <span
                    key={"head-" + column.key}
                    data-hs-midi-channel-column-head={column.key}
                    className="hs-type-caption h-6 text-center leading-6 text-qt-text-muted"
                >
                    {column.label}
                </span>
            ))}
            {MIDI_CHANNEL_INDICES.map((channel) => (
                <ChannelRow
                    key={channel}
                    channel={channel}
                    columns={columns}
                    chip={chip(channel)}
                    tVars={tVars}
                />
            ))}
            {/* 「全部」行：多选列给全选 / 全不选，单选列写 —（没有"全部通道"这个写入值）。 */}
            <span className="hs-type-caption text-qt-text-muted">{t("midi_channel_all")}</span>
            {columns.map((column) => (
                <AllCell key={"all-" + column.key} column={column} t={t} />
            ))}
        </div>
    );
}

function ChannelRow({
    channel,
    columns,
    chip,
    tVars,
}: {
    readonly channel: number;
    readonly columns: readonly MidiChannelMatrixColumn[];
    readonly chip: string;
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
}) {
    return (
        <>
            <span className="flex items-center gap-1 hs-type-caption tabular-nums">
                {/* 色块 = 通道身份的唯一图例。矩阵是用户"查表"的地方。 */}
                <span
                    aria-hidden
                    data-hs-midi-channel-chip={channel}
                    className="inline-block size-1.5 shrink-0 rounded-[var(--qt-radius-sm)]"
                    style={{ background: chip }}
                />
                {String(channel + 1)}
            </span>
            {columns.map((column) => {
                const on = cellOn(column, channel);
                return (
                    <AppButton
                        key={column.key}
                        size="sm"
                        intent="default"
                        {...(column.mode === "multi"
                            ? { "aria-pressed": on }
                            : { role: "radio", "aria-checked": on })}
                        aria-label={tVars("midi_channel_cell", {
                            channel: channel + 1,
                            column: column.label,
                        })}
                        data-hs-midi-channel-button={channel}
                        data-hs-midi-channel-column={column.key}
                        data-on={on ? "true" : undefined}
                        className="relative h-[22px] w-6 overflow-hidden px-0"
                        style={on ? { borderColor: chip } : undefined}
                        onClick={() => column.onToggle(channel)}
                    >
                        {on ? (
                            <span
                                aria-hidden
                                className="absolute left-0 top-0 h-full w-0.5"
                                style={{ background: chip }}
                            />
                        ) : null}
                        {column.mode === "multi" ? (
                            on ? (
                                <CheckGlyph />
                            ) : (
                                String(channel + 1)
                            )
                        ) : on ? (
                            <DotGlyph />
                        ) : (
                            <RingGlyph />
                        )}
                    </AppButton>
                );
            })}
        </>
    );
}

function AllCell({
    column,
    t,
}: {
    readonly column: MidiChannelMatrixColumn;
    readonly t: (key: MessageKey) => string;
}) {
    if (column.mode === "single") {
        return <span className="hs-type-caption text-center text-qt-text-muted">—</span>;
    }
    const all = column.onAll;
    const none = column.onNone;
    return (
        <span className="flex items-center justify-center gap-0.5">
            <AppButton
                size="sm"
                intent="default"
                aria-label={t("midi_channel_all")}
                data-hs-midi-channel-all={column.key}
                className="h-[22px] w-3 px-0"
                onClick={() => all?.()}
            >
                <CheckGlyph />
            </AppButton>
            <AppButton
                size="sm"
                intent="default"
                aria-label={t("midi_channel_none")}
                data-hs-midi-channel-none={column.key}
                className="h-[22px] w-3 px-0"
                onClick={() => none?.()}
            >
                <SlashGlyph />
            </AppButton>
        </span>
    );
}

/*
 * 选中态用**几何**表达，不用 `●` / `○` 字符：字符的字形随字体、字号与
 * 回退链变化，同一个"开"在 Windows / macOS / 日文字体下会变成三种大小。
 * 这三个 SVG 只吃 `currentColor`，颜色仍由通道身份色与文字色决定。
 */
function CheckGlyph() {
    return (
        <svg aria-hidden viewBox="0 0 12 12" width="12" height="12" fill="none">
            <path
                d="M2.5 6.2 5 8.6 9.6 3.4"
                stroke="currentColor"
                strokeWidth="1.6"
                strokeLinecap="round"
                strokeLinejoin="round"
            />
        </svg>
    );
}

function DotGlyph() {
    return (
        <svg aria-hidden viewBox="0 0 12 12" width="12" height="12">
            <circle cx="6" cy="6" r="3" fill="currentColor" />
        </svg>
    );
}

function RingGlyph() {
    return (
        <svg aria-hidden viewBox="0 0 12 12" width="12" height="12" fill="none">
            <circle cx="6" cy="6" r="2.6" stroke="currentColor" strokeWidth="1.2" />
        </svg>
    );
}

function SlashGlyph() {
    return (
        <svg aria-hidden viewBox="0 0 12 12" width="12" height="12" fill="none">
            <path d="M3 9 9 3" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
        </svg>
    );
}
