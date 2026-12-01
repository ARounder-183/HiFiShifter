/**
 * MIDI 编辑器的读数气泡（**唯一**的实现，见 `useMidiReadout` 的头注）。
 *
 * 两个节点都常驻、都由 `useMidiReadout` 命令式写入（`textContent` +
 * `transform` + `display`）。本组件是**纯静态**的：它不读任何 state，
 * 因此指针移动不会让它（或它的父级）重渲染一次。
 *
 * # 样式为什么必须与参数编辑器逐字相同
 *
 * `bg-qt-panel border border-qt-border rounded px-2 py-1 text-qt-xs leading-none text-qt-text`
 * —— 与 `pianoRoll/panel/EditorArea.tsx` 的两个气泡是**同一个字符串**。两个面板并排时
 * 气泡的高度、圆角、内边距、字号、前景/背景都必须一致，否则一眼就能看出"这块是另写的"。
 *
 * # 两个节点的类名必须逐字相同
 *
 * 指针气泡与轴列气泡只是**锚点**不同（一个跟指针、一个贴左列右缘），视觉必须是
 * 同一个东西。任何一处多一个 `z-10`、少一个 `rounded`，并排时就会露馅。
 *
 * # 定位为什么必须走 `pointerOverlayStyle`
 *
 * 它把 `clientX/Y` 的小数部分折进合成层 `transform`。手写 `left`/`top` 会让气泡每帧换一个
 * 次像素相位、被反复重栅格化 —— 用户看到的是"气泡跟着走、里面的字在抖"。那个函数有
 * 单测（`pointerOverlayStyle.test.ts`），参数编辑器也已经踩过这个坑。
 */
import type { MidiReadoutApi } from "./useMidiReadout";

/** 与参数编辑器**同一个**气泡类名（改动这里必须同步改 EditorArea）。 */
export const MIDI_READOUT_CLASS =
    "pointer-events-none bg-qt-panel border border-qt-border rounded px-2 py-1 text-qt-xs leading-none text-qt-text";

/** 两个气泡共用的节点类名（**逐字相同**，见头注）。 */
const MIDI_READOUT_NODE_CLASS = `absolute left-0 top-0 z-20 ${MIDI_READOUT_CLASS}`;

export function MidiReadout({ api }: { api: MidiReadoutApi }) {
    return (
        <>
            {/* 指针气泡：手势与悬停共用；文本由命令式层写入。 */}
            <div
                ref={api.pointerRef}
                data-hs-midi-readout="pointer"
                className={MIDI_READOUT_NODE_CLASS}
                style={{
                    display: "none",
                    // 两行读数用 `pre-line`：命令式写入只需要一次 `textContent`，
                    // 不必每帧创建两个子节点。
                    whiteSpace: "pre-line",
                    willChange: "transform",
                }}
                aria-hidden
            />
            {/* 轴列气泡：贴在左轴列右缘。 */}
            <div
                ref={api.axisRef}
                data-hs-midi-readout="axis"
                className={MIDI_READOUT_NODE_CLASS}
                style={{
                    display: "none",
                    whiteSpace: "nowrap",
                    willChange: "transform",
                }}
                aria-hidden
            />
        </>
    );
}
