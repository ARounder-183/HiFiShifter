/**
 * MIDI 编辑器的读数气泡（**唯一**的实现，见 `useMidiReadout` 的头注）。
 *
 * 两个节点都常驻、都由 `useMidiReadout` 命令式写入（`textContent` +
 * `transform` + `display`）。本组件是**纯静态**的：它不读任何 state，
 * 因此指针移动不会让它（或它的父级）重渲染一次。
 *
 * # 样式为什么必须与参数编辑器逐字相同
 *
 * 类名来自 `shared/readoutOverlay.ts` 的 `READOUT_OVERLAY_CLASS` —— 参数编辑器的
 * 两枚气泡用的是**同一个常量**。两个面板并排时，气泡的高度、圆角、内边距、字号、
 * 前景/背景逐像素一致，不可能再出现"这块是另写的"。
 *
 * # 两个节点的类名必须逐字相同
 *
 * 指针气泡与轴列气泡只是**锚点**不同（一个跟指针、一个跟指针的 Y 并对齐指针 X），
 * 视觉必须是同一个东西。任何一处多一个 `z-10`、少一个 `rounded`，并排时就会露馅。
 *
 * # 定位为什么必须走 `readoutTransform`
 *
 * 它把 `clientX/Y` 的小数部分折进合成层 `transform`。手写 `left`/`top` 会让气泡每帧
 * 换一个次像素相位、被反复重栅格化 —— 用户看到的是"气泡跟着走、里面的字在抖"。
 * 那个函数有单测（`pointerOverlayStyle.test.ts`），参数编辑器也已经踩过这个坑。
 */
import { READOUT_OVERLAY_CLASS } from "../shared/readoutOverlay";
import type { MidiReadoutApi } from "./useMidiReadout";

/** 两个气泡共用的节点类名（**逐字相同**，见头注）。 */
const MIDI_READOUT_NODE_CLASS = `absolute left-0 top-0 z-20 ${READOUT_OVERLAY_CLASS}`;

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
            {/* 轴列气泡：与参数编辑器的轴列读数同一个锚点（指针 X / Y）。 */}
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
