/**
 * MIDI 编辑器的读数气泡（**唯一**的实现，见 `useMidiReadout` 的头注）。
 *
 * 两个气泡：
 *
 * - **指针气泡**：节点常驻、由手势层命令式写入（`textContent` + `transform`）。
 *   它不进 React 渲染路径，因此拖动一百个音符也不会触发一次重渲染。
 * - **轴列气泡**：由 React state 驱动，贴在左轴列右缘、底边对齐指针。
 *
 * # 样式为什么必须与参数编辑器逐字相同
 *
 * `bg-qt-panel border border-qt-border rounded px-2 py-1 text-qt-xs leading-none text-qt-text`
 * —— 与 `pianoRoll/panel/EditorArea.tsx` 的两个气泡是**同一个字符串**。两个面板并排时
 * 气泡的高度、圆角、内边距、字号、前景/背景都必须一致，否则一眼就能看出"这块是另写的"。
 *
 * # 定位为什么必须走 `pointerOverlayStyle`
 *
 * 它把 `clientX/Y` 的小数部分折进合成层 `transform`。手写 `left`/`top` 会让气泡每帧换一个
 * 次像素相位、被反复重栅格化 —— 用户看到的是"气泡跟着走、里面的字在抖"。那个函数有
 * 单测（`pointerOverlayStyle.test.ts`），参数编辑器也已经踩过这个坑。
 */
import { pointerOverlayStyle } from "../pointerOverlayStyle";
import type { MidiReadoutApi } from "./useMidiReadout";

/** 与参数编辑器**同一个**气泡类名（改动这里必须同步改 EditorArea）。 */
export const MIDI_READOUT_CLASS =
    "pointer-events-none bg-qt-panel border border-qt-border rounded px-2 py-1 text-qt-xs leading-none text-qt-text";

export function MidiReadout({ api }: { api: MidiReadoutApi }) {
    const axis = api.enabled ? api.axis : null;
    return (
        <>
            {/* 指针气泡：位置与文本都由 `useMidiReadout.showPointer` 命令式写入。 */}
            <div
                ref={api.pointerRef}
                data-hs-midi-readout="pointer"
                className={`absolute left-0 top-0 z-20 ${MIDI_READOUT_CLASS}`}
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
            {axis
                ? (() => {
                      const rect = { left: axis.rectLeft, top: axis.rectTop };
                      return (
                          <div
                              data-hs-midi-readout="axis"
                              className={`absolute z-20 ${MIDI_READOUT_CLASS}`}
                              style={{
                                  ...pointerOverlayStyle(axis, rect),
                                  whiteSpace: "nowrap",
                              }}
                          >
                              {axis.text}
                          </div>
                      );
                  })()
                : null}
        </>
    );
}
