// @vitest-environment jsdom
/**
 * 读数层的三条契约（用户报告的第 5 条：没适配「弹出展示参数」）。
 *
 * 1. **一个开关**：关掉之后四类读数全部不出现，包括拖动中的；
 * 2. **一个原语**：定位走 `pointerOverlayStyle`（合成层 transform），不是手写 `left/top`；
 * 3. **指针读数不进 React**：节点常驻、`textContent` 命令式写入、一帧最多一次。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { MidiReadout } from "./MidiReadout";
import { useMidiReadout, type MidiReadoutApi } from "./useMidiReadout";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let host: HTMLDivElement;
let root: Root;
let api: MidiReadoutApi | null = null;

function Harness({ enabled }: { enabled: boolean }) {
    const readout = useMidiReadout({
        enabled,
        // 容器 rect 固定：本用例只测定位数学与开关，不测量测。
        getContainerRect: () =>
            ({
                left: 0,
                top: 0,
                width: 800,
                height: 400,
                right: 800,
                bottom: 400,
                x: 0,
                y: 0,
            }) as DOMRect,
    });
    api = readout;
    return (
        <div style={{ position: "relative" }}>
            <MidiReadout api={readout} />
        </div>
    );
}

beforeEach(() => {
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
    api = null;
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
});

async function mount(enabled: boolean) {
    await act(async () => {
        root.render(<Harness enabled={enabled} />);
    });
    if (!api) throw new Error("harness did not mount");
    return api;
}

async function flush() {
    await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, 32));
    });
}

function pointerNode(): HTMLElement | null {
    return host.querySelector<HTMLElement>('[data-hs-midi-readout="pointer"]');
}

function axisNode(): HTMLElement | null {
    return host.querySelector<HTMLElement>('[data-hs-midi-readout="axis"]');
}

describe("MIDI 读数层", () => {
    it("指针气泡常驻但默认不显示", async () => {
        await mount(true);
        expect(pointerNode()).not.toBeNull();
        expect(pointerNode()!.style.display).toBe("none");
    });

    it("showPointer 写入两行文本，并用合成层 transform 定位", async () => {
        const readout = await mount(true);
        await act(async () => {
            readout.showPointer({ clientX: 140.4, clientY: 90.7 }, ["2.1.3", "E4 (+2)"]);
        });
        await flush();
        const node = pointerNode()!;
        expect(node.style.display).toBe("block");
        expect(node.textContent).toBe("2.1.3\nE4 (+2)");
        // `pointerOverlayStyle` 的产物：位移在 transform 上，left/top 归零。
        expect(node.style.transform).toContain("translate3d(");
        expect(node.style.transform).toContain("translateY(-100%)");
        // 布局位置由类名归零（`left-0 top-0`），位移全部由 transform 承担。
        expect(node.className).toContain("left-0");
        expect(node.className).toContain("top-0");
    });

    it("关掉「弹出展示参数」：指针读数不出现，轴列读数也消失", async () => {
        const readout = await mount(false);
        await act(async () => {
            readout.showPointer({ clientX: 140, clientY: 90 }, ["E4"]);
        });
        await flush();
        expect(pointerNode()!.style.display).toBe("none");
        expect(axisNode()).not.toBeNull();
        expect(axisNode()!.style.display).toBe("none");
    });

    it("手势读数压过悬停读数；手势结束后悬停恢复", async () => {
        const readout = await mount(true);
        await act(async () => {
            readout.setGestureActive(true);
            readout.showPointer({ clientX: 10, clientY: 10 }, ["gesture"]);
            readout.showHover({ clientX: 20, clientY: 20 }, ["hover"]);
        });
        await flush();
        expect(pointerNode()!.textContent).toBe("gesture");
        await act(async () => {
            readout.setGestureActive(false);
            readout.showHover({ clientX: 20, clientY: 20 }, ["hover"]);
        });
        await flush();
        expect(pointerNode()!.textContent).toBe("hover");
    });

    it("轴列读数贴在左轴列右缘（气泡从列的右边界向右展开）", async () => {
        const readout = await mount(true);
        const column = document.createElement("div");
        column.getBoundingClientRect = () =>
            ({
                left: 0,
                top: 0,
                width: 56,
                height: 400,
                right: 56,
                bottom: 400,
                x: 0,
                y: 0,
            }) as DOMRect;
        document.body.append(column);
        await act(async () => {
            readout.showAxis(column, 120, "E4");
        });
        await flush();
        const node = axisNode()!;
        expect(node.textContent).toBe("E4");
        // 56 = 列宽 ⇒ 气泡左缘正好贴在列右缘。
        expect(node.style.transform).toContain("translate3d(56px, 120px, 0)");
    });

    it("开关从开变关时，正在显示的两类读数都立刻消失", async () => {
        const readout = await mount(true);
        const column = document.createElement("div");
        column.getBoundingClientRect = () =>
            ({
                left: 0,
                top: 0,
                width: 56,
                height: 400,
                right: 56,
                bottom: 400,
                x: 0,
                y: 0,
            }) as DOMRect;
        document.body.append(column);
        await act(async () => {
            readout.showPointer({ clientX: 140, clientY: 90 }, ["E4"]);
            readout.showAxis(column, 120, "E4");
        });
        await flush();
        expect(pointerNode()!.style.display).toBe("block");
        await act(async () => {
            root.render(<Harness enabled={false} />);
        });
        expect(pointerNode()!.style.display).toBe("none");
        expect(axisNode()).not.toBeNull();
        expect(axisNode()!.style.display).toBe("none");
    });
});
