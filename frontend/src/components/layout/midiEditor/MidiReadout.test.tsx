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
import { readoutTransform } from "../shared/readoutOverlay";

/** 参数编辑器在相同锚点 / 相同容器 rect 下会得到的 transform。 */
function readoutTransformForTest(anchor: { clientX: number; clientY: number }): string {
    return readoutTransform(anchor, { left: 0, top: 0 }).transform;
}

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

    /*
     * ★ 用户报障：**按住鼠标的那一刻气泡消失**，拖动之后才回来。
     *
     * 悬停读数与手势读数共用同一个节点。手势读数要到第一次移动才产生，而按下时
     * 的旧实现先把悬停读数藏掉（"它马上就过期了"），于是屏幕上出现一个空洞：
     * 按下 → 空；第一次 pointermove → 手势读数。用户看到的就是"闪一下"。
     *
     * 正确的语义是一次**移交**：按下的一刻，屏上那枚气泡描述的正是指针下这一枚
     * 东西，内容与位置都不该动；第一次 showPointer 才把它换成手势读数。
     */
    it("按下（手势开始）时悬停读数原地移交，不先藏掉", async () => {
        const readout = await mount(true);
        await act(async () => {
            readout.showHover({ clientX: 20, clientY: 20 }, ["E4", "1.2.3 0.25s"]);
        });
        await flush();
        expect(pointerNode()!.style.display).toBe("block");

        await act(async () => {
            readout.setGestureActive(true);
        });
        // 同步断言：不是"下一帧再补回来"，而是**这一帧根本没被藏**。
        expect(pointerNode()!.style.display).toBe("block");
        expect(pointerNode()!.textContent).toBe("E4\n1.2.3 0.25s");

        // 第一次移动才把内容换成手势读数。
        await act(async () => {
            readout.showPointer({ clientX: 26, clientY: 18 }, ["E4 (+2)"]);
        });
        await flush();
        expect(pointerNode()!.textContent).toBe("E4 (+2)");
    });

    /*
     * 同一条移交的**未上屏**分支：指针移动与按下可能落在同一帧里（悬停读数还在
     * rAF 队列里）。那时收口紧跟着的那次 hideHover 不能把它丢掉 —— 否则用户看到
     * 的仍然是"按下就空"。
     */
    it("还没上屏的悬停读数在按下时不被丢弃", async () => {
        const readout = await mount(true);
        await act(async () => {
            readout.showHover({ clientX: 20, clientY: 20 }, ["E4"]);
            readout.setGestureActive(true);
            // 收口在移交之后还会清一次悬停（见 midiInteractionScope.begin）。
            readout.hideHover();
        });
        await flush();
        expect(pointerNode()!.style.display).toBe("block");
        expect(pointerNode()!.textContent).toBe("E4");
    });

    it("轴列读数跟随**指针 X/Y**（与参数编辑器同一锚点契约）", async () => {
        const readout = await mount(true);
        await act(async () => {
            readout.showAxis({ clientX: 30, clientY: 120 }, "E4");
        });
        await flush();
        const node = axisNode()!;
        expect(node.textContent).toBe("E4");
        // 容器 rect 是 {left:0,top:0} ⇒ 位移就是指针坐标本身。
        // 旧实现会把 clientX 改成琴键列右缘（56），这条断言正是回归护栏。
        expect(node.style.transform).toContain("translate3d(30px, 120px, 0)");
    });

    it("参数编辑器与 MIDI 的轴列读数在同一指针坐标下位移逐字相同", async () => {
        const readout = await mount(true);
        await act(async () => {
            readout.showAxis({ clientX: 41.5, clientY: 87.25 }, "E4");
        });
        await flush();
        const midiTransform = axisNode()!.style.transform;
        // 参数编辑器用**同一个** readoutTransform（shared/readoutOverlay）：
        // 相同锚点 + 相同容器 rect ⇒ 字符串必须完全一致。
        expect(midiTransform).toBe(readoutTransformForTest({ clientX: 41.5, clientY: 87.25 }));
    });

    /*
     * ★ 用户报障第 1 条：拖拽结束后气泡不消失。
     *
     * 旧实现里 `hideHover()` 有一道"只隐藏悬停读数"的守卫（`lastShownKindRef`）：
     * 手势读数上屏之后它是 `"gesture"`，于是收尾后的 `hideHover()` 直接 return ——
     * 气泡停在原地，直到下一次 `showPointer` 把它顶掉。
     *
     * 修法不是给守卫打补丁，而是把优先级收进一张表：`gesture` 行对 `hideHover`
     * 是"忽略"（手势读数只能由 `hidePointer` 收），而 `hidePointer` 在任何持有者
     * 下都被采纳。
     */
    it("手势读数在手势期间不被 hideHover 抹掉（守卫仍然有效）", async () => {
        const readout = await mount(true);
        await act(async () => {
            readout.setGestureActive(true);
            readout.showPointer({ clientX: 10, clientY: 10 }, ["gesture"]);
        });
        await flush();
        await act(async () => {
            readout.hideHover();
        });
        await flush();
        expect(pointerNode()!.style.display).toBe("block");
        expect(pointerNode()!.textContent).toBe("gesture");
    });

    it("手势结束 + hidePointer 之后气泡一定消失（F-01 回归）", async () => {
        const readout = await mount(true);
        await act(async () => {
            readout.setGestureActive(true);
            readout.showPointer({ clientX: 10, clientY: 10 }, ["gesture"]);
        });
        await flush();
        expect(pointerNode()!.style.display).toBe("block");
        await act(async () => {
            // 收口的顺序：先交还持有者，再藏节点（见 midiInteractionScope）。
            readout.setGestureActive(false);
            readout.hidePointer();
        });
        expect(pointerNode()!.style.display).toBe("none");
        // 之后的悬停必须能重新点亮（持有者已经回到 none）。
        await act(async () => {
            readout.showHover({ clientX: 20, clientY: 20 }, ["hover"]);
        });
        await flush();
        expect(pointerNode()!.style.display).toBe("block");
        expect(pointerNode()!.textContent).toBe("hover");
    });

    it("hideHover 在悬停读数上生效，在轴列持有者下也生效", async () => {
        const readout = await mount(true);
        await act(async () => {
            readout.showHover({ clientX: 20, clientY: 20 }, ["hover"]);
        });
        await flush();
        expect(pointerNode()!.style.display).toBe("block");
        await act(async () => {
            readout.hideHover();
        });
        expect(pointerNode()!.style.display).toBe("none");

        // 轴列持有者：hideHover 仍然采纳（指针气泡与轴列气泡互不压制）。
        await act(async () => {
            readout.showAxis({ clientX: 30, clientY: 120 }, "E4");
            readout.showHover({ clientX: 20, clientY: 20 }, ["hover"]);
        });
        await flush();
        expect(pointerNode()!.style.display).toBe("block");
        await act(async () => {
            readout.hideHover();
        });
        expect(pointerNode()!.style.display).toBe("none");
        expect(axisNode()!.style.display).toBe("block");
    });

    it("开关从开变关时，正在显示的两类读数都立刻消失", async () => {
        const readout = await mount(true);
        await act(async () => {
            readout.showPointer({ clientX: 140, clientY: 90 }, ["E4"]);
            readout.showAxis({ clientX: 30, clientY: 120 }, "E4");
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
