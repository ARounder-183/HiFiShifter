// @vitest-environment jsdom
/**
 * 控制器行分隔条：拖动 / 折叠恢复 / 键盘。
 *
 * 拖动期间只调 `onLive`（DOM），松手才 `onCommit`（Redux + 落盘）—— 与
 * 轨道头宽度同一条策略。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { MidiLaneSplitter } from "./MidiLaneSplitter";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
    vi.restoreAllMocks();
});

async function mount(props: {
    laneVisible: boolean;
    laneHeightPx: number;
    onLive?: (px: number) => void;
    onCommit?: (px: number) => void;
    onReset?: () => void;
}) {
    const onLive = props.onLive ?? vi.fn();
    const onCommit = props.onCommit ?? vi.fn();
    const onReset = props.onReset ?? vi.fn();
    await act(async () => {
        root.render(
            <MidiLaneSplitter
                laneVisible={props.laneVisible}
                laneHeightPx={props.laneHeightPx}
                maxHeightPx={320}
                onLive={onLive}
                onCommit={onCommit}
                onReset={onReset}
                label="lane"
            />,
        );
    });
    return { onLive, onCommit, onReset, gutter: host.querySelector(".hs-dock-gutter")! };
}

function pointer(type: string, clientY: number) {
    return new MouseEvent(type, { bubbles: true, clientY, button: 0 });
}

describe("控制器行分隔条", () => {
    it("向上拖动只改 DOM，松手才提交", async () => {
        const { onLive, onCommit, gutter } = await mount({
            laneVisible: true,
            laneHeightPx: 96,
        });
        await act(async () => {
            gutter.dispatchEvent(pointer("pointerdown", 200));
            window.dispatchEvent(pointer("pointermove", 180));
        });
        expect(onLive).toHaveBeenLastCalledWith(116);
        expect(onCommit).not.toHaveBeenCalled();
        await act(async () => {
            window.dispatchEvent(pointer("pointerup", 180));
        });
        expect(onCommit).toHaveBeenLastCalledWith(116);
    });

    it("折叠后向上拖 40px 仍然提交（由模型决定恢复）", async () => {
        const { onCommit, gutter } = await mount({ laneVisible: false, laneHeightPx: 0 });
        await act(async () => {
            gutter.dispatchEvent(pointer("pointerdown", 200));
            window.dispatchEvent(pointer("pointermove", 160));
            window.dispatchEvent(pointer("pointerup", 160));
        });
        expect(onCommit).toHaveBeenLastCalledWith(40);
    });

    it("键盘：↑ 加 8、Home 到 0、Enter 复位", async () => {
        const { onCommit, onReset, gutter } = await mount({
            laneVisible: true,
            laneHeightPx: 96,
        });
        await act(async () => {
            gutter.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowUp", bubbles: true }));
        });
        expect(onCommit).toHaveBeenLastCalledWith(104);
        await act(async () => {
            gutter.dispatchEvent(new KeyboardEvent("keydown", { key: "Home", bubbles: true }));
        });
        expect(onCommit).toHaveBeenLastCalledWith(0);
        await act(async () => {
            gutter.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
        });
        expect(onReset).toHaveBeenCalledTimes(1);
    });
});
