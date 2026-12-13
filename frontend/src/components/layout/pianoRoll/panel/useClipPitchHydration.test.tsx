// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const { getClipPitchData, listeners } = vi.hoisted(() => ({
    getClipPitchData: vi.fn(),
    listeners: new Map<string, Array<(event: unknown) => void>>(),
}));

vi.mock("../../../../services/api", async (importOriginal) => {
    const actual = await importOriginal<typeof import("../../../../services/api")>();
    return {
        ...actual,
        paramsApi: { ...actual.paramsApi, getClipPitchData },
    };
});

// 宿主事件口：本组件会订阅 `pitch_orig_updated`，分析完成后再取一次参考线。
vi.mock("../../../../services/hostEvents", () => ({
    listen: async (event: string, handler: (payload: unknown) => void) => {
        const list = listeners.get(event) ?? [];
        list.push(handler);
        listeners.set(event, list);
        return () => {
            listeners.set(
                event,
                (listeners.get(event) ?? []).filter((known) => known !== handler),
            );
        };
    },
}));

import { useClipPitchHydration } from "./useClipPitchHydration";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let container: HTMLDivElement;
let root: Root;
const dispatched: unknown[] = [];

/**
 * 【为什么必须提到模块级】真实代码传的是 redux 的 `dispatch`（引用稳定）。内联箭头
 * 函数会让它每次渲染都是新引用，而它在 effect 依赖里 —— 于是"重渲染"本身就等于
 * "再补取一轮"，把"曲线内容变化不触发重取"这条用例判成红。
 */
const recordDispatch = ((action: unknown) => dispatched.push(action)) as never;

function Probe(props: {
    editParam: string;
    show: boolean;
    clips: Array<Record<string, unknown> & { id: string }>;
    curves: Record<string, unknown>;
}) {
    useClipPitchHydration({
        dispatch: recordDispatch,
        editParam: props.editParam,
        clips: props.clips as never,
        session: { showClipPitchOverlay: props.show, clipPitchCurves: props.curves },
    });
    return null;
}

async function flush(): Promise<void> {
    await act(async () => {
        await Promise.resolve();
        await Promise.resolve();
    });
}

beforeEach(() => {
    getClipPitchData.mockReset();
    getClipPitchData.mockResolvedValue({
        ok: true,
        payloads: [
            {
                clip_id: "b",
                curve_start_sec: 1,
                midi_curve: [60, 61],
                frame_period_ms: 5,
            },
        ],
    });
    dispatched.length = 0;
    listeners.clear();
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
});

afterEach(() => {
    act(() => root.unmount());
    document.body.innerHTML = "";
});

describe("useClipPitchHydration", () => {
    it("只请求缺失的 pitch 曲线，并把 payload 写回 session", async () => {
        act(() =>
            root.render(
                <Probe
                    editParam="pitch"
                    show
                    clips={[{ id: "a" }, { id: "b" }, { id: "b" }]}
                    curves={{ a: { midiCurve: [60] } }}
                />,
            ),
        );
        await flush();
        expect(getClipPitchData).toHaveBeenCalledWith(["b"]);
        expect(dispatched).toHaveLength(1);
        expect(dispatched[0]).toMatchObject({
            type: "session/setClipPitchData",
            payload: { clipId: "b", curveStartSec: 1, midiCurve: [60, 61], framePeriodMs: 5 },
        });
    });

    it("分析完成后清空已请求集合并重取，参考线不会永久空白", async () => {
        act(() => root.render(<Probe editParam="pitch" show clips={[{ id: "b" }]} curves={{}} />));
        await flush();
        expect(getClipPitchData).toHaveBeenCalledTimes(1);
        // 这一轮没有 payload（分析还没完成）⇒ 前端不缓存、等事件。
        const handler = listeners.get("pitch_orig_updated")?.[0];
        expect(handler, "必须订阅分析完成事件").toBeTypeOf("function");
        act(() => handler?.({ payload: { rootTrackId: "r" } }));
        await flush();
        expect(getClipPitchData).toHaveBeenCalledTimes(2);
    });

    it("移动 Clip 不需要重取（源窗口没变），裁剪才重取", async () => {
        const windowCurve = {
            b: {
                curveStartSec: 0,
                sourceWindowSec: [0, 1] as [number, number],
                midiCurve: [60, 61],
                framePeriodMs: 5,
            },
        };
        const base = {
            id: "b",
            lengthSec: 1,
            sourceStartSec: 0,
            sourceEndSec: 1,
            playbackRate: 1,
        };
        act(() =>
            root.render(
                <Probe
                    editParam="pitch"
                    show
                    clips={[{ ...base, startSec: 0 }]}
                    curves={windowCurve}
                />,
            ),
        );
        await flush();
        // 曲线属于当前源窗口 ⇒ 不取。
        expect(getClipPitchData).not.toHaveBeenCalled();

        // 移动：位置变了，源窗口没变 ⇒ 仍然不取（曲线会画在新位置）。
        act(() =>
            root.render(
                <Probe
                    editParam="pitch"
                    show
                    clips={[{ ...base, startSec: 7 }]}
                    curves={windowCurve}
                />,
            ),
        );
        await flush();
        expect(getClipPitchData).not.toHaveBeenCalled();

        // 裁剪：源窗口变成 [0.5, 1) ⇒ 旧曲线属于别的窗口，必须重取。
        act(() =>
            root.render(
                <Probe
                    editParam="pitch"
                    show
                    clips={[{ ...base, startSec: 7, lengthSec: 0.5, sourceStartSec: 0.5 }]}
                    curves={windowCurve}
                />,
            ),
        );
        await flush();
        expect(getClipPitchData).toHaveBeenCalledWith(["b"]);
    });

    it("同一 Clip 连续两次裁剪发出两次请求（请求键含源窗口）", async () => {
        const windowCurve = {
            b: {
                curveStartSec: 0,
                sourceWindowSec: [0, 1] as [number, number],
                midiCurve: [60, 61],
                framePeriodMs: 5,
            },
        };
        const base = { id: "b", sourceEndSec: 1, playbackRate: 1 };
        const render = (lengthSec: number, sourceStartSec: number) =>
            act(() =>
                root.render(
                    <Probe
                        editParam="pitch"
                        show
                        clips={[{ ...base, startSec: 0, lengthSec, sourceStartSec }]}
                        curves={windowCurve}
                    />,
                ),
            );
        render(0.8, 0.2);
        await flush();
        render(0.5, 0.5);
        await flush();
        expect(getClipPitchData).toHaveBeenCalledTimes(2);
        expect(getClipPitchData.mock.calls[0]![0]).toEqual(["b"]);
        expect(getClipPitchData.mock.calls[1]![0]).toEqual(["b"]);
    });

    it("旧窗口的回包被丢弃，重试后新窗口的回包被接受", async () => {
        const base = { id: "b", sourceEndSec: 1, playbackRate: 1 };
        // 第一次回包描述的是**旧**窗口 [0, 1)；当前几何已经是 [0.5, 1)。
        getClipPitchData.mockResolvedValueOnce({
            ok: true,
            payloads: [
                {
                    clip_id: "b",
                    curve_start_sec: 0,
                    source_window_sec: [0, 1],
                    midi_curve: [60, 61],
                    frame_period_ms: 5,
                },
            ],
        });
        getClipPitchData.mockResolvedValueOnce({
            ok: true,
            payloads: [
                {
                    clip_id: "b",
                    curve_start_sec: 0,
                    source_window_sec: [0.5, 1],
                    midi_curve: [62, 63],
                    frame_period_ms: 5,
                },
            ],
        });
        act(() =>
            root.render(
                <Probe
                    editParam="pitch"
                    show
                    clips={[{ ...base, startSec: 0, lengthSec: 0.5, sourceStartSec: 0.5 }]}
                    curves={{}}
                />,
            ),
        );
        await flush();
        expect(getClipPitchData).toHaveBeenCalledTimes(1);
        expect(dispatched, "旧窗口的回包不得写入 session").toHaveLength(0);

        // 退避到点之后重试一次，这一份与当前窗口一致 ⇒ 接受。
        await act(async () => {
            await new Promise((resolve) => setTimeout(resolve, 320));
            await Promise.resolve();
        });
        await flush();
        expect(getClipPitchData).toHaveBeenCalledTimes(2);
        expect(dispatched).toHaveLength(1);
        expect(dispatched[0]).toMatchObject({
            type: "session/setClipPitchData",
            payload: { clipId: "b", sourceWindowSec: [0.5, 1], midiCurve: [62, 63] },
        });
    });

    it("后端说 missing 时按退避重试，取到之后不再请求", async () => {
        const base = { id: "b", sourceEndSec: 1, playbackRate: 1 };
        getClipPitchData.mockResolvedValueOnce({ ok: true, payloads: [], missing: ["b"] });
        getClipPitchData.mockResolvedValueOnce({
            ok: true,
            payloads: [
                {
                    clip_id: "b",
                    curve_start_sec: 0,
                    source_window_sec: [0, 1],
                    midi_curve: [60],
                    frame_period_ms: 5,
                },
            ],
            missing: [],
        });
        act(() =>
            root.render(
                <Probe
                    editParam="pitch"
                    show
                    clips={[{ ...base, startSec: 0, lengthSec: 1, sourceStartSec: 0 }]}
                    curves={{}}
                />,
            ),
        );
        await flush();
        expect(getClipPitchData).toHaveBeenCalledTimes(1);
        await act(async () => {
            await new Promise((resolve) => setTimeout(resolve, 320));
            await Promise.resolve();
        });
        await flush();
        expect(getClipPitchData).toHaveBeenCalledTimes(2);
        expect(dispatched).toHaveLength(1);
    });

    it("非 pitch 参数或关闭参考线时不发请求", async () => {
        act(() =>
            root.render(
                <Probe editParam="volume" show={false} clips={[{ id: "a" }]} curves={{}} />,
            ),
        );
        await flush();
        expect(getClipPitchData).not.toHaveBeenCalled();
    });
    it("曲线内容变化不会触发再取一轮（effect 不再依赖曲线表）", async () => {
        // 【为什么这条是断环的关键】补取曾经把 `clipPitchCurves` 列进依赖：落一份曲线
        // 本身就是"再补取一轮"的触发器，于是启动阶段 84 秒里补取 62 轮 × 104 条。
        // 这里用**同一个 clips 数组引用**渲染两次，只改曲线内容 —— 曲线是"过期的"
        // （窗口对不上），如果 effect 重跑了就必然再请求一次。
        const clips = [{ id: "b", sourceEndSec: 1, playbackRate: 1, startSec: 0, lengthSec: 1 }];
        act(() => root.render(<Probe editParam="pitch" show clips={clips} curves={{}} />));
        await flush();
        expect(getClipPitchData).toHaveBeenCalledTimes(1);

        act(() =>
            root.render(
                <Probe
                    editParam="pitch"
                    show
                    clips={clips}
                    curves={{
                        b: {
                            curveStartSec: 0,
                            sourceWindowSec: [9, 10],
                            midiCurve: [1],
                            framePeriodMs: 5,
                        },
                    }}
                />,
            ),
        );
        await flush();
        expect(getClipPitchData, "曲线内容变了不等于几何变了").toHaveBeenCalledTimes(1);
    });

    it("同一个窗口最多重试 3 次（第 4 次不再请求，直到几何变化）", async () => {
        const base = { id: "b", sourceEndSec: 1, playbackRate: 1, startSec: 0, lengthSec: 1 };
        // 后端一直说"还没算完"：这正是启动阶段最常见的形状。
        getClipPitchData.mockResolvedValue({ ok: true, payloads: [], missing: ["b"] });
        act(() =>
            root.render(<Probe editParam="pitch" show clips={[{ ...base }]} curves={{}} />),
        );
        await flush();
        expect(getClipPitchData).toHaveBeenCalledTimes(1);

        // 退避阶梯 250 / 1000 ms。
        for (const delay of [320, 1100]) {
            await act(async () => {
                await new Promise((resolve) => setTimeout(resolve, delay));
                await Promise.resolve();
            });
            await flush();
        }
        expect(getClipPitchData).toHaveBeenCalledTimes(3);

        // 再来一次无关的会话更新（新 clips 数组、同一几何）：必须不再请求。
        act(() =>
            root.render(<Probe editParam="pitch" show clips={[{ ...base }]} curves={{}} />),
        );
        await flush();
        await act(async () => {
            await new Promise((resolve) => setTimeout(resolve, 400));
            await Promise.resolve();
        });
        await flush();
        expect(getClipPitchData, "用满 3 次之后不得再自动重试").toHaveBeenCalledTimes(3);

        // 几何变了 ⇒ 重新给机会（新的窗口就是新的输入）。
        act(() =>
            root.render(
                <Probe
                    editParam="pitch"
                    show
                    clips={[{ ...base, sourceStartSec: 0.5, lengthSec: 0.5 }]}
                    curves={{}}
                />,
            ),
        );
        await flush();
        expect(getClipPitchData, "换窗口必须重新武装").toHaveBeenCalledTimes(4);
    });
});
