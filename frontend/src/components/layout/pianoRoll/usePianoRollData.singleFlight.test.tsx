// @vitest-environment jsdom
/*
 * ★ 回归：缩放 / 滚动期间，状态栏不得闪「加载中」，且**在飞的回包不得被作废**。
 *
 * ## 缺陷形态（现场：REAPER ARA，缩放 / 滚动时状态栏一直闪 Loading）
 *
 * `refreshVisible` 在**决定要不要发请求之前**就前进了 `fetchReqIdRef`。于是手势里
 * 每一次"窗口变了"的刷新（哪怕随后被合并、一个字节都没发出去）都会把**在飞的那
 * 一份回包作废**：
 *
 *   1. 请求 A 在飞；
 *   2. 用户滚了一下 ⇒ 新的窗口 ⇒ 又一次 `refreshVisible` ⇒ 请求号前进；
 *   3. A 回来时 `fetchReqIdRef !== reqId` ⇒ 丢弃 ⇒ 曲线停在旧窗口；
 *   4. 尾随补取再发一次 ⇒ 回到 2，只要手还在动就**永远落不了地**。
 *
 * 结果是双份的浪费（后端被一串互相作废的请求打满）加一个假象（"在加载"）。
 * 状态栏的指示器按"有取数在飞"点亮，于是一整段手势里它反复亮灭。
 *
 * ## 本用例钉住什么
 *
 * 1. 在飞期间的视口变化**不发出**第二个请求（同一作用域单飞）；
 * 2. 在飞的那一份回包**照常落地**（请求号只在真的发出时前进）；
 * 3. 落地后按**最新**窗口补一次（尾随补取，静默期 `PARAM_REFETCH_SETTLE_MS`）；
 * 4. 「加载中」只在**画布上没有曲线**时点亮：补取那一次不许再点亮它。
 */
import { act, useEffect, useRef } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const { getParamFrames } = vi.hoisted(() => ({ getParamFrames: vi.fn() }));

vi.mock("../../../services/api", () => ({
    paramsApi: {
        getParamFrames: (...args: unknown[]) => getParamFrames(...args),
    },
}));

import type { ParamViewSegment } from "./types";
import { usePianoRollData } from "./usePianoRollData";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

interface PendingRequest {
    startFrame: number;
    frameCount: number;
    stride: number;
    resolve: (value: unknown) => void;
}

let pending: PendingRequest[] = [];

/** 一份"覆盖请求窗口"的载荷：足够长，于是落地后 `paramCoversVisible` 为真。 */
function payloadOf(request: PendingRequest): unknown {
    const values = () => Array.from({ length: request.frameCount }, () => 0.5);
    return {
        ok: true,
        start_frame: request.startFrame,
        frame_period_ms: 5,
        authority_revision: 1,
        analysis_pending: false,
        orig_state: "ready",
        orig: values(),
        edit: values(),
        edited: [],
    };
}

const captureRef: { current: ReturnType<typeof usePianoRollData> | null } = { current: null };

let container: HTMLDivElement;
let root: Root;
const viewSizeRef = { current: { w: 800, h: 600 } };
const scrollLeftRef = { current: 0 };
const pxPerSecRef = { current: 20 };

function Probe(props: {
    captureRef: { current: ReturnType<typeof usePianoRollData> | null };
    scrollLeft: number;
}) {
    const value = usePianoRollData({
        editParam: "pitch",
        secondaryParamIds: [],
        referenceRootTrackIds: [],
        pitchEnabled: true,
        paramsEpoch: 0,
        rootTrackId: "root-1",
        selectedTrackId: "root-1",
        scrollLeft: props.scrollLeft,
        pxPerSec: pxPerSecRef.current,
        viewWidth: viewSizeRef.current.w,
        viewSizeRef,
        scrollLeftRef,
        pxPerSecRef,
        invalidate: () => undefined,
    });
    const sink = props.captureRef;
    const latest = useRef(value);
    latest.current = value;
    useEffect(() => {
        sink.current = latest.current;
    });
    return null;
}

function render(scrollLeft: number): void {
    act(() => {
        root.render(<Probe captureRef={captureRef} scrollLeft={scrollLeft} />);
    });
}

/** 让已发出的 promise 链跑完（不引入真实计时）。 */
async function settle(): Promise<void> {
    await act(async () => {
        await Promise.resolve();
        await Promise.resolve();
        await Promise.resolve();
    });
}

/** 真实时间推进（尾随补取的静默期用的是 `window.setTimeout`）。 */
async function wait(ms: number): Promise<void> {
    await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, ms));
    });
}

function view(): ParamViewSegment | null {
    return captureRef.current?.paramView ?? null;
}

beforeEach(() => {
    pending = [];
    scrollLeftRef.current = 0;
    pxPerSecRef.current = 20;
    getParamFrames.mockReset();
    getParamFrames.mockImplementation(
        (trackId: string, param: string, startFrame: number, frameCount: number, stride: number) =>
            new Promise((resolve) => {
                pending.push({ startFrame, frameCount, stride, resolve });
                void trackId;
                void param;
            }),
    );
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
});

afterEach(() => {
    act(() => root.unmount());
    container.remove();
    captureRef.current = null;
});

describe("参数曲线取数的单飞与加载提示", () => {
    it("在飞期间的视口变化不重复发请求，在飞回包照常落地，且补取不再点亮状态栏", async () => {
        render(0);
        await settle();

        // 冷启动：画布上没有曲线 ⇒ 允许点亮（这是唯一该亮的时刻）。
        expect(getParamFrames).toHaveBeenCalledTimes(1);
        expect(pending).toHaveLength(1);
        expect(view()).toBeNull();
        await wait(200);
        expect(captureRef.current?.isLoading).toBe(true);

        // 用户滚动：视口已滚出请求窗口。
        scrollLeftRef.current = 400;
        render(400);
        await settle();

        // ① 同一作用域已有在途请求 ⇒ 不再发第二个（合并成一次尾随补取）。
        expect(getParamFrames).toHaveBeenCalledTimes(1);

        // ② 在飞的那一份必须照常落地 —— 这正是缺陷形态里被作废的那一步。
        const first = pending.shift()!;
        first.resolve(payloadOf(first));
        await settle();
        expect(view()).not.toBeNull();
        expect(view()!.startFrame).toBe(first.startFrame);

        // ③ 静默期后按最新窗口补一次。
        await wait(200);
        await settle();
        expect(getParamFrames).toHaveBeenCalledTimes(2);

        // ④ 这一次是"同一作用域的下一段窗口"：画布上一直有曲线，状态栏不许点亮。
        //（冷启动那一次的熄灭延迟 350 ms 也要走完，否则读到的是它的余晖。）
        await wait(300);
        expect(captureRef.current?.isLoading).toBe(false);

        const second = pending.shift()!;
        second.resolve(payloadOf(second));
        await settle();
        expect(view()!.startFrame).toBe(second.startFrame);
        expect(captureRef.current?.isLoading).toBe(false);
    });

    it("提交之后到达的旧回包即使 revision 相同也不得落地（lastCommitWatermark）", async () => {
        render(0);
        await settle();
        expect(getParamFrames).toHaveBeenCalledTimes(1);
        const stale = pending.shift()!;

        // 提交完成：bumpRefreshToken 记下"已发出的最大请求号"作为水位。
        act(() => {
            captureRef.current?.bumpRefreshToken();
        });
        // 旧请求的响应在新请求发出之前到达，且 authority_revision 与之后的新包相同。
        // 没有水位判据时它会通过 `revision >= lastApplied` 并覆盖视图。
        stale.resolve(payloadOf(stale));
        await settle();
        expect(view()).toBeNull();

        // 提交之后发出的请求（序号更大）才是合法的下一份权威。
        await wait(200);
        await settle();
        expect(getParamFrames).toHaveBeenCalledTimes(2);
        const fresh = pending.shift()!;
        fresh.resolve(payloadOf(fresh));
        await settle();
        expect(view()).not.toBeNull();
        expect(view()!.startFrame).toBe(fresh.startFrame);
    });
});
