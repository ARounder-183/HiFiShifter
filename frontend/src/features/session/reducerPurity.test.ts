/*
 * reducer 纯度回归测试。
 *
 * 【为什么必须有】卫星窗口（`features/dock/detachBridge.ts`）会把主窗口广播的
 * 动作在**本地 reducer 上重放**，以此保持两个窗口的状态收敛。这条机制的隐含
 * 前提是"同一个 action 对象 → 同一个新状态"。一旦 reducer 里出现随机数或时钟
 * 读取，主窗口与卫星窗口就会为同一个动作算出**不同的结果**：
 *
 *   - session 侧的 `addClip` 曾在 reducer 里 `Math.random()` 生成 clip id →
 *     两个窗口的 `session.clips` 里的 id 永久不同（快照只在卫星窗口启动时对齐
 *     一次）。该 action 后经全仓审查确认为死代码（无生产调用）已删除，其
 *     prepare 纯度用例一并移除；"id 必须随动作携带"的契约如今由导入路径的
 *     `importedClipId`（路径确定性导出）从结构上保证；
 *   - `saveDockPreset` 曾在 reducer 里 `Date.now()` 写 `createdAtMs` → 预设的
 *     时间戳两边不一致；
 *   - `setPlayheadSec` 曾在 reducer 里 `performance.now()` 写本地写入时刻，
 *     `syncPlaybackState.fulfilled` / `transportPushed` 曾在 reducer 里读
 *     处理时刻做时延外推 → 卫星按自己的 performance.now() 原点把时延钳到 0，
 *     分离窗口的光标系统性落后主窗口一个往返时延（墙钟随动作携带后两边一致；
 *     `playheadSampledAtMs` 例外：它是视觉插值锚点，必须与消费方 RAF 同时钟源，
 *     而卫星禁用插值不消费它，见 transport.ts 的锚点注释）。
 *
 * 这三类偏差不会抛异常、不会有日志，症状只是"另一个窗口里的东西对不上"，
 * 极难归因。因此这里用"同一 action 重放两次必须得到同一状态"直接钉住。
 */
import { describe, expect, test } from "vitest";

import dockReducer, { saveDockPreset } from "../dock/dockSlice";
import reducer, { setPlayheadSec } from "./sessionSlice";
import { transportPushed, type TransportSample } from "./sessionSlice/extraReducers/transport";

const dockInitial = dockReducer(undefined, { type: "@@init" });

describe("dock reducer 纯度", () => {
    test("saveDockPreset 的时间戳由 action 携带，重放结果一致", () => {
        const action = saveDockPreset("my preset");
        const first = dockReducer(dockInitial, action);
        const second = dockReducer(dockInitial, action);

        expect(first.layout.presets?.["my preset"]?.createdAtMs).toBe(
            second.layout.presets?.["my preset"]?.createdAtMs,
        );
        expect(action.payload.createdAtMs).toBe(first.layout.presets?.["my preset"]?.createdAtMs);
    });
});

describe("session reducer 纯度", () => {
    test("setPlayheadSec 的本地写入时刻由 action 携带，重放结果一致", () => {
        const action = setPlayheadSec(3.5);
        const base = reducer(undefined, { type: "@@INIT" });
        const first = reducer(base, action);
        const second = reducer(base, action);

        expect(first.playheadLocalAtMs).toBe(second.playheadLocalAtMs);
        expect(action.payload.atMs).toBe(first.playheadLocalAtMs);
    });

    test("transportPushed 的到达时刻由 prepare 打点，重放外推一致", () => {
        // host_authoritative=false 的播放采样走时延外推：到达时刻必须来自动作
        // （meta）而不是 reducer 现场读的时钟，否则卫星重放会得到不同光标。
        const payload: TransportSample = {
            ok: true,
            is_playing: true,
            base_sec: 0,
            position_sec: 10,
            duration_sec: 60,
            host_authoritative: false,
        };
        const action = transportPushed(payload);
        const base = reducer(undefined, { type: "@@INIT" });
        const first = reducer(base, action);
        const second = reducer(base, action);

        expect(first.playheadSec).toBe(second.playheadSec);
        expect(action.meta.receivedAtMs).toBeGreaterThan(0);
    });
});
