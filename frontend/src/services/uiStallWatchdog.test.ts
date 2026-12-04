/**
 * 卡顿探针：阈值、去重、归因、复位。
 *
 * 【要钉死什么】探针本身绝不能变成噪音源：一次 8 秒的卡顿会让接下来的心跳
 * 连续晚到，如果不去重就会刷出十几条同样的报告；而「从后台切回来」的定时器
 * 节流若不复位，会被误报成卡顿。
 */
import { afterEach, describe, expect, it, vi } from "vitest";

import {
    createUiStallMonitor,
    installUiStallWatchdog,
    markUiAction,
    resetUiStallWatchdogForTests,
    type UiStallReport,
} from "./uiStallWatchdog";

afterEach(() => {
    resetUiStallWatchdogForTests();
    vi.useRealTimers();
});

function monitor(args: { reports: UiStallReport[]; wall?: number }) {
    const state = { wall: args.wall ?? 1_000_000 };
    const stall = createUiStallMonitor({
        intervalMs: 250,
        thresholdMs: 1500,
        repeatMs: 10_000,
        report: (report) => args.reports.push(report),
        wallClock: () => state.wall,
    });
    return { stall, advance: (ms: number) => (state.wall += ms) };
}

describe("createUiStallMonitor", () => {
    it("心跳准时：不产生任何报告", () => {
        const reports: UiStallReport[] = [];
        const { stall } = monitor({ reports });
        stall.reset(0);
        for (let tick = 1; tick <= 20; tick += 1) stall.tick(tick * 250);
        expect(reports).toHaveLength(0);
    });

    it("★ 主线程被占住 2 s：报一次，带上动作名与漂移量", () => {
        const reports: UiStallReport[] = [];
        const { stall } = monitor({ reports });
        stall.reset(0);
        stall.markAction("slip.preview");
        stall.tick(250);
        // 下一跳本应在 500ms，实际到了 2500ms ⇒ 漂移 2000ms。
        stall.tick(2500);
        expect(reports).toHaveLength(1);
        expect(reports[0]!.lastAction).toBe("slip.preview");
        expect(reports[0]!.driftMs).toBeGreaterThanOrEqual(1500);
    });

    it("同一次卡顿连续错过多个心跳：同一动作在窗口内只报一次", () => {
        const reports: UiStallReport[] = [];
        const { stall } = monitor({ reports });
        stall.reset(0);
        stall.markAction("timeline.applySnapshot");
        stall.tick(250);
        for (const at of [3000, 6000, 9000, 12000]) stall.tick(at);
        expect(reports).toHaveLength(1);
    });

    it("动作变了就重新报（归因必须指向真正的那一个）", () => {
        const reports: UiStallReport[] = [];
        const { stall, advance } = monitor({ reports });
        stall.reset(0);
        stall.markAction("a");
        stall.tick(250);
        stall.tick(3000);
        advance(11_000);
        stall.markAction("b");
        stall.tick(6000);
        expect(reports.map((report) => report.lastAction)).toEqual(["a", "b"]);
    });

    it("未标记动作时归因为 idle", () => {
        const reports: UiStallReport[] = [];
        const { stall } = monitor({ reports });
        stall.reset(0);
        stall.tick(250);
        stall.tick(4000);
        expect(reports[0]!.lastAction).toBe("idle");
    });

    it("reset 之后的第一跳不产生报告（切回前台不误报）", () => {
        const reports: UiStallReport[] = [];
        const { stall } = monitor({ reports });
        stall.reset(0);
        stall.tick(250);
        // 标签页在后台被节流 60 s 后切回来。
        stall.reset(60_000);
        stall.tick(60_250);
        expect(reports).toHaveLength(0);
    });

    it("非有限时钟不产生报告（防御）", () => {
        const reports: UiStallReport[] = [];
        const { stall } = monitor({ reports });
        stall.reset(0);
        stall.tick(Number.NaN);
        stall.tick(10_000);
        expect(reports).toHaveLength(1);
    });
});

describe("installUiStallWatchdog", () => {
    it("安装后 markUiAction 生效，停止后不再上报", () => {
        vi.useFakeTimers();
        const reports: UiStallReport[] = [];
        let now = 0;
        const stop = installUiStallWatchdog({
            intervalMs: 250,
            thresholdMs: 1500,
            report: (report) => reports.push(report),
            now: () => now,
        });
        markUiAction("midi.preview.rebuild");
        now = 250;
        vi.advanceTimersByTime(250);
        // 主线程被占住 3 秒之后才轮到下一跳。
        now = 3250;
        vi.advanceTimersByTime(250);
        expect(reports).toHaveLength(1);
        expect(reports[0]!.lastAction).toBe("midi.preview.rebuild");

        stop();
        now = 20_000;
        vi.advanceTimersByTime(1000);
        expect(reports).toHaveLength(1);
    });

    it("未安装时 markUiAction 是空操作（不抛错）", () => {
        expect(() => markUiAction("nothing.installed")).not.toThrow();
    });
});
