/**
 * 窗口映射的**互逆性**（I-05）。
 *
 * # 为什么是性质测试而不是几个例子
 *
 * `sourceToProject` 与 `projectToSource` 是同一份窗口公式的两个方向，而它们
 * 各自有四种模式（正放 / 倒放 / Loop / 变速）交叉。手写三五个例子永远只能覆盖
 * 其中一条路径；而"点击跳转偏了"这类缺陷恰恰出现在**没被写进例子的那一组**里。
 *
 * # Loop 为什么只在一个方向上要求严格互逆
 *
 * Loop 片段把同一段源内容铺成 N 圈：多个工程位置对应同一个源位置。于是
 * `projectToSource` 之后再做 `sourceToProject` 会回到**第一圈**的那个位置 ——
 * 这不是缺陷，是回绕的定义。因此：
 * - `source → project → source` 在全部模式上严格互逆（源位置唯一）；
 * - `project → source → project` 只在非 Loop 上要求严格互逆。
 */
import { describe, expect, it } from "vitest";

import {
    midiLoopCycleSec,
    projectToSource,
    resolveMidiItemWindow,
    sourceToProject,
    type MidiItemWindow,
} from "./itemWindow";

const RATES = [0.25, 0.5, 1, 2, 4] as const;
const REVERSED = [false, true] as const;
const LOOP = [false, true] as const;
const LENGTHS = [1, 4, 16] as const;
const TRIMS = [0, 1.5] as const;

function build(args: {
    rate: number;
    reversed: boolean;
    loop: boolean;
    length: number;
    trim: number;
}): MidiItemWindow {
    const span = args.length * args.rate;
    const sourceStart = args.trim;
    const sourceEnd = sourceStart + span;
    return resolveMidiItemWindow({
        startSec: 3,
        lengthSec: args.length,
        sourceStartSec: sourceStart,
        sourceEndSec: sourceEnd,
        playbackRate: args.rate,
        reversed: args.reversed,
        loopEnabled: args.loop,
        loopPeriodSec: args.loop ? span / 2 : null,
    });
}

/** 源域取样点：窗口内等距 200 个（含两端内缩，避免浮点边界）。 */
function sourceSamples(window: MidiItemWindow): number[] {
    const start = window.sourceStartSec + 1e-6;
    const end = window.sourceEndSec - 1e-6;
    return Array.from({ length: 200 }, (_, index) => start + ((end - start) * index) / 199);
}

describe("窗口映射互逆性", () => {
    it("source → project → source 在所有模式上成立", () => {
        for (const rate of RATES)
            for (const reversed of REVERSED)
                for (const loop of LOOP)
                    for (const length of LENGTHS)
                        for (const trim of TRIMS) {
                            const window = build({ rate, reversed, loop, length, trim });
                            for (const source of sourceSamples(window)) {
                                const project = sourceToProject(window, source);
                                expect(project, "窗口内源位置必须能投影").not.toBeNull();
                                const back = projectToSource(window, project as number);
                                expect(back).not.toBeNull();
                                const cycle = midiLoopCycleSec(window);
                                const wrap = (value: number): number =>
                                    ((value % cycle) + cycle) % cycle;
                                const expected = loop
                                    ? window.reversed
                                        ? window.sourceEndSec - wrap(window.sourceEndSec - source)
                                        : window.sourceStartSec +
                                          wrap(source - window.sourceStartSec)
                                    : source;
                                expect(Math.abs((back as number) - expected)).toBeLessThan(1e-6);
                            }
                        }
    });

    it("project → source → project 在非 Loop 上成立", () => {
        for (const rate of RATES)
            for (const reversed of REVERSED)
                for (const length of LENGTHS)
                    for (const trim of TRIMS) {
                        const window = build({ rate, reversed, loop: false, length, trim });
                        // 只取内部点：两端点属于"半开窗口"的边界，不是映射缺陷。
                        for (let index = 1; index < 200; index += 1) {
                            const project =
                                window.projectStartSec + (window.projectLengthSec * index) / 200;
                            const source = projectToSource(window, project);
                            expect(source).not.toBeNull();
                            const back = sourceToProject(window, source as number);
                            expect(back).not.toBeNull();
                            expect(Math.abs((back as number) - project)).toBeLessThan(1e-6);
                        }
                    }
    });

    it("Loop + 变速：第 k 圈的位置映射回第 k 圈（旧实现错域）", () => {
        const rate = 0.5;
        const length = 8; // 工程 8s = 源 4s
        const window = build({ rate, reversed: false, loop: true, length, trim: 0 });
        const cycle = midiLoopCycleSec(window);
        const periodSec = cycle / rate; // 每圈的工程时长
        // 第 2 圈中点：工程 1.5 个周期处。
        const project = window.projectStartSec + periodSec * 1.5;
        const source = projectToSource(window, project) as number;
        // 源域：周期的 0.5 处。
        expect(Math.abs(source - (window.sourceStartSec + cycle * 0.5))).toBeLessThan(1e-6);
        // 再投影回去必须回到第 1 圈的同一相位（回绕的定义）。
        const back = sourceToProject(window, source) as number;
        expect(Math.abs(back - (window.projectStartSec + periodSec * 0.5))).toBeLessThan(1e-6);
    });

    it("窗口外的源位置返回 null，不返回一个假的工程位置", () => {
        const window = build({ rate: 1, reversed: false, loop: false, length: 4, trim: 2 });
        expect(sourceToProject(window, 1)).toBeNull();
        expect(sourceToProject(window, Number.NaN)).toBeNull();
    });
});
