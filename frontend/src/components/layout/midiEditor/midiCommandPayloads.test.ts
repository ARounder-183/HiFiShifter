/**
 * 复合载荷的编解码（`midiCommandPayloads`）。
 *
 * 【为什么它值得一个专门的测试】这些字符串是**跨文件契约**：菜单负责编码、命令负责
 * 解码，两边各在一份文件里。写错一个字符（少一个分隔符、把 `cc:11` 写成 `cc11`）
 * 的表现是"菜单点了没反应" —— 不崩、不报错，只是安静地什么都不做。
 *
 * 另一半判据是**拒绝**：旧版本留下的载荷、被截断的命令名都必须解成 null，而不是
 * 猜一个默认值（猜出来的行 id 会删掉别人的一条曲线）。
 */
import { describe, expect, it } from "vitest";

import {
    decodeChannelState,
    decodeLaneSource,
    decodeLaneTarget,
    encodeChannelState,
    encodeLaneSource,
    encodeLaneTarget,
} from "./midiCommandPayloads";

describe("行源的编码", () => {
    it("三种源各有一个稳定写法", () => {
        expect(encodeLaneSource({ kind: "velocity" })).toBe("velocity");
        expect(encodeLaneSource({ kind: "pitch_bend" })).toBe("pitch_bend");
        expect(encodeLaneSource({ kind: "control_change", controller: 11 })).toBe("cc:11");
    });

    it("编解码是一对（含 0 与 127 两个边界）", () => {
        for (const controller of [0, 1, 11, 64, 127]) {
            const source = { kind: "control_change", controller } as const;
            expect(decodeLaneSource(encodeLaneSource(source))).toEqual(source);
        }
        expect(decodeLaneSource("velocity")).toEqual({ kind: "velocity" });
        expect(decodeLaneSource("pitch_bend")).toEqual({ kind: "pitch_bend" });
    });

    it("越界的 CC 号与不认识的字样都解成 null（不猜）", () => {
        for (const payload of ["cc:128", "cc:-1", "cc:", "cc11", "cc:11x", "", "cc:1.5"]) {
            expect(decodeLaneSource(payload), payload).toBeNull();
        }
        expect(decodeLaneSource(undefined)).toBeNull();
        expect(decodeLaneSource(11)).toBeNull();
    });
});

describe("「哪一行 + 什么值」的编码", () => {
    it("行 id 与值都原样回来（值里的分隔符不会切错）", () => {
        expect(decodeLaneTarget(encodeLaneTarget("lane-3", "cc:11"))).toEqual({
            laneId: "lane-3",
            value: "cc:11",
        });
        // 空串是「全部通道」：它必须能编码，也必须能解回来。
        expect(decodeLaneTarget(encodeLaneTarget("lane-1", ""))).toEqual({
            laneId: "lane-1",
            value: "",
        });
    });

    it("缺行 id / 不是字符串都解成 null", () => {
        expect(decodeLaneTarget("")).toBeNull();
        expect(decodeLaneTarget("\u001f3")).toBeNull();
        expect(decodeLaneTarget(3)).toBeNull();
        expect(decodeLaneTarget(undefined)).toBeNull();
    });
});

describe("通道状态的编码", () => {
    it("三列 × 三种落点都能往返", () => {
        for (const column of ["audible", "visible", "write"] as const) {
            expect(decodeChannelState(encodeChannelState(column, "all"))).toEqual({
                column,
                target: "all",
            });
            expect(decodeChannelState(encodeChannelState(column, "none"))).toEqual({
                column,
                target: "none",
            });
            for (const channel of [0, 15]) {
                expect(decodeChannelState(encodeChannelState(column, channel))).toEqual({
                    column,
                    target: channel,
                });
            }
        }
    });

    it("不认识的列与越界的通道都解成 null", () => {
        expect(decodeChannelState("mute\u001f0")).toBeNull();
        expect(decodeChannelState("audible\u001f16")).toBeNull();
        expect(decodeChannelState("audible\u001f-1")).toBeNull();
        expect(decodeChannelState("audible")).toBeNull();
        expect(decodeChannelState(0)).toBeNull();
    });
});
