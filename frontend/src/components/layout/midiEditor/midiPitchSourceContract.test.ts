// @vitest-environment jsdom
// 音高来源的**线上契约**：一条请求、一个撤销步、能力位说了算。
//
// 【为什么把"请求形状"当成一条门禁】R5/R6 的现场是：同一个用户动作在独立 App 里
// 生效、在插件里静默无效 —— 因为两边的请求形状分叉了（一边嵌套 `update`，一边把
// `keepIndices` 塞进 `update`）。形状分叉不会报错，只会"看起来点过了"。
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const { invoke } = vi.hoisted(() => ({
    invoke: vi.fn(async (..._args: unknown[]) => ({ ok: true })),
}));

vi.mock("../../../services/invoke", () => ({ invoke }));

import { paramsApi } from "../../../services/api/params";
import { araOnlyCaps } from "../../../services/pluginBootstrapFixtures";
import { canBakeHostMidi, canSplitHostMidiTracks } from "../../../services/hostCapabilities";

const OPTIONS = { channels: 1 << 2, flatten: "lowest" as const, fill_gaps: true };

beforeEach(() => {
    invoke.mockClear();
});

afterEach(() => {
    delete window.__HFS_PLUGIN_BOOTSTRAP__;
});

describe("set_midi_pitch_source：只有一种请求形状", () => {
    it("五个位置参数按 clipId / takeId / update / keepIndices / expectedContentHash 排列", async () => {
        await paramsApi.setMidiPitchSource(
            "clip-1",
            "take-1",
            { enabled: true, options: OPTIONS },
            [0, 2],
            "hash-1",
        );
        expect(invoke).toHaveBeenCalledWith(
            "set_midi_pitch_source",
            "clip-1",
            "take-1",
            { enabled: true, options: OPTIONS },
            [0, 2],
            "hash-1",
        );
    });

    it("省略的可选参数是 undefined（后端看得到「没给」，而不是「给了个 null」）", async () => {
        await paramsApi.setMidiPitchSource("clip-1", null, { enabled: false });
        expect(invoke.mock.calls[0]).toEqual([
            "set_midi_pitch_source",
            "clip-1",
            null,
            { enabled: false },
            undefined,
            undefined,
        ]);
    });

    it("关闭来源只发 enabled:false —— 规则一个字节都不动", async () => {
        await paramsApi.setMidiPitchSource("clip-1", "take-1", { enabled: false });
        const update = invoke.mock.calls[0]![3] as Record<string, unknown>;
        expect(update).toEqual({ enabled: false });
        expect(update).not.toHaveProperty("options");
    });

    it("keepIndices 是**顶层**字段，不是 update 的私货", async () => {
        await paramsApi.setMidiPitchSource("clip-1", "take-1", { enabled: true }, [1]);
        const args = invoke.mock.calls[0]!;
        expect(args[3]).toEqual({ enabled: true });
        expect(args[4]).toEqual([1]);
    });
});

describe("bake / split 各是一条宿主命令", () => {
    it("bake 传一个请求对象（建片段 + 建轨 + 写内容 = 一个撤销步）", async () => {
        const request = {
            clipId: "clip-1",
            takeId: "take-1",
            name: "baked",
            options: OPTIONS,
        };
        await paramsApi.bakeMidiPitchSource(request as never);
        expect(invoke).toHaveBeenCalledWith("bake_midi_pitch_source", request);
    });

    it("split 传 clipId + 源文件轨道下标", async () => {
        await paramsApi.splitMidiClipTracks("clip-1", [0, 3]);
        expect(invoke).toHaveBeenCalledWith("split_midi_clip_tracks", "clip-1", [0, 3]);
    });
});

describe("能力位：没有后端就不出现", () => {
    it("独立 App 里两者都关（它们只在宿主里有意义）", () => {
        expect(canBakeHostMidi()).toBe(false);
        expect(canSplitHostMidiTracks()).toBe(false);
    });

    it("插件里没有这两个位时仍然关", () => {
        window.__HFS_PLUGIN_BOOTSTRAP__ = {
            version: 1,
            viewId: "midi",
            hostCapabilities: araOnlyCaps({ midiRead: true, midiWrite: true, midiCreate: true }),
        };
        expect(canBakeHostMidi()).toBe(false);
        expect(canSplitHostMidiTracks()).toBe(false);
    });

    it("位为 true 时才开", () => {
        window.__HFS_PLUGIN_BOOTSTRAP__ = {
            version: 1,
            viewId: "midi",
            hostCapabilities: araOnlyCaps({ midiBake: true, midiSplitTracks: true }),
        };
        expect(canBakeHostMidi()).toBe(true);
        expect(canSplitHostMidiTracks()).toBe(true);
    });
});
