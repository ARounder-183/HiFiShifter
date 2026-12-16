/**
 * 命令带模型的门禁（I303）。
 *
 * 【它防的是什么】"命令带里每一行都能执行、禁用态与右键菜单同源"是一条**数据**
 * 判据：只要模型是纯函数，它就能被逐条断言，而不必去 DOM 里数行、猜颜色。
 */
import { describe, expect, it } from "vitest";

import { MIDI_EDIT_COMMANDS, midiCommandSpec, type MidiCommandState } from "./midiCommandSpecs";
import {
    MIDI_PALETTE_RECENT_SECTION,
    midiPaletteAllRows,
    midiPaletteRows,
    midiPaletteScore,
} from "./midiCommandPaletteModel";

/**
 * 词典替身：只翻几条用得上的，其余回落到键名。
 *
 * 【为什么不能直接用 `(key) => key`】匹配是**按文案**做的（用户看到的是文案，
 * 不是键名）。只回落到键名的话，所有中文查询都会落空 —— 那不是模型的缺陷，
 * 是替身没提供文案。
 */
const LABELS: Record<string, string> = {
    midi_quantize: "量化",
    midi_align_pitch_to_scale: "对齐到音阶",
    midi_cut: "剪切",
    midi_copy: "复制",
    midi_transpose: "移调",
};
const t = (key: string) => LABELS[key] ?? key;

function state(overrides: Partial<MidiCommandState> = {}): MidiCommandState {
    return {
        canWrite: true,
        caps: {
            canWrite: true,
            canCopyMidi: true,
            canExportMidi: true,
            canOpenHostEditor: false,
            canChangePitchSource: true,
            canMuteOthers: true,
            canAttachPitchReference: true,
            canBakePitchSource: true,
        },
        selectionCount: 1,
        noteCount: 4,
        clipboardCount: 0,
        playheadInClip: true,
        selectionMixed: { pitch: false, channel: false, velocity: false, muted: false },
        single: {
            pitch: 60,
            startSec: 1,
            lengthSec: 0.5,
            velocity: 100,
            channel: 0,
            muted: false,
        },
        common: { channel: 0, muted: false },
        pitchSource: false,
        pitchSourceOptions: null,
        selectionChannels: [0],
        view: { ghostNotes: false, showMidiLayer: true },
        midiSnapEnabled: true,
        midiGrid: "1/16",
        laneValue: null,
        laneBend: false,
        pointerPitch: null,
        t: (key: string) => key,
        ...overrides,
    } as MidiCommandState;
}

const noShortcuts = {};

function commands(sections: ReturnType<typeof midiPaletteRows>): string[] {
    return sections.flatMap((section) => section.rows.map((row) => row.command));
}

describe("midiPaletteScore", () => {
    it("完全相等 > 前缀 > 词首 > 子串 > 不匹配", () => {
        expect(midiPaletteScore("量化", "量化")).toBe(1000);
        expect(midiPaletteScore("量化到网格", "量化")).toBe(800);
        // 中文没有词边界：`全部量化` 是一个词，命中靠子串（400）。
        expect(midiPaletteScore("全部量化", "量化")).toBe(400);
        // 有分隔符时词首才成立。
        expect(midiPaletteScore("全部 量化", "量化")).toBe(600);
        expect(midiPaletteScore("移调", "量化")).toBe(0);
    });

    it("驼峰命令名按词首命中", () => {
        expect(midiPaletteScore("removeOverlaps", "overlaps")).toBe(600);
    });

    it("大小写不敏感", () => {
        expect(midiPaletteScore("Quantize", "quant")).toBe(800);
    });

    it("空查询命中一切（分数 1）", () => {
        expect(midiPaletteScore("随便什么", "   ")).toBe(1);
    });
});

describe("midiPaletteRows：空查询", () => {
    it("列出**全部可执行**命令（除载荷专用的那几条，一条都不少）", () => {
        const rows = midiPaletteRows({
            query: "",
            state: state(),
            shortcuts: noShortcuts,
            recent: [],
            t,
        });
        /*
         * 载荷专用命令（`payloadOnly`）不列：它们的值域是"项目里的某一条片段 /
         * 某一个源"，命令带摆不下 —— 列出来就是一个点了没反应的条目。
         */
        const expected = MIDI_EDIT_COMMANDS.filter(
            (command) => midiCommandSpec(command).payloadOnly == null,
        );
        /*
         * 【为什么是 65 而不是 80】这一轮删掉了九条同义 / 低频命令（音高对齐到音阶
         * 等价于音阶量化、长度接下一枚等价于连奏的 next 模式、三条力度合并成一条、
         * 两条"选同力度/长度"、事件列表与片段信息），并新增了四条（力度…、长度…、
         * 规则…、取自片段）。命令带因此从 81 条降到 70 条出头 —— 而"更短"正是目标：
         * 命令带是"这个编辑器能做什么"的答案，重复的答案只会让人读三遍。
         */
        expect(expected.length).toBeGreaterThan(65);
        expect(commands(rows).sort()).toEqual([...expected].sort());
    });

    it("按分组次序分节，且每节非空", () => {
        const rows = midiPaletteRows({
            query: "",
            state: state(),
            shortcuts: noShortcuts,
            recent: [],
            t,
        });
        for (const section of rows) expect(section.rows.length).toBeGreaterThan(0);
        expect(rows[0]?.id).toBe("edit");
    });

    it("最近使用排在最前，且顺序按 MRU", () => {
        const rows = midiPaletteRows({
            query: "",
            state: state(),
            shortcuts: noShortcuts,
            recent: ["transpose", "quantize"],
            t,
        });
        expect(rows[0]?.id).toBe(MIDI_PALETTE_RECENT_SECTION);
        expect(rows[0]?.rows.map((row) => row.command)).toEqual(["transpose", "quantize"]);
        // 全部里仍然有它们（最近是**额外的入口**，不是筛选）。
        expect(commands(rows)).toContain("transpose");
    });

    it("最近使用里已经不存在的命令自动消失（不需要迁移）", () => {
        const rows = midiPaletteRows({
            query: "",
            state: state(),
            shortcuts: noShortcuts,
            recent: ["commandIndex", "quantize"],
            t,
        });
        expect(rows[0]?.rows.map((row) => row.command)).toEqual(["quantize"]);
    });
});

describe("midiPaletteRows：查询", () => {
    it("「量化」前缀命中排第一", () => {
        const rows = midiPaletteRows({
            query: "量化",
            state: state(),
            shortcuts: noShortcuts,
            recent: [],
            t,
        });
        expect(rows).toHaveLength(1);
        expect(rows[0]?.id).toBe("results");
        expect(rows[0]?.rows[0]?.command).toBe("quantize");
    });

    it("不匹配的命令不出现", () => {
        const rows = midiPaletteRows({
            query: "zzzz",
            state: state(),
            shortcuts: noShortcuts,
            recent: [],
            t,
        });
        expect(rows).toEqual([]);
    });

    it("命令名也能搜（quantize）", () => {
        const rows = midiPaletteRows({
            query: "quant",
            state: state(),
            shortcuts: noShortcuts,
            recent: [],
            t,
        });
        expect(rows[0]?.rows[0]?.command).toBe("quantize");
    });
});

describe("禁用态与右键菜单同源（I303）", () => {
    it("空选区时「剪切」仍然列出，但禁用", () => {
        const rows = midiPaletteRows({
            query: "剪切",
            state: state({ selectionCount: 0 }),
            shortcuts: noShortcuts,
            recent: [],
            t,
        });
        const cut = rows[0]?.rows.find((row) => row.command === "cut");
        expect(cut).toBeDefined();
        expect(cut?.disabled).toBe(true);
    });

    it("有选区时「剪切」可用", () => {
        const rows = midiPaletteRows({
            query: "剪切",
            state: state({ selectionCount: 1 }),
            shortcuts: noShortcuts,
            recent: [],
            t,
        });
        expect(rows[0]?.rows.find((row) => row.command === "cut")?.disabled).toBe(false);
    });

    it("只读 take 里写入类命令全部禁用", () => {
        // `writeOnly` 读的是 `caps.canWrite`（能力位），不是 `state.canWrite`。
        const readOnly = state({
            canWrite: false,
            caps: {
                canWrite: false,
                canCopyMidi: true,
                canExportMidi: true,
                canOpenHostEditor: false,
                canChangePitchSource: true,
                canMuteOthers: true,
                canAttachPitchReference: true,
                canBakePitchSource: true,
            },
        });
        const rows = midiPaletteAllRows({ state: readOnly, shortcuts: noShortcuts, t });
        const byCommand = new Map(rows.map((row) => [row.command, row]));
        // 视图类不受影响，写入类全部灰掉。
        expect(byCommand.get("zoomToFit")?.disabled).toBe(false);
        expect(byCommand.get("quantize")?.disabled).toBe(true);
    });

    it("能力不可用（visible === false）读作禁用，而不是消失", () => {
        // 「在宿主编辑器中打开」在独立 App 里不可用（caps.canOpenHostEditor）。
        const rows = midiPaletteAllRows({ state: state(), shortcuts: noShortcuts, t });
        const open = rows.find((row) => row.command === "openHostEditor");
        expect(open).toBeDefined();
        expect(open?.disabled).toBe(true);
    });

    it("每一行都带键位与位置两列（可为 null / 文案）", () => {
        const rows = midiPaletteAllRows({ state: state(), shortcuts: { quantize: "Q" }, t });
        const quantize = rows.find((row) => row.command === "quantize");
        expect(quantize?.keys).toBe("Q");
        expect(quantize?.whereLabel.length).toBeGreaterThan(0);
        expect(rows.every((row) => row.whereLabel.length > 0)).toBe(true);
    });
});
