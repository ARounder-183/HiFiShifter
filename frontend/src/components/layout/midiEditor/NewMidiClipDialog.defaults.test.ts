/**
 * 新建 MIDI 片段对话框的**默认值**（node，无 DOM）。
 *
 * 【为什么值得单独钉】这个对话框有两个"默认值"，它们此前都与面板的其它部分
 * 不一致，而且不一致只在使用时才显形：
 *
 * 1. **长度**写死 `4`（秒）。空编辑器的草稿走 `midiDraftLengthSec(midiBarSec(...))`
 *    —— 120 BPM / 4-4 下是 **8 秒**。用户先看到 8 秒的草稿，点"新建"却建出 4 秒。
 *    现在两边都走 `midiNewClipDefaultLengthSec`，本文件钉住"同一个数"。
 * 2. **名称**初值写死 `"MIDI 1"`。五个语系里都是英文，而且第二条片段仍然叫
 *    "MIDI 1"。现在初值是空串，打开时按 `midi_default_clip_name` 模板填序号。
 *
 * 结构断言（源码里不许再出现写死的秒数与英文名）必须放在 node 环境：
 * jsdom 下 `import.meta.url` 不是 `file:` URL，`readFileSync` 读不了。
 */
import { readFileSync } from "node:fs";

import { describe, expect, it } from "vitest";

import { enUS } from "../../../i18n/en-US";
import { midiBarSec, midiDraftLengthSec, midiNewClipDefaultLengthSec } from "./midiItemTarget";
import { midiDefaultClipName } from "./NewMidiClipDialog";

const SOURCE = readFileSync(new URL("./NewMidiClipDialog.tsx", import.meta.url), "utf8");

const tVars = (key: keyof typeof enUS, vars: Record<string, string | number>) => {
    let out = String(enUS[key] ?? key);
    for (const [name, value] of Object.entries(vars)) {
        out = out.split("{" + name + "}").join(String(value));
    }
    return out;
};

describe("默认长度按小节算", () => {
    it("与空编辑器草稿是同一个数", () => {
        for (const [bpm, beats] of [
            [120, 4],
            [60, 4],
            [120, 3],
            [90, 6],
        ] as const) {
            expect(midiNewClipDefaultLengthSec(bpm, beats)).toBeCloseTo(
                midiDraftLengthSec(midiBarSec(bpm, beats)),
            );
        }
    });

    it("不是一个写死的秒数", () => {
        // 120 BPM / 4-4 → 4 小节 = 8 秒；旧值 4 秒在这里会露馅。
        expect(midiNewClipDefaultLengthSec(120, 4)).toBeCloseTo(8);
        expect(midiNewClipDefaultLengthSec(60, 4)).toBeCloseTo(16);
        // 非法输入退回 120 BPM / 4-4，而不是 NaN 或 0。
        expect(midiNewClipDefaultLengthSec(Number.NaN, Number.NaN)).toBeCloseTo(8);
    });

    it("对话框里不再写死秒数", () => {
        expect(SOURCE).not.toMatch(/useState\(4\)/);
        expect(SOURCE).not.toMatch(/setLengthSec\(4\)/);
        expect(SOURCE).toContain("midiNewClipDefaultLengthSec");
    });

    it("草稿长度与对话框长度只此一处定义", () => {
        /*
         * 面板模型也必须走同一个函数，否则"同一屏两个默认长度"会重新长出来。
         * 草稿长度住在能力位那一份（`useMidiEditorCapabilities` 的
         * `useMidiEditorItemTarget`）—— 拆到哪里都行，但**只能有一处**。
         */
        const target = readFileSync(
            new URL("./useMidiEditorCapabilities.ts", import.meta.url),
            "utf8",
        );
        expect(target).toContain("midiNewClipDefaultLengthSec");
        expect(target).not.toMatch(/midiDraftLengthSec\(/);
    });
});

describe("默认名称来自模板", () => {
    it("序号 = 现有 MIDI 片段数 + 1", () => {
        // 只有"是 MIDI"的片段参与计数：`midiNoteCount: 0` 也算（空 MIDI 片段），
        // 而 `null` 表示"不是 MIDI"。
        const clips = [
            { midiNoteCount: 0 },
            { midiContentKind: "midi_take" },
            { midiNoteCount: null },
            {},
        ];
        expect(midiDefaultClipName(clips, tVars)).toBe(tVars("midi_default_clip_name", { n: 3 }));
        expect(midiDefaultClipName([], tVars)).toBe(tVars("midi_default_clip_name", { n: 1 }));
    });

    it("初值不是硬编码英文", () => {
        // 只看**赋值**：文件头的注释里刻意提到过旧的 `"MIDI 1"`，
        // 用整文件 `not.toContain` 会把说明文字也当成违规。
        expect(SOURCE).not.toMatch(/useState\("MIDI 1"\)/);
        expect(SOURCE).not.toMatch(/setName\("MIDI 1"\)/);
        expect(SOURCE).toMatch(/useState\(""\)/);
    });

    it("名称被清空时提交的是本地化默认名，不是空串", () => {
        expect(SOURCE).toContain("name.trim() || midiDefaultClipName(clips, tVars)");
    });
});
