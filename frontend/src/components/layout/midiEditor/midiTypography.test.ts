/**
 * MIDI 文字门禁：字体只有一个来源（`shared/canvasText` + `useAppTheme().fontFamily`）。
 *
 * 【为什么是源码门禁而不是行为断言】"某处又写了一行 `ctx.font = "10px system-ui"`"
 * 在运行时完全看不出来 —— 它只在用户换字体之后才表现为"只有 MIDI 没变"。而这条
 * 恰恰是用户报的第一条。门禁允许 `shared/canvasText.ts` 里的兜底字体族，其余
 * MIDI 组件一律不得出现字体族字面量。
 */
import { describe, expect, it } from "vitest";
import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";

// 与 `panelChrome.test.ts` 同一口径：vitest 的 cwd 是 `frontend/`，用相对路径。
const MIDI_DIR = "src/components/layout/midiEditor";

function midiSources(): Array<{ file: string; source: string }> {
    return readdirSync(MIDI_DIR)
        .filter((name) => name.endsWith(".ts") || name.endsWith(".tsx"))
        .filter((name) => !name.endsWith(".test.ts") && !name.endsWith(".test.tsx"))
        .map((name) => ({ file: name, source: readFileSync(join(MIDI_DIR, name), "utf8") }));
}

describe("MIDI 文字排版", () => {
    it("MIDI 组件里不得出现字体族字面量", () => {
        const offenders = midiSources()
            .filter(({ source }) => /system-ui|sans-serif|monospace/.test(source))
            .map(({ file }) => file);
        expect(offenders).toEqual([]);
    });

    it("画布文字只能经 shared/canvasText 或共享标签生成器", () => {
        const offenders = midiSources()
            .filter(({ source }) => /ctx\.font\s*=\s*"/.test(source))
            .map(({ file }) => file);
        expect(offenders).toEqual([]);
    });
});
