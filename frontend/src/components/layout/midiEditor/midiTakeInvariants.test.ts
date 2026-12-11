/**
 * Take 级不变量的**源码门禁**（计划 Task 29 / I400–I423）。
 *
 * 【为什么是源码门禁而不是行为测试】这些判据回答的是"这个仓库里还允不允许
 * 第二种写法"：编辑器目录里再读一次 `clip.playbackRate`、菜单再拿
 * `resolveClipContentKind` 回答"有没有 MIDI"、展开时又冒出一条 body 级标记 ——
 * 每一条都能在单测里被某个夹具绕过，却会在真实工程里立刻错位。门禁把
 * "只能有一个判据 / 一个投影 / 一份数学"钉在源码上。
 *
 * 注释会被剥掉：这些文件的历史注释大量引用旧字段名（"不再读 clip.playbackRate"），
 * 按原文扫描会把解释当成违规。
 */
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";

import { describe, expect, it } from "vitest";

import { MIDI_TOOLBAR_CONTROLS, MIDI_TOOLBAR_TIERS } from "./midiToolbarSlots";
import { enUS } from "../../../i18n/en-US";
import { jaJP } from "../../../i18n/ja-JP";
import { koKR } from "../../../i18n/ko-KR";
import { zhCN } from "../../../i18n/zh-CN";
import { zhTW } from "../../../i18n/zh-TW";

const MIDI_DIR = join("src", "components", "layout", "midiEditor");
const TIMELINE_DIR = join("src", "components", "layout", "timeline");

/** 去掉块注释与整行行注释（门禁只看可执行代码）。 */
function stripComments(text: string): string {
    return text.replace(/\/\*[\s\S]*?\*\//g, "").replace(/^\s*\/\/.*$/gm, "");
}

function source(relPath: string): string {
    return stripComments(readFileSync(join("src", relPath), "utf8"));
}

function midiSource(name: string): string {
    return stripComments(readFileSync(join(MIDI_DIR, name), "utf8"));
}

function timelineSource(name: string): string {
    return stripComments(readFileSync(join(TIMELINE_DIR, name), "utf8"));
}

/** 递归列出目录下的 .ts / .tsx（跳过测试）。 */
function walkSources(dir: string): string[] {
    const out: string[] = [];
    for (const entry of readdirSync(dir)) {
        const path = join(dir, entry);
        if (statSync(path).isDirectory()) {
            out.push(...walkSources(path));
            continue;
        }
        if (!/\.tsx?$/.test(entry) || /\.test\.tsx?$/.test(entry)) continue;
        out.push(path);
    }
    return out;
}

describe("G-TAKE-CONTENT-ONE-RESOLVER", () => {
    it("「有没有 MIDI Take」只走 clipHasMidiTake，不走扁平投影", () => {
        const files = [
            "components/layout/midiEditor/MidiTargetButton.tsx",
            "components/layout/midiEditor/MidiEditorPanel.tsx",
            "components/layout/midiEditor/useMidiEditorModel.ts",
            "components/layout/TimelinePanel.tsx",
            "components/layout/timeline/hooks/useTimelineMidiActions.ts",
        ];
        for (const file of files) {
            expect(
                source(file),
                file + " 仍用 resolveClipContentKind 回答「有没有 MIDI」",
            ).not.toContain("resolveClipContentKind");
        }
    });

    it("takeContentKind.ts 同时提供 Take 级判据与 Clip 级汇总", () => {
        const text = source("utils/takeContentKind.ts");
        expect(text).toContain("resolveTakeContentKind");
        expect(text).toContain("clipHasMidiTake");
        expect(text).toContain("listMidiTakes");
    });
});

describe("G-MIDI-TARGET-ONE-PROJECTION", () => {
    it("MIDI 编辑器目录不直接读 Clip 的扁平窗口 / 速率 / Loop", () => {
        const forbidden =
            /\bclip\.(sourceStartSec|sourceEndSec|playbackRate|reversed|loopEnabled|midiTakeLengthSec)\b/;
        const offenders: string[] = [];
        for (const file of walkSources(MIDI_DIR)) {
            if (file.endsWith("midiEditorTarget.ts")) continue;
            const text = readFileSync(file, "utf8");
            if (forbidden.test(stripComments(text))) offenders.push(file);
        }
        expect(offenders, "这些文件绕过了 projectClipForTake").toEqual([]);
    });

    it("projectClipForTake 合成 Clip × Take 的速率", () => {
        const text = midiSource("midiEditorTarget.ts");
        expect(text).toContain("clipPlaybackRate");
        expect(text).toContain("take?.playbackRate");
        expect(text).toContain("clipRate * takeRate");
    });
});

describe("G-TAKE-NOTE-CACHE", () => {
    it("parseClipTakes 按 Take 内容哈希复用上一份音符", () => {
        const text = source("features/session/sessionSlice/helpersTakes.ts");
        expect(text).toContain("previousClip");
        expect(text).toContain("midiTakeContentHash");
    });

    it("hydrateMidiTakeNotes 支持写回单条 Take", () => {
        const text = source("features/session/sessionSlice.ts");
        expect(text).toContain("takeId?: string | null");
        expect(text).toContain("syncTakeMidiNotes");
    });
});

describe("G-LANE-PITCH-ONE-AXIS", () => {
    it("同一 Clip 的所有 MIDI lane 共享一根音高轴", () => {
        const text = timelineSource(join("runtime", "timelineCanvasModel.ts"));
        expect(text).toContain("resolveTakeLanePitchAxis");
        const passes = text.match(/pitchAxis: args\.pitchAxis/g) ?? [];
        expect(passes.length, "音符块与音高折线必须都收到同一根轴").toBeGreaterThanOrEqual(2);
    });
});

describe("G-LANE-LOOP-MARKERS", () => {
    it("展开时 body 不再产出标记；每条 MIDI lane 自己带一份", () => {
        const model = timelineSource(join("runtime", "timelineCanvasModel.ts"));
        expect(model).toMatch(/midiLoopMarkerOffsetsPx:\s*expanded\s*\?\s*undefined/);
        expect(model).toContain("loopMarkersPx");
        const renderer = timelineSource(join("runtime", "timelineCanvasRenderer.ts"));
        expect(renderer).toContain("for (const lane of clip.midiTakePreviewLanes ?? [])");
        expect(renderer).toContain("lane.loopMarkersPx");
    });
});

describe("G-TAKE-RATE-COMBINED", () => {
    it("lane 的消费窗口来自 projectClipForTake（clipRate × takeRate）", () => {
        const text = timelineSource("takeLaneProjection.ts");
        expect(text).toContain("projectClipForTake");
        expect(text).toContain("lane.boundary.playbackRate");
    });
});

describe("G-PREVIEW-DETAIL-KEY", () => {
    it("detailKeyFor 含视口宽度", () => {
        const text = timelineSource(join("runtime", "timelineCanvasModel.ts"));
        expect(text).toContain("Math.round(axis.viewportWidthPx * 100)");
    });
});

describe("G-TOOLBAR-COMPACT", () => {
    it("11 个控件 + 「⋯」，每个常驻控件都有自己的让位档位", () => {
        /*
         * 【为什么是 12 项】清单此前漏了「新建 MIDI 片段」—— 于是手册少写一个按钮，
         * 而"手册少一个按钮"这类缺陷没人会报（D16 / I712）。补上之后：10 个让位控件
         * + 新建 + 「⋯」。
         */
        expect(MIDI_TOOLBAR_CONTROLS).toHaveLength(12);
        const tierByControl: Record<string, number> = {
            target: MIDI_TOOLBAR_TIERS.targetName,
            transportLocate: MIDI_TOOLBAR_TIERS.transportLocate,
            grid: MIDI_TOOLBAR_TIERS.grid,
            noteLength: MIDI_TOOLBAR_TIERS.noteLength,
            snap: MIDI_TOOLBAR_TIERS.snap,
            loop: MIDI_TOOLBAR_TIERS.loop,
            laneStack: MIDI_TOOLBAR_TIERS.laneStack,
            channel: MIDI_TOOLBAR_TIERS.channel,
            monitor: MIDI_TOOLBAR_TIERS.monitor,
            settings: MIDI_TOOLBAR_TIERS.settings,
        };
        const seen = new Set<number>();
        for (const control of MIDI_TOOLBAR_CONTROLS) {
            /*
             * 【两枚控件没有让位档位，而且不该有】
             * - 「⋯」自己就是让位的**出口**；
             * - 「新建」只在**没有绑定片段**时出现 —— 那时面板里没有画布、没有工具条
             *   控件，收走它等于让空面板没有任何行动入口。
             */
            if (control.key === "overflow" || control.key === "newClip") continue;
            const tier = tierByControl[control.key];
            expect(tier, control.key + " 没有独立档位").toBeTypeOf("number");
            expect(seen.has(tier), control.key + " 与别的控件共用档位 " + tier).toBe(false);
            seen.add(tier);
        }
        expect(Math.max(...seen)).toBeLessThanOrEqual(MIDI_TOOLBAR_TIERS.max);
    });
});

describe("G-SOUND-VOCAB", () => {
    const dictionaries = [
        ["zh-CN", zhCN],
        ["zh-TW", zhTW],
        ["en-US", enUS],
        ["ja-JP", jaJP],
        ["ko-KR", koKR],
    ] as const;

    it("监听不叫试听，试听不叫监听", () => {
        for (const [name, dict] of dictionaries) {
            const monitoring = String((dict as Record<string, string>).midi_monitor_on ?? "");
            expect(monitoring, name + " 的监听文案丢了").not.toBe("");
            expect(monitoring, name + " 的监听文案混进了「试听」").not.toMatch(
                /试听|試聽|Audition|미리듣기/i,
            );
            const audition = String(
                (dict as Record<string, string>).midi_settings_audition_enabled ?? "",
            );
            expect(audition, name + " 的点击试听文案丢了").not.toBe("");
            expect(audition, name + " 的点击试听文案混进了「监听」").not.toMatch(
                /监听|監聽|Monitoring|モニター|모니터링/i,
            );
        }
    });
});

describe("G-CHORD-PRIMARY", () => {
    it("和弦对话框最后一个是 primary 插入", () => {
        const text = midiSource("MidiChordDialog.tsx");
        const cancel = text.indexOf('id: "cancel"');
        const insert = text.indexOf('id: "insert"');
        expect(cancel).toBeGreaterThan(0);
        expect(insert).toBeGreaterThan(cancel);
        const insertBlock = text.slice(insert, insert + 260);
        expect(insertBlock).toContain('intent: "primary"');
    });
});

/*
 * 【G-INSPECTOR-TABS 已随检查器删除（D1）】它断言"右轨的页签用共享分段控件、不手写
 * data-active"。右轨整层没有了，页签也就不存在 —— 这条门禁的**判据**（"选中态只有
 * 一套语言"）改由下面这条守：面板里不许再出现第二套选中态写法。
 */
describe("G-SELECTION-LANGUAGE", () => {
    it("面板不手写 data-active 的选中态", () => {
        const offenders = walkSources(MIDI_DIR).filter(
            (file) =>
                !/\.test\.(ts|tsx)$/.test(file) &&
                readFileSync(file, "utf8").includes("data-active"),
        );
        expect(offenders, "选中态只有一套语言（共享分段控件 / AppMenuItemSpec）").toEqual([]);
    });
});

describe("G-NO-STALE-MIDI-MODEL", () => {
    it("门面不再引用已删除的组件", () => {
        const text = midiSource("midiModelTypes.ts");
        expect(text).not.toContain("MidiSelectionReadout");
        expect(text).not.toContain("MidiEditorLane");
    });

    it("模型不再暴露无人渲染的 notice / error / errorDetail", () => {
        const flat = midiSource("midiEditorFlatModel.ts");
        expect(flat).not.toMatch(/\berrorDetail\b/);
        expect(flat).not.toMatch(/\bnotice\b/);
        expect(flat).not.toMatch(/\bsetError\b/);
    });
});
