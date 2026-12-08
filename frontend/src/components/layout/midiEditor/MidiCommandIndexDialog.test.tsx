// @vitest-environment jsdom
/**
 * 命令索引：**每一条命令都在表里**，而且「位置」列说的是真的。
 *
 * # 这条测试要钉的缺陷
 *
 * 上一版（「快捷键参考」）只列**已绑定键位**的命令 —— 菜单栏还在时那是正确的。
 * 菜单栏删除之后它成了唯一索引，却列不全：工具条溢出菜单里那十二项、网格跳转、
 * 菜单里没有但键位有的命令，全都缺席。用户读到的是"这个编辑器只有三十来条命令"。
 *
 * 因此本文件的第一条断言是"行数 = 命令数"，而不是"渲染没报错"。
 *
 * # 为什么「位置」也要测
 *
 * 这一列**由注册表推导**（`surfaces`）。手写的那一份会在下一次"把某条命令从菜单
 * 里拿掉"时静默变成谎言 —— 而这张表存在的全部理由就是"它说的是真的"。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { enUS } from "../../../i18n/en-US";
import { I18nProvider } from "../../../i18n/I18nProvider";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";
import {
    MIDI_COMMAND_INDEX_GROUPS,
    MIDI_COMMAND_INDEX_NO_KEYS,
    MidiCommandIndexDialog,
    midiCommandIndexSections,
    midiCommandIndexWhere,
} from "./MidiCommandIndexDialog";
import {
    MIDI_EDIT_COMMANDS,
    midiCommandLabelKey,
    midiCommandSpec,
} from "./midiCommandSpecs";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

class ResizeObserverStub {
    observe(): void {}
    unobserve(): void {}
    disconnect(): void {}
}
(globalThis as { ResizeObserver?: unknown }).ResizeObserver ??= ResizeObserverStub;

const t = (key: keyof typeof enUS) => String(enUS[key] ?? key);

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
    localStorage.setItem("hifishifter.locale", "en-US");
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
});

async function mount(labels: Record<string, string> = {}) {
    await act(async () => {
        root.render(
            <AppThemeProvider>
                <I18nProvider>
                    <MidiCommandIndexDialog
                        labels={labels as never}
                        onClose={vi.fn()}
                        t={t as never}
                    />
                </I18nProvider>
            </AppThemeProvider>,
        );
    });
}

describe("midiCommandIndexWhere", () => {
    it("菜单表面与工具条表面分开计", () => {
        expect(
            midiCommandIndexWhere({ surfaces: ["noteMenu"] } as never),
        ).toBe("menu");
        expect(
            midiCommandIndexWhere({ surfaces: ["toolbarOverflow"] } as never),
        ).toBe("toolbar");
        expect(
            midiCommandIndexWhere({ surfaces: ["emptyMenu", "toolbarOverflow"] } as never),
        ).toBe("both");
    });

    it("一个表面都没有 = 仅键位", () => {
        expect(midiCommandIndexWhere({ surfaces: [] } as never)).toBe("keys");
    });
});

describe("midiCommandIndexSections", () => {
    it("行数等于命令数（没有一条命令缺席）", () => {
        const sections = midiCommandIndexSections({}, t as never);
        const total = sections.reduce((sum, section) => sum + section.rows.length, 0);
        expect(total).toBe(MIDI_EDIT_COMMANDS.length);
        // 同一份命令不该出现两次。
        const seen = new Set<string>();
        for (const section of sections) {
            for (const row of section.rows) {
                expect(seen.has(row.command), row.command + " 出现了两次").toBe(false);
                seen.add(row.command);
            }
        }
    });

    it("每一节都在分组顺序表里，且顺序与它一致", () => {
        const sections = midiCommandIndexSections({}, t as never);
        expect(sections.length).toBeGreaterThan(0);
        const indices = sections.map((section) =>
            MIDI_COMMAND_INDEX_GROUPS.indexOf(section.group),
        );
        for (let i = 1; i < indices.length; i += 1) {
            expect(indices[i], "分节顺序漂了").toBeGreaterThan(indices[i - 1]!);
        }
        for (const section of sections) expect(section.rows.length).toBeGreaterThan(0);
    });

    it("节标题与行标签都走词典（不是裸键名）", () => {
        const sections = midiCommandIndexSections({}, t as never);
        for (const section of sections) {
            expect(section.label).not.toBe("");
            expect(section.label.startsWith("midi_")).toBe(false);
            for (const row of section.rows) {
                expect(row.label.startsWith("midi_"), row.command).toBe(false);
                expect(row.label).toBe(t(midiCommandLabelKey(row.command as never)));
            }
        }
    });

    it("有绑定显示键位，没有绑定给 null（渲染成破折号）", () => {
        const labels = { paste: "Ctrl+V" };
        const sections = midiCommandIndexSections(labels as never, t as never);
        const paste = sections
            .flatMap((section) => section.rows)
            .find((row) => row.command === "paste");
        expect(paste?.keys).toBe("Ctrl+V");
        const others = sections
            .flatMap((section) => section.rows)
            .filter((row) => row.command !== "paste");
        expect(others.length).toBeGreaterThan(0);
        for (const row of others) expect(row.keys).toBeNull();
    });

    it("「位置」列与注册表的 surfaces 一致（不会落后）", () => {
        const sections = midiCommandIndexSections({}, t as never);
        for (const section of sections) {
            for (const row of section.rows) {
                const spec = midiCommandSpec(row.command as never);
                expect(row.where, row.command).toBe(midiCommandIndexWhere(spec));
                expect(row.whereLabel).toBe(
                    t(
                        (
                            {
                                menu: "midi_command_where_menu",
                                toolbar: "midi_command_where_toolbar",
                                both: "midi_command_where_both",
                                keys: "midi_command_where_keys",
                            } as const
                        )[row.where] as keyof typeof enUS,
                    ),
                );
            }
        }
    });

    it("只有键位的命令被标成 keys（而不是悄悄消失）", () => {
        const rows = midiCommandIndexSections({}, t as never).flatMap(
            (section) => section.rows,
        );
        const keysOnly = rows.filter((row) => row.where === "keys");
        expect(keysOnly.length).toBeGreaterThan(0);
        // 注册表里"没有表面"的命令必须带 excludedReason（见 midiCommandSpecs 的契约）。
        for (const row of keysOnly) {
            expect(midiCommandSpec(row.command as never).excludedReason).toBeTruthy();
        }
    });
});

describe("MidiCommandIndexDialog", () => {
    it("渲染出全部命令与分组标题", async () => {
        await mount();
        const nodes = document.querySelectorAll("[data-hs-midi-command]");
        expect(nodes.length).toBe(MIDI_EDIT_COMMANDS.length);
        const groups = document.querySelectorAll("[data-hs-midi-command-index-group]");
        expect(groups.length).toBe(midiCommandIndexSections({}, t as never).length);
        // 标题是词典文案，不是键名。
        expect(groups[0]!.getAttribute("aria-label")).toBe(String(enUS.midi_command_group_edit));
    });

    it("没有绑定的命令显示破折号", async () => {
        await mount();
        const text = document.querySelector("[data-hs-midi-command-index]")!.textContent ?? "";
        expect(text).toContain(MIDI_COMMAND_INDEX_NO_KEYS);
        expect(text).toContain(String(enUS.midi_command_index_hint));
    });

    it("有绑定的命令显示键位，且只出现一次", async () => {
        await mount({ paste: "Ctrl+V" });
        const row = document.querySelector('[data-hs-midi-command="paste"]')!;
        expect(row.textContent).toContain("Ctrl+V");
        expect(row.getAttribute("data-hs-midi-command-where")).toBe("menu");
    });
});
