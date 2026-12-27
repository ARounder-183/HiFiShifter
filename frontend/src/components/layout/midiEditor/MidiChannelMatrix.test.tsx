// @vitest-environment jsdom
/**
 * 16 位通道矩阵：**一份实现，三列**（I305）。
 *
 * 【为什么三列都要测】三列共用同一份渲染，但**取值语义**不同：听 / 看是掩码位，
 * 写是单选值。只测一种，另一种就可以悄悄变成"每次点都清空其它位"——而那个症状
 * 在界面上表现为"点了没反应"（下一次 IPC 回读把刚点的那位抹掉）。
 *
 * 【为什么用受控壳】矩阵只发"这一格点了"，值由调用方接住。只有把状态真的接起来，
 * 才能证明连续两次点击是**累加**的、而"写"列是**互斥**的。
 */
import React from "react";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { enUS } from "../../../i18n/en-US";
import { I18nProvider } from "../../../i18n/I18nProvider";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";
import { MidiChannelMatrix, type MidiChannelMatrixColumn } from "./MidiChannelMatrix";
import { midiChannelMenuItems } from "./midiChannelMenu";
import { decodeChannelState } from "./midiCommandPayloads";
import { MIDI_CHANNEL_ALL, toggleChannelBit } from "../../../features/midiEditor/channels";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const t = (key: keyof typeof enUS) => String(enUS[key]);
const tVars = (key: keyof typeof enUS, vars: Record<string, string | number>) =>
    String(enUS[key]).replace(/\{(\w+)\}/g, (_match, name: string) => String(vars[name] ?? ""));

/** 三列的受控壳：听 / 看是掩码，写是单选。 */
function columns(
    state: { audible: number; visible: number; write: number },
    set: (patch: Partial<typeof state>) => void,
): MidiChannelMatrixColumn[] {
    return [
        {
            key: "audible",
            label: "audible",
            mode: "multi",
            value: state.audible,
            onToggle: (channel) => set({ audible: toggleChannelBit(state.audible, channel) }),
            onAll: () => set({ audible: MIDI_CHANNEL_ALL }),
            onNone: () => set({ audible: 0 }),
        },
        {
            key: "visible",
            label: "visible",
            mode: "multi",
            value: state.visible,
            onToggle: (channel) => set({ visible: toggleChannelBit(state.visible, channel) }),
            onAll: () => set({ visible: MIDI_CHANNEL_ALL }),
            onNone: () => set({ visible: 0 }),
        },
        {
            key: "write",
            label: "write",
            mode: "single",
            value: state.write,
            onToggle: (channel) => set({ write: channel }),
        },
    ];
}

describe("菜单形态：三个子菜单", () => {
    it("三列各 16 项；「全部 / 全不选」只在掩码列（写列没有）", () => {
        const items = midiChannelMenuItems({
            state: { audible: 0b101, visible: 0b111, write: 2 },
            columnLabels: { audible: "A", visible: "V", write: "W" },
            t,
            tVars,
            theme: "dark",
            runCommand: () => undefined,
        });
        expect(items.map((item) => item.key)).toEqual(["audible", "visible", "write"]);
        expect(items[0]!.items).toHaveLength(18);
        expect(items[1]!.items).toHaveLength(18);
        expect(items[2]!.items).toHaveLength(16);
    });

    it("点一格 = 一条 setChannelState（列 + 通道）", () => {
        let state = { audible: 0b101, visible: 0, write: 0 };
        const runCommand = vi.fn((command: string, payload?: string | number) => {
            expect(command).toBe("setChannelState");
            const decoded = decodeChannelState(payload)!;
            if (decoded.target === "all") state = { ...state, [decoded.column]: MIDI_CHANNEL_ALL };
            else if (decoded.target === "none") state = { ...state, [decoded.column]: 0 };
            else if (decoded.column === "write")
                state = { ...state, write: decoded.target as number };
            else
                state = {
                    ...state,
                    [decoded.column]: toggleChannelBit(
                        state[decoded.column as "audible" | "visible"],
                        decoded.target as number,
                    ),
                };
        });
        const items = midiChannelMenuItems({
            state,
            columnLabels: { audible: "A", visible: "V", write: "W" },
            t,
            tVars,
            theme: "dark",
            runCommand,
        });
        const audible = items[0]!.items ?? [];
        // 通道 2（下标 1）原本关着：点一次打开，其它位不动。
        audible.find((item) => item.key === "audible-1")!.onSelect!();
        expect(state.audible).toBe(0b111);
        // 再点一次关掉它。
        audible.find((item) => item.key === "audible-1")!.onSelect!();
        expect(state.audible).toBe(0b101);
        // 写列是单选：点通道 9 就是 9。
        (items[2]!.items ?? []).find((item) => item.key === "write-9")!.onSelect!();
        expect(state.write).toBe(9);
        // 勾选态读的是**当前**值。
        const rechecked = midiChannelMenuItems({
            state: { audible: 0b10, visible: 0, write: 9 },
            columnLabels: { audible: "A", visible: "V", write: "W" },
            t,
            tVars,
            theme: "dark",
            runCommand: () => undefined,
        });
        expect((rechecked[0]!.items ?? []).find((i) => i.key === "audible-1")!.checked).toBe(true);
        expect((rechecked[0]!.items ?? []).find((i) => i.key === "audible-0")!.checked).toBe(false);
        expect((rechecked[2]!.items ?? []).find((i) => i.key === "write-9")!.checked).toBe(true);
        // 逐位项必须保持菜单打开（否则连点两个通道要重开两次菜单）。
        for (const item of rechecked[0]!.items!.slice(0, 16)) expect(item.keepOpen).toBe(true);
    });
});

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

function Matrix({ initial }: { initial: { audible: number; visible: number; write: number } }) {
    const [state, setState] = React.useState(initial);
    return (
        <MidiChannelMatrix
            label="channels"
            columns={columns(state, (patch) => setState((current) => ({ ...current, ...patch })))}
            t={t}
            tVars={tVars}
            theme="dark"
        />
    );
}

describe("对话框形态：三列表格", () => {
    it("三列各 16 格 + 一个「全部」行；通道号在左列", async () => {
        await act(async () => {
            root.render(
                <AppThemeProvider>
                    <I18nProvider>
                        <Matrix initial={{ audible: 0b0001, visible: 0, write: 0 }} />
                    </I18nProvider>
                </AppThemeProvider>,
            );
        });
        const table = host.querySelector<HTMLTableElement>("[data-hs-midi-channel-matrix]");
        expect(table, "矩阵必须是真 table").not.toBeNull();
        expect(table!.tagName).toBe("TABLE");
        expect(table!.getAttribute("aria-label")).toBe("channels");
        expect(table!.querySelectorAll("th[scope=col]")).toHaveLength(4);
        const cells = [...host.querySelectorAll<HTMLElement>("[data-hs-midi-channel-button]")];
        expect(cells).toHaveLength(48);
        for (const cell of cells) expect(cell.className).toContain("size-7");
        expect(host.querySelectorAll('[role="radiogroup"]')).toHaveLength(1);
        expect(host.querySelectorAll('[role="radiogroup"] [role="radio"]')).toHaveLength(16);
        expect(host.querySelector('[data-hs-midi-channel-all="audible"]')?.textContent).toContain(
            String(enUS.midi_channel_select_all),
        );
        expect(host.querySelector('[data-hs-midi-channel-none="audible"]')?.textContent).toContain(
            String(enUS.midi_channel_select_none),
        );
        for (const column of ["audible", "visible", "write"]) {
            expect(
                host.querySelectorAll('[data-hs-midi-channel-column="' + column + '"]'),
            ).toHaveLength(16);
        }
        // 三列的列头都在。
        for (const column of ["audible", "visible", "write"]) {
            expect(
                host.querySelector('[data-hs-midi-channel-column-head="' + column + '"]'),
            ).not.toBeNull();
        }
        // 16 个色块都在（矩阵是唯一的"查表"界面）。
        expect(host.querySelectorAll("[data-hs-midi-channel-chip]")).toHaveLength(16);
        // 激活态**不是**整颗刷强调色：填充保持透明，只有通道色描边。
        const first = host.querySelector<HTMLElement>('[data-hs-midi-channel-column="audible"]')!;
        expect(first.getAttribute("aria-pressed")).toBe("true");
        expect(first.className).not.toContain("rt-variant-solid");
    });

    it("逐位切换不清空其它位；「写」列互斥", async () => {
        await act(async () => {
            root.render(
                <AppThemeProvider>
                    <I18nProvider>
                        <Matrix initial={{ audible: 0b0001, visible: 0, write: 0 }} />
                    </I18nProvider>
                </AppThemeProvider>,
            );
        });
        const audible = () => [
            ...host.querySelectorAll<HTMLElement>('[data-hs-midi-channel-column="audible"]'),
        ];
        const write = () => [
            ...host.querySelectorAll<HTMLElement>('[data-hs-midi-channel-column="write"]'),
        ];
        await act(async () => audible()[3]!.click());
        expect(audible()[0]!.getAttribute("aria-pressed")).toBe("true");
        expect(audible()[3]!.getAttribute("aria-pressed")).toBe("true");
        await act(async () => audible()[0]!.click());
        expect(audible()[0]!.getAttribute("aria-pressed")).toBe("false");
        expect(audible()[3]!.getAttribute("aria-pressed")).toBe("true");
        // 写列：点 5 号之后只有 5 号亮。
        await act(async () => write()[5]!.click());
        expect(write()[5]!.getAttribute("aria-checked")).toBe("true");
        expect(write()[0]!.getAttribute("aria-checked")).toBe("false");
    });

    it("「全部」行只作用于掩码列（写列那一格是 —）", async () => {
        await act(async () => {
            root.render(
                <AppThemeProvider>
                    <I18nProvider>
                        <Matrix initial={{ audible: 0, visible: 0, write: 3 }} />
                    </I18nProvider>
                </AppThemeProvider>,
            );
        });
        expect(host.querySelector('[data-hs-midi-channel-all="write"]')).toBeNull();
        await act(async () =>
            host.querySelector<HTMLElement>('[data-hs-midi-channel-all="visible"]')!.click(),
        );
        const visible = [
            ...host.querySelectorAll<HTMLElement>('[data-hs-midi-channel-column="visible"]'),
        ];
        expect(visible.every((cell) => cell.getAttribute("aria-pressed") === "true")).toBe(true);
        // 写列没被「全部」影响。
        const write = [
            ...host.querySelectorAll<HTMLElement>('[data-hs-midi-channel-column="write"]'),
        ];
        expect(write[3]!.getAttribute("aria-checked")).toBe("true");
    });
});
