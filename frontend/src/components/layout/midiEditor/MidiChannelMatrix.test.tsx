// @vitest-environment jsdom
/**
 * 16 位通道矩阵：**一份实现，两种形态**。
 *
 * 【为什么两种形态都要测】菜单形态与对话框形态共用同一张通道表，但**patch 的语义**
 * 是各自实现的。只测一种，另一种就可以悄悄变成"每次切换都清空其它位"——而那个
 * 症状在界面上表现为"点了没反应"（下一次 IPC 回读把刚点的那位抹掉）。
 *
 * 【为什么用受控壳】菜单形态现在只发命令（`setChannelState` + 「列|通道」载荷），
 * 因此这里把命令真的接到一个掩码上 —— 它同时验证了载荷的编解码。只有把状态
 * 真的接起来，才能证明连续两次点击是**累加**的。
 */
import React from "react";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, test } from "vitest";

import { enUS } from "../../../i18n/en-US";
import { I18nProvider } from "../../../i18n/I18nProvider";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";
import { MidiChannelMatrix } from "./MidiChannelMatrix";
import { midiChannelMenuItems } from "./midiChannelMenu";
import { decodeChannelState } from "./midiCommandPayloads";
import { MIDI_CHANNEL_ALL, toggleChannelBit } from "../../../features/midiEditor/channels";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const t = (key: keyof typeof enUS) => String(enUS[key]);
const tVars = (key: keyof typeof enUS, vars: Record<string, string | number>) =>
    String(enUS[key]).replace(/\{(\w+)\}/g, (_match, name: string) => String(vars[name] ?? ""));

test("菜单形态：逐位切换只翻转那一位", () => {
    let mask = 0b0000_0000_0000_0101; // 通道 1 与 3
    /* 命令的**唯一**执行者：解码载荷 → 改掩码（列必须是 audible，即试听通道）。 */
    const runCommand = (command: string, payload?: string | number) => {
        expect(command).toBe("setChannelState");
        const decoded = decodeChannelState(payload);
        expect(decoded?.column).toBe("audible");
        if (decoded?.target === "all") mask = MIDI_CHANNEL_ALL;
        else if (decoded?.target === "none") mask = 0;
        else if (typeof decoded?.target === "number") mask = toggleChannelBit(mask, decoded.target);
    };
    const items = midiChannelMenuItems({
        value: mask,
        column: "audible",
        runCommand,
        t,
        tVars,
        theme: "dark",
    });

    const byKey = new Map(items.map((item) => [item.key, item]));
    expect(byKey.size).toBe(2 + 16);
    expect(items[0]!.key).toBe("all");
    expect(items[1]!.key).toBe("none");

    // 通道 2（下标 1）原本关着：点一次打开，其它位不动。
    byKey.get("ch-1")!.onSelect!();
    expect(mask).toBe(0b0000_0000_0000_0111);
    // 再点一次关掉它，仍然不动其它位。
    byKey.get("ch-1")!.onSelect!();
    expect(mask).toBe(0b0000_0000_0000_0101);

    // 全选 / 全不选是同一个掩码的边界值。
    byKey.get("all")!.onSelect!();
    expect(mask).toBe(0xffff);
    byKey.get("none")!.onSelect!();
    expect(mask).toBe(0);

    // 逐位项必须保持菜单打开（否则连点两个通道要重开两次菜单）。
    for (const item of items.slice(2)) expect(item.keepOpen).toBe(true);
    // 勾选态读的是**当前**掩码，不是初始值。
    const rechecked = midiChannelMenuItems({
        value: 0b10,
        column: "audible",
        runCommand: () => undefined,
        t,
        tVars,
        theme: "dark",
    });
    expect(rechecked.find((item) => item.key === "ch-1")!.checked).toBe(true);
    expect(rechecked.find((item) => item.key === "ch-0")!.checked).toBe(false);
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

function Matrix({ initial }: { initial: number }) {
    const [mask, setMask] = React.useState(initial);
    return (
        <MidiChannelMatrix
            value={mask}
            onPatch={(updater) => setMask((current) => updater(current))}
            t={t}
            tVars={tVars}
            theme="dark"
        />
    );
}

test("对话框形态：4×4 共 16 枚，逐位切换不清空其它位", async () => {
    await act(async () => {
        root.render(
            <AppThemeProvider>
                <I18nProvider>
                    <Matrix initial={0b0001} />
                </I18nProvider>
            </AppThemeProvider>,
        );
    });
    const buttons = [...host.querySelectorAll("button")];
    expect(buttons).toHaveLength(16);
    expect(buttons.map((button) => button.textContent)).toEqual(
        Array.from({ length: 16 }, (_unused, index) => String(index + 1)),
    );
    expect(buttons[0]!.getAttribute("aria-pressed")).toBe("true");
    expect(buttons[3]!.getAttribute("aria-pressed")).toBe("false");
    /*
     * 身份表达：每颗按钮都有"通道 N"的可读名（数字本身读不出含义），
     * 且激活态**不是**整颗刷强调色 —— 填充保持透明，只有通道色描边与左侧色条。
     */
    expect(buttons[0]!.getAttribute("aria-label")).toBe("Channel 1");
    expect(buttons[15]!.getAttribute("aria-label")).toBe("Channel 16");
    expect(buttons[0]!.hasAttribute("data-on")).toBe(true);
    expect(buttons[0]!.className).not.toContain("rt-variant-solid");
    // 16 个色块都在（矩阵是唯一的"查表"界面）。
    expect(host.querySelectorAll("[data-hs-midi-channel-chip]")).toHaveLength(16);

    await act(async () => buttons[3]!.click());
    expect(buttons[0]!.getAttribute("aria-pressed")).toBe("true");
    expect(buttons[3]!.getAttribute("aria-pressed")).toBe("true");

    await act(async () => buttons[0]!.click());
    expect(buttons[0]!.getAttribute("aria-pressed")).toBe("false");
    expect(buttons[3]!.getAttribute("aria-pressed")).toBe("true");
});
