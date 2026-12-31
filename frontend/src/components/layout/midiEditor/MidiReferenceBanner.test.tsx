// @vitest-environment jsdom
/**
 * 音高参考横幅：**谁在驱动谁**的唯一状态出口（I706）。
 *
 * 【为什么它必须有测试】横幅只在参考开着时存在。它一旦"少一段"或"按钮点不动"，
 * 用户看到的是"我点了「作为音高参考」，屏幕上什么都没变" —— 而那正是这条规则
 * 存在的理由。这里钉住三件事：
 *
 * 1. 「取自「X」」只在真的来自另一条片段时出现（自己的音符不写这一段）；
 * 2. 参与数是"几枚音符在喂这条规则"，不是音符总数；
 * 3. 两个按钮都真的调到回调（它们是产品的控件，不是装饰）。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { enUS } from "../../../i18n/en-US";
import { MidiReferenceBanner } from "./MidiReferenceBanner";
import { resolveMidiReferenceScope } from "./midiReferenceScope";
import type { MidiNote } from "../../../features/midiEditor/types";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const t = (key: keyof typeof enUS) => String(enUS[key]);
const tVars = (key: keyof typeof enUS, vars: Record<string, string | number>) =>
    String(enUS[key]).replace(/\{(\w+)\}/g, (_match, name: string) => String(vars[name] ?? ""));

function note(overrides: Partial<MidiNote> = {}): MidiNote {
    return {
        startSec: 0,
        endSec: 1,
        note: 60,
        velocity: 100,
        channel: 0,
        muted: false,
        releaseVelocity: 0,
        ...overrides,
    };
}

let container: HTMLDivElement;
let root: Root;

beforeEach(() => {
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
});

afterEach(() => {
    act(() => root.unmount());
    container.remove();
});

function render(props: {
    notes: readonly MidiNote[];
    sourceName?: string | null;
    onOpenRules?: () => void;
    onDisable?: () => void;
}) {
    const scope = resolveMidiReferenceScope(
        { enabled: true, options: { channels: 0xffff, flatten: "highest", fill_gaps: false } },
        props.notes,
        1,
    );
    act(() =>
        root.render(
            <MidiReferenceBanner
                scope={scope}
                sourceName={props.sourceName ?? null}
                onOpenRules={props.onOpenRules ?? (() => undefined)}
                onDisable={props.onDisable ?? (() => undefined)}
                t={t}
                tVars={tVars}
            />,
        ),
    );
}

describe("MidiReferenceBanner", () => {
    it("参考来自自己的音符时不写「取自」那一段", () => {
        render({ notes: [note()] });
        expect(container.querySelector("[data-hs-midi-reference-banner]")).not.toBeNull();
        expect(container.querySelector("[data-hs-midi-reference-from]")).toBeNull();
    });

    it("参考来自另一条片段时写出它的名字", () => {
        render({ notes: [note()], sourceName: "Bass" });
        const from = container.querySelector("[data-hs-midi-reference-from]");
        expect(from?.getAttribute("data-hs-midi-reference-from")).toBe("Bass");
        expect(from?.textContent).toContain("Bass");
    });

    it("参与数是「喂这条规则的那几枚」，不是音符总数", () => {
        render({ notes: [note(), note({ muted: true }), note({ channel: 3 })] });
        const participation = container.querySelector("[data-hs-midi-reference-participation]");
        // 默认规则 = 全部通道，因此只有被静音的那一枚不参与。
        expect(participation?.getAttribute("data-hs-midi-reference-participation")).toBe("2");
    });

    it("「规则...」与「关闭参考」都真的调到回调", () => {
        const onOpenRules = vi.fn();
        const onDisable = vi.fn();
        render({ notes: [note()], onOpenRules, onDisable });
        const rules = container.querySelector("[data-hs-midi-reference-rules]");
        const disable = container.querySelector("[data-hs-midi-reference-disable]");
        expect(rules).not.toBeNull();
        expect(disable).not.toBeNull();
        act(() => (rules as HTMLElement).click());
        act(() => (disable as HTMLElement).click());
        expect(onOpenRules).toHaveBeenCalledTimes(1);
        expect(onDisable).toHaveBeenCalledTimes(1);
    });
});
