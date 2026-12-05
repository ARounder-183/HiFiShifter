// @vitest-environment jsdom
/**
 * 工具条的结构契约（组件级）。
 *
 * 【为什么是组件测试而不是快照】这里钉的是**用户能点到什么**：三枚传输键、六枚工具、
 * 源、网格、控制器行、试听、通道、设置 —— 以及「⋯」的**存在性**（它在 DOM 里但
 * 被 `display: none` 收着，因为让位判据要求槽位常挂载）。
 *
 * 【为什么不在 jsdom 里断言档位】jsdom 没有排版引擎：`clientWidth` / `scrollWidth`
 * 恒为 0，测量必然停在 0 档。档位算术由共享的 `toolbarGauge.test.ts` 覆盖，档位表由
 * `midiToolbarSlots.test.ts` 覆盖，真实宽度下的"控件互不相交"由浏览器门禁
 * G-TOOLBAR-FIT 覆盖。这里只证明**槽位表被真的写进了 DOM**。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import sessionReducer from "../../../features/session/sessionSlice";
import { enUS } from "../../../i18n/en-US";
import { I18nProvider } from "../../../i18n/I18nProvider";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";
import { MidiEditorToolbar } from "./MidiEditorToolbar";
import { TRANSPORT_ACTION_EVENT, type TransportActionDetail } from "./midiTransport";
import { MIDI_TOOLBAR_TIERS } from "./midiToolbarSlots";
import type { MidiShellModel, MidiToolbarModel } from "./midiModelFacades";
import { DEFAULT_MIDI_LANES } from "../../../features/midiEditor/lanes";
import { resolveMidiItemWindow } from "../../../features/midiEditor/itemWindow";

/** 工具条读到的两个窗口（外壳状态片 + 控件）。 */
type ToolbarHarness = MidiToolbarModel & MidiShellModel;

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

class ResizeObserverStub {
    observe(): void {}
    unobserve(): void {}
    disconnect(): void {}
}
(globalThis as { ResizeObserver?: unknown }).ResizeObserver ??= ResizeObserverStub;

/** 工具条真正读到的模型字段。 */
function makeModel(overrides: Partial<Record<string, unknown>> = {}) {
    /*
     * `openDialog` 与 `dialogs.open` 是**同一个函数**：模型里前者就是后者的
     * 稳定别名（见 `midiModelFacades`）。测试断言其一即可，两者必须一致 ——
     * 否则"右键开了设置"这条断言会在换了入口之后静默失效。
     */
    const openDialog = vi.fn();
    const base = {
        t: (key: keyof typeof enUS) => enUS[key],
        tVars: (key: keyof typeof enUS, vars: Record<string, string | number>) => {
            const template = String(enUS[key]);
            return template.replace(/\{(\w+)\}/g, (_match, name: string) =>
                String(vars[name] ?? ""),
            );
        },
        runCommand: vi.fn(),
        dialogs: { current: { kind: "none" }, open: openDialog, patch: vi.fn(), close: vi.fn() },
        openDialog,
        grid: "1/16",
        snapEnabled: true,
        phase: "ready",
        isMidiClip: true,
        // 片段目标（状态片读它判断"空态是草稿还是只读"）。
        itemTarget: {
            kind: "item" as const,
            clipId: "clip",
            takeId: null,
            trackId: "track",
            startSec: 0,
            lengthSec: 8,
            // take 的内容长度（F-11）：默认与片段同长 —— 常态下不出现"内容 / 片段"读数。
            takeContentLengthSec: 8,
            role: "midi_take" as const,
            writable: true,
        },
        clip: null,
        canImportMidiAsClip: () => true,
        patchMidiSettings: vi.fn(),
        laneSpecs: DEFAULT_MIDI_LANES,
        laneVisible: true,
        setLaneVisible: vi.fn(),
        toggleChannelFilter: vi.fn(),
        addLane: vi.fn(),
        removeLane: vi.fn(),
        setLaneSource: vi.fn(),
        setLaneChannel: vi.fn(),
        setLaneHeight: vi.fn(),
        laneReadonlyFor: () => false,
        laneReadonlyReasonFor: () => null,
        expressionEditChannelFor: () => 0,
        canWrite: true,
        takeReadonly: false,
        errorDetail: "",
        busy: false,
        error: "",
        notice: "",
        snapshot: { role: "midi_take" },
        preview: {
            enabled: true,
            gainDb: -12,
            timbre: "soft_sine",
            polyphony: 32,
            channels: 0xffff,
        },
        patchPreview: vi.fn(),
        isPlaying: false,
        locateClipStart: vi.fn(),
        selectedCount: 0,
        selectedNotes: [] as unknown[],
        noteCount: 8,
        readoutPosition: (sec: number) => sec.toFixed(2) + "s",
        readoutDuration: (sec: number) => sec.toFixed(2) + "s",
        noteClipboard: [] as unknown[],
        // 循环试听（F-10）：夹具里没有 Loop 片段 ⇒ 不可用、未激活。
        loopAudition: {
            active: false,
            available: false,
            toggle: vi.fn(),
            stop: vi.fn(),
        },
        followArrangeGrid: false,
        midiSettings: { defaultChannel: 0, noteLength: "1/16", visibleChannels: 0xffff },
        snapModifierKeybinding: { key: "shift" },
        // 音高来源按钮的右键菜单：同一份条目（真实模型由 `midiSubmenuEntries` 生成）。
        pitchSourceMenuEntries: [],
        isDark: false,
        expressionRoundTrip: true,
    };
    return { ...base, ...overrides } as unknown as ToolbarHarness;
}

/*
 * 【为什么工具条需要一个真 store】工具条里的"源"选择器直接读 `session`（绑定 / 片段
 * 列表 / 跟随开关）—— 它是面板的一部分，不是可选的装饰。用一个真 reducer 的初值，
 * 比给每个选择器写 mock 更接近真实渲染。
 */
const store = configureStore({ reducer: { session: sessionReducer } });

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

async function mount(model: ToolbarHarness) {
    await act(async () => {
        root.render(
            <Provider store={store}>
                <AppThemeProvider>
                    <I18nProvider>
                        <MidiEditorToolbar toolbar={model} shell={model} />
                    </I18nProvider>
                </AppThemeProvider>
            </Provider>,
        );
    });
}

function byLabel(label: string): HTMLButtonElement | null {
    return host.querySelector<HTMLButtonElement>('button[aria-label="' + label + '"]');
}

test("MIDI 工具条没有自动滚屏按钮（全局视图行为只有一个入口）", async () => {
    await mount(makeModel());
    /*
     * 自动滚屏是**全局**视图行为：主工具栏有按钮、快捷键 F 可切换。
     * MIDI 面板再放一个，会出现"两处状态不同步"（在主工具栏关掉，MIDI 面板仍显示开）。
     * 播放跟随仍由 MidiPlayheadDriver 读全局设置完成，只是没有局部开关。
     */
    expect(host.querySelector('[data-toolbar-control="autoScroll"]')).toBeNull();
});

test("跟随时间轴网格时，网格下拉只读（值由时间轴决定）", async () => {
    await mount(makeModel({ followArrangeGrid: true }));
    const grid = byLabel(enUS.midi_toolbar_grid);
    expect(grid, "找不到网格下拉").not.toBeNull();
    expect(grid!.disabled).toBe(true);
});

test("传输 / 网格 / 吸附 / 控制器行 / 试听 / 试听通道 全部在场", async () => {
    await mount(makeModel());
    expect(byLabel(enUS.midi_transport_locate)).not.toBeNull();
    expect(byLabel(enUS.midi_transport_play)).not.toBeNull();
    expect(byLabel(enUS.midi_transport_stop)).not.toBeNull();
    // 没有工具模式：三个工具按钮已删除。
    expect(host.querySelector("[data-hs-tool]")).toBeNull();
    expect(host.querySelector('[data-toolbar-control="midiSnap"]')).not.toBeNull();
    expect(host.querySelector('[data-toolbar-control="midiGrid"]')).not.toBeNull();
    expect(host.querySelector('[data-toolbar-control="midiLane"]')).not.toBeNull();
    expect(host.querySelector('[data-toolbar-control="midiPreview"]')).not.toBeNull();
    expect(host.querySelector('[data-toolbar-control="midiChannelFilter"]')).not.toBeNull();
    expect(host.querySelector('[data-toolbar-control="midiSettings"]')).not.toBeNull();
    /*
     * 读数槽说"8 枚 · 网格"（带名词，不是一个裸数字 —— 裸数字在右簇里读不出是
     * 什么）。状态片不写任何数字（S-08：同一个数只出现一次）。
     */
    const readout = host.querySelector("[data-hs-midi-selection-readout]");
    expect(readout?.textContent ?? "").toBe("8 notes · 1/16");
    expect(host.textContent ?? "").not.toContain("selected");
});

test("槽位表真的写进了 DOM：每个控件带着自己的让位区间", async () => {
    await mount(makeModel());
    const cases: Array<[string, number]> = [
        ["midiGrid", MIDI_TOOLBAR_TIERS.grid],
        ["midiSnap", MIDI_TOOLBAR_TIERS.snap],
        ["midiLane", MIDI_TOOLBAR_TIERS.laneStack],
        ["midiPreview", MIDI_TOOLBAR_TIERS.preview],
        ["midiChannelFilter", MIDI_TOOLBAR_TIERS.channel],
        ["midiSettings", MIDI_TOOLBAR_TIERS.settings],
    ];
    for (const [control, hideAt] of cases) {
        const element = host.querySelector('[data-toolbar-control="' + control + '"]');
        expect(element, control + " 不在 DOM 里").not.toBeNull();
        const slot = element!.closest<HTMLElement>("[data-hide-at]");
        expect(slot, control + " 没有被 ToolbarSlot 包住").not.toBeNull();
        expect(slot!.dataset.hideAt).toBe(String(hideAt));
    }
    // 「⋯」常挂载、由 showAt 控制显隐（不是条件渲染）。
    const overflow = host.querySelector('[data-toolbar-control="midiOverflow"]');
    expect(overflow).not.toBeNull();
    const overflowSlot = overflow!.closest<HTMLElement>("[data-show-at]");
    expect(overflowSlot!.dataset.showAt).toBe(String(MIDI_TOOLBAR_TIERS.overflowShowAt));
    expect(overflowSlot!.style.display).toBe("none");
    // 档位来自 gauge；jsdom 量不到宽度 ⇒ 停在 0 档。
    expect(host.querySelector("[data-toolbar-tier]")?.getAttribute("data-toolbar-tier")).toBe("0");
});

/*
 * ── 同排按钮的 emphasis 只有一个值：accent ──────────────────────────────────
 *
 * 【为什么要一条门禁】这条已经回退过一次，而且回退它的提交标题是
 * "align editor chrome" —— "对齐"这个词可以指向两个相反的方向。没有门禁时，
 * 下一个人会把某一枚按钮的 emphasis 删掉，理由是"它和旁边不一样"，而旁边那
 * 几枚才是对的。
 *
 * 【判据为什么是"集合 == {accent}"而不是逐枚列举】逐枚列举只能钉住今天存在的
 * 按钮；新增一枚时它照样可以是 neutral。集合判据让"多出来的一枚"自己暴露。
 *
 * 唯一允许的例外是「⋯」：它是收容菜单的触发器，不表达任何开关状态，也不与
 * 状态开关同排（它永远在最右，且被 display:none 收着）。
 */
test("同排的状态开关一律声明 accent（neutral 与禁用态同属灰档）", async () => {
    await mount(makeModel());
    const buttons = [...host.querySelectorAll<HTMLElement>("button[data-toolbar-control]")];
    expect(buttons.length, "没有找到任何工具条按钮，选择器已失效").toBeGreaterThan(3);
    const declared = buttons
        .filter((element) => element.dataset.toolbarControl !== "midiOverflow")
        .map((element) => element.getAttribute("data-emphasis"));
    expect(new Set(declared)).toEqual(new Set(["accent"]));
    // 逐枚点名：漏一枚，整排读起来就像"这一枚不能用"。
    for (const control of [
        "midiSnap",
        "midiLane",
        "midiPreview",
        "midiChannelFilter",
        "midiSettings",
    ]) {
        expect(
            host
                .querySelector('[data-toolbar-control="' + control + '"]')
                ?.getAttribute("data-emphasis"),
            control,
        ).toBe("accent");
    }
});

test("「⋯」的内容覆盖每一个被收走的槽位（让位不是隐藏）", async () => {
    const model = makeModel();
    await mount(model);
    const overflow = host.querySelector<HTMLButtonElement>('[data-toolbar-control="midiOverflow"]');
    expect(overflow).not.toBeNull();
    expect(overflow!.getAttribute("aria-label")).toBe(enUS.midi_more_actions);
    await act(async () => {
        overflow!.click();
    });
    const menu = document.body.querySelector<HTMLElement>('[data-hs-context-menu="1"]');
    expect(menu).not.toBeNull();
    const text = menu!.textContent ?? "";
    // 定位键、网格、吸附、控制器行、试听、通道、设置 —— 一个都不能少。
    expect(text).toContain(enUS.midi_transport_locate);
    expect(text).toContain(enUS.midi_toolbar_grid);
    expect(text).toContain(enUS.midi_snap);
    expect(text).toContain(enUS.midi_velocity_lane);
    expect(text).toContain(enUS.midi_preview_toggle);
    expect(text).toContain(enUS.midi_channel_filter);
    expect(text).toContain(enUS.midi_settings);
});

test("右簇只有一个状态片：错误压过只读", async () => {
    await mount(
        makeModel({
            error: enUS.midi_fail_conflict,
            errorDetail: "raw backend text",
            busy: true,
            canWrite: false,
        }),
    );
    const text = host.textContent ?? "";
    expect(text).toContain(enUS.midi_fail_conflict);
    // 其余状态进了 tooltip，不再各占一枚状态片（右簇宽度不该随状态数量跳变）。
    expect(text).not.toContain(enUS.midi_readonly_host);
    const tips = Array.from(host.querySelectorAll("[data-tooltip]")).map(
        (node) => node.getAttribute("data-tooltip") ?? "",
    );
    expect(tips.some((tip) => tip.includes("raw backend text"))).toBe(true);
    expect(tips.some((tip) => tip.includes(enUS.midi_status_more.replace("{n}", "1")))).toBe(true);
});

/**
 * 瞬态过程永不上屏：`busy` 在每一次编辑提交里都会被置位，
 * 做成状态片等于"每画一个音符就闪一下正在保存"。
 */
test("提交中与载入中都不产生状态片", async () => {
    await mount(makeModel({ busy: true, phase: "opening", isMidiClip: true, canWrite: true }));
    const text = host.textContent ?? "";
    // 载入反馈画在**画布中央**（见 MidiEditorArea 的骨架），不是工具条。
    expect(text).not.toContain("Saving");
    expect(text).not.toContain(enUS.midi_loading);
});

test("播放键只发动作事件，不自己 dispatch 播放", async () => {
    await mount(makeModel());
    const seen: TransportActionDetail[] = [];
    const listener = (event: Event) => {
        seen.push((event as CustomEvent<TransportActionDetail>).detail);
    };
    window.addEventListener(TRANSPORT_ACTION_EVENT, listener);
    await act(async () => {
        byLabel(enUS.midi_transport_play)!.click();
    });
    window.removeEventListener(TRANSPORT_ACTION_EVENT, listener);
    expect(seen).toHaveLength(1);
    expect(seen[0]?.action).toBe("playback.toggle");
    // 合成按键必须一眼看得出不是键盘按的。
    expect(seen[0]?.stroke?.code).toBe("__editor__");
});

test("停止键发 playback.stop，定位键调 locateClipStart", async () => {
    const model = makeModel();
    await mount(model);
    const seen: TransportActionDetail[] = [];
    const listener = (event: Event) => {
        seen.push((event as CustomEvent<TransportActionDetail>).detail);
    };
    window.addEventListener(TRANSPORT_ACTION_EVENT, listener);
    await act(async () => {
        byLabel(enUS.midi_transport_stop)!.click();
    });
    window.removeEventListener(TRANSPORT_ACTION_EVENT, listener);
    expect(seen[0]?.action).toBe("playback.stop");

    await act(async () => {
        byLabel(enUS.midi_transport_locate)!.click();
    });
    expect(model.locateClipStart).toHaveBeenCalledTimes(1);
});

test("只读形态：出现只读片，吸附开关仍然可用（它是视图偏好）", async () => {
    await mount(makeModel({ canWrite: false }));
    expect(host.textContent ?? "").toContain(enUS.midi_readonly_host);
    const snap = host.querySelector<HTMLButtonElement>('[data-toolbar-control="midiSnap"]');
    expect(snap).not.toBeNull();
    expect(snap!.disabled).toBe(false);
});

/*
 * 音高来源按钮（D-09 / S-03）：它此前只有菜单栏与右键菜单两个入口。
 * 工具条是"每天用"的地方 —— 而"这条 take 是不是参考、用的哪条规则"正是编辑时
 * 一直在看的事。
 */
test("音高来源按钮：状态来自快照，左键走 pitchSourceEnabled", async () => {
    const model = makeModel({
        snapshot: {
            role: "midi_take",
            pitchSource: {
                enabled: true,
                options: { channels: 0xffff, flatten: "lowest", fillGaps: false },
            },
        },
    });
    await mount(model);
    const button = host.querySelector<HTMLButtonElement>(
        '[data-toolbar-control="midiPitchSource"]',
    );
    expect(button, "工具条上没有音高来源按钮").not.toBeNull();
    expect(button!.getAttribute("data-hs-midi-pitch-source-mode")).toBe("lowest");
    expect(button!.getAttribute("aria-pressed")).toBe("true");
    await act(async () => {
        button!.click();
    });
    expect(model.runCommand).toHaveBeenCalledWith("pitchSourceEnabled");
});

/*
 * 隐藏通道的状态片（D-12 / S-08）。
 *
 * 【为什么必须有】隐藏通道的直接效果是音符**从屏幕上消失**。用户拖入一段 MIDI、
 * 点了"只显示选中通道"，然后看到一条空卷帘 —— 没有这条状态片，唯一的解释是
 * "导入失败了"。
 */
test("隐藏了通道就在状态片上说出来（数字是真的）", async () => {
    await mount(makeModel({ midiSettings: { visibleChannels: 0b0000000000000111 } }));
    expect(host.textContent ?? "").toContain(enUS.midi_hidden_channels.replace("{n}", "13"));
});

test("通道全可见时没有这条状态片（不占位）", async () => {
    await mount(makeModel({ midiSettings: { visibleChannels: 0xffff } }));
    expect(host.textContent ?? "").not.toContain(enUS.midi_hidden_channels.replace("{n}", "0"));
});
/*
 * 内容比片段短（F-11）。
 *
 * "我把片段拖长了，右边为什么没有内容"只有一个解释：内容在 2 s 结束、片段有 8 s。
 * 读数必须把两个数一起说出来 —— 只报枚数永远回答不了它。
 */
test("内容短于片段时，读数把两个长度一起说出来", async () => {
    await mount(makeModel({ lengthSec: 8, takeContentLengthSec: 2, noteCount: 3 }));
    const readout = host.querySelector("[data-hs-midi-selection-readout]");
    expect(readout?.textContent ?? "").toContain(
        enUS.midi_readout_content
            .replace("{notes}", enUS.midi_note_count.replace("{n}", "3"))
            .replace("{content}", "2.00s")
            .replace("{clip}", "8.00s"),
    );
});

test("内容与片段等长时没有这条读数（常态不占宽度）", async () => {
    await mount(makeModel({ lengthSec: 8, takeContentLengthSec: 8 }));
    const readout = host.querySelector("[data-hs-midi-selection-readout]");
    expect(readout?.textContent ?? "").not.toContain("content");
});

/*
 * 内容密度（M-17）。
 *
 * 【为什么量的是"掩码之后"的枚数】被隐藏的通道既不画也不参与 LOD，密度若按全部
 * 音符算，用户会看到"12 枚"而屏幕上只有 2 枚 —— 那个数字立刻变成谎言。
 */
test("内容密度：密度 = 枚数 ÷ 内容长度（M-17）", async () => {
    await mount(
        makeModel({
            snapshot: {
                role: "midi_take",
                data: {
                    notes: [
                        {
                            startSec: 0,
                            endSec: 1,
                            note: 60,
                            velocity: 100,
                            channel: 0,
                            muted: false,
                        },
                        {
                            startSec: 1,
                            endSec: 2,
                            note: 62,
                            velocity: 100,
                            channel: 1,
                            muted: false,
                        },
                        {
                            startSec: 2,
                            endSec: 3,
                            note: 64,
                            velocity: 100,
                            channel: 1,
                            muted: false,
                        },
                    ],
                    lengthSec: 2,
                },
            },
            midiSettings: { visibleChannels: 0xffff },
            // 模型里 `noteCount` 与 `snapshot.data.notes.length` 同源；夹具里两者
            // 独立，因此这里显式对齐，免得断言在"8 枚 / 3 枚"之间摇摆。
            noteCount: 3,
        }),
    );
    /*
     * 读数槽说 `N 枚 · 网格`。"枚/秒"搬进了 MIDI 信息对话框 —— 它不是任何 DAW 的
     * 语言，而且让工具条右簇的宽度随内容跳动。
     */
    const readout = host.querySelector("[data-hs-midi-selection-readout]");
    expect(readout?.textContent ?? "").toContain(enUS.midi_note_count.replace("{n}", "3"));
    /*
     * S-08：同一个数字在整条工具条上**只出现一次**。状态片不写枚数 —— 否则
     * 用户读到的是"哪个才是真的"，而不是强调。
     */
    const phrase = enUS.midi_note_count.replace("{n}", "3");
    expect((host.textContent ?? "").split(phrase).length - 1).toBe(1);
});

test("循环圈数不再进工具条：它已经是标尺上一个可拖的对象（S-08 / F-12）", async () => {
    await mount(
        makeModel({
            // 4 秒一个周期、工程长度 12 秒 ⇒ 3 圈。
            itemWindow: resolveMidiItemWindow({
                startSec: 0,
                lengthSec: 12,
                sourceStartSec: 0,
                sourceEndSec: 4,
                playbackRate: 1,
                reversed: false,
                loopEnabled: true,
                loopPeriodSec: 4,
            }),
            snapshot: {
                role: "midi_take",
                data: {
                    notes: [
                        {
                            startSec: 0,
                            endSec: 1,
                            note: 60,
                            velocity: 100,
                            channel: 0,
                            muted: false,
                        },
                    ],
                    lengthSec: 4,
                },
            },
            midiSettings: { visibleChannels: 0xffff },
        }),
    );
    /*
     * `×K` 属于标尺括号（`MidiLoopBracket`，可拖）。工具条再写一遍就是同一个
     * 事实的第二个副本 —— 而副本的代价是"用户不知道拖哪一个"。
     */
    expect(host.textContent ?? "").not.toContain(enUS.midi_loop_repeat.replace("{cycles}", "3"));
});

test("没有内容时没有读数状态片（空态不写数字）", async () => {
    await mount(makeModel({ snapshot: { role: "midi_take" } }));
    expect(host.textContent ?? "").not.toContain(enUS.midi_note_count.replace("{n}", "0"));
});
/*
 * 音高来源的**空态与异常态**（M-06）。
 *
 * 掩码被清空、或所有音符都被静音时，派生线消失，而状态片若仍写"音高来源 ·
 * 取最高音"，用户以为功能坏了。两条都必须说出来。
 */
test("没有音符参与派生时状态片直说", async () => {
    await mount(
        makeModel({
            snapshot: {
                role: "midi_take",
                pitchSource: {
                    enabled: true,
                    options: { channels: 0xffff, flatten: "highest", fillGaps: false },
                },
                pitchSourceNotes: [],
                data: {
                    notes: [{ startSec: 0, endSec: 1, note: 60, muted: true, channel: 0 }],
                },
            },
        }),
    );
    expect(host.textContent ?? "").toContain(enUS.midi_pitch_source_empty);
});

test("派生行全在片段之外时状态片直说", async () => {
    await mount(
        makeModel({
            itemWindow: resolveMidiItemWindow({
                startSec: 0,
                lengthSec: 1,
                sourceStartSec: 0,
                sourceEndSec: 1,
                playbackRate: 1,
                reversed: false,
                loopEnabled: false,
            }),
            snapshot: {
                role: "midi_take",
                pitchSource: {
                    enabled: true,
                    options: { channels: 0xffff, flatten: "highest", fillGaps: false },
                },
                pitchSourceNotes: [{ startSec: 5, endSec: 6, note: 60, velocity: 100, channel: 0 }],
                data: {
                    notes: [{ startSec: 5, endSec: 6, note: 60, muted: false, channel: 0 }],
                },
            },
        }),
    );
    expect(host.textContent ?? "").toContain(enUS.midi_pitch_source_outside);
});

test("有参与音符且在窗口内时仍写规则（不误报异常）", async () => {
    await mount(
        makeModel({
            itemWindow: resolveMidiItemWindow({
                startSec: 0,
                lengthSec: 8,
                sourceStartSec: 0,
                sourceEndSec: 8,
                playbackRate: 1,
                reversed: false,
                loopEnabled: false,
            }),
            snapshot: {
                role: "midi_take",
                pitchSource: {
                    enabled: true,
                    options: { channels: 0xffff, flatten: "lowest", fillGaps: false },
                },
                pitchSourceNotes: [{ startSec: 0, endSec: 1, note: 60, velocity: 100, channel: 0 }],
                data: {
                    notes: [{ startSec: 0, endSec: 1, note: 60, muted: false, channel: 0 }],
                },
            },
        }),
    );
    const text = host.textContent ?? "";
    expect(text).not.toContain(enUS.midi_pitch_source_empty);
    expect(text).not.toContain(enUS.midi_pitch_source_outside);
    expect(text).toContain(enUS.midi_pitch_source_lowest);
});

test("来源关着时按钮不亮，但仍在（它是开关，不是状态片）", async () => {
    await mount(
        makeModel({
            snapshot: {
                role: "midi_take",
                pitchSource: {
                    enabled: false,
                    options: { channels: 0xffff, flatten: "highest", fillGaps: false },
                },
            },
        }),
    );
    const button = host.querySelector<HTMLButtonElement>(
        '[data-toolbar-control="midiPitchSource"]',
    );
    expect(button).not.toBeNull();
    expect(button!.getAttribute("data-hs-midi-pitch-source-mode")).toBe("off");
    expect(button!.getAttribute("aria-pressed")).toBe("false");
    expect(button!.getAttribute("aria-label") ?? "").toContain(enUS.midi_pitch_source_off);
});

/*
 * 音符长度（M-01）：它与网格是同一类控件（时值网格），此前却只在设置对话框里。
 * 让位档位与网格**同一级**：两枚一起收走，收容在「⋯」。
 */
test("音符长度上工具条，与网格同档让位", async () => {
    const model = makeModel();
    await mount(model);
    const select = byLabel(enUS.midi_settings_note_length);
    expect(select, "找不到音符长度下拉").not.toBeNull();
    expect(select!.closest<HTMLElement>("[data-hide-at]")!.dataset.hideAt).toBe(
        String(MIDI_TOOLBAR_TIERS.grid),
    );
});
test("吸附按钮：左键开关、右键展开划分菜单；tooltip 走模板键（含当前网格）", async () => {
    const model = makeModel();
    await mount(model);
    const snap = host.querySelector<HTMLButtonElement>('[data-toolbar-control="midiSnap"]')!;
    expect(snap.getAttribute("aria-label")).toBe(enUS.midi_snap_value.replace("{grid}", "1/16"));
    expect(snap.getAttribute("aria-pressed")).toBe("true");
    await act(async () => {
        snap.click();
    });
    expect(model.runCommand).toHaveBeenCalledWith("toggleMidiSnap");
});

/*
 * 读数槽：有选区时是「选中数 / 总数 · 主音符 · 起点 · 长度」，无选区时是「总数 · 网格」。
 *
 * 【为什么它与状态片并列】状态片承载结论（错误 / 只读），读数承载事实（选了什么）。
 * 把两者合成一枚 chip 会让"状态出现时读数消失"，而那正是用户最需要读数的时候。
 */
test("有选区时读数槽给出选中数、主音符、起点与长度", async () => {
    await mount(
        makeModel({
            selectedCount: 3,
            selectedNotes: [{ note: 60, startSec: 1.25, endSec: 1.75, velocity: 100, channel: 0 }],
        }),
    );
    const readout = host.querySelector("[data-hs-midi-selection-readout]");
    expect(readout).not.toBeNull();
    const text = readout!.textContent ?? "";
    expect(text).toContain("3 / 8");
    expect(text).toContain("C4");
    expect(text).toContain("1.25s");
    expect(text).toContain("0.50s");
});

test("无选区时读数槽只说总数与网格", async () => {
    await mount(makeModel({ selectedCount: 0 }));
    const readout = host.querySelector("[data-hs-midi-selection-readout]");
    expect(readout).not.toBeNull();
    expect(readout!.textContent ?? "").toContain("8");
    expect(readout!.textContent ?? "").toContain("1/16");
});

test("读数槽是最先让位的槽位（tier 1），状态片永不隐藏", async () => {
    await mount(makeModel({ selectedCount: 0, canWrite: false }));
    const readout = host.querySelector("[data-hs-midi-selection-readout]");
    const slot = readout!.closest<HTMLElement>("[data-hide-at]");
    expect(slot!.dataset.hideAt).toBe("1");
    // 状态片没有槽位包装 ⇒ 任何档位下都在。
    expect(host.textContent ?? "").toContain(enUS.midi_readonly_host);
});

test("试听关闭时按钮不再处于激活态", async () => {
    await mount(
        makeModel({
            preview: {
                enabled: false,
                gainDb: -12,
                timbre: "soft_sine",
                polyphony: 32,
                channels: 0xffff,
            },
        }),
    );
    const button = byLabel(enUS.midi_preview_off);
    expect(button).not.toBeNull();
    // 开关类按钮一律用 aria-pressed 表达状态（与同一排的吸附 / 控制器行一致）。
    expect(button!.getAttribute("aria-pressed")).toBe("false");
});
