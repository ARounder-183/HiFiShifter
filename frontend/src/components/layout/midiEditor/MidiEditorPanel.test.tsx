// @vitest-environment jsdom
/**
 * MIDI 面板**装配层**的契约。
 *
 * 【这一轮的核心变化】面板不再有“三态空态页”。没有绑定 MIDI 片段时它仍然渲染
 * 完整的外壳（工具条 + 卷帘 + 琴键 + 标尺），只是内容为空：
 *
 * | 绑定 | 外壳 | 状态片 |
 * |---|---|---|
 * | 无片段 | 完整 | “未选择 MIDI 片段”chip（**不是**居中海报） |
 * | 音频片段 | 完整 | “所选片段不是 MIDI”chip |
 * | 宿主不支持 MIDI item | 完整 | 新建按钮禁用，原因进 tooltip |
 *
 * 另外钉住焦点面的声明：根节点上的 `data-hs-surface="midiEditor"` 曾经是一个
 * **系统不认识**的值（不在 `EditSurfaceId` 里），于是面板里按 Ctrl+C 复制的是片段。
 *
 * 卷帘区域由 `MidiEditorArea` 覆盖（它依赖完整视口），这里 mock 掉，只验证装配。
 */
import { act, type ReactNode } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { enUS } from "../../../i18n/en-US";
import { I18nProvider } from "../../../i18n/I18nProvider";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";
import { DEFAULT_MIDI_LANES } from "../../../features/midiEditor/lanes";
import { resolveDraftConsumption } from "../../../features/timeline/clipConsumption";
import { MidiEditorPanel } from "./MidiEditorPanel";
import type {
    MidiLanesModel,
    MidiRollModel,
    MidiShellModel,
    MidiToolbarModel,
} from "./midiModelTypes";
import type { MidiEditorModel } from "./useMidiEditorModel";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

class ResizeObserverStub {
    observe(): void {}
    unobserve(): void {}
    disconnect(): void {}
}
(globalThis as { ResizeObserver?: unknown }).ResizeObserver ??= ResizeObserverStub;

/** 面板从 store 里读的那几个字段（`NewMidiClipDialog` 也会读三个）。 */
const store = vi.hoisted(() => ({
    session: {
        clips: [] as Array<{ id: string; activeTakeId?: string; name: string }>,
        selectedClipId: "" as string,
        tracks: [] as Array<{ id: string; name: string }>,
        selectedTrackId: null as string | null,
        playheadSec: 0,
        midiEditor: { followSelection: false },
        timelineSnap: { showMidiNotesInParamEditor: false },
        midiEditorBinding: null as { clipId: string; takeId: string | null } | null,
    },
}));

/**
 * 面板真正读到的模型字段。
 *
 * 【为什么先造"扁平"再包一层门面】面板是组合根，它读的字段横跨全部六个窗口；
 * 测试关心的是"面板拿到这些值之后做什么"，不是门面的切分本身 —— 因此同一份假数据
 * 同时充当六个窗口，切分由 `midiModelTypes` 的类型与源码门禁保证。
 */
/** 一份假数据同时充当六个窗口（见上方注释）。 */
type FacadeHarness = MidiShellModel & MidiToolbarModel & MidiRollModel & MidiLanesModel;

function makeModel(overrides: Partial<Record<string, unknown>> = {}): MidiEditorModel {
    const noop = () => undefined;
    const flat = {
        clip: null,
        /**
         * 片段目标（I14 的唯一真值）。
         *
         * 【为什么这里必须有一条】面板把它的长度交给信息对话框；没有它，装配层
         * 一读 `itemTarget.kind` 就崩 —— 这正是"新增一个字段"最容易被漏掉的地方。
         */
        itemTarget: {
            kind: "draft" as const,
            trackId: null,
            role: "midi_take" as const,
            writable: true,
            // 末端可改判据读消费描述（倒放 / Loop）；草稿是 0..8 的正放。
            consumption: resolveDraftConsumption(8),
        },
        isMidiTarget: false,
        takeId: "",
        snapshot: null,
        notes: [],
        selection: new Set<string>(),
        selectedNotes: [],
        // 音高来源的三件事（I20）：面板逐字段发布给菜单。
        selectionChannels: [] as number[],
        readSelected: () => new Set<number>(),
        displayNotes: [],
        noteCount: 0,
        canvasLengthSec: 8,
        takeLengthSec: 8,
        readoutPosition: (sec: number) => sec.toFixed(2) + "s",
        readoutDuration: (sec: number) => sec.toFixed(2) + "s",
        readoutTakeLength: (sec: number) => sec.toFixed(2) + " s",
        primaryTimeUnit: "seconds" as const,
        selectedCount: 0,
        noteClipboard: [] as unknown[],

        grid: "1/16",
        snapEnabled: true,
        midiSettings: {
            showGhosts: false,
            swingEnabled: false,
            swingPercent: 0,
            noteLength: "1/16",
            visibleChannels: 0xffff,
        },
        patchMidiSettings: noop,
        snapModifierKeybinding: { key: "shift" },
        pitchSourceMenuEntries: [],
        phase: "idle",
        loading: false,
        pending: null,
        busy: false,
        error: "",
        notice: "",
        preview: { enabled: true, channels: 0xffff },
        patchPreview: noop,
        isPlaying: false,
        locateClipStart: noop,
        laneSpecs: DEFAULT_MIDI_LANES,
        laneVisible: true,
        setLaneVisible: noop,
        addLane: noop,
        removeLane: noop,
        setLaneSource: noop,
        setLaneChannel: noop,
        setLaneHeight: noop,
        laneReadonlyFor: () => false,
        laneReadonlyReasonFor: () => null,
        expressionEditChannelFor: () => 0,
        expressionRoundTrip: "full",
        expressionEvents: [],
        readout: {
            enabled: false,
            pointerRef: { current: null },
            showPointer: noop,
            hidePointer: noop,
            axis: null,
            showAxis: noop,
            hideAxis: noop,
        },
        canWrite: true,
        takeReadonly: false,
        isActive: false,
        playheadInClip: false,
        errorDetail: "",
        showError: noop,
        canImportMidiAsClip: () => true,
        runCommand: noop,
        menu: null,
        setMenu: noop,
        menuEntries: [],
        dialogs: { current: { kind: "none" }, open: noop, patch: noop, close: noop },
        /*
         * 参考横幅与三支新对话框读的字段（它们取代了检查器的四个状态）。
         *
         * 【为什么每个都必须显式给】面板是组合根：少一个字段，整棵树在第一次渲染
         * 就崩在 `undefined.length` 上 —— 而那正是"新增一个字段"最容易漏掉的地方。
         */
        pitchSourceNotes: [],
        releaseVelocityRoundTrip: true,
        commitTakeLength: async () => true,
        setPitchSourceOptions: noop,
        t: (key: keyof typeof enUS) => String(enUS[key] ?? key),
        tVars: (key: keyof typeof enUS) => String(enUS[key] ?? key),
        ...overrides,
    } as unknown as FacadeHarness;
    return {
        shell: flat,
        toolbar: flat,
        roll: flat,
        lanes: flat,
        dialogs: flat.dialogs,
        readout: flat.readout,
    };
}

const model = vi.hoisted(() => ({
    value: null as unknown as MidiEditorModel,
}));

/** 面板派发出去的动作（用来钉住"发布给菜单的状态"）。 */
const dispatched = vi.hoisted(() => [] as Array<{ type: string; payload?: unknown }>);

vi.mock("../../../app/hooks", () => ({
    /*
     * 【为什么要有 keybindings】工具条的内容长度是一个 AppNumberField，而数字字段
     * 读"精细调整"修饰键（useFineAdjustModifier → selectKeybinding）。少了这一片，
     * 面板整棵树会在第一次渲染时崩在 overrides 上。
     */
    useAppSelector: (selector: (state: unknown) => unknown) =>
        selector({ session: store.session, keybindings: { overrides: {} } }),
    useAppDispatch: () => (action: { type: string; payload?: unknown }) => {
        dispatched.push(action);
        return action;
    },
}));

vi.mock("./useMidiEditorModel", () => ({
    useMidiEditorModel: () => model.value,
    setActiveMidiEditorRoot: () => undefined,
}));

vi.mock("./MidiEditorArea", () => ({
    MidiEditorArea: () => <div data-testid="midi-area" />,
}));

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
    localStorage.setItem("hifishifter.locale", "en-US");
    dispatched.length = 0;
    store.session.clips = [];
    store.session.selectedClipId = "";
    store.session.midiEditorBinding = null;
    model.value = makeModel();
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
});

async function mount(children: ReactNode = <MidiEditorPanel />) {
    await act(async () => {
        root.render(
            <AppThemeProvider>
                <I18nProvider>{children}</I18nProvider>
            </AppThemeProvider>,
        );
    });
}

function surfaceRoot(): HTMLElement | null {
    return host.querySelector<HTMLElement>('[data-hs-surface="midiEditor"]');
}

function createButton(): HTMLButtonElement | null {
    return host.querySelector<HTMLButtonElement>('[data-toolbar-control="midiNewClip"]');
}

test("根节点声明了系统认识的焦点面", async () => {
    await mount();
    expect(surfaceRoot()).not.toBeNull();
});

test("没有 MIDI 内容时仍然渲染完整外壳，不写居中说明", async () => {
    await mount();
    // 外壳在：工具条（传输）与卷帘都在。
    expect(host.querySelector('[data-toolbar-control="midiSnap"]')).not.toBeNull();
    expect(host.querySelector('[data-testid="midi-area"]')).not.toBeNull();
    /*
     * 【面板里没有状态片】"这里是草稿"不再是常驻文案：空编辑器可以直接编辑，
     * 画一笔就有一个片段。状态属于应用底部状态栏（见 `utils/appNoticeBus`）。
     */
    expect(host.querySelector("[data-hs-midi-status-line]")).toBeNull();
    // 行动入口在工具条上。
    expect(createButton()).not.toBeNull();
    expect(createButton()!.disabled).toBe(false);
});

test("宿主不提供 MIDI item 时：新建按钮禁用，原因进 tooltip", async () => {
    model.value = makeModel({ canImportMidiAsClip: () => false });
    await mount();
    const create = createButton();
    expect(create).not.toBeNull();
    expect(create!.disabled).toBe(true);
    expect(create!.getAttribute("aria-label") ?? create!.title ?? "").toContain(
        enUS.midi_editor_requires_midi_item,
    );
});

test("音频片段：外壳仍在，且没有任何面板内说明", async () => {
    model.value = makeModel({
        clip: { id: "clip-a", name: "Vox", takes: [] } as never,
        isMidiTarget: false,
    });
    await mount();
    expect(host.querySelector('[data-testid="midi-area"]')).not.toBeNull();
    expect(host.querySelector("[data-hs-midi-status-line]")).toBeNull();
});

test("绑定失效（片段被删）时回到空外壳，不崩", async () => {
    store.session.midiEditorBinding = { clipId: "clip-gone", takeId: null };
    store.session.clips = [];
    await mount();
    expect(surfaceRoot()).not.toBeNull();
    // 绑定失效 ⇒ 回到草稿态（仍然可编辑），而不是一张"未选择"的只读海报。
    expect(host.querySelector('[data-testid="midi-area"]')).not.toBeNull();
    expect(host.querySelector("[data-hs-midi-status-line]")).toBeNull();
});

/*
 * ★ takes 还没 hydrate 时**不能**判绑定无效。
 *
 * `clip.takes ?? []` 把"没加载"和"加载了但没有这一条"当成同一件事：打开工程的
 * 瞬间 takes 还是 undefined，一次无关的重渲染就会把一个**有效**的绑定重置到
 * activeTakeId —— 用户重新打开面板，看到的是另一条 take。
 */
test("片段已存在但 takes 尚未加载：不清掉有效绑定", async () => {
    store.session.midiEditorBinding = { clipId: "clip-1", takeId: "take-7" };
    // 面板的绑定校验读的是**会话里的片段列表**（不是模型门面）。
    store.session.clips = [{ id: "clip-1", name: "Bass", activeTakeId: "take-1" }];
    model.value = makeModel({
        clip: { id: "clip-1", name: "Bass", activeTakeId: "take-1" } as never,
        isMidiTarget: true,
    });
    await mount();
    const rebound = dispatched.filter((action) => action.type === "session/setMidiEditorBinding");
    expect(rebound).toEqual([]);
});

test("takes 已经加载但没有绑定那条：回到 activeTakeId", async () => {
    store.session.midiEditorBinding = { clipId: "clip-1", takeId: "take-gone" };
    const clip = {
        id: "clip-1",
        name: "Bass",
        activeTakeId: "take-1",
        takes: [{ id: "take-1" }, { id: "take-2" }],
    };
    store.session.clips = [clip];
    model.value = makeModel({ clip: clip as never, isMidiTarget: true });
    await mount();
    const rebound = dispatched.filter((action) => action.type === "session/setMidiEditorBinding");
    expect(rebound).toHaveLength(1);
});

test("绑定来自会话：音频片段不会被静默跟随选中项", async () => {
    // 选中一条音频片段，但绑定为空 —— 面板必须停在"未选择"，而不是跟着选中项跳到音频。
    store.session.selectedClipId = "clip-audio";
    store.session.clips = [{ id: "clip-audio", name: "Vox" }];
    await mount();
    // 绑定仍为空 ⇒ 草稿态；关键是它**没有**跟着选中项跳到那条音频片段上。
    expect(host.textContent ?? "").not.toContain("Vox");
});
