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
import { setMidiEditorUi } from "../../../features/session/sessionSlice";
import { DEFAULT_MIDI_LANES } from "../../../features/midiEditor/lanes";
import { MidiEditorPanel } from "./MidiEditorPanel";
import type {
    MidiLanesModel,
    MidiRollModel,
    MidiShellModel,
    MidiToolbarModel,
} from "./midiModelFacades";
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
 * 同时充当六个窗口，切分由 `midiModelFacades` 的类型与源码门禁保证。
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
            lengthSec: 8,
            role: "midi_take" as const,
            writable: true,
            // 末端可改判据读窗口（倒放 / Loop）；草稿窗口是 0..8 的正放。
            itemWindow: {
                projectStartSec: 0,
                projectLengthSec: 8,
                sourceStartSec: 0,
                sourceEndSec: 8,
                sourceSpanSec: 8,
                playbackRate: 1,
                reversed: false,
                loopEnabled: false,
                loopPeriodSec: null,
            },
        },
        isMidiClip: false,
        takeId: "",
        snapshot: null,
        notes: [],
        selection: new Set<string>(),
        selectedNotes: [],
        // 音高来源的三件事（I20）：面板逐字段发布给菜单栏。
        selectionChannels: [] as number[],
        readSelected: () => new Set<number>(),
        displayNotes: [],
        noteCount: 0,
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
        inspectorOpen: false,
        setInspectorOpen: noop,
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

/** 面板派发出去的动作（用来钉住"发布给菜单栏的状态"）。 */
const dispatched = vi.hoisted(() => [] as Array<{ type: string; payload?: unknown }>);

vi.mock("../../../app/hooks", () => ({
    useAppSelector: (selector: (state: unknown) => unknown) => selector({ session: store.session }),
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
     * 状态片表达"这里是草稿"（不是"未选择"），但**没有**页面级标题 / hint。
     *
     * 【为什么文案变了】空编辑器现在可以直接编辑：画一笔就有一个片段。
     * 说"未选择"会让用户以为得先点一个按钮才能开始。
     */
    expect(host.textContent ?? "").toContain(enUS.midi_draft_item);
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

test("音频片段：状态片说明“不是 MIDI”，外壳仍在", async () => {
    model.value = makeModel({
        clip: { id: "clip-a", name: "Vox", takes: [] } as never,
        isMidiClip: false,
    });
    await mount();
    expect(host.textContent ?? "").toContain(enUS.midi_editor_not_midi);
    expect(host.querySelector('[data-testid="midi-area"]')).not.toBeNull();
});

test("绑定失效（片段被删）时回到空外壳，不崩", async () => {
    store.session.midiEditorBinding = { clipId: "clip-gone", takeId: null };
    store.session.clips = [];
    await mount();
    expect(surfaceRoot()).not.toBeNull();
    // 绑定失效 ⇒ 回到草稿态（仍然可编辑），而不是一张"未选择"的只读海报。
    expect(host.textContent ?? "").toContain(enUS.midi_draft_item);
});

test("发布给菜单栏的状态随绑定与选区变化 dispatch", async () => {
    model.value = makeModel({ isActive: true, canWrite: true, selectedCount: 3 });
    await mount();
    const published = dispatched.filter((action) => action.type === setMidiEditorUi.type);
    expect(published.length).toBeGreaterThan(0);
    /*
     * 发布的字段比"五个计数"多：菜单栏的勾选与禁用读的是**面板此刻的事实**
     * （角色 / 末端可改 / 共同值 / 混合 / 视图开关），见 F-04。
     */
    expect(published.at(-1)?.payload).toMatchObject({
        active: true,
        canWrite: true,
        selectionCount: 3,
        playheadInClip: false,
        clipboardCount: 0,
        itemResizable: true,
        pitchSource: false,
        pitchSourceOptions: null,
        selectionChannels: [],
        common: null,
        selectionMixed: { pitch: false, channel: false, velocity: false, muted: false },
        view: { ghostNotes: false, showMidiLayer: false },
        // 菜单栏的勾选态读的是**面板此刻的值**，不是常量（D-17）。
        // 夹具没有这两项 ⇒ 发布的是安全缺省值（false / 1/16），而不是 undefined。
        noteCount: 0,
        midiSnapEnabled: false,
        midiGrid: "1/16",
    });

    // 卸载时必须写回一份"没有 MIDI 面板"的状态：否则「编辑」菜单里会留下
    // 一段指向已销毁实例的命令。
    dispatched.length = 0;
    await act(async () => root.unmount());
    const reset = dispatched.filter((action) => action.type === setMidiEditorUi.type).at(-1);
    expect(reset?.payload).toMatchObject({
        active: false,
        canWrite: false,
        selectionCount: 0,
        playheadInClip: false,
        clipboardCount: 0,
        itemResizable: false,
        pitchSource: false,
        pitchSourceOptions: null,
        selectionChannels: [],
        common: null,
        selectionMixed: { pitch: false, channel: false, velocity: false, muted: false },
        view: { ghostNotes: false, showMidiLayer: false },
    });
    root = createRoot(host);
});

test("绑定来自会话：音频片段不会被静默跟随选中项", async () => {
    // 选中一条音频片段，但绑定为空 —— 面板必须停在"未选择"，而不是跟着选中项跳到音频。
    store.session.selectedClipId = "clip-audio";
    store.session.clips = [{ id: "clip-audio", name: "Vox" }];
    await mount();
    // 绑定仍为空 ⇒ 草稿态；关键是它**没有**跟着选中项跳到那条音频片段上。
    expect(host.textContent ?? "").toContain(enUS.midi_draft_item);
    expect(host.textContent ?? "").not.toContain("Vox");
});
