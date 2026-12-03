/**
 * MIDI 音符编辑器面板（装配层）。
 *
 * # 它只做三件事
 *
 * 1. 解析绑定（片段 / take）并把面板模型接起来；
 * 2. 摆三段视图（工具条 / 卷帘 / 浮层）；
 * 3. 声明焦点表面与“活跃实例”，让快捷键与命令路由到正确的面板。
 *
 * # 为什么**永远**渲染外壳
 *
 * 旧实现在没有绑定 MIDI 片段时整页 early-return 到一张说明页：工具条、标尺、
 * 琴键、网格、滚动条全部消失，用户看到的不是“空的 MIDI 窗口”，而是“一张告诉我
 * 没选片段的海报”。DAW 的空工程不会这样 —— 空网格本身就是“可以开始”的邀请。
 *
 * 现在的三态：
 *
 * | 绑定 | 外壳 | 状态片 | 行动入口 |
 * |---|---|---|---|
 * | 无片段 | 完整 | 无（不写任何居中说明） | 工具条“新建 MIDI 片段” |
 * | 音频片段 | 完整 | 一条“所选片段不是 MIDI”chip | 同上 |
 * | MIDI 片段 | 完整 | 只读 / 保存 / 错误按需 | —— |
 *
 * # 为什么根节点声明 `data-hs-surface`
 *
 * `resolveSurfaceFromTarget` 只认 `EditSurfaceId` 的合法值。声明一个系统不认识的
 * 表面比不声明更糟：它看起来是对的，却会让快捷键静默归属到上一个被点过的表面。
 */

import React from "react";

import { useAppDispatch, useAppSelector } from "../../../app/hooks";
import { useI18n } from "../../../i18n/I18nProvider";
import { setMidiEditorBinding, setMidiEditorUi } from "../../../features/session/sessionSlice";
import { resolveClipContentKind } from "../../../utils/clipContentKind";
import { MidiEditorToolbar } from "./MidiEditorToolbar";
import { MidiEditorArea } from "./MidiEditorArea";
import { MidiReadout } from "./MidiReadout";
import { MidiEditorMenu } from "./MidiEditorMenu";
import { MidiDialogHost } from "./MidiDialogHost";
import { setActiveMidiEditorRoot, useMidiEditorModel } from "./useMidiEditorModel";
import { registerMidiPlayheadReader } from "./midiEditorCommandState";
import { resolveItemEndResizeBlock } from "./midiItemTarget";

interface Props {
    dockFormId?: string;
    panelProps?: Record<string, unknown>;
}

export function MidiEditorPanel(_props: Props) {
    const { t } = useI18n();
    const dispatch = useAppDispatch();
    const clips = useAppSelector((state) => state.session.clips);
    const selectedClipId = useAppSelector((state) => state.session.selectedClipId);
    const binding = useAppSelector((state) => state.session.midiEditorBinding);
    const followSelection = useAppSelector((state) => state.session.midiEditor.followSelection);
    const showMidiLayer = useAppSelector(
        (state) => state.session.timelineSnap.showMidiNotesInParamEditor,
    );

    /*
     * 【绑定只有一个来源：`session.midiEditorBinding`】
     *
     * 旧实现先读 `panelProps.clipId`（停靠布局里持久化的旧绑定），读不到就静默跟随
     * `selectedClipId` —— 于是"在时间轴上点一条音频片段"会把 MIDI 编辑器切到一条
     * 根本不能编辑的内容上。现在：绑定是会话状态，跟随是**显式开关**（默认关）。
     */
    const clipId = binding?.clipId ?? null;
    const clip = clipId ? (clips.find((entry) => entry.id === clipId) ?? null) : null;
    const takeId = String(binding?.takeId ?? clip?.activeTakeId ?? "");

    const rootRef = React.useRef<HTMLDivElement | null>(null);
    const model = useMidiEditorModel({ clipId, takeId, rootRef });
    /*
     * 组合根是**唯一**同时拿到全部六个门面的文件（见 `midiModelFacades`）：
     * 它只做一件事 —— 把每个窗口交给唯一该读它的组件。
     */
    const { shell, toolbar, roll, lanes, dialogs, readout } = model;

    /*
     * 绑定失效（片段被删 / take 被删 / 宿主重载后 GUID 变了）⇒ 清空绑定。
     *
     * 【为什么在面板里判，而不是给每个删除动作加 matcher】删除片段的路径有五条
     * （菜单、快捷键、宿主删除、撤销、工程替换），任何一条漏掉都会留下一个指向
     * 不存在片段的绑定 —— 表现是面板永远显示"载入中"。这里以**渲染期能看到的事实**
     * 为准：绑定指向的片段/ take 不在当前会话里，就不再是有效绑定。
     */
    React.useEffect(() => {
        if (!binding) return;
        if (!clip) {
            dispatch(setMidiEditorBinding(null));
            return;
        }
        if (binding.takeId && !(clip.takes ?? []).some((entry) => entry.id === binding.takeId)) {
            dispatch(
                setMidiEditorBinding({
                    clipId: clip.id,
                    takeId: clip.activeTakeId ?? null,
                }),
            );
        }
    }, [binding, clip, dispatch]);

    /*
     * 跟随选择：只在开关打开时生效，且只接受 MIDI 片段（音频片段没有音符可编辑）。
     * 换源**不抢焦点** —— 用户是在时间轴上操作，编辑器不该把焦点拉走。
     */
    React.useEffect(() => {
        if (!followSelection || !selectedClipId) return;
        const selected = clips.find((entry) => entry.id === selectedClipId);
        if (!selected || resolveClipContentKind(selected) === "audio") return;
        if (binding?.clipId === selected.id) return;
        dispatch(
            setMidiEditorBinding({ clipId: selected.id, takeId: selected.activeTakeId ?? null }),
        );
    }, [binding?.clipId, clips, dispatch, followSelection, selectedClipId]);

    /*
     * 发布给全局菜单栏的状态。
     *
     * 【为什么是 effect 而不是在渲染期 dispatch】渲染期 dispatch 会触发父组件重渲染 →
     * 再渲染 → 再 dispatch。effect 里写，且依赖全部是**值**（布尔 / 数字），只在真的变了
     * 时才 dispatch。
     *
     * 【为什么卸载时还要写一次】否则关掉面板之后「编辑」菜单里会留着一段指向不存在实例的
     * MIDI 命令。
     */
    /*
     * 发布的字段全部是**值**（布尔 / 数字 / 字符串），不是对象 —— 对象每次渲染都是
     * 新引用，effect 会每次触发，于是菜单栏跟着每次重渲染。对象在 effect 内部组装。
     */
    const selectedNotes = shell.selectedNotes;
    const mixedPitch = new Set(selectedNotes.map((note) => Math.round(note.note))).size > 1;
    const mixedChannel = new Set(selectedNotes.map((note) => Math.round(note.channel))).size > 1;
    const mixedVelocity = new Set(selectedNotes.map((note) => Math.round(note.velocity))).size > 1;
    const mixedMuted = new Set(selectedNotes.map((note) => note.muted)).size > 1;
    const commonChannel =
        selectedNotes.length > 0 && !mixedChannel ? Math.round(selectedNotes[0]!.channel) : null;
    const commonMuted = selectedNotes.length > 0 && !mixedMuted ? selectedNotes[0]!.muted : null;
    const itemResizable = resolveItemEndResizeBlock(shell.itemTarget) === null;
    /*
     * 音高来源的三件事（I20）：是不是来源、规则是什么、选区落在哪几路。
     *
     * 【为什么逐字段发布而不是发一个对象】对象每次渲染都是新引用，effect 会每次
     * 触发、菜单栏跟着每次重渲染；字段列表能精确到"真的变了才 dispatch"。
     */
    const pitchSourceOptions = shell.snapshot?.pitchSource ?? null;
    const pitchSource = pitchSourceOptions != null;
    const selectionChannels = shell.selectionChannels;
    const ghostNotes = shell.midiSettings?.showGhosts ?? false;

    React.useEffect(() => {
        dispatch(
            setMidiEditorUi({
                active: shell.isActive,
                canWrite: shell.canWrite,
                selectionCount: shell.selectedCount,
                playheadInClip: shell.playheadInClip,
                clipboardCount: shell.noteClipboard.length,
                itemResizable,
                pitchSource,
                pitchSourceOptions,
                selectionChannels,
                common:
                    selectedNotes.length === 0
                        ? null
                        : { channel: commonChannel, muted: commonMuted },
                selectionMixed: {
                    pitch: mixedPitch,
                    channel: mixedChannel,
                    velocity: mixedVelocity,
                    muted: mixedMuted,
                },
                view: { ghostNotes, showMidiLayer },
                noteCount: shell.notes.length,
                // 缺省值取"没有吸附 / 1/16"：发布 undefined 会让菜单栏的勾选态消失。
                midiSnapEnabled: shell.midiSettings?.snapEnabled === true,
                midiGrid: shell.midiSettings?.grid ?? "1/16",
            }),
        );
    }, [
        commonChannel,
        commonMuted,
        dispatch,
        ghostNotes,
        itemResizable,
        mixedChannel,
        mixedMuted,
        mixedPitch,
        mixedVelocity,
        pitchSource,
        pitchSourceOptions,
        selectionChannels,
        shell.isActive,
        shell.canWrite,
        shell.midiSettings?.grid,
        shell.midiSettings?.snapEnabled,
        shell.noteClipboard.length,
        shell.notes.length,
        shell.playheadInClip,
        shell.selectedCount,
        selectedNotes.length,
        showMidiLayer,
    ]);

    /*
     * 把"播放头此刻在不在片段内"登记给菜单栏（见 `midiEditorCommandState`）。
     *
     * 【为什么是 effect 而不是渲染期】根节点要等第一次提交之后才存在；读取器本身
     * 是稳定回调，登记一次即可。
     */
    const readPlayheadInClip = shell.readPlayheadInClip;
    React.useEffect(() => {
        const root = rootRef.current;
        if (!root) return;
        return registerMidiPlayheadReader(root, () => readPlayheadInClip());
    }, [readPlayheadInClip, rootRef]);

    React.useEffect(
        () => () => {
            dispatch(
                setMidiEditorUi({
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
                    selectionMixed: {
                        pitch: false,
                        channel: false,
                        velocity: false,
                        muted: false,
                    },
                    view: { ghostNotes: false, showMidiLayer: false },
                    noteCount: 0,
                    midiSnapEnabled: false,
                    midiGrid: "1/16",
                }),
            );
        },
        [dispatch],
    );

    return (
        <div
            ref={rootRef}
            data-hs-surface="midiEditor"
            data-panel-hairline="midiEditor"
            className="relative flex h-full min-h-0 flex-col border-t border-qt-border bg-qt-graph-bg text-qt-text"
            onPointerDownCapture={() => setActiveMidiEditorRoot(rootRef.current)}
            onFocusCapture={() => setActiveMidiEditorRoot(rootRef.current)}
        >
            <MidiEditorToolbar
                toolbar={toolbar}
                shell={shell}
                onCreateClip={() => dialogs.open("newClip")}
            />
            <MidiEditorArea roll={roll} lanes={lanes} />
            {/* 读数气泡：挂在面板根节点，因此卷帘、琴键、lane 共用同一套坐标与样式。 */}
            <MidiReadout api={readout} />

            {/*
             * 菜单项自带 `onSelect`（选中即派发命令并收起菜单，见 `useMidiEditorMenu`）：
             * 渲染端只剩"放在哪、关掉时做什么"两件事。
             */}
            <MidiEditorMenu
                menu={shell.menu}
                items={shell.menuEntries}
                onClose={() => shell.setMenu(null)}
                ariaLabel={t("midi_editor_menu")}
            />

            {/*
             * 控制器行的右键菜单：与音符菜单**同一个渲染器**（MidiEditorMenu），
             * 因此两处的 chrome、键盘导航、portal 容器完全一致。
             */}
            <MidiEditorMenu
                menu={shell.laneMenu}
                items={shell.laneMenuEntries}
                onClose={shell.closeLaneMenu}
                ariaLabel={t("midi_lane_menu")}
            />

            {/*
             * 对话框的**唯一**挂载点：同一时刻至多一个（见 MidiDialogHost 头注）。
             * 11 个 AppDialog 全部常挂、各由一个布尔控制，正是"两层叠在一起"的根因。
             */}
            <MidiDialogHost
                dialogs={dialogs}
                snapModifierKeybinding={toolbar.snapModifierKeybinding}
                settings={shell.midiSettings}
                patchSettings={shell.patchMidiSettings}
                scaleHighlightAlways={shell.scaleHighlightMode === "always"}
                toggleScaleHighlight={shell.toggleScaleHighlight}
                preview={shell.preview ?? null}
                isDark={shell.isDark}
                applyPreview={shell.applyPreview}
                pitchSource={shell.snapshot?.data.pitchSource}
                setPitchSourceOptions={shell.setPitchSourceOptions}
                derivedNoteCount={shell.snapshot?.pitchSourceNotes.length ?? 0}
                channelTheme={shell.isDark ? "dark" : "light"}
                snapshotData={shell.snapshot?.data ?? null}
                itemLengthSec={shell.itemTarget.kind === "item" ? shell.itemTarget.lengthSec : null}
                primaryTimeUnit={shell.primaryTimeUnit}
                timeContext={shell.timeContext}
                transform={{
                    notes: shell.notes,
                    selectedNotes: shell.selectedNotes,
                    grid: shell.musicalGrid,
                    gridSize: shell.gridSize,
                    stepSecFor: shell.stepSecFor,
                    scaleSegments: shell.scaleSegments,
                    commitNotes: shell.commitNotes,
                    quantizeNotesLocal: shell.quantizeNotesLocal,
                    transposeNotesLocal: shell.transposeNotesLocal,
                    legatoNotesLocal: shell.legatoNotesLocal,
                    setVelocityFixed: shell.setVelocityFixed,
                    setError: shell.setError,
                    t: shell.t,
                    tVars: shell.tVars,
                }}
                pitchBake={shell.pitchBake}
                stretchSelection={shell.stretchSelection}
                onClipCreated={() => {}}
                t={shell.t}
                tVars={shell.tVars}
            />
        </div>
    );
}
