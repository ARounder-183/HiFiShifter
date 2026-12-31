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
 * | 绑定 | 外壳 | 面板内状态 | 行动入口 |
 * |---|---|---|---|
 * | 无片段 | 完整 | **无**（不写任何居中说明） | 工具条“新建 MIDI 片段” |
 * | 音频片段 | 完整 | **无** | 同上 |
 * | MIDI 片段 | 完整 | **无**（只读由控件禁用与 tooltip 表达） | —— |
 *
 * # 面板里没有状态条
 *
 * 这里曾经挂着一个 `MidiStatusLine`：左下角常驻一片状态（错误 / 只读 / 隐藏通道 /
 * 音高来源 / 草稿），而且只显示**第一条**，其余全被吞掉。它与应用底部状态栏重复，
 * 又长期占着画布的一角。现在 notice / error 一律走应用全局状态，面板内不再有
 * 任何常驻状态 chrome。
 *
 * # 为什么根节点声明 `data-hs-surface`
 *
 * `resolveSurfaceFromTarget` 只认 `EditSurfaceId` 的合法值。声明一个系统不认识的
 * 表面比不声明更糟：它看起来是对的，却会让快捷键静默归属到上一个被点过的表面。
 */

import React from "react";

import { useAppDispatch, useAppSelector } from "../../../app/hooks";
import { useI18n } from "../../../i18n/I18nProvider";
import {
    setMidiEditorBinding,
    setTimelineSnapSettings,
} from "../../../features/session/sessionSlice";
import { clipHasMidiTake, resolveActiveMidiTake } from "../../../utils/takeContentKind";
import { MidiEditorToolbar } from "./MidiEditorToolbar";
import { MidiEditorArea } from "./MidiEditorArea";
import { MidiReadout } from "./MidiReadout";
import { MidiEditorMenu } from "./MidiEditorMenu";
import { MidiDialogHost } from "./MidiDialogHost";
import { setActiveMidiEditorRoot, useMidiEditorModel } from "./useMidiEditorModel";
import { registerMidiCommandTarget } from "../../../features/commandPalette/midiCommandTargets";
import { beginMiddlePan } from "../shared/middlePan";
import { resolveRootTrackId } from "../../../features/session/trackUtils";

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
    const tracks = useAppSelector((state) => state.session.tracks);

    /*
     * 【绑定只有一个来源：`session.midiEditorBinding`】
     *
     * 旧实现先读 `panelProps.clipId`（停靠布局里持久化的旧绑定），读不到就静默跟随
     * `selectedClipId` —— 于是"在时间轴上点一条音频片段"会把 MIDI 编辑器切到一条
     * 根本不能编辑的内容上。现在：绑定是会话状态，跟随是**显式开关**（默认关）。
     */
    const clipId = binding?.clipId ?? null;
    const clip = clipId ? (clips.find((entry) => entry.id === clipId) ?? null) : null;
    /*
     * 绑定没指定 Take = 跟随 active；但混合 Clip 的 active 可能是**音频**，而这是
     * MIDI 编辑器。这里先解析成"真正要编辑的那条 MIDI Take"，模型层再兜一次底。
     */
    const takeId = String(
        binding?.takeId ?? resolveActiveMidiTake(clip)?.id ?? clip?.activeTakeId ?? "",
    );

    const rootRef = React.useRef<HTMLDivElement | null>(null);
    const commandTargetId = React.useId();
    const model = useMidiEditorModel({ clipId, takeId, rootRef });
    /*
     * 组合根是**唯一**同时拿到全部六个门面的文件（见 `midiModelTypes`）：
     * 它只做一件事 —— 把每个窗口交给唯一该读它的组件。
     */
    const { shell, toolbar, roll, lanes, dialogs, readout } = model;

    /*
     * 自身来源的作用范围：音高来源只进入**同一根轨组**的 `pitch_orig` 组装。
     * 设置窗口把真实根轨名说出来，避免「在另一根轨上打开参考却以为它驱动了人声」。
     */
    const pitchSourceScopeLabel = React.useMemo(() => {
        if (!clip) return null;
        const rootId = resolveRootTrackId(tracks, clip.trackId);
        const name = tracks.find((track) => track.id === rootId)?.name?.trim() || rootId;
        if (!name) return null;
        return shell.tVars("midi_pitch_source_scope", { name });
    }, [clip, tracks, shell]);

    /*
     * 应用级命令带的 MIDI 目标。getter 读最新一次 render 的 shell；不复制命令带所需的
     * shell.runCommand, 也不走 window 广播, 因而不影响其他 MIDI 面板。
     */
    const commandShellRef = React.useRef(shell);
    commandShellRef.current = shell;
    React.useEffect(() => {
        return registerMidiCommandTarget({
            id: commandTargetId,
            getRoot: () => rootRef.current,
            getState: () => commandShellRef.current.commandState,
            runCommand: (command, payload) => commandShellRef.current.runCommand(command, payload),
        });
    }, [commandTargetId]);

    /*
     * 中键平移：卷帘 / 标尺 / 琴键 / lane 各按区域表取轴；光标由
     * `data-hs-middle-pan` 统一表达。中键不再进入 MIDI 手势表。
     */
    const onMiddlePanPointerDown = React.useCallback(
        (event: React.PointerEvent<HTMLDivElement>) => {
            beginMiddlePan({
                event: event.nativeEvent,
                root: event.currentTarget,
                regions: [
                    {
                        axis: "none",
                        matches: (target) => target.closest("[data-hs-scrollbar]") != null,
                        onPan: () => undefined,
                    },
                    {
                        axis: "y",
                        matches: (target) => target.closest("[data-hs-midi-keys]") != null,
                        onPan: ({ dy }) => {
                            const view = roll.readViewport();
                            roll.viewportApi.scrollToPx(view.scrollLeftPx, view.scrollTopPx - dy);
                        },
                    },
                    {
                        axis: "x",
                        matches: (target) => target.closest("[data-hs-midi-ruler]") != null,
                        onPan: ({ dx }) => {
                            const view = roll.readViewport();
                            roll.viewportApi.scrollToPx(view.scrollLeftPx - dx, view.scrollTopPx);
                        },
                    },
                    {
                        axis: "xy",
                        matches: (target) =>
                            target.closest("[data-hs-midi-notes]") != null ||
                            // 一条行带是**一个**节点（值轴 + 绘图区 + 头部都在里面）。
                            target.closest("[data-hs-midi-lane-row]") != null,
                        onPan: ({ dx, dy }) => {
                            const view = roll.readViewport();
                            roll.viewportApi.scrollToPx(
                                view.scrollLeftPx - dx,
                                view.scrollTopPx - dy,
                            );
                        },
                    },
                ],
            });
        },
        [roll],
    );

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
        /*
         * 【takes 还没 hydrate 时不能判无效】`clip.takes ?? []` 把"没加载"和
         * "加载了但没有这一条"当成同一件事：打开工程的瞬间 takes 还是 undefined，
         * 一次无关的重渲染就会把一个**有效**的绑定重置到 activeTakeId —— 用户
         * 重新打开面板，看到的是另一条 take。
         *
         * 判据改成"只有真的拿到了数组，才允许判无效"。
         */
        if (!Array.isArray(clip.takes)) return;
        if (binding.takeId && !clip.takes.some((entry) => entry.id === binding.takeId)) {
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
        if (!selected || !clipHasMidiTake(selected)) return;
        if (binding?.clipId === selected.id) return;
        /*
         * 跟随选择要跟到**能编辑的那条 Take**：混合 Clip 的 active 可能是音频，
         * 直接写 `activeTakeId` 会让编辑器绑到一条音频 Take 上（整块画布空白）。
         * 绑 null = 跟随 active，而"跟随"由目标解析器解析成第一条 MIDI Take。
         */
        dispatch(
            setMidiEditorBinding({
                clipId: selected.id,
                takeId: resolveActiveMidiTake(selected)?.id ?? null,
            }),
        );
    }, [binding?.clipId, clips, dispatch, followSelection, selectedClipId]);

    return (
        <div
            ref={rootRef}
            data-hs-surface="midiEditor"
            data-panel-hairline="midiEditor"
            className="relative flex h-full min-h-0 flex-col border-t border-qt-border bg-qt-graph-bg text-qt-text"
            onPointerDownCapture={(event) => {
                setActiveMidiEditorRoot(rootRef.current);
                onMiddlePanPointerDown(event);
            }}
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
                showMidiLayer={showMidiLayer}
                onToggleMidiLayer={() =>
                    dispatch(
                        setTimelineSnapSettings({
                            showMidiNotesInParamEditor: !showMidiLayer,
                        }),
                    )
                }
                preview={shell.preview ?? null}
                isDark={shell.isDark}
                applyPreview={shell.applyPreview}
                channelTheme={shell.isDark ? "dark" : "light"}
                shortcutLabels={shell.shortcutLabels}
                /*
                 * 命令带：禁用判据读**同一份** `commandState`（I303），
                 * 执行走 `runCommand`（与菜单同一条路径），执行后写 MRU。
                 */
                chord={{
                    selected: shell.selectedNotes,
                    insert: (added) => void shell.insertNotesAt(added),
                }}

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
                    showError: shell.showError,
                    t: shell.t,
                    tVars: shell.tVars,
                }}
                noteProperties={{
                    /*
                     * 选区是**handle 集合**（`midiNoteIdentity`），只有卷帘窗口持有它：
                     * 对话框用它换算"这次改哪几枚"，而不是自己再算一遍选区。
                     */
                    selection: roll.selection,
                    readoutPosition: shell.readoutPosition,
                    releaseVelocityRoundTrip: shell.releaseVelocityRoundTrip,
                }}
                takeLength={{
                    seconds: toolbar.takeLengthSec,
                    commit: toolbar.commitTakeLength,
                    /*
                     * 草稿**可以**写（它改的是本地草稿长度，物化时成为新片段的长度）；
                     * 只有"宿主不允许写"或"这条 take 只读"时才禁用。
                     */
                    writable: shell.itemTarget.writable,
                    readout: toolbar.readoutTakeLength,
                    runCommand: shell.runCommand,
                }}
                pitchSource={{
                    notes: roll.notes,
                    scopeLabel: pitchSourceScopeLabel,
                    setOptions: shell.setPitchSourceOptions,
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
