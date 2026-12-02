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
import { MidiNoteInspectorDialog } from "./MidiNoteInspectorDialog";
import { setActiveMidiEditorRoot, useMidiEditorModel } from "./useMidiEditorModel";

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
    React.useEffect(() => {
        dispatch(
            setMidiEditorUi({
                active: model.isActive,
                canWrite: model.canWrite,
                selectionCount: model.selectedCount,
                playheadInClip: model.playheadInClip,
                clipboardCount: model.noteClipboard.length,
            }),
        );
    }, [
        dispatch,
        model.isActive,
        model.canWrite,
        model.selectedCount,
        model.playheadInClip,
        model.noteClipboard.length,
    ]);

    React.useEffect(
        () => () => {
            dispatch(
                setMidiEditorUi({
                    active: false,
                    canWrite: false,
                    selectionCount: 0,
                    playheadInClip: false,
                    clipboardCount: 0,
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
            className="relative flex h-full min-h-0 flex-col border-t border-qt-border bg-qt-graph-bg text-qt-text outline-none"
            onPointerDownCapture={() => setActiveMidiEditorRoot(rootRef.current)}
            onFocusCapture={() => setActiveMidiEditorRoot(rootRef.current)}
        >
            <MidiEditorToolbar model={model} onCreateClip={() => model.dialogs.open("newClip")} />
            <MidiEditorArea model={model} />
            {/* 读数气泡：挂在面板根节点，因此卷帘、琴键、lane 共用同一套坐标与样式。 */}
            <MidiReadout api={model.readout} />

            <MidiEditorMenu
                menu={model.menu}
                entries={model.menuEntries}
                onCommand={(command, payload) => {
                    model.runCommand(command, payload);
                    model.setMenu(null);
                }}
                onClose={() => model.setMenu(null)}
                ariaLabel={t("midi_editor_menu")}
            />

            {/*
             * 控制器行的右键菜单：与音符菜单**同一个渲染器**（MidiEditorMenu），
             * 因此两处的 chrome、键盘导航、portal 容器完全一致。
             */}
            <MidiEditorMenu
                menu={model.laneMenu}
                entries={model.laneMenuEntries}
                onCommand={(command, payload) => {
                    model.runCommand(command, payload);
                    model.closeLaneMenu();
                }}
                onClose={model.closeLaneMenu}
                ariaLabel={t("midi_lane_menu")}
            />

            <MidiNoteInspectorDialog model={model} />
            {/*
             * 对话框的**唯一**挂载点：同一时刻至多一个（见 MidiDialogHost 头注）。
             * 11 个 AppDialog 全部常挂、各由一个布尔控制，正是"两层叠在一起"的根因。
             */}
            <MidiDialogHost
                dialogs={model.dialogs}
                settings={model.midiSettings}
                patchSettings={model.patchMidiSettings}
                scaleHighlightAlways={model.scaleHighlightMode === "always"}
                toggleScaleHighlight={model.toggleScaleHighlight}
                preview={model.preview ?? null}
                isDark={model.isDark}
                applyPreview={model.applyPreview}
                pitchReference={model.snapshot?.data.pitchReference}
                setPitchReferenceOptions={model.setPitchReferenceOptions}
                snapshotData={model.snapshot?.data ?? null}
                primaryTimeUnit={model.primaryTimeUnit}
                timeContext={model.timeContext}
                transform={{
                    notes: model.notes,
                    selectedNotes: model.selectedNotes,
                    gridSec: model.gridSec,
                    commitNextNotes: model.commitNextNotes,
                    quantizeNotesLocal: model.quantizeNotesLocal,
                    transposeNotesLocal: model.transposeNotesLocal,
                    legatoNotesLocal: model.legatoNotesLocal,
                    setVelocityFixed: model.setVelocityFixed,
                    setError: model.setError,
                    t: model.t,
                    tVars: model.tVars,
                }}
                stretchSelection={model.stretchSelection}
                onClipCreated={() => {}}
                t={model.t}
                tVars={model.tVars}
            />
        </div>
    );
}
