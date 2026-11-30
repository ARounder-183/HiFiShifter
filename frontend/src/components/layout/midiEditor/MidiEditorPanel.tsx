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
import { setFormAutoTitle } from "../../../features/dock/dockSlice";
import { midiEditorTitle } from "../../../features/midiEditor/openMidiEditor";
import { MidiEditorToolbar } from "./MidiEditorToolbar";
import { MidiEditorArea } from "./MidiEditorArea";
import { MidiEditorMenu } from "./MidiEditorMenu";
import { NewMidiClipDialog } from "./NewMidiClipDialog";
import { MidiNoteInspectorDialog } from "./MidiNoteInspectorDialog";
import { MidiPreviewSettingsDialog } from "./MidiPreviewSettingsDialog";
import { MidiInfoDialog } from "./MidiInfoDialog";
import {
    MidiLegatoDialog,
    MidiQuantizeDialog,
    MidiTransposeDialog,
    MidiVelocityFixedDialog,
} from "./MidiTransformDialogs";
import { setActiveMidiEditorRoot, useMidiEditorModel } from "./useMidiEditorModel";

interface Props {
    dockFormId?: string;
    panelProps?: Record<string, unknown>;
}

export function MidiEditorPanel({ dockFormId, panelProps = {} }: Props) {
    const { t, locale } = useI18n();
    const dispatch = useAppDispatch();
    const clips = useAppSelector((state) => state.session.clips);
    const selectedClipId = useAppSelector((state) => state.session.selectedClipId);
    const boundClipId = panelProps.clipId ?? null;
    const clipId =
        boundClipId != null
            ? String(boundClipId)
            : selectedClipId != null
              ? String(selectedClipId)
              : null;
    const clip = clipId ? (clips.find((entry) => entry.id === clipId) ?? null) : null;
    const takeId = String(panelProps.takeId ?? clip?.activeTakeId ?? "");

    const rootRef = React.useRef<HTMLDivElement | null>(null);
    const model = useMidiEditorModel({ clipId, takeId, rootRef });
    const [newClipOpen, setNewClipOpen] = React.useState(false);

    /*
     * 标签标题由面板按内容派生（不是用户改名位）。
     *
     * autoTitle 是**派生结果**，displayTitleOf 的优先级是 title > autoTitle > 注册表，
     * 因此用户改名永远优先、清空后派生标题回来。
     */
    const takes = clip?.takes ?? [];
    const take = takeId ? (takes.find((entry) => entry.id === takeId) ?? null) : null;
    const cjk = locale.startsWith("zh") || locale.startsWith("ja") || locale.startsWith("ko");
    const autoTitle = midiEditorTitle(
        t("panel_midi_editor"),
        clip?.name ?? "",
        take?.name ?? "",
        takes.length,
        cjk ? "（" : " (",
        cjk ? "）" : ")",
    );
    React.useEffect(() => {
        if (!dockFormId) return;
        dispatch(setFormAutoTitle({ formId: dockFormId, title: autoTitle }));
    }, [autoTitle, dispatch, dockFormId]);

    return (
        <div
            ref={rootRef}
            data-hs-surface="midiEditor"
            className="relative flex h-full min-h-0 flex-col bg-qt-graph-bg text-qt-text outline-none"
            onPointerDownCapture={() => setActiveMidiEditorRoot(rootRef.current)}
        >
            <MidiEditorToolbar model={model} onCreateClip={() => setNewClipOpen(true)} />
            <MidiEditorArea model={model} />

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

            <MidiNoteInspectorDialog model={model} />
            <MidiPreviewSettingsDialog model={model} />
            <MidiInfoDialog model={model} />
            <MidiQuantizeDialog model={model} />
            <MidiTransposeDialog model={model} />
            <MidiLegatoDialog model={model} />
            <MidiVelocityFixedDialog model={model} />
            <NewMidiClipDialog
                open={newClipOpen}
                onOpenChange={setNewClipOpen}
                onCreated={(createdClipId) => {
                    if (createdClipId) setNewClipOpen(false);
                }}
            />
        </div>
    );
}
