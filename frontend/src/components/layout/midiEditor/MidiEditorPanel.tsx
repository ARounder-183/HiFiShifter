/**
 * MIDI 音符编辑器面板（装配层）。
 *
 * # 它只做三件事
 *
 * 1. 解析绑定（片段 / take）并把面板模型接起来；
 * 2. 摆三段视图（工具条 / 卷帘 / 浮层）；
 * 3. 声明焦点表面与"活跃实例"，让快捷键与命令路由到正确的面板。
 *
 * 所有行为都在 `useMidiEditorModel` 与各子组件里，这里没有业务逻辑 ——
 * 旧实现把快照读写、手势、绘制、菜单、对话框全塞进一个 1716 行的函数，
 * 任何一处改动都要先读懂另外六处。
 *
 * # 为什么根节点声明 `data-hs-surface`
 *
 * `resolveSurfaceFromTarget` 只认 `EditSurfaceId` 的合法值。旧面板写的是
 * `"midiEditor"`，而那个值当时**不在**联合类型里 —— 它被静默丢弃并返回 null，
 * 于是"在 MIDI 编辑器里按 Ctrl+C"归属到上一个被点过的表面（通常是时间轴）。
 * 声明一个系统不认识的表面比不声明更糟：它看起来是对的。
 */

import React from "react";

import { useAppDispatch, useAppSelector } from "../../../app/hooks";
import { AppButton, AppEmptyState } from "../../../ui";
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
    const clipId = String(panelProps.clipId ?? selectedClipId ?? "");
    const clip = clips.find((entry) => entry.id === clipId) ?? null;
    const takeId = String(panelProps.takeId ?? clip?.activeTakeId ?? "");

    const rootRef = React.useRef<HTMLDivElement | null>(null);
    const model = useMidiEditorModel({ clipId, takeId, rootRef });
    const [newClipOpen, setNewClipOpen] = React.useState(false);

    /*
     * 标签标题由面板按内容派生（不是用户改名位）。
     *
     * 【为什么写 autoTitle 而不是 renameForm】form.title 是**用户意图**：把派生标题
     * 写进去，用户把标签改成"主旋律"之后，下次双击同一片段又会被覆盖回
     * "MIDI 音符编辑器 · 函数"。autoTitle 是**派生结果**，displayTitleOf 的优先级
     * 是 title > autoTitle > 注册表，因此用户改名永远优先、清空后派生标题回来。
     *
     * 【为什么括号跟着语言走】中文用全角括号（"函数（Take 2）"），英文用半角
     * （"Fn (Take 2)"）。这里没有第二种写法 —— 混用会在标签上留下"函数 (Take 2)"。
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

    if (!model.isMidiClip) {
        /*
         * 空态有**三种**，不能合并成一句。
         *
         * | 条件 | 标题 |
         * |---|---|
         * | 没选片段 | 未选择 MIDI 片段 |
         * | 选了音频片段 | 所选片段不是 MIDI 片段 |
         * | 宿主不允许创建 | 当前宿主不允许创建 MIDI 片段 |
         *
         * 【为什么必须分开】旧实现把前两种都说成"未选择 MIDI 片段"：用户明明选中了
         * 一条片段，界面却说没选 —— 他会去时间轴上反复点，而真正的答案是"这条不是
         * MIDI，右键转换或新建"。第三种的下一步也不同（换宿主 / 导入为音高参考）。
         */
        const canCreate = model.canImportMidiAsClip();
        const title = clip != null ? t("midi_editor_not_midi") : t("midi_editor_empty");
        const hint = !canCreate
            ? t("midi_editor_requires_midi_item")
            : clip != null
              ? t("midi_editor_not_midi_hint")
              : t("midi_editor_empty_hint");
        return (
            <div
                className="flex h-full flex-col items-center justify-center gap-3 bg-qt-graph-bg p-6 text-qt-text"
                data-hs-surface="midiEditor"
            >
                <AppEmptyState>{title}</AppEmptyState>
                <AppButton disabled={!canCreate} onClick={() => setNewClipOpen(true)}>
                    {/*
                     * 标签用**对话框的名字**，不是对话框里的确认词。
                     *
                     * 【为什么】空态按钮是"这个面板能做什么"的唯一行动入口。写"创建"
                     * 的话，用户读到的是一个没有宾语的动词 —— 创建什么？对话框的
                     * 确认键写"创建"是对的（它已经有标题），空态按钮不是。
                     */}
                    {t("midi_new_clip_title")}
                </AppButton>
                <div className="text-qt-xs text-qt-text-muted">{hint}</div>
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

    return (
        <div
            ref={rootRef}
            data-hs-surface="midiEditor"
            className="relative flex h-full min-h-0 flex-col bg-qt-graph-bg text-qt-text outline-none"
            onPointerDownCapture={() => setActiveMidiEditorRoot(rootRef.current)}
        >
            <MidiEditorToolbar model={model} />
            <MidiEditorArea model={model} />

            {/*
             * 冲突 / 失败 / 提示**不在这里**：它们是工具条右簇的状态片
             * （见 MidiEditorToolbar 的 error/notice 片）。
             *
             * 【为什么从画布底部的浮层搬走】那块浮层压在力度行上，恰好盖住用户
             * 刚拖完的柱子；而且它与工具条上"正在保存 / 只读"的片子是两套提示语言。
             * 状态片不遮挡任何内容，也不需要额外的定位逻辑。
             */}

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
        </div>
    );
}
