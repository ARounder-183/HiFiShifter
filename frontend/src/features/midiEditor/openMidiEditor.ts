import type { AppDispatch, RootState } from "../../app/store";
import { focusForm, openPanel, toggleMaximizeActive } from "../dock/dockSlice";
import { findVisibleFormForPanel } from "../dock/dockSchema";
import { readFormHeightPx, type DockRootRectReader } from "../dock/formGeometry";
import { PANEL_MIDI_EDITOR, PANEL_PARAM_EDITOR } from "../../components/dock/registerBuiltinPanels";
import { needsMaximize } from "../../components/layout/midiEditor/midiEditorGeometry";
import { setMidiEditorBinding } from "../session/sessionSlice";

/**
 * 打开 MIDI 音符编辑器，并把它**换源**到某条 MIDI Clip / Take。
 *
 * # 为什么是四步
 *
 * 1. 写绑定（`session.midiEditorBinding`）—— 内容属于工程，不属于窗口；
 * 2. 打开面板 —— 面板是**单例**，已可见时这一行只是把它带回布局；
 * 3. 聚焦它 —— 标签组切到这个窗口，用户看到"同一个窗口换了源"；
 * 4. **给它空间**（I300）—— 面板比 `MIDI_EDITOR_MIN_PANEL_PX` 矮时最大化一次。
 *
 * # 第四步为什么必须有
 *
 * 双击时间线上的 MIDI 片段是这个编辑器**最主要**的入口，而默认布局给它的面板
 * 只有 296px：标尺 69 + 底部滚动条 8 之后，卷帘只剩 **90px**（12px 行高 ⇒ 7.5 行），
 * 而同一块面板里的力度行有 96px —— 行栈比卷帘还高。用户于是"打开之后先拉一下"，
 * 而缩放与滚动是会话状态：每开一个新片段都要重新找位置。
 *
 * 判据与常数在 `midiEditorGeometry` 里（420 是由"卷帘至少 240px、行栈最多占
 * 卷帘 40%"反解出来的，不是拍出来的）。
 *
 * # 为什么"只抢一次"（I311）
 *
 * 用户把布局还原了，说明他要的就是那个大小。此后**只要他还在这个编辑器里**，
 * 就不再抢。判据是"这次调用之前活动窗体是不是它"：
 *
 * - 在编辑器里点另一个片段换源 ⇒ 之前就是它 ⇒ 不动布局；
 * - 从时间轴双击片段进来 ⇒ 之前不是它 ⇒ 这是**新的一次打开** ⇒ 按 I300 给足；
 * - 关掉再打开 ⇒ 同上，仍然给足。
 *
 * 用一个模块级 Set 记"抢过的窗体"会带来两个新问题：表单关闭后要记得清（否则
 * 重开时不给空间），而"关闭"这件事发生在 reducer 里、这个函数看不到。判据
 * 用**已有的状态**表达，就不需要那份会泄漏的记忆。
 *
 * # 为什么高度从布局树算，不从 DOM 量
 *
 * `openPanel` 之后 React 还没重渲染，`getBoundingClientRect()` 读到的是旧布局 ——
 * 那会变成"第二次打开才生效"。见 `features/dock/formGeometry`。
 *
 * # 为什么标题不在这里写
 *
 * 窗口标题只回答"这是什么窗口"（= 面板名，由注册表与 i18n 决定），不回答"里面是谁"
 * （= 工具条左侧的"源"控件）。任何把内容写进标题的做法都必须处理改名 / 多 take /
 * 重名 / 截断 / 五语言括号，而每一个都是持久化陷阱。
 */
export function openMidiEditor(
    dispatch: AppDispatch,
    getState: () => RootState,
    clipId: string,
    takeId?: string | null,
    options: { readonly readRootRect?: DockRootRectReader } = {},
): void {
    if (!clipId) return;
    dispatch(setMidiEditorBinding({ clipId, takeId: takeId ?? null }));

    /*
     * 【必须在 openPanel 之前读】它回答的是"这是新的一次打开，还是同一个窗口换源"。
     * 打开之后活动窗体必定是它，这个问题就再也问不出来了。
     */
    const before = getState();
    const existingFormId = findVisibleFormForPanel(before.dock.layout, PANEL_MIDI_EDITOR);
    const wasActive = existingFormId != null && before.dock.activeFormId === existingFormId;

    dispatch(
        openPanel({
            panelId: PANEL_MIDI_EDITOR,
            placement: { side: "center", tabWith: PANEL_PARAM_EDITOR },
        }),
    );
    const formId = getState().dock.activeFormId;
    if (!formId) return;
    dispatch(focusForm(formId));

    if (wasActive) return;
    if (!getState().session.midiEditor.maximizeOnOpen) return;
    const height = readFormHeightPx(getState().dock.layout, formId, options.readRootRect);
    if (height != null && needsMaximize(height)) dispatch(toggleMaximizeActive());
}
