import type { AppDispatch, RootState } from "../../app/store";
import { findVisibleFormForPanel } from "../dock/dockSchema";
import { focusForm, openPanel, setFormProps } from "../dock/dockSlice";
import { PANEL_MIDI_EDITOR, PANEL_PARAM_EDITOR } from "../../components/dock/registerBuiltinPanels";

/**
 * 打开（或聚焦）绑定到某条 MIDI Clip/Take 的编辑器面板。
 *
 * # 三件事
 *
 * 1. **复用**：已有绑定同一 (clipId, takeId) 的窗体 → 聚焦并改绑 props；
 *    否则若已有一个**未绑定片段**的可见 MIDI 窗体 → 绑定它；
 *    否则 → **新开一个实例**。
 * 2. **落点**：显式传 placement: { side: "center", tabWith: PANEL_PARAM_EDITOR }。
 *    不依赖面板的 defaultPlacement —— 用户的布局里参数编辑器可能被移到别处，
 *    "跟随参数编辑器"必须**运行时**解析（placeForm 的 tabWith 就是干这个的）。
 *    参数编辑器此刻不可见时 tabWith 会落回主标签组，这是可接受的
 *    （用户主动关掉了同伴）。
 * 3. **标题**：**不在这里写**。标签标题由面板自己按内容派生
 *    （见 MidiEditorPanel 的 autoTitle 与 midiEditorTitle）：
 *    这里没有 i18n 上下文，写出来的标题要么是英文、要么得在这里再发明一套括号规则。
 *
 * # 为什么"任意可见 MIDI 窗体就改绑"是错的
 *
 * 旧实现只要找到一个可见的 MIDI 编辑器就改绑 props。于是"打开片段 A，再打开片段 B"
 * 会把 A 的编辑器**变成** B —— 用户以为两个片段共用了一个窗口，而他刚才在 A 上
 * 排的音符消失了（其实只是换了绑定）。多实例是真实需求（对照两段旋律），
 * 因此复用必须严格按 (clipId, takeId) 匹配。
 */
export function openMidiEditor(
    dispatch: AppDispatch,
    getState: () => RootState,
    clipId: string,
    takeId?: string | null,
): void {
    if (!clipId) return;
    const props = { clipId, takeId: takeId ?? null };
    const layout = getState().dock.layout;

    // 1. 同一个片段（同一个 take）已经开着 → 聚焦它，并同步一次 props
    //    （take 可能从 null 变成了具体 id）。
    for (const formId of layout.order) {
        const form = layout.forms[formId];
        if (form?.panelId !== PANEL_MIDI_EDITOR) continue;
        if (form.props?.clipId !== clipId) continue;
        if (takeId && form.props?.takeId !== takeId) continue;
        dispatch(focusForm(formId));
        dispatch(setFormProps({ formId, props }));
        return;
    }

    // 2. 有一个**还没绑定片段**的可见 MIDI 窗体 → 用它（空面板的合理归宿）。
    for (const formId of layout.order) {
        const form = layout.forms[formId];
        if (form?.panelId !== PANEL_MIDI_EDITOR) continue;
        if (form.props?.clipId != null) continue;
        dispatch(setFormProps({ formId, props }));
        dispatch(focusForm(formId));
        return;
    }

    // 3. 新开一个实例。
    dispatch(
        openPanel({
            panelId: PANEL_MIDI_EDITOR,
            placement: { side: "center", tabWith: PANEL_PARAM_EDITOR },
        }),
    );
    /*
     * 【为什么读 activeFormId 而不是 findVisibleFormForPanel】后者返回**第一个**
     * 可见实例；多实例时它指向别人。openPanel 已经把 activeFormId 设成"这次落到的
     * 窗体"，直接用它。
     */
    const state = getState().dock;
    const formId =
        state.activeFormId && state.layout.forms[state.activeFormId]?.panelId === PANEL_MIDI_EDITOR
            ? state.activeFormId
            : findVisibleFormForPanel(state.layout, PANEL_MIDI_EDITOR);
    if (!formId) return;
    dispatch(setFormProps({ formId, props }));
    dispatch(focusForm(formId));
}

/**
 * 标签标题：\`面板名 · 片段名\`，多 take 且 take 名不同时追加 take。
 *
 * | 条件 | 标题 |
 * |---|---|
 * | 无片段 | 面板名 |
 * | 单 take，或 take 名 === 片段名 | \`MIDI 音符编辑器 · 函数\` |
 * | 多 take 且 take 名不同 | \`MIDI 音符编辑器 · 函数（Take 2）\` |
 *
 * 【为什么片段名在前、take 在后】用户是按片段找窗口的（"函数"比"Take 2"更有辨识度），
 * 而 take 只是同一个片段内的变体。
 *
 * 【为什么导入的 MIDI 片段不再重复】导入时 clip.name 与 take.name 通常都是文件名，
 * 旧格式（\`clip · take\`）于是显示成"函数 · 函数" —— 看起来像 bug，也确实没有信息量。
 * take 名与片段名相同时不再追加。
 *
 * @param panelTitle 已本地化的面板名。
 * @param open 追加 take 时的左括号（中文全角、英文半角）。
 * @param close 追加 take 时的右括号。
 */
export function midiEditorTitle(
    panelTitle: string,
    clipName: string,
    takeName: string,
    takeCount: number,
    open = "（",
    close = "）",
): string {
    const clip = clipName.trim();
    if (!clip) return panelTitle;
    const take = takeName.trim();
    const suffix = takeCount > 1 && take.length > 0 && take !== clip ? open + take + close : "";
    // 上限与 renameForm 的输入上限一致（200）：过长的名字只会被标签截断。
    return (panelTitle + " · " + clip + suffix).slice(0, 200);
}
