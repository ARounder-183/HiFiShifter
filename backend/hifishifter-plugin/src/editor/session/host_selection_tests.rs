//! 宿主选择采纳的回归测试（自 `session.rs` 内联模块机械外移）。

use super::*;

/// **宿主的选择只在"确实变了"时覆盖插件选区。**
///
/// 【为什么这条最要紧】`notifySelection` 是**通知**不是**设定**
/// （`ARAInterface.h:3646-3655`）：宿主会把同一个选择反复发（重开窗口、切换视图），
/// 若无条件采纳，用户在插件里刚点的那条每次都会被抢回去 —— 插件自己的 UI 就废了。
/// 反之，宿主的**新**选择必须被采纳：那正是"在 Cubase 里选中一条 clip，插件跟着选中"
/// 这条功能的全部内容。
#[test]
fn only_a_changed_host_selection_overrides_the_plugin_selection() {
    let (model, owner, _id) = crate::editor::session::tests::fixture();
    let editor = owner.editor_session().unwrap();
    let mut timeline = TimelineState::default();

    // 宿主第一次报 A ⇒ 采纳。
    editor.adopt_host_selection(&mut timeline, Some("A".into()));
    assert_eq!(timeline.selected_clip_id.as_deref(), Some("A"));

    // 用户在插件里改选了 B。
    timeline.selected_clip_id = Some("B".into());

    // 宿主**重复**报 A ⇒ 不得抢回（还是 B）。
    editor.adopt_host_selection(&mut timeline, Some("A".into()));
    assert_eq!(
        timeline.selected_clip_id.as_deref(),
        Some("B"),
        "宿主重复同一个选择不得覆盖用户在插件里的选择"
    );

    // 宿主报一个新的选择 C ⇒ 采纳。
    editor.adopt_host_selection(&mut timeline, Some("C".into()));
    assert_eq!(timeline.selected_clip_id.as_deref(), Some("C"));

    // 宿主报"没有任何选择"（空选择合法）⇒ 不覆盖，保持插件自己的选择。
    timeline.selected_clip_id = Some("D".into());
    editor.adopt_host_selection(&mut timeline, None);
    assert_eq!(
        timeline.selected_clip_id.as_deref(),
        Some("D"),
        "宿主清空选择不得连带清空插件里的选择"
    );

    drop(model);
    editor.close();
}
