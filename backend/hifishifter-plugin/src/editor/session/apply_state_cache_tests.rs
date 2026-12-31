//! 应用状态缓存（出站去重）的回归测试（自 `session.rs` 内联模块机械外移）。

use super::*;

/// **不变量：状态缓存可以在一把被占住的时间线锁之外被读到。**
///
/// 【为什么钉死】`plugin_get_apply_state` 是 GUI 线程上的 4 Hz 轮询，而 `state()`
/// 要取 `timeline` / `render_task` 与文档侧的多张表。actor 持着 `timeline` 锁、
/// 同时正在向 WebView 投递时，GUI 线程就卡在那把锁上 —— 而 actor 的投递又需要
/// GUI 线程泵消息，这是 ABBA。现场表现就是状态栏红条
/// `BackendInvokeError: Backend invoke failed: plugin:plugin_get_apply_state`。
///
/// 【为什么读方开一条线程】同线程重取一把 `std::sync::Mutex` 是死锁而不是 panic；
/// 开线程 + `recv_timeout` 把"卡住"变成一条**有超时**的断言，CI 不会挂死。
#[test]
fn the_apply_state_is_readable_while_the_timeline_is_locked() {
    let (model, _owners, _ids) = super::tests::workspace_fixture();
    let document = model.session();
    let editor = document.editor_session().unwrap();
    editor.publish_apply_state();

    let released = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    let holder = {
        let editor = editor.clone();
        let released = released.clone();
        std::thread::spawn(move || {
            let _guard = editor
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            let _ = ready_tx.send(());
            while !released.load(Ordering::Acquire) {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        })
    };
    ready_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("持锁线程必须起来");

    let (tx, rx) = std::sync::mpsc::channel();
    let reader = {
        let editor = editor.clone();
        std::thread::spawn(move || {
            let _ = tx.send(editor.apply_state());
        })
    };
    let payload = rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("apply_state 不得等待时间线锁");
    assert_eq!(payload["busy"], serde_json::json!(false));
    reader.join().unwrap();
    released.store(true, Ordering::Release);
    holder.join().unwrap();
    document.close();
}

/// **不变量：没有缓存时答的是 `busy`，不是错误。**
///
/// 【为什么钉死】会话刚插上、还没有任何命令跑过时，`state()` 还没算过。把那一刻
/// 答成 Err，状态栏就会画一条红条（"尚未应用：BackendInvokeError: ..."），而用户
/// 什么都没做错。同形载荷让前端只多认一个 `busy` 位，不需要任何特判。
#[test]
fn the_apply_cache_reports_busy_instead_of_an_invoke_error() {
    let payload = EditorSession::busy_apply_state();
    assert_eq!(payload["busy"], serde_json::json!(true));
    assert_eq!(payload["connected"], serde_json::json!(true));
    assert_eq!(payload["error"], serde_json::Value::Null);
    assert_eq!(payload["ready"], serde_json::json!(false));

    // 【同形】真载荷的每一个字段都必须在这份降级载荷里有对应项 —— 否则前端
    // 在"刚插上"那一拍读到的形状与之后读到的形状不同，就得写特判。
    let (model, _owners, _ids) = super::tests::workspace_fixture();
    let document = model.session();
    let editor = document.editor_session().unwrap();
    let real = editor.state();
    for key in payload.as_object().unwrap().keys() {
        assert!(real.get(key).is_some(), "真载荷缺少字段 {key}");
    }
    document.close();
}

/// 【回归】状态栏只放**一句可行动的话**；长诊断只进日志与 tooltip。
///
/// 现场那条"比较长的报错"一闪而过、日志里又查不到，根因就是长文案原样进了
/// `"error"`。现在长度在产生点统一压到 120 字符，全量文本进 `"errorDetail"`。
#[test]
fn the_status_bar_never_shows_a_detail() {
    let (model, _owners, _ids) = super::tests::workspace_fixture();
    let document = model.session();
    let editor = document.editor_session().unwrap();
    let detail = "unsupported host region: ".to_owned() + &"x".repeat(400);
    editor.note_render_error(RenderErrorCode::RenderFailed, &detail, detail.clone());
    let state = editor.state();
    let shown = state["error"].as_str().expect("状态栏必须有一句");
    assert!(
        shown.chars().count() <= RENDER_ERROR_SHORT_MAX,
        "状态栏一句最多 {} 字符，实际 {}: {shown}",
        RENDER_ERROR_SHORT_MAX,
        shown.chars().count()
    );
    assert!(!shown.contains(&"x".repeat(100)), "长诊断不许进主行");
    assert_eq!(state["errorCode"], crate::editor::errors::RENDER_FAILED);
    assert_eq!(state["errorDetail"], detail);
    editor.clear_render_error();
    // 清空的是**渲染**那一层：码与长诊断一起归零（另两层错误各有自己的来源）。
    let cleared = editor.state();
    assert!(cleared["errorCode"].is_null());
    assert!(cleared["errorDetail"].is_null());
    document.close();
}

/// 【回归】同一条短句只算"新的一条"一次（4 Hz 重试不许把日志刷满）。
#[test]
fn a_render_error_is_written_to_the_log_once() {
    assert!(render_error_is_new(None, "a"));
    assert!(!render_error_is_new(Some("a"), "a"));
    assert!(render_error_is_new(Some("a"), "b"));
    // 截断之后长度相同的两条不同错误仍然算"不同"（比较的是内容，不是长度）。
    assert!(render_error_is_new(Some("a"), "b"));
}
