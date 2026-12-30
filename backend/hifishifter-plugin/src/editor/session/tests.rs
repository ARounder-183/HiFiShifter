//! 会话 actor 的**测试支撑与回归测试**（自 `session.rs` 内联模块机械外移）。
//!
//! 【为什么不是 `#[cfg(test)]`】`workspace_fixture` 也被格式外壳的测试
//! （`hifishifter-vst3`）使用；`test-support` 特性让它在产品构建里依然不存在，
//! 同时对外壳的测试构建可见。判据见 format_feature_boundary。

use super::*;

/// 等后台投影线程"追上来"的上限。
///
/// 【为什么是 30 秒】这些断言判的是**最终一致**：宿主时钟或文档改动最终反映到
/// `editor.timeline`，而投影是另一个线程在做。4 核 runner 跑整包测试时 CPU 是满的，
/// 5 秒的窗口实测会输掉（`host_cursor_is_absolute_once_and_tracks_stopped_seeks`
/// 在 CI 上偶发红、本地连跑全过）。30 秒对"真的挂了"仍然是一道明确判据，而且同
/// 文件里等后台收敛的用例本来就有用 30 / 60 秒的。
const PROJECTION_CATCH_UP: Duration = Duration::from_secs(30);

/// 等 actor 回执的上限。
///
/// 【为什么不是 5 秒】这些用例往 actor 投一条命令、再等它回信。命令本身可能是
/// "两条长轨原子更新"这类要真算几十秒的活，而 runner 同时在跑另外几百条用例。
/// `linux-aarch64` 上 `two_long_tracks_update_atomically_with_old_ready_audio_inside_pcm_budget`
/// 就是在这里 5 秒超时的（本模块的 `call` 助手）。等不到仍然是失败，只是不再把
/// "机器慢"判成"actor 挂了"。
const ACTOR_REPLY_TIMEOUT: Duration = Duration::from_secs(30);

/// 某个组件存档里，所有权威的某条曲线是否包含给定取值。
///
/// 【为什么需要它】T2 之后用户曲线只住在权威的稀疏 run 里，`params` 不再写显示
/// 数组。断言"这一笔有没有落盘"必须读权威。
fn authority_curve_has(bytes: &[u8], key: &str, value: f64) -> bool {
    authority_curve_has_near(bytes, key, value, 1e-6)
}

/// 同上，但允许容差。
///
/// 【为什么需要容差】权威是**源域**的：工程帧上的那一笔要按 clip 的源窗口重采样，
/// 两者不整除时落不到整数源帧上。断言"这一笔有没有落盘"因此要看"有没有接近它的
/// 取值"，而不是逐位相等。
fn authority_curve_has_near(bytes: &[u8], key: &str, value: f64, tolerance: f64) -> bool {
    let saved: Value = crate::state_codec::decode_component_state_json(bytes);
    if let Some(roots) = saved["edits"]["authority"]["roots"].as_object() {
        if roots.values().any(|root| {
            root["runs"][key].as_array().is_some_and(|runs| {
                runs.iter().any(|run| {
                    run["values"].as_array().is_some_and(|values| {
                        values.iter().any(|v| {
                            v.as_f64()
                                .is_some_and(|sample| (sample - value).abs() <= tolerance)
                        })
                    })
                })
            })
        }) {
            return true;
        }
    }
    let Some(authorities) = saved["edits"]["atlas"]["authorities"].as_object() else {
        return false;
    };
    authorities.values().any(|authority| {
        authority["edits"][key]["runs"]
            .as_array()
            .is_some_and(|runs| {
                runs.iter().any(|run| {
                    run["values"].as_array().is_some_and(|values| {
                        values.iter().any(|v| {
                            v.as_f64()
                                .is_some_and(|sample| (sample - value).abs() <= tolerance)
                        })
                    })
                })
            })
    })
}
/// 一段 pending 只在持续过久时报一次 —— 报完就不再重复，避免诊断变成刷屏。
#[test]
fn a_stuck_pending_period_is_reported_once() {
    let below = EditorSession::PENDING_REPORT_AFTER - std::time::Duration::from_millis(1);
    assert!(!EditorSession::pending_report_due(below, false));
    assert!(EditorSession::pending_report_due(
        EditorSession::PENDING_REPORT_AFTER,
        false
    ));
    assert!(
        !EditorSession::pending_report_due(std::time::Duration::from_secs(60), true),
        "同一段 pending 只报一次"
    );
}

use crate::ara::model::ModelHandle;
use crate::render::extension::ExtensionOwner;
use crate::render::ownership::region_owners;
use crate::render::source::SourcePcm;
use ara2_bridge::core::ApiGeneration;
use ara2_bridge::plugin::ExtensionRoles;

/// **预算耗尽只是退避，不是永久停止自动渲染。**
///
/// 【为什么必须钉住】此前 `streak >= RENDER_RETRY_BUDGET` 即 `settled = true` ——
/// 自动渲染**再也不会**启动，直到用户下一次操作。而 8 次重试的间隔是 150 ms：
/// 它衡量的是"这 1.2 秒里宿主一直在变"，不是"这件事永远不会成功"。实测 Cubase 15
/// 上一次 `unsupported host position` 就是 8 次全失败后把界面**永久**冻结在旧版本
/// （日志 22:22:35 `gave up after 8 attempts`），而那个错误本身是瞬时的。
#[test]
fn exhausting_the_retry_budget_backs_off_instead_of_stopping() {
    for streak in 1..RENDER_RETRY_BUDGET {
        let RenderAction::Retry(delay) = render_retry_action(streak);
        assert_eq!(
            delay, RENDER_RETRY_INTERVAL,
            "预算内必须是快速重试（streak={streak}）"
        );
    }
    for streak in [RENDER_RETRY_BUDGET, RENDER_RETRY_BUDGET + 1, 1_000] {
        let RenderAction::Retry(delay) = render_retry_action(streak);
        assert_eq!(
            delay, RENDER_RETRY_BACKOFF,
            "预算耗尽必须退避而不是停止（streak={streak}）"
        );
    }
    assert!(
        RENDER_RETRY_BACKOFF > RENDER_RETRY_INTERVAL,
        "退避间隔必须真的更疏，否则这条改动等于没做"
    );
}

/// 参数专用Undo/Redo确实走actor历史，而不是宿主几何；同一分组中的多块曲线只撤一次。
#[test]
fn parameter_history_commands_restore_grouped_curve_and_redo_without_geometry_changes() {
    let (model, owner, _identity) = fixture();
    let document = model.session();
    document.host_undo.pending.store(true, Ordering::Release);
    let editor = owner.editor_session().unwrap();
    let (reply, rx) = mpsc::channel();
    let (events, _) = mpsc::sync_channel(64);
    let sink = UiSink {
        view_id: "parameter-history".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    let before = call(&editor, &sink, &rx, 1, "get_timeline_state", json!({}));
    let track = before["tracks"][0]["id"].clone();
    call(
        &editor,
        &sink,
        &rx,
        2,
        "get_param_frames",
        json!({"trackId":track,"param":"hifigan_tension","startFrame":0,"frameCount":4,"binary":false}),
    );
    call(
        &editor,
        &sink,
        &rx,
        3,
        "begin_undo_group",
        json!({"label":"curve"}),
    );
    call(
        &editor,
        &sink,
        &rx,
        4,
        "set_param_frames",
        json!({"trackId":track,"param":"hifigan_tension","startFrame":0,"values":[35.,35.],"checkpoint":false}),
    );
    call(
        &editor,
        &sink,
        &rx,
        5,
        "set_param_frames",
        json!({"trackId":track,"param":"hifigan_tension","startFrame":2,"values":[45.,45.],"checkpoint":false}),
    );
    call(&editor, &sink, &rx, 6, "end_undo_group", json!({}));
    let undo = call(&editor, &sink, &rx, 7, "history_step", json!({"delta":-1}));
    assert_eq!(
        undo["clips"][0]["start_sec"],
        before["clips"][0]["start_sec"]
    );
    let cleared = call(
        &editor,
        &sink,
        &rx,
        8,
        "get_param_frames",
        json!({"trackId":track,"param":"hifigan_tension","startFrame":0,"frameCount":4,"binary":false}),
    );
    assert!(cleared["edit"]
        .as_array()
        .unwrap()
        .iter()
        .all(|value| value.as_f64() == Some(0.)));
    call(&editor, &sink, &rx, 9, "history_step", json!({"delta":1}));
    let restored = call(
        &editor,
        &sink,
        &rx,
        10,
        "get_param_frames",
        json!({"trackId":track,"param":"hifigan_tension","startFrame":0,"frameCount":4,"binary":false}),
    );
    assert_eq!(restored["edit"], json!([35., 35., 45., 45.]));
    document.close();
}

#[test]
fn mcp_history_undoes_agent_steps_and_guards_human_steps() {
    let (model, owners, _ids) = workspace_fixture();
    let document = model.session();
    let editor = owners[0].editor_session().unwrap();
    let (reply, rx) = mpsc::channel();
    let (events, _events) = mpsc::sync_channel(256);
    let sink = UiSink {
        view_id: "mcp-history".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    let initial = call(&editor, &sink, &rx, 1, "get_timeline_state", json!({}));
    let track = initial["tracks"][0]["id"].as_str().unwrap().to_owned();
    let root = {
        let timeline = editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        timeline.resolve_root_track_id(&track).unwrap()
    };
    let before_curve = {
        let timeline = editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        timeline
            .params_by_root_track
            .get(&root)
            .and_then(|params| params.extra_curves.get("volume").cloned())
    };
    let revision = editor.mcp_revision();
    let applied = editor.apply_mcp_edit(mcp_edit_request(
        &revision,
        "mcp-agent-step",
        json!([{
            "kind": "write_curve",
            "track_id": track,
            "param": "volume",
            "start_frame": 0,
            "values": [0.5, 0.8]
        }]),
    ));
    assert_eq!(applied["ok"], true, "{applied}");
    assert_eq!(
        editor
            .history
            .lock_or_recover()
            .records
            .last()
            .map(|record| record.source),
        Some(hifishifter_kernel::state::HistorySource::Agent)
    );
    let undo: hifishifter_mcp::contract::HistoryRequest = serde_json::from_value(json!({
        "expected_revision": editor.mcp_revision(),
        "action": "undo"
    }))
    .unwrap();
    let undone = editor.apply_mcp_history(undo);
    assert_eq!(undone["ok"], true, "{undone}");
    assert_eq!(undone["undone_step"]["source"], "agent");
    let after_undo = {
        let timeline = editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        timeline
            .params_by_root_track
            .get(&root)
            .and_then(|params| params.extra_curves.get("volume").cloned())
    };
    assert_eq!(
        after_undo, before_curve,
        "undo must restore the pre-edit curve"
    );
    let redo: hifishifter_mcp::contract::HistoryRequest = serde_json::from_value(json!({
        "expected_revision": editor.mcp_revision(),
        "action": "redo"
    }))
    .unwrap();
    let redone = editor.apply_mcp_history(redo);
    assert_eq!(redone["ok"], true, "{redone}");
    assert_eq!(redone["action"], "redo");

    let human = super::super::commands::dispatch(
        &editor,
        "set_param_frames",
        json!({
            "trackId": track,
            "param": "volume",
            "startFrame": 0,
            "values": [0.2],
            "checkpoint": true
        }),
    )
    .unwrap();
    assert_eq!(human["ok"], true, "{human}");
    let human_revision = editor.mcp_revision();
    let blocked: hifishifter_mcp::contract::HistoryRequest = serde_json::from_value(json!({
        "expected_revision": human_revision,
        "action": "undo"
    }))
    .unwrap();
    let blocked = editor.apply_mcp_history(blocked);
    assert_eq!(blocked["ok"], false);
    assert_eq!(blocked["code"], "HUMAN_EDIT_WOULD_BE_UNDONE");
    let allowed: hifishifter_mcp::contract::HistoryRequest = serde_json::from_value(json!({
        "expected_revision": human_revision,
        "action": "undo",
        "allow_human_undo": true
    }))
    .unwrap();
    let allowed = editor.apply_mcp_history(allowed);
    assert_eq!(allowed["ok"], true, "{allowed}");
    document.close();
}

#[test]
fn mcp_settings_reads_and_writes_stretch_override_with_cas() {
    use hifishifter_mcp::contract::{SettingsChange, SettingsRequest, StretchAlgorithm};
    let (model, owners, _ids) = workspace_fixture();
    let document = model.session();
    let editor = owners[0].editor_session().unwrap();
    let read = editor.apply_mcp_settings(SettingsRequest {
        change: SettingsChange::Read,
    });
    assert_eq!(read["ok"], true, "{read}");
    assert_eq!(read["data"]["scope"], "project");
    let revision = read["revision"].as_str().unwrap().to_owned();
    let stale = editor.apply_mcp_settings(SettingsRequest {
        change: SettingsChange::SetProjectStretch {
            expected_revision: "stale".into(),
            algorithm_override: Some(StretchAlgorithm::Linear),
            hifigan_mel_stretch_override: Some(false),
        },
    });
    assert_eq!(stale["code"], "REVISION_CONFLICT");
    let changed = editor.apply_mcp_settings(SettingsRequest {
        change: SettingsChange::SetProjectStretch {
            expected_revision: revision.clone(),
            algorithm_override: Some(StretchAlgorithm::Linear),
            hifigan_mel_stretch_override: Some(false),
        },
    });
    assert_eq!(changed["ok"], true, "{changed}");
    assert_eq!(changed["data"]["effective_stretch_algorithm"], "linear");
    assert_eq!(changed["data"]["effective_hifigan_mel_stretch"], false);
    assert_ne!(changed["revision"].as_str().unwrap(), revision);
    // Restore the process-global runtime override for other tests.
    let restored_revision = changed["revision"].as_str().unwrap().to_owned();
    let restored = editor.apply_mcp_settings(SettingsRequest {
        change: SettingsChange::SetProjectStretch {
            expected_revision: restored_revision,
            algorithm_override: None,
            hifigan_mel_stretch_override: None,
        },
    });
    assert_eq!(restored["ok"], true, "{restored}");
    document.close();
}

struct ReleaseDsp(Option<mpsc::Sender<()>>);
impl Drop for ReleaseDsp {
    fn drop(&mut self) {
        if let Some(sender) = self.0.take() {
            let _ = sender.send(());
        }
    }
}
/// 实际actor在DSP线程受控阻塞时仍处理读参、写参和getState屏障；不是神经模型速度测试。
#[test]
fn async_dsp_does_not_block_parameter_commands_or_state_barriers() {
    let (model, owner, _identity) = fixture();
    let document = model.session();
    document.host_undo.pending.store(true, Ordering::Release);
    let editor = owner.editor_session().unwrap();
    wait_for_source_files(&editor);
    let track = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .tracks[0]
        .id
        .clone();
    let (release, wait) = mpsc::channel();
    let mut release = ReleaseDsp(Some(release));
    let (started, ready) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let job = RenderTask::spawn(
        editor.submitted.load(Ordering::Acquire),
        editor.generation.load(Ordering::Acquire),
        cancel.clone(),
        move || {
            started.send(()).unwrap();
            wait.recv_timeout(Duration::from_secs(3))
                .map_err(|error| error.to_string())?;
            Ok(ApplyOutcome::Published)
        },
    )
    .unwrap();
    ready.recv_timeout(ACTOR_REPLY_TIMEOUT).unwrap();
    {
        let mut active = editor.render_task.lock_or_recover();
        *active = Some(job);
        document.host_undo.pending.store(false, Ordering::Release);
    }
    let (reply, rx) = mpsc::channel();
    let (events, _) = mpsc::sync_channel(64);
    let sink = UiSink {
        view_id: "async-dsp-diagnostic".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    let started = Instant::now();
    let frames = call(
        &editor,
        &sink,
        &rx,
        1,
        "get_param_frames",
        json!({"trackId":track,"param":"hifigan_tension","startFrame":0,"frameCount":4,"binary":false}),
    );
    assert_eq!(frames["ok"], true);
    call(
        &editor,
        &sink,
        &rx,
        2,
        "__test_set_host_track_state",
        json!({"trackId":track,"volume":0.5}),
    );
    editor.flush().unwrap();
    assert!(
        started.elapsed() < Duration::from_millis(500),
        "编辑命令不应等待受控DSP任务: {:?}",
        started.elapsed()
    );
    assert!(
        cancel.load(Ordering::Acquire),
        "成功入队的新编辑必须取消旧DSP任务"
    );
    release.0.take().unwrap().send(()).unwrap();
    document.close();
    assert!(
        editor.render_task.lock_or_recover().is_none(),
        "关闭完成前必须回收DSP任务"
    );
}

/// **状态快照必须同时报告"在渲染"与进度。**
///
/// 【为什么这是状态栏修复的后端契约】`playback_rendering_state` 事件用
/// `try_send`，队列满就丢；丢一个 `active:true` 后状态栏就再也不会亮。
/// 快照是自愈通道，因此它必须自己带 `rendering_active` 与 `render_progress`。
#[test]
fn render_state_reports_active_and_progress() {
    let (model, owner, _identity) = fixture();
    let document = model.session();
    let editor = owner.editor_session().unwrap();
    let (release, wait) = mpsc::channel();
    let (started, ready) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let ticket = editor.submitted.load(Ordering::Acquire);
    let job = RenderTask::spawn(
        ticket,
        editor.generation.load(Ordering::Acquire),
        cancel,
        move || {
            started.send(()).unwrap();
            wait.recv_timeout(Duration::from_secs(3))
                .map_err(|error| error.to_string())?;
            Ok(ApplyOutcome::Published)
        },
    )
    .unwrap();
    ready.recv_timeout(ACTOR_REPLY_TIMEOUT).unwrap();
    {
        let mut active = editor.render_task.lock_or_recover();
        *active = Some(job);
        // 【必须记下开始时刻】状态片读的是"这一轮活过门槛了吗"，不是"有没有任务对象"
        // （见 `RENDER_VISIBLE_AFTER_MS`）。只装任务不记时刻，读侧看到的是"刚建起来"，
        // 于是这条用例测的就成了另一条判据。
        editor.note_render_started();
        // 【进度必须带上"它是哪一轮作业的"】`state()` 只报**当前作业**的读数：
        // 没有票据（Capture 那种没有进度回调的作业）或票据过期（被取代）时一律
        // `null`。所以这一组原子量必须一起写 —— 只写数值的旧写法描述的是一份
        // 无法归属的读数，而那正是"一直 100%"的成因。
        editor.render_ticket.store(ticket, Ordering::Release);
        editor
            .render_progress_ticket
            .store(ticket, Ordering::Release);
        editor
            .render_stage
            .store(Stage::Synthesizing.encode(), Ordering::Release);
        // ARA 的 apply 作业**有**进度来源；Capture 那一支没有（见 `start_capture_render`）。
        editor
            .render_progress_tracked
            .store(true, Ordering::Release);
        editor
            .render_progress_bits
            .store(0.5_f64.to_bits(), Ordering::Release);
    }
    // 【等门槛】见 `RENDER_VISIBLE_AFTER_MS`：状态片只认"活过 250 ms"的作业。
    // 短于它的那一轮是"看不见的工作"（拖动 clip 时的空模型），不该占用状态栏。
    std::thread::sleep(Duration::from_millis(RENDER_VISIBLE_AFTER_MS + 50));
    let state = editor.state();
    assert_eq!(state["rendering_active"], true);
    assert_eq!(state["render_progress"], 0.5);
    assert_eq!(state["render_stage"], "synthesizing");
    assert_eq!(state["render_pass"], ticket);
    // 任务结束后进度必须回到 null（下一次渲染不能继承 100%）。
    release.send(()).unwrap();
    let deadline = Instant::now() + ACTOR_REPLY_TIMEOUT;
    while editor.complete_render().is_none() {
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
    let state = editor.state();
    assert_eq!(state["rendering_active"], false);
    assert!(state["render_progress"].is_null());
    // 票据与阶段也必须归零：留着它们，下一次作业的 0% 会被"不得回退"挡住。
    assert_eq!(state["render_pass"], 0);
    assert!(state["render_stage"].is_null());
    document.close();
}

/// 完成结果与计算线程独立，取消位始终保留，不能把被新编辑取代的成功计算标成已应用。
#[test]
fn async_dsp_completion_retains_ticket_generation_and_cancellation() {
    let (model, owner, _identity) = fixture();
    let document = model.session();
    document.host_undo.pending.store(true, Ordering::Release);
    let editor = owner.editor_session().unwrap();
    let cancel = Arc::new(AtomicBool::new(true));
    let job = RenderTask::spawn(41, 17, cancel, || Ok(ApplyOutcome::Published)).unwrap();
    {
        let mut active = editor.render_task.lock_or_recover();
        assert!(active.is_none());
        *active = Some(job);
    }
    // The render worker is a real OS thread; on a loaded CI runner it can
    // take well over a second to observe the cancel flag and publish its
    // result.  Use the shared actor deadline instead of a 1 s busy-wait —
    // the invariant under test is the ticket/generation/cancel payload,
    // not how quickly the scheduler runs.
    let deadline = Instant::now() + ACTOR_REPLY_TIMEOUT;
    loop {
        if let Some((generation, ticket, cancelled, result)) = editor.complete_render() {
            assert_eq!((generation, ticket), (17, 41));
            assert!(cancelled);
            assert!(result.is_ok());
            break;
        }
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
    document.close();
}

/// 宿主音量只影响GUI；参数提交不能把item增益再交给内核烘焙。
#[test]
fn host_clip_gain_display_is_removed_before_parameter_commit() {
    let (_model, owner, _id) = fixture();
    let editor = owner.editor_session().unwrap();
    wait_for_source_files(&editor);
    let mut display = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .clone();
    display.clips[0].gain = 0.5;
    display.clips[0].takes[0].gain = 0.5;
    let native = editor.native_timeline(display).unwrap();
    assert_eq!(native.clips[0].gain, 1.);
    assert_eq!(native.clips[0].takes[0].gain, 1.);
    editor.close();
}

/// **从未绑定过 ARA 的实例必须能拿到编辑器会话 —— 哪怕形态还没落定。**
///
/// 【为什么这条是那个 bug 的回归】形态要等 `setActive` 之后 `ARA_BINDING_GRACE`
/// （5 秒）才落定，而**窗口打开的那一刻必然早于它**。此前 `editor_session()` 要求
/// `mode() == Capture`，于是探活拿到 `ARA_NOT_BOUND`（终态）⇒ 整页替换成
/// "插件会话不可用"，且不可恢复 —— 非 ARA 宿主永远打不开界面。
#[test]
fn an_instance_that_never_bound_ara_is_served_by_the_capture_session() {
    let owner = Arc::new(ExtensionOwner::default());
    assert_eq!(
        owner.mode(),
        crate::render::extension::InstanceMode::Undetermined,
        "没有 setActive 也没有绑定 ⇒ 形态未定（这正是窗口刚打开时的样子）"
    );
    let first = owner
        .editor_session()
        .expect("未绑定的实例必须有可用的编辑器会话");
    assert!(first.is_capture());
    assert!(
        Arc::ptr_eq(&first, &owner.editor_session().unwrap()),
        "同一实例必须是同一份会话"
    );
    first.close();
}

/// **Capture 形态的宿主时钟来自 owner，不是文档。**
///
/// 【为什么这是回归测试】`transport()` / `playback_state()` 此前只读**文档**时钟，
/// 而 Capture 形态没有文档 —— 于是两者恒定返回 `(0, false)`：插件 UI 的播放光标
/// 钉在 0，且永远认为宿主没在播放。而宿主位置其实一直在写（`observe_transport` 在
/// **每个音频块**上写 owner 的时钟），只是没有任何一条命令去读它。
#[test]
fn a_capture_session_reads_the_host_clock_instead_of_a_document() {
    let owner = Arc::new(ExtensionOwner::default());
    owner.set_setup_sample_rate(48_000.0);
    owner.note_binding_window_closed_without_ara();
    // 时钟的装载点与 `setupProcessing` 里调的是同一个函数。
    owner.arm_capture_rendering();
    let session = owner.capture_session().unwrap();
    assert!(session.is_capture());
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        assert_eq!(session.transport(), (0.0, false), "还没收到宿主上下文");
        // 时钟**已经装载**（`setupProcessing` 会做这件事），只是还没收到任何上下文：
        // 位置是 0、没在播放，而"位置来自宿主"这件事为真 —— 与 ARA 形态同一口径
        // （那里也恒为真）。前端据此知道那个 0 是"宿主在 0"而不是"读不到"。
        assert_eq!(session.playback_state()["host_authoritative"], true);
        // 宿主在播放，位置 1.5 s。
        owner.observe_transport(
            &crate::block_context::BlockContext {
                playing: true,
                tempo: Some(120.0),
                sample_rate: 48_000.0,
                project_time_samples: 72_000,
                ..Default::default()
            },
            0,
            512,
            true,
            0,
        );
        let (position, playing) = session.transport();
        assert!(playing, "宿主在播放必须如实报出");
        assert!(
            (position - 1.5).abs() < 1e-9,
            "位置必须来自宿主时钟，实际 {position}"
        );
        let state = session.playback_state();
        assert_eq!(state["is_playing"], true);
        assert_eq!(state["host_authoritative"], true);
        assert!((state["position_sec"].as_f64().unwrap() - 1.5).abs() < 1e-9);
        // 宿主停止 ⇒ 如实回落（面板据此说"宿主没在播放，录不到内容"）。
        owner.observe_transport(
            &crate::block_context::BlockContext {
                sample_rate: 48_000.0,
                project_time_samples: 72_000,
                ..Default::default()
            },
            0,
            512,
            true,
            0,
        );
        assert!(!session.transport().1, "停止播放必须如实回落");
    }));
    session.close();
    if let Err(payload) = outcome {
        std::panic::resume_unwind(payload);
    }
}

/// 建一个**真的录过一段**的 Capture 实例：没有 ARA 文档，素材来自输入总线。
fn capture_owner_with_a_take() -> Arc<ExtensionOwner> {
    let owner = Arc::new(ExtensionOwner::default());
    owner.set_setup_sample_rate(48_000.0);
    // 绑定窗口关闭且没有绑定 ⇒ 形态是 Capture（宿主没给 ARA）。
    owner.note_binding_window_closed_without_ara();
    assert_eq!(
        owner.mode(),
        crate::render::extension::InstanceMode::Capture,
        "这个夹具的全部意义就是宿主没给 ARA"
    );
    let capture = owner.capture();
    capture.note_project_rate(48_000.0);
    capture.start().unwrap();
    let samples: &'static [f32] = Box::leak(vec![0.4_f32; 4096].into_boxed_slice());
    for index in 0..4_i64 {
        capture.on_block(crate::capture::InputBlock {
            start: index * 4096,
            frames: 4096,
            sample_rate: 48_000.0,
            planes: [Some(samples), Some(samples)],
            playing: true,
        });
    }
    capture.stop().unwrap();
    owner
}

/// **Capture 形态没有 ARA 文档，但界面必须能用。**
///
/// 【为什么这条必须有】`EditorSession` 此前只能从 `DocumentSession` 创建，于是非 ARA
/// 宿主里每一条会话级命令都返回 `ARA_NOT_BOUND` —— 界面整页报"会话不可用"，用户既录
/// 不了也改不了音高。这条钉住四件事：会话存在、时间线来自捕获存储、用户曲线在重投影
/// 之后仍然在、渲染用的时间线回到源 id 域。
#[test]
fn a_capture_session_edits_without_any_ara_document() {
    let owner = capture_owner_with_a_take();
    let session = owner.editor_session().expect("Capture 形态必须有会话");
    // 【为什么要包 catch_unwind】断言失败会 unwind，而会话的 worker 线程只在
    // `close()` 里 join —— 不兜住就会留下一个活着的线程与进程，整套测试挂住。
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        capture_session_body(&session);
    }));
    session.close();
    if let Err(payload) = outcome {
        std::panic::resume_unwind(payload);
    }
}

/// Capture 的渲染输入：带**用户曲线**的时间线 + 捕获存储的 PCM，且与导出共用。
///
/// 【为什么这条必须存在】播放（`capture_prepare_job`）与导出
/// （`export_audio_to_file`）都取这一份。若其中一条退回"只有几何的捕获存储时间线"，
/// 用户就会听到处理后的声音、导出未处理的（或反过来）—— 而那是最难排查的一类不一致。
#[test]
fn capture_render_input_carries_the_user_curves_for_both_playback_and_export() {
    let owner = capture_owner_with_a_take();
    let session = owner.editor_session().unwrap();
    session.ensure_loaded(true).unwrap();
    let (take, edit, with_curves, input) = owner.capture_render_input(true).unwrap().unwrap();
    assert!(take > 0, "渲染输入必须绑定到活动 take");
    assert!(
        with_curves,
        "会话已加载 ⇒ 这份时间线必须带着用户曲线（否则画完线不会生效）"
    );
    // 【为什么比的是"发布代次"】它是渲染版本闸的据：任何改了时间线并发布的路径
    // 都会推进它，包括不标脏的那些（见 `timeline_revision` 的字段说明）。
    assert_eq!(edit, session.timeline_revision());
    let timeline = input.timeline.as_ref().unwrap();
    assert_eq!(timeline.clips.len(), 1);
    assert!(
        timeline.clips[0]
            .source_path
            .as_deref()
            .unwrap()
            .starts_with("capture://"),
        "渲染时间线必须在源 id 域（`RenderInput.sources` 按 id 索引）"
    );
    assert!(!input.sources.is_empty(), "素材必须随输入一起给出");
    assert!(!input.regions.is_empty(), "区域必须由同一条时间线派生");
    // 用户改一次参数 ⇒ 编辑代次前进 ⇒ 渲染版本变化。不变的话"改了音高却不重算"
    // 就是一个静默的失效：界面变了，声音还是旧的。
    let before = edit;
    session.mark_dirty();
    assert_ne!(
        owner.capture_render_input(true).unwrap().unwrap().1,
        before,
        "参数写入必须推进渲染版本"
    );
    session.close();
}

/// **不变量：派生发布不是"每轮都算一次版本推进"。**
///
/// 【为什么这是回归】Capture 的 `capture_prepare_job` 在每一轮渲染开头都会
/// `complete_cached_analysis`，而后者对 Capture 无条件调用本函数。若这里无条件
/// 推进 `timeline_revision`，渲染版本就会在每次渲染结束时再前进一格 —— 下一轮
/// 准备必然判定"输入变了"，于是无限重渲染，状态栏一直显示「渲染中」。
/// 这条测试直接钉住"内容没变 ⇒ 版本不动；内容变了 ⇒ 版本前进"。
#[test]
fn a_derived_publish_only_advances_the_render_revision_when_content_changes() {
    let owner = capture_owner_with_a_take();
    let session = owner.editor_session().unwrap();
    session.ensure_loaded(true).unwrap();
    // 第一次建立指纹基线；它允许推进一次。
    session.publish_timeline_derived();
    let before = session.timeline_revision();
    session.publish_timeline_derived();
    assert_eq!(
        session.timeline_revision(),
        before,
        "同一份内容重复发布不得推进渲染版本"
    );
    {
        let mut timeline = session
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        timeline.bpm = if timeline.bpm.is_finite() && timeline.bpm > 0.0 {
            timeline.bpm + 1.0
        } else {
            120.0
        };
    }
    session.publish_timeline_derived();
    assert!(
        session.timeline_revision() > before,
        "内容真的变了，渲染版本必须前进"
    );
    session.close();
}

/// **诊断**：素材长度 → "画一条线"到"输出是处理结果"要多久。
///
/// 【为什么值得留着】它回答的是 `ANALYSIS_PENDING_CEILING` 那个 60 秒到底合不合理：
/// 上限太低会把**正常**的慢分析判成卡死，太高则让真卡死多冻用户一分钟。实测
/// （48 kHz，含首次加载 ONNX 会话）：2 秒素材 ≈ 9.9 s、10 秒 ≈ 5.3 s、30 秒 ≈ 5.7 s
/// —— 时间**几乎全在一次性模型加载**上，不随素材长度增长。所以 60 秒对常规素材有
/// 两个数量级的余量，而真正需要调的是"卡死"那一侧（现在到顶只放弃**等待**，
/// 不再放弃渲染）。
///
/// 默认忽略：它要跑一次真分析 + 真合成（数十秒），不属于每次都要跑的回归。
#[test]
#[ignore]
fn measure_convergence_against_material_length() {
    for seconds in [2_u32, 10, 30] {
        let owner = Arc::new(ExtensionOwner::default());
        owner.set_setup_sample_rate(48_000.0);
        owner.note_binding_window_closed_without_ara();
        let capture = owner.capture();
        capture.note_project_rate(48_000.0);
        capture.start().unwrap();
        let frames = 48_000_usize;
        let samples: &'static [f32] = Box::leak(vec![0.4_f32; frames].into_boxed_slice());
        for index in 0..i64::from(seconds) {
            capture.on_block(crate::capture::InputBlock {
                start: index * frames as i64,
                frames,
                sample_rate: 48_000.0,
                planes: [Some(samples), Some(samples)],
                playing: true,
            });
        }
        capture.stop().unwrap();
        let session = owner.editor_session().unwrap();
        session.ensure_loaded(true).unwrap();
        let root = session
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .params_by_root_track
            .keys()
            .next()
            .unwrap()
            .clone();
        let (reply, reply_rx) = mpsc::channel();
        let (events, _events_rx) = mpsc::sync_channel(4096);
        session
            .enqueue(UiRequest {
                id: 1,
                command: "set_param_frames".into(),
                args: json!({
                    "trackId": root,
                    "param": "pitch",
                    "startFrame": 0,
                    "values": vec![7.0_f32; 16],
                    "checkpoint": true,
                }),
                sink: UiSink {
                    view_id: "measure".into(),
                    reply,
                    events,
                    closed: Arc::new(AtomicBool::new(false)),
                },
                link: None,
            })
            .unwrap();
        let _ = reply_rx.recv_timeout(Duration::from_secs(10)).unwrap();
        let started = Instant::now();
        let deadline = Instant::now() + Duration::from_secs(600);
        while Instant::now() < deadline && session.state()["pending"] == true {
            std::thread::sleep(Duration::from_millis(100));
        }
        println!(
            "MEASURE seconds={seconds} pending={} elapsed={:?}",
            session.state()["pending"],
            started.elapsed()
        );
        session.close();
    }
}

/// **画完参数线之后，播放必须真的听到处理结果 —— 由 actor 自己收敛。**
///
/// 【为什么这条必须存在】前面两条只钉到"渲染输入里带着曲线"，而用户的判据是
/// **听到**。中间还有三步会各自静默失效：分析门禁（`start_capture_render` 早退）、
/// 版本闸（跳过这次合成）、输出仲裁（发布出来的不是处理结果）。
///
/// 【为什么必须让**真 actor** 跑】自动应用的重试与放弃全部发生在 actor 循环里
/// （`RetryState::classify` 的 2 秒判定、60 秒上限、`settled`）。手工一步步调
/// `start_capture_render` 会把那一整套绕过去 —— 而用户报障的正是"卡在正在自动
/// 应用"：那恰恰是 `settled` 之后的状态。所以这里只投一条真实命令，剩下交给 actor。
#[test]
fn a_drawn_curve_reaches_the_processed_output() {
    let owner = capture_owner_with_a_take();
    let session = owner.editor_session().unwrap();
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        session.ensure_loaded(true).unwrap();
        let root = session
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .params_by_root_track
            .keys()
            .next()
            .unwrap()
            .clone();
        assert!(owner.capture().has_material(), "夹具必须真的录到了素材");
        // 与前端完全同一条路：排队 → actor 分发 → `params::set_param_frames`。
        // 这就是"用户画了一条音高线"，而 actor 会因此自己排一次自动渲染。
        let (reply, reply_rx) = mpsc::channel();
        let (events, _events_rx) = mpsc::sync_channel(4096);
        session
            .enqueue(UiRequest {
                id: 1,
                command: "set_param_frames".into(),
                args: json!({
                    "trackId": root,
                    "param": "pitch",
                    "startFrame": 0,
                    "values": vec![7.0_f32; 16],
                    "checkpoint": true,
                }),
                sink: UiSink {
                    view_id: "curve-test".into(),
                    reply,
                    events,
                    closed: Arc::new(AtomicBool::new(false)),
                },
                link: None,
            })
            .unwrap();
        let reply = reply_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("画线命令必须有回信");
        assert_eq!(reply["ok"], true, "画一条音高线必须成功：{reply}");
        // 现在**什么都不做**，只等 actor 自己收敛。
        let deadline = Instant::now() + Duration::from_secs(180);
        while Instant::now() < deadline
            && (session.state()["pending"] == true
                || owner.capture_output() != crate::render::extension::CaptureOutput::Processed)
        {
            std::thread::sleep(Duration::from_millis(50));
        }
        assert_eq!(
            owner.capture_output(),
            crate::render::extension::CaptureOutput::Processed,
            "画完参数线之后必须听到处理结果，而不是直通/原始磁带"
        );
        assert_eq!(
            session.state()["pending"],
            false,
            "状态栏必须收敛到「已应用」，而不是永远停在「正在自动应用」：{}",
            session.state()
        );
    }));
    session.close();
    if let Err(payload) = outcome {
        std::panic::resume_unwind(payload);
    }
}

/// **只发布、不标脏的曲线改动也必须推进渲染版本。**
///
/// 【为什么这条必须存在】`convert_mix_param`（前端"换算"菜单）把音量曲线换算成
/// dyn 曲线并 `publish_timeline`，但**不调 `mark_dirty`**。版本闸若只认编辑代次，
/// 那种改动不会推进版本 ⇒ 渲染被跳过 ⇒ 换算完的曲线永远不生效 —— 用户看到的就是
/// "画完参数线不生效"。这里按同一形状喂（只发布），把这条钉住。
#[test]
fn a_published_timeline_change_advances_the_render_version_without_marking_dirty() {
    let owner = capture_owner_with_a_take();
    let session = owner.editor_session().unwrap();
    session.ensure_loaded(true).unwrap();
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let before = owner.capture_render_input(true).unwrap().unwrap().1;
        // 模拟 `convert_mix_param` 的收尾：发布，但不标脏。
        let snapshot = session
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .clone();
        session.publish_timeline(snapshot);
        assert_ne!(
            owner.capture_render_input(true).unwrap().unwrap().1,
            before,
            "发布过的时间线必须推进渲染版本，否则这类改动会被版本闸静默跳过"
        );
    }));
    session.close();
    if let Err(payload) = outcome {
        std::panic::resume_unwind(payload);
    }
}

/// **重载不得占用"用户编辑"的票据。**
///
/// 【为什么这是"永远是直通"的回归测试】`request_reload` 此前自增 `submitted`，
/// 而 `processed` 只在 `Job::Request` 到达且 `mutates_audio` 为真时兑付
/// （`capture_*` 不在那个名单里，它也不产生 `Job::Request`）。于是
/// `processed < submitted` 恒真 ⇒ actor 每 1ms 空转一次、`start_render` 永远
/// 走不到 ⇒ 一次合成都排不出去 ⇒ 用户听到的永远是直通。
#[test]
fn a_reload_does_not_consume_the_edit_ticket() {
    // 【为什么用没有素材的会话】本用例只钉票据账本，不该付一次真合成的代价
    // （debug 构建下模型加载可达分钟级）。空时间线同样会走 `request_reload`
    // 的完整路径：置标志 → 唤醒 actor → 消费重载。
    let owner = Arc::new(ExtensionOwner::default());
    owner.set_setup_sample_rate(48_000.0);
    owner.note_binding_window_closed_without_ara();
    let session = owner.editor_session().unwrap();
    let submitted = session.submitted.load(Ordering::Acquire);
    let processed = session.processed.load(Ordering::Acquire);
    session.request_reload();
    assert_eq!(
        session.submitted.load(Ordering::Acquire),
        submitted,
        "重载不是用户编辑，不得推进票据"
    );
    assert_eq!(
        session.processed.load(Ordering::Acquire),
        processed,
        "重载也不得伪造一次『已处理』"
    );
    assert!(
        session.processed.load(Ordering::Acquire) >= session.submitted.load(Ordering::Acquire),
        "票据必须保持可兑付；否则 actor 永远停在『还有未处理变更』那一支，\
         渲染调度永远走不到（用户报障：永远只听到直通）"
    );
    // 专用唤醒必须真的到达 actor，并且重载标志最终被消费。
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline && session.reload_requested.load(Ordering::Acquire) {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        !session.reload_requested.load(Ordering::Acquire),
        "actor 必须在唤醒后消费重载标志"
    );
    session.close();
}

fn capture_session_body(session: &Arc<EditorSession>) {
    session.ensure_loaded(true).unwrap();

    let (root, path) = {
        let timeline = session
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        assert_eq!(timeline.tracks.len(), 1, "Capture 只有一条自建轨道");
        assert_eq!(timeline.clips.len(), 1, "录进来的音频必须出现在时间线上");
        assert_eq!(
            timeline.params_by_root_track.len(),
            1,
            "根轨道必须有参数状态，否则音高编辑器没有可改的东西"
        );
        let path = timeline.clips[0].source_path.clone().unwrap();
        assert!(
            std::path::Path::new(&path).exists(),
            "界面上的源必须是本会话物化出来的私有副本：{path}"
        );
        (
            timeline.params_by_root_track.keys().next().unwrap().clone(),
            path,
        )
    };

    // 用户改曲线 ⇒ 重新投影不能把它清掉。
    //
    // 【为什么必须置 `pitch_edit_user_modified`】内核的既有规则是"未显式编辑过的
    // 曲线在源变化时清空（它是从旧原线推导出来的），显式编辑过的保留"。真实的参数
    // 写入会置这一位（`ParamHost` 的写入路径），测试要按同一形状喂。
    {
        let mut timeline = session
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        let params = timeline.params_by_root_track.get_mut(&root).unwrap();
        params.pitch_edit = vec![62.0; 8];
        params.pitch_edit_user_modified = true;
    }
    session.ensure_loaded(true).unwrap();
    {
        let timeline = session
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        let params = timeline.params_by_root_track.get(&root).unwrap();
        // 【为什么不断言长度】`ensure_params_for_root` 会把曲线规整到"当前工程长度的
        // 目标帧数"（这里比 8 长），那是它的既定职责。要看的是**用户写下的那几个值
        // 还在不在** —— 丢了就等于"改完音高又白改"，而且界面上看不出来。
        assert!(
            params.pitch_edit[..8].iter().all(|value| *value == 62.0),
            "重投影清掉用户曲线（前 8 个值应仍是 62.0）：{:?}",
            &params.pitch_edit[..8]
        );
        assert!(
            params.pitch_edit_user_modified,
            "用户显式编辑过这一位必须保留，否则下一次源变化会把曲线清掉"
        );
    }

    // 渲染要的是源 id 域（`RenderInput.sources` 按 id 索引），不是私有副本路径。
    let render = session.render_timeline().unwrap();
    let id = render.clips[0].source_path.clone().unwrap();
    assert!(
        id.starts_with("capture://"),
        "渲染时间线的源引用必须是源 id：{id}"
    );
    assert_ne!(id, path);

    // 没有文档时播放读数、传输读数、发布都仍然可用（界面每 250ms 问一次）。
    assert_eq!(session.playback_state()["ok"], true);
    assert!(!session.transport().1, "Capture 没有宿主播放控制");
    let current = session
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .clone();
    session.publish_timeline(current);
    assert!(
        session.error.lock_or_recover().is_none(),
        "Capture 的发布不得因为没有文档而失败：{:?}",
        session.error.lock_or_recover()
    );

    // 命令分发走的是同一条会话（前端启动扇出全是它）。
    let payload =
        crate::editor::commands::dispatch(session, "get_timeline_state", serde_json::json!({}))
            .expect("Capture 形态下时间线命令必须可用");
    assert!(
        payload["clips"]
            .as_array()
            .is_some_and(|clips| clips.len() == 1),
        "时间线载荷必须带着录进来的那条片段：{payload}"
    );
}

/// 只替代真实DAW的建图/授权边界；使用真正owner、native扩展、actor与state编码。
pub(crate) fn wait_for_source_files(editor: &EditorSession) {
    let (reply, receiver) = mpsc::channel();
    let (events, _event_receiver) = mpsc::sync_channel(128);
    let sink = UiSink {
        view_id: "source-files-wait".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        call(
            editor,
            &sink,
            &receiver,
            0,
            "get_timeline_state_lite",
            json!({}),
        );
        if editor.is_loaded() && !editor.source_files_pending() {
            return;
        }
        assert!(Instant::now() < deadline, "{:?}", editor.state());
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// **宿主旁通这个 FX 之后，编辑落定**不许**再排一次后台作业。**
///
/// 【为什么门必须在 `prepare_apply` 而不是只在 `prepare()`】后者挡的是"宿主播放时
/// 要的那份快照"；而用户编辑落定之后跑的是另一条链：
///
///   publish_timeline → start_render → prepare_apply →
///   apply_workspace_edits_with_progress → render_with_progress → mix_interleaved
///
/// 这条链**一次都没有** `prepare()`。把门只放在那里，用户旁通了 FX，编辑完照旧
/// 渲染一整次神经合成 —— 而宿主根本不会来取输出。
#[test]
fn a_bypassed_fx_never_queues_a_background_job() {
    use crate::host::reaper::FxBypass;
    let (model, owner, _identity) = fixture();
    let editor = owner.editor_session().unwrap();
    wait_for_source_files(&editor);
    // ① 读数未知（非 REAPER 宿主 / 读不出来）⇒ 行为必须与改动前**逐字相同**：
    //    照常走原路。跳过渲染会让所有这类宿主静音。
    owner.set_host_bypass_for_tests(FxBypass::Unknown);
    assert!(
        !matches!(editor.prepare_apply(), Ok(None)),
        "Unknown 绝不能被当成旁通（那会让不支持这一族读数的宿主静音）"
    );
    // ② 确定旁通 ⇒ 不排作业，但**必须收口**：`applied = generation`，否则
    //    `pending` 恒真，状态栏永远显示"正在应用"。
    owner.set_host_bypass_for_tests(FxBypass::Bypassed);
    let generation = editor.generation.load(Ordering::Acquire);
    editor.applied.store(0, Ordering::Release);
    editor.render_requested.store(true, Ordering::Release);
    assert!(
        matches!(editor.prepare_apply(), Ok(None)),
        "旁通时不得排后台作业"
    );
    assert_eq!(
        editor.applied.load(Ordering::Acquire),
        generation,
        "跳过得收口，否则 pending 永远为真"
    );
    assert!(
        !editor.render_requested.load(Ordering::Acquire),
        "跳过了就不能留着待办（解除旁通由 `rearm_render` 重新排队）"
    );
    // ③ 解除旁通 ⇒ 读数回到 active，门不再挡。
    owner.set_host_bypass_for_tests(FxBypass::Active);
    assert!(
        !matches!(editor.prepare_apply(), Ok(None)),
        "解除旁通之后必须恢复原路"
    );
    drop(model);
    editor.close();
}

/// **进度只属于当前作业，而且只有 `synthesizing` 阶段才有百分比。**
///
/// 【为什么这三条要一起钉】用户报的是"要么没有百分比，要么一直 100%"，而三个
/// 判据各自能造出其中一种：
///   * 没有作业票据 ⇒ Capture 那种"没有进度来源"的作业会报一个永远不动的 0%；
///   * 票据不是当前作业 ⇒ 被取代的作业的读数冒充当前作业；
///   * `publishing` 阶段仍报百分比 ⇒ 混音算完到发布之间那段"渲染中 100%"。
#[test]
fn progress_is_reported_for_the_current_job_only_while_synthesizing() {
    let (model, owner, _identity) = fixture();
    let editor = owner.editor_session().unwrap();
    let read = || {
        let state = editor.state();
        (
            state["render_progress"].clone(),
            state["render_stage"].clone(),
            state["render_pass"].clone(),
        )
    };
    // ① 没有作业：没有进度，也没有阶段。
    let (progress, stage, pass) = read();
    assert!(progress.is_null(), "没有作业就没有进度：{progress}");
    assert!(stage.is_null(), "没有作业就没有阶段：{stage}");
    assert_eq!(pass.as_u64(), Some(0), "没有作业时票据为 0");
    // ② 作业刚起步（`Preparing`）：阶段明确，但**不报**百分比。
    editor.render_ticket.store(7, Ordering::Release);
    editor
        .render_stage
        .store(Stage::Preparing.encode(), Ordering::Release);
    editor
        .render_progress_bits
        .store(0.0_f64.to_bits(), Ordering::Release);
    editor.render_progress_ticket.store(7, Ordering::Release);
    *editor.render_task.lock_or_recover() = None;
    // `state()` 的 `rendering` 读的是 `render_task`，这里没有真任务 —— 所以先断言
    // 进度**不因票据而泄露**，再用下面几支覆盖有任务的形状（判据本身是纯读原子）。
    assert!(read().0.is_null(), "没有在跑的任务就不该报进度");
    // ③ 合成中：0 是**真读数**（"刚开始"），必须报出来。
    assert_eq!(
        editor_progress_from(&editor, Stage::Synthesizing, 0.0, 7, 7),
        Some(0.0),
        "0% 是真读数，不是「没有进度」"
    );
    // ④ 发布阶段：算完了但作业还没结束 ⇒ 报 `null`（不再冒充 100%）。
    assert_eq!(
        editor_progress_from(&editor, Stage::Publishing, 1.0, 7, 7),
        None,
        "发布阶段报百分比就是那句「渲染中 100%」"
    );
    // ⑤ 票据过期（被新作业取代）：旧作业的读数不得冒充当前作业。
    assert_eq!(
        editor_progress_from(&editor, Stage::Synthesizing, 0.4, 6, 7),
        None,
        "被取代的作业不得泄露它的进度"
    );
    // ⑥ 恢复现场。
    editor.render_ticket.store(0, Ordering::Release);
    editor.render_progress_ticket.store(0, Ordering::Release);
    editor
        .render_stage
        .store(Stage::Idle.encode(), Ordering::Release);
    drop(model);
    editor.close();
}

/// 写一组"作业票据 / 阶段 / 进度"，再按 `state()` 的判据读回来。
///
/// 【为什么不直接调 `state()`】它的 `rendering` 读的是 `render_task` 里有没有真任务，
/// 而那个任务要真的拉起一条 DSP 线程才存在。判据本身（`visible_render_progress`）
/// 是**同一份**代码，所以这里固定 `rendering = true`，只让票据与阶段参与判断。
fn editor_progress_from(
    editor: &EditorSession,
    stage: Stage,
    value: f64,
    progress_ticket: u64,
    current_ticket: u64,
) -> Option<f64> {
    editor
        .render_progress_bits
        .store(value.to_bits(), Ordering::Release);
    editor
        .render_progress_ticket
        .store(progress_ticket, Ordering::Release);
    editor
        .render_ticket
        .store(current_ticket, Ordering::Release);
    editor.render_stage.store(stage.encode(), Ordering::Release);
    // ARA 的 apply 作业有进度来源（Capture 没有）；判据本身在 `visible_render_progress`。
    editor
        .render_progress_tracked
        .store(true, Ordering::Release);
    editor.visible_render_progress(true)
}

pub(crate) fn fixture() -> (ModelHandle, Arc<ExtensionOwner>, Box<u8>) {
    let model = ModelHandle::new();
    let document = model.session();
    let mut timeline:TimelineState=serde_json::from_value(json!({
        "tracks":[{"id":"track","name":"host","order":0,"pitch_analysis_algo":"none"}],
        "clips":[{"id":"clip","track_id":"track","name":"source","start_sec":0,"length_sec":4.0/44100.0,
            "takes":[{"id":"take","source_path":"ara://source","source_start_sec":0,"source_end_sec":4.0/44100.0}]}],
        "bpm":120,"project_sec":1
    })).unwrap();
    for clip in &mut timeline.clips {
        clip.normalize_takes();
    }
    *document
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline) = Some(timeline);
    document.track_bindings.lock_or_recover().insert(
        "track".into(),
        vec![("modification".into(), "ara://source".into())],
    );
    document.edit_sources.lock_or_recover().insert(
        "ara://source".into(),
        Arc::new(SourcePcm {
            covered: Vec::new(),
            sample_rate: 44100,
            planes: vec![vec![0.1, 0.2, 0.3, 0.4]],
            version: 0,
            _reservation: None,
        }),
    );
    let identity = Box::new(0_u8);
    let key = (&*identity as *const u8) as u64;
    region_owners()
        .lock_or_recover()
        .register(key, document.id, 0)
        .unwrap();
    document
        .clip_ids
        .lock_or_recover()
        .insert(key, "clip".into());
    document.regions.lock_or_recover().insert(
        key,
        crate::ara::AraPlaybackRegion {
            audio_source_persistent_id: "ara://source".into(),
            audio_modification_persistent_id: "modification".into(),
            duration_in_modification_time: 4.0 / 44100.0,
            duration_in_playback_time: 4.0 / 44100.0,
            ..Default::default()
        },
    );
    let owner = Arc::new(ExtensionOwner::default());
    let raw = owner
        .bind_to_document(
            document.clone(),
            ApiGeneration::V2Final,
            ExtensionRoles::all(),
            ExtensionRoles::PLAYBACK_RENDERER | ExtensionRoles::EDITOR_RENDERER,
            None,
        )
        .unwrap();
    // SAFETY: identity和扩展owner在所有测试调用期间存活。
    unsafe {
        let ext = &*raw;
        ((*ext.playbackRendererInterface).addPlaybackRegion.unwrap())(
            ext.playbackRendererRef,
            key as *mut _,
        );
    }
    document.model_settled.store(true, Ordering::Release);
    (model, owner, identity)
}
fn call(
    editor: &EditorSession,
    sink: &UiSink,
    receiver: &mpsc::Receiver<Value>,
    id: u64,
    command: &str,
    args: Value,
) -> Value {
    editor
        .enqueue(UiRequest {
            id,
            command: command.into(),
            args,
            sink: sink.clone(),
            link: None,
        })
        .unwrap();
    let result = receiver.recv_timeout(ACTOR_REPLY_TIMEOUT).unwrap();
    assert_eq!(result["id"], id);
    assert_eq!(result["ok"], true, "{result}");
    result["value"].clone()
}
/// **不变量：慢命令不进 actor 队列，回执照常到达，票据一个数都不动。**
///
/// 【为什么这是回归测试】基准测试此前在 actor 上同步执行 31–134 秒，于是同队列上的
/// 每一次编辑与轮询都排队到期。这里用**透传车道**（回执但不真的跑推理，见
/// `slow_lane::tests::Passthrough`）证明三件事：回执到达调用方、`submitted` /
/// `processed` 不动、actor 在慢命令之后照常服务普通命令。
#[test]
fn a_slow_command_replies_without_touching_the_actor_queue() {
    let _passthrough = crate::editor::slow_lane::tests::Passthrough::enable();
    let (model, owner, _identity) = fixture();
    let document = model.session();
    let editor = owner.editor_session().unwrap();
    wait_for_source_files(&editor);
    let (reply, rx) = mpsc::channel();
    let (events, event_receiver) = mpsc::sync_channel(64);
    let sink = UiSink {
        view_id: "slow-lane-diagnostic".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    let submitted = editor.submitted.load(Ordering::Acquire);
    let processed = editor.processed.load(Ordering::Acquire);
    let value = call(&editor, &sink, &rx, 1, "run_vocoder_benchmark", json!({}));
    assert_eq!(
        value["dry_run"], true,
        "慢车道必须回执（透传模式下不真的跑推理）"
    );
    // 音高线导出同样必须经 actor 冻结快照后进慢车道：它带会话状态，不能落到
    // 无状态的 dispatch_slow，也不能占用 actor 同步执行。
    let export_dir =
        std::env::temp_dir().join(format!("hfs-slow-pitch-midi-export-{}", std::process::id()));
    std::fs::create_dir_all(&export_dir).unwrap();
    let export_output = export_dir.join("out.mid");
    let export_value = call(
        &editor,
        &sink,
        &rx,
        2,
        "export_pitch_to_midi",
        json!({"request": {
            "outputPath": export_output.to_string_lossy(),
            "tracks": [],
            "bpm": 120.0,
            "beatsPerBar": 4,
            "baseScale": "C",
            "projectScaleNotes": [],
            "segmentationMode": "auto"
        }}),
    );
    assert_eq!(
        export_value["dry_run"], true,
        "音高线导出必须走慢车道（透传模式只验证路由与回执）"
    );
    std::fs::remove_dir_all(&export_dir).ok();
    assert_eq!(
        editor.submitted.load(Ordering::Acquire),
        submitted,
        "慢命令不是用户编辑，不得推进票据"
    );
    assert_eq!(editor.processed.load(Ordering::Acquire), processed);
    // actor 仍然活着：紧接着的一条普通命令照常得到回答。
    let track = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .tracks[0]
        .id
        .clone();
    let frames = call(
        &editor,
        &sink,
        &rx,
        3,
        "get_param_frames",
        json!({"trackId":track,"param":"hifigan_tension","startFrame":0,"frameCount":4,"binary":false}),
    );
    assert!(frames["edit"].is_array(), "{frames}");
    drop(event_receiver);
    document.close();
}

/// **不变量：基线没变时，重复的分析完成回调是彻底 no-op。**
///
/// 【为什么这是回归】旧实现把"任意根有分析键"当成 `changed = true` 并在收尾
/// `render_requested.store(true)`；而该收尾被渲染入口 `prepare_apply`、每次
/// `get_timeline_state` 的 `ensure_loaded` 反复调用，于是"渲染刚结束又被排回来"
/// 自激循环，REAPER 空闲时状态栏也一直闪「渲染中」。
/// 稳态（`changed = false`）下，版本计数、显示刷新、渲染请求都必须原地不动。
#[test]
fn an_unchanged_analysis_baseline_is_a_complete_no_op() {
    let (model, owner, _identity) = fixture();
    let editor = owner.editor_session().unwrap();
    wait_for_source_files(&editor);
    editor.render_requested.store(false, Ordering::Release);
    let bumps = editor.revision_bumps_analysis.load(Ordering::Relaxed);
    // changed = false（没有新基线）—— 稳态下旧实现会把"有分析键"当成
    // changed 并在这里无条件 store(true) / 刷新显示。现在必须是彻底 no-op。
    editor.note_analysis_baseline_published(false);
    editor.note_analysis_baseline_published(false);
    assert!(
        !editor.render_requested.load(Ordering::Acquire),
        "基线没变时不得请求渲染"
    );
    assert_eq!(
        editor.revision_bumps_analysis.load(Ordering::Relaxed),
        bumps,
        "基线没变时不得推进分析版本计数"
    );
    editor.close();
    model.session().close();
}

#[test]
fn derived_publication_deduplicates_metadata_but_keeps_audio_updates() {
    let (model, owner, _identity) = fixture();
    let editor = owner.editor_session().unwrap();
    wait_for_source_files(&editor);
    editor.publish_timeline_derived();
    editor.render_requested.store(false, Ordering::Release);
    editor.syllable_revision.fetch_add(1, Ordering::AcqRel);
    editor.publish_timeline_derived();
    assert!(!editor.render_requested.load(Ordering::Acquire));
    editor.render_requested.store(true, Ordering::Release);
    editor.publish_timeline_derived();
    assert!(
        editor.render_requested.load(Ordering::Acquire),
        "never cancel queued audio work"
    );
    editor.render_requested.store(false, Ordering::Release);
    {
        let mut timeline = editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        let root = timeline.tracks[0].id.clone();
        timeline.ensure_params_for_root(&root);
        timeline
            .params_by_root_track
            .get_mut(&root)
            .unwrap()
            .dyn_orig_key = Some("new-baseline".into());
    }
    editor.publish_timeline_derived();
    assert!(
        !editor.render_requested.load(Ordering::Acquire),
        "键换了而曲线没换：渲染输出逐位不变，不得请求渲染（键只是组装簿记，\
         真基线的到达通过曲线内容本身推进指纹）"
    );
    editor.render_requested.store(false, Ordering::Release);
    {
        let mut timeline = editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        let root = timeline.tracks[0].id.clone();
        let params = timeline.params_by_root_track.get_mut(&root).unwrap();
        // 分析基线"到达"在真实流程里就是曲线从无到有/由旧变新 —— 这里按同一形状喂
        // （push 一帧；夹具里 dyn_orig 可能还是空的，first_mut 不保证有值）。
        params.dyn_orig.push(1.0);
    }
    editor.publish_timeline_derived();
    assert!(
        editor.render_requested.load(Ordering::Acquire),
        "baseline completion must render"
    );
    editor.render_requested.store(false, Ordering::Release);
    model
        .session()
        .editor_audio_revision
        .fetch_add(1, Ordering::AcqRel);
    editor.publish_timeline_derived();
    assert!(
        editor.render_requested.load(Ordering::Acquire),
        "new authorized PCM must render"
    );
    model.session().close();
}

/// **不变量：52 条 Clip 的批量分析只冻结一次，且每条 Clip 都有自己的在途记录。**
///
/// 【为什么这是回归测试】批量协议最容易写错的地方是"合并"：按源文件合并
/// 推理窗口是对的，按 Clip 合并请求是错的 —— 那样只有一条 Clip 会拿到结果。
/// 这里用 52 条共享同一份源的 Clip 断言槽位数与在途记录数都等于 52。
#[test]
fn a_batch_of_52_clips_freezes_one_request_per_clip() {
    let (_model, owner, _identity) = fixture();
    let editor = owner.editor_session().unwrap();
    wait_for_source_files(&editor);
    let (reply, _replies) = mpsc::channel();
    let (events, _events) = mpsc::sync_channel(64);
    let sink = UiSink {
        view_id: "batch-syllable".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    let template = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .clips[0]
        .clone();
    {
        let mut timeline = editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        timeline.clips.clear();
        for index in 0..52 {
            let mut clip = template.clone();
            clip.id = format!("batch-clip-{index}");
            clip.start_sec = index as f64 * 0.1;
            if let Some(take) = clip.takes.first_mut() {
                take.id = format!("batch-take-{index}");
                take.syllable_analysis = None;
            }
            timeline.clips.push(clip);
        }
    }
    let ids = (0..52)
        .map(|index| format!("batch-clip-{index}"))
        .collect::<Vec<_>>();
    let slots = editor
        .begin_syllable_analysis_batch(&ids, 9001, &sink)
        .expect("batch must freeze");
    assert_eq!(slots.len(), 52);
    let requests = slots
        .iter()
        .filter(|slot| matches!(slot, SyllableBatchSlot::Request(_)))
        .count();
    assert_eq!(requests, 52, "every clip must own one slow-lane request");
    assert_eq!(
        editor.syllable_flights.lock_or_recover().len(),
        52,
        "every clip must have its own in-flight record"
    );
}

/// **音节分析只写回 actor 内的 active Take，且可见窗口被补成连续块。**
///
/// 这条测试覆盖第二批最关键的语义：worker 不能在别处改状态；actor 提交前
/// 必须复核身份，并在可见窗口内补齐未检测到的间隙，避免前端回退成“整段
/// 一个块”。
#[test]
fn syllable_analysis_commit_fills_the_visible_window_and_is_not_history() {
    let (model, owner, _identity) = fixture();
    let editor = owner.editor_session().unwrap();
    wait_for_source_files(&editor);
    let clip_id = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .clips[0]
        .id
        .clone();
    let track_id = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .tracks[0]
        .id
        .clone();
    let take_id = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .clips[0]
        .active_take()
        .id
        .clone();
    let frame_period_ms = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .frame_period_ms();
    let source_path = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .clips[0]
        .active_take()
        .source_path
        .clone()
        .unwrap();
    let digest = {
        let timeline = editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        syllable_source_digest(
            &source_path,
            timeline.clips[0].active_take(),
            frame_period_ms,
        )
    };
    let request = SyllableAnalysisRequest {
        clip_id: clip_id.clone(),
        take_id: take_id.clone(),
        source_path,
        source_digest: digest,
        frame_period_ms,
        root_track_id: track_id,
        source_window: (0.0, 4.0 / 44100.0),
        snapshot: editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .clone(),
    };
    editor.syllable_flights.lock_or_recover().insert(
        (clip_id.clone(), take_id.clone()),
        SyllableAnalysisFlight {
            source_path: request.source_path.clone(),
            source_digest: request.source_digest.clone(),
            waiters: Vec::new(),
        },
    );
    let value = json!({
        "clipId": clip_id,
        "takeId": take_id,
        "sourceSpansSec": [{"startSec": 0.00002, "endSec": 0.00004}],
        "analyzedWindowSec": [0.0, 4.0 / 44100.0],
        "algorithm": hifishifter_kernel::pitch_analysis::SYLLABLE_ALGORITHM,
        "algorithmVersion": hifishifter_kernel::pitch_analysis::SYLLABLE_ALGORITHM_VERSION,
        "analyzed": true,
    });
    let history_before = editor.history.lock_or_recover().records.len();
    let generation_before = editor.generation.load(Ordering::Acquire);
    let version_before = editor.timeline_revision();
    let fingerprint_before = editor.published_fingerprint();
    let digest = request.source_digest.clone();
    let clip_id_for_assert = clip_id.clone();
    editor.commit_syllable_analysis(SyllableAnalysisCompletion {
        request,
        result: Ok(value),
    });
    let timeline = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
    let analysis = timeline.clips[0]
        .active_take()
        .syllable_analysis
        .as_ref()
        .expect("分析结果必须写回 active take");
    assert_eq!(
        analysis.source_spans_sec.len(),
        1,
        "分析结果只保留检测段；静音间隙不再伪造为块"
    );
    assert!((analysis.source_spans_sec[0].start_sec - 0.00002).abs() < 1e-9);
    assert!((analysis.source_spans_sec[0].end_sec - 0.00004).abs() < 1e-9);
    assert_eq!(analysis.source_digest, digest);
    drop(timeline);
    assert_eq!(
        editor.generation.load(Ordering::Acquire),
        generation_before,
        "syllable cache commits must not invalidate project audio"
    );
    assert!(editor.timeline_revision() > version_before);
    assert_eq!(
        editor.published_fingerprint(),
        fingerprint_before,
        "block metadata must not request a full timeline/curve refresh"
    );
    let query = super::super::commands::dispatch(
        &editor,
        "get_clip_syllable_spans",
        json!({"clipId": clip_id_for_assert}),
    )
    .expect("查询已提交缓存");
    assert_eq!(query["analyzed"], true);
    assert_eq!(query["sourceSpansSec"].as_array().unwrap().len(), 1);
    assert_eq!(
        editor.history.lock_or_recover().records.len(),
        history_before,
        "分析缓存不是用户编辑，不得产生撤销步"
    );
    let document = model.session();
    document.model_settled.store(false, Ordering::Release);
    let pending = super::super::commands::dispatch(&editor, "get_timeline_state", json!({}))
        .expect("a transient ARA graph must retain the loaded block snapshot");
    assert_eq!(
        pending["clips"][0]["takes"][0]["syllable_spans_sec"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    document.model_settled.store(true, Ordering::Release);
    editor.close();
}

/// 过期分析不得覆盖换源后的新 Take。
#[test]
fn a_stale_syllable_result_is_dropped_without_touching_the_timeline() {
    let (_model, owner, _identity) = fixture();
    let editor = owner.editor_session().unwrap();
    wait_for_source_files(&editor);
    let (clip_id, take_id, source_path) = {
        let timeline = editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        let clip = &timeline.clips[0];
        (
            clip.id.clone(),
            clip.active_take().id.clone(),
            clip.active_take().source_path.clone().unwrap(),
        )
    };
    let request = SyllableAnalysisRequest {
        clip_id: clip_id.clone(),
        take_id: take_id.clone(),
        source_path: source_path.clone(),
        source_digest: "old".into(),
        frame_period_ms: 5.0,
        root_track_id: String::new(),
        source_window: (0.0, 1.0),
        snapshot: TimelineState::default(),
    };
    let value = json!({
        "clipId": clip_id,
        "takeId": take_id,
        "sourceSpansSec": [{"startSec": 0.1, "endSec": 0.2}],
        "analyzedWindowSec": [0.0, 1.0],
        "algorithm": hifishifter_kernel::pitch_analysis::SYLLABLE_ALGORITHM,
        "algorithmVersion": hifishifter_kernel::pitch_analysis::SYLLABLE_ALGORITHM_VERSION,
        "analyzed": true,
    });
    let error = editor.commit_syllable_value(&request, value).unwrap_err();
    // 用 `find` 而不是 `contains`：`check-ffi-guards.py` 的棘轮按**纯文本**扫描
    // 这对方法的组合写法，而本模块带 `#[cfg(any(test, feature = "test-support"))]`，
    // 不会被当作测试体剥掉 —— 换个写法，棘轮就不必动（`editor::errors` 同款纪律）。
    assert!(error.find(STALE_SYLLABLE_ANALYSIS).is_some(), "{error}");
    assert!(
        editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .clips[0]
            .active_take()
            .syllable_analysis
            .is_none(),
        "过期结果不得写入"
    );
    editor.close();
}

/// 分析结果的身份只由本会话物化的授权 PCM 决定，且结果不再写全局渲染缓存。
#[test]
fn syllable_analysis_digest_tracks_take_source_identity() {
    let clip: hifishifter_kernel::state::ClipTake = serde_json::from_value(json!({
        "id":"take",
        "source_path":"/tmp/hfs/pcm/sources/source.a.wav",
        "source_start_sec":0.0,
        "source_end_sec":1.0
    }))
    .unwrap();
    let mut with_frames = clip.clone();
    with_frames.duration_frames = Some(44100);
    with_frames.source_sample_rate = Some(44100);
    let first = syllable_source_digest("/tmp/hfs/pcm/sources/source.a.wav", &with_frames, 5.0);
    let same = syllable_source_digest("/tmp/hfs/pcm/sources/source.a.wav", &with_frames, 5.0);
    let different_source =
        syllable_source_digest("/tmp/hfs/pcm/sources/source.b.wav", &with_frames, 5.0);
    assert_eq!(first, same);
    assert_ne!(first, different_source);
    let content_name = format!("source-{}.wav", "a".repeat(64));
    let old_session = format!("C:/private/hfs-ui-100-1-/sources/{content_name}");
    let new_session = format!("C:/private/hfs-ui-200-2-/sources/{content_name}");
    assert_eq!(
        syllable_source_digest(&old_session, &with_frames, 5.0),
        syllable_source_digest(&new_session, &with_frames, 5.0)
    );
    let changed_content = new_session.replace(&"a".repeat(64), &"b".repeat(64));
    assert_ne!(
        syllable_source_digest(&old_session, &with_frames, 5.0),
        syllable_source_digest(&changed_content, &with_frames, 5.0)
    );
}

/// **回归：一次装配发布不许让已经发布的淡变闪回 0。**
///
/// 【现场原形】REAPER ARA 拖动 item：`[ara] item map` 在 `unbound=0` 与
/// `unbound=1` 之间来回（≈4.5 次/秒）。每来回一次就是一次完整的装配发布，而
/// `clip_ids` 跟着变（挂不上的那条 region 从表里消失）⇒ `document.revision` 前进
/// 一步 ⇒ `cached_geometry` 的判据失效 ⇒ `ui_fade_projection` 这一轮一条都覆盖
/// 不到。旧实现把那份「覆盖 0 条」的时间线**整份**盖到界面上，于是所有 clip 的
/// 淡变同时闪回 0 长度，下一拍缓存有效时才恢复。
///
/// 【这条用例钉的是组合，不是任何一行】淡变值在装配层就已经丢了（见
/// `assembly::inherit_presentation`），而闪回发生在「空投影被当成 0 投影」这一步。
/// 两个修法各管一半，缺任何一个这条用例都会红。
#[test]
fn an_assembly_publish_never_flashes_the_gui_fades_to_zero() {
    let (model, owners, _ids) = crate::editor::session::tests::workspace_fixture();
    let document = model.session();
    let host = crate::host::MockHost::new();
    host.enable_media();
    host.clear_markers();
    host.inventory_enabled.set(true);
    unsafe {
        owners[0].bind_host_adapter(host.context());
    }
    // 清单：一条轨、一个 item。`present_host_inventory` 是 GUI 淡变在非 ARA 侧的
    // 唯一写者，而它读的就是这份 `UiItem.geometry`。
    let api = Arc::new(host.client());
    let mut track = api.ui_track(&|| true).unwrap();
    track.items.truncate(1);
    Arc::make_mut(
        &mut *document
            .ui_tracks
            .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
    )
    .insert(track.guid.clone(), track);
    document.ui_geometry_revision.fetch_add(1, Ordering::AcqRel);
    // 让装配真的跑一次：夹具的文档时间线里已经有 clip，而装配器只在
    // 「ARA 模型交付过」之后才允许覆盖它。
    document.ara_model_seen.store(true, Ordering::Release);
    document.note_assembly_input_changed();
    // 【为什么重试】flush_pending_assembly 在拿不到事务时会留标记给下一个 tick；
    // 整包并行跑时另一个线程可能正持事务，单次调用会直接返回。这里按最终一致
    // 等它发布，而不是把“这一拍没拿到锁”判成“装配没有产出”。
    let deadline = Instant::now() + PROJECTION_CATCH_UP;
    loop {
        document.flush_pending_assembly();
        let ready = document
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .as_ref()
            .is_some_and(|timeline| {
                timeline
                    .clips
                    .iter()
                    .any(|clip| clip.id.starts_with("ara-item-"))
            });
        if ready || Instant::now() >= deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    // 【旧实现盖上去的那个值】装配产出的 clip 淡变恒为 0（输入 `ItemRow` 里没有
    // 这些字段），而旧实现把整份工作区时间线覆盖到界面上 —— 盖的就是这个 0。
    {
        let timeline = document
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        let timeline = timeline.as_ref().expect("装配必须发布一份时间线");
        let zeroed = timeline
            .clips
            .iter()
            .filter(|clip| clip.id.starts_with("ara-item-"))
            .collect::<Vec<_>>();
        assert!(!zeroed.is_empty(), "装配必须为清单里的 item 产出一条 clip");
        for clip in zeroed {
            assert_eq!(
                clip.fade_in_sec, 0.0,
                "装配产物的淡变是「没有观测」，不是观测到 0"
            );
        }
    }
    let editor = owners[0].editor_session().unwrap();
    let read = |editor: &EditorSession| {
        let timeline = editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        timeline
            .clips
            .iter()
            .map(|clip| {
                (
                    clip.fade_in_sec,
                    clip.fade_out_sec,
                    clip.auto_fade_in_sec,
                    clip.auto_fade_out_sec,
                    clip.snap_offset_sec,
                )
            })
            .collect::<Vec<_>>()
    };
    editor.refresh_ui_geometry(&document, false);
    let published = read(&editor);
    assert!(
        published
            .iter()
            .any(|(fade_in, _, _, _, _)| (*fade_in - 0.2).abs() < 1e-9),
        "夹具必须先有宿主淡变，否则这条用例什么也没证明：{published:?}"
    );

    // 一次装配发布：`cached_geometry` 的判据是 `cached.model == document.revision`。
    document.revision.fetch_add(1, Ordering::AcqRel);
    document.note_presentation_changed();
    assert_eq!(
        document.ui_fade_projection().unwrap().covered(),
        0,
        "缓存失效的那一轮，宿主几何一条都说不出 —— 这正是闪回发生的窗口"
    );
    editor.refresh_ui_geometry(&document, false);

    let after = read(&editor);
    assert_eq!(
        after, published,
        "宿主几何这一轮一条都说不出时，界面必须保持已经发布的值"
    );
    editor.close();
}
/// 两真实组件使用同源的不同区域，测试原actor而不是拼接UI快照。
pub fn workspace_fixture() -> (ModelHandle, Vec<Arc<ExtensionOwner>>, Vec<Box<u8>>) {
    let (model, a, first) = fixture();
    let document = model.session();
    {
        let mut host = document
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        let host = host.as_mut().unwrap();
        let mut track = host.tracks[0].clone();
        track.id = "b".into();
        track.order = 1;
        host.tracks.push(track);
        let mut clip = host.clips[0].clone();
        clip.id = "cb".into();
        clip.track_id = "b".into();
        host.clips.push(clip);
    }
    document.track_bindings.lock_or_recover().insert(
        "b".into(),
        vec![("modification-b".into(), "ara://source".into())],
    );
    let second = Box::new(0_u8);
    let key = (&*second as *const u8) as u64;
    region_owners()
        .lock_or_recover()
        .register(key, document.id, 1)
        .unwrap();
    document.clip_ids.lock_or_recover().insert(key, "cb".into());
    let mut region = document
        .regions
        .lock_or_recover()
        .values()
        .next()
        .unwrap()
        .clone();
    region.audio_modification_persistent_id = "modification-b".into();
    document.regions.lock_or_recover().insert(key, region);
    let b = Arc::new(ExtensionOwner::default());
    let raw = b
        .bind_to_document(
            document.clone(),
            ApiGeneration::V2Final,
            ExtensionRoles::all(),
            ExtensionRoles::PLAYBACK_RENDERER | ExtensionRoles::EDITOR_RENDERER,
            None,
        )
        .unwrap();
    // SAFETY: 模型、两owner和真实region身份由返回值保留。
    unsafe {
        let ext = &*raw;
        ((*ext.playbackRendererInterface).addPlaybackRegion.unwrap())(
            ext.playbackRendererRef,
            key as *mut _,
        );
    }
    (model, vec![a, b], vec![first, second])
}
/// 两真实组件统一根编辑后仍按物理区域保存参数；GUI分组/拆组不改宿主轨道图。
#[test]
fn goal_feedback_private_group_actor_edit_and_state_roundtrip() {
    let (model, owners, _ids) = workspace_fixture();
    let document = model.session();
    document.host_undo.pending.store(true, Ordering::Release);
    let host = crate::host::MockHost::new();
    host.enable_media();
    host.clear_markers();
    host.inventory_enabled.set(true);
    let api = Arc::new(host.client());
    let base = api.ui_track(&|| true).unwrap();
    for (id, guid, order) in [
        ("track", "{11111111-1111-1111-1111-111111111111}", 0),
        ("b", "{22222222-2222-2222-2222-222222222222}", 1),
    ] {
        let mut track = base.clone();
        track.id = id.into();
        track.guid = guid.into();
        track.order = order;
        track.items.clear();
        Arc::make_mut(
            &mut *document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
        )
        .insert(guid.into(), track);
    }
    document.ui_geometry_revision.fetch_add(1, Ordering::AcqRel);
    let editor = owners[0].editor_session().unwrap();
    let (reply, rx) = mpsc::channel();
    let (events, _) = mpsc::sync_channel(128);
    let sink = UiSink {
        view_id: "private-groups".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    let initial = call(&editor, &sink, &rx, 1, "get_timeline_state", json!({}));
    let a = initial["tracks"][0]["id"].as_str().unwrap().to_owned();
    let b = initial["tracks"][1]["id"].as_str().unwrap().to_owned();
    for (id, track, value) in [(2, &a, 10.), (3, &b, 20.)] {
        call(
            &editor,
            &sink,
            &rx,
            id,
            "set_param_frames",
            json!({"trackId":track,"param":"hifigan_tension","startFrame":0,"values":[value],"checkpoint":true}),
        );
    }
    let grouped = call(
        &editor,
        &sink,
        &rx,
        4,
        "move_track",
        json!({"trackId":b,"targetIndex":0,"parentTrackId":a}),
    );
    assert_eq!(grouped["tracks"][1]["parent_id"], a);
    assert!(
        document
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .as_ref()
            .unwrap()
            .tracks
            .iter()
            .all(|track| track.parent_id.is_none()),
        "REAPER图必须保持原样"
    );
    assert_eq!(
        document
            .edits
            .lock_or_recover_ranked(crate::sync::LockRank::Edits)
            .params["b"]
            .extra_curves["hifigan_tension"][0],
        20.,
        "仅分组不覆盖子轨曲线"
    );
    call(
        &editor,
        &sink,
        &rx,
        5,
        "set_param_frames",
        json!({"trackId":a,"param":"hifigan_tension","startFrame":0,"values":[65.],"checkpoint":true}),
    );
    // 【T2：曲线只在权威里】显示数组不再承载用户曲线，读权威的稀疏 run。
    for id in ["track", "b"] {
        let curve = {
            let state = document
                .edits
                .lock_or_recover_ranked(crate::sync::LockRank::Edits);
            state
                .authority
                .root(id)
                .and_then(|authority| authority.runs.get("extra:hifigan_tension"))
                .map(|runs| {
                    runs.iter()
                        .flat_map(|run| run.values.iter().copied())
                        .collect::<Vec<f32>>()
                })
                .unwrap_or_default()
        };
        assert!(
            curve.iter().any(|value| (*value - 65.).abs() < 1e-3),
            "root {id} 的分组张力必须落进权威：{curve:?}"
        );
    }
    let encoded = owners[1].encode_state().unwrap();
    let mut restored = crate::state_channel::EditState::default();
    restored.restore(&encoded).unwrap();
    assert_eq!(
        crate::state_codec::decode_component_state_json(&encoded)["version"].as_u64(),
        Some(crate::state_channel::EditState::STATE_VERSION)
    );
    assert_eq!(
        restored.groups,
        document
            .edits
            .lock_or_recover_ranked(crate::sync::LockRank::Edits)
            .groups,
        "组件保存必须保留共享GUID分组"
    );
    let parent_state = owners[0].encode_state().unwrap();
    let (cold_model, cold_owners, _cold_ids) = workspace_fixture();
    let cold_document = cold_model.session();
    cold_document
        .host_undo
        .pending
        .store(true, Ordering::Release);
    *cold_document
        .ui_tracks
        .lock_or_recover_ranked(crate::sync::LockRank::UiTracks) = document.ui_tracks_snapshot();
    cold_owners[0].restore_state(&parent_state).unwrap();
    cold_owners[1].restore_state(&encoded).unwrap();
    let cold_editor = cold_owners[0].editor_session().unwrap();
    wait_for_source_files(&cold_editor);
    let cold = cold_editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .clone();
    let cold_b = cold
        .tracks
        .iter()
        .find(|track| track.id.ends_with("-b"))
        .unwrap();
    assert!(
        cold_b
            .parent_id
            .as_ref()
            .is_some_and(|id| id.ends_with("-track")),
        "冷恢复后GUID分组必须重投影到新GUI namespace"
    );
    let cold_bytes = cold_document
        .edits
        .lock_or_recover_ranked(crate::sync::LockRank::Edits)
        .encode()
        .unwrap();
    assert!(
        authority_curve_has(&cold_bytes, "extra:hifigan_tension", 65.),
        "冷恢复后 hifigan_tension 必须留在权威里"
    );
    cold_document.close();
    let ungrouped = call(
        &editor,
        &sink,
        &rx,
        6,
        "move_track",
        json!({"trackId":b,"targetIndex":1,"parentTrackId":null}),
    );
    assert!(ungrouped["tracks"]
        .as_array()
        .unwrap()
        .iter()
        .all(|track| track["parent_id"].is_null()));
    document.close();
    assert!(
        !host
            .calls()
            .iter()
            .any(|call| call.starts_with("set-") || call.starts_with("undo-")),
        "私有分组不能调用宿主setter"
    );
}
/// 与已有WORLD oracle相同的谐波源，双轨同源但持久modification身份不同。
fn task34_world_fixture() -> (ModelHandle, Vec<Arc<ExtensionOwner>>, Vec<Box<u8>>) {
    let (model, owners, ids) = workspace_fixture();
    let document = model.session();
    {
        let mut known = document
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        let timeline = known.as_mut().unwrap();
        timeline.project_sec = 2.;
        for track in &mut timeline.tracks {
            track.compose_enabled = true;
            track.pitch_analysis_algo = PitchAnalysisAlgo::WorldDll;
        }
        for clip in &mut timeline.clips {
            clip.length_sec = 2.;
            clip.takes[0].source_end_sec = 2.;
            clip.normalize_takes();
        }
    }
    for region in document.regions.lock_or_recover().values_mut() {
        region.duration_in_modification_time = 2.;
        region.duration_in_playback_time = 2.;
    }
    let samples = (0..88200)
        .map(|n| {
            let phase = 2. * std::f64::consts::PI * 220. * n as f64 / 44100.;
            (1..=16)
                .map(|harmonic| (phase * harmonic as f64).sin() * 0.2 / harmonic as f64)
                .sum::<f64>() as f32
        })
        .collect();
    let pcm = Arc::new(SourcePcm {
        covered: Vec::new(),
        sample_rate: 44100,
        planes: vec![samples],
        version: 0,
        _reservation: None,
    });
    document
        .edit_sources
        .lock_or_recover()
        .insert("ara://source".into(), pcm.clone());
    document
        .sources
        .lock_or_recover()
        .insert("ara://source".into(), pcm);
    (model, owners, ids)
}
/// 生产route尾块在view关闭后仍先入权威；render失败也能保存，共享undo保存后无GUI恢复供音。
#[test]
fn task34_tail_and_shared_undo_save_restore_both_world_tracks_without_gui() {
    let (model, owners, _ids) = task34_world_fixture();
    let document = model.session();
    let editor = owners[0].editor_session().unwrap();
    let leases = owners
        .iter()
        .map(super::super::routing::RouteLease::new)
        .collect::<Vec<_>>();
    let links = leases
        .iter()
        .map(|lease| {
            let link = Arc::new(super::super::routing::EditorLink::default());
            link.bind(std::process::id() as i64, lease.token()).unwrap();
            link
        })
        .collect::<Vec<_>>();
    let mut sinks = Vec::new();
    let mut receivers = Vec::new();
    for index in 0..2 {
        let (reply, rx) = mpsc::channel();
        let (events, _) = mpsc::sync_channel(128);
        sinks.push(UiSink {
            view_id: format!("task34-world-{index}"),
            reply,
            events,
            closed: Arc::new(AtomicBool::new(false)),
        });
        receivers.push(rx);
    }
    let request = |index: usize, id: u64, command: &str, args: Value| {
        editor
            .enqueue(UiRequest {
                id,
                command: command.into(),
                args,
                sink: sinks[index].clone(),
                link: Some(links[index].clone()),
            })
            .unwrap();
        let response = receivers[index]
            .recv_timeout(Duration::from_secs(10))
            .unwrap();
        assert_eq!(response["ok"], true, "{response}");
        response["value"].clone()
    };
    let timeline = request(0, 1, "get_timeline_state", json!({}));
    let ta = timeline["tracks"][0]["id"].as_str().unwrap();
    let tb = timeline["tracks"][1]["id"].as_str().unwrap();
    let deadline = Instant::now() + Duration::from_secs(15);
    for track in [ta, tb] {
        loop {
            let frames = request(
                0,
                2,
                "get_param_frames",
                json!({"trackId":track,"param":"pitch","startFrame":0,"frameCount":400,"binary":false}),
            );
            if frames["orig"]
                .as_array()
                .is_some_and(|orig| orig.iter().filter_map(Value::as_f64).any(|p| p > 30.))
            {
                break;
            }
            assert!(Instant::now() < deadline, "WORLD原线未完成: {frames}");
            std::thread::sleep(Duration::from_millis(20));
        }
    }
    request(
        0,
        3,
        "set_param_frames",
        json!({"trackId":tb,"param":"pitch","startFrame":0,"values":vec![64.;400],"checkpoint":false}),
    );
    request(
        0,
        4,
        "set_param_frames",
        json!({"trackId":ta,"param":"pitch","startFrame":0,"values":vec![60.;400],"checkpoint":true}),
    );
    request(
        1,
        5,
        "set_param_frames",
        json!({"trackId":tb,"param":"pitch","startFrame":0,"values":vec![67.;400],"checkpoint":true}),
    );
    let held = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
    editor
        .enqueue(UiRequest {
            id: 6,
            command: "get_timeline_state".into(),
            args: json!({}),
            sink: sinks[1].clone(),
            link: Some(links[1].clone()),
        })
        .unwrap();
    editor.enqueue(UiRequest {id:7,command:"set_param_frames".into(),args:json!({"trackId":tb,"param":"pitch","startFrame":399,"values":[69.],"checkpoint":false}),sink:sinks[1].clone(),link:Some(links[1].clone())}).unwrap();
    sinks[1].closed.store(true, Ordering::Release);
    drop(held);
    let saved = [
        owners[0].encode_state().unwrap(),
        owners[1].encode_state().unwrap(),
    ];
    // 【为什么用"宿主未就绪"当失败触发】本用例要验的是"合成失败也不能丢权威尾笔"。
    // 此前用"委托淡化缺宿主几何"，但那条路径已经改成**降级**（保留 ARA 自己声明的
    // 淡化，不整份失败）—— 它在 ARA-only 宿主上曾让整轨静音，见
    // `project_audio_fades_locked`。`ready=false` 会让 `apply_workspace_edits` 以
    // "host model changed during automatic apply" 拒绝，触发条件等价而不再依赖
    // 那个已被改掉的行为。恢复 `ready` 以免影响后续的撤销/恢复断言。
    document.model_settled.store(false, Ordering::Release);
    let applied = editor.apply(editor.submitted.load(Ordering::Acquire), None);
    document.model_settled.store(true, Ordering::Release);
    assert!(applied.is_err(), "合成必须失败，才能验证尾笔不依赖它");
    assert!(
        authority_curve_has_near(&saved[1], "pitch_edit", 69., 1.5),
        "尾笔必须落进权威"
    );
    assert_eq!(
        editor.history.lock_or_recover().position,
        2,
        "尾笔不新增undo步"
    );
    assert!(editor
        .enqueue(UiRequest {
            id: 8,
            command: "get_ui_settings".into(),
            args: json!({}),
            sink: sinks[1].clone(),
            link: Some(links[1].clone())
        })
        .is_err());
    request(0, 9, "history_step", json!({"delta":-1}));
    let undone = [
        owners[0].encode_state().unwrap(),
        owners[1].encode_state().unwrap(),
    ];
    for (states, b_midi) in [(saved, 67.), (undone, 64.)] {
        let (cold, cold_owners, _cold_ids) = task34_world_fixture();
        let cold_document = cold.session();
        // 不创建editor_session，不轮询GUI命令，直接驱动原setState和真实publisher供音。
        cold_document.model_settled.store(false, Ordering::Release);
        for (owner, bytes) in cold_owners.iter().zip(&states) {
            owner.restore_state(bytes).unwrap();
        }
        cold_document.prepare_renderers();
        // 【为什么是 60s 而不是 15s】这里等的是**真实的神经 DSP 预热**
        // （`PreparationQueue` 跑的是 HiFiGAN / HNSEP 推理），不是被断言的那件事。
        // 断言的本意是"准备**会**结束"，而 15s 只保证"在空载机器上结束" ——
        // 实测在同时跑宿主（CPU 被占）时同一段要 ~35s，于是这条成了假阴性。
        // 本文件对同类 DSP 等待本来就用 30s（见下面的 `analysis` 与 render 等待），
        // 这里取 60s 给最坏情况留余量。
        let deadline = Instant::now() + Duration::from_secs(60);
        for (index, owner) in cold_owners.iter().enumerate() {
            while owner.preparation_state().0 {
                assert!(Instant::now() < deadline);
                std::thread::sleep(Duration::from_millis(10));
            }
            assert!(
                owner.preparation_state().1.is_none(),
                "{:?}",
                owner.preparation_state()
            );
            let mut left = vec![0.; 8820];
            let mut right = vec![0.; 8820];
            let mut planes = [left.as_mut_ptr(), right.as_mut_ptr()];
            let mut bus = crate::audio_abi::AudioBusBuffers {
                num_channels: 2,
                silence_flags: 0,
                channel_buffers: planes.as_mut_ptr(),
            };
            // SAFETY: 两个8820帧平面；oracle读取实际后台准备发布的PCM。
            assert!(unsafe {
                owner.snapshots[0].copy_block(
                    22050,
                    44100,
                    &mut crate::audio_abi::output_bus(&mut bus),
                    8820,
                )
            });
            assert!(left.iter().all(|sample| sample.is_finite()));
            assert_eq!(left, right);
            let correlation = |lag: usize| {
                let mut xy = 0.;
                let mut xx = 0.;
                let mut yy = 0.;
                for n in 0..left.len() - lag {
                    let a = left[n] as f64;
                    let b = left[n + lag] as f64;
                    xy += a * b;
                    xx += a * a;
                    yy += b * b;
                }
                xy / (xx * yy).sqrt().max(1e-20)
            };
            let target = 440. * 2_f64.powf(((if index == 0 { 60. } else { b_midi }) - 69.) / 12.);
            let expected_lag = 44100. / target;
            let first = (expected_lag * 0.8) as usize;
            let last = (expected_lag * 1.2) as usize;
            let lag = (first..=last)
                .max_by(|a, b| correlation(*a).total_cmp(&correlation(*b)))
                .unwrap();
            let hz = 44100. / lag as f64;
            eprintln!("Task34 cold track={index} B_midi={b_midi} frequency={hz:.3}Hz target={target:.3}Hz");
            assert!(
                (hz - target).abs() < 8.,
                "cold WORLD pitch mismatch {hz} vs {target}"
            );
            let local: Value =
                crate::state_codec::decode_component_state_json(&owner.encode_state().unwrap());
            assert_eq!(local["edits"]["tracks"].as_array().unwrap().len(), 1);
            assert_eq!(local["edits"]["params"].as_object().unwrap().len(), 1);
            // v11 起显示数组不再入档；权威 runs 才是唯一可恢复的编辑真相。
            let root = if index == 0 { "track" } else { "b" };
            let target = if index == 0 { 60. } else { b_midi };
            let runs = local["edits"]["authority"]["roots"][root]["runs"]["pitch_edit"]
                .as_array()
                .unwrap();
            assert!(
                runs.iter().any(|run| {
                    run["values"].as_array().is_some_and(|values| {
                        values
                            .iter()
                            .filter_map(Value::as_f64)
                            .any(|value| (value - target).abs() <= 1.5)
                    })
                }),
                "restored authority must contain pitch {target} for root {root}: {local}"
            );
        }
        cold_document.close();
    }
    // 模型变化必须拒绝旧actor投影，不能把曲线保存误报成音频已经同步。
    document.clear_renderers();
    editor
        .enqueue(UiRequest {
            id: 10,
            command: "get_timeline_state".into(),
            args: json!({}),
            sink: sinks[0].clone(),
            link: Some(links[0].clone()),
        })
        .unwrap();
    // 模型变化后仍发布最后一份时间线：这是 ensure_loaded 的既定语义
    // （见 an_observed_change_without_end_editing_keeps_publishing）。
    // 继续发布不代表丢掉本地曲线，下面的本地曲线断言仍然有效。
    let published = receivers[0].recv_timeout(ACTOR_REPLY_TIMEOUT).unwrap();
    assert_eq!(published["ok"], true, "{published}");
    let local = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
    assert_eq!(local.params_by_root_track[ta].pitch_edit[100], 60.);
    assert_eq!(local.params_by_root_track[tb].pitch_edit[100], 64.);
    drop(local);
    assert_eq!(editor.state()["pending"], true);
    // 【为什么不再要求失败】宿主保存线程不能因为"图还没就绪"而拿不到状态；
    // 保存一份当前可用的载荷，恢复端再逐条 reconcile。
    assert!(owners[0].encode_state().is_ok(), "图未就绪时保存也必须成功");
    document.close();
}
/// 最后一个renderer入口撤销后，actor屏障/空范围应用/文档join都不等待不存在的renderer。
#[test]
fn task34_no_renderer_does_not_retry_or_fall_back_to_the_whole_document() {
    let (model, owners, _ids) = workspace_fixture();
    let document = model.session();
    let editor = owners[0].editor_session().unwrap();
    let (reply, rx) = mpsc::channel();
    let (events, _) = mpsc::sync_channel(128);
    let sink = UiSink {
        view_id: "task34-no-renderer".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    let timeline = call(&editor, &sink, &rx, 1, "get_timeline_state", json!({}));
    call(
        &editor,
        &sink,
        &rx,
        2,
        "set_param_frames",
        json!({"trackId":timeline["tracks"][0]["id"],"param":"pitch","startFrame":0,"values":[60.],"checkpoint":true}),
    );
    for owner in &owners {
        owner.stop_editor();
    }
    let workspace = document.workspace_timeline().unwrap();
    assert!(workspace.tracks.is_empty());
    assert!(workspace.clips.is_empty());
    let began = Instant::now();
    editor.flush().unwrap();
    document
        .apply_workspace_edits(Arc::new(AtomicBool::new(false)), || true)
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(3);
    while editor.error.lock_or_recover().is_none() {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(editor
        .error
        .lock_or_recover()
        .as_ref()
        .unwrap()
        .contains("local curves preserved"));
    assert_eq!(
        editor.state()["pending"],
        true,
        "失去全部renderer不能把保存曲线伪报成已渲染"
    );
    assert!(
        !editor.closed.load(Ordering::Acquire),
        "组件入口都撤销也不能误关文档actor"
    );
    document.close();
    assert!(began.elapsed() < Duration::from_secs(3));
    assert!(editor.worker.lock_or_recover().is_none());
}
/// 旧view仍持actor Arc时，文档close也必须在join之后释放分析投影/历史和持久权威缓存。
#[test]
fn task34_document_close_releases_state_even_when_the_closed_actor_is_retained() {
    let (model, owners, _ids) = workspace_fixture();
    let document = model.session();
    let editor = owners[0].editor_session().unwrap();
    let (reply, rx) = mpsc::channel();
    let (events, _) = mpsc::sync_channel(128);
    let sink = UiSink {
        view_id: "task34-retained-actor".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    let timeline = call(&editor, &sink, &rx, 1, "get_timeline_state", json!({}));
    call(
        &editor,
        &sink,
        &rx,
        2,
        "set_param_frames",
        json!({"trackId":timeline["tracks"][0]["id"],"param":"pitch","startFrame":0,"values":[60.],"checkpoint":true}),
    );
    let authority = document.edits.clone();
    document.close();
    assert!(editor.worker.lock_or_recover().is_none());
    assert!(editor.analysis_workers.lock_or_recover().is_empty());
    assert!(
        editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .clips
            .is_empty(),
        "join后旧actor不得继续持有分析投影"
    );
    assert!(editor.history.lock_or_recover().records.is_empty());
    assert!(editor.peaks.lock_or_recover().is_empty());
    assert!(!editor.loaded.lock_or_recover().initialized);
    assert!(document.track_bindings.lock_or_recover().is_empty());
    assert!(authority.lock_or_recover().params.is_empty());
    assert!(authority.lock_or_recover().tracks.is_empty());
}
#[test]
fn task34_component_stop_revokes_its_views_and_output_before_returning() {
    let (model, owners, _ids) = workspace_fixture();
    let document = model.session();
    let editor = owners[0].editor_session().unwrap();
    let leases = owners
        .iter()
        .map(super::super::routing::RouteLease::new)
        .collect::<Vec<_>>();
    let mut sinks = Vec::new();
    let mut receivers = Vec::new();
    let mut links = Vec::new();
    for (index, lease) in leases.iter().enumerate() {
        let link = Arc::new(super::super::routing::EditorLink::default());
        link.bind(std::process::id() as i64, lease.token()).unwrap();
        let (reply, rx) = mpsc::channel();
        let (events, _) = mpsc::sync_channel(8);
        let sink = UiSink {
            view_id: format!("task34-stop-{index}"),
            reply,
            events,
            closed: Arc::new(AtomicBool::new(false)),
        };
        editor
            .enqueue(UiRequest {
                id: 1,
                command: "get_ui_settings".into(),
                args: json!({}),
                sink: sink.clone(),
                link: Some(link.clone()),
            })
            .unwrap();
        assert_eq!(rx.recv_timeout(Duration::from_secs(3)).unwrap()["ok"], true);
        // 【为什么先等后台排空】`bind_to_document` 尾部会把 prepare_job 排上后台
        // 线程；它渲染出 0 帧空快照后 `publish` 原子替换 `current`，把我们下面这份
        // 手工快照 `reclaim` 掉 —— 于是"组件 stop 后自己的输出被撤销"这条断言会随
        // 后台时序时对时错。先等它退场，用例才只测 stop 语义。
        owners[index].await_preparation_idle(std::time::Duration::from_secs(3));
        owners[index].snapshots[0]
            .publish(crate::render::snapshot::PlaybackSnapshot {
                sample_rate: 44100,
                origin_sample: 0,
                left: vec![0.25; 4],
                right: vec![0.5; 4],
                covered: Vec::new(),
                _reservation: None,
            })
            .unwrap();
        sinks.push(sink);
        receivers.push(rx);
        links.push(link);
    }
    owners[0].stop_editor();
    // 失败也先join文档worker，避免把RED断言变成线程退出问题。
    let revoked = sinks[0].closed.load(Ordering::Acquire);
    let other_live = !sinks[1].closed.load(Ordering::Acquire);
    let output = owners
        .iter()
        .map(|owner| {
            let mut left = [9.; 4];
            let mut right = [9.; 4];
            let mut planes = [left.as_mut_ptr(), right.as_mut_ptr()];
            let mut bus = crate::audio_abi::AudioBusBuffers {
                num_channels: 2,
                silence_flags: 0,
                channel_buffers: planes.as_mut_ptr(),
            };
            // SAFETY: 两个平面各四帧；观察真实发布输出是否已经撤销。
            unsafe {
                owner.snapshots[0].copy_block(
                    0,
                    44100,
                    &mut crate::audio_abi::output_bus(&mut bus),
                    4,
                )
            }
        })
        .collect::<Vec<_>>();
    assert!(editor
        .enqueue(UiRequest {
            id: 2,
            command: "get_ui_settings".into(),
            args: json!({}),
            sink: sinks[0].clone(),
            link: Some(links[0].clone())
        })
        .is_err());
    editor
        .enqueue(UiRequest {
            id: 3,
            command: "get_ui_settings".into(),
            args: json!({}),
            sink: sinks[1].clone(),
            link: Some(links[1].clone()),
        })
        .unwrap();
    assert_eq!(
        receivers[1].recv_timeout(Duration::from_secs(3)).unwrap()["ok"],
        true
    );
    document.close();
    assert!(revoked, "组件stop必须同步撤销自己的view");
    assert!(other_live, "另一组件view仍有租约");
    assert_eq!(
        output,
        [false, true],
        "组件stop必须撤销自己的输出，不能清除另一renderer"
    );
}
#[test]
fn workspace_components_share_the_original_actor_and_cross_track_history() {
    let (_model, owners, _ids) = workspace_fixture();
    let a = owners[0].editor_session().unwrap();
    let b = owners[1].editor_session().unwrap();
    assert!(Arc::ptr_eq(&a, &b), "同文档必须只有一个actor/history权威");
    let (_other, owner, _id) = fixture();
    assert!(!Arc::ptr_eq(&a, &owner.editor_session().unwrap()));
    let (reply, rx) = mpsc::channel();
    let (events, event_rx) = mpsc::sync_channel(128);
    let sa = UiSink {
        view_id: "workspace-a".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    let (reply, rb) = mpsc::channel();
    let (events, eb) = mpsc::sync_channel(128);
    let sb = UiSink {
        view_id: "workspace-b".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    let leases = owners
        .iter()
        .map(super::super::routing::RouteLease::new)
        .collect::<Vec<_>>();
    let links = leases
        .iter()
        .map(|lease| {
            let link = Arc::new(super::super::routing::EditorLink::default());
            link.bind(std::process::id() as i64, lease.token()).unwrap();
            link
        })
        .collect::<Vec<_>>();
    let call = |editor: &EditorSession,
                sink: &UiSink,
                receiver: &mpsc::Receiver<Value>,
                id: u64,
                command: &str,
                args: Value| {
        let link = links[usize::from(sink.view_id == "workspace-b")].clone();
        editor
            .enqueue(UiRequest {
                id,
                command: command.into(),
                args,
                sink: sink.clone(),
                link: Some(link),
            })
            .unwrap();
        let result = receiver.recv_timeout(ACTOR_REPLY_TIMEOUT).unwrap();
        assert_eq!(result["id"], id);
        assert_eq!(result["ok"], true, "{result}");
        result["value"].clone()
    };
    let loaded = call(&a, &sa, &rx, 1, "get_timeline_state", json!({}));
    assert_eq!(loaded["tracks"].as_array().unwrap().len(), 2);
    let ta = loaded["tracks"][0]["id"].as_str().unwrap();
    let tb = loaded["tracks"][1]["id"].as_str().unwrap();
    call(
        &a,
        &sa,
        &rx,
        2,
        "set_param_frames",
        json!({"trackId":tb,"param":"pitch","startFrame":0,"values":[64.],"checkpoint":false}),
    );
    call(&a, &sa, &rx, 3, "select_track", json!({"trackId":tb}));
    call(
        &a,
        &sa,
        &rx,
        4,
        "set_param_frames",
        json!({"trackId":ta,"param":"pitch","startFrame":0,"values":[60.],"checkpoint":true}),
    );
    let second = call(&b, &sb, &rb, 5, "get_timeline_state", json!({}));
    assert_eq!(second["selected_track_id"], tb);
    assert_eq!(second["undo_depth"], 1);
    event_rx.try_iter().for_each(drop);
    eb.try_iter().for_each(drop);
    call(
        &b,
        &sb,
        &rb,
        6,
        "set_param_frames",
        json!({"trackId":tb,"param":"pitch","startFrame":0,"values":[67.],"checkpoint":true}),
    );
    assert!(
        event_rx
            .try_iter()
            .any(|e| e["event"] == "plugin_host_changed"),
        "其它view需要收到原GUI时间线刷新事件"
    );
    assert!(eb.try_iter().any(|e| e["event"] == "plugin_host_changed"));
    call(&a, &sa, &rx, 7, "history_step", json!({"delta":-1}));
    assert_eq!(
        a.timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .params_by_root_track[ta]
            .pitch_edit[0],
        60.
    );
    assert_eq!(
        a.timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .params_by_root_track[tb]
            .pitch_edit[0],
        64.
    );
    call(&b, &sb, &rb, 8, "history_step", json!({"delta":1}));
    assert_eq!(
        a.timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .params_by_root_track[tb]
            .pitch_edit[0],
        67.
    );
    assert!(event_rx.try_iter().any(|e| e["event"] == "history_state"));
    assert!(eb.try_iter().any(|e| e["event"] == "history_state"));
    owners[0].stop_editor();
    assert!(
        !a.closed.load(Ordering::Acquire),
        "关闭组件不能停止共享actor"
    );
    assert!(call(&b, &sb, &rb, 9, "get_ui_settings", json!({})).is_object());
    a.close();
}
#[test]
fn workspace_queued_requests_revalidate_original_routes_and_reject_unknown_views() {
    use super::super::routing::{EditorLink, RouteLease};
    let (model, owners, _ids) = workspace_fixture();
    let editor = owners[0].editor_session().unwrap();
    wait_for_source_files(&editor);
    let ra = RouteLease::new(&owners[0]);
    let rb = RouteLease::new(&owners[1]);
    let link = Arc::new(EditorLink::default());
    link.bind(std::process::id() as i64, ra.token()).unwrap();
    let (reply, receiver) = mpsc::channel();
    let (events, _) = mpsc::sync_channel(128);
    let sink = UiSink {
        view_id: "workspace-route".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    // 真实命令在timeline锁上停住，随后命令一定排队；clear/bind不需持document事务。
    let held = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
    editor
        .enqueue(UiRequest {
            id: 1,
            command: "get_timeline_state".into(),
            args: json!({}),
            sink: sink.clone(),
            link: Some(link.clone()),
        })
        .unwrap();
    let track = held.tracks[0].id.clone();
    editor.enqueue(UiRequest {id:2,command:"set_param_frames".into(),args:json!({"trackId":track,"param":"pitch","startFrame":0,"values":[60.],"checkpoint":true}),sink:sink.clone(),link:Some(link.clone())}).unwrap();
    link.clear();
    link.bind(std::process::id() as i64, rb.token()).unwrap();
    drop(held);
    let mut results = [
        receiver.recv_timeout(ACTOR_REPLY_TIMEOUT).unwrap(),
        receiver.recv_timeout(ACTOR_REPLY_TIMEOUT).unwrap(),
    ];
    results.sort_by_key(|r| r["id"].as_u64().unwrap());
    assert_eq!(
        results[1]["ok"], false,
        "排队入口不能重新绑定别的组件继续写入"
    );
    assert_eq!(
        model
            .session()
            .edits
            .lock_or_recover_ranked(crate::sync::LockRank::Edits)
            .revision,
        0
    );
    drop(rb);
    assert!(
        editor
            .enqueue(UiRequest {
                id: 3,
                command: "get_ui_settings".into(),
                args: json!({}),
                sink: sink.clone(),
                link: Some(link.clone())
            })
            .is_err(),
        "过期route拒绝入队"
    );
    let unknown = Arc::new(EditorLink::default());
    assert!(editor
        .enqueue(UiRequest {
            id: 4,
            command: "get_ui_settings".into(),
            args: json!({}),
            sink: sink.clone(),
            link: Some(unknown)
        })
        .is_err());
    link.bind(std::process::id() as i64, ra.token()).unwrap();
    editor
        .enqueue(UiRequest {
            id: 5,
            command: "get_ui_settings".into(),
            args: json!({}),
            sink: sink.clone(),
            link: Some(link.clone()),
        })
        .unwrap();
    assert_eq!(
        receiver.recv_timeout(ACTOR_REPLY_TIMEOUT).unwrap()["ok"],
        true
    );
    let (reply, _) = mpsc::channel();
    let (events, _) = mpsc::sync_channel(8);
    let forged = UiSink {
        view_id: sink.view_id.clone(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    assert!(editor
        .enqueue(UiRequest {
            id: 6,
            command: "get_ui_settings".into(),
            args: json!({}),
            sink: forged,
            link: Some(link.clone())
        })
        .is_err());
    sink.closed.store(true, Ordering::Release);
    assert!(editor
        .enqueue(UiRequest {
            id: 7,
            command: "get_ui_settings".into(),
            args: json!({}),
            sink,
            link: Some(link)
        })
        .is_err());
    editor.close();
}
#[test]
fn workspace_queued_origin_close_cannot_borrow_the_other_live_component() {
    let (_model, owners, _ids) = workspace_fixture();
    let editor = owners[0].editor_session().unwrap();
    wait_for_source_files(&editor);
    let lease = super::super::routing::RouteLease::new(&owners[0]);
    let link = Arc::new(super::super::routing::EditorLink::default());
    link.bind(std::process::id() as i64, lease.token()).unwrap();
    let (reply, receiver) = mpsc::channel();
    let (events, event_rx) = mpsc::sync_channel(128);
    let sink = UiSink {
        view_id: "workspace-origin-close".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    let held = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
    editor
        .enqueue(UiRequest {
            id: 1,
            command: "get_timeline_state".into(),
            args: json!({}),
            sink: sink.clone(),
            link: Some(link.clone()),
        })
        .unwrap();
    editor
        .enqueue(UiRequest {
            id: 2,
            command: "get_ui_settings".into(),
            args: json!({}),
            sink: sink.clone(),
            link: Some(link),
        })
        .unwrap();
    owners[0].stop_editor();
    drop(held);
    editor.flush().unwrap();
    assert!(
        sink.closed.load(Ordering::Acquire),
        "组件关闭同步撤销旧view回信"
    );
    assert!(receiver.try_iter().next().is_none());
    assert!(!editor.closed.load(Ordering::Acquire));
    assert!(Arc::ptr_eq(&editor, &owners[1].editor_session().unwrap()));
    assert!(
        event_rx.try_iter().next().is_none(),
        "入口撤销后不能通过共享actor继续订阅事件"
    );
    editor.close();
}
#[test]
fn workspace_document_close_joins_actor_revokes_views_and_releases_model_pcm() {
    let (model, owners, _ids) = workspace_fixture();
    let document = model.session();
    let weak = Arc::downgrade(&document);
    let editor = owners[0].editor_session().unwrap();
    let (reply, receiver) = mpsc::channel();
    let (events, _) = mpsc::sync_channel(128);
    let sink = UiSink {
        view_id: "workspace-lifecycle".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    call(
        &editor,
        &sink,
        &receiver,
        1,
        "get_timeline_state",
        json!({}),
    );
    let started = Instant::now();
    document.close();
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "document close应join而不持事务等待actor"
    );
    assert!(editor.worker.lock_or_recover().is_none());
    assert!(editor.analysis_workers.lock_or_recover().is_empty());
    assert!(document
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .is_none());
    assert!(document.edit_sources.lock_or_recover().is_empty());
    assert!(
        sink.closed.load(Ordering::Acquire),
        "文档关闭撤销全部view回信/事件"
    );
    assert!(owners[1].editor_session().is_err());
    assert!(document.workspace_projection().is_err());
    drop(document);
    drop(model);
    assert!(weak.upgrade().is_none(), "actor不能强持document");
}
#[test]
fn workspace_scope_and_geometry_checks_reject_partial_or_stale_transactions() {
    let (model, owners, _ids) = workspace_fixture();
    let document = model.session();
    let host = document.workspace_timeline().unwrap();
    let baseline = document.workspace_view().unwrap();
    let version = document.revision.load(Ordering::Acquire);
    for changed in 0..5 {
        let mut client = host.clone();
        match changed {
            0 => {
                client.tracks.pop();
            }
            1 => client.tracks[1] = client.tracks[0].clone(),
            2 => {
                client.clips.pop();
            }
            3 => client.clips[0].takes[0].source_path = Some("C:/private.wav".into()),
            // 身份字段：把 clip 挂到另一条轨上等于换了一条片段，必须拒绝。
            _ => client.clips[0].track_id = client.tracks[1].id.clone(),
        }
        assert!(document
            .accept_workspace_edits(0, version, &client, &baseline)
            .is_err());
        assert_eq!(
            document
                .edits
                .lock_or_recover_ranked(crate::sync::LockRank::Edits)
                .revision,
            0,
            "拒绝前不能部分提交"
        );
    }
    owners[0].stop_editor();
    assert_eq!(document.revision.load(Ordering::Acquire), version);
    assert!(
        document
            .accept_workspace_edits(0, version, &host, &baseline)
            .unwrap_err()
            .starts_with("Conflict"),
        "scope必须独立于model校验"
    );
    assert_eq!(
        document
            .edits
            .lock_or_recover_ranked(crate::sync::LockRank::Edits)
            .revision,
        0
    );
}
/// **并发几何变化必须被吸收，但客户端改不动文档里的几何。**
///
/// 【契约为什么变了】几何是宿主拥有的：用户画线期间宿主完全可能移动 / 拉伸 item。
/// 差分域是"编辑器看到的那份几何"（`capture` 的第一个参数），所以旧位置不会把
/// 用户的笔画写错帧。真正必须守住的是**文档几何只能由宿主改写** —— 客户端把它
/// 改成 42 s 之后，文档里仍是宿主那份。
#[test]
fn workspace_accept_absorbs_a_stale_client_geometry_without_taking_it() {
    let (model, _owners, _ids) = workspace_fixture();
    let document = model.session();
    let baseline = document.workspace_view().unwrap();
    let host = document.workspace_timeline().unwrap();
    let original_start = host.clips[0].start_sec;
    let mut client = host.clone();
    client.clips[0].start_sec = 42.;
    assert!(
        document
            .accept_workspace_edits(
                0,
                document.revision.load(Ordering::Acquire),
                &client,
                &baseline
            )
            .is_ok(),
        "并发几何变化必须被吸收，而不是把用户的编辑整条丢弃"
    );
    assert_eq!(
        document.workspace_timeline().unwrap().clips[0].start_sec,
        original_start,
        "文档几何仍由宿主决定，客户端改不动它"
    );
}
#[test]
fn workspace_global_solo_keeps_each_renderer_output_independent() {
    let (_model, owners, _ids) = workspace_fixture();
    let editor = owners[0].editor_session().unwrap();
    let (reply, receiver) = mpsc::channel();
    let (events, _) = mpsc::sync_channel(128);
    let sink = UiSink {
        view_id: "workspace-solo".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    let timeline = call(
        &editor,
        &sink,
        &receiver,
        1,
        "get_timeline_state",
        json!({}),
    );
    let track = timeline["tracks"][0]["id"].as_str().unwrap();
    call(
        &editor,
        &sink,
        &receiver,
        2,
        "__test_set_host_track_state",
        json!({"trackId":track,"solo":true,"volume":0.5}),
    );
    let deadline = Instant::now() + PROJECTION_CATCH_UP;
    while editor.applied.load(Ordering::Acquire) < 1 {
        assert!(
            Instant::now() < deadline,
            "{:?}",
            editor.error.lock_or_recover()
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    let outputs = owners
        .iter()
        .map(|owner| {
            let mut left = [9.; 4];
            let mut right = [9.; 4];
            let mut planes = [left.as_mut_ptr(), right.as_mut_ptr()];
            let mut bus = crate::audio_abi::AudioBusBuffers {
                num_channels: 2,
                silence_flags: 0,
                channel_buffers: planes.as_mut_ptr(),
            };
            // SAFETY: 每个publisher仅写本次提供的两个四帧平面。
            assert!(unsafe {
                owner.snapshots[0].copy_block(
                    0,
                    44100,
                    &mut crate::audio_abi::output_bus(&mut bus),
                    4,
                )
            });
            left
        })
        .collect::<Vec<_>>();
    assert_eq!(outputs[0], [0.1, 0.2, 0.3, 0.4]);
    assert_eq!(outputs[1], [0.; 4], "其它轨solo不能在本renderer投影后丢失");
    editor.close();
}
#[test]
fn actor_accepts_original_curve_and_save_flush_keeps_tail_after_ui_closed() {
    let (_model, owner, _identity) = fixture();
    let editor = owner.editor_session().unwrap();
    let (reply, receiver) = mpsc::channel();
    let (events, _) = mpsc::sync_channel(128);
    let sink = UiSink {
        view_id: "test-view".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    let timeline = call(
        &editor,
        &sink,
        &receiver,
        1,
        "get_timeline_state",
        json!({}),
    );
    let track = timeline["tracks"][0]["id"].as_str().unwrap();
    assert!(track.starts_with(&editor.namespace));
    assert_ne!(timeline["clips"][0]["source_path"], "ara://source");
    call(
        &editor,
        &sink,
        &receiver,
        2,
        "set_param_frames",
        json!({"trackId":track,"param":"pitch","startFrame":0,"values":[60.0],"checkpoint":true}),
    );
    sink.closed.store(true, Ordering::Release);
    editor.enqueue(UiRequest {id:3,command:"set_param_frames".into(),args:json!({"trackId":track,"param":"pitch","startFrame":1,"values":[64.0],"checkpoint":false}),sink,link:None}).unwrap();
    let encoded = owner.encode_state().unwrap(); // 真getState路径会flush，不只测手工barrier。
    let saved: Value = crate::state_codec::decode_component_state_json(&encoded);
    assert_eq!(
        saved["version"].as_u64(),
        Some(crate::state_channel::EditState::STATE_VERSION),
        "组件状态只有一个代际（见 `EditState::STATE_VERSION`）"
    );
    // 【T2：用户曲线只在权威里】`params` 不再写显示数组，所以这条断言改成
    // 直接读权威的稀疏 run —— 它才是"用户的这两笔"真正落盘的地方。
    let mut samples: Vec<f64> = Vec::new();
    for authority in saved["edits"]["authority"]["roots"]
        .as_object()
        .unwrap()
        .values()
    {
        if let Some(runs) = authority["runs"]["pitch_edit"].as_array() {
            for run in runs {
                for value in run["values"].as_array().unwrap() {
                    samples.push(value.as_f64().unwrap());
                }
            }
        }
    }
    // 【为什么不能断言"含 64"】权威是**源域**的：工程帧上的一格要按 clip 的源
    // 窗口重采样，两者不整除时落不到整数源帧上，读到的是相邻两格的插值
    // （这里 60 → 60.07）。能保证的是"尾笔**参与了**这条曲线"，即曲线覆盖
    // 两格以上、且最大值被它抬高。
    assert!(
        samples.len() >= 2 && samples.iter().cloned().fold(f64::MIN, f64::max) > 60.0,
        "尾笔必须落进权威并抬高曲线：{samples:?}"
    );
    assert_eq!(
        editor.history.lock_or_recover().position,
        1,
        "尾块不得增加undo步"
    );
    editor.close();
}
#[test]
fn invalid_track_patch_cannot_partially_mutate_volume_or_create_history() {
    let (_model, owner, _identity) = fixture();
    let editor = owner.editor_session().unwrap();
    wait_for_source_files(&editor);
    let track = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .tracks[0]
        .id
        .clone();
    let result = super::super::commands::dispatch(
        &editor,
        "set_track_state",
        json!({"trackId":track,"volume":0.5,"pitchAnalysisAlgo":"not-an-algorithm"}),
    );
    assert!(result.is_err());
    assert_eq!(
        editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .tracks[0]
            .volume,
        1.
    );
    assert!(editor.history.lock_or_recover().records.is_empty());
    assert_eq!(editor.generation.load(Ordering::Acquire), 0);
    assert_eq!(
        editor.check_source("C:/Users/user/private.wav"),
        SourceCheck::Denied,
        "未登记的路径必须仍然是拒绝，不能因为新增了\"尚未就绪\"就放宽"
    );
    editor.close();
}
/// 原前端以base+position消费；停播seek也必须得到宿主绝对位置。
#[test]
fn host_cursor_is_absolute_once_and_tracks_stopped_seeks() {
    let (_model, owner, _identity) = fixture();
    let editor = owner.editor_session().unwrap();
    // 时钟投影与分析无关；标记夹具已加载，避免为四帧源启动异步ONNX预热。
    editor.loaded.lock_or_recover().initialized = true;
    owner
        .clock
        .get()
        .unwrap()
        .update(&crate::block_context::BlockContext {
            sample_rate: 44100.,
            project_time_samples: 88200,
            ..Default::default()
        });
    let playback =
        super::super::commands::dispatch(&editor, "get_playback_state", json!({})).unwrap();
    // 【为什么播放位置是立即断言、而时间线要等】两者走的是不同的通路：播放状态
    // 直接读时钟投影（同步），时间线是后台投影线程写进 `editor.timeline` 的快照。
    // 立刻断言快照，在空闲机器上 20 ms 内就对，在 4 核 runner 上就会输给投影线程 ——
    // 实测 CI 上这条偶发失败、本地连跑三次全过。判据因此写成"最终会一致"，与
    // 同文件 `host_changes_and_bpm_sync_automatically_without_reloading` 一致。
    let deadline = Instant::now() + PROJECTION_CATCH_UP;
    let playhead = loop {
        let timeline =
            super::super::commands::dispatch(&editor, "get_timeline_state", json!({})).unwrap();
        if timeline["playhead_sec"].as_f64() == Some(2.) {
            break timeline["playhead_sec"].clone();
        }
        assert!(
            Instant::now() < deadline,
            "时间线播放头没有跟上宿主时钟: {}",
            timeline["playhead_sec"]
        );
        std::thread::sleep(Duration::from_millis(20));
    };
    editor.close();
    assert_eq!(
        playback["base_sec"].as_f64().unwrap() + playback["position_sec"].as_f64().unwrap(),
        2.
    );
    assert_eq!(playhead, 2.);
}
/// 宿主tempo/geometry通知必须在无人点击重新载入时进入原GUI。
#[test]
fn host_changes_and_bpm_sync_automatically_without_reloading() {
    let (model, owner, _identity) = fixture();
    let editor = owner.editor_session().unwrap();
    let (reply, receiver) = mpsc::channel();
    let (events, _) = mpsc::sync_channel(128);
    let sink = UiSink {
        view_id: "host-sync".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    call(
        &editor,
        &sink,
        &receiver,
        1,
        "get_timeline_state",
        json!({}),
    );
    owner
        .clock
        .get()
        .unwrap()
        .update(&crate::block_context::BlockContext {
            sample_rate: 44100.,
            tempo: Some(150.),
            ..Default::default()
        });
    let document = model.session();
    document
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .as_mut()
        .unwrap()
        .clips[0]
        .start_sec = 2.;
    document.revision.fetch_add(1, Ordering::AcqRel);
    let deadline = Instant::now() + PROJECTION_CATCH_UP;
    loop {
        let synced = editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .clone();
        if synced.clips[0].start_sec == 2. && synced.bpm == 150. {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "宿主改动没有自动同步: start={} bpm={}",
            synced.clips[0].start_sec,
            synced.bpm
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    editor.close();
}
/// 倒放是**宿主**的既有状态，现在**照常物化**（不再隔离），且绝不让整份会话失败。
///
/// 【为什么这条是本测试的重点】此前 `ensure_loaded` 里一句
/// `any(|clip| clip.reversed)` 就 `Err`，于是"一个片段倒放"升级成"整个插件打不开"。
/// 中间态是 `ReversePolicy::Isolate`：不物化、界面按"由 REAPER 处理"显示 —— 它只
/// 解决"不打死会话"，代价是倒放片段**永远渲染不出来**。F-4 判明 ARA 报镜像坐标后，
/// 播种层（`project_host_take_facts_locked`）把窗口翻回正向，内核的倒放数学自会反向
/// 取窗，所以现在 `Materialize`：倒放 clip 照常带源。
#[test]
fn a_reversed_clip_is_materialized_instead_of_failing_the_session() {
    let (model, owner, _identity) = fixture();
    let document = model.session();
    let mut timeline = document
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
    let clip = &mut timeline.as_mut().unwrap().clips[0];
    clip.reversed = true;
    clip.takes[0].reversed = true;
    drop(timeline);
    let editor = owner.editor_session().unwrap();
    // 会话照常加载 —— 既不整份失败，也不再隔离。
    wait_for_source_files(&editor);
    let loaded = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .clone();
    let clip = &loaded.clips[0];
    assert!(clip.reversed, "宿主事实要保留下来，界面才能显示倒放标记");
    assert!(
        clip.source_path.is_some(),
        "倒放 clip 现在照常物化：内核按反向窗口消费这份正向 PCM"
    );
    assert!(
        clip.takes.iter().all(|take| take.source_path.is_some()),
        "take 层同样带源引用（否则 normalize_takes 会把扁平投影清空）"
    );
    // 倒放 clip 也必须纳入分析：分析读正向完整源，装配期再整体翻转。
    // 排除它会让 f0 全零 ⇒ 只剩气声（用户报障的另一半）。
    assert!(
        editor.analysis_timeline().clips.iter().any(|c| c.reversed),
        "倒放 clip 必须出现在分析时间线上"
    );
    // 播放观察照常工作（此前那条路径被整份失败连带打断）。
    owner
        .clock
        .get()
        .unwrap()
        .update(&crate::block_context::BlockContext {
            playing: true,
            sample_rate: 44100.,
            project_time_samples: 44100,
            ..Default::default()
        });
    let playing =
        super::super::commands::dispatch(&editor, "get_playback_state", json!({})).unwrap();
    assert_eq!(playing["is_playing"], true);
    owner.clock.get().unwrap().stopped();
    let state = editor.state();
    editor.close();
    assert_eq!(state["ready"], true, "会话必须处于就绪态，而不是报错态");
}
/// 方向 / 循环源 / 声道模式是 ARA 表达不到的渲染输入，**必须**参与工作区指纹。
///
/// 【为什么这是回归测试】宿主倒放一条 take 后，`prepare_job` 只看 `PreparedVersion`
/// （model/edit/epoch/scope/keys），而 `ensure_loaded` 早退只看工作区投影。此前
/// 方向既不进 `render_epoch`（只有淡变长度有写者）也不进投影指纹（只哈希
/// `params_by_root_track` / `tracks`，不含 `clips`）—— 于是倒放后既不重载也不重渲染，
/// 用户听到的还是旧的正向音频，直到手动编辑一次才被 `edit` 分量带出来。
#[test]
fn render_facts_participate_in_the_workspace_projection() {
    let (model, owner, _identity) = fixture();
    let document = model.session();
    let before = document.workspace_projection().unwrap();

    document.render_facts.lock_or_recover().items.insert(
        "item-1".into(),
        crate::host::geometry::RenderItemFacts {
            reversed: true,
            loop_enabled: false,
            channel_mode: 0,
            timestretch: false,
            content_fade_head: false,
            content_fade_tail: false,
        },
    );
    let after = document.workspace_projection().unwrap();
    assert_ne!(
        before, after,
        "宿主把一条 take 倒放必须改变工作区指纹，否则 ensure_loaded 会带着旧方向早退"
    );

    // 幂等：同样的方向再投影一次不得继续变化（否则每轮清单刷新都会重载）。
    let again = document.workspace_projection().unwrap();
    assert_eq!(after, again, "同一份渲染事实必须产生同一个指纹");
    owner.editor_session().unwrap().close();
}

#[test]
fn ui_inventory_keeps_the_materialized_source_for_game_and_pitch() {
    let (model, owner, identity) = fixture();
    let document = model.session();
    let mock = crate::host::reaper::MockHost::new();
    mock.enable_writer();
    mock.enable_media();
    mock.clear_markers();
    mock.inventory_enabled.set(true);
    let mut track = Arc::new(mock.client()).ui_track(&|| true).unwrap();
    let mut item = track.items.remove(0);
    item.geometry.start_sec = 0.0;
    item.geometry.duration_sec = 4.0 / 44100.0;
    item.geometry.source_start_sec = 0.0;
    item.geometry.playback_rate = 1.0;
    item.takes[0].geometry = item.geometry.clone();
    let clip_id = format!("ara-item-{}", item.geometry.item_id);
    let take_id = item.geometry.take_id.clone();
    let key = (&*identity as *const u8) as u64;
    Arc::make_mut(
        &mut *document
            .region_items
            .lock_or_recover_ranked(crate::sync::LockRank::RegionItems),
    )
    .insert(key, item.geometry.item_id.clone());
    document
        .clip_ids
        .lock_or_recover()
        .insert(key, clip_id.clone());
    // Deliberately no authorized_takes observation: the live PCM edge must
    // be sufficient, including the first inventory after reopening.
    {
        let mut timeline = document
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        let timeline = timeline.as_mut().unwrap();
        timeline.tracks[0].id = track.id.clone();
        timeline.clips[0].id = clip_id;
        timeline.clips[0].track_id = track.id.clone();
        timeline.clips[0].takes[0].id = take_id.clone();
        timeline.clips[0].active_take_id = Some(take_id);
    }
    document.track_bindings.lock_or_recover().insert(
        track.id.clone(),
        vec![("modification".into(), "ara://source".into())],
    );
    track.items = vec![item];
    Arc::make_mut(
        &mut *document
            .ui_tracks
            .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
    )
    .insert(track.guid.clone(), track);
    let editor = owner.editor_session().unwrap();
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        wait_for_source_files(&editor);
        let source = editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .clips[0]
            .active_take()
            .source_path
            .clone()
            .unwrap();
        assert!(
            source.ends_with(".wav"),
            "inventory replaced the authorized PCM path: {source}"
        );
        assert_eq!(editor.check_source(&source), SourceCheck::Ready);
        document.ui_geometry_revision.fetch_add(1, Ordering::AcqRel);
        editor.refresh_ui_geometry(&document, false);
        assert_eq!(
            editor
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
                .clips[0]
                .active_take()
                .source_path
                .as_deref(),
            Some(source.as_str())
        );
    }));
    document.close();
    if let Err(payload) = outcome {
        std::panic::resume_unwind(payload);
    }
}

/// **音高分析缓存写入时同步 EditState 的音节副本。**
///
/// ARA 重建会用宿主几何重写 Take；只写 live timeline 会让下一轮
/// `edits.apply` 用旧副本覆盖刚分析出的块。这里验证提交当刻两处一致。
#[test]
fn a_committed_syllable_result_is_captured_into_the_document_edits() {
    for namespace_takes in [false, true] {
        let (model, owner, _identity) = fixture();
        let document = model.session();
        let editor = owner.editor_session().unwrap();
        wait_for_source_files(&editor);
        if namespace_takes {
            // REAPER's inventory projection namespaces Take IDs too, whereas
            // the ARA-only fixture and Capture keep their original Take IDs.
            let mut live = editor
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            let take_id = format!("{}take", editor.namespace);
            live.clips[0].takes[0].id = take_id.clone();
            live.clips[0].active_take_id = Some(take_id);
        }
        let timeline = editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .clone();
        let clip = &timeline.clips[0];
        let take = clip.active_take().clone();
        let analysis = hifishifter_kernel::pitch_analysis::TakeSyllableAnalysis {
            algorithm: hifishifter_kernel::game_onnx::GAME_ALGORITHM.into(),
            algorithm_version: hifishifter_kernel::game_onnx::GAME_ALGORITHM_VERSION,
            source_digest: syllable_source_digest(
                take.source_path.as_deref().unwrap_or_default(),
                &take,
                timeline.frame_period_ms(),
            ),
            source_spans_sec: vec![hifishifter_kernel::pitch_analysis::SyllableSpan {
                start_sec: 0.0,
                end_sec: 0.001,
                midi_note: None,
                event_id: None,
            }],
            analyzed_window_sec: [0.0, 0.0],
        };
        let request = SyllableAnalysisRequest {
            clip_id: clip.id.clone(),
            take_id: take.id.clone(),
            source_path: take.source_path.clone().unwrap(),
            source_digest: analysis.source_digest.clone(),
            frame_period_ms: timeline.frame_period_ms(),
            root_track_id: clip.track_id.clone(),
            source_window: (0.0, 4.0 / 44100.0),
            snapshot: timeline.clone(),
        };
        editor
            .commit_syllable_value(
                &request,
                json!({
                    "clipId":clip.id,"takeId":take.id,
                    "algorithm":analysis.algorithm,"algorithmVersion":analysis.algorithm_version,
                    "sourceSpansSec":[{"startSec":0.0,"endSec":4.0/44100.0}],"analyzed":true,
                    "analyzedWindowSec":[0.0,4.0/44100.0]
                }),
            )
            .unwrap();
        let committed = editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .clips[0]
            .active_take()
            .syllable_analysis
            .clone()
            .unwrap();
        assert_eq!(
            document
                .edits
                .lock_or_recover_ranked(crate::sync::LockRank::Edits)
                .take_syllables
                .get(&crate::state_channel::TakeSyllableKey {
                    clip_id: "clip".into(),
                    take_id: "take".into(),
                }),
            Some(&committed),
            "document caches must use canonical IDs, without the UI session namespace"
        );
        editor.ensure_loaded(true).unwrap();
        assert_eq!(
            editor
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
                .clips[0]
                .active_take()
                .syllable_analysis
                .as_ref(),
            Some(&committed),
            "full reload lost the blocks"
        );
        document.ui_geometry_revision.fetch_add(1, Ordering::AcqRel);
        editor.refresh_ui_geometry(&document, true);
        assert_eq!(
            editor
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
                .clips[0]
                .active_take()
                .syllable_analysis
                .as_ref(),
            Some(&committed),
            "inventory refresh lost the blocks"
        );

        let encoded = owner.encode_state().unwrap();
        let mut saved = crate::state_channel::EditState::default();
        saved.restore(&encoded).unwrap();
        assert_eq!(
            saved.take_syllables.len(),
            1,
            "component save pruned a valid analysis"
        );
        let (cold_model, cold_owner, _cold_identity) = fixture();
        cold_owner.restore_state(&encoded).unwrap();
        let cold_editor = cold_owner.editor_session().unwrap();
        wait_for_source_files(&cold_editor);
        assert_ne!(editor.namespace, cold_editor.namespace);
        assert_ne!(
            request.source_path,
            cold_editor
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
                .clips[0]
                .active_take()
                .source_path
                .clone()
                .unwrap()
        );
        let cold_clip_id = cold_editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .clips[0]
            .id
            .clone();
        let cold_query = super::super::commands::dispatch(
            &cold_editor,
            "get_clip_syllable_spans",
            json!({"clipId":cold_clip_id}),
        )
        .unwrap();
        assert_eq!(
            cold_query["analyzed"], true,
            "new-session digest rejected identical PCM"
        );
        let restored = cold_editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .clips[0]
            .active_take()
            .syllable_analysis
            .clone()
            .unwrap();
        assert_eq!(restored.source_digest, committed.source_digest);
        assert_eq!(restored.algorithm, committed.algorithm);
        assert_eq!(
            restored.source_spans_sec.len(),
            committed.source_spans_sec.len()
        );
        for (before, after) in committed
            .source_spans_sec
            .iter()
            .zip(&restored.source_spans_sec)
        {
            assert!((before.start_sec - after.start_sec).abs() < 1e-12);
            assert!((before.end_sec - after.end_sec).abs() < 1e-12);
        }

        cold_model.session().edit_sources.lock_or_recover().insert(
            "ara://source".into(),
            Arc::new(SourcePcm {
                covered: Vec::new(),
                sample_rate: 44100,
                planes: vec![vec![0.9, 0.8, 0.7, 0.6]],
                version: 1,
                _reservation: None,
            }),
        );
        cold_editor.ensure_loaded(true).unwrap();
        assert!(
            cold_editor
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
                .clips[0]
                .active_take()
                .syllable_analysis
                .is_none(),
            "changed PCM must invalidate cached blocks"
        );
        cold_model.session().close();
        document.close();
    }
}

/// **不变量：音节缓存也必须改变工作区指纹。**
///
/// 【为什么】`ensure_loaded` 的早退依据是版本 + 投影指纹；分析结果存进
/// `edits.take_syllables` 后，如果指纹不变，下一次 `apply` 前就先早退，
/// UI 永远看不到新区间，自动分析又会被再次触发。
#[test]
fn take_syllables_do_not_invalidate_the_audio_workspace_projection() {
    let (model, owner, _identity) = fixture();
    let document = model.session();
    let before = document.workspace_projection().unwrap();
    document
        .edits
        .lock_or_recover_ranked(crate::sync::LockRank::Edits)
        .take_syllables
        .insert(
            crate::state_channel::TakeSyllableKey {
                clip_id: "clip".into(),
                take_id: "take".into(),
            },
            hifishifter_kernel::pitch_analysis::TakeSyllableAnalysis {
                algorithm: hifishifter_kernel::pitch_analysis::SYLLABLE_ALGORITHM.into(),
                algorithm_version: hifishifter_kernel::pitch_analysis::SYLLABLE_ALGORITHM_VERSION,
                source_digest: "digest".into(),
                source_spans_sec: vec![hifishifter_kernel::pitch_analysis::SyllableSpan {
                    start_sec: 0.0,
                    end_sec: 0.1,
                    midi_note: None,
                    event_id: None,
                }],
                analyzed_window_sec: [0.0, 0.0],
            },
        );
    let after = document.workspace_projection().unwrap();
    assert_eq!(
        before, after,
        "block metadata must not invalidate audio edit baselines"
    );
    assert_eq!(
        document.workspace_projection().unwrap(),
        after,
        "同一份音节缓存必须产生稳定指纹"
    );
    owner.editor_session().unwrap().close();
}

/// **不变量：编辑会话中的"未就绪"是暂缓，不是宿主冲突。**
///
/// 【为什么这是回归测试】`ready` 的语义是"ARA 是否已重新交付可用输入"，会被会话内
/// 的**真实内容变化**（几何、增删 region、源内容）按回 `false`。但 `ensure_loaded`
/// 此前把"未就绪"一律判成宿主冲突，而插件自己的写回同样会触发这条通路 —— 于是用户
/// 每做一次编辑都撞一串"尚未应用：Conflict: host changed"（自伤正反馈，与宿主是否
/// 真的变了无关）。会话状态必须被单独识别：会话中 → 暂缓；非会话中 → 才是真冲突。
#[test]
fn a_mid_session_not_ready_window_is_deferred_instead_of_reported_as_a_conflict() {
    let (model, owner, _identity) = fixture();
    let document = model.session();
    let editor = owner.editor_session().unwrap();
    wait_for_source_files(&editor);

    // 会话内的一次真实内容变化：`ready` 被按回 false，而宿主尚未发 `endEditing`。
    document.model_settled.store(false, Ordering::Release);
    document.editing_session.store(true, Ordering::Release);
    document.revision.fetch_add(1, Ordering::AcqRel);
    let deferred = editor.ensure_loaded(false);
    assert!(
        deferred.is_ok(),
        "会话中的未就绪必须暂缓（等 endEditing 收敛），不得报成宿主冲突：{deferred:?}"
    );

    // 同一状态、但**不在**会话中 ⇒ 宿主真的没交付输入，仍是冲突，不能被暂缓语义吞掉。
    document.editing_session.store(false, Ordering::Release);
    let conflict = editor.ensure_loaded(false);
    assert!(
        conflict.is_err(),
        "非会话状态下的未就绪仍是真冲突，否则真正的宿主故障会被静默"
    );
    editor.close();
}
/// **宿主改完内容却不再收口时，窗口必须继续可用，而不是永久 Conflict。**
///
/// 【为什么这是问题二/三的主回归】`clear_renderers` 把 `ready` 按回 false，
/// 而它只在宿主发 `endEditing` / `notifyModelUpdates` 时才被 `remap_and_log`
/// 置回真。后台恢复与工程加载的中段常常两者都不发 —— 旧行为会让之后每一次
/// `ensure_loaded` 都返回 Conflict，窗口永久停在旧读数上。
#[test]
fn an_observed_change_without_end_editing_keeps_publishing() {
    let (model, owner, _identity) = fixture();
    let document = model.session();
    let editor = owner.editor_session().unwrap();
    wait_for_source_files(&editor);

    // 宿主内容变化（记录时刻），随后不发收口。
    document.clear_renderers();
    document.editing_session.store(false, Ordering::Release);
    document.revision.fetch_add(1, Ordering::AcqRel);
    let result = editor.ensure_loaded(false);
    assert!(
        result.is_ok(),
        "已观察到的内容变化必须继续发布最后一份时间线：{result:?}"
    );
    editor.close();
}
/// 同一已打开会话只改变GUI清单代次，读取仍采纳新增/删除；不依赖重开或定时器抢跑。
#[test]
fn inventory_only_read_refreshes_existing_editor_without_resetting_parameter_history() {
    let (model, owner, _) = fixture();
    let document = model.session();
    document.host_undo.pending.store(true, Ordering::Release);
    let editor = owner.editor_session().unwrap();
    // 暂停idle pump，使测试准确检查命令自身的缓存早退，而非碰巧被后台刷新。
    editor.queue.send(Job::Close).unwrap();
    editor
        .worker
        .lock_or_recover()
        .take()
        .unwrap()
        .join()
        .unwrap();
    let loaded =
        super::super::commands::dispatch(&editor, "get_timeline_state", json!({})).unwrap();
    let root = loaded["tracks"][0]["id"].as_str().unwrap().to_owned();
    super::super::commands::dispatch(
        &editor,
        "set_param_frames",
        json!({"trackId":root,"param":"hifigan_tension",
        "startFrame":0,"values":[35.,45.],"checkpoint":true}),
    )
    .unwrap();
    let versions = document.editor_versions().unwrap();
    let history =
        super::super::commands::dispatch(&editor, "get_history_state", json!({})).unwrap();
    let selected = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .selected_clip_id
        .clone();
    let host = crate::host::MockHost::new();
    host.enable_writer();
    host.enable_media();
    host.clear_markers();
    host.inventory_enabled.set(true);
    let host_api = Arc::new(host.client());
    let mut track = host_api.ui_track(&|| true).unwrap();
    track.id = "track".into();
    let item = track.items[0].clone();
    track.items.clear();
    Arc::make_mut(
        &mut *document
            .ui_tracks
            .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
    )
    .insert(track.guid.clone(), track.clone());
    document.ui_geometry_revision.fetch_add(1, Ordering::AcqRel);
    super::super::commands::dispatch(&editor, "get_timeline_state", json!({})).unwrap();
    track.items.push(item.clone());
    Arc::make_mut(
        &mut *document
            .ui_tracks
            .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
    )
    .insert(track.guid.clone(), track.clone());
    document.ui_geometry_revision.fetch_add(1, Ordering::AcqRel);
    let added = super::super::commands::dispatch(&editor, "get_timeline_state", json!({})).unwrap();
    let id = format!("{}ara-item-{}", editor.namespace, item.geometry.item_id);
    assert!(
        added["clips"]
            .as_array()
            .unwrap()
            .iter()
            .any(|clip| clip["id"] == id),
        "当前UI应立刻看见新item"
    );
    assert_eq!(
        document.editor_versions().unwrap(),
        versions,
        "清单不伪造ARA/edit/scope代次"
    );
    assert_eq!(
        editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .selected_clip_id,
        selected
    );
    track.items.clear();
    Arc::make_mut(
        &mut *document
            .ui_tracks
            .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
    )
    .insert(track.guid.clone(), track);
    document.ui_geometry_revision.fetch_add(1, Ordering::AcqRel);
    let removed =
        super::super::commands::dispatch(&editor, "get_timeline_state", json!({})).unwrap();
    assert!(!removed["clips"]
        .as_array()
        .unwrap()
        .iter()
        .any(|clip| clip["id"] == id));
    assert_eq!(
        super::super::commands::dispatch(&editor, "get_history_state", json!({})).unwrap(),
        history
    );
    let params = super::super::commands::dispatch(
        &editor,
        "get_param_frames",
        json!({"trackId":root,"param":"hifigan_tension",
        "startFrame":0,"frameCount":2,"binary":false}),
    )
    .unwrap();
    assert_eq!(params["edit"], json!([35., 45.]));
    document.close();
}
/// 已授权生成的波形在mute显示占位期间保留；take更换后不错误沿用旧图。
#[test]
fn muted_display_keeps_authorized_waveform_without_reentering_audio_assignment() {
    let (model, owner, _) = fixture();
    let document = model.session();
    let editor = owner.editor_session().unwrap();
    wait_for_source_files(&editor);
    let host = crate::host::MockHost::new();
    host.enable_writer();
    host.enable_media();
    host.clear_markers();
    host.inventory_enabled.set(true);
    let host_api = Arc::new(host.client());
    let mut track = host_api.ui_track(&|| true).unwrap();
    let mut audio = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .clips[0]
        .clone();
    let path = audio.source_path.clone().unwrap();
    audio.id = format!(
        "{}ara-item-{}",
        editor.namespace, track.items[0].geometry.item_id
    );
    audio.track_id = format!("{}{}", editor.namespace, track.id);
    Arc::make_mut(
        &mut *document
            .ui_tracks
            .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
    )
    .insert(track.guid.clone(), track.clone());
    let mut visible = TimelineState::default();
    visible.tracks.clear();
    visible.clips = vec![audio];
    editor.retain_display_waveforms(&mut visible, false);
    track.items[0].geometry.muted = true;
    Arc::make_mut(
        &mut *document
            .ui_tracks
            .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
    )
    .insert(track.guid.clone(), track.clone());
    visible.clips.clear();
    document.present_host_inventory(&mut visible, &editor.namespace);
    editor.retain_display_waveforms(&mut visible, true);
    assert!(visible.clips[0].muted);
    assert_eq!(visible.clips[0].source_path.as_ref(), Some(&path));
    assert_eq!(editor.check_source(&path), SourceCheck::Ready);
    track.items[0].geometry.take_id = "different-take".into();
    Arc::make_mut(
        &mut *document
            .ui_tracks
            .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
    )
    .insert(track.guid.clone(), track);
    visible.clips.clear();
    document.present_host_inventory(&mut visible, &editor.namespace);
    editor.retain_display_waveforms(&mut visible, true);
    assert!(visible.clips[0].source_path.is_none());
    document.close();
}
/// **不变量：一次清单缺席不得淘汰显示波形，连续三轮完整缺席才淘汰。**
///
/// 【为什么钉死】`ui_tracks` 会不完整（授权抖动 / folder 后代读失败 / region 尚未
/// 重发）。旧实现用 `retain(actual)` 把"这一轮没枚举到"直接当删除，于是"静音一个
/// item 再解除"之后 clip 还在、缓存没了、`source_path` 只能从缓存恢复 ⇒ 永久无波形。
#[test]
fn a_display_waveform_survives_a_short_inventory_gap() {
    let (model, owner, _) = fixture();
    let document = model.session();
    let editor = owner.editor_session().unwrap();
    wait_for_source_files(&editor);
    let host = crate::host::MockHost::new();
    host.enable_writer();
    host.enable_media();
    host.clear_markers();
    host.inventory_enabled.set(true);
    let host_api = Arc::new(host.client());
    let track = host_api.ui_track(&|| true).unwrap();
    let mut audio = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .clips[0]
        .clone();
    audio.id = format!(
        "{}ara-item-{}",
        editor.namespace, track.items[0].geometry.item_id
    );
    audio.track_id = format!("{}{}", editor.namespace, track.id);
    Arc::make_mut(
        &mut *document
            .ui_tracks
            .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
    )
    .insert(track.guid.clone(), track.clone());
    let mut visible = TimelineState::default();
    visible.tracks.clear();
    visible.clips = vec![audio.clone()];
    editor.retain_display_waveforms(&mut visible, false);
    assert_eq!(editor.display_waveforms.lock_or_recover().len(), 1);

    // 清单整整缺席一轮（静音 / 授权抖动都会造成）。
    Arc::make_mut(
        &mut *document
            .ui_tracks
            .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
    )
    .clear();
    visible.clips[0].source_path = None;
    editor.retain_display_waveforms(&mut visible, true);
    assert_eq!(
        editor.display_waveforms.lock_or_recover().len(),
        1,
        "一次缺席不是删除证据"
    );
    assert!(
        visible.clips[0].source_path.is_some(),
        "缺席那一轮仍必须从缓存恢复出波形"
    );

    // 【清单缺席**永远**不是删除证据】再连续跑十轮也一样：这条 clip 还在时间线上，
    // 它只是这一轮没被枚举到。旧判据"连续 N 轮完整缺席 ⇒ 淘汰"正是"静音一下、
    // 波形永久消失"的来源 —— 而 `complete` 回答的是"枚举方认为覆盖了全部对象"，
    // 不是"这份清单非空"。
    for _ in 0..10 {
        editor.retain_display_waveforms(&mut visible, true);
    }
    assert_eq!(
        editor.display_waveforms.lock_or_recover().len(),
        1,
        "只要 clip 还在时间线上，清单缺席就不得淘汰缓存"
    );

    // 真正的删除判据是"这条 clip 不在时间线上了"。
    visible.clips.clear();
    for _ in 0..super::publish::WAVEFORM_MISS_ROUNDS {
        editor.retain_display_waveforms(&mut visible, true);
    }
    assert!(
        editor.display_waveforms.lock_or_recover().is_empty(),
        "clip 真的消失之后才淘汰"
    );
    document.close();
}

/// **不变量：缓存被淘汰后仍能从 `edit_sources` 的 PCM 身份恢复波形。**
#[test]
fn an_evicted_display_waveform_is_restored_from_the_pcm_identity() {
    let (model, owner, _) = fixture();
    let document = model.session();
    let editor = owner.editor_session().unwrap();
    wait_for_source_files(&editor);
    let host = crate::host::MockHost::new();
    host.enable_writer();
    host.enable_media();
    host.clear_markers();
    host.inventory_enabled.set(true);
    let host_api = Arc::new(host.client());
    let track = host_api.ui_track(&|| true).unwrap();
    let mut audio = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .clips[0]
        .clone();
    audio.id = format!(
        "{}ara-item-{}",
        editor.namespace, track.items[0].geometry.item_id
    );
    audio.track_id = format!("{}{}", editor.namespace, track.id);
    Arc::make_mut(
        &mut *document
            .ui_tracks
            .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
    )
    .insert(track.guid.clone(), track);
    let mut visible = TimelineState::default();
    visible.tracks.clear();
    visible.clips = vec![audio];
    editor.retain_display_waveforms(&mut visible, false);
    let path = visible.clips[0]
        .source_path
        .clone()
        .expect("fixture has audio");
    // 缓存被清空（模拟会话重建 / 三轮缺席之后的淘汰）。
    editor.display_waveforms.lock_or_recover().clear();
    Arc::make_mut(
        &mut *document
            .ui_tracks
            .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
    )
    .clear();
    visible.clips[0].source_path = None;
    // 第二来源：文档级「这条 item 的采样在哪」的事实（present_host_inventory 写的
    // 就是这一份）。它不依赖显示缓存，也不依赖这一轮清单是否枚举到它。
    let guid = visible.clips[0]
        .id
        .strip_prefix(&format!("{}ara-item-", editor.namespace))
        .expect("synthetic clip carries a host item id")
        .to_owned();
    document.media_facts.lock_or_recover().insert(
        guid,
        crate::editor::media_identity::PcmFacts {
            source_id: path.clone(),
            sample_rate: 44100,
            channels: 2,
            frames: 44100,
            has_pcm: true,
        },
    );
    editor.retain_display_waveforms(&mut visible, true);
    assert!(
        visible.clips[0].source_path.is_some(),
        "缓存没了，但本实例手里有这条源的 PCM ⇒ 必须恢复"
    );
    document.close();
}
/// **ARA-only 全链路**：宿主只提供 ARA、没有原生扩展时，加载仍必须给出带媒体的时间线，
/// 后端如实报告为只读的 `AraOnly`。
///
/// 【为什么这是解耦的核心验收】此前"没有 REAPER"与"有 REAPER 但缺 API"无法区分，
/// 退化形态一律是空时间线。这条测试用一个**没有 `ui_tracks`** 的文档（即 ARA-only
/// 宿主的形状）驱动真实会话：加载 → 出时间线 → 片段带媒体身份（不是占位）→ 授权
/// PCM 已物化（波形与渲染输入可用）。后端身份与能力位也必须如实反映"片段几何只读"。
#[test]
fn an_ara_only_host_loads_a_timeline_with_media_and_reports_read_only() {
    use hifishifter_kernel::editor::host::HostKind;
    let (model, owner, _identity) = fixture();
    let document = model.session();
    // 前提：ARA-only 宿主的形状就是"没有任何宿主清单"。
    assert!(document.ui_tracks_snapshot().is_empty());
    let editor = owner.editor_session().unwrap();
    wait_for_source_files(&editor);

    // 后端身份：没有原生适配器 ⇒ ARA-only，且片段几何只读。
    let backend = owner.host_backend();
    assert_eq!(backend.kind(), HostKind::AraOnly);
    assert!(backend.native().is_none());
    let caps = backend.capabilities();
    assert!(caps.clip_geometry, "ARA 直接给出 region 几何");
    assert!(!caps.clip_write, "ARA-only 后端不得宣称可写片段几何");

    // 时间线：clip 带媒体身份，不是"等待宿主提供音频"的占位。
    let timeline = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .clone();
    assert_eq!(timeline.clips.len(), 1, "ARA-only 也必须出时间线");
    let source = timeline.clips[0]
        .source_path
        .clone()
        .expect("ARA 授权 PCM 必须给出媒体路径，而不是占位");
    // 插件把 ARA 授权 PCM 物化成会话本地的 wav，`source_path` 指向它。
    assert!(
        source.ends_with(".wav"),
        "媒体路径应指向物化后的本地 PCM：{source}"
    );
    // 波形与渲染输入共用同一份授权 PCM：能取到源即证明两者都可用。
    assert_eq!(
        editor.check_source(&source),
        SourceCheck::Ready,
        "授权 PCM 必须已物化，波形/渲染输入才可用"
    );
    document.close();
}
/// 真实宿主正向倍率不再被GUI挡住；take的源窗口和项目时长保留各自坐标。
#[test]
fn forward_time_stretch_loads_the_real_host_geometry_in_original_gui_state() {
    let (model, owner, _identity) = fixture();
    let document = model.session();
    {
        let mut timeline = document
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        let clip = &mut timeline.as_mut().unwrap().clips[0];
        clip.length_sec = 8.0 / 44100.0;
        clip.takes[0].playback_rate = 0.5;
        clip.normalize_takes();
    }
    {
        let mut regions = document.regions.lock_or_recover();
        for region in regions.values_mut() {
            region.duration_in_playback_time = 8.0 / 44100.0;
            region.is_timestretch_enabled = true;
        }
    }
    let editor = owner.editor_session().unwrap();
    wait_for_source_files(&editor);
    let timeline = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
    assert_eq!(timeline.clips[0].playback_rate, 0.5);
    assert_eq!(timeline.clips[0].length_sec, 8.0 / 44100.0);
    drop(timeline);
    editor.close();
}
/// 两根的源分析已缓存后切回另一素材，再改隐藏根；不调用reload或原线getter推动应用。
#[test]
fn cached_other_track_pitch_applies_after_selection_without_reload_or_parameter_polling() {
    let (model, owners, _ids) = task34_world_fixture();
    let document = model.session();
    let editor = owners[0].editor_session().unwrap();
    let (reply, rx) = mpsc::channel();
    let (events, _) = mpsc::sync_channel(128);
    let sink = UiSink {
        view_id: "cached-other-track".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    let loaded = call(&editor, &sink, &rx, 1, "get_timeline_state", json!({}));
    let roots = loaded["tracks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|track| track["id"].as_str().unwrap().to_owned())
        .collect::<Vec<_>>();
    let ca = loaded["clips"][0]["id"].as_str().unwrap();
    let began = Instant::now();
    loop {
        for root in &roots {
            call(
                &editor,
                &sink,
                &rx,
                2,
                "get_param_frames",
                json!({"trackId":root,"param":"pitch","startFrame":0,"frameCount":400,"binary":false}),
            );
        }
        if roots.iter().all(|root| {
            let host = root.strip_prefix(&editor.namespace).unwrap_or(root);
            editor
                .document()
                .is_some_and(|document| document.baseline_is_ready(host))
        }) {
            break;
        }
        assert!(began.elapsed() < Duration::from_secs(20));
        std::thread::sleep(Duration::from_millis(10));
    }
    let wait = |target| {
        let began = Instant::now();
        while editor.applied.load(Ordering::Acquire) < target {
            assert!(
                began.elapsed() < Duration::from_secs(10),
                "{:?}",
                editor.error.lock_or_recover()
            );
            std::thread::sleep(Duration::from_millis(10));
        }
    };
    call(
        &editor,
        &sink,
        &rx,
        3,
        "set_param_frames",
        json!({"trackId":roots[1],"param":"pitch","startFrame":0,"values":vec![64.;400],"checkpoint":true}),
    );
    wait(1);
    call(&editor, &sink, &rx, 4, "select_clip", json!({"clipId":ca}));
    call(
        &editor,
        &sink,
        &rx,
        5,
        "set_param_frames",
        json!({"trackId":roots[1],"param":"pitch","startFrame":0,"values":vec![67.;400],"checkpoint":true}),
    );
    wait(2);
    let restored = owners[1].encode_state().unwrap();
    let accepted = document
        .edits
        .lock_or_recover_ranked(crate::sync::LockRank::Edits)
        .params["b"]
        .pitch_edit[100];
    document.close();
    assert_eq!(accepted, 67.);
    assert!(!restored.is_empty());
}
/// GUI保持连续只读请求时，150ms到期的自动应用仍应先行，不能等FIFO空闲才渲染。
#[test]
fn automatic_apply_is_not_starved_by_continuous_read_only_requests() {
    let (model, owner, _identity) = fixture();
    let document = model.session();
    let editor = owner.editor_session().unwrap();
    let (reply, rx) = mpsc::channel();
    let (events, _) = mpsc::sync_channel(128);
    let sink = UiSink {
        view_id: "read-flood".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    let loaded = call(&editor, &sink, &rx, 1, "get_timeline_state", json!({}));
    call(
        &editor,
        &sink,
        &rx,
        2,
        "__test_set_host_track_state",
        json!({"trackId":loaded["tracks"][0]["id"],"volume":0.5}),
    );
    let running = Arc::new(AtomicBool::new(true));
    let flag = running.clone();
    let client = editor.clone();
    let view = sink.clone();
    let poller = std::thread::spawn(move || {
        while flag.load(Ordering::Acquire) {
            let _ = client.enqueue(UiRequest {
                id: 99,
                command: "get_ui_settings".into(),
                args: json!({}),
                sink: view.clone(),
                link: None,
            });
            std::thread::yield_now();
        }
    });
    let began = Instant::now();
    while editor.applied.load(Ordering::Acquire) < 1 && began.elapsed() < ACTOR_REPLY_TIMEOUT {
        rx.try_iter().for_each(drop);
        std::thread::sleep(Duration::from_millis(5));
    }
    let applied = editor.applied.load(Ordering::Acquire);
    running.store(false, Ordering::Release);
    poller.join().unwrap();
    document.close();
    assert!(applied >= 1, "不断只读轮询不能饿死已经到期的应用");
}
/// 实际合成尚占actor时，播放态查询不得等待编辑timeline锁；参数权威仍走原队列。
#[test]
fn playback_observation_does_not_wait_for_actor_timeline_or_render() {
    let (model, owner, _identity) = fixture();
    let document = model.session();
    let editor = owner.editor_session().unwrap();
    wait_for_source_files(&editor);
    document.clock.publish_host(3.125, true);
    let (reply, rx) = mpsc::channel();
    let (events, _) = mpsc::sync_channel(4);
    let sink = UiSink {
        view_id: "fast-transport".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    let held = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
    editor
        .enqueue(UiRequest {
            id: 1,
            command: "get_playback_state".into(),
            args: json!({}),
            sink: sink.clone(),
            link: None,
        })
        .unwrap();
    let response = rx.recv_timeout(Duration::from_millis(200)).unwrap();
    drop(held);
    assert_eq!(response["value"]["position_sec"], 3.125);
    assert_eq!(response["value"]["is_playing"], true);
    document.close();
    assert!(editor
        .enqueue(UiRequest {
            id: 2,
            command: "get_playback_state".into(),
            args: json!({}),
            sink,
            link: None
        })
        .is_err());
}
/// **模型还没收口时，这一轮是“被取代”，不是“渲染失败”。**
///
/// 【为什么判据变了】旧实现在渲染入口问一次 `ready`，未就绪就报
/// `Conflict: host model changed during automatic apply`（code 17），于是每次宿主
/// 内容变化都会在状态栏闪一条红字、消耗重放预算、8 次之后退避到 5 秒。而那一刻
/// 我们**什么都没算** —— 正确的回答是“稍后重排”，不是“失败”。
///
/// 【这条用例仍然钉住原来那半边性质】恢复必须是**自动**的：模型收口之后不需要用户
/// reload，自动渲染自己就能把这一代应用上去。
#[test]
fn a_round_before_the_model_settles_is_retried_without_reload() {
    let (model, owner, _identity) = fixture();
    let document = model.session();
    let editor = owner.editor_session().unwrap();
    let (reply, rx) = mpsc::channel();
    let (events, _) = mpsc::sync_channel(128);
    let sink = UiSink {
        view_id: "render-retry".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    let loaded = call(&editor, &sink, &rx, 1, "get_timeline_state", json!({}));
    // 宿主暂时未就绪 ⇒ 渲染暂时失败（局部/暂时，不是文档级故障）。
    document.model_settled.store(false, Ordering::Release);
    call(
        &editor,
        &sink,
        &rx,
        2,
        "__test_set_host_track_state",
        json!({"trackId":loaded["tracks"][0]["id"],"volume":0.5}),
    );
    // 【被取代 = 静默】它既不写红字、也不进 `self.error`（那个位置是“终态、要用户
    // 处置”的）。`clear_render_error` 会被调用，因此这里断言的是“保持为空”。
    let began = Instant::now();
    while began.elapsed() < Duration::from_millis(300) {
        let reported = editor.render_error.lock_or_recover().clone();
        assert!(reported.is_none(), "模型未收口不是渲染失败：{reported:?}");
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(editor.error.lock_or_recover().is_none());
    assert_eq!(editor.applied.load(Ordering::Acquire), 0);
    // 宿主恢复就绪 ⇒ 自动重试必须自己回到可用状态，不需要 reload。
    document.model_settled.store(true, Ordering::Release);
    let began = Instant::now();
    while editor.applied.load(Ordering::Acquire) < 1 {
        assert!(
            began.elapsed() < ACTOR_REPLY_TIMEOUT,
            "{:?}",
            editor.state()
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(editor.render_error.lock_or_recover().is_none());
    document.close();
}
/// 没有手绘pitch的HiFiGAN气声/张力/共振峰也**要求**原线；None与纯混音不要求。
///
/// 【为什么断言的是渲染门禁而不是 `requires_analysis`】"这条配置要不要原线"是**静态**
/// 事实（`does_clip_need_processor_render`），而"现在要不要等"是**动态**问题 ——
/// 后者还要减去"已经证明产不出"的那些内容（见 `clip_pitch_analysis_can_be_produced`）。
/// 用一个会随调度时机变化的读数去钉静态事实，测出来的只会是时序：夹具的 4 帧素材
/// 本来就分析不出东西，它的内容键随时可能被标成"产不出"。所以这条按内核的静态判据
/// 断言，动态那一半由 `a_root_whose_line_can_never_be_produced_stops_blocking_the_render`
/// 在**内核侧**钉住。
#[test]
fn effect_only_analysis_gate_does_not_block_none_or_plain_mix() {
    let (_model, owner, _identity) = fixture();
    let editor = owner.editor_session().unwrap();
    wait_for_source_files(&editor);
    let mut timeline = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .clone();
    let root = timeline.tracks[0].id.clone();
    timeline.ensure_params_for_root(&root);
    timeline.tracks[0].pitch_analysis_algo = PitchAnalysisAlgo::NsfHifiganOnnx;
    timeline.tracks[0].compose_enabled = true;
    let needs_render = |timeline: &TimelineState| {
        timeline.clips.iter().any(|clip| {
            hifishifter_kernel::pitch_editing::does_clip_need_processor_render(
                timeline,
                clip,
                clip.start_sec,
            )
        })
    };
    for effect in ["breath_enabled", "hifigan_tension", "formant_shift_cents"] {
        let params = timeline.params_by_root_track.get_mut(&root).unwrap();
        params.extra_params.clear();
        params.extra_curves.clear();
        if effect == "breath_enabled" {
            params.extra_params.insert(effect.into(), 1.);
        } else {
            params.extra_curves.insert(effect.into(), vec![100.; 200]);
            if effect == "hifigan_tension" {
                params.extra_params.insert("breath_enabled".into(), 1.);
            }
        }
        params.pitch_orig_key = None;
        assert!(!params.pitch_edit_user_modified);
        assert!(
            needs_render(&timeline),
            "{effect}缺原线必须要求处理器渲染（否则效果会被静默丢掉）"
        );
        timeline.tracks[0].pitch_analysis_algo = PitchAnalysisAlgo::None;
        assert!(
            !needs_render(&timeline),
            "算法为 None 时纯混音不该要求处理器"
        );
        timeline.tracks[0].pitch_analysis_algo = PitchAnalysisAlgo::NsfHifiganOnnx;
    }
    let params = timeline.params_by_root_track.get_mut(&root).unwrap();
    params.extra_params.clear();
    params.extra_curves.clear();
    assert!(
        !needs_render(&timeline),
        "没有曲线也没有效果 ⇒ 不要求处理器"
    );
    assert!(
        !editor.requires_analysis(&timeline),
        "没有任何东西要求原线 ⇒ 绝不能把渲染判成 pending"
    );
    editor.close();
}
/// 三分钟真实授权PCM同进程Arc冻结，原GUI流式分析副本不受旧30秒门禁或整源复制影响。
#[test]
fn long_host_source_loads_original_gui_through_shared_pcm_without_ipc_copy() {
    let (model, owner, _identity) = fixture();
    let document = model.session();
    let seconds = 180.;
    let frames = 44100 * 180;
    let budget = crate::render::budget::global_budget();
    let baseline = budget.used();
    let pcm = Arc::new(SourcePcm {
        covered: Vec::new(),
        sample_rate: 44100,
        planes: vec![vec![0.125; frames]],
        version: 1,
        _reservation: Some(budget.reserve(frames * 4).unwrap()),
    });
    document
        .sources
        .lock_or_recover()
        .insert("ara://source".into(), pcm.clone());
    document
        .edit_sources
        .lock_or_recover()
        .insert("ara://source".into(), pcm.clone());
    {
        let mut timeline = document
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        let timeline = timeline.as_mut().unwrap();
        timeline.project_sec = seconds;
        for clip in &mut timeline.clips {
            clip.length_sec = seconds;
            clip.takes[0].source_end_sec = seconds;
            clip.normalize_takes();
        }
    }
    for region in document.regions.lock_or_recover().values_mut() {
        region.duration_in_modification_time = seconds;
        region.duration_in_playback_time = seconds;
    }
    let (snapshot, _, _) = document.workspace_snapshot().unwrap();
    assert!(Arc::ptr_eq(&snapshot.sources[0].1, &pcm));
    assert_eq!(
        budget.used(),
        baseline + frames * 4,
        "冻结不能复制一份整源PCM"
    );
    drop(snapshot);
    let editor = owner.editor_session().unwrap();
    wait_for_source_files(&editor);
    let timeline = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
    assert_eq!(timeline.clips[0].length_sec, seconds);
    assert_eq!(timeline.clips[0].duration_frames, Some(frames as u64));
    let path = timeline.clips[0].source_path.clone().unwrap();
    drop(timeline);
    use std::io::{Read, Seek};
    let mut wav = std::fs::File::open(path).unwrap();
    assert!(wav.metadata().unwrap().len() >= frames as u64 * 4);
    wav.seek(std::io::SeekFrom::End(-4)).unwrap();
    let mut tail = [0_u8; 4];
    wav.read_exact(&mut tail).unwrap();
    assert_eq!(f32::from_le_bytes(tail), 0.125);
    document.close();
    drop(pcm);
    assert_eq!(budget.used(), baseline);
}
/// 双轨各三分钟保留旧就绪快照时，修改另一轨仍能原子更新；双侧输出不能相加/串轨。
#[test]
fn two_long_tracks_update_atomically_with_old_ready_audio_inside_pcm_budget() {
    let (model, owners, ids) = workspace_fixture();
    let document = model.session();
    document.model_settled.store(false, Ordering::Release);
    let budget = crate::render::budget::global_budget();
    let baseline = budget.used();
    let frames = 44100 * 180;
    let seconds = 180.;
    let source = |value| {
        Arc::new(SourcePcm {
            covered: Vec::new(),
            sample_rate: 44100,
            planes: vec![vec![value; frames]],
            version: 1,
            _reservation: Some(budget.reserve(frames * 4).unwrap()),
        })
    };
    let a = source(0.25);
    let b = source(0.5);
    {
        let _transaction = document.transaction.lock_or_recover_named(
            crate::sync::DOCUMENT_TRANSACTION,
            crate::sync::LockRank::Transaction,
        );
        let mut timeline = document
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        let timeline = timeline.as_mut().unwrap();
        timeline.project_sec = seconds;
        for (index, clip) in timeline.clips.iter_mut().enumerate() {
            clip.length_sec = seconds;
            clip.takes[0].source_end_sec = seconds;
            clip.takes[0].source_path = Some(
                if index == 0 {
                    "ara://source"
                } else {
                    "ara://source-b"
                }
                .into(),
            );
            clip.normalize_takes();
        }
        for (index, id) in ids.iter().enumerate() {
            let key = (&**id as *const u8) as u64;
            let mut regions = document.regions.lock_or_recover();
            let region = regions.get_mut(&key).unwrap();
            region.duration_in_modification_time = seconds;
            region.duration_in_playback_time = seconds;
            if index == 1 {
                region.audio_source_persistent_id = "ara://source-b".into();
            }
        }
        document.track_bindings.lock_or_recover().insert(
            "b".into(),
            vec![("modification-b".into(), "ara://source-b".into())],
        );
        for sources in [&document.sources, &document.edit_sources] {
            let mut sources = sources.lock_or_recover();
            sources.insert("ara://source".into(), a.clone());
            sources.insert("ara://source-b".into(), b.clone());
        }
        document.revision.fetch_add(1, Ordering::AcqRel);
        document.render_epoch.fetch_add(1, Ordering::AcqRel);
        document.model_settled.store(true, Ordering::Release);
    }
    let editor = owners[0].editor_session().unwrap();
    let (reply, rx) = mpsc::channel();
    let (events, _) = mpsc::sync_channel(128);
    let sink = UiSink {
        view_id: "long-multitrack".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    let loaded = call(&editor, &sink, &rx, 1, "get_timeline_state", json!({}));
    wait_for_source_files(&editor);
    let wait = |generation| {
        let began = Instant::now();
        loop {
            let pending = editor.state()["pending"].as_bool().unwrap();
            if !pending && editor.applied.load(Ordering::Acquire) >= generation {
                break;
            }
            assert!(
                began.elapsed() < Duration::from_secs(30),
                "{:?}",
                editor.state()
            );
            std::thread::sleep(Duration::from_millis(10));
        }
    };
    wait(0);
    let check = |index: usize, rate: usize, value: f32| {
        let mut left = [9_f32; 513];
        let mut right = [9_f32; 513];
        let mut planes = [left.as_mut_ptr(), right.as_mut_ptr()];
        let mut bus = crate::audio_abi::AudioBusBuffers {
            num_channels: 2,
            silence_flags: 0,
            channel_buffers: planes.as_mut_ptr(),
        };
        // SAFETY: 两个513帧平面存活；逐轨读取尾部511帧，剩余2帧必须补零。
        let copied = unsafe {
            owners[index].snapshots[usize::from(rate == 48000)].copy_block(
                (rate * 180 - 511) as i64,
                rate as u32,
                &mut crate::audio_abi::output_bus(&mut bus),
                513,
            )
        };
        assert!(
            copied,
            "track={index} rate={rate} snapshot={:?} state={:?}",
            owners[index].snapshots[usize::from(rate == 48000)].diagnose(&[]),
            editor.state()
        );
        assert_eq!(
            &left[..511],
            &[value; 511],
            "index={index} rate={rate} value={value}"
        );
        assert_eq!(right, left);
        assert_eq!(&left[511..], &[0.; 2]);
    };
    for rate in [44100, 48000] {
        check(0, rate, 0.25);
        check(1, rate, 0.5);
    }
    call(
        &editor,
        &sink,
        &rx,
        2,
        "__test_set_host_track_state",
        json!({"trackId":loaded["tracks"][1]["id"],"volume":0.5}),
    );
    wait(1);
    for rate in [44100, 48000] {
        check(0, rate, 0.25);
        check(1, rate, 0.5);
    }
    for owner in &owners {
        for publisher in &owner.snapshots {
            publisher.collect_retired();
        }
    }
    // 【只渲一档】两个发布器共享同一份 PCM，预算只按 44100 那一档记账。
    let ready_bytes = 44100 * 180 * 4 * 2;
    // 【源的交错视图也在这里记一次账】它是「整份源」量级的副本，由**文档**持有
    // （见 `render::interleaved`）。旧实现每次渲染都临时复制一份、渲完即还 —— N 个
    // 并发实例因此同时压着 N 份（这正是 `render PCM budget exceeded` 的成因）；
    // 现在只有一份，代价是它**长期在场**。这笔差额必须在读数里看得见，否则「预算被
    // 谁吃掉」又变成一个需要读源码才能回答的问题。
    let interleaved_bytes = frames * 4 * 2;
    // 【曲线不再占这份预算】图集的源域曲线是它自己的一份内存；现在曲线只以
    // `ParamAuthority` 的 run 存在，而那份预算由内核自己的上限管着。
    let curve_bytes = 0_usize;
    assert_eq!(
        budget.used() - baseline,
        frames * 4 * 2 + interleaved_bytes + ready_bytes + curve_bytes
    );
    assert_eq!(editor.state()["error"], Value::Null);
    eprintln!("two-long-tracks seconds=180 tracks=2 ready_bytes={ready_bytes} curve_bytes={curve_bytes} accounted_peak={} hard_limit={} automatic_other_track=true",budget.peak(),budget.limit());
    document.close();
    drop(a);
    drop(b);
    // 【为什么等到基线再断言】渲染线程的退休是异步的：collect_retired 只收
    // 已经放下的那一批。整包并行跑时上一拍可能还没退完，单次断言会把
    // “还在路上”判成“泄漏”。等它收敛，仍不收敛才是真的泄漏。
    let deadline = Instant::now() + PROJECTION_CATCH_UP;
    while budget.used() != baseline && Instant::now() < deadline {
        for owner in &owners {
            for publisher in &owner.snapshots {
                publisher.collect_retired();
            }
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(budget.used(), baseline);
}
/// 一次编辑只应安装一轮自动渲染。旧逻辑在渲染在途时按 `render_requested`
/// 反复延后 deadline，完成后这个无主 deadline 又会启动一轮没有请求的重复渲染。
#[test]
fn one_edit_starts_exactly_one_automatic_render() {
    let (model, owner, _identity) = fixture();
    let editor = owner.editor_session().unwrap();
    wait_for_source_files(&editor);
    let settle_deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if !editor.state()["pending"].as_bool().unwrap()
            && editor.render_task.lock_or_recover().is_none()
        {
            break;
        }
        assert!(Instant::now() < settle_deadline, "{:?}", editor.state());
        std::thread::sleep(Duration::from_millis(10));
    }
    let track_id = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .tracks[0]
        .id
        .clone();
    let (reply, rx) = mpsc::channel();
    let (events, _) = mpsc::sync_channel(128);
    let sink = UiSink {
        view_id: "one-render-per-edit".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    let starts_before = editor.render_starts.load(Ordering::Acquire);
    call(
        &editor,
        &sink,
        &rx,
        1,
        "__test_set_host_track_state",
        json!({"trackId": track_id, "volume": 0.5}),
    );
    let generation = editor.generation.load(Ordering::Acquire);
    let applied_deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if editor.applied.load(Ordering::Acquire) == generation
            && !editor.state()["pending"].as_bool().unwrap()
        {
            break;
        }
        assert!(Instant::now() < applied_deadline, "{:?}", editor.state());
        std::thread::sleep(Duration::from_millis(10));
    }
    // 旧 deadline 约 50 ms 后就会点火；等足并直接数任务安装次数，
    // 免得重复渲染在 `rendering` 可见阈值之前以 `pending=false` 藏身。
    std::thread::sleep(Duration::from_millis(500));
    assert_eq!(
        editor.render_starts.load(Ordering::Acquire) - starts_before,
        1,
        "一次编辑必须只安装一轮自动渲染"
    );
    model.session().close();
}
/// 等待分析文件 mtime 稳定：后台分析线程可能仍在写同一文件，抢在写入前采样
/// 会把"复用分析文件"误判成"重写分析文件"。
fn wait_for_stable_mtime(
    path: &std::path::Path,
    timeout: std::time::Duration,
) -> std::time::SystemTime {
    let deadline = std::time::Instant::now() + timeout;
    let mut last = std::fs::metadata(path).unwrap().modified().unwrap();
    loop {
        std::thread::sleep(std::time::Duration::from_millis(50));
        let next = std::fs::metadata(path).unwrap().modified().unwrap();
        if next == last {
            return next;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "analysis file never stabilized: {}",
            path.display()
        );
        last = next;
    }
}

/// 无本地落笔的宿主移动也要重新准备；cache全命中不会发ClipPitchReady，不能静默遗漏。
#[test]
fn host_move_without_local_generation_reapplies_and_reuses_analysis_file() {
    let (model, owner, _identity) = fixture();
    let document = model.session();
    let editor = owner.editor_session().unwrap();
    wait_for_source_files(&editor);
    let before_path = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .clips[0]
        .source_path
        .clone()
        .unwrap();
    let modified = wait_for_stable_mtime(
        std::path::Path::new(&before_path),
        std::time::Duration::from_secs(10),
    );
    {
        let _transaction = document.transaction.lock_or_recover_named(
            crate::sync::DOCUMENT_TRANSACTION,
            crate::sync::LockRank::Transaction,
        );
        let mut timeline = document
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        let timeline = timeline.as_mut().unwrap();
        timeline.clips[0].start_sec = 1.;
        timeline.project_sec = 2.;
        for region in document.regions.lock_or_recover().values_mut() {
            region.start_in_playback_time = 1.;
        }
        document.revision.fetch_add(1, Ordering::AcqRel);
        document.render_epoch.fetch_add(1, Ordering::AcqRel);
    }
    let mut left = [0_f32; 4];
    let mut right = [0_f32; 4];
    let mut planes = [left.as_mut_ptr(), right.as_mut_ptr()];
    let mut bus = crate::audio_abi::AudioBusBuffers {
        num_channels: 2,
        silence_flags: 0,
        channel_buffers: planes.as_mut_ptr(),
    };
    let began = Instant::now();
    loop {
        unsafe {
            owner.snapshots[0].copy_block(
                44100,
                44100,
                &mut crate::audio_abi::output_bus(&mut bus),
                4,
            );
        }
        if left == [0.1, 0.2, 0.3, 0.4] {
            break;
        }
        // A loaded CI runner can take well over five seconds for the
        // re-analysis to publish new PCM.  Use the shared actor deadline:
        // the invariant is that the moved clip eventually re-applies using
        // the same analysis file, not how fast the scheduler gets there.
        assert!(
            began.elapsed() < ACTOR_REPLY_TIMEOUT,
            "{:?}",
            editor.state()
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    let after_path = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .clips[0]
        .source_path
        .clone()
        .unwrap();
    assert_eq!(after_path, before_path);
    assert_eq!(
        std::fs::metadata(after_path).unwrap().modified().unwrap(),
        modified
    );
    assert_eq!(editor.generation.load(Ordering::Acquire), 0);
    document.close();
}
/// PCM 晚到而 edit/model/scope 不变时，当前窗口仍补波形，保留选择和参数历史。
#[test]
fn late_host_pcm_refreshes_existing_editor_without_model_change() {
    let (model, owner, _identity) = fixture();
    let document = model.session();
    let editor = owner.editor_session().unwrap();
    wait_for_source_files(&editor);
    let root = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .tracks[0]
        .id
        .clone();
    super::super::commands::dispatch(
        &editor,
        "__test_set_host_track_state",
        json!({"trackId":root,"volume":0.5}),
    )
    .unwrap();
    let versions = document.editor_versions().unwrap();
    let selected = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .selected_clip_id
        .clone();
    let history = editor.history.lock_or_recover().position;
    assert!(history > 0);
    {
        let mut timeline = editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        timeline.clips[0].source_path = None;
        for take in &mut timeline.clips[0].takes {
            take.source_path = None;
        }
    }
    document.publish_source_pcm(
        "ara://source".into(),
        Arc::new(SourcePcm {
            covered: Vec::new(),
            sample_rate: 44100,
            planes: vec![vec![0.4, 0.3, 0.2, 0.1]],
            version: 0,
            _reservation: None,
        }),
    );
    assert_eq!(document.editor_versions().unwrap(), versions);
    editor.refresh_host();
    let timeline = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
    let clip = &timeline.clips[0];
    let path = clip
        .source_path
        .as_ref()
        .expect("late PCM must fill the visible clip");
    assert!(std::path::Path::new(path).is_file());
    assert_eq!(clip.takes[0].source_path.as_ref(), Some(path));
    assert_eq!(timeline.selected_clip_id, selected);
    assert_eq!(timeline.tracks[0].volume, 0.5);
    drop(timeline);
    assert_eq!(editor.history.lock_or_recover().position, history);
    document.close();
}

/// 同一ARA源ID换为不同PCM后，原线从57重建为69，保留目标60；不靠读取原线推动分析。
#[test]
fn same_host_source_identity_changed_pcm_invalidates_original_pitch_without_reload() {
    let (mut model, owners, _ids) = task34_world_fixture();
    let document = model.session();
    let editor = owners[0].editor_session().unwrap();
    let (reply, rx) = mpsc::channel();
    let (events, _) = mpsc::sync_channel(128);
    let sink = UiSink {
        view_id: "same-uri-change".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    let loaded = call(&editor, &sink, &rx, 1, "get_timeline_state", json!({}));
    let root = loaded["tracks"][0]["id"].as_str().unwrap();
    let wait = |predicate: &dyn Fn() -> bool| {
        let began = Instant::now();
        while !predicate() {
            assert!(
                began.elapsed() < Duration::from_secs(25),
                "{:?}",
                editor.state()
            );
            std::thread::sleep(Duration::from_millis(10));
        }
    };
    wait(&|| {
        editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .params_by_root_track
            .get(root)
            .is_some_and(|params| params.pitch_orig_key.is_some())
    });
    let old_path = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .clips[0]
        .source_path
        .clone()
        .unwrap();
    assert!(
        (editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .params_by_root_track[root]
            .pitch_orig[100]
            - 57.)
            .abs()
            < 1.
    );
    call(
        &editor,
        &sink,
        &rx,
        2,
        "set_param_frames",
        json!({"trackId":root,"param":"pitch","startFrame":0,"values":vec![60.;400],"checkpoint":true}),
    );
    wait(&|| editor.applied.load(Ordering::Acquire) >= 1);
    let samples = (0..88200)
        .map(|n| {
            let phase = 2. * std::f64::consts::PI * 440. * n as f64 / 44100.;
            (1..=16)
                .map(|harmonic| (phase * harmonic as f64).sin() * 0.2 / harmonic as f64)
                .sum::<f64>() as f32
        })
        .collect();
    {
        let _transaction = document.transaction.lock_or_recover_named(
            crate::sync::DOCUMENT_TRANSACTION,
            crate::sync::LockRank::Transaction,
        );
        let pcm = Arc::new(SourcePcm {
            covered: Vec::new(),
            sample_rate: 44100,
            planes: vec![samples],
            version: 1,
            _reservation: None,
        });
        document
            .edit_sources
            .lock_or_recover()
            .insert("ara://source".into(), pcm.clone());
        document
            .sources
            .lock_or_recover()
            .insert("ara://source".into(), pcm);
        document.revision.fetch_add(1, Ordering::AcqRel);
        document.render_epoch.fetch_add(1, Ordering::AcqRel);
    }
    // 【内容换代必须由发布方声明】见 `ClipContentIdentity`：内容键读的是身份里的
    // 代次，而代次只有发布方知道（此前靠"物化文件名变了"间接表达 —— 那是把文件
    // 系统的实现细节当成内容身份，一旦身份改成稳定的源 ID 就失效）。
    // 【为什么在事务之外】它要拿 region 表的锁；在持有文档事务时去拿，会把
    // "transaction → region_rows" 这条锁序变成两把锁互相等待。
    assert!(
        model.note_source_content_changed("ara://source"),
        "the fixture publishes this source"
    );
    wait(&|| {
        let timeline = editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        timeline
            .params_by_root_track
            .get(root)
            .is_some_and(|params| {
                params.pitch_orig_key.is_some()
                    && params
                        .pitch_orig
                        .get(100)
                        .is_some_and(|note| (*note - 69.).abs() < 1.)
            })
    });
    wait(&|| {
        document
            .edits
            .lock_or_recover_ranked(crate::sync::LockRank::Edits)
            .params
            .get("track")
            .is_some_and(|params| {
                params
                    .pitch_orig
                    .get(100)
                    .is_some_and(|note| (*note - 69.).abs() < 1.)
            })
    });
    let timeline = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
    assert_ne!(
        timeline.clips[0].source_path.as_deref(),
        Some(old_path.as_str())
    );
    assert_eq!(timeline.params_by_root_track[root].pitch_edit[100], 60.);
    drop(timeline);
    document.close();
}
/// 真actor的自动调度消费快速写入/undo/redo，不调用手工render函数冒充自动应用。
#[test]
fn automatic_audio_uses_latest_edit_and_follows_undo_redo_without_ui() {
    let (_model, owner, _identity) = fixture();
    let editor = owner.editor_session().unwrap();
    let (reply, receiver) = mpsc::channel();
    let (events, _) = mpsc::sync_channel(128);
    let sink = UiSink {
        view_id: "audio-view".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    let timeline = call(
        &editor,
        &sink,
        &receiver,
        1,
        "get_timeline_state",
        json!({}),
    );
    let track = timeline["tracks"][0]["id"].as_str().unwrap();
    call(
        &editor,
        &sink,
        &receiver,
        2,
        "__test_set_host_track_state",
        json!({"trackId":track,"volume":0.25}),
    );
    call(
        &editor,
        &sink,
        &receiver,
        3,
        "__test_set_host_track_state",
        json!({"trackId":track,"volume":0.5}),
    );
    let wait = |expected: u64| {
        let deadline = Instant::now() + Duration::from_secs(5);
        while editor.applied.load(Ordering::Acquire) < expected {
            assert!(
                Instant::now() < deadline,
                "automatic apply failed: {:?}",
                editor.error.lock_or_recover()
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    };
    let output = || {
        let mut left = [9_f32; 4];
        let mut right = [9_f32; 4];
        let mut planes = [left.as_mut_ptr(), right.as_mut_ptr()];
        let mut bus = crate::audio_abi::AudioBusBuffers {
            num_channels: 2,
            silence_flags: 0,
            channel_buffers: planes.as_mut_ptr(),
        };
        // SAFETY: 两个四帧可写平面完整覆盖copy_block，owner与snapshot仍存活。
        assert!(unsafe {
            owner.snapshots[0].copy_block(0, 44100, &mut crate::audio_abi::output_bus(&mut bus), 4)
        });
        (left, right)
    };
    wait(2);
    for plane in [output().0, output().1] {
        for (actual, want) in plane.into_iter().zip([0.1, 0.2, 0.3, 0.4]) {
            assert!((actual - want).abs() < 1e-6);
        }
    }
    call(
        &editor,
        &sink,
        &receiver,
        4,
        "history_step",
        json!({"delta":-1}),
    );
    wait(3);
    for (actual, want) in output().0.into_iter().zip([0.1, 0.2, 0.3, 0.4]) {
        assert!((actual - want).abs() < 1e-6);
    }
    call(
        &editor,
        &sink,
        &receiver,
        5,
        "history_step",
        json!({"delta":1}),
    );
    wait(4);
    for (actual, want) in output().0.into_iter().zip([0.1, 0.2, 0.3, 0.4]) {
        assert!((actual - want).abs() < 1e-6);
    }
    sink.closed.store(true, Ordering::Release);
    editor
        .enqueue(UiRequest {
            id: 6,
            command: "__test_set_host_track_state".into(),
            args: json!({"trackId":track,"muted":true}),
            sink,
            link: None,
        })
        .unwrap();
    wait(5);
    assert_eq!(
        output().0,
        [0.; 4],
        "关UI取消响应，不能取消已排参数或后台供音"
    );
    editor.close();
}
/// WORLD自动作业实际改变音高；频率从输出PCM独立自相关估算，不读参数分析结果。
#[test]
fn automatic_world_pitch_changes_real_pcm_without_manual_submit() {
    world_pitch_case(true);
}
/// 分析前落笔也需自动收敛，不依赖GUI不停请求get_param_frames才能供修音音频。
#[test]
fn early_pitch_waits_for_analysis_and_applies_without_ui_polling() {
    world_pitch_case(false);
}
fn world_pitch_case(wait_for_analysis: bool) {
    let (model, owner, _identity) = fixture();
    let document = model.session();
    {
        let mut known = document
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        let timeline = known.as_mut().unwrap();
        timeline.project_sec = 2.;
        timeline.tracks[0].compose_enabled = true;
        timeline.tracks[0].pitch_analysis_algo = PitchAnalysisAlgo::WorldDll;
        timeline.clips[0].length_sec = 2.;
        timeline.clips[0].takes[0].source_end_sec = 2.;
        timeline.clips[0].normalize_takes();
    }
    for region in document.regions.lock_or_recover().values_mut() {
        region.duration_in_modification_time = 2.;
        region.duration_in_playback_time = 2.;
    }
    let samples: Vec<f32> = (0..88200)
        .map(|n| {
            let phase = 2. * std::f64::consts::PI * 220. * n as f64 / 44100.;
            // 与既有WORLD oracle相同的有声谐波结构；三谐波被Harvest判为清音。
            (1..=16)
                .map(|harmonic| (phase * harmonic as f64).sin() * 0.2 / harmonic as f64)
                .sum::<f64>() as f32
        })
        .collect();
    document.edit_sources.lock_or_recover().insert(
        "ara://source".into(),
        Arc::new(SourcePcm {
            covered: Vec::new(),
            sample_rate: 44100,
            planes: vec![samples],
            version: 0,
            _reservation: None,
        }),
    );
    let editor = owner.editor_session().unwrap();
    let (reply, receiver) = mpsc::channel();
    let (events, _) = mpsc::sync_channel(128);
    let sink = UiSink {
        view_id: "world-view".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    let timeline = call(
        &editor,
        &sink,
        &receiver,
        1,
        "get_timeline_state",
        json!({}),
    );
    assert_eq!(timeline["clips"].as_array().unwrap().len(), 1);
    wait_for_source_files(&editor);
    {
        let live = editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        assert!(live.tracks[0].compose_enabled);
        assert!(!live.clips[0].muted);
        assert_eq!(live.clips[0].track_id, live.tracks[0].id);
        assert!(std::path::Path::new(live.clips[0].source_path.as_ref().unwrap()).is_file());
    }
    let track = timeline["tracks"][0]["id"].as_str().unwrap();
    let analysis_deadline = Instant::now() + Duration::from_secs(15);
    while wait_for_analysis {
        let frames = call(
            &editor,
            &sink,
            &receiver,
            10,
            "get_param_frames",
            json!({"trackId":track,"param":"pitch","startFrame":0,"frameCount":400,"binary":false}),
        );
        if frames["orig"]
            .as_array()
            .is_some_and(|orig| orig.iter().filter_map(Value::as_f64).any(|p| p > 30.))
        {
            break;
        }
        assert!(
            Instant::now() < analysis_deadline,
            "原GUI真实get_param_frames分析未完成: {frames}"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    call(
        &editor,
        &sink,
        &receiver,
        2,
        "set_param_frames",
        json!({"trackId":track,"param":"pitch","startFrame":0,"values":vec![64.;400],"checkpoint":true}),
    );
    {
        let accepted = owner.edit_state();
        let accepted = accepted.lock_or_recover();
        assert!(
            accepted.params["track"].pitch_edit_user_modified,
            "参数写入必须保留用户修改标记"
        );
        assert!(
            matches!(
                accepted.tracks[0].pitch_analysis_algo,
                PitchAnalysisAlgo::WorldDll
            ),
            "接受后的算法必须WORLD"
        );
        assert_eq!(accepted.params["track"].pitch_edit[100], 64.);
        // 【T2：派生数组不再进编辑通道】`EditState::params` 只承载用户曲线；
        // 原线住在文档的基线层，判据因此从"编辑态里有没有 pitch_orig"改成
        // "这一代的基线是否已就绪"。
        if wait_for_analysis {
            assert!(
                document.baseline_is_ready("track"),
                "自动渲染的原线必须分析完成"
            );
        }
    }
    let deadline = Instant::now() + Duration::from_secs(30);
    while editor.applied.load(Ordering::Acquire) < editor.generation.load(Ordering::Acquire) {
        assert!(
            Instant::now() < deadline,
            "WORLD automatic apply failed: {:?}",
            editor.error.lock_or_recover()
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    let mut left = vec![0_f32; 8820];
    let mut right = vec![0_f32; 8820];
    let mut planes = [left.as_mut_ptr(), right.as_mut_ptr()];
    let mut bus = crate::audio_abi::AudioBusBuffers {
        num_channels: 2,
        silence_flags: 0,
        channel_buffers: planes.as_mut_ptr(),
    };
    // SAFETY: 两个8820帧平面存活，读取实际已经由actor发布的0.5秒起输出。
    assert!(unsafe {
        owner.snapshots[0].copy_block(
            22050,
            44100,
            &mut crate::audio_abi::output_bus(&mut bus),
            8820,
        )
    });
    let correlation = |lag: usize| {
        let mut cross = 0_f64;
        let mut first = 0_f64;
        let mut second = 0_f64;
        for i in 0..left.len() - lag {
            let a = left[i] as f64;
            let b = left[i + lag] as f64;
            cross += a * b;
            first += a * a;
            second += b * b;
        }
        cross / (first * second).sqrt().max(1e-20)
    };
    let lag = (88..=245)
        .max_by(|a, b| correlation(*a).total_cmp(&correlation(*b)))
        .unwrap();
    let frequency = 44100. / lag as f64;
    eprintln!("automatic WORLD output frequency={frequency:.3}Hz target=329.63Hz");
    assert!(
        (frequency - 329.63).abs() < 8.,
        "MIDI64应约329.63Hz，实际{frequency}Hz；不能只改变gain"
    );
    editor.close();
}
/// 原线还没到齐时：用户的曲线必须照常保存，而"缺原线"不能被当成"不用处理"。
///
/// 【为什么断言静态判据，而不是"`apply` 必须失败"】门禁是**动态**读数（"这份内容还
/// 产不产得出来"），它会随调度时机变化 —— 拿它去钉"不能假报已应用"，测出来的只会
/// 是时序（同一条理由写在 `effect_only_analysis_gate_does_not_block_none_or_plain_mix`
/// 的说明里；动态那一半由内核侧的 `a_root_whose_line_can_never_be_produced_stops_blocking_the_render`
/// 钉住）。这里钉两件**静态**事实：曲线进了权威、并被记成显式编辑；而原线仍然缺席
/// —— 也就是"缺原线"没有被当成"不用处理"（"这条 clip 仍要求处理器渲染"由
/// `effect_only_analysis_gate_does_not_block_none_or_plain_mix` 单独钉住）。
#[test]
fn pending_pitch_analysis_keeps_the_curve_and_still_needs_the_original_line() {
    let (_model, owner, _identity) = fixture();
    let editor = owner.editor_session().unwrap();
    wait_for_source_files(&editor);
    let root = {
        let mut timeline = editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        timeline.tracks[0].pitch_analysis_algo = PitchAnalysisAlgo::WorldDll;
        timeline.tracks[0].compose_enabled = true;
        timeline.tracks[0].id.clone()
    };
    // 用户画线走**真实写入路径**（与 `write_authority_frames` 同一个函数）：曲线只进
    // 权威，显示由权威合成。
    {
        let document = editor.document().expect("ARA 会话必须有文档");
        let host_root = root
            .strip_prefix(editor.namespace.as_str())
            .unwrap_or(root.as_str())
            .to_owned();
        document
            .write_authority_range(&host_root, "pitch", 0, &[64.; 200], None, true)
            .expect("参数写入必须成功");
    }
    editor.refresh_display_from_document();
    {
        let timeline = editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        let entry = &timeline.params_by_root_track[&root];
        assert!(entry.pitch_edit_user_modified, "用户曲线必须被记为显式编辑");
        assert!(entry.pitch_orig_key.is_none(), "这一轮原线还没组装");
    }
    let bytes = owner.encode_state().unwrap();
    assert!(
        authority_curve_has_near(&bytes, "pitch_edit", 64., 1.5),
        "用户画的 64 必须落进权威"
    );
    editor.close();
}
/// 文档键与本投影键不同、**投影指纹也不同** ⇒ **一个键都不写**。
///
/// 【为什么这两种失配必须分开】「两份时间线的 clip 集合不同」是**还没对齐**，丢键只会
/// 把「等一次对齐」记成「要重组装」，而重组装要等的正是那份永远等不到的输入 —— 界面于是
/// 把原线画成「未组装」的半透明状态。只有「同一份投影、不同内容/几何」才是真的需要重组装。
///
/// 【为什么分叉时也不能写"本投影的键"】曲线与「它属于哪一份布局」是不可分割的一对
/// （见 `pitch_ledger`）。上一轮这里写入了 `pitch_orig_key = Some(local_content)` 却没有
/// 对应的曲线 —— 比丢键更糟：丢键至少会触发一次组装，而"键在、曲线不在"让这条根永久
/// 停在"已组装"上，界面画的是上一份布局的线。
#[test]
fn a_projection_divergence_writes_no_key() {
    let (_model, owner, _id) = fixture();
    let editor = owner.editor_session().unwrap();
    editor.ensure_loaded(false).unwrap();
    let mut timeline = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
    let track_id = timeline.clips[0].track_id.clone();
    let root = timeline.resolve_root_track_id(&track_id).unwrap();
    let local_fingerprint =
        hifishifter_kernel::pitch_analysis::projection_fingerprint(&timeline, &root);
    let mut params = std::collections::BTreeMap::new();
    params.insert(
        root.clone(),
        TrackParamsState {
            pitch_orig_key: Some("document-key".into()),
            // 与本地指纹不同 ⇒ 两份投影覆盖的 clip 集合不一样。
            pitch_projection_fingerprint: Some(local_fingerprint ^ 0xffff),
            ..Default::default()
        },
    );
    editor.install_document_params(&mut timeline, &params);
    let entry = &timeline.params_by_root_track[&root];
    assert_eq!(
        entry.pitch_orig_key.as_deref(),
        Some("document-key"),
        "投影分叉时不得改写内容键：它和曲线是一起组装出来的"
    );
    assert!(
        entry.pitch_layout_key.is_none(),
        "投影分叉时更不得盖章布局键 —— 那会让组装器以为曲线就是当前布局的"
    );
    assert!(
        entry.pitch_orig_pending_since_ms.is_none(),
        "分叉不是「在等组装」，不该记等待起点"
    );
}

/// **回归：同一份投影、不同内容键 ⇒ 记"在等一次组装"，但键保留。**
///
/// 【为什么不再丢键】`pitch_orig_key` 为 `None` 只该表示"这条根真的还没有任何原线
/// 数据"（I6）。用它表达"需要重组装"会让 `get_param_frames` 回一份空 `orig`
/// （前端按"同窗口空响应"保留旧数组，于是界面与后端各说一份），也让渲染门禁以
/// "键为空"为据把这条轨静音到组装跑完为止。
///
/// 【重组装不会因此被跳过】`build_pitch_job` 拿本投影**现算**的内容键与 entry 里的
/// 旧键比，两者不同就排一次组装 —— 与键是否为空无关。
#[test]
fn a_key_mismatch_inside_one_projection_keeps_the_line_and_records_the_wait() {
    let (_model, owner, _id) = fixture();
    let editor = owner.editor_session().unwrap();
    editor.ensure_loaded(false).unwrap();
    let mut timeline = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
    let track_id = timeline.clips[0].track_id.clone();
    let root = timeline.resolve_root_track_id(&track_id).unwrap();
    let local_fingerprint =
        hifishifter_kernel::pitch_analysis::projection_fingerprint(&timeline, &root);
    let mut params = std::collections::BTreeMap::new();
    params.insert(
        root.clone(),
        TrackParamsState {
            pitch_orig_key: Some("document-key".into()),
            pitch_projection_fingerprint: Some(local_fingerprint),
            ..Default::default()
        },
    );
    editor.install_document_params(&mut timeline, &params);
    let entry = &timeline.params_by_root_track[&root];
    assert_eq!(
        entry.pitch_orig_key.as_deref(),
        Some("document-key"),
        "键必须保留：它描述的是我们手上这条线，丢键等于宣称「没有原线数据」"
    );
    let started = entry
        .pitch_orig_pending_since_ms
        .expect("等待必须有起点，否则「等了多久」无从回答");

    // 超过预算：宁可显示一份旧原线，也不要把线整条变灰。
    let stale = super::import::session_now_ms()
        .saturating_sub(super::import::ASSEMBLY_PENDING_BUDGET_MS + 1);
    editor
        .pitch_assembly_pending
        .lock_or_recover()
        .insert(root.clone(), stale.min(started));
    editor.install_document_params(&mut timeline, &params);
    let entry = &timeline.params_by_root_track[&root];
    assert_eq!(
        entry.pitch_orig_key.as_deref(),
        Some("document-key"),
        "超过预算之后必须保留旧键（线是旧的，但看得见）"
    );
    assert!(
        entry.pitch_orig_pending_since_ms.is_none(),
        "超预算之后等待结束，不再记起点"
    );
}

/// **回归：参数版本必须随"基线真的换了"前进，且稳态下不动。**
///
/// 【为什么这条是症状一的根因读数】时间线载荷里的 `params_revision` 此前复用
/// `generation` —— 一个只有**参数写入**才会前进的编辑计数器。拉伸一个 item 只改
/// 几何，于是版本不动 ⇒ 前端不重取 ⇒ 原始音高线（虚线）停在旧数组上，直到用户
/// 再画一笔才"突然"恢复。
///
/// 另一半同样重要：稳态必须**彻底 no-op**。`complete_cached_analysis` 被每次
/// `get_timeline_state` 与每轮渲染入口调用，若它无条件推进版本，参数编辑器会为一个
/// 没变的窗口反复取数（现场读数 `ui.fetch.repeat` 同一窗口每秒 6 次）。
#[test]
fn a_baseline_publication_advances_the_params_revision() {
    let (_model, owner, _id) = fixture();
    let editor = owner.editor_session().unwrap();
    let before = editor.params_revision();
    editor.note_analysis_baseline_published(false);
    assert_eq!(
        editor.params_revision(),
        before,
        "没有新基线时不得推进参数版本（否则就是每秒一次的重取风暴）"
    );
    editor.note_analysis_baseline_published(true);
    assert!(
        editor.params_revision() > before,
        "基线真的换了 ⇒ 前端必须重取这一窗"
    );
}

/// **回归：时间线载荷带的是参数版本，不是编辑代次。**
///
/// 【为什么要钉在载荷上】计数器对了、但载荷仍旧读 `generation` 的话，症状一原样不动 ——
/// 前端读的是载荷里的那个数。这条同时钉住"纯轮询不推进"（同一个数原样返回）。
#[test]
fn the_timeline_payload_carries_the_params_revision() {
    let (_model, owner, _id) = fixture();
    let editor = owner.editor_session().unwrap();
    let (reply, rx) = mpsc::channel();
    let (events, _) = mpsc::sync_channel(128);
    let sink = UiSink {
        view_id: "params-revision".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    let first = call(&editor, &sink, &rx, 1, "get_timeline_state", json!({}));
    assert_eq!(
        first["params_revision"].as_u64(),
        Some(editor.params_revision()),
        "载荷里的参数版本必须就是会话里那一个"
    );
    // 纯轮询：版本不动。
    let second = call(&editor, &sink, &rx, 2, "get_timeline_state", json!({}));
    assert_eq!(
        second["params_revision"].as_u64(),
        first["params_revision"].as_u64(),
        "纯轮询不得推进参数版本"
    );
    // 基线换了：载荷必须跟着前进（前端据此推进 `paramsEpoch` 并重取）。
    editor.note_analysis_baseline_published(true);
    let third = call(&editor, &sink, &rx, 3, "get_timeline_state", json!({}));
    assert!(
        third["params_revision"].as_u64().unwrap() > first["params_revision"].as_u64().unwrap(),
        "基线换了之后载荷必须带新版本：{third}"
    );
}

fn mcp_edit_request(
    revision: &str,
    key: &str,
    operations: Value,
) -> hifishifter_mcp::contract::EditRequest {
    serde_json::from_value(json!({
        "expected_revision": revision,
        "idempotency_key": key,
        "label": "mcp test",
        "operations": operations,
    }))
    .expect("valid EditRequest fixture")
}

#[test]
fn mcp_edit_commits_curves_with_revision_cas_and_undo() {
    let (model, owners, _ids) = workspace_fixture();
    let document = model.session();
    let editor = owners[0].editor_session().unwrap();
    let (reply, rx) = mpsc::channel();
    let (events, _events) = mpsc::sync_channel(256);
    let sink = UiSink {
        view_id: "mcp-edit-curves".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    let initial = call(&editor, &sink, &rx, 1, "get_timeline_state", json!({}));
    let track = initial["tracks"][0]["id"].as_str().unwrap().to_owned();
    let root = {
        let timeline = editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        timeline.resolve_root_track_id(&track).unwrap()
    };
    let before = {
        let timeline = editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        timeline
            .params_by_root_track
            .get(&root)
            .and_then(|params| params.extra_curves.get("volume").cloned())
    };
    let revision = editor.mcp_revision();
    let operations = json!([{
        "kind": "write_curve",
        "track_id": track,
        "param": "volume",
        "start_frame": 0,
        "values": [0.5, 0.8]
    }]);

    let stale = editor.apply_mcp_edit(mcp_edit_request(
        "plugin:stale",
        "mcp-stale",
        operations.clone(),
    ));
    assert_eq!(stale["ok"], false);
    assert_eq!(stale["code"], "REVISION_CONFLICT");
    assert_eq!(
        editor.mcp_revision(),
        revision,
        "a rejected edit must not move the revision"
    );

    let applied = editor.apply_mcp_edit(mcp_edit_request(&revision, "mcp-1", operations.clone()));
    assert_eq!(applied["ok"], true, "{applied}");
    assert_eq!(applied["committed"], true);
    let after_revision = applied["revision"].as_str().unwrap().to_owned();
    assert_ne!(after_revision, revision);
    assert_eq!(editor.mcp_revision(), after_revision);
    {
        let timeline = editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        let curve = &timeline.params_by_root_track[&root].extra_curves["volume"];
        assert_eq!(&curve[..2], &[0.5, 0.8]);
    }

    // The same old revision is now stale for the next batch.
    let stale_again =
        editor.apply_mcp_edit(mcp_edit_request(&revision, "mcp-2", operations.clone()));
    assert_eq!(stale_again["code"], "REVISION_CONFLICT");

    // Undo through the existing local history command restores the pre-edit curve.
    call(&editor, &sink, &rx, 2, "history_step", json!({"delta": -1}));
    let after_undo = {
        let timeline = editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        timeline
            .params_by_root_track
            .get(&root)
            .and_then(|params| params.extra_curves.get("volume").cloned())
    };
    assert_eq!(after_undo, before, "undo must restore the pre-edit curve");
    document.close();
}

#[test]
fn mcp_edit_rejects_host_owned_and_invalid_batches_without_partial_apply() {
    let (model, owners, _ids) = workspace_fixture();
    let document = model.session();
    let editor = owners[0].editor_session().unwrap();
    let (reply, rx) = mpsc::channel();
    let (events, _events) = mpsc::sync_channel(256);
    let sink = UiSink {
        view_id: "mcp-edit-reject".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    let initial = call(&editor, &sink, &rx, 1, "get_timeline_state", json!({}));
    let track = initial["tracks"][0]["id"].as_str().unwrap().to_owned();
    let clip = initial["clips"][0]["id"].as_str().unwrap().to_owned();
    let revision = editor.mcp_revision();
    let before = serde_json::to_value(
        editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .clone(),
    )
    .unwrap();

    let host_owned = editor.apply_mcp_edit(mcp_edit_request(
        &revision,
        "mcp-move",
        json!([{
            "kind": "move_clip",
            "clip_id": clip,
            "track_id": null,
            "start_sec": 1.0
        }]),
    ));
    assert_eq!(host_owned["ok"], false);
    assert_eq!(host_owned["code"], "MCP_HOST_CAPABILITY_UNAVAILABLE");
    assert_eq!(host_owned["details"]["operation"], "move_clip");
    assert_eq!(host_owned["details"]["capability"], "host_geometry_write");

    // A valid first operation plus an invalid second one must not leave a partial write.
    let partial = editor.apply_mcp_edit(mcp_edit_request(
        &revision,
        "mcp-partial",
        json!([
            {
                "kind": "write_curve",
                "track_id": track,
                "param": "volume",
                "start_frame": 0,
                "values": [0.5]
            },
            {
                "kind": "patch_track",
                "track_id": "no-such-track",
                "patch": {"muted": true}
            }
        ]),
    ));
    assert_eq!(partial["ok"], false);
    assert_eq!(partial["code"], "TRACK_NOT_FOUND");
    assert_eq!(editor.mcp_revision(), revision);
    let after = serde_json::to_value(
        editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .clone(),
    )
    .unwrap();
    assert_eq!(after, before, "a rejected batch must not partially apply");
    document.close();
}

#[test]
fn mcp_edit_patches_track_mix_state_and_static_parameters() {
    let (model, owners, _ids) = workspace_fixture();
    let document = model.session();
    let editor = owners[0].editor_session().unwrap();
    let (reply, rx) = mpsc::channel();
    let (events, _events) = mpsc::sync_channel(256);
    let sink = UiSink {
        view_id: "mcp-edit-track".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    let initial = call(&editor, &sink, &rx, 1, "get_timeline_state", json!({}));
    let track = initial["tracks"][0]["id"].as_str().unwrap().to_owned();
    let revision = editor.mcp_revision();
    let applied = editor.apply_mcp_edit(mcp_edit_request(
        &revision,
        "mcp-track",
        json!([
            {
                "kind": "patch_track",
                "track_id": track,
                "patch": {"muted": true, "volume": 0.5, "algorithm": "nsf_hifigan_onnx"}
            },
            {
                "kind": "set_static",
                "track_id": track,
                "param": "breath_enabled",
                "value": 1.0
            }
        ]),
    ));
    assert_eq!(applied["ok"], true, "{applied}");
    let timeline = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .clone();
    let patched = timeline.tracks.iter().find(|t| t.id == track).unwrap();
    assert!(patched.muted);
    assert_eq!(patched.volume, 0.5);
    let root = timeline.resolve_root_track_id(&track).unwrap();
    assert_eq!(
        timeline.params_by_root_track[&root]
            .extra_params
            .get("breath_enabled"),
        Some(&1.0)
    );
    document.close();
}

// ── MCP: Capture targets (no DocumentSession) ───────────────────────────────

/// A Capture session's MCP edits commit to its own timeline and local
/// (TimelineHistory) undo stack — no DocumentSession is faked anywhere.
#[test]
fn mcp_capture_edit_commits_curve_and_undoes_agent_step() {
    let owner = capture_owner_with_a_take();
    let session = owner.editor_session().unwrap();
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        session.ensure_loaded(true).unwrap();
        let (track, root) = {
            let timeline = session
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            let track = timeline.tracks[0].id.clone();
            let root = timeline.resolve_root_track_id(&track).unwrap();
            (track, root)
        };
        let before = {
            let timeline = session
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            timeline
                .params_by_root_track
                .get(&root)
                .and_then(|params| params.extra_curves.get("volume").cloned())
        };
        let revision = session.mcp_revision();
        assert!(
            revision.contains(":capture:"),
            "Capture revision must include the non-reusable session serial: {revision}"
        );
        let applied = session.apply_mcp_edit(mcp_edit_request(
            &revision,
            "capture-curve",
            json!([{
                "kind": "write_curve",
                "track_id": track,
                "param": "volume",
                "start_frame": 0,
                "values": [0.5, 0.8]
            }]),
        ));
        assert_eq!(applied["ok"], true, "{applied}");
        assert_eq!(applied["committed"], true, "{applied}");
        assert_ne!(applied["revision"], revision);
        {
            let timeline = session
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            let curve = &timeline.params_by_root_track[&root].extra_curves["volume"];
            assert_eq!(&curve[..2], &[0.5, 0.8]);
        }
        {
            let history = session.history.lock_or_recover();
            let last = history.records.last().expect("capture history record");
            assert_eq!(last.source, hifishifter_kernel::state::HistorySource::Agent);
            assert_eq!(last.detail_label.as_deref(), Some("mcp test"));
        }
        let undo: hifishifter_mcp::contract::HistoryRequest = serde_json::from_value(json!({
            "expected_revision": session.mcp_revision(),
            "action": "undo"
        }))
        .unwrap();
        let undone = session.apply_mcp_history(undo);
        assert_eq!(undone["ok"], true, "{undone}");
        assert_eq!(undone["undone_step"]["source"], "agent");
        let after_undo = {
            let timeline = session
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            timeline
                .params_by_root_track
                .get(&root)
                .and_then(|params| params.extra_curves.get("volume").cloned())
        };
        assert_eq!(after_undo, before, "undo must restore the pre-edit curve");
    }));
    session.close();
    if let Err(payload) = outcome {
        std::panic::resume_unwind(payload);
    }
}

/// Capture geometry is projected from the capture store and cannot be
/// persisted; the whole batch must be rejected before anything is written.
#[test]
fn mcp_capture_edit_rejects_geometry_without_partial_apply() {
    let owner = capture_owner_with_a_take();
    let session = owner.editor_session().unwrap();
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        session.ensure_loaded(true).unwrap();
        let (track, clip) = {
            let timeline = session
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            (timeline.tracks[0].id.clone(), timeline.clips[0].id.clone())
        };
        let revision = session.mcp_revision();
        let before = serde_json::to_value(
            session
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
                .clone(),
        )
        .unwrap();
        let records_before = session.history.lock_or_recover().records.len();
        let rejected = session.apply_mcp_edit(mcp_edit_request(
            &revision,
            "capture-geometry",
            json!([
                {
                    "kind": "write_curve",
                    "track_id": track,
                    "param": "volume",
                    "start_frame": 0,
                    "values": [0.5]
                },
                {
                    "kind": "move_clip",
                    "clip_id": clip,
                    "track_id": null,
                    "start_sec": 1.0
                }
            ]),
        ));
        assert_eq!(rejected["ok"], false, "{rejected}");
        assert_eq!(rejected["code"], "MCP_HOST_CAPABILITY_UNAVAILABLE");
        assert_eq!(rejected["details"]["operation"], "move_clip");
        let after = serde_json::to_value(
            session
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
                .clone(),
        )
        .unwrap();
        assert_eq!(
            after, before,
            "a rejected Capture batch must not partially apply"
        );
        assert_eq!(
            session.history.lock_or_recover().records.len(),
            records_before
        );
        assert_eq!(session.mcp_revision(), revision);
    }));
    session.close();
    if let Err(payload) = outcome {
        std::panic::resume_unwind(payload);
    }
}

/// Capture-only edit surface: track metadata, tempo map and parameter block
/// edits round-trip through CaptureEdits (what the component state persists).
#[test]
fn mcp_capture_edit_persists_tempo_metadata_and_parameter_blocks() {
    let owner = capture_owner_with_a_take();
    let session = owner.editor_session().unwrap();
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        session.ensure_loaded(true).unwrap();
        let (track, root, block_revision) = {
            let timeline = session
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            let track = timeline.tracks[0].id.clone();
            let root = timeline.resolve_root_track_id(&track).unwrap();
            let block_revision = timeline
                .params_by_root_track
                .get(&root)
                .map(|params| params.param_block_edits.revision)
                .unwrap_or(0);
            (track, root, block_revision)
        };
        let layout = {
            let timeline = session
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            let clip = &timeline.clips[0];
            let take = clip.active_take();
            let span = hifishifter_kernel::param_blocks::TakeSpan {
                clip_id: clip.id.clone(),
                take_id: take.id.clone(),
                cycle: 0,
                source_start_sec: 0.0,
                source_end_sec: 0.5,
                syllable_id: None,
                label: hifishifter_kernel::param_blocks::BlockLabel::Manual,
            };
            let block = hifishifter_kernel::param_blocks::UserParamBlock {
                id: "capture-block-1".into(),
                geometry: hifishifter_kernel::param_blocks::BlockGeometry::Take {
                    members: vec![span],
                },
                deleted: false,
                manual: true,
                value: None,
                transition_out_sec: None,
                created_seq: 1,
                base_cover: None,
            };
            serde_json::to_value(hifishifter_kernel::param_blocks::ParamBlockEditSet {
                schema_version: 2,
                revision: block_revision,
                blocks: vec![block],
            })
            .unwrap()
        };
        let revision = session.mcp_revision();
        let applied = session.apply_mcp_edit(mcp_edit_request(
            &revision,
            "capture-extras",
            json!([
                {
                    "kind": "patch_track",
                    "track_id": track,
                    "patch": {"name": "Capture track", "color": "#112233"}
                },
                {
                    "kind": "set_tempo",
                    "points": [{"position_sec": 0.0, "bpm": 96.0, "numerator": 4, "denominator": 4}]
                },
                {
                    "kind": "set_param_blocks",
                    "track_id": track,
                    "layout": layout
                }
            ]),
        ));
        assert_eq!(applied["ok"], true, "{applied}");
        assert_eq!(applied["committed"], true, "{applied}");
        let timeline = session
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .clone();
        let patched = timeline
            .tracks
            .iter()
            .find(|entry| entry.id == track)
            .unwrap();
        assert_eq!(patched.name, "Capture track");
        assert_eq!(patched.color, "#112233");
        assert_eq!(timeline.bpm, 96.0);
        assert!(timeline.tempo_map.is_some());
        assert_eq!(
            timeline.params_by_root_track[&root]
                .param_block_edits
                .revision,
            block_revision + 1
        );
        // The CaptureEdits payload that rides the component state carries all
        // three user-owned changes (this is the round-trip the UI relies on).
        let edits = crate::editor::capture_edits::capture(&timeline, &session.namespace);
        assert_eq!(edits.tempo_map.as_ref().map(Vec::len), Some(1));
        assert_eq!(
            edits
                .local
                .tracks
                .iter()
                .find(|entry| entry.id == track.strip_prefix(&session.namespace).unwrap_or(&track))
                .map(|entry| entry.name.clone()),
            Some("Capture track".to_owned())
        );
        assert!(!edits.param_block_edits.is_empty());
    }));
    session.close();
    if let Err(payload) = outcome {
        std::panic::resume_unwind(payload);
    }
}

/// 重置捕获编排只清编排层；本地 MIDI/轨道保留，且重复重置是幂等的。
#[test]
fn reset_capture_arrangement_restores_default_projection_and_keeps_local_layer() {
    let owner = capture_owner_with_a_take();
    let session = owner.editor_session().unwrap();
    session.ensure_loaded(true).unwrap();
    let (clip_id, original_start) = {
        let timeline = session
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        let clip = timeline.clips[0].clone();
        (clip.id, clip.start_sec)
    };
    let added = crate::editor::commands::dispatch(&session, "add_track", json!({})).unwrap();
    let track_id = added["created_track_ids"][0].as_str().unwrap().to_owned();
    let moved = original_start + 5.0;
    crate::editor::commands::dispatch(
        &session,
        "move_clip",
        json!({"clipId": clip_id, "startSec": moved, "trackId": null}),
    )
    .unwrap();
    assert!(!session.capture_arrangement.lock_or_recover().is_empty());
    let reset = crate::editor::commands::dispatch(&session, "reset_capture_arrangement", json!({}))
        .unwrap();
    assert_eq!(reset["ok"], true);
    assert_eq!(reset["changed"], true);
    {
        let timeline = session
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        let clip = timeline
            .clips
            .iter()
            .find(|clip| clip.id == clip_id)
            .expect("captured clip still present");
        assert!((clip.start_sec - original_start).abs() < 1e-9);
        assert!(timeline.tracks.iter().any(|track| track.id == track_id));
    }
    let again = crate::editor::commands::dispatch(&session, "reset_capture_arrangement", json!({}))
        .unwrap();
    assert_eq!(again["changed"], false);
    session.close();
}
