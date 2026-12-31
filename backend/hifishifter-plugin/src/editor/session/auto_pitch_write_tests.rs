//! 自动音高写回（静默合并 + 批量上限）的回归测试（自 `session.rs` 内联模块机械外移）。

use super::*;

/// 装好一个"有唯一宿主 take、take 上不带静态音高"的会话。
///
/// 【为什么把渲染按成终态错误】夹具注入的原线是**假的**：会话 actor 一旦真的开始渲染，
/// `complete_cached_analysis` 会按 clip 缓存重算原线（夹具里没有缓存，结果全是 0），
/// 把注入的 60 抹掉 —— 与「新增片段自动导入」的用例同一条处置。
fn bind_take_host(
    owner: &Arc<crate::render::extension::ExtensionOwner>,
) -> &'static crate::host::reaper::MockHost {
    // 【先初始化设置仓库，再让用例改进程级开关】仓库首次读取会按磁盘默认值
    // `apply_to_process`；如果它发生在用例把开关置真之后，就会把真值覆盖回默认。
    // 这个夹具保证"加载"先于"改值"，用例本身只测自动写入链路。
    let _ = crate::settings_store::settings();
    let host = crate::host::reaper::MockHost::new();
    host.enable_item_state(&host.single_take_chunk());
    host.set_value("D_POSITION", 0.);
    // 【必须等于素材真实时长（4 个采样点）】`host_edit_target` 会把 item 几何与 ARA
    // 内容对齐；长度对不上时它判"没有唯一绑定的 take"，整条桥接路径直接不可用。
    host.set_value("D_LENGTH", 4. / 44100.);
    host.set_value("D_PLAYRATE", 1.);
    host.set_value("D_PITCH", 0.);
    unsafe {
        owner.bind_host_adapter(host.context());
    }
    owner.refresh_host_transport();
    host
}

/// 把夹具的片段改成一个可分辨的时间窗（0 s 起、40 ms 长），返回 (clip, root)。
fn eight_frame_clip(editor: &EditorSession) -> (String, String) {
    let mut timeline = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
    let clip_id = timeline.clips[0].id.clone();
    let track_id = timeline.clips[0].track_id.clone();
    let clip = timeline
        .clips
        .iter_mut()
        .find(|clip| clip.id == clip_id)
        .unwrap();
    clip.start_sec = 0.0;
    clip.length_sec = 0.04;
    let root = timeline.resolve_root_track_id(&track_id).unwrap();
    timeline.ensure_params_for_root(&root);
    (clip_id, root)
}

/// 给这条根轨道喂一段**原线**（分析结果），让导出侧能算出非零偏移。
///
/// 【为什么必须自己填】夹具没有分析缓存，文档视图里的 `pitch_orig` 是整段 0；而 0 会让
/// 导出侧按"这一帧没有音高"处理 ⇒ 偏移恒为 0 ⇒ 空包络。这里要钉的是"音高线变了 ⇒
/// 包络跟着变"，前提得先有一段真实的原线。
///
/// 【每轮都要重新喂】权威写入结束时会 `install_document_params`，按文档视图**整条**
/// 替换该根轨道的参数 entry —— 夹具的 view 里没有原线，注入的那段会被覆盖掉。
fn feed_original_pitch(editor: &EditorSession, root: &str, semitones: f32) {
    let mut timeline = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
    let frames = (timeline.project_sec.max(0.0) * 1000.0 / timeline.frame_period_ms().max(0.1))
        .ceil() as usize;
    let params = timeline.params_by_root_track.get_mut(root).unwrap();
    params.pitch_orig = vec![60.0; frames.max(8)];
    params.pending_pitch_offset = None;
    let _ = semitones;
}

/// 跑一轮「编辑 → 停手 → 服务」，直到宿主那边真的出现包络（最多三次）。
///
/// 【为什么要重试】夹具的文档视图里没有分析基线，而会话 actor 每 100 ms 会按视图把
/// 参数 entry **整条重装**一次：「喂原线」与「服务跑一轮」之间被它打断时，这一轮就会
/// 算成空包络。真实环境里原线由分析发布、不会被这样抹掉 —— 重试只是让用例只判
/// "这条链路通不通"，不去赌两个线程的时序。
fn settle_until_written(
    editor: &EditorSession,
    root: &str,
    host: &crate::host::reaper::MockHost,
    values: &[f32; 8],
) -> bool {
    for _ in 0..3 {
        editor
            .write_authority_frames(root, "pitch", 0, values, None, true)
            .expect("插件宿主必须应答权威写口")
            .expect("权威写入必须成功");
        feed_original_pitch(editor, root, 3.0);
        editor.auto_pitch_write.lock_or_recover().due = Some(Instant::now());
        editor.service_auto_pitch_write();
        if host.item_state_chunk.borrow().contains("<PITCHENV") {
            return true;
        }
    }
    false
}

fn count(calls: &[String], name: &str) -> usize {
    calls.iter().filter(|call| call.as_str() == name).count()
}

/// **端到端：一次静默下来的音高编辑会把包络写进宿主。**
///
/// 【为什么这条必须存在】每条判据各自成立、但链子接不上时，用户看到的都是"打开了开关，
/// 什么也没发生"：写口没有武装、心跳没有消费、或者指纹把唯一该写的那条挡住了。
#[test]
fn a_settled_pitch_edit_writes_the_take_envelope() {
    let _serial = hifishifter_kernel::config::channel_policy_test_guard();
    let (model, owner, _identity) = crate::editor::session::tests::fixture();
    let host = bind_take_host(&owner);
    let editor = owner.editor_session().unwrap();
    editor.ensure_loaded(false).unwrap();
    assert!(
        owner.effective_host_capabilities().take_pitch_bridge,
        "假宿主必须声明 take 音高桥能力，否则服务在能力门禁处直接返回"
    );
    let (_clip_id, root) = eight_frame_clip(&editor);
    // 【开关必须在会话创建之后设】`new_with` 会读一次 `settings_store`，那次惰性加载
    // 会把进程级开关按磁盘上的值（默认关）重新下发。
    hifishifter_kernel::config::set_reaper_auto_take_pitch_write(true);

    // 静默期到了（心跳每 100 ms 一轮，测试里直接把到期时刻拨到"已经过了"）。
    assert!(
        settle_until_written(&editor, &root, host, &[3.0_f32; 8]),
        "宿主的 take 上必须出现音高包络：{}",
        host.item_state_chunk.borrow()
    );
    let chunk = host.item_state_chunk.borrow().clone();
    assert!(chunk.contains("PT "), "包络里必须至少有断点：{chunk}");
    assert_eq!(
        host.item_value("D_PITCH"),
        Some(0.),
        "写完后 Item 音高偏移必须归零（包络是 REAPER 侧唯一来源）"
    );
    hifishifter_kernel::config::set_reaper_auto_take_pitch_write(false);
    drop(model);
    editor.close();
}

/// **线没变就不再碰宿主（连 chunk 都不读）。**
///
/// 【为什么这条是"一次编辑一次写入"的另一半】拖动期间前端每帧写一次，写完还会落一次
/// settle；没有指纹的话每一轮都要读一遍宿主的 chunk 才发现"其实一样"。判据必须发生在
/// **发命令之前**。
#[test]
fn a_settle_without_a_real_change_does_not_touch_the_host() {
    let _serial = hifishifter_kernel::config::channel_policy_test_guard();
    let (model, owner, _identity) = crate::editor::session::tests::fixture();
    let host = bind_take_host(&owner);
    let editor = owner.editor_session().unwrap();
    editor.ensure_loaded(false).unwrap();
    *editor.error.lock_or_recover() = Some("fixture: rendering disabled".into());
    std::thread::sleep(Duration::from_millis(300));
    let (_clip_id, root) = eight_frame_clip(&editor);
    hifishifter_kernel::config::set_reaper_auto_take_pitch_write(true);

    assert!(
        settle_until_written(&editor, &root, host, &[3.0_f32; 8]),
        "宿主的 take 上必须出现音高包络：{}",
        host.item_state_chunk.borrow()
    );
    let after_first = count(&host.calls(), "get-item-state");

    // 再写一遍**同样的值**（编辑器里常见：抬手前的最后一帧重复提交）。
    editor
        .write_authority_frames(&root, "pitch", 0, &[3.0_f32; 8], None, false)
        .expect("插件宿主必须应答权威写口")
        .expect("权威写入必须成功");
    // 权威写入会按文档视图重装参数 entry（夹具的 view 里没有原线）—— 补回去，让这一轮
    // 与上一轮**只差"线没变"**这一件事。
    feed_original_pitch(&editor, &root, 3.0);
    editor.auto_pitch_write.lock_or_recover().due = Some(Instant::now());
    editor.service_auto_pitch_write();

    assert_eq!(
        count(&host.calls(), "get-item-state"),
        after_first,
        "包络没变时不得再读一次宿主的 chunk（判据在发命令之前）"
    );
    hifishifter_kernel::config::set_reaper_auto_take_pitch_write(false);
    drop(model);
    editor.close();
}

/// **一次手势只写一次。**
///
/// 拖动期间每帧一笔，全部落在同一个静默窗里 ⇒ settle 只发一次命令、宿主只被写一次。
#[test]
fn a_drag_inside_one_quiet_window_writes_once() {
    let _serial = hifishifter_kernel::config::channel_policy_test_guard();
    let (model, owner, _identity) = crate::editor::session::tests::fixture();
    let host = bind_take_host(&owner);
    let editor = owner.editor_session().unwrap();
    editor.ensure_loaded(false).unwrap();
    *editor.error.lock_or_recover() = Some("fixture: rendering disabled".into());
    std::thread::sleep(Duration::from_millis(300));
    let (_clip_id, root) = eight_frame_clip(&editor);
    hifishifter_kernel::config::set_reaper_auto_take_pitch_write(true);

    for value in [1.0_f32, 2.0, 3.0, 4.0] {
        editor
            .write_authority_frames(&root, "pitch", 0, &[value; 8], None, false)
            .expect("插件宿主必须应答权威写口")
            .expect("权威写入必须成功");
    }
    assert!(
        settle_until_written(&editor, &root, host, &[4.0_f32; 8]),
        "宿主的 take 上必须出现音高包络：{}",
        host.item_state_chunk.borrow()
    );

    assert_eq!(
        count(&host.calls(), "set-item-state"),
        1,
        "四笔编辑落在同一个静默窗里，宿主只该被写一次：{:?}",
        host.calls()
    );
    hifishifter_kernel::config::set_reaper_auto_take_pitch_write(false);
    drop(model);
    editor.close();
}

/// **一片必须小到"写完之后 actor 还能立刻干别的"。**
///
/// 【为什么把它钉成断言】`AUTO_PITCH_WRITE_BATCH` 曾经是 64：52 条片段在一次心跳里
/// 全部写完，每条都要 `UpdateItem` + `UpdateArrange`（同步回调 53 个 ARA 实例），
/// actor 被占住 4.3 s，渲染命令一条都进不来。这个数字只增不减地往回改一次，
/// 用户就会再看到一次"打开自动写入之后插件自己卡住"。
#[test]
#[allow(clippy::assertions_on_constants)]
fn the_auto_write_slice_stays_small_enough_to_keep_the_actor_responsive() {
    assert!(
        AUTO_PITCH_WRITE_BATCH <= 8,
        "单轮条数必须足够小：每多一条就多一轮宿主回调，而 actor 在此期间不能服务渲染"
    );
    assert!(
        AUTO_PITCH_WRITE_SLICE_GAP >= Duration::from_millis(20),
        "两片之间必须留出让路间隔，否则 8 条一片只是把同一次阻塞切成 8 段"
    );
}

/// **非音高参数不武装自动写入。**
///
/// 音量 / 共振峰之类的曲线每次拖动都会写一遍；若它们也武装，用户调一下音量就会在
/// REAPER 的 take 上重写一遍音高包络（并留一个撤销点）。
#[test]
fn a_non_pitch_edit_does_not_arm_the_auto_write() {
    let _serial = hifishifter_kernel::config::channel_policy_test_guard();
    let (model, owner, _identity) = crate::editor::session::tests::fixture();
    let _host = bind_take_host(&owner);
    let editor = owner.editor_session().unwrap();
    editor.ensure_loaded(false).unwrap();
    let (_clip_id, root) = eight_frame_clip(&editor);
    hifishifter_kernel::config::set_reaper_auto_take_pitch_write(true);

    editor
        .write_authority_frames(&root, "tension", 0, &[0.5_f32; 8], None, true)
        .expect("插件宿主必须应答权威写口")
        .expect("权威写入必须成功");

    assert!(
        editor.auto_pitch_write.lock_or_recover().due.is_none(),
        "非音高参数不得武装自动写入"
    );
    hifishifter_kernel::config::set_reaper_auto_take_pitch_write(false);
    drop(model);
    editor.close();
}

/// **开关关着时一个字节都不碰宿主。**
///
/// 【为什么这条是本功能的第一道门】它会改写用户的工程数据，而默认值是"关"。判据写错的
/// 表现是"我从没打开过这个开关，REAPER 里的包络却变了"。
#[test]
fn the_option_being_off_keeps_the_host_untouched() {
    let _serial = hifishifter_kernel::config::channel_policy_test_guard();
    hifishifter_kernel::config::set_reaper_auto_take_pitch_write(false);
    assert!(
        !hifishifter_kernel::config::UiSettings::default().reaper_auto_take_pitch_write,
        "这个开关必须默认关闭：它会在用户没点任何东西的时候改写宿主工程"
    );
    let (model, owner, _identity) = crate::editor::session::tests::fixture();
    let host = bind_take_host(&owner);
    let editor = owner.editor_session().unwrap();
    editor.ensure_loaded(false).unwrap();
    *editor.error.lock_or_recover() = Some("fixture: rendering disabled".into());
    std::thread::sleep(Duration::from_millis(300));
    let (_clip_id, root) = eight_frame_clip(&editor);
    let before = host.item_state_chunk.borrow().clone();

    editor
        .write_authority_frames(&root, "pitch", 0, &[3.0_f32; 8], None, true)
        .expect("插件宿主必须应答权威写口")
        .expect("权威写入必须成功");
    editor.service_auto_pitch_write();

    assert_eq!(
        host.item_state_chunk.borrow().clone(),
        before,
        "开关关着时不得改写宿主 take"
    );
    assert_eq!(count(&host.calls(), "set-item-state"), 0);
    drop(model);
    editor.close();
}

/// **自动档绝不删掉已经存在的包络。**
///
/// 【为什么这是数据丢失】这一轮算出来是空点集时，写进去的就是"空包络"—— 而空包络 =
/// 删掉整个 `<PITCHENV>`。用户刚在 REAPER 里画好的包络会在一次"顺手写一下"里消失，
/// 而报告只会说"写了 N 条"。手动档这么做是语义的一部分（用户点名要转），自动档不行。
#[test]
fn a_settle_never_deletes_an_existing_take_envelope() {
    let _serial = hifishifter_kernel::config::channel_policy_test_guard();
    let (model, owner, _identity) = crate::editor::session::tests::fixture();
    let host = bind_take_host(&owner);
    // 宿主 take 上先有一条包络（用户在 REAPER 里画的）。
    let chunk = "<ITEM\nPOSITION 0\nLENGTH 0.00009070294784580499\nSEL 1\n\
                 IGUID {11111111-1111-1111-1111-111111111111}\n\
                 SOFFS 0\nPLAYRATE 1 1 0\nGUID {22222222-2222-2222-2222-222222222222}\n\
                 <SOURCE WAVE\nFILE \"ara://source\"\n>\n\
                 <PITCHENV\nACT 1 -1\nVIS 1 1 1\nLANEHEIGHT 0 0\nARM 0\n\
                 DEFSHAPE 0 12 -1\nPT 0.00000000000000000 4.00000000000000000 0\n>\n>\n";
    host.enable_item_state(chunk);
    let editor = owner.editor_session().unwrap();
    editor.ensure_loaded(false).unwrap();
    let (_clip_id, root) = eight_frame_clip(&editor);
    // 【不喂待应用偏移】夹具的文档视图里没有分析结果 —— 这一轮算出来必然是空点集。
    hifishifter_kernel::config::set_reaper_auto_take_pitch_write(true);

    editor
        .write_authority_frames(&root, "pitch", 0, &[3.0_f32; 8], None, true)
        .expect("插件宿主必须应答权威写口")
        .expect("权威写入必须成功");
    editor.auto_pitch_write.lock_or_recover().due = Some(Instant::now());
    editor.service_auto_pitch_write();

    assert_eq!(
        *host.item_state_chunk.borrow(),
        chunk,
        "自动档不得删掉用户在 REAPER 里画好的包络"
    );
    hifishifter_kernel::config::set_reaper_auto_take_pitch_write(false);
    drop(model);
    editor.close();
}

/// **take 自带 `D_PITCH` 的片段不接管。**
///
/// 手动转换会把 `D_PITCH` 归零（"让包络成为 REAPER 侧唯一来源"），而那一步是用户点出来的。
/// 自动写入是**没点任何东西**时发生的：若照做，用户先前在 REAPER 里设的 Item 音高偏移会在
/// 第一次编辑时无声消失，且从插件界面完全看不出来。
#[test]
fn a_take_with_its_own_pitch_offset_is_left_alone() {
    let _serial = hifishifter_kernel::config::channel_policy_test_guard();
    let (model, owner, _identity) = crate::editor::session::tests::fixture();
    let host = bind_take_host(&owner);
    host.set_value("D_PITCH", 3.);
    let editor = owner.editor_session().unwrap();
    editor.ensure_loaded(false).unwrap();
    *editor.error.lock_or_recover() = Some("fixture: rendering disabled".into());
    std::thread::sleep(Duration::from_millis(300));
    let (_clip_id, root) = eight_frame_clip(&editor);
    hifishifter_kernel::config::set_reaper_auto_take_pitch_write(true);
    let before = host.item_state_chunk.borrow().clone();

    editor
        .write_authority_frames(&root, "pitch", 0, &[3.0_f32; 8], None, true)
        .expect("插件宿主必须应答权威写口")
        .expect("权威写入必须成功");
    // 【原线要在写完权威之后补】否则证明不了"是被 D_PITCH 挡住的"。
    feed_original_pitch(&editor, &root, 3.0);
    editor.auto_pitch_write.lock_or_recover().due = Some(Instant::now());
    editor.service_auto_pitch_write();

    assert_eq!(
        host.item_state_chunk.borrow().clone(),
        before,
        "自带 D_PITCH 的 take 不得被自动接管（那会把那个偏移抹掉）"
    );
    assert_eq!(
        host.item_value("D_PITCH"),
        Some(3.),
        "被跳过的片段连 D_PITCH 都不该被归零"
    );
    hifishifter_kernel::config::set_reaper_auto_take_pitch_write(false);
    drop(model);
    editor.close();
}

/// **自动写出来的包络与手动点一次得到的逐字相同。**
///
/// 【为什么这条必须存在】两个入口若各写一份数学，听感差异是最难被用户描述出来的一类
/// bug（"好像偏了一点"）。这里用同一份宿主 chunk 做判据：先自动写一次、记下文本，再把
/// chunk 还原、手动跑一次同样的命令，两份必须一字不差。
#[test]
fn the_automatic_write_matches_the_manual_command_byte_for_byte() {
    let _serial = hifishifter_kernel::config::channel_policy_test_guard();
    let (model, owner, _identity) = crate::editor::session::tests::fixture();
    let host = bind_take_host(&owner);
    let editor = owner.editor_session().unwrap();
    editor.ensure_loaded(false).unwrap();
    *editor.error.lock_or_recover() = Some("fixture: rendering disabled".into());
    std::thread::sleep(Duration::from_millis(300));
    let (clip_id, root) = eight_frame_clip(&editor);
    hifishifter_kernel::config::set_reaper_auto_take_pitch_write(true);

    assert!(
        settle_until_written(&editor, &root, host, &[3.0_f32; 8]),
        "宿主的 take 上必须出现音高包络：{}",
        host.item_state_chunk.borrow()
    );
    let automatic = host.item_state_chunk.borrow().clone();

    // 还原宿主，再让手动命令跑一遍**同一条线**。
    host.enable_item_state(&host.single_take_chunk());
    host.set_value("D_PITCH", 0.);
    super::super::commands::export_host_take_pitch(&editor, &json!({ "clipIds": [clip_id] }))
        .unwrap();

    assert_eq!(
        host.item_state_chunk.borrow().clone(),
        automatic,
        "自动档与手动命令必须写出逐字相同的 take 状态"
    );
    hifishifter_kernel::config::set_reaper_auto_take_pitch_write(false);
    drop(model);
    editor.close();
}

/// **回归：只有"呈现代次"变了，也必须重新投影。**
///
/// 【为什么这条是用户报障的可执行形式】粘贴后装配发布了新 clip，但宿主清单的
/// **几何**早就在那里了（`ui_geometry_revision` 不动）。旧实现只看几何 ⇒ 早退 ⇒
/// 已经画成占位的 clip 永远等不到媒体身份，只能靠重新加载工程恢复。
///
/// 这里钉两件事：① 只推进 `presentation_revision` 时投影必须真的跑；
/// ② 投影成功后两个读数都要被记住 —— 否则同一代变化会被每一轮重复投影。
#[test]
fn a_presentation_only_change_is_projected_without_a_geometry_change() {
    let (model, owner, _identity) = crate::editor::session::tests::fixture();
    let document = model.session();
    let editor = owner.editor_session().unwrap();
    crate::editor::session::tests::wait_for_source_files(&editor);
    editor.ensure_loaded(true).unwrap();
    let geometry = document.ui_geometry_revision.load(Ordering::Acquire);
    // 只推进"编辑器可见内容"：几何一个字都不动。
    document.note_presentation_changed();
    let presentation = document.presentation_revision.load(Ordering::Acquire);
    editor.refresh_ui_geometry(&document, false);
    assert_eq!(
        document.ui_geometry_revision.load(Ordering::Acquire),
        geometry,
        "夹具前提：这一轮没有几何变化"
    );
    assert_eq!(
        editor.ui_geometry_version.load(Ordering::Acquire),
        geometry,
        "夹具前提：投影必须真的成功（失败时两个读数都不推进，留给下一轮）"
    );
    assert_eq!(
        editor.ui_presentation_version.load(Ordering::Acquire),
        presentation,
        "只推进呈现代次也必须重新投影，否则新粘贴的 Clip 永远等不到源"
    );
    document.close();
    drop(model);
    editor.close();
}
