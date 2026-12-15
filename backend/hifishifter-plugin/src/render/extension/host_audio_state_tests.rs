//! 宿主音频分类的纯函数回归。

use super::*;
use crate::sync::DOCUMENT_TRANSACTION;

/// 造一组事实。
///
/// 【为什么是命名构造而不是继续用位置参数】判据在这几轮里反复增删，六个位置参数每加
/// 一个都会让**全部**用例按顺序静默错位 —— 而错位不会报错，只会让"folder 父轨"被喂进
/// "item 数"这类槽位，用例照样通过。
///
/// 默认值表达的是**最常见的稳态**：实例已到齐、已经求解过、而且解出的条数与 `bound`
/// 一致。只有钉住"实例还在到"或"还没求解"的用例才显式改这两个字段。
fn facts(
    folder_parent: bool,
    items: usize,
    midi_items: usize,
    claimed: usize,
    assigned: usize,
    bound: usize,
) -> HostAudioFacts {
    HostAudioFacts {
        assigned,
        bound,
        items,
        midi_items,
        claimed,
        instances: assigned,
        solve: Some((assigned, bound)),
        folder_depth: if folder_parent { Some(1) } else { None },
    }
}

#[test]
fn a_claimed_item_means_ready() {
    let status = classify_host_audio(&facts(false, 3, 0, 1, 0, 0));
    assert_eq!(status.state, HostAudioState::Ready);
    assert_eq!(status.waiting_items, 0);
}

#[test]
fn an_empty_project_is_not_a_fault() {
    let status = classify_host_audio(&facts(false, 0, 0, 0, 0, 0));
    assert_eq!(status.state, HostAudioState::Ready);
    assert_eq!(status.waiting_items, 0);
}

#[test]
fn items_without_regions_on_a_plain_track_are_awaiting() {
    let status = classify_host_audio(&facts(false, 2, 0, 0, 0, 0));
    assert_eq!(status.state, HostAudioState::AwaitingRegions);
    assert_eq!(status.waiting_items, 2);
}

#[test]
fn items_without_regions_on_a_folder_parent_are_named_precisely() {
    let status = classify_host_audio(&facts(true, 2, 0, 0, 0, 0));
    assert_eq!(status.state, HostAudioState::FolderParentWithoutRegions);
    assert_eq!(status.waiting_items, 2);
}

/// 认领数超过清单数（诊断计数口径不一致）时不得下溢成天文数字。
#[test]
fn an_over_counted_claim_does_not_underflow() {
    let status = classify_host_audio(&facts(false, 1, 0, 5, 0, 0));
    assert_eq!(status.state, HostAudioState::Ready);
    assert_eq!(status.waiting_items, 0);
}

/// **"拿到了 region 但一条都绑不上"必须与"还没拿到"分开报。**
///
/// 【为什么这是回归测试】这正是用户报障的场景：FX 挂在 folder 父轨上，宿主分配了
/// 整组 region（实测 2 条），而候选 item 只有 1 个 ⇒ 按几何唯一匹配一条都对不上。
/// 此前这个读数**只存在于刷屏日志里**（见 `BindingReport`），界面上没有任何对应物。
/// 判据一旦退化成"等待中"，用户就又回到"时间线是空的、没有任何说明"。
#[test]
fn assigned_but_unbound_regions_are_reported_as_such() {
    // 求解跑过、覆盖了当前全部分配、结果为 0 —— 这才是"对不上"。
    let status = classify_host_audio(&facts(false, 1, 0, 0, 2, 0));
    assert_eq!(status.state, HostAudioState::UnmatchedRegions);
    assert_eq!(status.waiting_items, 1);
    // 优先于 folder 判定：它更具体（folder 判定说的是"一个都没拿到"）。
    let status = classify_host_audio(&facts(true, 1, 0, 0, 2, 0));
    assert_eq!(
        status.state,
        HostAudioState::UnmatchedRegions,
        "已分配但未绑定比 folder 父轨更具体，必须优先报出"
    );
}

/// **"还没求解"与"求解了对不上"必须分开。**
///
/// 【为什么这是回归测试】旧读数把两者压成同一对 `(0, 0)`（`unwrap_or((0, 0))`），
/// 于是重开工程后那 3.6 秒的**正常加载窗口**被报成"宿主分配的区域对不上片段"——
/// 用户照着这条提示去改工程，而真正该做的是等。
#[test]
fn an_unsolved_assignment_is_not_a_mismatch() {
    // 实例到齐、region 也到齐，只是还没求解 ⇒ 暂缓。
    let mut pending = facts(false, 1, 0, 0, 2, 0);
    pending.solve = None;
    let status = classify_host_audio(&pending);
    assert_eq!(status.state, HostAudioState::AwaitingBinding);
    assert_eq!(status.waiting_items, 1);

    // 求解只覆盖了 1 条（新来的 region 还没轮到）⇒ 仍然不是"对不上"。
    let mut stale = facts(false, 2, 0, 0, 2, 0);
    stale.solve = Some((1, 0));
    assert_eq!(
        classify_host_audio(&stale).state,
        HostAudioState::AwaitingBinding,
        "求解覆盖不到当前分配时，「对不上」这个结论不成立"
    );
}

/// **实例还在陆续到达时是"正在接入"，不是任何故障。**
///
/// 【为什么必须单列】REAPER 按 playback region 建实例（参考工程 52 个）。加载窗口里
/// 界面上该显示"正在接入 k/n"，而此前它与"宿主分配的区域对不上片段"同形。
#[test]
fn instances_still_arriving_are_connecting() {
    let mut arriving = facts(false, 52, 0, 0, 52, 0);
    arriving.instances = 7;
    arriving.solve = None;
    let status = classify_host_audio(&arriving);
    assert_eq!(status.state, HostAudioState::Connecting);
    assert_eq!(status.waiting_items, 52);
}

/// **没有宿主 item 清单的宿主（ARA-only）不得被这套判据误判。**
///
/// 【为什么这是回归测试】Studio One / Cubase / Logic 不提供原生 item 清单，于是
/// `items == 0` 而 region 数照样大于 0。让判据继续往下走，每一个 ARA-only 工程都会
/// 挂着一条假的故障横幅。
#[test]
fn a_host_without_an_item_inventory_stays_ready() {
    let mut ara_only = facts(false, 0, 0, 0, 52, 0);
    ara_only.solve = None;
    let status = classify_host_audio(&ara_only);
    assert_eq!(status.state, HostAudioState::Ready);
    assert_eq!(status.waiting_items, 0);
}

/// 部分绑定（1/2）不算本态：有片段能显示，就不是"片段凭空消失"那种症状。
///
/// 【为什么钉住】把部分绑定也报成"未绑定"会让一个**大部分正常**的工程挂上一条
/// 误导性的警告。本态专指"一条都没绑上"。
#[test]
fn partial_binding_is_not_reported_as_unmatched() {
    let status = classify_host_audio(&facts(false, 2, 0, 1, 2, 1));
    assert_eq!(status.state, HostAudioState::Ready);
}

/// **MIDI item 不计入"等待宿主音频"。**
///
/// 【为什么这是回归测试】ARA 2.0 没有 MIDI region，MIDI item 永远不会被认领。
/// 旧判据 `item_count - claimed_items` 于是把"1 个 MIDI item、0 个 region"判成
/// `AwaitingRegions`：文档不发布 → 宿主不给音频 item 分配 region → claimed 永远
/// 是 0。一个 MIDI item 就能把整份文档锁死，10 秒后是一条红字。
#[test]
fn classify_ignores_midi_items() {
    // 1 个 MIDI、0 个音频 ⇒ Ready，且没有"等待"。
    let status = classify_host_audio(&facts(false, 1, 1, 0, 0, 0));
    assert_eq!(status.state, HostAudioState::Ready);
    assert_eq!(status.waiting_items, 0);

    // 1 MIDI + 1 音频、音频已认领 ⇒ Ready。
    let status = classify_host_audio(&facts(false, 2, 1, 1, 0, 0));
    assert_eq!(status.state, HostAudioState::Ready);
    assert_eq!(status.waiting_items, 0);

    // 1 音频未认领 ⇒ Awaiting，等待量是 1（不是 2）。
    let status = classify_host_audio(&facts(false, 2, 1, 0, 0, 0));
    assert_eq!(status.state, HostAudioState::AwaitingRegions);
    assert_eq!(status.waiting_items, 1);

    // 全是 MIDI ⇒ Ready。
    let status = classify_host_audio(&facts(true, 3, 3, 0, 0, 0));
    assert_eq!(status.state, HostAudioState::Ready);
}

/// 读不出 folder 结构（`None`）时退回"等待中"，不得凭空报 folder 父轨。
#[test]
fn an_unknown_folder_structure_falls_back_to_the_previous_classification() {
    let status = classify_host_audio(&facts(false, 2, 0, 0, 0, 0));
    assert_eq!(status.state, HostAudioState::AwaitingRegions);
    let status = classify_host_audio(&facts(true, 2, 0, 0, 0, 0));
    assert_eq!(status.state, HostAudioState::FolderParentWithoutRegions);
}

/// `process` 选快照必须按 `setupProcessing` 的**权威率**，不能按宿主上下文率拒绝。
///
/// 【为什么这是回归测试】此前 `process` 用 `ProcessContext::sample_rate` 且只认
/// 44.1/48k，其余 `kResultFalse` —— 而 `setupProcessing` 已接受 44.1..192k。两者
/// 不一致时（96k 宿主）音频线程持续返回错误码：静音、甚至被踢出链路。
#[test]
fn the_snapshot_index_follows_the_declared_setup_rate() {
    let owner = ExtensionOwner::default();
    // 未声明 ⇒ 按传入率就近。
    assert_eq!(owner.snapshot_index_for_rate(44100.0), 0);
    assert_eq!(owner.snapshot_index_for_rate(48000.0), 1);
    // 非原生率：整数倍优先（88.2k→44.1k，176.4k→44.1k），96k/192k→48k。
    assert_eq!(owner.snapshot_index_for_rate(88200.0), 0);
    assert_eq!(owner.snapshot_index_for_rate(176400.0), 0);
    assert_eq!(owner.snapshot_index_for_rate(96000.0), 1);
    assert_eq!(owner.snapshot_index_for_rate(192000.0), 1);
    // 非整数倍（44.1k 的奇数倍之外）退到最近的原生率。
    assert_eq!(owner.snapshot_index_for_rate(50000.0), 1);
    assert_eq!(owner.snapshot_index_for_rate(44101.0), 0);
    // `setupProcessing` 的声明优先：96k 工程里即便 context 报 44.1 也按 96k 选。
    owner.set_setup_sample_rate(96000.0);
    assert_eq!(owner.setup_sample_rate(), 96000.0);
    assert_eq!(owner.snapshot_index_for_rate(44100.0), 1);
    // 非法声明被忽略（保持上一次的有效值）。
    owner.set_setup_sample_rate(f64::NAN);
    assert_eq!(owner.setup_sample_rate(), 96000.0);
    owner.set_setup_sample_rate(0.0);
    assert_eq!(owner.setup_sample_rate(), 96000.0);
}

/// 分类名是前端查 catalog 的键：改名即破坏文案，必须显式钉住。
///
/// 【为什么只剩这几态】宿主支持类提示（"本宿主尚不支持" / "此宿主只提供 ARA"）已整体
/// 删除：前者从来没有产出者（`bind_host_adapter` 只存 `Some(Native)` 或 `None`，而
/// `host_backend()` 把 `None` 映射成 `AraOnly`），后者对每一个能打开编辑器的宿主都是
/// 假的 —— ARA-only 宿主本来就正常工作，只读的只有片段几何写回，而那由能力位门控。
#[test]
fn classification_names_are_stable_catalog_keys() {
    assert_eq!(HostAudioState::Ready.as_str(), "ready");
    assert_eq!(HostAudioState::AwaitingRegions.as_str(), "awaiting_regions");
    assert_eq!(
        HostAudioState::FolderParentWithoutRegions.as_str(),
        "folder_parent_without_regions"
    );
    // 【为什么单独钉住这一条】它是"拿到了 region 但绑不上"的唯一分类名。与
    // `folder_parent_without_regions` 合并会让"宿主分配了但匹配不上"被说成
    // "宿主没分配"，而两者的成因与处置不同。
    assert_eq!(
        HostAudioState::UnmatchedRegions.as_str(),
        "unmatched_regions"
    );
    assert_ne!(
        HostAudioState::UnmatchedRegions.as_str(),
        HostAudioState::FolderParentWithoutRegions.as_str(),
        "「分配了但绑不上」不是「没拿到 region」"
    );
    // 【为什么单独钉住这一条】"插件拒收了 region"看起来与"还在等"一模一样，但处置
    // 相反：后者该等，前者再等也不会来。混成一个名字会让用户无限期等一个永不到达
    // 的东西，而他唯一能做的是重载插件。
    assert_eq!(HostAudioState::RegionRejected.as_str(), "region_rejected");
    assert_ne!(
        HostAudioState::RegionRejected.as_str(),
        HostAudioState::AwaitingRegions.as_str(),
        "「插件拒收」不是「宿主还没交付」"
    );
}

/// **不变量：渲染输入失效必须通知本文档的**全部** owner，而不只是发现变化的那个实例。**
///
/// 【为什么这是回归测试】REAPER 按轨道管理 ARA 实例：20 ms 定时器与清单采样跑在
/// 编辑/视图实例上（`role == 2`），而快照被播放渲染实例持有（`role == 1`）。
/// 此前 `RenderFacts` 变化时调用的是 `self.prepare()` —— 编辑实例的 `prepare()`
/// 首行就因 `!renders_playback()` 直接返回，播放实例**从未被通知**。用户报障：
/// "在宿主里倒放 Take，波形更新了、声音没变，编辑一下才对"（编辑路径恰好遍历了
/// 全部 owner，所以"碰巧"恢复）。单实例夹具无法区分"通知全部"与"只通知自己"，
/// 因此必须让编辑实例触发、断言播放实例被通知。
#[test]
fn render_input_invalidation_reaches_the_playback_instance() {
    let (model, owners, _ids) = crate::editor::session::tests::workspace_fixture();
    let document = model.session();
    let playback = owners[0].clone();
    assert!(
        playback.renders_playback(),
        "夹具第一个实例必须是播放渲染器"
    );
    let editor = Arc::new(ExtensionOwner::default());
    let _raw = editor
        .bind_to_document(
            document.clone(),
            ApiGeneration::V2Final,
            ExtensionRoles::all(),
            ExtensionRoles::EDITOR_RENDERER,
            None,
        )
        .unwrap();
    assert!(
        editor.is_editor_only(),
        "本夹具的第二个实例必须是编辑器实例"
    );
    // 编辑实例自己的 prepare() 是合法 no-op（它不持有快照）；关键是播放实例必须被通知。
    let before = playback.prepare_requests.load(Ordering::Acquire);
    let epoch_before = document.render_epoch.load(Ordering::Acquire);
    // 持事务调用：`prepare_job` 会在事务处阻塞，后台不会真的去渲染合成夹具文档
    // （与 `vst3.rs` 的离线 setup 用例同一手法）。`invalidate_render_input` 刻意
    // **不**取事务，所以这里不会自锁。
    let held = document
        .transaction
        .lock_or_recover_named(DOCUMENT_TRANSACTION, crate::sync::LockRank::Transaction);
    document.invalidate_render_input();
    assert!(
        document.render_epoch.load(Ordering::Acquire) > epoch_before,
        "渲染输入失效必须推进 render_epoch（PreparedVersion 才会失配）"
    );
    assert_eq!(
        playback.prepare_requests.load(Ordering::Acquire),
        before + 1,
        "播放实例必须被通知重排，而不是只通知发现变化的实例"
    );
    drop(held);
    // 放行后等后台排空，避免用例结束时与仍在运行的任务抢生命周期。
    for owner in [&playback, &owners[1]] {
        if let Some(worker) = owner.preparation() {
            let _ = worker
                .wait_idle_until(std::time::Instant::now() + std::time::Duration::from_secs(3));
        }
    }
}

/// **ARA-only 后端的渲染事实必须推进 `render_epoch`。**
///
/// 【为什么这是回归测试】原生扩展缺席时 `refresh_ui_inventory` 此前直接 `return`，
/// `render_facts` 永不更新、`render_epoch` 永不推进 ⇒ 宿主在 ARA 侧改了时间拉伸 /
/// 内容淡化，插件继续用旧配置渲染（静默的正确性 bug）。本用例不绑任何原生宿主，
/// 只翻 ARA region 的 `is_timestretch_enabled`，断言事实被采到且渲染被失效。
#[test]
fn ara_only_backend_still_advances_the_render_epoch() {
    let (model, owner, _identity) = crate::editor::session::tests::fixture();
    let document = model.session();
    assert!(
        owner.native_host().is_none(),
        "夹具必须是没有原生扩展的 ARA-only 后端"
    );
    // 第一轮：时间拉伸关 ⇒ 事实从"空"变为"一个 region" ⇒ epoch 前进。
    owner.refresh_ui_inventory();
    let epoch = document.render_epoch.load(Ordering::Acquire);
    let facts = document.render_facts.lock_or_recover().clone();
    assert_eq!(facts.items.len(), 1, "ARA region 必须进渲染事实");
    assert!(
        facts.items.values().all(|f| !f.timestretch),
        "时间拉伸关时事实为假"
    );
    // 事实未变 ⇒ 幂等，不推进 epoch（否则空闲工程会被搅得反复重绘）。
    owner.refresh_ui_inventory();
    assert_eq!(
        document.render_epoch.load(Ordering::Acquire),
        epoch,
        "事实未变不得推进 render_epoch"
    );
    // 宿主在 ARA 侧开启时间拉伸 ⇒ 必须重新失效渲染。
    for region in document.regions.lock_or_recover().values_mut() {
        region.is_timestretch_enabled = true;
    }
    owner.refresh_ui_inventory();
    assert!(
        document.render_epoch.load(Ordering::Acquire) > epoch,
        "ARA 侧时间拉伸变化必须推进 render_epoch"
    );
}

/// **路由选择：有宿主撤销栈走宿主、没有走本地。**
///
/// 【为什么这是回归测试】`webview.rs` 用 `history_authority().backend() == "host"` 决定
/// `history_step` / `history_seek` 走宿主异步路径还是本地队列。
/// 判别式一旦漂移（曾把 `"host"` 写成 `"reaper"`），REAPER 里宿主撤销实际会走本地栈，
/// `history_jump*` 整条路径不可达。这里把两条栈的路由都钉死。
#[test]
fn history_routing_follows_the_authority_backend() {
    // 无原生扩展 ⇒ 本地权威栈。
    let (model, owner, _identity) = crate::editor::session::tests::fixture();
    assert_eq!(
        owner.history_authority().backend(),
        "local",
        "没有宿主撤销栈时必须走本地队列"
    );
    model.session().close();

    // 绑定原生宿主（含 Undo_* 与写接口）⇒ 宿主权威栈。
    let (model, owner, _identity) = crate::editor::session::tests::fixture();
    let host = crate::host::MockHost::new();
    host.enable_writer();
    // SAFETY: 夹具与 owner 在整个用例期间存活。
    unsafe {
        owner.bind_host_adapter(host.context());
    }
    assert!(owner.native_host().is_some(), "绑定后必须拿到原生适配器");
    assert_eq!(
        owner.history_authority().backend(),
        "host",
        "有宿主撤销栈时必须走宿主异步路径"
    );
    model.session().close();
}

/// **不变量：take 级事实变化（倒放 / 声道模式）不能被 `change count` 早退挡住。**
///
/// 【为什么这是回归测试】`ui_inventory_stamp` 早退以 `GetProjectStateChangeCount`
/// 为主，而方向是 **take 级**属性 —— 宿主未必为它推进项目 change count。只靠令牌
/// 早退会让"倒放 Take"连采样这一步都被跳过：`render_facts` 不更新 ⇒ 渲染输入不失效
/// ⇒ 波形变了、声音没变。夹具把 change count 钉住不动，只翻 `take_reversed`，断言
/// 事实仍被采到、渲染仍被失效（`FACTS_REFRESH_INTERVAL` 到期即强制重采）。
#[test]
fn a_take_level_fact_change_survives_the_change_count_early_return() {
    let (model, owner, _identity) = crate::editor::session::tests::fixture();
    let document = model.session();
    let host = crate::host::MockHost::new();
    host.enable_takes(0);
    host.enable_media();
    host.clear_markers();
    // SAFETY: 夹具与 owner 在整个用例期间存活。
    unsafe {
        owner.bind_host_adapter(host.context());
    }
    // 第一轮完整采集：方向按正放。
    owner.refresh_host_transport();
    assert!(
        document
            .render_facts
            .lock_or_recover()
            .items
            .values()
            .all(|item| !item.reversed),
        "首轮必须采到正放，否则这条测试对缺陷不敏感"
    );
    let epoch_before = document.render_epoch.load(Ordering::Acquire);
    let change = host.change_count();

    // 宿主倒放该 take，但 **不** 推进 change count（这正是要兜住的情况）。
    host.section_reports.set(true);
    host.take_reversed.set(true);
    assert_eq!(
        host.change_count(),
        change,
        "夹具必须把 change count 钉住不动，否则测不到兜底路径"
    );
    // 让强制重采兜底路径生效：把上次采集时刻倒推到间隔之前。
    *document.ui_inventory_sampled_at.lock_or_recover() = Some(
        std::time::Instant::now() - FACTS_REFRESH_INTERVAL - std::time::Duration::from_secs(1),
    );

    owner.refresh_ui_inventory();

    assert!(
        document
            .render_facts
            .lock_or_recover()
            .items
            .values()
            .all(|item| item.reversed),
        "take 级方向变化必须穿透 change-count 早退被采到"
    );
    assert!(
        document.render_epoch.load(Ordering::Acquire) > epoch_before,
        "方向变化必须失效渲染输入，否则波形变了、声音不变"
    );
    document.close();
}

/// **不变量：空闲工程反复刷清单，不得推进 `render_epoch`。**
///
/// 【为什么这是本轮的核心回归】现场一份没有任何人操作的工程，136 秒里跑了
/// 1 420 次 mixdown、写了 15 742 行日志。成因是 `render_facts` 的两个写者用**不同
/// 键空间**（宿主 item 身份 vs `ara-region-*`）交替**整表替换**同一张表 ⇒ 内容在
/// 真值与默认值之间逐轮翻转 ⇒ `facts_changed` 每轮为真 ⇒ `invalidate_render_input()`
/// ⇒ `render_epoch++` ⇒ 扇出全部实例的 `prepare()`。
///
/// 判据：连续 10 轮「强制重采」（把采样时刻倒推到间隔之前，模拟空闲时 `FACTS_
/// REFRESH_INTERVAL` 到期的兜底采样）之后，`render_epoch` 一格都没动、`render_facts`
/// 逐字相同。
#[test]
fn idle_inventory_refresh_does_not_advance_render_epoch() {
    let (model, owner, _identity) = crate::editor::session::tests::fixture();
    let document = model.session();
    let host = crate::host::MockHost::new();
    host.enable_takes(0);
    host.enable_media();
    host.clear_markers();
    // SAFETY: 夹具与 owner 在整个用例期间存活。
    unsafe {
        owner.bind_host_adapter(host.context());
    }
    // 第一轮建立基线。
    owner.refresh_host_transport();
    let epoch_before = document.render_epoch.load(Ordering::Acquire);
    let facts_before = document.render_facts.lock_or_recover().clone();
    for round in 0..10 {
        // 强制重采：这是空闲工程里唯一还在跑的路径（令牌不动，兜底间隔到期）。
        *document.ui_inventory_sampled_at.lock_or_recover() = Some(
            std::time::Instant::now() - FACTS_REFRESH_INTERVAL - std::time::Duration::from_secs(1),
        );
        owner.refresh_ui_inventory();
        assert_eq!(
            document.render_epoch.load(Ordering::Acquire),
            epoch_before,
            "第 {round} 轮空闲刷新推进了 render_epoch：渲染事实每轮都在「变」"
        );
        assert_eq!(
            &*document.render_facts.lock_or_recover(),
            &facts_before,
            "第 {round} 轮空闲刷新改写了 render_facts"
        );
    }
    document.close();
}
/// **不变量：纯几何变化（清单令牌变、渲染事实不变）必须把自动渲染重新排上队。**
///
/// 【为什么这是回归】`refresh_ui_inventory` 的纯几何分支此前只推进
/// `render_epoch`（注释声称"下一次 20 ms 定时器驱动的 prepare 会重算"），而全代码库
/// **没有**任何周期性的 `prepare()`：20 ms 节拍只做时钟采样 / 清单枚举 / 装配冲刷，
/// 播放实例没有视图定时器。于是把一个启用循环源的 item 拖长（产生循环节）之后，
/// 波形立刻画出循环，音频快照却停在旧版本 —— 直到用户碰巧做一次别的编辑。真机
/// 症状正是它。修复后这一支经 `rearm_render` 把渲染重新排上队（与旁通恢复同一条
/// 通路），快照在下一次 actor 轮里发布。
#[test]
fn a_geometry_only_inventory_change_rearms_the_auto_render() {
    let (model, owner, _identity) = crate::editor::session::tests::fixture();
    let document = model.session();
    let host = crate::host::MockHost::new();
    host.enable_takes(0);
    host.enable_media();
    host.clear_markers();
    // SAFETY: 夹具与 owner 在整个用例期间存活。
    unsafe {
        owner.bind_host_adapter(host.context());
    }
    // 第一轮完整采集：确立"事实已发布"的基线（渲染事实不变是本用例的前提）。
    owner.refresh_host_transport();
    let epoch_before = document.render_epoch.load(Ordering::Acquire);
    let facts_before = document.render_facts.lock_or_recover().clone();
    // rearm 计数的基线：夹具建立过程自身可能 rearm 过，只看**增量**。
    let editor = owner.editor_session().expect("编辑会话必须能够创建");
    let rearm_before = editor.rearm_requests();
    // 前提：此刻没有在途渲染（否则 token_changed 分支会正确地跳过重复调度）。
    assert!(!editor.render_pending(), "夹具不得带着在途渲染进入本用例");

    // 宿主只改变**几何**：把 item 拖长（循环节由此产生）⇒ 清单令牌变、facts 不变。
    // `set_value` 自带一次 change-count 推进（这正是"宿主改了 item"的真实形状）。
    host.set_value("D_LENGTH", 8. / 44100.);

    owner.refresh_ui_inventory();

    assert!(
        document.render_epoch.load(Ordering::Acquire) > epoch_before,
        "纯几何变化仍必须推进 render_epoch（快照版本失配）"
    );
    assert_eq!(
        &*document.render_facts.lock_or_recover(),
        &facts_before,
        "前提：渲染事实未变（本用例测的是 token_changed 分支）"
    );
    // 【修复的核心】纯几何变化必须让编辑会话把渲染重新排上队；否则 epoch 推进之后
    // 没有任何调度者会再跑一次 prepare，快照永远停在旧版本。用累计计数判：渲染可能
    // 在断言之前已被 actor 消化（`render_requested` 被清回 false），计数不会丢。
    assert!(
        editor.rearm_requests() > rearm_before,
        "纯几何变化必须 rearm 自动渲染，否则循环节延长后音频停在旧版本"
    );
    document.close();
}

/// GUI 载荷带的是**文档级**读数，而且它由 `publish_host_audio` 每拍写下。
///
/// 【为什么这条取代了"只带编辑器实例的读数"】读数此前挂在实例上，于是 GUI 读到的
/// 是"编辑器实例**上一次被枚举写进去**的那一份" —— 而枚举在内容没变时早退，
/// 那一份可以是几十分钟前的。现在它只有一个写者、只有一个位置，读的人拿到的必然
/// 是最新的那一份（`age_ms` 让"停摆"本身也可读）。
#[test]
fn the_payload_carries_the_document_reading_and_its_age() {
    let (model, _owners, _ids) = crate::editor::session::tests::workspace_fixture();
    let document = model.session();
    let editor = Arc::new(ExtensionOwner::default());
    let _raw = editor
        .bind_to_document(
            document.clone(),
            ApiGeneration::V2Final,
            ExtensionRoles::all(),
            ExtensionRoles::EDITOR_RENDERER | ExtensionRoles::EDITOR_VIEW,
            None,
        )
        .unwrap();
    assert!(
        editor.is_editor_only(),
        "本夹具的第二个实例必须是编辑器实例"
    );
    *document.host_audio.lock_or_recover() = HostAudioReading {
        status: HostAudioStatus {
            state: HostAudioState::FolderParentWithoutRegions,
            waiting_items: 2,
        },
        facts: HostAudioFacts {
            folder_depth: Some(1),
            ..Default::default()
        },
        at: std::time::Instant::now(),
    };
    let mut payload = serde_json::json!({"ok":true});
    document.decorate_host_audio(&mut payload);
    assert_eq!(
        payload["host_audio"]["state"],
        "folder_parent_without_regions"
    );
    assert_eq!(payload["host_audio"]["waiting_clips"], 2);
    // 【停摆必须可见】刚写下 ⇒ 年龄是 0 量级；字段本身必须存在。
    assert!(
        payload["host_audio"]["age_ms"].as_u64().is_some(),
        "载荷必须带上读数的年龄，否则\"读数停摆\"与\"宿主还没给\"在界面上同形"
    );
    document.close();
}

/// 有 renderer、但没有一个服务于本文档时，仍然要**说话**。
///
/// 【为什么这条取代了"什么都不写"】沉默意味着前端沿用上一次的值 —— 于是一个已经
/// 不再被任何实例服务的文档可以**永久**显示上一次的读数。现在它报 `not_bound`
/// 并给出原因码，界面因此能把"没有可用的编辑器实例"变成一句可行动的话。
#[test]
fn a_document_without_an_editor_instance_still_reports() {
    let (model, _owners, _ids) = crate::editor::session::tests::workspace_fixture();
    let document = model.session();
    let mut payload = serde_json::json!({"ok":true});
    document.decorate_host_audio(&mut payload);
    assert_eq!(
        payload["host_audio"]["state"], "not_bound",
        "没有编辑器实例时必须如实报出，而不是沉默"
    );
    assert_eq!(payload["host_audio"]["reason"], "no-editor-instance");
    assert_eq!(payload["ara_binding"]["reason"], "no-editor-instance");
    document.close();
}

/// **没有可发布的快照时，唯一的编辑实例不得接管渲染（透传宿主原声）。**
///
/// 【这条契约为什么反过来了】此前这里断言"编辑实例必须接管"，理由是"不接管就永远
/// 听不到编辑"。但接管的代价在真机上更大：编辑实例的 `prepare()` 在
/// `!renders_playback()` 时直接返回，快照是空的 —— 接管等于**发布一串零**。
///
/// 现场（REAPER，2026-12-01 01:39:59）：
///
/// ```text
/// [ara] writer 1 takes over rendering: no instance ... holds the playback role (roles=0x6)
/// [ara] snapshot readout: misses=3074 past_end=0 fallback_blocks=3074
/// ```
///
/// 40 秒之后宿主才给第二个实例分配 playback。用户听到的是"插件一装上就没声音"。
///
/// 现在的取舍：**透传宿主原声**优于**发布零**；等 playback 实例出现或某个实例完成
/// 一次 prepare，`report_playback_ownership` 会再跑一次并正确接管。
#[test]
fn a_sole_editor_instance_without_a_snapshot_waits_for_the_host() {
    let model = crate::ara::model::ModelHandle::new();
    let document = model.session();
    let editor = Arc::new(ExtensionOwner::default());
    let _raw = editor
        .bind_to_document(
            document.clone(),
            ApiGeneration::V2Final,
            ExtensionRoles::all(),
            ExtensionRoles::EDITOR_RENDERER | ExtensionRoles::EDITOR_VIEW,
            None,
        )
        .unwrap();
    assert!(
        !editor.has_playback_role(),
        "本用例的实例没有拿到宿主分配的 playback 角色"
    );
    assert!(
        editor.is_editor_only(),
        "没有可发布快照时不得接管渲染：接管只会把宿主原声换成零"
    );
    assert!(
        !editor.renders_playback(),
        "没有 playback 实例也没有快照 ⇒ 等宿主创建播放实例，而不是发布零"
    );
    document.close();
}

/// **有 playback 兄弟时，编辑实例仍然透传。**（REAPER 的正常形态）
///
/// 【为什么要单独钉这一条】接管判据是**文档级**的，它必须精确到"没有任何一个实例
/// 持 playback"，而不是"本实例不是 playback"。判据一旦写宽，REAPER 上开始播放的一瞬间
/// 编辑实例会抢着渲染，宿主已经处理好的音频被清掉。
#[test]
fn an_editor_instance_with_a_playback_sibling_stays_passthrough() {
    let (model, owners, _ids) = crate::editor::session::tests::workspace_fixture();
    let document = model.session();
    assert!(
        owners.iter().any(|owner| owner.has_playback_role()),
        "夹具必须有一个宿主分配的 playback 实例"
    );
    let editor = Arc::new(ExtensionOwner::default());
    let _raw = editor
        .bind_to_document(
            document.clone(),
            ApiGeneration::V2Final,
            ExtensionRoles::all(),
            ExtensionRoles::EDITOR_RENDERER | ExtensionRoles::EDITOR_VIEW,
            None,
        )
        .unwrap();
    assert!(
        !editor.renders_playback(),
        "另有 playback 实例时，编辑实例不得抢渲染"
    );
    assert!(
        editor.is_editor_only(),
        "editor-only 必须透传，否则会清掉宿主已经处理好的音频"
    );
    // 覆盖是**文档级**事实：playback 实例自己也必须报告"由自己渲染"。
    assert!(owners[0].renders_playback());
    document.close();
}

/// **playback 实例退出后，留下的编辑实例保持透传**（而不是发布零）。
///
/// 【为什么不再"接管"】接管的前提是"这个实例有可发布的快照"；没有快照时接管等于
/// 把宿主原声换成零。透传至少让用户继续听到素材，等某个实例完成一次 prepare
/// （或宿主重新分配 playback 角色）之后 `report_playback_ownership` 会再跑一次。
#[test]
fn losing_the_playback_instance_keeps_passthrough_until_a_snapshot_exists() {
    let (model, owners, _ids) = crate::editor::session::tests::workspace_fixture();
    let document = model.session();
    let editor = Arc::new(ExtensionOwner::default());
    let _raw = editor
        .bind_to_document(
            document.clone(),
            ApiGeneration::V2Final,
            ExtensionRoles::all(),
            ExtensionRoles::EDITOR_RENDERER,
            None,
        )
        .unwrap();
    assert!(editor.is_editor_only(), "此时仍有 playback 兄弟");

    // 播放实例全部退出（宿主拆掉它们的组件）。夹具里两个 owner 都带 playback 角色。
    for owner in &owners {
        owner.document_closed();
    }
    assert!(
        editor.is_editor_only(),
        "没有可发布快照时不得接管：透传宿主原声优于发布零"
    );
    assert!(!editor.renders_playback());
    document.close();
}
