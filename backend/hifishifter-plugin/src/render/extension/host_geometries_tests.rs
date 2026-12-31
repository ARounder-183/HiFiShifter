//! 多 region 几何匹配的纯函数回归。

use crate::sync::MutexExt;
use std::sync::Arc;

/// 把某条 region 调成与夹具 item 相容的窗口。
///
/// 夹具的 item 几何是 `D_POSITION=1 / D_LENGTH=4 / D_STARTOFFS=0 / D_PLAYRATE=0.5`。
fn align_with_fixture_item(region: &mut crate::ara::AraPlaybackRegion) {
    region.start_in_playback_time = 1.;
    region.duration_in_playback_time = 4.;
    region.start_in_modification_time = 0.;
    region.duration_in_modification_time = 2.;
}

fn fixture_host() -> &'static crate::host::MockHost {
    let host = crate::host::MockHost::new();
    host.enable_media();
    host.clear_markers();
    host.inventory_enabled.set(true);
    host
}

/// 一组 region 里能对上的那些被绑定，对不上的保持未绑定（不猜、不兜底）。
#[test]
fn only_the_regions_matching_a_host_item_are_bound() {
    let (model, owners, ids) = crate::editor::session::tests::workspace_fixture();
    let document = model.session();
    let owner = &owners[0];
    let first = (&*ids[0] as *const u8) as u64;
    let second = (&*ids[1] as *const u8) as u64;
    // 夹具只有一个 item，先让它与 first 相容；second 留在原位（对不上）。
    {
        let mut regions = document.regions.lock_or_recover();
        align_with_fixture_item(regions.get_mut(&first).unwrap());
    }
    // 把第二条 region 也分配给同一个 owner：这才是"一个实例管一组 region"。
    let raw = owner.binding.lock_or_recover().as_ref().unwrap().as_raw();
    unsafe {
        let ext = &*raw;
        ((*ext.playbackRendererInterface).addPlaybackRegion.unwrap())(
            ext.playbackRendererRef,
            second as *mut _,
        );
    }
    let host = fixture_host();
    unsafe {
        owner.bind_host_adapter(host.context());
    }
    let bound = owner.host_geometries().expect("至少一条 region 必须绑定");
    assert_eq!(bound.len(), 1, "对不上的 region 不得被绑定");
    assert_eq!(bound[0].region_key, first);
    assert!(bound[0].geometry.item_id.starts_with('{'));
    document.close();
}

/// 两条 region 都落在同一个 item 之内 ⇒ **两条都绑定**。
///
/// 【契约变了，而且这次是对的】旧契约是"一个 item 只能被一个 region 认领"，
/// 于是写入方自己去重（`bound.retain(seen.insert(item_id))`）。它假设 region 与
/// item 一一对应 —— 而 REAPER 对一个**循环延伸**的 item 按循环节给出多条 region
/// （每节一条）。去重只留下第一条，其余 region 既没有身份、也没有 PCM 授权：
/// 用户看到"多出来的 Clip 拖不动"，重开工程后那条正确的 Clip 还是静音的。
///
/// 现在一条 item 合法地拥有 N 条 region，它们全部登记进 `region_items`。
/// 唯一性由**绑定判据本身**保证（`unique_geometry_for_region` 的"最小跨 +
/// 歧义即弃"），不再靠事后去重。
#[test]
fn two_regions_inside_one_item_both_bind() {
    let (model, owners, ids) = crate::editor::session::tests::workspace_fixture();
    let document = model.session();
    let owner = &owners[0];
    let first = (&*ids[0] as *const u8) as u64;
    let second = (&*ids[1] as *const u8) as u64;
    {
        let mut regions = document.regions.lock_or_recover();
        align_with_fixture_item(regions.get_mut(&first).unwrap());
        align_with_fixture_item(regions.get_mut(&second).unwrap());
    }
    let raw = owner.binding.lock_or_recover().as_ref().unwrap().as_raw();
    unsafe {
        let ext = &*raw;
        ((*ext.playbackRendererInterface).addPlaybackRegion.unwrap())(
            ext.playbackRendererRef,
            second as *mut _,
        );
    }
    let host = fixture_host();
    unsafe {
        owner.bind_host_adapter(host.context());
    }
    let bound = owner
        .host_geometries()
        .expect("同一个 item 的两条 region 必须都能绑定");
    assert_eq!(bound.len(), 2, "循环 item 合法地拥有多条 region");
    let keys: Vec<u64> = bound.iter().map(|entry| entry.region_key).collect();
    assert!(keys.contains(&first) && keys.contains(&second));
    let items: std::collections::BTreeSet<&str> = bound
        .iter()
        .map(|entry| entry.geometry.item_id.as_str())
        .collect();
    assert_eq!(items.len(), 1, "两条 region 指向的是同一个宿主 item");
    document.close();
}

/// **不变量：几何读数只描述"这一次求解"。**
///
/// 【为什么这条是回归】宿主里"分割 → 撤销"之后，用户会看到一条永不消失的
/// 「宿主分配的区域对不上片段」：那份判定读的是 `binding_report` —— 一份为**日志去重**
/// 服务的指纹。它只在多 region 路径上刷新，而单 region 路径从不刷新；撤销又会让几何
/// 缓存作废、`claimed_items` 归零，于是"旧失败 + 零认领"永久成立。
///
/// 现在读数与条目同源：**没求解过 ⇒ `None`**，调用方因此只能退回"还在等"，
/// 不可能断言"对不上"。
#[test]
fn the_geometry_readout_describes_this_solve_only() {
    use std::sync::atomic::Ordering;

    let (model, owners, ids) = crate::editor::session::tests::workspace_fixture();
    let document = model.session();
    let owner = &owners[0];
    let first = (&*ids[0] as *const u8) as u64;
    let second = (&*ids[1] as *const u8) as u64;
    // 从未求解过：一个结论都不能给（尤其不能给"1 条分配、0 条绑上"）。
    assert_eq!(
        owner.host_geometry_readout(&document),
        None,
        "没有求解过的实例不得报告任何 region 计数"
    );
    {
        let mut regions = document.regions.lock_or_recover();
        align_with_fixture_item(regions.get_mut(&first).unwrap());
    }
    let raw = owner.binding.lock_or_recover().as_ref().unwrap().as_raw();
    unsafe {
        let ext = &*raw;
        ((*ext.playbackRendererInterface).addPlaybackRegion.unwrap())(
            ext.playbackRendererRef,
            second as *mut _,
        );
    }
    let host = fixture_host();
    unsafe {
        owner.bind_host_adapter(host.context());
    }
    owner.refresh_host_geometry();
    assert_eq!(
        owner.host_geometry_readout(&document),
        Some((2, 1)),
        "两条 region 只有一条能按几何唯一匹配：读数必须如实分开这两个数"
    );
    // 缓存过期（撤销 / 新 region / 宿主工程变更）：回到 `None`，而不是"2 条全对不上"。
    document.scope_revision.fetch_add(1, Ordering::AcqRel);
    assert_eq!(
        owner.host_geometry_readout(&document),
        None,
        "缓存过期时必须退回\"没有求解\"，绝不能变成\"全都对不上\""
    );
    document.close();
}

// ── 绑定读数的去重与退避（2026-10-12 刷屏缺陷的回归）───────────────────────────
//
// 【为什么这一组必须存在】用户报障：REAPER 挂后台 35 分钟，`multi-region owner` /
// `no unique host item` 两条日志输出了 16,769 次，把三个 8MB 轮转件全部写满。根因是
// 这两条日志**无条件**输出，而 folder 父轨上"2 个 region 对 1 个候选 item"是结构性
// 不匹配、100ms 内不会自愈。去重与退避各自挡掉这条路径的一半：去重挡日志，退避挡
// 同一节奏上的**完整宿主工程枚举**（35 分钟约 22,000 次）。

/// 造一份"分配了但一条都没绑上"的读数。
fn unbound_report(candidates: usize) -> super::BindingReport {
    super::BindingReport {
        assigned: vec![1, 2],
        bound: Vec::new(),
        unmatched: vec![1, 2],
        dropped: 0,
        candidates,
    }
}

/// **不变量：同一份绑定读数只输出一次。**
///
/// 反向断言（候选数变化必须穿透）同样重要：去重最常见的失败模式是把真实变化一起吞掉，
/// 那样用户改了工程却在日志里看不到任何新读数。
#[test]
fn a_repeated_binding_reading_is_not_reported_twice() {
    let owner = super::ExtensionOwner::default();
    let report = unbound_report(1);
    assert!(owner.binding_report_is_new(&report), "第一次必须输出");
    for _ in 0..20 {
        assert!(
            !owner.binding_report_is_new(&report),
            "同一读数不得重复输出 —— 这正是刷屏的成因"
        );
    }
    let changed = unbound_report(2);
    assert!(
        owner.binding_report_is_new(&changed),
        "候选数变了就是新读数，去重不得吞掉真实变化"
    );
}

/// **不变量：失败 → 恢复 → 同样的失败，第二条必须输出。**
///
/// 【为什么要单独钉】去重状态如果不随"恢复"清空，用户改好工程再改坏就再也看不到读数 ——
/// 那比刷屏更难查（日志里"什么都没发生"）。
#[test]
fn a_recurring_failure_after_recovery_is_reported_again() {
    let owner = super::ExtensionOwner::default();
    let failure = unbound_report(1);
    assert!(owner.binding_report_is_new(&failure));
    let recovered = super::BindingReport {
        assigned: vec![1, 2],
        bound: vec![1, 2],
        unmatched: Vec::new(),
        dropped: 0,
        candidates: 2,
    };
    assert!(
        !owner.binding_report_is_new(&recovered),
        "全部绑上不是需要报告的读数"
    );
    assert!(
        owner.binding_report_is_new(&failure),
        "恢复后再次失败必须重新报告"
    );
}

/// **不变量：重复认领（dropped>0）也算需要报告的读数。**
#[test]
fn a_dropped_claim_is_reported_even_without_unmatched_regions() {
    let owner = super::ExtensionOwner::default();
    let dropped = super::BindingReport {
        assigned: vec![1, 2],
        bound: vec![1],
        unmatched: Vec::new(),
        dropped: 1,
        candidates: 1,
    };
    assert!(owner.binding_report_is_new(&dropped));
    assert!(!owner.binding_report_is_new(&dropped));
}

/// **不变量：结构性失败必须退避且封顶。**
///
/// 【为什么封顶是硬要求】没有上限就等于把 10Hz 换成"永不枚举"：宿主稍后自己修好了
/// 这个不匹配（例如用户把 item 拖到匹配位置但没推进代次），插件必须还能自己发现。
#[test]
fn structural_binding_failures_back_off_and_cap() {
    let owner = super::ExtensionOwner::default();
    assert_eq!(
        owner.enumeration_interval(),
        super::HOST_ENUMERATION_INTERVAL,
        "无失败时保持 100ms"
    );
    let failure: Result<Vec<crate::host::geometry::BoundHostGeometry>, super::GeometryFailure> =
        Err(super::GeometryFailure::Structural(
            super::BINDING_NO_UNIQUE_ITEM,
        ));
    // 第一次失败：记录代次，档位保持 0 ⇒ 下一次重试仍是 100ms（不牺牲首次重试速度）。
    owner.note_geometry_outcome(&failure, Some(7));
    assert_eq!(
        owner.enumeration_interval(),
        super::HOST_ENUMERATION_INTERVAL
    );
    let mut previous = std::time::Duration::ZERO;
    for _ in 0..20 {
        owner.note_geometry_outcome(&failure, Some(7));
        let delay = owner.enumeration_interval();
        assert!(delay >= previous, "退避不得回退");
        assert!(
            delay <= std::time::Duration::from_secs(4),
            "退避必须封顶，否则宿主自己修好了也发现不了"
        );
        previous = delay;
    }
    assert_eq!(
        previous,
        std::time::Duration::from_secs(4),
        "上限必须是 4 秒"
    );
}

/// **不变量：宿主几何代次一变就立刻回到全速。**
///
/// 【为什么这是核心】退避不得牺牲响应速度：用户拖完 item 必须立刻看到新几何。这条是
/// 唯一的保证 —— 去掉它，用户改完工程要等 4 秒。
#[test]
fn a_host_change_resets_the_backoff_immediately() {
    let owner = super::ExtensionOwner::default();
    let failure: Result<Vec<crate::host::geometry::BoundHostGeometry>, super::GeometryFailure> =
        Err(super::GeometryFailure::Structural(
            super::BINDING_NO_UNIQUE_ITEM,
        ));
    for _ in 0..20 {
        owner.note_geometry_outcome(&failure, Some(7));
    }
    assert_eq!(
        owner.enumeration_interval(),
        std::time::Duration::from_secs(4)
    );
    owner.note_geometry_outcome(&failure, Some(8));
    assert_eq!(
        owner.enumeration_interval(),
        super::HOST_ENUMERATION_INTERVAL,
        "工程真变了必须立刻回到 100ms"
    );
}

/// **不变量：状态变化类失败不退避。**
///
/// 授权撤销 / 文档关闭要么很快自愈、要么已经是终态 —— 对它们退避只会拖慢恢复。
#[test]
fn non_structural_failures_do_not_back_off() {
    let owner = super::ExtensionOwner::default();
    for error in [
        "host geometry authorization revoked",
        "host extension unavailable",
        "host project changed during cached geometry refresh",
    ] {
        let failure: Result<Vec<crate::host::geometry::BoundHostGeometry>, super::GeometryFailure> =
            Err(error.into());
        for _ in 0..10 {
            owner.note_geometry_outcome(&failure, Some(1));
        }
        assert_eq!(
            owner.enumeration_interval(),
            super::HOST_ENUMERATION_INTERVAL,
            "{error} 是状态变化，不是结构性问题"
        );
    }
}

/// **不变量：一次成功求解清零全部退避。**
#[test]
fn a_successful_solve_resets_the_backoff() {
    let owner = super::ExtensionOwner::default();
    let failure: Result<Vec<crate::host::geometry::BoundHostGeometry>, super::GeometryFailure> =
        Err(super::GeometryFailure::Structural(
            super::BINDING_NO_UNIQUE_ITEM,
        ));
    for _ in 0..20 {
        owner.note_geometry_outcome(&failure, Some(1));
    }
    assert!(owner.enumeration_interval() > super::HOST_ENUMERATION_INTERVAL);
    owner.note_geometry_outcome(&Ok(Vec::new()), Some(1));
    assert_eq!(
        owner.enumeration_interval(),
        super::HOST_ENUMERATION_INTERVAL
    );
}

/// **不变量：绑定成立之后，再刷新一轮**不发任何宿主调用**（WP-9）。
///
/// 【为什么这条值得钉死】旧实现每一轮都为每条已分配的 region 重跑"枚举整棵轨道树 +
/// 求唯一匹配"。它是 O(item × region) 次宿主调用，跑在宿主线程上，而结论在绝大多数
/// 轮次里一模一样。用户什么都不做时界面按 10 Hz 轮询，于是这条路径成了"空闲也会卡"
/// 的放大器。验证优先之后，稳态下的代价必须是**零次宿主调用** —— 这条断言就是它的
/// 唯一证据（计数来自夹具的调用记录，不是估计）。
#[test]
fn a_verified_binding_costs_no_host_calls() {
    let (model, owners, ids) = crate::editor::session::tests::workspace_fixture();
    let document = model.session();
    let owner = &owners[0];
    let first = (&*ids[0] as *const u8) as u64;
    {
        let mut regions = document.regions.lock_or_recover();
        align_with_fixture_item(regions.get_mut(&first).unwrap());
    }
    let host = fixture_host();
    unsafe {
        owner.bind_host_adapter(host.context());
    }
    // 清单落地：验证只读本地事实，所以清单必须先真的存在。
    owner.refresh_ui_inventory();
    let bound = owner.host_geometries().expect("夹具里的 region 必须绑得上");
    assert_eq!(bound.len(), 1);
    // 绑定边由清单刷新写入；这里照同一条语义把它记下来。
    {
        let mut items = document
            .region_items
            .lock_or_recover_ranked(crate::sync::LockRank::RegionItems);
        let items = Arc::make_mut(&mut *items);
        for entry in &bound {
            items.insert(entry.region_key, entry.geometry.item_id.clone());
        }
    }
    assert!(
        document.inventory_is_complete(),
        "前提：清单完整，验证才有资格下结论"
    );
    assert!(
        !document.ui_tracks_snapshot().is_empty(),
        "前提：清单里真的有条目，否则这条用例证明不了\"零调用\""
    );
    host.reset();
    let verified = owner
        .host_geometries()
        .expect("验证通过之后必须返回同一份绑定");
    assert_eq!(verified.len(), bound.len());
    assert_eq!(
        verified[0].geometry.item_id, bound[0].geometry.item_id,
        "验证不得换绑到别的 item"
    );
    assert!(
        host.calls().is_empty(),
        "验证路径不得发出任何宿主调用，实际调用了 {:?}",
        host.calls()
    );
    document.close();
}

/// **不变量：真正的删除会进入有界等待，而不是无限重解。**
///
/// 【为什么要区分"删除"与"抖动"】两者在验证上同形（清单里没有那条 item）。区别在于
/// 清单**完整**时说"没有"就是删除：第一次失败立刻可以重试（枚举可能刚好比删除慢
/// 一拍），第二次起进入退避，第五次之后停手，直到分配或文档事实变化。
#[test]
fn a_deleted_item_enters_a_bounded_wait() {
    let (model, owners, ids) = crate::editor::session::tests::workspace_fixture();
    let document = model.session();
    let owner = &owners[0];
    let first = (&*ids[0] as *const u8) as u64;
    {
        let mut regions = document.regions.lock_or_recover();
        align_with_fixture_item(regions.get_mut(&first).unwrap());
    }
    let host = fixture_host();
    unsafe {
        owner.bind_host_adapter(host.context());
    }
    owner.refresh_ui_inventory();
    let bound = owner.host_geometries().expect("夹具里的 region 必须绑得上");
    {
        let mut items = document
            .region_items
            .lock_or_recover_ranked(crate::sync::LockRank::RegionItems);
        let items = Arc::make_mut(&mut *items);
        for entry in &bound {
            items.insert(entry.region_key, entry.geometry.item_id.clone());
        }
    }
    // 宿主里那条 item 真的没了（用户删除），清单这一轮是**完整**的空表。
    //
    // 【为什么不靠 `refresh_ui_inventory` 把清单刷空】清单层有一条空表守卫：一整轮
    // 一条 item 都读不出来时它保留上一份清单（那正确的处理 —— 空表更可能是授权抖动
    // 而不是"用户删光了"）。这里要测的是"清单**确实**不再包含那条 item"时绑定怎么走，
    // 所以直接按一次成功的完整枚举会给出的结果去改清单。
    host.inventory_empty.set(true);
    for track in Arc::make_mut(
        &mut *document
            .ui_tracks
            .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
    )
    .values_mut()
    {
        track.items.clear();
    }
    assert!(
        document.inventory_is_complete(),
        "前提：清单完整，\"缺席\"才是删除证据"
    );
    // 第一轮：可以立刻重试，错误仍是"对不上唯一 item"。
    let first_error = owner.host_geometries().expect_err("item 没了就不该再绑上");
    assert_eq!(
        first_error.into_message(),
        super::BINDING_NO_UNIQUE_ITEM,
        "第一次失败不该直接报\"在等宿主\""
    );
    // 第二轮：转入等待。
    let second_error = owner.host_geometries().expect_err("仍未绑上");
    assert_eq!(
        second_error.into_message(),
        super::BINDING_AWAITING_HOST_AUDIO,
        "连续两次失败 ⇒ 明确进入有界等待"
    );
    // 第三轮：退避窗口内根本不该再求解（错误仍是"在等宿主"）。
    let third_error = owner.host_geometries().expect_err("退避期间不该重解");
    assert_eq!(
        third_error.into_message(),
        super::BINDING_AWAITING_HOST_AUDIO
    );
    document.close();
}

/// **不变量：求解用文档已发布的清单，不再逐 owner 枚举（WP-6 / RC-6）。**
///
/// 【这条用例的取证方式】让"现枚举"这一条路**必然失败**（宿主报告零 item），同时让
/// 文档清单里仍然有那条 item。此时求解还能成功，就只可能来自已发布的清单 ——
/// 这正是"53 个实例共享一次枚举"的机制：枚举由文档级收口做一次，绑定只做匹配。
///
/// 认领边（`region_items`）刻意清空：否则验证优先会先命中，这条用例就证明不了
/// 求解路径。
#[test]
fn the_solve_matches_against_the_published_inventory() {
    let (model, owners, ids) = crate::editor::session::tests::workspace_fixture();
    let document = model.session();
    let owner = &owners[0];
    let first = (&*ids[0] as *const u8) as u64;
    {
        let mut regions = document.regions.lock_or_recover();
        align_with_fixture_item(regions.get_mut(&first).unwrap());
    }
    let host = fixture_host();
    unsafe {
        owner.bind_host_adapter(host.context());
    }
    // 清单落地，但**不**留下认领边。
    owner.refresh_ui_inventory();
    Arc::make_mut(
        &mut *document
            .region_items
            .lock_or_recover_ranked(crate::sync::LockRank::RegionItems),
    )
    .clear();
    assert!(
        !document.ui_tracks_snapshot().is_empty(),
        "前提：文档清单里必须真的有条目"
    );
    // 现枚举这一条路现在必然什么都找不到。
    host.inventory_empty.set(true);
    host.reset();
    let bound = owner
        .host_geometries()
        .expect("清单里有那条 item ⇒ 必须能按它匹配出来");
    assert_eq!(bound.len(), 1);
    assert_eq!(bound[0].region_key, first);
    assert!(
        !host.calls().iter().any(|call| call == "GetTrackMediaItem"),
        "求解不得再枚举 item；实际调用了 {:?}",
        host.calls()
    );
    document.close();
}
