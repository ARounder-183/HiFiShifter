//! Capture 输出仲裁与"形态由素材证明"的回归。
//!
//! 【为什么这一组必须有】用户报障的全部现象（播放没输出、时间轴看不到内容、播放光标不动）
//! 都指向同一类失效：**某个环节没准备好，而插件把它表现成了静音**。这里把"什么情况下
//! 该出什么声"钉成一张真值表，让"静音"只剩"确实没有素材"一个含义。

use super::*;
use crate::capture::InputBlock;
use crate::render::extension::timebase::TimebaseKind;
use hifishifter_capture::anchor_proof::{ProbeBlock, TapeSamples};

/// 一个"宿主把本插件当普通插入"的 owner：从未绑定、形态未定、窗口也没开过。
///
/// 这正是报障现场的形态：宿主把 VST3 当普通效果器插入，用户不开插件窗口，直接按播放。
fn insert_owner() -> Arc<ExtensionOwner> {
    let owner = Arc::new(ExtensionOwner::default());
    owner.set_setup_sample_rate(48_000.0);
    owner
}

/// 录一段并 promote 成一个 take。
fn record(owner: &Arc<ExtensionOwner>, frames: usize) {
    owner.capture().start().unwrap();
    let samples: &'static [f32] = Box::leak(vec![0.25_f32; frames].into_boxed_slice());
    for index in 0..2_i64 {
        owner.capture().on_block(InputBlock {
            start: index * frames as i64,
            frames,
            sample_rate: 48_000.0,
            planes: [Some(samples), Some(samples)],
            playing: true,
        });
    }
    owner.capture().stop().unwrap();
}

/// **不变量：渲染那一趟即使开着监听也不直通。**
///
/// 【现场原形】VEGAS 的 Render As 不置 kOffline，于是旧判据 monitor && !offline
/// 在渲染那一趟为真 ⇒ 直通把输入原声写进产物。
#[test]
fn a_render_with_monitor_does_not_pass_through() {
    let mut evidence = super::BlockEvidence::default();
    evidence.playing = false;
    evidence.start_window = false;
    assert!(
        !super::playback::live_monitor_allowed(
            true,
            false,
            super::CapturePassKind::Render,
            Some(evidence)
        ),
        "被判成渲染的那一遍不得直通"
    );
}

/// **不变量：实时监听照旧直通。**
#[test]
fn a_realtime_monitor_still_passes_through() {
    let mut evidence = super::BlockEvidence::default();
    evidence.playing = true;
    assert!(super::playback::live_monitor_allowed(
        true,
        false,
        super::CapturePassKind::Realtime,
        Some(evidence)
    ));
    // 起播窗口里 kPlaying 还没升起，但窗口本身是"这一块会被播出来"的证据。
    let mut rising = super::BlockEvidence::default();
    rising.start_window = true;
    assert!(super::playback::live_monitor_allowed(
        true,
        false,
        super::CapturePassKind::Realtime,
        Some(rising)
    ));
    // 宿主明说离线：绝不直通。
    assert!(!super::playback::live_monitor_allowed(
        true,
        true,
        super::CapturePassKind::Realtime,
        Some(evidence)
    ));
}

/// 在工程 start 帧处录一段并 promote 成一个 take。
///
/// 【为什么要能指定起点】本轮两个现象都只在「片段不在工程 0」时出现：预览里片段在
/// 28.000 s、Render As 的窗口也从 28.000 s 起。只录 0 起点的用例永远走不到那条路。
fn record_at(owner: &Arc<ExtensionOwner>, start: i64, frames: usize) {
    owner.capture().start().unwrap();
    let samples: &'static [f32] = Box::leak(vec![0.25_f32; frames].into_boxed_slice());
    owner.capture().on_block(InputBlock {
        start,
        frames,
        sample_rate: 48_000.0,
        planes: [Some(samples), Some(samples)],
        playing: true,
    });
    owner.capture().stop().unwrap();
}

/// 位置证明用例用的非周期素材（与 anchor_probe_tests 同一生成器）。
struct AnchorTape {
    origin: i64,
    left: Vec<f32>,
}

impl TapeSamples for AnchorTape {
    fn origin(&self) -> i64 {
        self.origin
    }
    fn left(&self) -> &[f32] {
        &self.left
    }
    fn right(&self) -> &[f32] {
        &[]
    }
    fn covered(&self) -> &[std::ops::Range<i64>] {
        &[]
    }
}

fn anchor_noise(frames: usize, seed: u64) -> Vec<f32> {
    let mut state = seed | 1;
    (0..frames)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1_u64 << 24) as f32) - 0.5
        })
        .collect()
}

/// **不变量：宿主读数在片段之外、又没有位置证明 ⇒ 没有锚点（直通），不是片段起点。**
///
/// 【现场原形】VEGAS 把捕获片段放在 28.000 s，projectTimeSamples 却停在 18.62 s。
/// 旧实现据此退回片段起点 —— 那是猜的：同样形状的现场（预览从片段外起播 /
/// Render As 从片段外开始）里，这个猜测把预卷读成片段开头、把整段渲染平移。
/// 现在没有证据就没有锚点；要强制按片段起点换算，得显式选 Clip（现场 A/B 对照）。
#[test]
fn a_playhead_outside_the_clip_is_not_a_guess() {
    const RATE: i64 = 48_000;
    const START: i64 = 28 * RATE;
    let owner = insert_owner();
    record_at(&owner, START, RATE as usize);
    // 宿主读数（893 720 = 18.62 s）在片段窗口外；这一轮也没有样本可做位置证明。
    assert_eq!(
        owner.project_position_for_tape(0, 893_720, 893_720),
        super::NO_POSITION,
        "窗口外 + 没有位置证明 ⇒ 没有锚点（直通）"
    );
    // 现场 A/B 对照：Clip 策略仍然按片段起点换算。
    let forced = owner
        .capture()
        .feed_anchor_probed(
            893_720,
            hifishifter_capture::project_map::AnchorPolicy::Clip,
            None,
            hifishifter_capture::project_map::AnchorPositionDomain::Pinned,
        )
        .anchor
        .expect("Clip 仍给片段起点");
    assert_eq!(forced.project(0), Some(START), "磁带第 0 帧在工程 28.000 s");
    assert_eq!(
        forced.project(RATE / 2),
        Some(START + RATE / 2),
        "逐帧跟随，步长就是 1:1"
    );
}

/// **不变量：预览从播放头起播、没有位置证明 ⇒ 没有锚点；显式 Playhead 才回到旧行为。**
///
/// 【现场原形】VEGAS 预览：片段在 15.000 s，播放头在 33.625 s（1 614 000），预卷从
/// 播放头开始喂 9 040 帧。旧规则把 `hint ∈ 窗口` 当播放头；Render As 把同一个数
/// 留在上一次光标上时，那就是整段偏移的来源。钉住域的 `Auto` 不再接受它。
#[test]
fn a_preview_that_starts_mid_item_has_no_anchor_without_position_evidence() {
    const RATE: i64 = 48_000;
    const START: i64 = 15 * RATE;
    let owner = insert_owner();
    // 片段 15.000 s 起、长 4 s；播放头落在片段中间（17.000 s）。
    record_at(&owner, START, 4 * RATE as usize);
    let playhead = 17 * RATE;
    assert_eq!(
        owner.project_position_for_tape(0, playhead, playhead),
        super::NO_POSITION,
        "没有位置证明的钉住域没有位置证据"
    );
    assert_eq!(
        owner.project_position_for_tape(9_040, playhead, playhead),
        super::NO_POSITION,
        "整段预卷都不得用 hint 建锚"
    );
    // 现场 A/B：强制 Playhead 仍能复现旧行为。
    let forced = owner
        .capture()
        .feed_anchor_probed(
            playhead,
            hifishifter_capture::project_map::AnchorPolicy::Playhead,
            None,
            hifishifter_capture::project_map::AnchorPositionDomain::Pinned,
        )
        .anchor
        .expect("强制 Playhead 必须有锚点");
    assert_eq!(forced.project(0), Some(playhead));
    assert_eq!(forced.project(9_040), Some(playhead + 9_040));
}

/// **不变量：锚点越过片段末尾就没有映射（退回直通），不许接着数。**
///
/// 【为什么要紧】接着数会让读位置落到快照窗口之外，而 `layered` 在那里的行为是
/// "回退宿主原声" —— 读数说 `processed`、听感是原声，这正是最难诊断的一类错位。
/// 用强制 Playhead 保持对锚点几何的覆盖；Auto 的路径由内容确认的用例覆盖。
#[test]
fn an_anchor_never_runs_past_the_item_end() {
    const RATE: i64 = 48_000;
    const START: i64 = 15 * RATE;
    let owner = insert_owner();
    record_at(&owner, START, RATE as usize);
    let playhead = START + RATE / 2;
    let anchor = owner
        .capture()
        .feed_anchor_probed(
            playhead,
            hifishifter_capture::project_map::AnchorPolicy::Playhead,
            None,
            hifishifter_capture::project_map::AnchorPositionDomain::Pinned,
        )
        .anchor
        .expect("强制 Playhead 必须有锚点");
    assert_eq!(anchor.project(RATE / 2 - 1), Some(playhead + RATE / 2 - 1));
    assert_eq!(anchor.project(RATE / 2), None, "片段末尾之后没有映射");
}

/// **不变量：内容确认后的锚点对整条喂入流恒定，中途的宿主读数不参与。**
///
/// 【为什么必须恒定】钉住流里宿主已经把位置钉住，后面的块报的是同一个数；若每块都按
/// 它重算，锚点会随读数抖动而抖动——那正是"每一块都跳一下"的来源。
#[test]
fn the_anchor_is_chosen_once_per_feed() {
    const RATE: i64 = 48_000;
    const START: i64 = 15 * RATE;
    const BLOCK: usize = 960;
    let owner = insert_owner();
    record_at(&owner, START, 4 * RATE as usize);
    let left = anchor_noise(4 * RATE as usize, 23);
    owner.capture().publish_tape_probe(Arc::new(AnchorTape {
        origin: START,
        left: left.clone(),
    }));
    let playhead = 17 * RATE;
    let first = ProbeBlock {
        left: &left[0..BLOCK],
        right: &[],
        frames_before: 0,
    };
    assert_eq!(
        owner.project_position_for_stream_probed(
            ProcessStream::Realtime,
            0,
            playhead,
            playhead,
            Some(first),
        ),
        START,
        "段起点边界证明在首块直接定稿"
    );
    let second = ProbeBlock {
        left: &left[BLOCK..2 * BLOCK],
        right: &[],
        frames_before: BLOCK as i64,
    };
    assert_eq!(
        owner.project_position_for_stream_probed(
            ProcessStream::Realtime,
            BLOCK as i64,
            playhead,
            playhead,
            Some(second),
        ),
        START + BLOCK as i64,
        "确认后按同一锚点逐帧推进"
    );
    // 同一条流的首块 raw 不变；后面的块即使把 hint 改成别的数，也读已定稿的锚。
    assert_eq!(
        owner
            .project_position_for_stream_probed(ProcessStream::Realtime, 0, playhead, START, None,),
        START,
        "同一条流中途改读数不许挪动锚点"
    );
}

/// **不变量：没有映射时读位置是「未知」，不是 0。**
///
/// 【为什么必须显式】0 是一个合法的工程位置。把「不知道」答成 0，输出就会去读快照
/// 的第 0 帧 —— 那正是「前 N 秒是另一段内容」的来源。未知必须是可判定的状态。
#[test]
fn no_mapping_means_passthrough_not_garbage() {
    let owner = insert_owner();
    assert_eq!(
        owner.project_position_for_tape(0, 893_720, 893_720),
        super::NO_POSITION,
        "没有素材就没有映射，读位置必须是未知"
    );
}

/// 一份可发布的最小快照（处理结果的替身）。
fn processed_snapshot() -> crate::render::snapshot::PlaybackSnapshot {
    crate::render::snapshot::PlaybackSnapshot {
        sample_rate: 48_000,
        origin_sample: 0,
        left: vec![0.1, 0.2],
        right: vec![0.1, 0.2],
        covered: Vec::new(),
        _reservation: None,
    }
}

/// **关着窗口、形态从未落定的会话，也必须能合成并发布处理结果。**
///
/// 【为什么这条是"永远是直通"的正面验收】处理结果的唯一生产者此前只在两处出现：
/// `prepare_job` 的 Capture 分流（条件 `mode() == Capture`），以及会话 actor。
/// 而形态由 `note_editor_tick` 落定 —— 它的唯一调用点是 WebView 的 20ms 定时器；
/// 会话则只在 `webview.rs` 的命令分发里惰性创建。**两者都要求窗口开着。**
/// 于是宿主把插件当普通插入、用户录完关掉窗口再播放时，一条处理结果都没合成过，
/// 仲裁落到 `PassThrough`：用户听到的永远是直通。
///
/// 【为什么不跑真神经合成】本用例钉的是"分流与产出链通不通"，不是合成质量。
/// `capture_prepare_job` 走的是与生产同一份 `RenderInput::render`。
#[test]
fn a_closed_window_session_still_reaches_the_processed_output() {
    let owner = insert_owner();
    // 前提：形态确实没落定（没有 `setActive`、没有 `note_editor_tick`）。
    assert_eq!(owner.mode(), InstanceMode::Undetermined);
    record(&owner, 256);
    // `setupProcessing` 装载合成队列；不碰任何 UI 定时器。
    owner.clone().arm_capture_rendering();
    owner
        .capture_prepare_job(std::sync::Arc::new(std::sync::atomic::AtomicBool::new(
            false,
        )))
        .expect("有素材就必须能准备出处理结果");
    assert_eq!(
        owner.capture_output(),
        CaptureOutput::Processed,
        "关着窗口、形态未落定也得出处理结果 —— 否则播放时永远是直通"
    );
}

/// **T3：读游标跳变是纯判据：没有上一块、位置相同、小于一个淡化带都不算跳变。**
///
/// 【为什么单独钉判据】它决定"这一块要不要整块回退宿主原声"。三条边界各自都会被
/// 真实宿主碰到：会话刚开始（没有上一块）、停播光标（位置相同）、以及窗口收口时
/// 只差几帧（小于一个淡化带，被淡化吸收）。
#[test]
fn the_read_position_jump_is_a_pure_judgement() {
    let owner = insert_owner();
    let evidence = BlockEvidence {
        stream: crate::capture::recorder::ProcessStream::Realtime,
        position: 48_000,
        frames: 256,
        playing: true,
        recording: false,
        playing_rising: false,
        recording_rising: false,
        phase: crate::capture::recorder::TransportPhase::Rolling,
        had_previous: true,
        allow_output: true,
        start_window: false,
        repeated_nonzero: false,
        cycle_wrap: false,
        rebase_frames: 0,
        split: BlockSplit::whole(48_000, 256),
        capture_epoch: 1,
        processing: 0,
        transport_active: true,
        transport_paused: false,
        ..Default::default()
    };
    // ① 没有上一块 ⇒ 没有跳变。
    assert_eq!(owner.read_position_jump(Some(evidence)), None);
    // ② 上一块没写出过内容 ⇒ 仍然没有（`tail` 里是零）。
    owner.note_read_position_for_test(0);
    assert_eq!(owner.read_position_jump(Some(evidence)), None);
    // ③ 上一块写出过、位置相同 ⇒ 不是跳变。
    owner.mark_emitted_for_test();
    owner.note_read_position_for_test(48_000);
    assert_eq!(owner.read_position_jump(Some(evidence)), None);
    // ④ 只差几帧（小于一个淡化带）⇒ 被淡化吸收，不是跳变。
    owner.note_read_position_for_test(47_990);
    assert_eq!(owner.read_position_jump(Some(evidence)), None);
    // ⑤ 差 1 秒 ⇒ 跳变，且幅度可读。
    owner.note_read_position_for_test(1);
    assert_eq!(owner.read_position_jump(Some(evidence)), Some(47_999));

    // ⑥ 反向跳变同样算（回退 = 重播已听内容）。
    owner.note_read_position_for_test(96_000);
    assert_eq!(owner.read_position_jump(Some(evidence)), Some(48_000));
}
/// **T-A1-1：连续推进不是跳变。**
///
/// 【为什么这是"起播 0.4~0.7 s 一次咔 + 随机咔"的主回归】旧判据拿本块起点减**上一块
/// 起点**，而连续播放时那个差恒等于**块长**（256、512…）。于是每一块都被判成"读游标
/// 跳变" ⇒ 整块回退宿主原声 ⇒ 上一块是合成结果、这一块是干声，中间只有 64 帧混合。
/// 用户听到的就是那一下咔。
#[test]
fn a_contiguous_block_advance_is_not_a_jump() {
    let owner = insert_owner();
    let evidence = BlockEvidence {
        stream: crate::capture::recorder::ProcessStream::Realtime,
        position: 48_256,
        frames: 256,
        playing: true,
        recording: false,
        playing_rising: false,
        recording_rising: false,
        phase: crate::capture::recorder::TransportPhase::Rolling,
        had_previous: true,
        allow_output: true,
        start_window: false,
        repeated_nonzero: false,
        cycle_wrap: false,
        rebase_frames: 0,
        split: BlockSplit::whole(48_256, 256),
        capture_epoch: 1,
        processing: 0,
        transport_active: true,
        transport_paused: false,
        ..Default::default()
    };
    owner.mark_emitted_for_test();
    owner.note_read_position_for_test(48_000);
    owner.note_read_frames_for_test(256);
    assert_eq!(
        owner.read_position_jump(Some(evidence)),
        None,
        "紧接上一块的推进不是跳变"
    );
    // 但真的错位仍然要判出来：预期续接 48_256，本块却从 96_000 开始。
    let jumped = BlockEvidence {
        position: 96_000,
        rebase_frames: 0,
        split: BlockSplit::whole(96_000, 256),
        capture_epoch: 1,
        processing: 0,
        transport_active: true,
        transport_paused: false,
        ..evidence
    };
    assert_eq!(owner.read_position_jump(Some(jumped)), Some(47_744));
}

/// **T-S1-4: Raw ↔ Processed 用 20 ms 等功率交叉，而不是 1.3 ms 淡入。**
///
/// Why this replaced the old "always fade in" rule: Raw (the captured tape) and
/// Processed (the vocoder output) are two *processings of the same material*. They are
/// highly correlated, so an equal-power crossfade does not stack two audible sources -
/// it is a transition. The old rule forced a 64-frame fade-in instead, which only hides
/// the step and leaves an audible timbre jump. That jump lands exactly 0.4-0.7 s after
/// the transport starts when the render finishes mid-playback.
///
/// A passthrough on either side is a genuinely unrelated signal (the host dry signal),
/// so that case must still fade in rather than crossfade.
#[test]
fn a_rung_change_between_unrelated_signals_fades_in() {
    let code = CaptureOutput::code as fn(CaptureOutput) -> u8;
    let raw = code(CaptureOutput::Raw);
    let processed = code(CaptureOutput::Processed);
    let passthrough = code(CaptureOutput::PassThrough);
    // Two processings of the same take: a wide equal-power crossfade.
    assert_eq!(ExtensionOwner::seam(processed, raw), Seam::WideCrossfade);
    assert_eq!(ExtensionOwner::seam(raw, processed), Seam::WideCrossfade);
    // A passthrough on either side is a different source: fade in.
    assert_eq!(ExtensionOwner::seam(passthrough, processed), Seam::FadeIn);
    assert_eq!(ExtensionOwner::seam(processed, passthrough), Seam::FadeIn);
    // Same content family (a re-render of the same take): plain crossfade.
    assert_eq!(ExtensionOwner::seam(processed, processed), Seam::Crossfade);
    assert_eq!(ExtensionOwner::seam(raw, raw), Seam::Crossfade);
}

/// **Raw ↔ Processed 的交叉淡化必须是 20 ms，其余接缝仍是 1.3 ms。**
///
/// Why pin the width: the whole point of `Seam::WideCrossfade` is that 64 frames is too
/// short for two *correlated but differently timbred* signals. If the width ever falls
/// back to the default, the timbre jump returns and nothing else would notice.
#[test]
fn a_wide_crossfade_is_twenty_milliseconds() {
    let owner = insert_owner();
    let state = &owner.declick[ProcessStream::Realtime.index()];
    owner.arm_seam(state, Seam::WideCrossfade);
    assert_eq!(
        state.fade_len.load(Ordering::Acquire) as usize,
        OUTPUT_WIDE_CROSSFADE_FRAMES
    );
    // 【为什么用 const 断言而不是 assert!】`clippy::assertions_on_constants` 报的是
    // "这个条件编译期就已知" —— 那正是这里想要的：这条不是运行时检查，而是把
    // "宽淡化必须至少 20 ms"钉成**编译期**不变量。常量被改小，构建直接失败。
    const _: () = assert!(
        OUTPUT_WIDE_CROSSFADE_FRAMES >= 15 * 48,
        "20 ms at 48 kHz is the floor for two different timbres"
    );
    owner.arm_seam(state, Seam::Crossfade);
    assert_eq!(
        state.fade_len.load(Ordering::Acquire) as usize,
        OUTPUT_DECLICK_FRAMES
    );
    owner.arm_seam(state, Seam::FadeIn);
    assert_eq!(
        state.fade_len.load(Ordering::Acquire) as usize,
        OUTPUT_DECLICK_FRAMES
    );
}
/// **分流判据必须是"未绑定 + 有素材"，而不是 `mode()`。**
///
/// 【为什么单独钉这一条】上面那条走的是 `arm_capture_rendering` 之后的完整链路；
/// 这里单独钉 `prepare_job` 的分流本身，免得将来有人把判据改回 `mode()` 而只有
/// 集成用例能发现。
#[test]
fn the_prepare_split_does_not_depend_on_the_binding_mode() {
    let owner = insert_owner();
    record(&owner, 256);
    owner.clone().arm_capture_rendering();
    assert_eq!(
        owner.mode(),
        InstanceMode::Undetermined,
        "前提：形态没落定（窗口没开过）"
    );
    let before = owner.prepare_request_count();
    owner.prepare();
    assert!(
        owner.prepare_request_count() > before,
        "有素材就必须排队准备，与形态无关"
    );
}

/// **素材本身就是"这个实例是 Capture"的证明。**
///
/// 【为什么这是回归测试】形态判定此前只由编辑器窗口的 20ms 定时器写入，且要等
/// `setActive` 之后 5 秒。宿主把插件当普通插入时用户很可能**根本没开窗口**，于是
/// `mode()` 永远是 `Undetermined` ⇒ `renders()` 恒假 ⇒ 一条快照都不发布 ⇒
/// 录制正常、界面正常、**播放时全静音**。素材是比时钟更早、更硬的证据。
#[test]
fn material_alone_makes_an_unbound_instance_capture() {
    let owner = insert_owner();
    assert_eq!(
        owner.mode(),
        InstanceMode::Undetermined,
        "从未 setActive、从未绑定：形态确实还没落定"
    );
    assert!(!owner.renders(), "还没有素材时不发布快照（那是诚实的）");
    record(&owner, 256);
    assert!(
        owner.renders(),
        "有素材就必须渲染 —— 否则没开过窗口的会话里播放全静音"
    );
    assert!(
        matches!(
            owner.host_backend(),
            crate::host::adapter::HostBackend::Capture(_)
        ),
        "有素材的未绑定实例必须是 Capture 后端，而不是退成 ARA-only"
    );
}

/// **处理结果缺失时必须置位"该合成一次"。**
///
/// 【为什么这是"合成被饿死"的兜底】合成此前只由用户动作触发。一旦那条调度链出事
/// （票据自锁、actor 停摆），就没有任何东西会把结果补出来，而界面照样显示素材已就绪。
/// 音频线程只置一个原子；actor 心跳据此补排一次渲染（见 `render_wanted`）。
#[test]
fn a_missing_processed_result_asks_the_actor_to_render() {
    let owner = insert_owner();
    record(&owner, 256);
    assert!(
        !owner.take_render_wanted(),
        "前提：还没有任何东西请求过合成"
    );
    owner.sync_raw_tape();
    assert_eq!(
        owner.capture_output(),
        CaptureOutput::Raw,
        "原始磁带可播、但处理结果缺失"
    );
    assert!(
        owner.take_render_wanted(),
        "结果缺失 ⇒ 必须请求一次合成，否则 actor 停摆时永远没人补"
    );
    // 处理结果就绪之后不再请求。
    owner.snapshots[0].publish(processed_snapshot()).unwrap();
    owner.snapshots[1].publish(processed_snapshot()).unwrap();
    owner
        .capture_ready_revision
        .store(owner.capture.revision(), Ordering::Release);
    assert_eq!(owner.capture_output(), CaptureOutput::Processed);
    assert!(
        !owner.take_render_wanted(),
        "结果已就绪时不得再请求合成（否则会无谓地反复重算）"
    );
}

/// **输出仲裁的真值表：有素材之后，任何中间状态都不允许是静音。**
#[test]
fn the_output_arbiter_degrades_instead_of_going_silent() {
    let owner = insert_owner();
    assert_eq!(
        owner.capture_output(),
        CaptureOutput::PassThrough,
        "没有素材时插件必须**透明** —— 静音会让「插上插件这条轨就哑了」"
    );
    record(&owner, 256);
    assert_eq!(
        owner.capture_output(),
        CaptureOutput::PendingSynthesis,
        "素材有了但两份都还没发布：输出仍是宿主原声，但必须**如实报成等待合成** \
         （与「没有素材」共用 `passthrough` 会让「合成从没被调度」完全不可见）"
    );
    assert!(
        owner.take_render_wanted(),
        "发现素材没有对应结果时必须置位「该合成一次」，否则 actor 停摆时永远没人补"
    );
    owner.sync_raw_tape();
    assert_eq!(
        owner.capture_output(),
        CaptureOutput::Raw,
        "处理结果还没合成好时必须能听到**原始磁带**"
    );
    owner.snapshots[0].publish(processed_snapshot()).unwrap();
    owner.snapshots[1].publish(processed_snapshot()).unwrap();
    owner
        .capture_ready_revision
        .store(owner.capture.revision(), Ordering::Release);
    assert_eq!(
        owner.capture_output(),
        CaptureOutput::Processed,
        "处理结果就绪且属于当前 take 时优先听它"
    );
    owner.capture().start().unwrap();
    assert_eq!(
        owner.capture_output(),
        CaptureOutput::Recording,
        "武装之后每一块都只监听输入：armed 路径不再读上一张 take 的 processed\
         （同一次 capture 会话里停止再播时 capture epoch 不变，旧实现据此把上一轮\
         缓存盖在新演奏上）。试听旧 take 只属于未武装的待命"
    );
    // 宿主开始播放 ⇒ 立刻回到直通，否则捕获会把我们自己的输出录进去
    // （in-place 宿主里输入与输出是同一块缓冲）。
    owner.note_block_position(0, 480);
    owner.note_block_position(480, 480);
    owner.capture().observe(&crate::capture::InputBlock {
        start: 480,
        frames: 480,
        sample_rate: 48_000.0,
        planes: [None, None],
        playing: true,
    });
    assert_eq!(
        owner.capture_output(),
        CaptureOutput::Recording,
        "宿主一开始播放就必须直通，而不是播上一次的快照"
    );
    owner.capture().cancel();
    assert_eq!(
        owner.capture_output(),
        CaptureOutput::Processed,
        "取消之后回到处理结果（素材还在）"
    );
}

/// **还没有素材时一律透传**，而不是把整条轨静音。
///
/// 【为什么这条是"没声音"的回归测试】此前只有"形态已落定为 Capture"才透传，于是
/// 窗口没开过、宽限期未过的会话（`Undetermined`）在**任何素材之前**都是静音 ——
/// 用户把插件插到一条有声音的轨道上，得到的是"整条轨哑了"。
/// 真正的契约是"不要覆盖一个正常渲染的 ARA 实例的输出"，而那由 `is_bound()` /
/// `bound_once` 守卫负责（见下一条用例）。
#[test]
fn an_instance_without_material_is_transparent_regardless_of_mode() {
    let owner = insert_owner();
    assert_eq!(
        owner.mode(),
        InstanceMode::Undetermined,
        "窗口没开过、宽限期未过"
    );
    assert_eq!(
        owner.capture_output(),
        CaptureOutput::PassThrough,
        "形态未定也不是把这条轨静音的理由"
    );
    owner.note_binding_window_closed_without_ara();
    assert_eq!(owner.mode(), InstanceMode::Capture);
    assert!(!owner.renders(), "没有素材就没什么可发布的");
    assert_eq!(owner.capture_output(), CaptureOutput::PassThrough);
}

/// **换 take 之后绝不播上一份的原始磁带；但上一版处理结果比宿主原声更接近真相。**
///
/// 【为什么这一条改了】此前新 take 落到 `PassThrough`：两份发布都还没跟上时要求"透传
/// 宿主原声"。但那段空档里用户刚录完，听到的是**与自己素材无关的那一轨** —— 听起来
/// 有声音，于是"编辑没生效"反而更难发现。上一版处理结果是**这份素材的上一版**，
/// 且 `copy_block_layered` 仍按区间取输入总线，区间外不会静音。
///
/// 【为什么原始磁带那一半的判据不变】`raw_tape_ready()` 仍按 take 号比对 —— 换 take
/// 后播上一份原始磁带是"听到了上一次录制的内容"，那是真正必须挡住的。
#[test]
fn a_new_take_invalidates_both_publishers() {
    let owner = insert_owner();
    record(&owner, 256);
    owner.sync_raw_tape();
    owner.snapshots[0].publish(processed_snapshot()).unwrap();
    owner.snapshots[1].publish(processed_snapshot()).unwrap();
    owner
        .capture_ready_revision
        .store(owner.capture.revision(), Ordering::Release);
    assert_eq!(owner.capture_output(), CaptureOutput::Processed);

    // 又录一遍：take 号前进，两份发布都还停留在上一个 take。
    //
    // 【为什么这里**不能**播上一版处理结果】它读的是 `snapshots[index]`，也就是
    // 上一段素材。用它等于用旧录音盖住新演奏，而用户会把它当成"编辑生效了"
    // （I-2：一次播放只有一个内容源）。原始磁带是**这一份 take 的内容**，
    // 只是还没处理 —— 同源、同 take、可解释。
    record(&owner, 256);
    owner.sync_raw_tape();
    assert_eq!(
        owner.capture_output(),
        CaptureOutput::Raw,
        "新 take 的合成还没跑完时，播这一份 take 的原始捕获，而不是上一段素材"
    );
    // 原始磁带也跟不上（预算不足 / 还没发布）⇒ 只能透传宿主原声并如实报"等待合成"。
    owner.raw_tape.clear();
    owner.raw_tape_revision.store(0, Ordering::Release);
    assert_eq!(
        owner.capture_output(),
        CaptureOutput::PendingSynthesis,
        "两份都不是这一份 take 的时候，不得把上一段素材当成结果播出去"
    );
}

/// **从未发布过处理结果时不凭空造一档**：那时只能报"等待合成"。
///
/// 【为什么这条必须单独钉住】"发布器非空"不等于"这一份 take 有结果"。若拿它当判据，
/// 第一次录制之后、第一次合成之前就会凭空出现一个"上一版结果"，而那时根本不存在
/// 任何一版 —— 而且那个"结果"属于**上一段素材**。
#[test]
fn no_published_result_never_invents_a_stale_one() {
    let owner = insert_owner();
    record(&owner, 256);
    owner.sync_raw_tape();
    assert_eq!(owner.capture_output(), CaptureOutput::Raw, "原始磁带先到位");
    // 撤掉原始磁带、且从未发布过处理结果 ⇒ 只能是"等待合成"。
    owner.raw_tape.clear();
    owner.raw_tape_revision.store(0, Ordering::Release);
    assert_eq!(
        owner.capture_output(),
        CaptureOutput::PendingSynthesis,
        "没有发布过任何结果时不得凭空造一档"
    );
}

/// 清空之后原始磁带必须被撤掉（否则仲裁会以为还有素材可播）。
#[test]
fn clearing_the_takes_retracts_the_raw_tape() {
    let owner = insert_owner();
    record(&owner, 256);
    owner.sync_raw_tape();
    let revision = owner.capture.revision();
    assert_eq!(owner.raw_tape_revision.load(Ordering::Acquire), revision);
    assert!(owner.raw_tape.is_ready());

    // 幂等：素材没变就不重复拷贝 PCM。
    owner.sync_raw_tape();
    assert_eq!(owner.raw_tape_revision.load(Ordering::Acquire), revision);

    owner.capture().clear();
    owner.sync_raw_tape();
    assert_eq!(owner.raw_tape_revision.load(Ordering::Acquire), 0);
    assert!(!owner.raw_tape.is_ready(), "没有 take 就不该留下指针");
    assert!(!owner.renders());
    assert_eq!(
        owner.capture_output(),
        CaptureOutput::PassThrough,
        "素材清空之后回到「透明」，而不是继续播一份已经不存在的原始磁带"
    );
}

/// **ARA 实例的仲裁完全不受 Capture 改动影响。**
///
/// 【为什么必须钉住】`capture_stage` 在 `process` 里对所有实例都被调用（包括绑定了
/// ARA 的）。若"没有素材就透传"这条规则也套到 ARA 实例上，ARA 宿主里插件会开始输出
/// **宿主原声**而不是处理结果 —— 那是整条 ARA 通路静默失效。
#[test]
fn a_bound_instance_stays_on_the_ara_path() {
    let (model, owner, _identity) = crate::editor::session::tests::fixture();
    assert!(owner.is_bound(), "夹具的实例是绑定在 ARA 文档上的");
    assert_eq!(
        owner.capture_output(),
        CaptureOutput::Untouched,
        "绑定的实例永远走 ARA 快照通路，哪怕它恰好有一份 Capture 素材"
    );
    model.session().close();
}

/// 录制中的输出选项：默认监听（直通宿主原声），关掉则静音。
#[test]
fn the_recording_monitor_option_is_reachable() {
    let owner = insert_owner();
    assert!(owner.capture().options().monitor, "默认监听");
    owner.capture().set_options(crate::capture::CaptureOptions {
        monitor: false,
        ..owner.capture().options()
    });
    assert!(!owner.capture().options().monitor);
}

/// 按音频线程的真实顺序喂两个块位置，回答"守卫认为宿主在不在推进位置"。
///
/// 【为什么走生产代码而不是自己算】判据长在 `note_block_position` 里；测试自己再算
/// 一遍就只是测了自己。
fn transport_running_after(
    owner: &Arc<ExtensionOwner>,
    previous: (i64, usize),
    current: (i64, usize),
) -> bool {
    owner.note_block_position(previous.0, previous.1);
    owner.note_block_position(current.0, current.1);
    owner.capture_transport_running()
}

/// **起播的第一个块不能被吞掉。**
///
/// 【为什么这是"播放后约 1 秒没声音"的回归测试】停播清输出是对的，但判据此前是
/// "连着两步向前"。它隐含要求宿主把一次起播切成至少两个块 —— 宿主没有这个义务：
/// 块长由宿主决定（实测上限 6 秒）。于是一个 1 秒的起播块只算"一步"，**整块 1 秒
/// 被清成静音**。判据改成"块尾是否越过上一块的块尾"之后，一个块就足以证明时间轴在走。
#[test]
fn the_first_blocks_of_playback_are_not_swallowed() {
    let owner = insert_owner();
    // 第一个块：本流的首次出现 ⇒ 允许出音一次（重复由 last_emitted 抑制）。
    owner.note_block_position(0, 480);
    assert!(
        owner.capture_transport_running(),
        "本流第一块必须能出音一次，而不是保守清空"
    );
    // 停播：同一个块被反复 process ⇒ 块尾不动 ⇒ 不前进 ⇒ 清输出是对的。
    assert!(
        !transport_running_after(&owner, (0, 480), (0, 480)),
        "位置钉住不动就是在停"
    );
    // 起播：块尾前进 ⇒ 立刻出声，不再需要第二个块确认。
    assert!(
        transport_running_after(&owner, (0, 480), (480, 480)),
        "块尾前进就是证据，不得多等一块"
    );
}

/// **一个长块也必须算前进。**
///
/// 【为什么单独钉住】这正是用户报障的现场：宿主把起播压成一个约 1 秒的块。
/// 只看块头时它只算"一步"；块尾把整块的长度算进来，于是立刻成立。
#[test]
fn a_single_long_block_at_playback_start_is_not_swallowed() {
    let owner = insert_owner();
    owner.note_block_position(0, 512); // 停播时的光标块
    owner.note_block_position(0, 48_000); // 起播：宿主一次给 1 秒
    assert!(
        owner.capture_transport_running(),
        "一个长块也必须算前进，否则整秒会被清空"
    );
}

/// **停播时向后 seek，代价至多一块音频**。
///
/// 【为什么不再要求"完全不放声"】预渲染/ASIO Guard 的块在门控看来就是"位置向后
/// 跳"；如果向后一律判停，起播窗口会在"清/不清"之间反复切（用户听到的正是开头
/// 卡顿）。一次 seek 的一声是 DAW 里预期内的瞬态，与第七轮已经接受的向前 seek
/// 代价对称。
#[test]
fn a_backward_seek_costs_at_most_one_block() {
    let owner = insert_owner();
    owner.note_block_position(96_000, 480);
    assert!(
        owner.note_block_position(48_000, 480),
        "块首移动就是推进证据；不能因为方向向后就清掉起播/预渲染块"
    );
    // 之后的连续前进仍然能正常识别。
    assert!(owner.note_block_position(48_480, 480));
}

/// **停播时向前拖一次播放头，代价是至多一块音频。**
///
/// 【为什么接受这个代价】另一个方向的错法是把**整块**（可达数秒）静音。一次 seek
/// 出一声是 DAW 里预期内的行为，而整秒无声不是。判据一旦能分辨"钉住"与"前进"，
/// 就不该再为单次跳变牺牲一个块。
#[test]
fn a_forward_jump_while_stopped_costs_at_most_one_block() {
    let owner = insert_owner();
    // 位置钉在 0 很久（停播），然后用户把光标拖到 10 秒处：块尾前进一次。
    owner.note_block_position(0, 480);
    owner.note_block_position(0, 480);
    owner.note_block_position(480_000, 480);
    assert!(owner.capture_transport_running(), "前进一次即算在走");
    // 下一块钉在新位置 ⇒ 立刻回到静音，不会持续出声。
    assert!(
        !transport_running_after(&owner, (480_000, 480), (480_000, 480)),
        "钉住不动 = 停播"
    );
}

/// 真的停播时**仍然**清输出：位置钉住不动。
///
/// 【为什么这条必须与上一条同时钉住】只放宽不放守会让 REAPER 停播时把同一小段音频
/// 反复送出去 —— 听起来是一个嗡嗡声，比静音更糟。
#[test]
fn a_really_stopped_host_is_not_treated_as_running() {
    let owner = insert_owner();
    assert!(
        !transport_running_after(&owner, (96_000, 480), (96_000, 480)),
        "钉住不动 = 停播"
    );
}

/// **ARA 实例的守卫恒为假**：它的输出语义由 ARA 通路决定。
///
/// 【为什么必须钉住】这个守卫写在 `process` 里所有实例都会经过的地方。若它对绑定实例
/// 返回真，"停播即静音"这条既有契约就在 ARA 宿主里静默失效 —— 那是整条 ARA 通路的
/// 输出行为变化，而不是一次修 bug。
#[test]
fn a_bound_ara_instance_keeps_its_output() {
    let (model, owner, _identity) = crate::editor::session::tests::fixture();
    assert!(owner.is_bound());
    assert!(
        !transport_running_after(&owner, (0, 48_000), (48_000, 48_000)),
        "绑定的实例必须保持『停播即静音』的既有行为"
    );
    model.session().close();
}

/// **停播/预渲染留下的旧高水位不能压住起播块。**
///
/// 【为什么这条是用户报障的回归】旧实现比较“本块块尾是否越过上一块块尾”。
/// 宿主预渲染的块可以落在播放头**之后**；起播后播放头还没追上它时，每一块都被
/// 判成“没前进”，于是开头约 0.7 秒被清成静音/卡顿。新判据只看当前块与上一块：
/// 块首从旧位置移到播放头 ⇒ 立刻是推进。
#[test]
fn a_stale_prefetch_position_does_not_suppress_the_start() {
    let owner = insert_owner();
    owner.note_block_position(480_000, 512); // 预渲染/停播留下的远位置
    assert!(
        owner.note_block_position(48_000, 512),
        "块首回到播放头就是推进；不能等播放头越过旧高水位"
    );
}

/// **乱序/重复块不再让门控在“清/不清”之间抖动。**
#[test]
fn out_of_order_blocks_do_not_toggle_the_gate() {
    let owner = insert_owner();
    owner.note_block_position(48_000, 512);
    for (start, frames) in [(48_512, 512), (48_000, 512), (48_512, 512)] {
        assert!(
            owner.note_block_position(start, frames),
            "块首变化就是推进证据；乱序不能把整块清掉"
        );
    }
}

/// **停播时 `kPlaying == 0` 且块首钉住：仍然判停。**
#[test]
fn a_pinned_block_with_the_same_geometry_is_still_stopped() {
    let owner = insert_owner();
    owner.note_block_position(48_000, 512);
    assert!(
        !owner.note_block_position(48_000, 512),
        "同头同长 = 停播证据（唯一的例外是起播第一块，捕获侧用 lookbehind 补）"
    );
}

/// **武装 + `kPlaying` 滞后的起播：输出立刻按“录制中”直通，而不是旧处理结果。**
#[test]
fn an_armed_lagging_start_does_not_play_the_previous_result() {
    let owner = insert_owner();
    record(&owner, 256);
    owner.sync_raw_tape();
    owner.snapshots[0].publish(processed_snapshot()).unwrap();
    owner.snapshots[1].publish(processed_snapshot()).unwrap();
    owner
        .capture_ready_revision
        .store(owner.capture.revision(), Ordering::Release);
    owner.capture().start().unwrap();
    // 起播：位置前进，但宿主还没置 kPlaying。
    owner.note_block_position(0, 512);
    owner.note_block_position(512, 512);
    owner.capture().observe(&crate::capture::InputBlock {
        start: 512,
        frames: 512,
        sample_rate: 48_000.0,
        planes: [None, None],
        playing: false,
    });
    assert_eq!(
        owner.capture_output(),
        CaptureOutput::Recording,
        "位置流在推进 ⇒ 不能再把上一版处理结果盖在新演奏上"
    );
    owner.capture().cancel();
}

/// **新捕获世代的第一块必须监听输入，不能读上一张 take。**
///
/// 【问题 3 的直接回归】停止 -> 再播的第一块没有 kPlaying 上升沿、位置也可能与
/// 停止前相同；旧实现据此回到 Processed，而那份快照属于上一张 take。
#[test]
fn a_new_capture_epoch_start_block_is_recording_not_the_previous_result() {
    let owner = insert_owner();
    record(&owner, 256);
    owner.sync_raw_tape();
    owner.snapshots[0].publish(processed_snapshot()).unwrap();
    owner.snapshots[1].publish(processed_snapshot()).unwrap();
    owner
        .capture_ready_revision
        .store(owner.capture.revision(), Ordering::Release);
    owner.capture().start().unwrap();
    let evidence = BlockEvidence {
        stream: ProcessStream::Realtime,
        position: 0,
        frames: 512,
        playing: true,
        recording: false,
        playing_rising: false,
        recording_rising: false,
        phase: TransportPhase::Start,
        had_previous: true,
        allow_output: true,
        start_window: false,
        transport_active: true,
        transport_paused: false,
        repeated_nonzero: false,
        cycle_wrap: false,
        rebase_frames: 0,
        split: BlockSplit::whole(0, 512),
        capture_epoch: owner.capture().capture_epoch(),
        processing: 0,
        ..Default::default()
    };
    assert_eq!(
        owner.capture_output_with(Some(evidence)),
        CaptureOutput::Recording,
        "新世代的第一块必须监听输入，不能读上一张 take 的 processed 快照"
    );
    owner.capture().cancel();
}

/// **武装待命只监听输入，不读上一张 take。**
///
/// 【契约变更（第二轮）】armed 路径不再有“读旧 take”的分支：同一次 capture 会话里
/// 停止再播时 capture epoch 不变，旧实现据此合法地返回上一张 take 的 processed 快照，
/// 新一遍的前 250 ms 于是永远在放上一轮缓存。试听旧 take 只属于**未武装**的待命。
#[test]
fn armed_standby_monitors_the_input() {
    let owner = insert_owner();
    record(&owner, 256);
    owner.sync_raw_tape();
    owner.snapshots[0].publish(processed_snapshot()).unwrap();
    owner.snapshots[1].publish(processed_snapshot()).unwrap();
    owner
        .capture_ready_revision
        .store(owner.capture.revision(), Ordering::Release);
    owner.capture().start().unwrap();
    owner.note_block_position(0, 512);
    assert!(!owner.note_block_position(0, 512), "钉住 = 停播");
    owner.capture().observe(&crate::capture::InputBlock {
        start: 0,
        frames: 512,
        sample_rate: 48_000.0,
        planes: [None, None],
        playing: false,
    });
    assert_eq!(
        owner.capture_output(),
        CaptureOutput::Recording,
        "武装待命必须监听输入；上一张 take 只在未武装时试听"
    );
    owner.capture().cancel();
}

/// **未武装的待命仍能试听上一张 take 的处理结果。**
#[test]
fn unarmed_standby_auditions_the_previous_result() {
    let owner = insert_owner();
    record(&owner, 256);
    owner.sync_raw_tape();
    owner.snapshots[0].publish(processed_snapshot()).unwrap();
    owner.snapshots[1].publish(processed_snapshot()).unwrap();
    owner
        .capture_ready_revision
        .store(owner.capture.revision(), Ordering::Release);
    assert!(!owner.capture.is_armed());
    assert_eq!(owner.capture_output(), CaptureOutput::Processed);
}

/// **块级 trace 能区分“kPlaying 滞后但位置在推进”的起播窗口。**
#[test]
fn the_block_trace_records_a_lagging_start() {
    let owner = insert_owner();
    owner.init_block_trace();
    owner.capture().note_project_rate(48_000.0);
    owner.capture().start().unwrap();
    for start in [0_i64, 512] {
        owner.note_block_trace(
            0,
            0,
            ProcessStream::Realtime,
            start,
            start,
            512,
            false,
            TransportPhase::Rolling,
            false,
            false,
            1,
            true,
            true,
            crate::capture::CaptureBlockOutcome::NotPlaying.code(),
            false,
            super::StreamTime::default(),
            48_000.0,
            false,
        );
    }
    let diagnostics = owner.block_diagnostics_json(8);
    assert_eq!(diagnostics["blocks_seen"], 2);
    assert_eq!(diagnostics["blocks_flow_without_playing"], 2);
    let trace = diagnostics["trace"].as_array().expect("trace array");
    assert_eq!(trace.len(), 2);
    assert_eq!(trace[0]["start"], 0);
    assert_eq!(trace[0]["playing"], false);
    assert_eq!(trace[0]["flow"], true);
    assert_eq!(trace[1]["start"], 512);
    assert!(owner.take_trace_wanted(), "可疑窗口必须请求一次落盘");
    assert!(!owner.take_trace_wanted(), "同一次窗口不得重复请求");
    owner.capture().cancel();
}

/// **prefetch 的移动不能替实时流的重复块作“在前进”的证。**
///
/// 【为什么这是“开头小段反复播放”的最小回归】两条流共用 `last_block_start` 时，
/// prefetch 每移动一次，实时流就会被判一次“前进”，门控随即放行同一小段。
#[test]
fn prefetch_movement_does_not_unlock_a_repeated_realtime_block() {
    let owner = insert_owner();
    assert!(
        owner
            .note_stream_position(ProcessStream::Realtime, 48_000, 512)
            .0
    );
    assert!(
        owner
            .note_stream_position(ProcessStream::Prefetch, 480_000, 32_768)
            .0
    );
    let (flow, had) = owner.note_stream_position(ProcessStream::Realtime, 48_000, 512);
    assert!(had);
    assert!(
        !flow,
        "同一个实时块在 prefetch 移动之后仍然是“重复”，不得被解锁"
    );
    assert!(!owner.capture_transport_running());
}

/// **起播窗口内的静音不能被门控清掉。**
///
/// 【为什么这是问题一的输出侧回归】窗口内的前段可能是静音；按
/// `allow_output == false` 清掉它，内容出现时就是一次零→内容的阶跃。
/// `repeated_nonzero` 仍然必须阻止 FL 停播继续出声。
#[test]
fn the_start_window_keeps_the_output_open_across_pinned_silence() {
    let owner = insert_owner();
    let evidence = BlockEvidence {
        stream: ProcessStream::Realtime,
        position: 0,
        frames: 512,
        playing: false,
        recording: false,
        playing_rising: false,
        recording_rising: false,
        phase: TransportPhase::Resting,
        had_previous: true,
        allow_output: false,
        start_window: true,
        repeated_nonzero: false,
        cycle_wrap: false,
        rebase_frames: 0,
        split: BlockSplit::whole(0, 512),
        capture_epoch: 1,
        processing: 0,
        transport_active: true,
        transport_paused: false,
        ..Default::default()
    };
    assert!(
        owner.capture_should_emit(Some(evidence), false),
        "窗口内静音必须放行，否则内容出现时是零→内容的阶跃"
    );
    let repeated = BlockEvidence {
        repeated_nonzero: true,
        ..evidence
    };
    assert!(
        !owner.capture_should_emit(Some(repeated), false),
        "FL 停播的重复非零内容仍然必须被门控"
    );
}

/// **门控清零后的第一块必须淡入，而不是原样输出。**
#[test]
fn a_gate_clear_arms_a_fade_in_on_resume() {
    let owner = insert_owner();
    let frames = 64_usize;
    let mut first = vec![0.5_f32; frames];
    let mut second = vec![0.5_f32; frames];
    let mut planes = [first.as_mut_ptr(), second.as_mut_ptr()];
    let mut bus = crate::audio_abi::AudioBusBuffers {
        num_channels: 2,
        silence_flags: 0,
        channel_buffers: planes.as_mut_ptr(),
    };
    // 先建立"上一块输出的尾巴"。
    unsafe {
        owner.apply_output_declick(
            ProcessStream::Realtime,
            &mut crate::audio_abi::output_bus(&mut bus),
            frames,
        )
    };
    // 门控清零：写尾巴→0，并武装下一次淡入。
    unsafe {
        owner.apply_gate_fade_out(
            ProcessStream::Realtime,
            &mut crate::audio_abi::output_bus(&mut bus),
            frames,
        )
    };
    assert_eq!(first[frames - 1], 0.0);
    // 恢复：整块内容为 0.5，前 64 帧必须从 0 单调升到 0.5。
    for sample in first.iter_mut().chain(second.iter_mut()) {
        *sample = 0.5;
    }
    unsafe {
        owner.apply_output_declick(
            ProcessStream::Realtime,
            &mut crate::audio_abi::output_bus(&mut bus),
            frames,
        )
    };
    assert!(
        first.windows(2).all(|pair| pair[0] <= pair[1]),
        "恢复后的前 64 帧必须单调淡入"
    );
    assert!(
        first[0] < 0.1 && (first[frames - 1] - 0.5).abs() < 1e-6,
        "第一帧接近 0、最后一帧到完整幅度（实测 {:?}）",
        (first[0], first[frames - 1])
    );
}

/// **prefetch/offline 的输出永远不被传输状态门控。**
#[test]
fn prefetch_and_offline_never_look_stopped() {
    let owner = insert_owner();
    for stream in [ProcessStream::Prefetch, ProcessStream::Offline] {
        let evidence = BlockEvidence {
            stream,
            position: 0,
            frames: 512,
            playing: false,
            recording: false,
            playing_rising: false,
            recording_rising: false,
            phase: TransportPhase::Rolling,
            had_previous: true,
            allow_output: false,
            start_window: false,
            repeated_nonzero: false,
            cycle_wrap: false,
            rebase_frames: 0,
            split: BlockSplit::whole(0, 512),
            capture_epoch: 1,
            processing: 0,
            transport_active: true,
            transport_paused: false,
            ..Default::default()
        };
        assert!(
            owner.capture_should_emit(Some(evidence), false),
            "{stream:?} 的输出稍后才被播放，不能因为此刻 kPlaying=0 被清空"
        );
    }
    let realtime = BlockEvidence {
        stream: ProcessStream::Realtime,
        position: 0,
        frames: 512,
        playing: false,
        recording: false,
        playing_rising: false,
        recording_rising: false,
        phase: TransportPhase::Rolling,
        had_previous: true,
        allow_output: false,
        start_window: false,
        repeated_nonzero: false,
        cycle_wrap: false,
        rebase_frames: 0,
        split: BlockSplit::whole(0, 512),
        capture_epoch: 1,
        processing: 0,
        transport_active: true,
        transport_paused: false,
        ..Default::default()
    };
    assert!(!owner.capture_should_emit(Some(realtime), false));
    assert!(owner.capture_should_emit(
        Some(BlockEvidence {
            allow_output: true,
            ..realtime
        }),
        false
    ));
}

/// **面板读数按流取 OR：prefetch 的 0 不能清掉实时流的 1。**
#[test]
fn prefetch_playing_zero_does_not_clear_realtime_playing() {
    let owner = insert_owner();
    let samples: &'static [f32] = Box::leak(vec![0.25_f32; 8].into_boxed_slice());
    let realtime = InputBlock {
        start: 0,
        frames: 8,
        sample_rate: 48_000.0,
        planes: [Some(samples), Some(samples)],
        playing: true,
    };
    owner
        .capture()
        .observe_with_stream(&realtime, ProcessStream::Realtime);
    let prefetch = InputBlock {
        playing: false,
        ..realtime
    };
    owner
        .capture()
        .observe_with_stream(&prefetch, ProcessStream::Prefetch);
    assert!(
        owner.capture().host_playing(),
        "prefetch 的 kPlaying=0 不得覆盖实时流的 kPlaying=1"
    );
    assert!(!owner.capture().capture_stream_playing(), "尚未选举捕获流");
}

/// **位置钉住：第一块之后进入 Resting，块长抖动不能把它重新判成前进。**
#[test]
fn a_pinned_stream_enters_resting_after_the_first_block() {
    let owner = insert_owner();
    assert!(
        owner
            .note_stream_position(ProcessStream::Realtime, 0, 512)
            .0,
        "首块允许一次"
    );
    assert!(
        !owner
            .note_stream_position(ProcessStream::Realtime, 0, 512)
            .0,
        "同一块首的第二次出现是 Resting"
    );
    assert!(
        !owner
            .note_stream_position(ProcessStream::Realtime, 0, 480)
            .0,
        "停播时块长抖动不是位置推进"
    );
}

/// **停播块之后出现一个显著更大的块：只允许一次扩展，然后回到 Resting。**
#[test]
fn a_pinned_start_that_grows_once_is_allowed_then_rests() {
    let owner = insert_owner();
    owner.note_stream_position(ProcessStream::Realtime, 0, 512);
    assert!(
        !owner
            .note_stream_position(ProcessStream::Realtime, 0, 512)
            .0
    );
    assert!(
        owner
            .note_stream_position(ProcessStream::Realtime, 0, 32_768)
            .0,
        "显著更大的块是起播候选，允许一次"
    );
    assert!(
        !owner
            .note_stream_position(ProcessStream::Realtime, 0, 32_768)
            .0,
        "扩展只允许一次，重复块必须 Resting"
    );
}

/// **真正播放：每个块首都在前进，永远不进入 Resting。**
#[test]
fn a_real_playback_never_rests() {
    let owner = insert_owner();
    for index in 0..8_i64 {
        assert!(
            owner
                .note_stream_position(ProcessStream::Realtime, index * 512, 512)
                .0,
            "连续前进的第 {index} 块不能 Resting"
        );
    }
}

/// **工程位置钉住、continuous 前进：有效位置按增量跟随。**
#[test]
fn a_pinned_project_position_follows_continuous_time() {
    use crate::audio_abi::ProcessContext;
    let owner = insert_owner();
    let mut context = ProcessContext {
        state: crate::audio_abi::PROCESS_CONTEXT_CONTINUOUS_VALID,
        sample_rate: 48_000.0,
        project_time_samples: 0,
        continuous_time_samples: 0,
        ..Default::default()
    };
    let first = owner.note_stream_block(ProcessStream::Realtime, &context, 512, false, false);
    assert_eq!(first.position, 0);
    context.continuous_time_samples = 512;
    let second = owner.note_stream_block(ProcessStream::Realtime, &context, 512, false, false);
    assert_eq!(second.position, 512);
    assert_eq!(
        PositionSource::from_code(
            owner.streams[ProcessStream::Realtime.index()]
                .last_source
                .load(Ordering::Acquire)
        ),
        Some(PositionSource::Continuous)
    );
    context.continuous_time_samples = 1_024;
    let third = owner.note_stream_block(ProcessStream::Realtime, &context, 512, false, false);
    assert_eq!(third.position, 1_024);
    assert_eq!(third.phase, TransportPhase::Rolling);
}

/// **宿主报出新位置时，计数器立刻让位（R3）。**
///
/// 【为什么这条取代了"偏移锁存"那条】旧实现把"宿主报的位置比累积时钟落后"锁存成一个
/// 偏移，之后每一块都用它重建位置。锁存一生效就再也不清，于是**整场会话**都走"我们
/// 自己的位置"；而用户回到起点再播 0.7 s 时，那个差恰好落在 1.5 s 容差之内 ⇒ 位置被
/// 强制成"上一遍末尾 + 块长"，整遍内容偏移一个循环长度。
///
/// 现在没有偏移：宿主每报一次位置，锚点就搬到那里（R3），计数器归零。差值只记进
/// `jumps`，交给捕获侧做记账纠正。
#[test]
fn a_host_position_report_re_anchors_the_counter() {
    use crate::audio_abi::ProcessContext;
    let owner = insert_owner();
    let geometry = &owner.streams[ProcessStream::Realtime.index()];
    let mut context = ProcessContext {
        state: crate::audio_abi::PROCESS_CONTEXT_PLAYING,
        sample_rate: 48_000.0,
        project_time_samples: 0,
        ..Default::default()
    };
    // 起播窗口：位置钉住，我们按块长接着数。
    // 【为什么必须喂内容指纹】生产路径对每个非零帧块都会调 `note_activity`；
    // 计数器"凭什么前进"的判据就是它（`flowing()`）。测试不喂就等于告诉插件
    // "内容逐块相同"—— 那正是停播重复投递的形状，计数器理应不动。
    owner.streams[ProcessStream::Realtime.index()].note_activity(0xA001);
    let first = owner.note_stream_block(ProcessStream::Realtime, &context, 512, true, false);
    assert_eq!(first.position, 0);
    owner.streams[ProcessStream::Realtime.index()].note_activity(0xA002);
    let second = owner.note_stream_block(ProcessStream::Realtime, &context, 512, false, false);
    assert_eq!(second.position, 512, "钉住期间按块长前进");
    owner.streams[ProcessStream::Realtime.index()].note_activity(0xA003);
    let third = owner.note_stream_block(ProcessStream::Realtime, &context, 512, false, false);
    assert_eq!(third.position, 1_024);
    // 宿主恢复报告：它说真实位置是 1 500，而我们数到了 1 024。
    context.project_time_samples = 1_500;
    let fourth = owner.note_stream_block(ProcessStream::Realtime, &context, 512, false, false);
    assert_eq!(
        fourth.position, 1_500,
        "宿主报的位置永远赢 —— 不做任何'纠正'"
    );
    assert_eq!(
        geometry.jumps.load(Ordering::Acquire),
        1,
        "差值必须被记成一次 jump（交给捕获侧纠正）"
    );
    assert_eq!(
        geometry.last_jump.load(Ordering::Acquire),
        1_500 - 1_536,
        "jump 是带符号的：正 = 计数器落后于宿主（计数器已经数到 1 536）"
    );
    assert!(
        fourth.resync,
        "宿主纠正了我们数出来的位置 ⇒ 交给捕获侧桥接/裁剪"
    );
    // 之后继续按块长前进：锚点已经是宿主的读数，计数器从它起算。
    // 内容在变化 ⇒ 计数器有权推进（第一块的指纹只建立基线，第二次才有"变化"）。
    owner.streams[ProcessStream::Realtime.index()].note_activity(0xB001);
    owner.streams[ProcessStream::Realtime.index()].note_activity(0xB002);
    let fifth = owner.note_stream_block(ProcessStream::Realtime, &context, 512, false, false);
    assert_eq!(fifth.position, 2_012, "新锚点 + 一块长");
}

/// **用户回到起点再播（0.7 s 循环）必须是新 pass，不是"读数滞后"。**
///
/// 【为什么这是本轮最重要的一条回归】这是用户报障的原话：「反复播放 0.7 s 左右的长度，
/// 播放的内容完全与它应该输出的内容对不上」。0.7 s 小于旧实现的 1.5 s 容差，于是回退
/// 被当成"宿主读数滞后"吞掉，位置被强制成"上一遍末尾 + 块长" —— 整遍偏移一个循环长度。
#[test]
fn a_short_rewind_is_a_new_pass_not_a_drift() {
    use crate::audio_abi::ProcessContext;
    let owner = insert_owner();
    let geometry = &owner.streams[ProcessStream::Realtime.index()];
    let context = |position: i64| ProcessContext {
        state: crate::audio_abi::PROCESS_CONTEXT_PLAYING,
        sample_rate: 48_000.0,
        project_time_samples: position,
        ..Default::default()
    };
    // 第一遍：从 10 000 起播，播 0.7 s（33 块 @ 1024），宿主**每块都报位置**。
    let mut last = 0;
    for index in 0..33_i64 {
        let block = owner.note_stream_block(
            ProcessStream::Realtime,
            &context(10_000 + index * 1_024),
            1_024,
            index == 0,
            false,
        );
        last = block.position;
    }
    assert_eq!(last, 10_000 + 32 * 1_024);
    assert_eq!(
        geometry.clock_rewinds.load(Ordering::Acquire),
        0,
        "第一遍全程前进：不得有任何回退"
    );
    // 用户回到起点，再播一遍：宿主报的位置**退回** 10 000。
    let replay = owner.note_stream_block(
        ProcessStream::Realtime,
        &context(10_000),
        1_024,
        false,
        false,
    );
    assert_eq!(
        replay.position, 10_000,
        "回退必须从宿主报的位置重新开始，不能被当成'宿主读数滞后'而接着上一遍的末尾"
    );
    assert!(replay.new_pass, "回退 = 新 pass");
    assert_eq!(
        geometry.jumps.load(Ordering::Acquire),
        0,
        "pass 边界不是 jump：它是用户动作，不需要记账纠正"
    );
    // 第三遍：再播一次，位置仍从 10 000 起算（不是从上一遍末尾）。
    let third = owner.note_stream_block(
        ProcessStream::Realtime,
        &context(10_000),
        1_024,
        false,
        false,
    );
    assert_eq!(third.position, 10_000, "同一位置重复起播仍然落在同一处");
}

/// **短循环：块首相同但 continuous 前进 ⇒ cycle_wrap，强制 Rolling。**
#[test]
fn a_short_cycle_wrap_is_not_resting() {
    use crate::audio_abi::ProcessContext;
    let owner = insert_owner();
    let mut context = ProcessContext {
        state: crate::audio_abi::PROCESS_CONTEXT_CYCLE_ACTIVE
            | crate::audio_abi::PROCESS_CONTEXT_CYCLE_VALID
            | crate::audio_abi::PROCESS_CONTEXT_PROJECT_TIME_MUSIC_VALID
            | crate::audio_abi::PROCESS_CONTEXT_TEMPO_VALID
            | crate::audio_abi::PROCESS_CONTEXT_CONTINUOUS_VALID,
        sample_rate: 1_000.0,
        project_time_samples: 0,
        continuous_time_samples: 0,
        project_time_music: 0.0,
        cycle_start_music: 0.0,
        cycle_end_music: 1.0,
        tempo: 60.0,
        ..Default::default()
    };
    let first = owner.note_stream_block(ProcessStream::Realtime, &context, 1_000, false, false);
    assert_eq!(first.phase, TransportPhase::Start);
    context.continuous_time_samples = 1_000;
    let second = owner.note_stream_block(ProcessStream::Realtime, &context, 1_000, false, false);
    assert!(second.cycle_wrap, "continuous 前进而块首相同就是回卷");
    assert_eq!(second.phase, TransportPhase::Rolling);
}

/// **循环区域在工程采样域中的 `[start, end)` 必须与音乐时间一致。**
///
/// 【为什么这是循环合成的根】投影按 `(loop_start, loop_end)` 分组；起点或终点
/// 算错一个块，同一圈就会被拆成两个 Clip，或者把相邻的另一圈并进来。
#[test]
fn cycle_region_returns_the_loop_region_in_project_samples() {
    let owner = insert_owner();
    let context = crate::block_context::BlockContext {
        sample_rate: 48_000.0,
        project_time_samples: 96_000,
        cycle_active: true,
        cycle_valid: true,
        tempo: Some(120.0),
        music: Some(4.0),
        cycle_start_music: 0.0,
        cycle_end_music: 8.0,
        ..Default::default()
    };
    // 120 BPM：4 拍 = 2 s = 96 000 帧；8 拍循环 = 4 s = 192 000 帧。
    assert_eq!(
        owner.cycle_region(context, 48_000.0, 96_000),
        Some((0, 192_000))
    );
}

/// **块跨越循环终点：切成两段，后半段回到 cycle start。**
#[test]
fn a_block_crossing_the_cycle_end_is_split() {
    use crate::audio_abi::ProcessContext;
    let owner = insert_owner();
    let context = ProcessContext {
        state: crate::audio_abi::PROCESS_CONTEXT_CYCLE_ACTIVE
            | crate::audio_abi::PROCESS_CONTEXT_CYCLE_VALID
            | crate::audio_abi::PROCESS_CONTEXT_PROJECT_TIME_MUSIC_VALID
            | crate::audio_abi::PROCESS_CONTEXT_TEMPO_VALID,
        sample_rate: 1_000.0,
        project_time_samples: 3_900,
        project_time_music: 3.9,
        cycle_start_music: 0.0,
        cycle_end_music: 4.0,
        tempo: 60.0,
        ..Default::default()
    };
    let split = owner.block_split(&context, 200, 1_000.0, 3_900);
    assert_eq!(split.count, 2);
    assert_eq!(split.parts[0].position, 3_900);
    assert_eq!(split.parts[0].frames, 100);
    assert_eq!(split.parts[1].position, 0);
    assert_eq!(split.parts[1].input_offset, 100);
    assert_eq!(split.parts[1].frames, 100);
}

/// 在会话时间线上写一条用户曲线（Capture 形态下"处理"的全部内容）。
fn seed_capture_curve(owner: &Arc<ExtensionOwner>) -> Arc<crate::editor::session::EditorSession> {
    let session = owner.capture_session().expect("capture session");
    {
        let mut timeline = session
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        timeline.tracks.clear();
        timeline.tracks.push(hifishifter_kernel::state::Track {
            id: "capture-track".into(),
            name: "Capture".into(),
            parent_id: None,
            order: 0,
            muted: false,
            solo: false,
            volume: 1.0,
            compose_enabled: true,
            pitch_analysis_algo: Default::default(),
            color: String::new(),
        });
        let mut params = hifishifter_kernel::state::TrackParamsState::default();
        params.pitch_edit = vec![61.0, 63.0];
        params.pitch_edit_user_modified = true;
        timeline
            .params_by_root_track
            .insert("capture-track".into(), params);
    }
    session
}

/// **非 ARA 的曲线必须进组件 state。**
///
/// 【为什么这是本轮最重要的回归之一】用户报"保存工程后重开，参数全丢"。根因是
/// `encode_state` 在没有 ARA 文档时序列化 `self.edits` —— 一个从未被 Capture
/// 路径写过的默认字段。这条钉住真正的权威（会话时间线）确实被存了进去。
#[test]
fn capture_curves_are_saved_with_the_component_state() {
    let owner = insert_owner();
    record(&owner, 256);
    let session = seed_capture_curve(&owner);

    let bytes = owner.encode_state().expect("save succeeds");
    let state = crate::component_state::ComponentState::decode(&bytes).unwrap();
    let edits = crate::editor::capture_edits::CaptureEdits::decode(
        state
            .capture_edits
            .as_deref()
            .expect("Capture 编辑必须随组件 state 保存"),
    )
    .unwrap();
    assert_eq!(
        edits.params_by_root_track["capture-track"].pitch_edit,
        vec![61.0, 63.0]
    );
    assert!(edits.params_by_root_track["capture-track"].pitch_edit_user_modified);
    session.close();
}

/// **恢复时没有会话也不能丢**：字节块先暂存在 owner 上，创建会话时补投。
///
/// 【为什么必须有这一条】`setState` 到达时用户往往从没开过编辑器窗口 —— 那一刻没有
/// 会话可投递。若那条路直接返回，恢复就静默丢失（与修复前的症状完全一样）。
#[test]
fn a_saved_capture_curve_reaches_the_session_created_after_restore() {
    let source = insert_owner();
    record(&source, 256);
    let session = seed_capture_curve(&source);
    let bytes = source.encode_state().expect("save succeeds");
    session.close();

    let target = insert_owner();
    assert!(
        target.capture_session_if_initialized().is_none(),
        "前提：目标实例还没有会话"
    );
    target.restore_state(&bytes).expect("restore succeeds");
    let restored = target
        .capture_session()
        .expect("session is created on demand");
    assert_eq!(
        restored.staged_capture_edit_roots(),
        vec!["capture-track".to_string()],
        "恢复的曲线必须在会话创建时补投"
    );
    restored.close();
}

/// **没开过窗口时保存不能失败。**
///
/// 【为什么必须钉住】`encode_state` 会把 `Err` 变成 `K_RESULT_FALSE`，宿主据此提示
/// "插件存档失败"。用户没开窗口只是"没有曲线"，不是错误。
#[test]
fn saving_without_an_open_editor_succeeds_and_has_no_capture_edits() {
    let owner = insert_owner();
    record(&owner, 256);
    let bytes = owner
        .encode_state()
        .expect("save succeeds without a session");
    let state = crate::component_state::ComponentState::decode(&bytes).unwrap();
    assert!(
        state.capture_edits.is_none(),
        "没有会话 ⇒ 没有用户曲线可存，但清单仍然要在"
    );
    assert!(state.capture.is_some(), "take 清单必须仍然随存档走");
}

/// 一个"位置钉住、音频在流动"的宿主上下文（VEGAS 起播窗口的形状）。
fn pinned_context(position: i64) -> crate::audio_abi::ProcessContext {
    crate::audio_abi::ProcessContext {
        state: crate::audio_abi::PROCESS_CONTEXT_PLAYING,
        sample_rate: 48_000.0,
        project_time_samples: position,
        ..Default::default()
    }
}

/// **位置钉住但音频在流动 ⇒ 位置由本插件按块长推进。**
///
/// 【为什么这是问题一/二的回归】VEGAS 起播窗口里 `projectTimeSamples` 不动，而输入
/// 已经在按块长流动。判据若只看位置，这些块会被判成 `Resting`：捕获拒绝写入、输出
/// 被清空。这条钉住"内容变化 ⇒ 位置前进"。
#[test]
fn a_pinned_start_with_live_audio_advances_the_position() {
    let owner = insert_owner();
    let stream = ProcessStream::Realtime;
    let context = pinned_context(1_000);
    let mut seen = Vec::new();
    for index in 0..5_u64 {
        // 每块内容不同 ⇒ 音频在流动。
        owner.streams[stream.index()].note_activity(0x1000 + index);
        let block = owner.note_stream_block(stream, &context, 256, index == 0, false);
        seen.push((block.position, block.phase));
    }
    assert_eq!(seen[0].0, 1_000, "首块落在宿主报的位置上");
    assert_eq!(seen[1].0, 1_256, "第二块必须前进一个块长");
    assert_eq!(seen[2].0, 1_512);
    assert_eq!(seen[3].0, 1_768);
    assert_eq!(seen[4].0, 2_024);
    assert_eq!(
        PositionSource::from_code(
            owner.streams[stream.index()]
                .last_source
                .load(Ordering::Acquire)
        ),
        Some(PositionSource::Project),
        "计数器推进时标签仍是 Project：宿主给的那个起点确实是 Project"
    );
    for (position, phase) in &seen[1..] {
        assert_eq!(
            *phase,
            TransportPhase::Rolling,
            "位置 {position} 必须被当成在走，否则捕获与输出都会被拒绝"
        );
    }
    assert_eq!(
        owner.streams[stream.index()]
            .counted_blocks
            .load(Ordering::Acquire),
        4,
        "起播那一块的位置来自宿主（R1），之后 4 块由计数器推进"
    );
}

/// **停播时同一份内容反复到达仍然判 `Resting`。**
///
/// 【为什么这条必须同时存在】放宽"位置不动 ⇒ 停播"的方向正好是"停播时不得出声"。
/// 若只按"有信号"判流动，FL Studio 停播时会把同一段非零内容判成播放，用户又会听到
/// 反复播放的一小段。判据必须是"内容**在变**"。
#[test]
fn a_pinned_silent_repeat_stays_resting() {
    let owner = insert_owner();
    let stream = ProcessStream::Realtime;
    let context = pinned_context(1_000);
    for index in 0..20_u64 {
        // 同一份内容、**没有**播放上升沿 ⇒ 这是停播重复，不是起播窗口。
        owner.streams[stream.index()].note_activity(0x2000);
        let block = owner.note_stream_block(stream, &context, 256, false, false);
        if index > 0 {
            assert_eq!(
                block.phase,
                TransportPhase::Resting,
                "第 {index} 块的同一份内容不得被判成在走"
            );
            assert_eq!(block.position, 1_000, "位置必须保持钉住");
        }
    }
    assert_eq!(
        owner.streams[stream.index()]
            .counted_blocks
            .load(Ordering::Acquire),
        0,
        "停播重复投递一块都不许推进"
    );
}

/// **停播时的静音首块不得伪造起播窗口（REAPER CLAP 现场）。**
///
/// 【为什么钉这条】`capture_start` 会重置流几何，`had` 归零；REAPER 停播时仍持续
/// process 固定光标处的静音块。旧实现把「首块 + kPlaying=0」无条件当成 VEGAS 起播
/// 容差，打开 1 秒有界窗口 ⇒ 静音被逐块记成 take，界面上「没播放却在计时、到 1s
/// 自动停」。判据现在要求本块真的有信号：纯静音块没有任何证据能证明宿主在起播。
#[test]
fn a_silent_stopped_first_block_never_opens_the_start_window() {
    let owner = insert_owner();
    let stream = ProcessStream::Realtime;
    let raw = 381_648_i64;
    // 首块：宿主没播、输入全静音。
    owner.streams[stream.index()].note_block_silence(true);
    let first = owner.note_stream_geometry(
        stream,
        raw,
        512,
        48_000.0,
        StreamTime::default(),
        false,
        false,
        false,
    );
    assert!(!first.transport_active, "停播静音首块无权推进位置/写捕获");
    assert!(!first.start_window, "停播静音首块不得打开起点窗口");
    // 宿主持续送同样的停播静音块（远超旧实现那 1 秒窗口）：一个都不许被记账。
    for _ in 0..100 {
        owner.streams[stream.index()].note_block_silence(true);
        let block = owner.note_stream_geometry(
            stream,
            raw,
            512,
            48_000.0,
            StreamTime::default(),
            false,
            false,
            false,
        );
        assert!(!block.transport_active);
    }
    assert_eq!(
        owner.streams[stream.index()]
            .counted_blocks
            .load(Ordering::Acquire),
        0,
        "宿主没播放 ⇒ 一帧都不许计入捕获"
    );
    // 一旦宿主真的起播（kPlaying 升起 + 有信号），同一个 owner 必须立刻放行。
    owner.streams[stream.index()].note_block_silence(false);
    let live = owner.note_stream_geometry(
        stream,
        raw,
        512,
        48_000.0,
        StreamTime::default(),
        true,
        false,
        true,
    );
    assert!(live.transport_active, "真实起播必须立刻有权推进");
}

/// **起播窗口里的静音/持续音也必须按块长推进。**
///
/// 【为什么这是问题一的回归】VEGAS 在钉住窗口里可能先送 0.4 s 静音，再送内容。
/// 只按"内容变化"判流动会把这 0.4 s 当成停播；resync 时整段缺失，时间线在 0.66 s
/// 处被切成两个 clip。上升沿给出的一次性窗口必须覆盖它。
#[test]
fn a_pinned_silent_start_advances_the_position() {
    let owner = insert_owner();
    let stream = ProcessStream::Realtime;
    let context = pinned_context(1_000);
    let mut seen = Vec::new();
    for index in 0..40_u64 {
        // 同一份内容、且是全零：没有"内容变化"证据，但上升沿锁存必须推进。
        owner.streams[stream.index()].note_activity(0x6000);
        owner.streams[stream.index()].note_block_silence(true);
        let block = owner.note_stream_block(stream, &context, 256, index == 0, false);
        seen.push(block.position);
    }
    assert_eq!(seen[0], 1_000, "首块落在宿主报的位置上");
    assert_eq!(
        seen[39],
        1_000 + 39 * 256,
        "上升沿之后 1 秒内的静音块必须按块长推进"
    );
    assert!(
        owner.streams[stream.index()]
            .counted_blocks
            .load(Ordering::Acquire)
            > 0,
        "必须记录计数器推进的块数"
    );
    assert_eq!(
        PositionSource::from_code(
            owner.streams[stream.index()]
                .last_source
                .load(Ordering::Acquire)
        ),
        Some(PositionSource::Project),
        "计数器推进时标签仍是 Project（位置由谁给与来自哪条时钟是两件事）"
    );
}

/// **起播窗口里"前段静音 + 后段内容"整段都要按块长推进。**
///
/// 【为什么这是问题一 1a 的回归】VEGAS 的窗口约 0.66 s：前 0.4 s 静音、后 0.26 s 内容。
/// 旧的逐块锁存只保护静音块；内容一变化，`was_stationary` 清零与
/// `CARRIED_STALL_BLOCKS` 撤销立刻重新生效，把已记账的 0.4 s 抹掉 ——
/// 用户听到的就是"0.4 s 处咔"与"0.66 s 断成两个 clip"。区间锁存必须让两段连起来。
#[test]
fn a_window_spanning_silence_and_live_audio_advances_the_whole_window() {
    let owner = insert_owner();
    let stream = ProcessStream::Realtime;
    let context = pinned_context(1_000);
    let mut seen = Vec::new();
    // 20 块静音（0.4 s @ 256/48k 约 20 块）+ 20 块内容 = 40 块 / 10240 帧 ≈ 0.21 s。
    // 小于 1 s 窗口，所以 40 块全在窗口内；这条钉的是"静音段与内容段连起来"。
    for index in 0..40_u64 {
        if index < 20 {
            // 前 20 块静音：内容指纹相同、且标记为静音。
            owner.streams[stream.index()].note_activity(0x7000);
            owner.streams[stream.index()].note_block_silence(true);
        } else {
            // 后 20 块内容在变。
            owner.streams[stream.index()].note_activity(0x7000 + index);
            owner.streams[stream.index()].note_block_silence(false);
        }
        let block = owner.note_stream_block(stream, &context, 256, index == 0, false);
        seen.push(block.position);
    }
    for (index, position) in seen.iter().enumerate() {
        assert_eq!(
            *position,
            1_000 + index as i64 * 256,
            "第 {index} 块必须落在记账位置上（窗口是区间，不因内容从静音转为有声而中断）"
        );
    }
    let geometry = &owner.streams[stream.index()];
    assert_eq!(
        geometry.pass.load(Ordering::Acquire),
        1,
        "一次起播只开一个 pass"
    );
    assert!(
        geometry.counted_run.load(Ordering::Acquire) <= (48_000.0 * PRE_ROLL_CAP_SEC) as u64,
        "40 块还在 1 s 窗口内：窗口仍然开着"
    );
    assert_eq!(
        geometry.counted_frames.load(Ordering::Acquire),
        39 * 256,
        "窗口内由计数器推进的帧数必须覆盖整个窗口（首块由宿主给位置）"
    );
    assert_eq!(
        geometry.counted_blocks.load(Ordering::Acquire),
        39,
        "首块的位置来自宿主，其余 39 块按块长记账：静音段与内容段都不能被抹掉"
    );
}

/// **T12：第一块是静音时，它的帧数也必须计入前导静音。**
///
/// 【为什么这是问题一的回归】VEGAS 的窗口从**第一块**开始就钉住位置。旧判据
/// `had && raw_start == last_raw` 在第一块上恒假（`had == false`），于是第一块的
/// 静音一次都没被累积 —— 窗口前段的静音要么全丢、要么要多两块才立起来，
/// 表现为"0.4 s 附近浮动"的一次源切换。
#[test]
fn the_first_silent_block_accumulates_the_lead_in() {
    let owner = insert_owner();
    let stream = ProcessStream::Realtime;
    let context = pinned_context(1_000);
    owner.streams[stream.index()].note_activity(0x9000);
    owner.streams[stream.index()].note_block_silence(true);
    let first = owner.note_stream_block(stream, &context, 256, true, false);
    assert_eq!(first.preceding_silent_frames, 0, "本块之前没有任何静音");

    // 第二块仍静音：它读到的 `preceding_silent_frames` 必须包含第一块的 256 帧。
    owner.streams[stream.index()].note_activity(0x9000);
    owner.streams[stream.index()].note_block_silence(true);
    let second = owner.note_stream_block(stream, &context, 256, false, false);
    assert_eq!(
        second.preceding_silent_frames, 256,
        "第一块（had == false）的静音必须被累积"
    );
}

/// **T12：没有输入平面（宿主标了 silence_flags）与全零平面在沉默判据上是同一件事。**
///
/// 【为什么必须钉住】`note_block_silence` 旧入参要求 `block.has_audio()`，于是
/// "宿主标了静音"被当成"没有证据" —— 整段起播窗口的静音一次都记不下来。
#[test]
fn a_block_without_audio_planes_counts_as_silent() {
    let block = crate::capture::recorder::InputBlock {
        start: 0,
        frames: 8,
        sample_rate: 48_000.0,
        planes: [None, None],
        playing: true,
    };
    assert!(block_is_silent(&block), "空平面必须被判成静音");
    let zeros: &'static [f32] = Box::leak(vec![0.0_f32; 8].into_boxed_slice());
    let block = crate::capture::recorder::InputBlock {
        start: 0,
        frames: 8,
        sample_rate: 48_000.0,
        planes: [Some(zeros), Some(zeros)],
        playing: true,
    };
    assert!(block_is_silent(&block), "全零平面同样判成静音");
}

/// **窗口一旦见到"逐块完全相同的非零内容"就立刻作废。**
///
/// 【为什么这条与上一条并存】FL Studio 停播时 `kPlaying` 仍为 1、内容逐块相同。
/// 若窗口不看内容就把同一段重复判成播放，停播光标会继续出声。这也是唯一能与
/// VEGAS 起播窗口区分的证据：VEGAS 送的是静音，FL 送的是同一份非零内容。
#[test]
fn a_repeated_nonzero_block_closes_the_window_immediately() {
    let owner = insert_owner();
    let stream = ProcessStream::Realtime;
    let context = pinned_context(1_000);
    let mut positions = Vec::new();
    for index in 0..20_u64 {
        // 同一份非零内容：`unchanged_run` 会累加，`last_block_silent` 为 false。
        owner.streams[stream.index()].note_activity(0x8000);
        owner.streams[stream.index()].note_block_silence(false);
        let block = owner.note_stream_block(stream, &context, 256, index == 0, false);
        positions.push(block.position);
    }
    assert_eq!(positions[0], 1_000, "首块落在宿主报的位置上");
    for (index, position) in positions.iter().enumerate().skip(1) {
        assert_eq!(
            *position, 1_000,
            "第 {index} 块的位置必须保持钉住：重复内容当场收口窗口"
        );
    }
    let geometry = &owner.streams[stream.index()];
    assert_eq!(
        geometry.counted_run.load(Ordering::Acquire),
        0,
        "窗口必须因重复内容而当场作废（计数器一帧都没记过）"
    );
    assert_eq!(
        geometry.counted_blocks.load(Ordering::Acquire),
        0,
        "起播那一块的位置来自宿主，重复内容一块都不许推进 —— 计数器一次都不该动"
    );
}

/// **从停播转入播放时，停播期间累积的帧数必须清零。**
///
/// 【为什么必须有这一条】宿主可以一直报 `kPlaying` 却钉住位置（停播）。那些重复块
/// 会累积"已送来的帧数"。若不清零，用户一按播放，第一块就会落到停播时长的后面 ——
/// 音频与工程位置整体错位。
#[test]
fn a_stationary_stretch_does_not_offset_the_real_start() {
    let owner = insert_owner();
    let stream = ProcessStream::Realtime;
    let context = pinned_context(1_000);
    // 先停 40 块（同一份内容）—— 这一段**没有**播放上升沿，它只是停播重复。
    for _ in 0..40_u64 {
        owner.streams[stream.index()].note_activity(0x3000);
        owner.note_stream_block(stream, &context, 256, false, false);
    }
    let mut seen = Vec::new();
    for index in 0..3_u64 {
        owner.streams[stream.index()].note_activity(0x4000 + index);
        // 真正的起播上升沿在第一块流动块上。
        let block = owner.note_stream_block(stream, &context, 256, index == 0, false);
        seen.push(block.position);
    }
    assert_eq!(
        seen,
        vec![1_000, 1_256, 1_512],
        "真实起播必须从宿主报的位置开始，不能被停播期间的重复块推后"
    );
}

/// **输出源切换必须去咔：第一块原样，第二块不得阶跃。**
///
/// 【为什么这是问题一 1c 的回归】咔声位置不固定的三个来源之一是"上一轮播放收在
/// `Raw`、这一轮首块是 `Processed`"。那种场合 `primed` 逻辑会整段跳过去咔，
/// 用户听到一次硬切。这条钉住"种类变化就淡化"。
#[test]
fn a_source_kind_change_on_the_first_block_still_fades() {
    let owner = insert_owner();
    // 【为什么先录一段】首块淡入只作用于 **Capture 播放通路**（未绑定 + 有素材）：
    // 那才是"我们自己算出来的内容从任意相位开始"的形状。没有素材时本流是"未录制、
    // 不动输出"，不该被淡化。
    record(&owner, 256);
    owner.sync_raw_tape();
    let stream = ProcessStream::Realtime;
    // 【T-S1-4：块长必须覆盖整条淡化带】Raw → Processed 是**同一段素材的两种处理**，
    // 走 20 ms 等功率交叉。用 64 帧的块去验一条 960 帧的淡化，"最后一帧到达新值"
    // 这条断言必然不成立 —— 那不是回归，是断言写错了对象。这里用与淡化带同宽的块，
    // 让"从旧值走到新值"在一屏之内可见。
    let frames = super::OUTPUT_WIDE_CROSSFADE_FRAMES;
    // 缓冲必须活到 `apply_output_declick` 返回之后：clang 里的临时 Vec 会在闭包
    // 返回时被释放，指针立刻变野指针（实测 STATUS_STACK_BUFFER_OVERRUN）。
    let mut first_left = vec![0.5_f32; frames];
    let mut first_right = vec![0.5_f32; frames];
    let mut first_planes = [first_left.as_mut_ptr(), first_right.as_mut_ptr()];
    let mut first = crate::audio_abi::AudioBusBuffers {
        num_channels: 2,
        silence_flags: 0,
        channel_buffers: first_planes.as_mut_ptr(),
    };

    // 第一块：真首块（种类 4 = Raw，**我们自己算出来的内容**）。
    //
    // 【契约变了】旧实现"真首块一律原样输出"，理由只对**透传**成立（透传的样本就是
    // 宿主正在播的东西，它自己已经连续）。当第一块是我们算出来的内容时，它从哪一
    // 相位开始是任意的 —— 从零直接跳到块内波形就是一次标准的起播咔。现在它按
    // `OUTPUT_FIRST_BLOCK_FADE_FRAMES`（5 ms）淡入，之后保持满幅。
    owner.output_token[stream.index()].store(4, std::sync::atomic::Ordering::Release);
    unsafe {
        owner.apply_output_declick(
            stream,
            &mut crate::audio_abi::output_bus(&mut first),
            frames,
        )
    };
    assert!(
        first_left[0] < 0.05,
        "首块必须从零附近起（实测 {}）",
        first_left[0]
    );
    let fade = super::OUTPUT_FIRST_BLOCK_FADE_FRAMES;
    assert!(
        (first_left[fade - 1] - 0.5).abs() < 1e-3,
        "首块淡入必须在 {} 帧内到满幅（实测 {}）",
        fade,
        first_left[fade - 1]
    );
    assert_eq!(
        &first_left[fade..],
        &vec![0.5_f32; frames - fade][..],
        "淡入之后必须保持满幅"
    );

    // 第二块：换到 Processed（种类 2），内容也完全不同。
    let mut second_left = vec![1.0_f32; frames];
    let mut second_right = vec![1.0_f32; frames];
    let mut second_planes = [second_left.as_mut_ptr(), second_right.as_mut_ptr()];
    let mut second = crate::audio_abi::AudioBusBuffers {
        num_channels: 2,
        silence_flags: 0,
        channel_buffers: second_planes.as_mut_ptr(),
    };
    owner.output_token[stream.index()].store(2, std::sync::atomic::Ordering::Release);
    unsafe {
        owner.apply_output_declick(
            stream,
            &mut crate::audio_abi::output_bus(&mut second),
            frames,
        )
    };
    // 开头必须还在旧值附近（从 0.5 走向 1.0），不能第一帧就是 1.0。
    assert!(
        second_left[0] < 0.9,
        "源切换的第一帧必须留在旧值附近（实测 {}）",
        second_left[0]
    );
    assert!(
        second_left[frames - 1] > 0.9,
        "淡化的最后一帧必须到达新值（实测 {}）",
        second_left[frames - 1]
    );
    // 等功率：中点两侧各 0.707。旧值 0.5、新值 1.0 ⇒ 中点应为
    // `0.5·cos + 1.0·sin` ≈ 1.06 —— **高于**线性混合的 0.75，这正是"没有能量凹陷"。
    let middle = second_left[frames / 2];
    let expected = 0.5 * std::f32::consts::FRAC_1_SQRT_2 + 1.0 * std::f32::consts::FRAC_1_SQRT_2;
    assert!(
        (middle - expected).abs() < 0.02,
        "中点必须落在等功率交叠区（期望 ≈ {expected:.3}，实测 {middle}）"
    );
    assert!(
        middle > 0.85,
        "等功率的中点必须显著高于线性混合的 0.75（实测 {middle}）"
    );
}

/// **本流从未去过咔、但上一轮停在另一种源上时，首块也要淡化。**
///
/// 【为什么单独一条】`primed_kind` 的语义是"本流已知的最后种类"。上一轮播放收在
/// `Raw`，`primed_kind` 停在 4；这一轮第一块就是 `Processed`（种类 2）——
/// `first_kind != kind` 分支必须触发淡化，而不是走"真首块原样输出"。
#[test]
fn a_carryover_source_kind_still_triggers_a_fade() {
    let owner = insert_owner();
    // 同上：首块淡入只在 Capture 播放通路上生效。
    record(&owner, 256);
    owner.sync_raw_tape();
    let stream = ProcessStream::Realtime;
    // 块长必须容得下首块的 5 ms 淡入带（否则"淡入之后满幅"这条断言无从成立）。
    let frames = super::OUTPUT_FIRST_BLOCK_FADE_FRAMES;
    let mut tail_left = vec![0.5_f32; frames];
    let mut tail_right = vec![0.5_f32; frames];
    let mut tail_planes = [tail_left.as_mut_ptr(), tail_right.as_mut_ptr()];
    let mut tail = crate::audio_abi::AudioBusBuffers {
        num_channels: 2,
        silence_flags: 0,
        channel_buffers: tail_planes.as_mut_ptr(),
    };

    // 上一轮：输出过 Raw（种类 4），给 tail 留下 0.5。
    owner.output_token[stream.index()].store(4, std::sync::atomic::Ordering::Release);
    unsafe {
        owner.apply_output_declick(stream, &mut crate::audio_abi::output_bus(&mut tail), frames)
    };
    // 上一轮首块是 `Raw`（我们算出来的内容）⇒ 现在按 5 ms 淡入，之后满幅。
    let fade = super::OUTPUT_FIRST_BLOCK_FADE_FRAMES;
    assert!(
        tail_left[0] < 0.05,
        "首块必须从零附近起（实测 {}）",
        tail_left[0]
    );
    assert_eq!(
        &tail_left[fade..],
        &vec![0.5_f32; frames - fade][..],
        "淡入之后必须保持满幅"
    );

    // 这一轮：首块直接是 Processed（种类 2），内容 1.0。
    let mut left = vec![1.0_f32; frames];
    let mut right = vec![1.0_f32; frames];
    let mut planes = [left.as_mut_ptr(), right.as_mut_ptr()];
    let mut output = crate::audio_abi::AudioBusBuffers {
        num_channels: 2,
        silence_flags: 0,
        channel_buffers: planes.as_mut_ptr(),
    };
    owner.output_token[stream.index()].store(2, std::sync::atomic::Ordering::Release);
    unsafe {
        owner.apply_output_declick(
            stream,
            &mut crate::audio_abi::output_bus(&mut output),
            frames,
        )
    };
    assert!(
        left[0] < 0.9,
        "上一轮停在另一种源上时，本轮首块必须淡化（实测 {}）",
        left[0]
    );
}

/// **透传的首块必须原样输出：那是宿主自己的信号，它已经连续。**
///
/// 【为什么这条必须与"首块淡入"并存】首块淡入只解决"我们自己算出来的内容从任意
/// 相位开始"。透传的样本就是宿主正在播的东西 —— 给它加淡入等于削掉宿主音频的前
/// 5 ms，而那既不是我们该做的事，也会让录制监听（`Recording`）少一截。
#[test]
fn a_passthrough_first_block_is_left_verbatim() {
    let owner = insert_owner();
    record(&owner, 256);
    owner.sync_raw_tape();
    let stream = ProcessStream::Realtime;
    let frames = 64;
    let mut left = vec![0.5_f32; frames];
    let mut right = vec![0.5_f32; frames];
    let mut planes = [left.as_mut_ptr(), right.as_mut_ptr()];
    let mut bus = crate::audio_abi::AudioBusBuffers {
        num_channels: 2,
        silence_flags: 0,
        channel_buffers: planes.as_mut_ptr(),
    };
    // 种类 6 = `PassThrough`（宿主原声）。
    owner.output_token[stream.index()].store(6, std::sync::atomic::Ordering::Release);
    unsafe {
        owner.apply_output_declick(stream, &mut crate::audio_abi::output_bus(&mut bus), frames)
    };
    assert_eq!(left, vec![0.5_f32; frames], "透传首块必须逐样本原样输出");
}
/// **"透传宿主原声 → 处理结果"必须淡入，而不是把两段内容叠在一起。**
///
/// 【为什么与上一条不同】`PendingSynthesis` / `PassThrough` 输出的是宿主原声，
/// `Processed` 输出的是神经声码器结果。两者内容根本不同源，交叉淡化会把两段不同
/// 内容叠加（听感是"两声并发"）。那种场合改为对结果做一次线性淡入：旧信号置零后
/// `old * (1 - t) + current * t` 退化成 `current * t`。
#[test]
fn a_passthrough_to_processed_switch_fades_in_instead_of_crossfading() {
    let owner = insert_owner();
    let stream = ProcessStream::Realtime;
    let frames = super::OUTPUT_DECLICK_FRAMES;
    let mut host_left = vec![0.8_f32; frames];
    let mut host_right = vec![0.8_f32; frames];
    let mut host_planes = [host_left.as_mut_ptr(), host_right.as_mut_ptr()];
    let mut host = crate::audio_abi::AudioBusBuffers {
        num_channels: 2,
        silence_flags: 0,
        channel_buffers: host_planes.as_mut_ptr(),
    };

    // 第一块：透传宿主原声（种类 5 = PendingSynthesis）。
    owner.output_token[stream.index()].store(5, std::sync::atomic::Ordering::Release);
    unsafe {
        owner.apply_output_declick(stream, &mut crate::audio_abi::output_bus(&mut host), frames)
    };
    assert_eq!(host_left, vec![0.8; frames], "透传首块原样输出");

    // 第二块：处理结果（种类 2），内容 0.3。
    let mut left = vec![0.3_f32; frames];
    let mut right = vec![0.3_f32; frames];
    let mut planes = [left.as_mut_ptr(), right.as_mut_ptr()];
    let mut output = crate::audio_abi::AudioBusBuffers {
        num_channels: 2,
        silence_flags: 0,
        channel_buffers: planes.as_mut_ptr(),
    };
    owner.output_token[stream.index()].store(2, std::sync::atomic::Ordering::Release);
    unsafe {
        owner.apply_output_declick(
            stream,
            &mut crate::audio_abi::output_bus(&mut output),
            frames,
        )
    };

    // 淡入：不应出现"宿主原声 × (1-t) + 结果 × t"的叠加值。
    // 叠加会在 t≈0.5 处给出约 0.55，而纯淡入给出约 0.15。
    let mid = left[frames / 2];
    assert!(
        mid < 0.25,
        "透传到处理结果必须淡入而不是叠加（中点实测 {mid}）"
    );
    assert_eq!(
        left[frames - 1],
        0.3,
        "淡入结束必须精确落在新值上（实测 {}）",
        left[frames - 1]
    );
}

/// **T18: an identity mismatch during restore is pending, not a failure.**
///
/// Why this matters to the user: when a project is reopened the host's graph may not be
/// rebuilt yet, so the saved track identities cannot be matched. That used to be reported as
/// "the saved parameters could not be read back" - a terminal-sounding message that sends the
/// user looking for settings that would have come back on the next edit anyway.
///
/// The strict reconcile contract is untouched (guessing an owner would attach parameters to
/// the wrong track); only how its failure is classified changed.
#[test]
fn an_identity_mismatch_during_restore_is_reported_as_pending() {
    // The three identity errors `state_channel` can produce.
    for message in [
        "ARA edit identity missing; cannot restore by session track number",
        "ARA edit identity missing or ambiguous in rebuilt host graph",
        "ARA saved edit identities are ambiguous; multiple records target one host track",
    ] {
        assert_eq!(
            ExtensionOwner::classify_restore_identity_error(message),
            RestoreIdentityVerdict::AwaitingHostGraph,
            "a missing host identity is a 'not rebuilt yet' case: {message}"
        );
    }
    // Everything else stays fatal - a broken archive must still be reported as such.
    for message in ["edit revision exhausted", "unsupported state version"] {
        assert_eq!(
            ExtensionOwner::classify_restore_identity_error(message),
            RestoreIdentityVerdict::Fatal,
            "{message}"
        );
    }
}
/// **门控清零必须是"淡到零"，而不是阶跃到零。**
///
/// 【为什么这是问题一的直接回归】`vst3.rs` 曾在门控分支里"先去咔、再
/// `clear_outputs`"：去咔把前 64 帧写好，紧接着的清零又把它们抹掉 —— 输出仍然是
/// 一次纯阶跃。`apply_gate_fade_out` 自己写满整块，调用方因此不再清零。
#[test]
fn the_emit_gate_fades_to_zero_instead_of_stepping() {
    let owner = insert_owner();
    let stream = ProcessStream::Realtime;
    // 块长 8（< 64）：门控必须在**本块内**淡到零，不能把非零尾巴留下。
    let frames = 8;
    let mut left = [1.0_f32; 8];
    let mut right = [1.0_f32; 8];
    let mut planes = [left.as_mut_ptr(), right.as_mut_ptr()];
    let mut bus = crate::audio_abi::AudioBusBuffers {
        num_channels: 2,
        silence_flags: 0,
        channel_buffers: planes.as_mut_ptr(),
    };
    // 直接把"上一块输出的尾巴"置成满幅。
    //
    // 【为什么不再先跑一块】首块是**我们算出来的内容**时会按
    // `OUTPUT_FIRST_BLOCK_FADE_FRAMES`（5 ms = 240 帧）淡入，而本用例的块长是 8 帧
    // —— 淡化会横跨 30 块，尾巴里存的是那条上升斜坡。用它去验"淡出单调下降"没有
    // 意义（斜坡上升 × 增益下降，结果不单调）。这里要验的是**门控淡出**本身，
    // 所以尾巴直接置成稳态满幅。
    for channel in 0..2 {
        for index in 0..super::DECLICK_HISTORY_FRAMES {
            owner.declick[stream.index()].tail[channel][index]
                .store(1.0_f32.to_bits(), std::sync::atomic::Ordering::Relaxed);
        }
    }
    let _ = &mut bus;
    left.fill(1.0);
    right.fill(1.0);
    unsafe {
        owner.apply_gate_fade_out(stream, &mut crate::audio_abi::output_bus(&mut bus), frames)
    };
    assert!(
        left[0] > 0.0 && left[0] < 1.0,
        "首帧必须是上一块尾巴的淡出起点（实测 {}）",
        left[0]
    );
    assert!(
        left[0] > left[1] && left[1] > left[2],
        "淡出必须单调下降（实测 {:?}）",
        &left[..4]
    );
    assert_eq!(left[frames - 1], 0.0, "块内必须精确落到零");
}

/// **连续两次门控淡出，第二次必须从零开始（不得重放冻结的尾巴）。**
///
/// 【为什么这是那个"嗡鸣"的判据】`apply_gate_fade_out` 读的是尾巴里**最新**的那
/// `fade` 帧（`DECLICK_HISTORY_FRAMES - fade ..`），而它此前只清**最旧**的 64 帧
/// （`0..OUTPUT_DECLICK_FRAMES`）。于是第二块起，同一段冻结的尾巴被反复读出、反复
/// 淡出：周期 = 块长（848 帧 ≈ 18 ms），听感是约 57 Hz 的嗡鸣，而 `any_signal`
/// 恒为真还让宿主以为这一块有内容。
#[test]
fn the_gate_fade_clears_the_newest_tail() {
    let owner = insert_owner();
    let stream = ProcessStream::Realtime;
    let frames = 8;
    for channel in 0..2 {
        for index in 0..super::DECLICK_HISTORY_FRAMES {
            owner.declick[stream.index()].tail[channel][index]
                .store(1.0_f32.to_bits(), std::sync::atomic::Ordering::Relaxed);
        }
    }
    let mut left = [1.0_f32; 8];
    let mut right = [1.0_f32; 8];
    let mut planes = [left.as_mut_ptr(), right.as_mut_ptr()];
    let mut bus = crate::audio_abi::AudioBusBuffers {
        num_channels: 2,
        silence_flags: 0,
        channel_buffers: planes.as_mut_ptr(),
    };
    unsafe {
        owner.apply_gate_fade_out(stream, &mut crate::audio_abi::output_bus(&mut bus), frames)
    };
    assert!(left[0] > 0.0, "第一块应当从上一块的尾巴淡出");
    // 第二块：尾巴已经被清零，所以整块必须是零（而不是同一段尾巴再淡一次）。
    left.fill(1.0);
    right.fill(1.0);
    unsafe {
        owner.apply_gate_fade_out(stream, &mut crate::audio_abi::output_bus(&mut bus), frames)
    };
    assert!(
        left.iter().all(|value| *value == 0.0),
        "第二次门控必须输出纯零（旧实现会重放同一段冻结的尾巴）：{:?}",
        &left[..]
    );
    assert_eq!(bus.silence_flags, 3, "全零时如实报静音位");
}

/// **块长变化不算内容变化。**
///
/// 【为什么这是重复抑制失效的直接原因】`block_activity_hash` 把块长拌进了指纹，
/// 而 `allow_output_for` 的重复判据又要求块长**完全相等**。VEGAS 的块长在
/// 1200/848 之间交替（日志实测），于是同一份内容被判成"在变"、`same` 每块为假、
/// 停播时每块都被当成新内容放行。
#[test]
fn a_block_length_change_is_not_a_content_change() {
    let samples: &'static [f32] = Box::leak(vec![0.25_f32; 1200].into_boxed_slice());
    let long = crate::capture::recorder::InputBlock {
        start: 0,
        frames: 1200,
        sample_rate: 48_000.0,
        planes: [Some(&samples[..1200]), Some(&samples[..1200])],
        playing: true,
    };
    let short = crate::capture::recorder::InputBlock {
        start: 0,
        frames: 848,
        sample_rate: 48_000.0,
        planes: [Some(&samples[..848]), Some(&samples[..848])],
        playing: true,
    };
    let owner = insert_owner();
    let geometry = &owner.streams[ProcessStream::Realtime.index()];
    geometry.note_activity(block_fingerprint(&long).0);
    geometry.note_activity(block_fingerprint(&short).0);
    assert_eq!(
        geometry
            .unchanged_run
            .load(std::sync::atomic::Ordering::Acquire),
        1,
        "同一份内容换个块长仍然是同一份内容"
    );
}
/// **预取块不因 `kPlaying == 0` 被静音（bound 实例同样适用）。**
///
/// 【为什么必须覆盖 bound】REAPER 的 ARA 播放渲染器就在预取流上工作；它会把输出
/// 缓存下来稍后播放。按 `kPlaying` 清零等于往缓存里写静音 —— 用户听到的是
/// "有概率完全没声音"。实时流仍保持"停播即静音"。
#[test]
fn a_bound_instance_does_not_silence_a_prefetch_block_without_k_playing() {
    let owner = insert_owner();
    owner.roles.store(
        ara2_bridge::plugin::ExtensionRoles::PLAYBACK_RENDERER.bits(),
        std::sync::atomic::Ordering::Release,
    );
    let prefetch = BlockEvidence {
        stream: ProcessStream::Prefetch,
        position: 0,
        frames: 512,
        playing: false,
        recording: false,
        playing_rising: false,
        recording_rising: false,
        phase: TransportPhase::Resting,
        had_previous: true,
        allow_output: false,
        start_window: false,
        repeated_nonzero: false,
        cycle_wrap: false,
        rebase_frames: 0,
        split: BlockSplit::whole(0, 512),
        capture_epoch: 1,
        processing: 0,
        transport_active: true,
        transport_paused: false,
        ..Default::default()
    };
    assert!(
        owner.capture_should_emit(Some(prefetch), false),
        "预取输出稍后才被播放，不能因为此刻 kPlaying=0 被清空"
    );
    let realtime = BlockEvidence {
        stream: ProcessStream::Realtime,
        ..prefetch
    };
    assert!(
        !owner.capture_should_emit(Some(realtime), false),
        "实时流的光标重复块仍然必须静音"
    );
    assert!(
        owner.capture_should_emit(Some(realtime), true),
        "真实播放时实时流照常出声"
    );
}

/// **位置在推进的实时块，不能因为 `kPlaying` 缺席被整块清零。**
///
/// 【为什么这是"每隔一小会儿一个静音断点"的回归】bound（ARA）实例的实时流此前只读
/// `kPlaying`。宿主会在预取 / 擦洗 / 循环折返上合法地报 `kPlaying == 0`，而那些块
/// **照样会被播出来** —— 于是每一块被误判的块都被 `apply_gate_fade_out` 写满整块零。
/// 位置判据（`allow_output`）本来就只认"这一块是不是新内容"，两者取或之后，只有
/// "既没有播放位、位置也不推进"才会静音。
#[test]
fn a_bound_instance_emits_a_rolling_block_without_k_playing() {
    let owner = insert_owner();
    owner.roles.store(
        ara2_bridge::plugin::ExtensionRoles::PLAYBACK_RENDERER.bits(),
        std::sync::atomic::Ordering::Release,
    );
    let rolling = BlockEvidence {
        stream: ProcessStream::Realtime,
        position: 48_000,
        frames: 512,
        playing: false,
        phase: TransportPhase::Rolling,
        had_previous: true,
        allow_output: true,
        split: BlockSplit::whole(48_000, 512),
        capture_epoch: 1,
        transport_active: true,
        ..Default::default()
    };
    assert!(
        owner.capture_should_emit(Some(rolling), false),
        "位置在推进就是新内容：播放位缺席不能把它清成零"
    );
    // 同一块但位置钉住（停播光标反复重写）仍然必须静音 —— 那是嗡鸣形态，不是新内容。
    let pinned = BlockEvidence {
        position: 48_000,
        phase: TransportPhase::Resting,
        allow_output: false,
        ..rolling
    };
    assert!(
        !owner.capture_should_emit(Some(pinned), false),
        "既没有播放位、位置也不推进 ⇒ 停播光标处的重复块必须静音"
    );
}

/// **快照就绪探测必须查"实际会被读取的那一份"。**
///
/// 【为什么是 48 kHz】`snapshot_index_for_rate` 对 48 kHz 及倍率返回 1。此前
/// `capture_stage` 固定查 `snapshots[0]`，于是"48 kHz 那份还没就绪"会被判成
/// 就绪 ⇒ `layered == false` ⇒ 预清后逐样本写零。
#[test]
fn the_snapshot_readiness_probe_uses_the_publisher_that_is_read() {
    let owner = insert_owner(); // setup_rate = 48 kHz
    assert_eq!(owner.snapshot_index_for_rate(48_000.0), 1);
    // 只发布 44.1 kHz 那一份：48 kHz 工程实际读的是索引 1，必须报"未就绪"。
    owner.snapshots[0]
        .publish(crate::render::snapshot::PlaybackSnapshot {
            sample_rate: 44_100,
            origin_sample: 0,
            left: vec![0.1, 0.2],
            right: vec![0.1, 0.2],
            covered: Vec::new(),
            _reservation: None,
        })
        .unwrap();
    assert!(
        !owner.processed_snapshot_ready(),
        "48 kHz 工程读索引 1，索引 0 就绪不等于实际发布器就绪"
    );
    owner.set_setup_sample_rate(44_100.0);
    assert!(
        owner.processed_snapshot_ready(),
        "44.1 kHz 工程读索引 0，就绪探测必须跟着 setup 率走"
    );
}

/// **恢复失败必须变成可读状态，而不是一行日志。**
#[test]
fn a_failed_restore_is_reported_not_swallowed() {
    let owner = insert_owner();
    assert!(!owner.restore_failed(), "从未恢复过时不是失败");
    owner.note_restore_pending();
    assert!(!owner.restore_failed(), "待恢复不是故障");
    owner.note_restore_failed("fade ownership metadata pending");
    assert!(owner.restore_failed());
    let (status, error, applied) = owner.restore_report();
    assert_eq!(status, super::RESTORE_FAILED);
    assert_eq!(error.as_deref(), Some("fade ownership metadata pending"));
    assert_eq!(applied, 0, "失败不能计入已应用");
}

/// **ARA 实例首次发布快照必须改变输出 token。**
///
/// 【为什么是问题一的 ARA 版本】bound 实例的仲裁恒为 `Untouched`；token 只含"种类"
/// 时，快照从无到有（此前逐样本写零）不会触发去咔，用户听到的是从零到有声的硬切。
#[test]
fn an_ara_snapshot_publish_changes_the_output_token() {
    let owner = insert_owner();
    let before = owner.output_token_for(CaptureOutput::Untouched);
    owner.snapshots[0].publish(processed_snapshot()).unwrap();
    owner.snapshots[1].publish(processed_snapshot()).unwrap();
    let after = owner.output_token_for(CaptureOutput::Untouched);
    assert_ne!(
        before, after,
        "快照发布必须改变 token，否则 ARA 的接缝拿不到 1.3 ms 淡化"
    );
}

/// **[capture] ctx 必须把宿主给的时间字段如实报出来。**
///
/// 【为什么这条要有】排查"起播窗口/位置钉住"时唯一的硬事实是**宿主到底给了什么**。
/// 这一行此前根本不存在，于是每一轮都只能靠"用户再听一遍"猜是哪一种形状。
#[test]
fn the_context_line_reports_the_host_time_fields() {
    let owner = insert_owner();
    owner.init_block_trace();
    let time = super::StreamTime {
        continuous: Some(4_200),
        music: None,
        tempo: None,
        cycle_active: false,
        cycle_valid: false,
        cycle_start_music: 0.0,
        cycle_end_music: 0.0,
    };
    owner.note_block_trace(
        crate::audio_abi::PROCESS_CONTEXT_PLAYING,
        0,
        ProcessStream::Realtime,
        4_096,
        4_096,
        512,
        true,
        TransportPhase::Rolling,
        true,
        false,
        1,
        true,
        true,
        crate::capture::CaptureBlockOutcome::Capturing.code(),
        true,
        time,
        48_000.0,
        false,
    );
    let line = owner
        .block_trace
        .get()
        .and_then(|ring| ring.last_context_line())
        .expect("必须能格式化出一行 ctx");
    assert!(line.starts_with("[capture] ctx:"), "{line}");
    assert!(line.contains("raw=4096"), "宿主报的位置必须出现：{line}");
    assert!(
        line.contains("cont=4200(valid)"),
        "continuous 必须带 valid 标记：{line}"
    );
    assert!(
        line.contains("music=0(absent)"),
        "没有 music 时必须明确写 absent，而不是写一个 0：{line}"
    );
    assert!(line.contains("rate=48000"), "{line}");
    assert!(line.contains("counted=0"), "{line}");
}

/// **计数器没有预算：宿主位置冻结、但音频在流动时，位置必须一直前进。**
///
/// 【这是问题 2 的正面验收】非实时事件 FX 的**离线预览**（process mode 2）里，宿主 `kPlaying` 恒为 0、
/// `projectTimeSamples` 恒为 7.375 s，唯一能推进位置的只有计数器。旧实现给它两笔
/// 各 1 秒的预算（`advance_limit` / `activity_budget`），于是捕获在**恰好 1.000 秒**
/// 处被切断：日志里 `counted_blocks=40 counted_frames=48000`（40 × 1200 = 48000），
/// 随后位置弹回锚点并永久钉住 —— 用户听到的是 25 ms 一段的无限重复。
///
/// 【为什么这一条与下一条并不矛盾】下一条钉的是"逐块完全相同的**非零**内容"（FL
/// Studio 的停播形状）。两者的区别是**事实**：内容在变 ⇒ 时间在走；内容逐块相同
/// ⇒ 时间没走。预算把这两件事混成了一个与宿主无关的秒数。
#[test]
fn the_counter_is_not_budgeted() {
    let owner = insert_owner();
    let stream = ProcessStream::Offline;
    let rate = 48_000.0_f64;
    let frames = 512_usize;
    // 第一块只建立内容指纹的基线（生产路径同样如此：`note_activity` 在几何之前调用）。
    owner.streams[stream.index()].note_activity(0xDEAD_BEEF);
    owner.streams[stream.index()].note_block_silence(false);
    let first = owner.note_stream_geometry(
        stream,
        1_000,
        frames,
        rate,
        StreamTime::default(),
        true,
        false,
        false,
    );
    assert_eq!(first.position, 1_000, "起播块的位置就是宿主报的那个");
    let mut last = first.position;
    // 3 秒（约 282 块）：远超旧实现那两笔 1 秒预算。
    let blocks = (rate * 3.0 / frames as f64) as u64;
    for index in 0..blocks {
        owner.streams[stream.index()].note_activity(index);
        owner.streams[stream.index()].note_block_silence(false);
        let block = owner.note_stream_geometry(
            stream,
            1_000,
            frames,
            rate,
            StreamTime::default(),
            false,
            false,
            false,
        );
        assert_eq!(
            block.position,
            last + frames as i64,
            "第 {index} 块必须紧接上一块（宿主位置冻结 + 内容在流动 ⇒ 计数器就是权威）"
        );
        last = block.position;
    }
    assert_eq!(
        last - 1_000,
        (blocks * frames as u64) as i64,
        "整段 3 秒都必须被数出来，一个块都不能少"
    );
    let geometry = &owner.streams[stream.index()];
    assert_eq!(
        geometry.counted_frames.load(Ordering::Acquire),
        blocks * frames as u64,
        "计数器的帧数必须一直增长（旧实现卡在 48000）"
    );
    assert_eq!(
        geometry.pass.load(Ordering::Acquire),
        1,
        "一次连续播放只有一个 pass"
    );
}

/// **真实播放（`kPlaying` 为真）时，计数器不受起播窗口限制。**
///
/// 【为什么必须钉住这一条】收紧"内容在流动"这条证据时，最容易顺手把真实播放
/// 一起收掉 —— 那会让宿主位置读数滞后时输出停在原地（听感是持续的卡顿）。
/// `kPlaying` 是这两件事唯一可靠的分界：宿主说 transport 在走，就允许接着数。
#[test]
fn a_rolling_transport_may_keep_advancing_the_counter() {
    let owner = insert_owner();
    let stream = ProcessStream::Realtime;
    let rate = 48_000.0_f64;
    let frames = 512_usize;
    let cap = (rate * PRE_ROLL_CAP_SEC).round() as i64;
    let mut last = owner.note_stream_geometry(
        stream,
        1_000,
        frames,
        rate,
        StreamTime::default(),
        true,
        false,
        true,
    );
    for index in 0..200_u64 {
        owner.streams[stream.index()].note_activity(index);
        last = owner.note_stream_geometry(
            stream,
            1_000,
            frames,
            rate,
            StreamTime::default(),
            false,
            false,
            true,
        );
    }
    let drifted = last.position - 1_000;
    assert!(
        drifted > cap,
        "transport 在走时计数器必须继续（否则位置读数滞后会让输出卡住）：{drifted} <= {cap}",
    );
}

/// **同一份内容重新发布一次，不得被当成"换源"。**
///
/// 【为什么这是那个周期性"咔"的判据】`output_token` 此前编的是 `generation`
/// （发布次数）。于是同一份素材被重新合成一次（曲线没变、只是版本号动了）就让
/// token 变，`apply_output_declick` 装填一次 64 帧接缝 —— 现场日志里每 0.68 s
/// 一次，`max_step` 最高 0.2264（满幅 23%）。
///
/// 判据必须问**内容**，不是问发布了几次。
#[test]
fn re_publishing_the_same_content_does_not_arm_a_seam() {
    let owner = insert_owner();
    owner.snapshots[0].publish(processed_snapshot()).unwrap();
    owner.snapshots[1].publish(processed_snapshot()).unwrap();
    let first = owner.output_token_for(CaptureOutput::Processed);
    let published = owner.snapshots[0].generation();
    owner.snapshots[0].publish(processed_snapshot()).unwrap();
    owner.snapshots[1].publish(processed_snapshot()).unwrap();
    assert_ne!(
        owner.snapshots[0].generation(),
        published,
        "夹具必须真的又发布了一次"
    );
    assert_eq!(
        owner.output_token_for(CaptureOutput::Processed),
        first,
        "同一份内容重新发布不是换源：token 必须不变，否则每次都装一次接缝淡化"
    );
}

/// **内容真的变了，token 必须变。** 上一条的防线：别把"不装缝"做成了"永不装缝"。
#[test]
fn publishing_different_content_changes_the_token() {
    let owner = insert_owner();
    owner.snapshots[0].publish(processed_snapshot()).unwrap();
    owner.snapshots[1].publish(processed_snapshot()).unwrap();
    let first = owner.output_token_for(CaptureOutput::Processed);
    let changed = || {
        let mut snapshot = processed_snapshot();
        snapshot.left = vec![0.7, 0.2];
        snapshot.right = vec![0.7, 0.2];
        snapshot
    };
    owner.snapshots[0].publish(changed()).unwrap();
    owner.snapshots[1].publish(changed()).unwrap();
    assert_ne!(
        owner.output_token_for(CaptureOutput::Processed),
        first,
        "内容变了就必须换 token，否则真正的换版拿不到去咔"
    );
}

/// **诊断（基准测试 / 预热）进行中，实时输出必须静音，离线渲染不受影响。**
///
/// 【为什么必须有】`diagnostics_busy` 的模块文档一直承诺"插件 process 也消费它"，
/// 但此前全插件 crate 没有任何读点 —— 承诺是假的，用户在插件里跑基准测试时实时
/// 通路照常出声（并且被诊断抢时间片）。这条测试钉住静音判据的两个半边：实时流
/// 受 `diagnostics_busy` 门控，离线流（导出/bounce 的产物）**永远不**受它影响。
#[test]
fn realtime_output_silences_while_a_diagnostic_runs_and_offline_does_not() {
    let realtime = BlockEvidence {
        stream: ProcessStream::Realtime,
        position: 0,
        frames: 512,
        playing: true,
        recording: false,
        playing_rising: false,
        recording_rising: false,
        phase: TransportPhase::Rolling,
        had_previous: false,
        allow_output: true,
        start_window: false,
        repeated_nonzero: false,
        cycle_wrap: false,
        rebase_frames: 0,
        split: BlockSplit::whole(0, 512),
        capture_epoch: 1,
        processing: 0,
        transport_active: true,
        transport_paused: false,
        ..Default::default()
    };
    let offline = BlockEvidence {
        stream: ProcessStream::Offline,
        ..realtime
    };

    assert!(
        !ExtensionOwner::diagnostic_silence_applies(Some(realtime)),
        "没有诊断在跑时，实时输出照常"
    );

    let _busy = hifishifter_kernel::diagnostics_busy::enter("test");
    assert!(
        ExtensionOwner::diagnostic_silence_applies(Some(realtime)),
        "诊断进行中，实时输出必须静音"
    );
    assert!(
        !ExtensionOwner::diagnostic_silence_applies(Some(offline)),
        "离线渲染是产物，不受诊断静音影响"
    );
    assert!(
        !ExtensionOwner::diagnostic_silence_applies(None),
        "没有本块证据的调用（旧测试/退化路径）不参与诊断静音"
    );
    drop(_busy);
    assert!(
        !ExtensionOwner::diagnostic_silence_applies(Some(realtime)),
        "最后一个诊断离开后必须恢复"
    );
}

/// **Event FX 域切换：首段绝对位置必须整体平移到事件本地域，且不另起 pass。**
#[test]
fn event_relative_switch_maps_the_event_start_to_local_zero() {
    let owner = insert_owner();
    let rate = 48_000.0_f64;
    let frames = 512_usize;
    let event_start = 31_091_i64 * 48;
    owner.streams[ProcessStream::Realtime.index()].note_activity(1);
    let first = owner.note_stream_geometry(
        ProcessStream::Realtime,
        event_start,
        frames,
        rate,
        StreamTime::default(),
        true,
        false,
        true,
    );
    assert_eq!(first.position, event_start);
    assert!(first.new_pass);
    owner.streams[ProcessStream::Realtime.index()].note_activity(2);
    let second = owner.note_stream_geometry(
        ProcessStream::Realtime,
        event_start + frames as i64,
        frames,
        rate,
        StreamTime::default(),
        false,
        false,
        true,
    );
    assert_eq!(second.position, event_start + frames as i64);
    owner.streams[ProcessStream::Realtime.index()].note_activity(3);
    let switched = owner.note_stream_geometry(
        ProcessStream::Realtime,
        frames as i64,
        frames,
        rate,
        StreamTime::default(),
        false,
        false,
        true,
    );
    assert_eq!(switched.position, frames as i64, "Event 起点 = 本地 0");
    assert!(!switched.new_pass, "域切换不是新的传输会话");
    assert_eq!(
        switched.rebase_frames,
        -(event_start + frames as i64),
        "整条 take 必须平移 -event_start"
    );
    assert_eq!(switched.timebase, TimebaseKind::EventRelative);
}

/// 让几何认为"宿主这一块送来了彼此不同的音频"。
///
/// 【为什么测试里要手工置位】这一位在生产路径由 `capture_observe` 按内容指纹写；
/// 本组用例只驱动**位置记账**（不喂样本），所以直接把结论写进去 —— 它等价于
/// "宿主在送变化的音频"，而这正是渲染现场的事实（素材不是周期信号，产物却周期）。
fn host_is_feeding_changing_audio(owner: &Arc<ExtensionOwner>) {
    let geometry = &owner.streams[ProcessStream::Realtime.index()];
    geometry.activity_changed.store(1, Ordering::Release);
    geometry.last_block_silent.store(false, Ordering::Release);
}

/// **回归：一次 VEGAS `Render As` 只喂一条时间轴，位置一路向前。**
///
/// 【现场原形】宿主不报 kPlaying、位置钉在 0，却持续把彼此不同的音频按块喂进来。
/// 旧实现把"起点窗口"当成"条件成立就重开"，于是每 49 152 帧（1.024 s）开一个新 epoch，
/// 而新 epoch 把位置重锚回 `raw_start` = 0 —— 产物就是前一秒复读 31 遍。
///
/// 【这条用例钉的是结果而不是机制】它只关心三件事：整段只有一个 pass、位置严格向前、
/// 读游标一次都没有被纠正。任何"边界重开窗口"的改动都会让第一个断言变红。
#[test]
fn a_vegas_render_feeds_the_whole_take_once() {
    let owner = insert_owner();
    // 宿主不报传输（kPlaying = 0）、位置钉在 0：这正是渲染现场的形状。
    let context = crate::block_context::BlockContext {
        sample_rate: 48_000.0,
        project_time_samples: 0,
        playing: false,
        ..Default::default()
    };
    // 与现场产物同长（31.798562 s），块长按渲染的实际节奏混合。
    const TOTAL: usize = 1_526_331;
    const SIZES: [usize; 6] = [512, 1_024, 2_048, 4_096, 16_384, 960];
    let mut fed = 0usize;
    let mut next_position = Some(0i64);
    let mut index = 0usize;
    while fed < TOTAL {
        host_is_feeding_changing_audio(&owner);
        let frames = SIZES[index % SIZES.len()].min(TOTAL - fed);
        index += 1;
        // 只有首块由 `playback` 合成一个起播上升沿（`!had && !playing && audio_evidence`）。
        let rising = fed == 0;
        let block = owner.note_stream_block_at(
            ProcessStream::Realtime,
            context,
            frames,
            rising,
            false,
            None,
        );
        assert!(
            block.transport_active,
            "第 {index} 块没有推进权：位置会冻结，渲染里就是一个洞"
        );
        if let Some(expected) = next_position {
            assert_eq!(
                block.position, expected,
                "位置必须逐块续接（第 {index} 块）"
            );
        }
        next_position = Some(block.position + frames as i64);
        fed += frames;
    }
    let geometry = &owner.streams[ProcessStream::Realtime.index()];
    assert_eq!(
        geometry.pass.load(Ordering::Acquire),
        1,
        "整段渲染只许有一个 pass：多一个就说明位置被重锚过"
    );
    assert_eq!(geometry.pass_rewinds.load(Ordering::Acquire), 0);
    assert_eq!(
        owner.position_corrections.load(Ordering::Acquire),
        0,
        "位置从没被纠正过，读游标就不该有一次修正"
    );
    assert_eq!(next_position, Some(TOTAL as i64));
}

/// **回归：pass 边界不许重锚一条钉住的喂入流。**
///
/// 【为什么单独一条】上一轮修完"渲染 run"之后，问题仍然复现，因为凶手不是 run 而是
/// 位置记账：每一次"窗口用尽"都会开新 epoch，而新 epoch 把位置拉回 `raw_start`。
/// 这里在 49 152 帧处**人为注入**一次起播上升沿（旧实现每一块都会合成它），断言：
/// pass 仍然只有一个，位置继续向下。
#[test]
fn a_pass_boundary_never_re_anchors_a_pinned_feed() {
    let owner = insert_owner();
    let context = crate::block_context::BlockContext {
        sample_rate: 48_000.0,
        project_time_samples: 0,
        playing: false,
        ..Default::default()
    };
    // 先喂满一个 1.024 s 的现场周期（49 152 帧 = 2 × 24 576）。
    let mut fed = 0usize;
    let mut rising = true;
    while fed < 49_152 {
        host_is_feeding_changing_audio(&owner);
        let frames = 24_576.min(49_152 - fed);
        owner.note_stream_block_at(
            ProcessStream::Realtime,
            context,
            frames,
            rising,
            false,
            None,
        );
        rising = false;
        fed += frames;
    }
    let geometry = &owner.streams[ProcessStream::Realtime.index()];
    assert_eq!(
        geometry.pass.load(Ordering::Acquire),
        1,
        "前提：窗口已经提级"
    );
    // 注入边界：这一块"又升起了一次"。
    host_is_feeding_changing_audio(&owner);
    let block =
        owner.note_stream_block_at(ProcessStream::Realtime, context, 24_576, true, false, None);
    assert_eq!(
        geometry.pass.load(Ordering::Acquire),
        1,
        "钉住的喂入流里，起播上升沿不许再开一个 pass"
    );
    assert_eq!(
        block.position, 49_152,
        "位置必须从上一块终点继续，而不是回到 0"
    );
    assert_eq!(geometry.pass_rewinds.load(Ordering::Acquire), 0);
}

/// **回归：渲染位置从喂入域的 0 起算，不是宿主的最后播放头。**
///
/// 【现场原形】VEGAS Render As 期间 `kPlaying` 全程为 0，而 `projectTimeSamples`
/// 停在用户**最后一次播放/停止**的位置（现场三次渲染分别是 0、0、893720 = 18.62 s）。
/// 旧实现把位置锚在它上面，于是整段产物被平移了同样的长度 —— 三次渲染因此互不相同，
/// 而用户的描述正是"最后播放/停止的位置会极大地影响渲染输出的偏移"。
///
/// 【这条用例钉的是结果】它只关心三件事：位置从 0 起算并逐块续接、整段只有一个 pass、
/// 首块 raw 只作诊断（可以任意大）。
#[test]
fn a_pinned_render_starts_at_zero_even_when_the_host_playhead_is_stale() {
    const STALE_RAW: i64 = 893_720; // 18.62 s
    let owner = insert_owner();
    let context = crate::block_context::BlockContext {
        sample_rate: 48_000.0,
        project_time_samples: STALE_RAW,
        playing: false,
        ..Default::default()
    };
    const BLOCK: usize = 24_576;
    let mut fed = 0usize;
    let mut next_position = Some(0i64);
    let mut index = 0usize;
    while fed < 480_000 {
        host_is_feeding_changing_audio(&owner);
        index += 1;
        let block = owner.note_stream_block_at(
            ProcessStream::Realtime,
            context,
            BLOCK,
            // 只有首块由 `playback` 合成一个起播上升沿。
            index == 1,
            false,
            None,
        );
        if let Some(expected) = next_position {
            assert_eq!(
                block.position, expected,
                "第 {index} 块的位置必须从喂入域的 0 起算，而不是宿主播放头"
            );
        }
        next_position = Some(block.position + BLOCK as i64);
        fed += BLOCK;
    }
    let geometry = &owner.streams[ProcessStream::Realtime.index()];
    assert_eq!(
        geometry.pass.load(Ordering::Acquire),
        1,
        "整段渲染只许有一个 pass"
    );
    assert_eq!(geometry.pass_rewinds.load(Ordering::Acquire), 0);
    assert_eq!(
        geometry.feed_first_raw.load(Ordering::Acquire),
        STALE_RAW,
        "首块 raw 只作诊断，可以任意大"
    );
    assert_eq!(next_position, Some(fed as i64));
}

/// **验收：同一段渲染跑三次，读到的帧序列必须逐块相同。**
///
/// 【现场原形】VEGAS Render As 连渲三次，得到三个**互不相同**的文件（偏移
/// +1.85 s / 0.00 s / +18.60 s）。三次之间唯一的差别是宿主在渲染前停在哪儿 ——
/// `projectTimeSamples` 分别是 0 / 0 / 893720。
///
/// 【为什么判据是"读到的帧序列"】磁带与快照三次都是同一份，位置相同就意味着逐样本
/// 相同；偏移正是唯一能把三个产物区分开的量。真正逐样本比对由
/// `scripts/audit/render-repeat-check.py --align` 在现场文件上做（它有源文件可比），
/// 这里钉的是那条因果：位置序列不依赖宿主播放头。
#[test]
fn three_renders_of_the_same_range_read_the_same_frames() {
    const BLOCK: usize = 24_576;
    const TOTAL: usize = 480_000;

    fn drive(stale_raw: i64) -> Vec<i64> {
        let owner = insert_owner();
        let context = crate::block_context::BlockContext {
            sample_rate: 48_000.0,
            project_time_samples: stale_raw,
            playing: false,
            ..Default::default()
        };
        let mut positions = Vec::new();
        let mut fed = 0usize;
        let mut index = 0usize;
        while fed < TOTAL {
            host_is_feeding_changing_audio(&owner);
            index += 1;
            let block = owner.note_stream_block_at(
                ProcessStream::Realtime,
                context,
                BLOCK,
                index == 1,
                false,
                None,
            );
            positions.push(block.position);
            fed += BLOCK;
        }
        positions
    }

    let first = drive(0);
    let blocks = first.len();
    assert!(blocks >= 2, "前提：这一遍要跨块");
    assert_eq!(
        first,
        (0..blocks)
            .map(|index| (index * BLOCK) as i64)
            .collect::<Vec<_>>(),
        "首块从 0 起算，此后逐块 +{BLOCK}"
    );
    // 三次现场用例的宿主播放头：0、0、893720。这里故意换两个不同的非零值，
    // 因为"再跑一次 0"会让状态泄漏也看起来是对的。
    for stale_raw in [893_720i64, 1_800_000] {
        assert_eq!(
            drive(stale_raw),
            first,
            "宿主播放头 {stale_raw} 不许改变任何一块的读位置"
        );
    }
}
