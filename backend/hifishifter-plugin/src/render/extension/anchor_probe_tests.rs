//! 内容锚定的集成用例：从「宿主报的位置」到「实测的位置」。
//!
//! 这些用例不碰宿主、不碰音频设备。它们把一张真实的映射表 + 一份真实的磁带探针
//! 塞进 CaptureStore，然后问同一个问题：**这一块被当成工程哪一段**。
//!
//! 【为什么值得单独一个文件】这是本轮唯一改变声音位置的决定，而它在产物上的三种错误
//! 形态（整段平移、按旧光标平移、根本没锚）完全同形 —— 都是「某段音频出现在错误的
//! 时间上」。把它钉在这里，比在日志里读 anchor=playhead 可靠得多。

use super::*;
use hifishifter_capture::anchor_probe::{ProbeBlock, ProbeOutcome, ProbeReason, TapeSamples};
use hifishifter_capture::project_map::{
    AnchorPolicy, AnchorPositionDomain, AnchorSource, ProjectMapSegment,
};

const RATE: i64 = 48_000;
/// 片段起点：15.000 s。
const CLIP_START: i64 = 15 * RATE;
/// 现场那个「上一次的光标」：39.396 s。
const CURSOR: i64 = 1_891_012;
const BLOCK: usize = 960;

/// 一份可控的干声素材（确定性的非周期噪声）。
struct TestTape {
    origin: i64,
    left: Vec<f32>,
    covered: Vec<std::ops::Range<i64>>,
}

impl TapeSamples for TestTape {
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
        &self.covered
    }
}

fn noise(frames: usize, seed: u64) -> Vec<f32> {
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

/// 一段 4 秒素材 + 一张「整段对应片段 [15 s, 19 s)」的映射表。
fn fixture_with(left: Vec<f32>) -> (Arc<ExtensionOwner>, Vec<f32>) {
    fixture_at(left, CLIP_START)
}

/// 与 fixture_with 相同，但映射表可以从任意工程帧开始（现场回放用 0）。
fn fixture_at(left: Vec<f32>, project_start: i64) -> (Arc<ExtensionOwner>, Vec<f32>) {
    let owner = Arc::new(ExtensionOwner::default());
    let tape = TestTape {
        origin: project_start,
        left,
        covered: Vec::new(),
    };
    let samples: Vec<f32> = tape.left.clone();
    owner.capture().publish_project_map_for_test(
        3,
        &[ProjectMapSegment {
            tape_start: 0,
            tape_end: 4 * RATE,
            project_start,
            take: 1,
        }],
    );
    owner.capture().publish_tape_probe(Arc::new(tape));
    (owner, samples)
}

fn fixture() -> (Arc<ExtensionOwner>, Vec<f32>) {
    fixture_with(noise(4 * RATE as usize, 23))
}

fn project(owner: &ExtensionOwner, tape_frame: i64, hint: i64, block: &[f32]) -> i64 {
    let block = ProbeBlock {
        left: block,
        right: &[],
        // 【必须带上】`frames_before` 是这一块在喂入域里的起点（`TapeCursor` 的计数）。
        // 内容判定的 `offset` 是「喂入域第 0 帧在工程哪里」= 实测位置 − frames_before。
        frames_before: tape_frame,
    };
    owner.project_position_for_stream_probed(
        ProcessStream::Realtime,
        tape_frame,
        hint,
        hint,
        Some(block),
    )
}

fn anchor_source(owner: &ExtensionOwner) -> Option<AnchorSource> {
    AnchorSource::from_code(
        owner.streams[ProcessStream::Realtime.index()]
            .anchor_source
            .load(Ordering::Acquire),
    )
}

/// 当前内容候选已被连续几块支持（0 = 没有候选）。
fn candidate_blocks(owner: &ExtensionOwner) -> u32 {
    owner.streams[ProcessStream::Realtime.index()]
        .anchor_candidate_blocks
        .load(Ordering::Acquire)
}

/// 被否掉的内容候选计数。
fn candidate_rejected(owner: &ExtensionOwner) -> u64 {
    owner.streams[ProcessStream::Realtime.index()]
        .anchor_candidate_rejected
        .load(Ordering::Acquire)
}

/// 当前候选的工程零点（没有候选 = None）。
fn candidate_zero(owner: &ExtensionOwner) -> Option<i64> {
    let geometry = &owner.streams[ProcessStream::Realtime.index()];
    (geometry.anchor_candidate_blocks.load(Ordering::Acquire) > 0)
        .then(|| geometry.anchor_candidate_zero.load(Ordering::Acquire))
}

fn ambiguous_seen(owner: &ExtensionOwner) -> u64 {
    owner.streams[ProcessStream::Realtime.index()]
        .anchor_ambiguous_seen
        .load(Ordering::Acquire)
}

fn content_candidates(owner: &ExtensionOwner) -> u64 {
    owner.streams[ProcessStream::Realtime.index()]
        .anchor_content_candidates
        .load(Ordering::Acquire)
}

fn confirm_latency(owner: &ExtensionOwner) -> i64 {
    owner.streams[ProcessStream::Realtime.index()]
        .anchor_confirm_latency_frames
        .load(Ordering::Acquire)
}

/// **本轮的主用例：Render As 的锚点从「光标」挪到「内容」。**
///
/// 【现场原形】渲染范围 [15.000, 46.681]，光标停在 39.396 s。宿主首块报
/// projectTimeSamples = 1 891 012，而喂进来的内容是**片段起点**。位置规则给出
/// project_zero = 1 891 012（整条渲染右移 24.396 s），内容判定给出 720 000。
#[test]
fn a_render_anchored_on_the_cursor_is_moved_to_the_content() {
    let (owner, samples) = fixture();
    let block = samples[0..BLOCK].to_vec();
    // 喂入域第 0 帧就是片段起点；宿主读数（光标）落在片段窗口里，位置规则会信它。
    // 【一块只是候选】第一次 Content 不写 anchor_*（直通），第二块独立 Content 才定稿。
    assert_eq!(project(&owner, 0, CURSOR, &block), NO_POSITION);
    assert_eq!(anchor_source(&owner), None);
    assert_eq!(absence(&owner), AnchorAbsence::Unconfirmed);
    let next = samples[BLOCK..2 * BLOCK].to_vec();
    assert_eq!(
        project(&owner, BLOCK as i64, CURSOR, &next),
        CLIP_START + BLOCK as i64
    );
    assert_eq!(
        anchor_source(&owner),
        Some(AnchorSource::Content),
        "锚点必须由内容判定给出，而不是位置规则"
    );
}

/// **不变量：从播放头起播的预览逐帧不变。**
///
/// 【为什么这条必须留】§1.4 的预览现场（raw=720000 tape=23728 project=743728）
/// 无法区分「按播放头锚」与「按片段起点锚」—— 三者同值。新判据必须让这一条保持原样。
#[test]
fn a_preview_that_starts_mid_item_is_unchanged() {
    let (owner, samples) = fixture();
    let playhead = CLIP_START + 2 * RATE;
    let start = (playhead - CLIP_START) as usize;
    let block = samples[start..start + BLOCK].to_vec();
    assert_eq!(
        project(&owner, 0, playhead, &block),
        playhead,
        "严格 hint 快路径：唯一 Content 且 offset == hint，首块即确认"
    );
    assert_eq!(anchor_source(&owner), Some(AnchorSource::Content));
    let next = samples[start + BLOCK..start + 2 * BLOCK].to_vec();
    assert_eq!(
        project(&owner, BLOCK as i64, playhead, &next),
        playhead + BLOCK as i64,
        "确认后按同一锚点逐帧推进"
    );
}

/// **不变量：一条喂入流的锚点只赋值一次。**
///
/// 【为什么】中途改锚点等于在产物中间切一刀 —— 前一半按 A 播、后一半按 B 播，而用户
/// 听到的是「某一段突然重复/跳了一段」。
#[test]
fn the_anchor_is_assigned_exactly_once_per_feed() {
    let (owner, samples) = fixture();
    let first = samples[0..BLOCK].to_vec();
    assert_eq!(project(&owner, 0, CURSOR, &first), NO_POSITION);
    let second = samples[BLOCK..2 * BLOCK].to_vec();
    assert_eq!(
        project(&owner, BLOCK as i64, CURSOR, &second),
        CLIP_START + BLOCK as i64
    );
    assert_eq!(anchor_source(&owner), Some(AnchorSource::Content));
    // 150 块之后，锚点与它记下的首块读数都必须原样不动（150 × 960 = 144 000 帧，
    // 仍在 4 秒素材之内 —— 走出素材之后「没有映射」是**正确**答案，那会把这条
    // 用例变成一条关于素材长度的用例）。
    let mut tape_frame = BLOCK as i64;
    for index in 1..150 {
        tape_frame += BLOCK as i64;
        let offset = (index as usize * BLOCK) % (samples.len() - BLOCK);
        let block = samples[offset..offset + BLOCK].to_vec();
        // 后续块一律报同一个宿主读数（钉住流的真实形状）。
        let position = project(&owner, tape_frame, CURSOR, &block);
        assert_eq!(
            position,
            CLIP_START + tape_frame,
            "锚点一旦定稿，每一块都必须落在同一条时间轴上"
        );
    }
}

/// **不变量：定稿之后内容变了也不重锚。**
///
/// 【为什么】渲染中宿主喂的内容可能与素材不完全一致（上游 FX、速率变化）。那时正确的
/// 行为是**继续按已定的锚点播完**，而不是在中途换一个零点 —— 后者会把整段产物切成
/// 两截，而两截各自「看起来合理」。
#[test]
fn a_decided_anchor_never_changes_mid_feed() {
    let (owner, samples) = fixture();
    let first = samples[0..BLOCK].to_vec();
    assert_eq!(project(&owner, 0, CURSOR, &first), NO_POSITION);
    let second = samples[BLOCK..2 * BLOCK].to_vec();
    assert_eq!(
        project(&owner, BLOCK as i64, CURSOR, &second),
        CLIP_START + BLOCK as i64
    );
    // 换一份完全不相干的内容（另一段噪声），宿主读数不变 —— 同一条喂入流。
    // 【为什么 hint 必须不变】缓存键是 `(映射代次, first_raw)`：hint 一变就是
    // **另一条**喂入流，那时重锚是正确行为。这条用例问的是「同一条流里内容变了
    // 会怎样」。
    let other = noise(BLOCK, 99);
    let position = project(&owner, 2 * BLOCK as i64, CURSOR, &other);
    assert_eq!(
        position,
        CLIP_START + 2 * BLOCK as i64,
        "定稿之后只按原锚点推进，内容变化不得改零点"
    );
    assert_eq!(anchor_source(&owner), Some(AnchorSource::Content));
}

/// **开关仍然可观测**：强制 clip 时内容判定不参与。
#[test]
fn a_forced_policy_skips_the_content_probe() {
    let (owner, samples) = fixture();
    let block = samples[0..BLOCK].to_vec();
    let probe = ProbeBlock {
        left: &block,
        right: &[],
        frames_before: 0,
    };
    let outcome = owner.capture().feed_anchor_probed(
        CURSOR,
        AnchorPolicy::Clip,
        Some(probe),
        AnchorPositionDomain::Pinned,
    );
    assert!(outcome.probe.is_none(), "强制策略下不许跑探测");
    assert_eq!(
        outcome.anchor.map(|anchor| anchor.source),
        Some(AnchorSource::Clip)
    );
}

/// 本流最近一次求解锚点时记下的「为什么没有位置」。
fn absence(owner: &ExtensionOwner) -> AnchorAbsence {
    AnchorAbsence::from_code(
        owner.streams[ProcessStream::Realtime.index()]
            .anchor_absent
            .load(Ordering::Acquire),
    )
}

/// **静音块没有锚点是设计，不是缺陷 —— 而且它必须能说出自己是哪一种。**
///
/// 【现场原形】VEGAS 的渲染从片段之前 1.2 s 开始，开头几块是 −102 dBFS 的数字静音，
/// 接着是一个 128 帧的过短块。探测按设计不为它们定稿（静音块在任何锚点下输出都是
/// 静音），于是输出退回直通 —— 而当时那条日志以 WARN 打出来，长得与真正的
/// 「映射表没到」一模一样。区分它们的唯一办法，是把原因**带出求解函数**。
#[test]
fn a_silent_head_says_why_it_has_no_anchor() {
    let (owner, _samples) = fixture();
    let silence = vec![0.0_f32; BLOCK];
    assert_eq!(project(&owner, 0, CURSOR, &silence), NO_POSITION);
    assert_eq!(absence(&owner), AnchorAbsence::Silent);
    assert!(
        absence(&owner).is_expected(),
        "静音是设计：直通输出的是同一份静音，一个样本都没变"
    );
}

/// **过短块同理**：128 帧折不出足够的包络格，探测回答 `short`。
#[test]
fn a_block_shorter_than_the_probe_needs_says_short() {
    let (owner, samples) = fixture();
    let short = samples[0..128].to_vec();
    assert_eq!(project(&owner, 0, CURSOR, &short), NO_POSITION);
    assert_eq!(absence(&owner), AnchorAbsence::Short);
    assert!(absence(&owner).is_expected());
}

/// **没有映射表是缺陷**：同样的「没有位置」，但它必须留在 WARN 上。
///
/// 【为什么这条是这组用例的重点】静音块与空映射表在输出上完全同形（都退回直通）。
/// 如果两者的原因被压成同一个值，「按设计」的那一种就会把「真的不知道」一起降级 ——
/// 下一次现场就再也看不见真正的缺陷了。
#[test]
fn an_empty_map_is_never_an_expected_absence() {
    let owner = Arc::new(ExtensionOwner::default());
    let block = noise(BLOCK, 7);
    assert_eq!(project(&owner, 0, CURSOR, &block), NO_POSITION);
    assert_eq!(absence(&owner), AnchorAbsence::Mapping);
    assert!(
        !absence(&owner).is_expected(),
        "映射表没到是缺陷：它必须留在 WARN 上"
    );
}

/// 每个原因都有独立的编码与名字，且只有「静音 / 过短」算设计。
#[test]
fn every_absence_round_trips_and_only_the_expected_ones_are_quiet() {
    let all = [
        AnchorAbsence::None,
        AnchorAbsence::Mapping,
        AnchorAbsence::Silent,
        AnchorAbsence::Short,
        AnchorAbsence::Unmapped,
        AnchorAbsence::NoRaw,
        AnchorAbsence::PastEnd,
        AnchorAbsence::Unconfirmed,
    ];
    for absence in all {
        assert_eq!(
            AnchorAbsence::from_code(absence.code()),
            absence,
            "{} 的编码必须能还原",
            absence.as_str()
        );
        let expected = matches!(
            absence,
            AnchorAbsence::Silent | AnchorAbsence::Short | AnchorAbsence::Unconfirmed
        );
        assert_eq!(absence.is_expected(), expected, "{}", absence.as_str());
    }
    let names: Vec<&str> = all.iter().map(|absence| absence.as_str()).collect();
    let unique: std::collections::BTreeSet<&str> = names.iter().copied().collect();
    assert_eq!(unique.len(), names.len(), "每个原因都必须有自己的名字");
}

/// **本轮的主用例：预览从片段之前起播 —— 没有锚点（直通），不再读片段开头。**
///
/// 【现场原形】13:01:14.649：`hint=0`，片段在 16.000 s，宿主预卷 32 768 帧（0.683 s）。
/// 旧实现把「窗口外」当成「不是播放头」→ 退回片段起点 → 预卷读成片段 16.000 s 开头，
/// `kPlaying` 升起回传输域后才恢复。内容对不上素材（`no-material`）时没有别的证据：
/// 唯一诚实的答案是**没有锚点** → 直通，下一块继续试。
#[test]
fn a_preview_from_before_the_item_gets_no_anchor() {
    let (owner, _samples) = fixture();
    // 非静音、但与素材对不上的一段内容（现场预卷里的宿主原声）。
    let block = noise(BLOCK, 101);
    assert_eq!(project(&owner, 0, 0, &block), NO_POSITION);
    assert_eq!(anchor_source(&owner), None, "没有证据 ⇒ 不定稿");
    assert_eq!(absence(&owner), AnchorAbsence::Unconfirmed);
    // 诊断：这一条喂入流真的试过内容探测（不是被策略 / 开关挡掉了）。
    assert_eq!(
        owner.streams[ProcessStream::Realtime.index()]
            .anchor_probe_attempts
            .load(Ordering::Acquire),
        1
    );
    assert!(
        absence(&owner).is_expected(),
        "等证据是按设计（输出直通），不是「映射表没到」那种缺陷"
    );
}

/// **钉住域的 Auto：hint 在片段窗口内，但没有内容证据 ⇒ 没有锚点（直通）。**
///
/// 【现场原形】19:43:06：hint=978000（20.375 s）落在片段窗口内，一条 no-material
/// 就让它成了 anchor=playhead。钉住域里 hint 不是位置证据。
#[test]
fn a_pinned_render_never_anchors_on_a_cursor_inside_the_clip() {
    let (owner, _samples) = fixture();
    let hint = CLIP_START + RATE; // 16.000 s，确实在 [15, 19) 里
    let block = noise(BLOCK, 777);
    assert_eq!(project(&owner, 0, hint, &block), NO_POSITION);
    assert_eq!(anchor_source(&owner), None);
    assert_eq!(absence(&owner), AnchorAbsence::Unconfirmed);
    assert_eq!(candidate_blocks(&owner), 0, "no-material 不是候选");
    assert_eq!(
        owner.streams[ProcessStream::Realtime.index()]
            .anchor_position_suppressed
            .load(Ordering::Acquire),
        1,
        "诊断必须记下：这一块本来会因 hint 在窗口内得到 Playhead"
    );
    assert_eq!(
        owner.block_diagnostics_json(0)["streams"]["realtime"]["anchor_position_suppressed"]
            .as_u64(),
        Some(1),
        "blockDiagnostics 必须把被域规则压掉的 hint 位置锚报出来"
    );
}

/// 两处等强的素材：best offset 存在，但单块 margin 不够 → ambiguous。
fn ambiguous_fixture() -> (Arc<ExtensionOwner>, Vec<f32>) {
    let mut left = noise(4 * RATE as usize, 31);
    let copy = left[0..2 * BLOCK].to_vec();
    left[96_000..96_000 + 2 * BLOCK].copy_from_slice(&copy);
    fixture_with(left)
}

/// **ambiguous 的 best offset 不得落回光标**；它是候选，不是锚。
#[test]
fn an_ambiguous_best_offset_does_not_fall_back_to_the_cursor() {
    let (owner, samples) = ambiguous_fixture();
    let hint = CLIP_START + RATE;
    let block = samples[0..BLOCK].to_vec();
    let probe = ProbeBlock {
        left: &block,
        right: &[],
        frames_before: 0,
    };
    let outcome = owner.capture().feed_anchor_probed(
        hint,
        AnchorPolicy::Auto,
        Some(probe),
        AnchorPositionDomain::Pinned,
    );
    assert!(
        matches!(
            outcome.probe.map(|verdict| verdict.outcome),
            Some(ProbeOutcome::Undecided(ProbeReason::Ambiguous))
        ),
        "fixture 必须产生 ambiguous"
    );
    assert!(outcome.anchor.is_none(), "ambiguous 不是锚");
    assert!(
        outcome.content_candidate.is_none(),
        "ambiguous 没有资格成为候选"
    );
    assert_eq!(project(&owner, 0, hint, &block), NO_POSITION);
    assert_eq!(anchor_source(&owner), None);
    assert_eq!(candidate_blocks(&owner), 0, "ambiguous 不建立候选");
    assert_eq!(absence(&owner), AnchorAbsence::Unconfirmed);
}

/// **Ambiguous 不贡献确认**：第一块 Ambiguous 不建候选；即使下一块变成 Content，
/// 也只能从 1 块重新开始，不能借用 Ambiguous 当第二块支持。
#[test]
fn an_ambiguous_best_offset_never_contributes_to_confirmation() {
    let (owner, samples) = ambiguous_fixture();
    let hint = CLIP_START + RATE;
    let first = samples[0..BLOCK].to_vec();
    assert_eq!(project(&owner, 0, hint, &first), NO_POSITION);
    assert_eq!(anchor_source(&owner), None);
    assert_eq!(candidate_blocks(&owner), 0);
    let second = samples[BLOCK..2 * BLOCK].to_vec();
    assert_eq!(
        project(&owner, BLOCK as i64, hint, &second),
        NO_POSITION,
        "第一块 Ambiguous 没有留下可确认的候选"
    );
    assert_eq!(anchor_source(&owner), None);
    assert!(
        candidate_blocks(&owner) <= 1,
        "最多由一块 Content 重新起候选"
    );
}

/// **序列级：19:44:08 的 Render As 块序列（silent → short → ambiguous）不得落回 hint。**
#[test]
fn a_render_as_sequence_never_anchors_on_a_stale_cursor_inside_the_clip() {
    let (owner, samples) = ambiguous_fixture();
    let hint = CLIP_START + RATE;
    let silence = vec![0.0_f32; BLOCK];
    assert_eq!(project(&owner, 0, hint, &silence), NO_POSITION);
    assert_eq!(absence(&owner), AnchorAbsence::Silent);
    let short = samples[0..128].to_vec();
    assert_eq!(project(&owner, BLOCK as i64, hint, &short), NO_POSITION);
    assert_eq!(absence(&owner), AnchorAbsence::Short);
    let ambiguous = samples[0..BLOCK].to_vec();
    assert_eq!(
        project(&owner, (BLOCK + 128) as i64, hint, &ambiguous),
        NO_POSITION
    );
    assert_eq!(anchor_source(&owner), None, "不得落回 playhead");
    assert_eq!(candidate_blocks(&owner), 0, "ambiguous 不建立候选");
}

/// **内容候选被下一块否掉后，也不得落回光标。**（19:43:52 的序列）
#[test]
fn a_rejected_content_candidate_does_not_fall_back_to_the_cursor() {
    let (owner, samples) = fixture();
    let hint = CLIP_START + RATE;
    let first = samples[0..BLOCK].to_vec();
    assert_eq!(project(&owner, 0, hint, &first), NO_POSITION);
    assert_eq!(candidate_blocks(&owner), 1);
    // 真正冲突：另一段内容给出不同零点（不是 no-material —— 无证据不清候选）。
    let different = samples[0..BLOCK].to_vec();
    assert_eq!(project(&owner, BLOCK as i64, hint, &different), NO_POSITION);
    assert_eq!(anchor_source(&owner), None, "候选被替换，不落回 playhead");
    assert_eq!(candidate_blocks(&owner), 1);
    assert_eq!(candidate_rejected(&owner), 1);
}

/// **`AnchorPolicy::Content` 的现场对照语义不变：ambiguous 不进它的候选。**
#[test]
fn content_policy_still_ignores_ambiguous_best_offsets() {
    let (owner, samples) = ambiguous_fixture();
    let hint = CLIP_START + RATE;
    let block = samples[0..BLOCK].to_vec();
    let probe = ProbeBlock {
        left: &block,
        right: &[],
        frames_before: 0,
    };
    let outcome = owner.capture().feed_anchor_probed(
        hint,
        AnchorPolicy::Content,
        Some(probe),
        AnchorPositionDomain::Pinned,
    );
    assert!(
        matches!(
            outcome.probe.map(|verdict| verdict.outcome),
            Some(ProbeOutcome::Undecided(ProbeReason::Ambiguous))
        ),
        "fixture 必须产生 ambiguous"
    );
    assert!(
        outcome.content_candidate.is_none(),
        "Content 策略只接受 verdict=content"
    );
    assert!(outcome.anchor.is_none());
}

/// **显式 Playhead 仍可按光标建锚（现场 A/B）。**
#[test]
fn a_forced_playhead_policy_still_anchors_on_the_cursor() {
    let (owner, _samples) = fixture();
    let hint = CLIP_START + RATE;
    let outcome = owner.capture().feed_anchor_probed(
        hint,
        AnchorPolicy::Playhead,
        None,
        AnchorPositionDomain::Pinned,
    );
    let anchor = outcome.anchor.expect("强制 Playhead 必须有锚点");
    assert_eq!(anchor.source, AnchorSource::Playhead);
    assert_eq!(anchor.project(0), Some(hint));
}

/// **序列级：没有内容证据的钉住流，整条都是直通（NO_POSITION）。**
#[test]
fn a_pinned_feed_with_no_content_evidence_is_passthrough() {
    let (owner, _samples) = fixture();
    let hint = CLIP_START + RATE;
    let mut tape_frame = 0_i64;
    while tape_frame < 10 * BLOCK as i64 {
        let block = noise(BLOCK, 900 + tape_frame as u64);
        assert_eq!(project(&owner, tape_frame, hint, &block), NO_POSITION);
        tape_frame += BLOCK as i64;
    }
    assert_eq!(anchor_source(&owner), None);
}

/// **序列级：重放 13:01 的现场（hint 0，32 768 帧预卷）—— 没有任何一块拿到映射。**
#[test]
fn a_preview_from_before_the_item_never_maps_its_pre_roll() {
    let (owner, _samples) = fixture();
    let mut tape_frame = 0_i64;
    // 现场：`feed end blocks=9 frames=9040` + 23 728 帧 = 32 768 帧（0.683 s）。
    while tape_frame < 32_768 {
        let block = noise(BLOCK, 200 + tape_frame as u64);
        assert_eq!(
            project(&owner, tape_frame, 0, &block),
            NO_POSITION,
            "预卷的第 {tape_frame} 帧不得有工程位置（旧实现在这里读片段开头）"
        );
        tape_frame += BLOCK as i64;
    }
    assert_eq!(anchor_source(&owner), None, "整条预卷流都不得定稿");
}

/// **序列级：Render As 从 0 起 —— 前段无锚（直通），喂到片段内容时 `anchor=content`。**
///
/// 【现场原形】13:37:36.445 `anchor=clip` → 1 520 704 帧（31.68 s）被映射到 16.0..47.68，
/// 片段 33.32 就结束 → 覆盖区错、之后直通。修好后：进入片段内容之前无锚，内容到位时
/// 内容判定定稿，之后逐帧正确。
#[test]
fn a_render_from_zero_anchors_on_content_when_the_item_is_reached() {
    let (owner, samples) = fixture();
    let mut tape_frame = 0_i64;
    while tape_frame < CLIP_START {
        let block = noise(BLOCK, 500 + tape_frame as u64);
        assert_eq!(
            project(&owner, tape_frame, 0, &block),
            NO_POSITION,
            "片段之前的内容没有锚点"
        );
        tape_frame += BLOCK as i64;
    }
    assert_eq!(anchor_source(&owner), None, "前段一直没有定稿");
    // 喂入域第 720000 帧 = 片段起点（15.000 s）：内容与素材对上，且 hint==offset。
    // 严格快路径首块确认；这正是一个整段渲染从 0 开始时的真实形状。
    let block = samples[0..BLOCK].to_vec();
    assert_eq!(project(&owner, tape_frame, 0, &block), CLIP_START);
    assert_eq!(anchor_source(&owner), Some(AnchorSource::Content));
    assert_eq!(absence(&owner), AnchorAbsence::None);
    let next = samples[BLOCK..2 * BLOCK].to_vec();
    assert_eq!(
        project(&owner, tape_frame + BLOCK as i64, 0, &next),
        CLIP_START + BLOCK as i64
    );
    // 定稿之后逐帧跟随（锚点不变）。
    let third = samples[2 * BLOCK..3 * BLOCK].to_vec();
    assert_eq!(
        project(&owner, tape_frame + 2 * BLOCK as i64, 0, &third),
        CLIP_START + 2 * BLOCK as i64
    );
}

/// **一块内容判定只是候选**：不写 `anchor_*`，位置留 `NO_POSITION`（直通）。
///
/// 【为什么】2026-12-26 的 VEGAS 复测：自相似素材把宿主原声匹配成 `verdict=content`
/// （0.83–0.95），13 条 `feed begin` 有 11 条是假 `anchor=content` —— 一块 20–25 ms
/// 的相关不是证据。
#[test]
fn a_single_content_verdict_is_only_a_candidate() {
    let (owner, samples) = fixture();
    let block = samples[0..BLOCK].to_vec();
    assert_eq!(project(&owner, 0, CURSOR, &block), NO_POSITION);
    assert_eq!(anchor_source(&owner), None, "候选不是锚点");
    assert_eq!(absence(&owner), AnchorAbsence::Unconfirmed);
    assert!(absence(&owner).is_expected(), "等确认是按设计，不是缺陷");
    assert_eq!(candidate_blocks(&owner), 1, "候选记下了这一块的支持");
}

/// **两块独立 Content 同零点 → 确认**：这才写 `anchor_*`。
#[test]
fn a_second_contiguous_content_verdict_confirms_the_anchor() {
    let (owner, samples) = fixture();
    let first = samples[0..BLOCK].to_vec();
    assert_eq!(project(&owner, 0, CURSOR, &first), NO_POSITION);
    let second = samples[BLOCK..2 * BLOCK].to_vec();
    assert_eq!(
        project(&owner, BLOCK as i64, CURSOR, &second),
        CLIP_START + BLOCK as i64
    );
    assert_eq!(anchor_source(&owner), Some(AnchorSource::Content));
    assert_eq!(candidate_blocks(&owner), 0, "定稿之后候选不再存在");
    assert_eq!(absence(&owner), AnchorAbsence::None);
}

/// **NoMaterial 不清候选；不同零点的 Content 才替换候选。**
#[test]
fn a_no_material_block_keeps_the_candidate_and_different_content_replaces_it() {
    let (owner, samples) = fixture();
    let first = samples[0..BLOCK].to_vec();
    assert_eq!(project(&owner, 0, CURSOR, &first), NO_POSITION);
    assert_eq!(candidate_blocks(&owner), 1);
    let miss = noise(BLOCK, 909);
    assert_eq!(project(&owner, BLOCK as i64, CURSOR, &miss), NO_POSITION);
    assert_eq!(anchor_source(&owner), None);
    assert_eq!(candidate_blocks(&owner), 1, "NoMaterial 是无证据，不是否证");
    assert_eq!(candidate_rejected(&owner), 0);
    // 同一素材的另一段，在错误的 frames_before 喂入 ⇒ 零点不同 ⇒ 替换候选。
    let different = samples[0..BLOCK].to_vec();
    assert_eq!(
        project(&owner, BLOCK as i64, CURSOR, &different),
        NO_POSITION
    );
    assert_eq!(candidate_blocks(&owner), 1, "新 Content 建立新候选");
    assert_eq!(candidate_rejected(&owner), 1, "旧候选被替换计数");
}

/// **静音块不打断确认**：它没有结论（不是否证），候选只把 `next` 推过它。
#[test]
fn a_silent_block_does_not_break_the_confirmation() {
    let (owner, samples) = fixture();
    let first = samples[0..BLOCK].to_vec();
    assert_eq!(project(&owner, 0, CURSOR, &first), NO_POSITION);
    let silence = vec![0.0_f32; BLOCK];
    assert_eq!(project(&owner, BLOCK as i64, CURSOR, &silence), NO_POSITION);
    assert_eq!(absence(&owner), AnchorAbsence::Silent);
    assert_eq!(candidate_blocks(&owner), 1, "静音没有否证候选");
    let next = samples[2 * BLOCK..3 * BLOCK].to_vec();
    assert_eq!(
        project(&owner, 2 * BLOCK as i64, CURSOR, &next),
        CLIP_START + 2 * BLOCK as i64,
        "静音不清候选，下一块 Content 仍能确认"
    );
    assert_eq!(anchor_source(&owner), Some(AnchorSource::Content));
}

/// **序列级：18:01:08 的预览假阳性重放 —— 一块 content 不得定稿。**
///
/// 【现场原形】hint=618 000（12.875 s，片段在 16.000 s）→ 内容探针给出
/// `offset=1 427 453 score=0.950` → 旧实现立刻 `anchor=content`，0.683 s 预卷读错。
/// 新方案：第一块只起候选（直通）；下一块 no-material 是无证据、不是否证，候选保留但整条流仍无锚。
#[test]
fn a_preview_from_before_the_item_never_anchors_on_a_one_block_match() {
    let (owner, samples) = fixture();
    // 自相似素材的一段「假命中」：与素材某处高相关，但不是这条流该在的位置。
    let hit = samples[96_000..96_000 + BLOCK].to_vec();
    assert_eq!(
        project(&owner, 0, 618_000, &hit),
        NO_POSITION,
        "一块 content 只是候选"
    );
    assert_eq!(anchor_source(&owner), None);
    assert_eq!(candidate_blocks(&owner), 1);
    // 下一块没有沿同一个零点续上（现场：假匹配的下一块相关只剩 0.45）。
    let miss = noise(BLOCK, 909);
    assert_eq!(project(&owner, BLOCK as i64, 618_000, &miss), NO_POSITION);
    assert_eq!(anchor_source(&owner), None, "一块 match 不得定稿");
    assert_eq!(candidate_blocks(&owner), 1, "NoMaterial 不清候选");
    assert_eq!(candidate_rejected(&owner), 0);
}

/// **序列级：Render As 从 0 起 —— hint==offset 的严格 Content 首块确认。**
#[test]
fn a_render_from_zero_with_a_matching_hint_confirms_on_the_first_content_block() {
    let (owner, samples) = fixture();
    let before = noise(BLOCK, 77);
    assert_eq!(project(&owner, 0, 0, &before), NO_POSITION);
    let first = samples[0..BLOCK].to_vec();
    assert_eq!(project(&owner, CLIP_START, 0, &first), CLIP_START);
    assert_eq!(anchor_source(&owner), Some(AnchorSource::Content));
    let second = samples[BLOCK..2 * BLOCK].to_vec();
    assert_eq!(
        project(&owner, CLIP_START + BLOCK as i64, 0, &second),
        CLIP_START + BLOCK as i64
    );
}

/// **Ambiguous 只是告警，不是否证**：Content 候选跨过它继续存活，下一块 Content 确认。
#[test]
fn a_content_candidate_survives_an_ambiguous_block() {
    let (owner, samples) = ambiguous_fixture();
    let hint = CLIP_START + RATE;
    // 取 probe 能稳定命中的 4-block 对齐段（测试素材的 coarse 搜索步长是 4 格）。
    let first = samples[4 * BLOCK..5 * BLOCK].to_vec();
    assert_eq!(project(&owner, 0, hint, &first), NO_POSITION);
    assert_eq!(candidate_blocks(&owner), 1);
    assert_eq!(candidate_zero(&owner), Some(CLIP_START + 4 * BLOCK as i64));
    let ambiguous = samples[0..BLOCK].to_vec();
    assert_eq!(project(&owner, 0, hint, &ambiguous), NO_POSITION);
    assert_eq!(anchor_source(&owner), None);
    assert_eq!(candidate_blocks(&owner), 1, "Ambiguous 不清候选");
    assert_eq!(
        candidate_zero(&owner),
        Some(CLIP_START + 4 * BLOCK as i64),
        "候选零点不得被 Ambiguous 改写"
    );
    assert!(ambiguous_seen(&owner) >= 1, "诊断必须记下 Ambiguous");
    let second = samples[8 * BLOCK..9 * BLOCK].to_vec();
    assert_eq!(
        project(&owner, 4 * BLOCK as i64, hint, &second),
        CLIP_START + 8 * BLOCK as i64,
        "Ambiguous 之后的同零点 Content 才能确认"
    );
    assert_eq!(anchor_source(&owner), Some(AnchorSource::Content));
    assert_eq!(confirm_latency(&owner), 4 * BLOCK as i64);
}

/// **无证据候选会过期**：不能永远挂着一个旧零点等待巧合确认。
#[test]
fn a_content_candidate_ages_out_without_evidence() {
    let (owner, samples) = fixture();
    let first = samples[0..BLOCK].to_vec();
    assert_eq!(project(&owner, 0, CURSOR, &first), NO_POSITION);
    assert_eq!(candidate_blocks(&owner), 1);
    for index in 1..=14_i64 {
        let miss = noise(BLOCK, 1_000 + index as u64);
        assert_eq!(
            project(&owner, index * BLOCK as i64, CURSOR, &miss),
            NO_POSITION
        );
    }
    assert_eq!(candidate_blocks(&owner), 0, "超过 grace 必须清候选");
    assert!(candidate_rejected(&owner) >= 1, "过期要计入拒绝");
}

/// **新的 Content 指向不同零点 ⇒ 替换旧候选**，不能把旧候选留成第二块支持。
#[test]
fn a_new_content_at_a_different_zero_replaces_the_candidate() {
    let (owner, samples) = fixture();
    let first = samples[0..BLOCK].to_vec();
    assert_eq!(project(&owner, 0, CURSOR, &first), NO_POSITION);
    assert_eq!(candidate_zero(&owner), Some(CLIP_START));
    let other = samples[0..BLOCK].to_vec();
    assert_eq!(project(&owner, BLOCK as i64, CURSOR, &other), NO_POSITION);
    assert_eq!(candidate_blocks(&owner), 1);
    assert_eq!(
        candidate_zero(&owner),
        Some(CLIP_START - BLOCK as i64),
        "候选必须换成新 Content 的零点"
    );
    assert_eq!(candidate_rejected(&owner), 1);
}

/// **严格 hint 快路径**：Content + 高 margin + offset==hint 可以首块确认。
#[test]
fn a_hint_corroborated_content_verdict_may_confirm_immediately() {
    let (owner, samples) = fixture();
    let playhead = CLIP_START + 2 * RATE;
    let start = (playhead - CLIP_START) as usize;
    let block = samples[start..start + BLOCK].to_vec();
    assert_eq!(project(&owner, 0, playhead, &block), playhead);
    assert_eq!(anchor_source(&owner), Some(AnchorSource::Content));
    assert_eq!(candidate_blocks(&owner), 0);
    assert_eq!(confirm_latency(&owner), 0);
    assert_eq!(content_candidates(&owner), 1);
}

/// **钉住域 Auto 永不产生 Playhead**，即使 Ambiguous 噪声反复出现。
#[test]
fn a_pinned_auto_feed_still_never_emits_playhead() {
    let (owner, samples) = ambiguous_fixture();
    let hint = CLIP_START + RATE;
    for index in 0..2_i64 {
        let block = samples[(index as usize) * BLOCK..(index as usize + 1) * BLOCK].to_vec();
        assert_eq!(
            project(&owner, index * BLOCK as i64, hint, &block),
            NO_POSITION
        );
        assert_ne!(anchor_source(&owner), Some(AnchorSource::Playhead));
    }
    assert_eq!(anchor_source(&owner), None);
}

/// **现场形状回放**：Ambiguous 前缀不建候选；真正的 Content 在 offset=0 时确认，
/// 且 anchor zero 必须是 0（不是 5.865 s 对应的假零点）。
#[test]
fn a_render_rejects_an_ambiguous_prefix_then_confirms_true_content_at_zero() {
    let mut left = noise(4 * RATE as usize, 41);
    let copy = left[0..2 * BLOCK].to_vec();
    left[96_000..96_000 + 2 * BLOCK].copy_from_slice(&copy);
    let (owner, samples) = fixture_at(left, 0);
    let ambiguous = samples[0..BLOCK].to_vec();
    assert_eq!(project(&owner, 0, 0, &ambiguous), NO_POSITION);
    assert_eq!(anchor_source(&owner), None);
    assert_eq!(candidate_blocks(&owner), 0, "Ambiguous 前缀不得建候选");
    assert!(ambiguous_seen(&owner) >= 1);
    // 真正的内容在工程 2*BLOCK；frames_before 也是 2*BLOCK ⇒ offset = 0 == hint。
    let true_content = samples[2 * BLOCK..3 * BLOCK].to_vec();
    assert_eq!(
        project(&owner, 2 * BLOCK as i64, 0, &true_content),
        2 * BLOCK as i64
    );
    assert_eq!(anchor_source(&owner), Some(AnchorSource::Content));
    assert_eq!(
        owner.streams[ProcessStream::Realtime.index()]
            .anchor_project_zero
            .load(Ordering::Acquire),
        0,
        "anchor zero 必须是真实内容位置 0，不能是假 Ambiguous 零点"
    );
    let diagnostics = owner.block_diagnostics_json(0);
    let stream = &diagnostics["streams"]["realtime"];
    assert_eq!(stream["anchor_ambiguous_seen"].as_u64(), Some(1));
    assert_eq!(stream["anchor_content_candidates"].as_u64(), Some(1));
    assert_eq!(stream["anchor_confirm_latency_frames"].as_i64(), Some(0));
}
