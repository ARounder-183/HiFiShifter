//! 播放记账：流位置、门控、块分割与输出放行，以及它自己的两个切片助手。
use super::host_clock::{ClockDomain, ClockInput};
use super::timebase::TimebaseKind;
use super::transport_session::{FeedKind, SessionInput, SessionPhase, TransportSession};
use super::*;

use hifishifter_capture::anchor_tracker::{
    self, AnchorProofAction, AnchorProofCandidate, AnchorProofTracker, AnchorRejectReason,
};

#[derive(Clone, Copy, Debug)]
enum ResolvedAnchor {
    Origin(hifishifter_capture::project_map::AnchorOrigin),
    Positional(hifishifter_capture::project_map::FeedAnchor),
}

impl ExtensionOwner {
    /// 取走"该重新合成一次"的意图（非音频线程调用；见 [`Self::render_wanted`]）。
    pub(crate) fn take_render_wanted(&self) -> bool {
        self.render_wanted.swap(false, Ordering::AcqRel)
    }

    /// 一次性诊断：有素材，但处理结果不是当前代次（非音频线程调用）。
    ///
    /// 【为什么需要它】"合成从来没被调度过"此前在界面上与"没有素材"共用同一个
    /// `passthrough` 读数，用户和我们都看不出区别。这条日志把结论直接写下来：
    /// 素材代次是多少、处理结果代次停在哪。合成成功后它自然不再出现。
    pub(crate) fn report_pending_synthesis_once(&self) {
        if !self.capture.has_material() {
            return;
        }
        let revision = self.capture.revision();
        let ready = self.capture_ready_revision.load(Ordering::Acquire);
        if ready == revision {
            return;
        }
        // 按代次去重：同一份素材只报一次。
        if self
            .pending_reported_revision
            .swap(revision, Ordering::AcqRel)
            == revision
        {
            return;
        }
        log::warn!(
            "[capture] material revision {revision} has no processed result yet \
             (last published revision {ready}); the render scheduler has not caught up"
        );
    }

    /// 记录本块的几何，并回答"位置流是否在推进"（音频线程，无锁无分配）。
    ///
    /// 【判据：块首变化，或同头块变长】块长由宿主决定（SDK 只承诺
    /// `numSamples <= maxSamplesPerBlock`），起播第一个块可以很大，也可以与停播块
    /// 同头。因此：
    ///
    ///   * 块首移动 ⇒ 时间轴在走（seek / 循环回卷也算，代价是至多一块瞬态）；
    ///
    ///   * 块首没动但块变长 ⇒ 起播给了更大的块，也是在走；
    ///
    ///   * 块首没动且块不变长/变短 ⇒ 钉住/重复（或宿主在停播时缩小了块）。
    ///
    /// 【为什么不比较块尾/历史高水位】那会让停播/预渲染留下的旧位置把起播块
    /// 压住：播放头还没越过旧块尾时，每一块都被判成"没前进"（用户报障：开头约
    /// 0.7 秒静音/卡顿）。当前块与上一块的关系不会跨停播残留。
    ///
    /// 【首块】`flow == true`（本流第一次出现）。门控允许它出音一次；重复抑制由
    /// [`Self::rt_last_emitted`] 负责，不再靠“首块保守静音”。
    #[cfg(test)]
    pub(crate) fn note_block_position(&self, start: i64, frames: usize) -> bool {
        self.note_stream_position(ProcessStream::Realtime, start, frames)
            .0
    }

    /// 只更新**本流**的几何并回答 `(flow, had_previous)`。
    ///
    /// 【为什么必须带 stream】`kPrefetch` 与 `kRealtime` 的位置节奏不同；跨流比较
    /// 会让 prefetch 的移动给实时块的重复投递作“在前进”的伪证。
    #[cfg(test)]
    pub(crate) fn note_stream_position(
        &self,
        stream: ProcessStream,
        start: i64,
        frames: usize,
    ) -> (bool, bool) {
        let block = self.note_stream_geometry(
            stream,
            start,
            frames,
            48_000.0,
            StreamTime::default(),
            false,
            false,
            // 【这个入口没有 transport 状态】它只回答"这一块的几何形状变了没有"
            // （`(flow, had_previous)`），调用点全在测试里。没有 `ProcessContext`
            // 就没有 `kPlaying`，取"transport 在走"是与它原有契约一致的假设 ——
            // 生产路径走 `note_stream_block`，那里的 `playing` 来自真实上下文。
            true,
        );
        (block.phase != TransportPhase::Resting, block.had_previous)
    }

    /// 生产入口：从完整 `ProcessContext` 计算有效位置与相位。
    #[cfg(test)]
    pub(super) fn note_stream_block(
        &self,
        stream: ProcessStream,
        context: impl Into<crate::block_context::BlockContext>,
        frames: usize,
        playing_rising: bool,
        recording_rising: bool,
    ) -> StreamBlock {
        // 旧测试入口模拟的是"宿主在走"，没有播放位；生产路径走 `_at`，不受这里影响。
        // 给测试上下文补上播放位，保持原有 3 秒计数器语义。
        let mut forced: crate::block_context::BlockContext = context.into();
        forced.playing = true;
        self.note_stream_block_at(
            stream,
            forced,
            frames,
            playing_rising,
            recording_rising,
            None,
        )
    }

    /// 与 note_stream_block 相同，但允许调用方给出**本地有效位置**（离线 cursor）。
    #[cfg(test)]
    pub(super) fn note_stream_block_at(
        &self,
        stream: ProcessStream,
        context: impl Into<crate::block_context::BlockContext>,
        frames: usize,
        playing_rising: bool,
        recording_rising: bool,
        effective_position: Option<i64>,
    ) -> StreamBlock {
        self.note_stream_block_at_probed(
            stream,
            context,
            frames,
            playing_rising,
            recording_rising,
            effective_position,
            None,
        )
    }

    /// 与 [`Self::note_stream_block_at`] 相同，但把**这一块的样本**一起交出去。
    ///
    /// 【为什么单独一个入口】`probe` 是位置证明的输入，而它只有一条生产路径
    /// （`capture_observe_block`）能提供 —— 测试与离线 pass 都没有。把它做成必填参数会
    /// 让五个测试调用点各自写一个 `None`，而那个 `None` 在将来某一次改签名时会被静默
    /// 抄成生产路径的值。
    #[allow(clippy::too_many_arguments)]
    pub(super) fn note_stream_block_at_probed(
        &self,
        stream: ProcessStream,
        context: impl Into<crate::block_context::BlockContext>,
        frames: usize,
        playing_rising: bool,
        recording_rising: bool,
        effective_position: Option<i64>,
        probe: Option<hifishifter_capture::anchor_proof::ProbeBlock<'_>>,
    ) -> StreamBlock {
        let context = context.into();
        let rate = if context.sample_rate.is_finite() && context.sample_rate > 0.0 {
            context.sample_rate
        } else {
            self.setup_sample_rate()
        };
        self.note_stream_geometry_probed(
            stream,
            effective_position.unwrap_or(context.project_time_samples),
            frames,
            rate,
            StreamTime::from_context(&context),
            playing_rising,
            recording_rising,
            // kPlaying 是 SDK 对"transport 是否在走"的权威回答，与位置、采样率、
            // 样本同属**同一个块**。计数器的推进权必须以它为准（见 may_advance）。
            context.playing,
            probe,
        )
    }

    /// 处理 pass（离线 / 冻结预览）的流块：位置完全来自 pass 的本地 cursor。
    ///
    /// 【为什么不能走 HostClock】处理 pass 的“时间”不是宿主传输时间：mode=0 预览的
    /// projectTimeSamples 是固定的工程光标，mode=2 的更是渲染进度。让 HostClock
    /// 参与只会把 cursor 与宿主读数搅在一起。
    pub(super) fn note_processing_block(
        &self,
        stream: ProcessStream,
        context: impl Into<crate::block_context::BlockContext>,
        frames: usize,
        processing: ProcessingBlock,
    ) -> StreamBlock {
        let context = context.into();
        let offline = processing.kind == ProcessingKind::Offline;
        let timebase = if offline {
            TimebaseKind::OfflineLocal
        } else {
            TimebaseKind::PreviewLocal
        };
        // 【处理 pass 也必须推进本流的几何】旧实现直接构造 StreamBlock，不更新
        // StreamGeometry 的 pass / session_phase / last_position：读游标跳变判据仍拿
        // 实时流的 pass 比较，预览确认时的 raw→cursor 跳变只能靠 force_declick 兜，
        // 而 `latch_rung` 的 pass 不前进，预览 pass 切换时旧档位可能继续。
        let geometry = &self.streams[stream.index()];
        if processing.new_pass {
            geometry.pass.fetch_add(1, Ordering::AcqRel);
        }
        let end = processing.local_start.saturating_add(frames as i64);
        let frames32 = u32::try_from(frames).unwrap_or(u32::MAX);
        geometry.seen.store(true, Ordering::Release);
        geometry
            .last_start
            .store(processing.local_start, Ordering::Release);
        geometry.last_frames.store(frames32, Ordering::Release);
        geometry.last_end.store(end, Ordering::Release);
        geometry
            .last_position
            .store(processing.local_start, Ordering::Release);
        geometry
            .last_raw_start
            .store(context.project_time_samples, Ordering::Release);
        geometry
            .timebase_kind
            .store(timebase.code(), Ordering::Release);
        geometry.timebase_offset.store(0, Ordering::Release);
        geometry
            .session_epoch
            .store(processing.pass_id, Ordering::Release);
        geometry.session_phase.store(
            if offline {
                SessionPhase::OfflineRolling.code()
            } else {
                SessionPhase::Rolling.code()
            },
            Ordering::Release,
        );
        geometry.session_frames.store(
            geometry
                .session_frames
                .load(Ordering::Acquire)
                .saturating_add(frames as u64),
            Ordering::Release,
        );
        StreamBlock {
            position: processing.local_start,
            // 【处理 pass 的位置只有一个域】离线 / 冻结预览的 cursor 本来就是这条 pass
            // 自己的本地时间轴，读快照用的就是它 —— 这里没有"磁带 vs 工程"之分。
            project_position: processing.local_start,
            project_position_valid: true,
            anchor_absence: AnchorAbsence::None,
            raw_start: context.project_time_samples,
            phase: if processing.new_pass {
                TransportPhase::Start
            } else {
                TransportPhase::Rolling
            },
            had_previous: !processing.new_pass,
            cycle_wrap: false,
            new_pass: processing.new_pass,
            activity_moving: true,
            resync: false,
            resync_limit_frames: 0,
            preceding_silent_frames: 0,
            counted: true,
            discard_pre_roll: false,
            start_window: false,
            repeated_nonzero: false,
            position_source: if offline {
                PositionSource::Offline
            } else {
                PositionSource::Preview
            },
            epoch: processing.pass_id,
            transport_active: true,
            new_epoch: processing.new_pass,
            rebase_frames: processing.rebase_frames,
            prune_before: 0,
            // 预览 cursor 是本 pass 的本地时间轴，从第一块起就可信。
            position_trusted: true,
            // 预览/离线 pass 没有"喂入领先播放头"的形状：位置就是发布位置。
            playhead_offset: 0,
            publish_deferred: false,
            transport_generation: self.transport_generation.load(Ordering::Acquire),
            preview: !offline,
            timebase,
        }
    }

    /// 与 [`Self::note_stream_geometry_probed`] 相同，但不给样本。
    ///
    /// 【为什么只在测试构建里存在】生产路径只有 `capture_observe_block` 一条，而它永远
    /// 带着样本。留一个非测试的 `None` 版本等于给下一个人一个「忘传样本也能编译」的
    /// 入口 —— 那个入口在产物上的表现是「位置证明永远不跑」，与「跑过但没找到」同形。
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn note_stream_geometry(
        &self,
        stream: ProcessStream,
        raw_start: i64,
        frames: usize,
        rate: f64,
        time: StreamTime,
        playing_rising: bool,
        recording_rising: bool,
        playing: bool,
    ) -> StreamBlock {
        self.note_stream_geometry_probed(
            stream,
            raw_start,
            frames,
            rate,
            time,
            playing_rising,
            recording_rising,
            playing,
            None,
        )
    }
    /// 每流几何 + 有效位置 + 相位。音频线程调用：只读写原子，不分配。
    ///
    /// # 三条规则（没有第四条，也没有任何预算）
    ///
    /// ```text
    /// A  锚定：!had / playing_rising / recording_rising / cycle_wrap
    ///         ⇒ domain_offset = 0，anchor = raw_start，counted_run = 0
    /// B  续数：宿主没报新位置（raw_start == last_raw）
    ///         ⇒ position = anchor + 已送来的帧数（**无上限**）
    ///            （若 continuousTimeSamples / projectTimeMusic 在前进，优先用它们）
    /// C  对账：宿主报了新位置（raw_start != last_raw）
    ///         ⇒ position = raw_start + domain_offset（宿主永远赢，永不"纠正"它）
    ///            差值交给捕获侧：落在 counted_run 之内 ⇒ 记账纠正；
    ///            之外 ⇒ 时间基切换（首段平移）或真 seek（另起一段）
    /// ```
    ///
    /// # 位置倒退为什么不再一律是新 pass
    ///
    /// 「位置倒退」有两种成因，处置完全相反：
    ///
    ///   * 用户 seek / 循环回卷 —— 必须另起一段（新内容）；
    ///   * 宿主改了**时间基**（VEGAS 的 Event 级 FX：起播窗口报绝对工程位置，窗口
    ///     结束后改报事件相对位置）—— 音频是连续的，另起一段会把一段连续演奏劈成
    ///     两段，时间线上于是出现"前 0.6 s 在 31 秒开外、其余在 0"的断层。
    ///
    /// 区分它们需要的不是位置，而是"计数器在本 pass 里有没有权威"：`counted_run > 0`
    /// 说明宿主**有一段时间没报位置**，那么它现在报的这个数与旧读数**不同域**，
    /// 不可比较。此时保留音频连续性，并记下两域之差（`domain_offset`）。
    /// `counted_run == 0` 说明宿主一直在报位置，倒退只能是 seek。
    ///
    /// # 为什么删掉了 1.5 s 容差与"锁存偏移"
    ///
    /// 旧实现把"宿主报的位置比我们的累积时钟落后不超过 `POSITION_DRIFT_TOLERANCE_SEC`"
    /// 判成"宿主读数滞后"，于是继续用累积时钟，并把差值**锁存**下来供后续每一块复用。
    ///
    /// 用户回到起点再播 0.7 s 时，那个差恰好是 −0.7 s —— **在容差之内** ⇒ 位置被强制成
    /// "上一遍末尾 + 块长"，整遍内容偏移一个循环长度；而且锁存一生效，`offset_valid`
    /// 就再也不清（只有新起播/循环/一次 >250 ms 的跳变能清它），于是**整场会话**都走
    /// 这条路。这就是用户说的"反复播放 0.7 s，内容完全与它应该输出的对不上"。
    ///
    /// 教训是结构性的：**只要存在两只钟，就必须有一个仲裁，而任何仲裁都会在某一种
    /// 真实操作上判错**。所以这里不仲裁 —— 宿主报了，就听宿主的（R3）；宿主没报，
    /// 才按帧数接着数（R2），而那个数**可核对**：宿主下次报位置时 R3 立刻接管，
    /// 差值记进 `jumps` 并交给捕获侧做记账纠正（桥接/裁剪），不会变成 seek。
    ///
    /// # 为什么 R2 仍然必须存在
    ///
    /// 实测 VEGAS 在 Capture 播放期间会让 `projectTimeSamples` 停住不动。那时
    /// "每块前进 frames"是唯一自洽的换算 —— 它是合法记账，不是猜测。把它删掉不会让
    /// 宿主变好，只会让 take 变成一大片洞。
    ///
    /// 【`probe` 只有一条生产路径能给】`capture_observe_block` 手上才有这一块的样本；
    /// 其余入口（离线 pass、测试）传 `None`，那时行为与第七轮逐字相同。
    #[allow(clippy::too_many_arguments)]
    pub(super) fn note_stream_geometry_probed(
        &self,
        stream: ProcessStream,
        raw_start: i64,
        frames: usize,
        rate: f64,
        time: StreamTime,
        playing_rising: bool,
        recording_rising: bool,
        playing: bool,
        probe: Option<hifishifter_capture::anchor_proof::ProbeBlock<'_>>,
    ) -> StreamBlock {
        let geometry = &self.streams[stream.index()];
        geometry.blocks.fetch_add(1, Ordering::Relaxed);
        let had = geometry.seen.load(Ordering::Acquire);
        let rate = if rate.is_finite() && rate > 0.0 {
            rate
        } else {
            48_000.0
        };
        let pre_roll_cap = (rate * PRE_ROLL_CAP_SEC).round().max(1.0) as u64;
        if frames == 0 {
            // 零帧块是参数 flush，不代表时间轴在走。
            return StreamBlock {
                position: raw_start,
                // 零帧块不读快照也不发布播放头：工程位置就是它报的那一个。
                project_position: raw_start,
                project_position_valid: true,
                anchor_absence: AnchorAbsence::None,
                raw_start,
                phase: if had {
                    TransportPhase::Resting
                } else {
                    TransportPhase::Start
                },
                had_previous: had,
                cycle_wrap: false,
                new_pass: false,
                activity_moving: false,
                resync: false,
                resync_limit_frames: 0,
                preceding_silent_frames: geometry.trailing_silent_frames.load(Ordering::Acquire),
                counted: false,
                discard_pre_roll: false,
                start_window: false,
                repeated_nonzero: false,
                // 零帧块不写任何样本，位置来源对它没有意义；沿用上一块的结论即可。
                position_source: PositionSource::from_code(
                    geometry.last_source.load(Ordering::Acquire),
                )
                .unwrap_or(PositionSource::Project),
                epoch: geometry.session_epoch.load(Ordering::Acquire),
                transport_active: false,
                new_epoch: false,
                rebase_frames: 0,
                prune_before: 0,
                // 零帧块不写样本：位置也不该发布（否则一次参数 flush 会把光标推到 raw）。
                position_trusted: false,
                playhead_offset: geometry.playhead_offset.load(Ordering::Acquire),
                publish_deferred: true,
                transport_generation: self.transport_generation.load(Ordering::Acquire),
                preview: false,
                timebase: TimebaseKind::from_code(geometry.timebase_kind.load(Ordering::Acquire))
                    .unwrap_or(TimebaseKind::Unknown),
            };
        }
        let frames32 = u32::try_from(frames).unwrap_or(u32::MAX);

        let last_position = geometry.last_position.load(Ordering::Acquire);
        let last_raw = geometry.last_raw_start.load(Ordering::Acquire);
        let last_continuous = geometry.last_continuous.load(Ordering::Acquire);
        let last_music = f64::from_bits(geometry.last_music_bits.load(Ordering::Acquire));
        // 【读后未用】它此前参与 resync 的旁证判定；判据换成 `advance_before` 之后
        // 只剩诊断读数。保留加载会让"这块的来源是什么"永远可见（trace/ring 还在读），
        // 但本函数不再引用 —— 前缀下划线以免未用告警。
        let _last_source = PositionSource::from_code(geometry.last_source.load(Ordering::Acquire))
            .unwrap_or(PositionSource::Project);
        let anchor_before = geometry.anchor.load(Ordering::Acquire);
        let advance_before = geometry.frames_since_anchor.load(Ordering::Acquire);
        // 【为什么先读再判】`resync_limit_frames` 的语义是"计数器**可能**错过的范围"，
        // 必须用本块处理**之前**的累积值；本块一写就被清零了。
        // 【为什么是 `counted_run` 而不是"自锚点以来送来的帧数"】后者在任何连续播放里
        // 都等于块长，于是"计数器可能错过多少"退化成"一块" —— 一个与事实无关的常数。
        // `counted_run` 只数**位置真的由计数器给出**的帧。
        let counted_before = geometry.counted_run.load(Ordering::Acquire);

        // 【循环回卷】只有循环播放才有"回卷"这个形状：块首回退，或块首不变而时间前进。
        let cycle_wrap = if time.cycle_active {
            let continuous_advanced = time
                .continuous
                .is_some_and(|continuous| continuous > last_continuous);
            let music_wrapped = time.music.is_some_and(|music| music + 1e-9 < last_music);
            let music_boundary = time.cycle_valid
                && time.continuous.is_none()
                && time.music.is_some_and(|music| {
                    music <= time.cycle_start_music + 1e-6
                        && last_music >= time.cycle_end_music - 1e-6
                });
            had && (raw_start < last_raw
                || (raw_start == last_raw
                    && (continuous_advanced || music_wrapped || music_boundary)))
        } else {
            false
        };

        let host_rewound = had && raw_start < last_raw;
        let host_moved = had && raw_start != last_raw;
        let session_frames_before = geometry.session_frames.load(Ordering::Acquire);
        let is_offline = stream == ProcessStream::Offline;
        let phase_before = SessionPhase::from_code(geometry.session_phase.load(Ordering::Acquire))
            .unwrap_or_default();
        // 【HostClock 先于 TransportSession】域切换必须赶在“新会话”判定之前，
        // 否则 VEGAS Event FX 在 kPlaying 上升沿上的切换会被当成新会话而跳过。
        // 这里用 TransportSession 即将做出的同一判据预测 new_epoch，只用于让
        // HostClock 区分“同一 Starting 会话里的上升沿”和“从 Paused/Stopped 起播”。
        let expected_new_epoch = (playing
            && matches!(
                phase_before,
                SessionPhase::Idle | SessionPhase::Paused | SessionPhase::Stopped
            ))
            || (!playing
                && (playing_rising || recording_rising)
                && phase_before != SessionPhase::Starting);
        // 【本次 take 的第一个有权块必须在 HostClock 之前、用 raw 记录】
        // 它是 Event 域切换唯一可靠的绝对起点（choose_origin）；晚一步记录，
        // HostClock 处理首块时看不到它；用 block.start（有效位置）则会在 R2 记账
        // 推进过的块上得到错的 origin。
        let transport_start = playing || playing_rising || recording_rising || !had;
        // 【只在还没记到时写】预览 pass 会先更新几何（had=true），但捕获侧仍需要
        // 第一个有权块的 raw 作为 Event 起点；用捕获存储自己的“未知”状态判断。
        if self.capture().is_armed()
            && transport_start
            && self.capture().capture_origin_raw().is_none()
        {
            self.capture().note_capture_origin(raw_start);
        }
        let mut clock_state = geometry.load_clock_state();
        let clock = clock_state.observe(ClockInput {
            raw_start,
            frames,
            rate,
            playing,
            playing_rising,
            recording_rising,
            cycle_active: time.cycle_active,
            cycle_wrap,
            continuity: geometry.boundary_continuity(),
            had_previous: had,
            session_phase: phase_before,
            session_frames: clock_state.session_frames,
            session_new_epoch: expected_new_epoch,
            capture_origin_raw: self.capture().capture_origin_raw(),
            persisted_event_origin: self.event_origin_samples(),
            music: time.music,
            tempo: time.tempo,
            capture_armed: self.capture().is_armed(),
            transport_start,
        });
        if let Some(origin) = clock.event_origin {
            // 一次确认过的域切换（switched + Event）比“从持久化状态恢复”更可信。
            let confidence = if clock.switched && clock.domain.is_event() {
                2
            } else {
                1
            };
            self.note_event_origin(origin, confidence);
        }
        let mut session = TransportSession {
            epoch: geometry.session_epoch.load(Ordering::Acquire),
            phase: phase_before,
            session_frames: session_frames_before,
            last_playing: geometry.last_playing.load(Ordering::Acquire),
            max_start_window_frames: pre_roll_cap,
            // 【这三格必须跨块存活】它们回答的是"这条喂入流从哪一刻开始、走到了哪"，
            // 而每次调用都会重建一个 `TransportSession`。放在几何里而不是 `self` 上，
            // 是因为它本来就是**每条流**的属性（realtime 与 prefetch 的节奏不同）。
            feed: FeedKind::from_code(geometry.feed.load(Ordering::Acquire)),
            window_spent: geometry.window_spent.load(Ordering::Acquire),
            pinned_signal_frames: geometry.pinned_signal_frames.load(Ordering::Acquire),
            // 【喂入流自己的走带位置也要跨块】见 `TapeCursor`。它和上面三格同一理由：
            // 本结构体每块重建，几何才是它真正的家。
            tape: hifishifter_capture::transport::TapeCursor {
                frames: geometry.feed_frames_total.load(Ordering::Acquire),
                first_raw: geometry.feed_first_raw.load(Ordering::Acquire),
            },
        };
        // 【首块起播容差的唯一正证据】见下面 `playing_rising` 的说明：只有本块真的
        // 有信号，才允许“kPlaying 滞后”的宿主在第一块上打开有界起点窗口。
        let audio_evidence = !geometry.last_block_silent.load(Ordering::Acquire);
        // 【停播重复投递的判据先于窗口合成】同一条事实在下面还有一处读（块级诊断）；
        // 窗口合成必须先问它，否则 FL Studio 式的"停播反复送同一份非零内容"会逐块
        // 重开起点窗口。
        let silent = geometry.last_block_silent.load(Ordering::Acquire);
        let repeated_nonzero = geometry.unchanged_run.load(Ordering::Acquire) > 0 && !silent;
        // 【kPlaying 滞后不止发生在首块】VEGAS 的 Capture 起播窗口实测延续 ~0.66 s：
        // 音频按块长流入、raw 钉在播放头、kPlaying 迟迟不置位。`!had` 只覆盖流几何
        // 重置后的第一块（现场 2026-11-22 take 3：武装块先到 ⇒ `had=true` ⇒ 整个窗口
        // 一次都没开 ⇒ 32768 帧真实内容全部门控丢弃，take 只剩旗标升起后的正文）。
        // 所以除了首块，还允许"武装且有内容"的块重开窗口：内容非静音 + 非重复投递
        // （排除 FL Studio 形状）+ 传输会话已收口（Idle/Paused/Stopped，排除正在播放
        // 中的波动）。窗口本身有 1 s 上限，误开的代价有界。
        //
        // 【为什么要求武装或有素材】停播状态下"有内容的块"还有一种完全不同的成因：
        // 输入监听（宿主没播，FX 实时返回输入）。监听时位置**不该**前进 —— 冻结才是
        // 正确的。武装（用户正在录）或有素材（捕获模式回放监听宿主的起播）才有理由
        // 把这段流动当作播放时间。
        // 【为什么 ARA 实例不参与】它的输出语义由 ARA 通路决定，捕获仲裁对它是
        // 无意义的；`log_capture_report` 早已用同一条守卫跳过它。
        // 【钉住流的身份要在这块判定**之前**读】`host_reset` 是 `observe` 的输入，
        // 而它必须被钉住流抑制（见下面的 `host_reset:` 实参）。
        let pinned_before =
            FeedKind::from_code(geometry.feed.load(Ordering::Acquire)) == FeedKind::Pinned;
        let stream_window_eligible = !playing
            && !is_offline
            && !self.is_bound()
            && audio_evidence
            && !repeated_nonzero
            && (self.capture().is_armed() || self.capture().has_material());
        let decision = session.observe(SessionInput {
            // 离线 pass 有自己的 cursor；它不需要 kPlaying 也必须在走。
            playing: playing || is_offline,
            // 【首块不再无条件伪造起播】此前 `!had && !playing` 会在**任何**宿主的第一
            // 块上合成一个起播上升沿，打开 1 秒的有界起点窗口。REAPER 等宿主停播时仍
            // 持续 process 固定光标处的**静音块**，而 `capture_start` 会重置流几何
            //（`had` 归零）⇒ 按下录制、宿主根本没播，那 1 秒静音就被逐块记成 take：
            // 界面上正是“捕获开始后立刻计时、到 1 s 自动停住”，take 里
            // `first_signal_at=none` / `pre_roll_frames≈48000`。
            //
            // 【唯一的正证据】“kPlaying 还来不及置位但音频已经在流动”只在**这一块真的
            // 有信号**时成立（VEGAS Event FX 预卷、VST3 起播窗口、prefetch 都是这种形
            // 状）。全静音块没有任何证据能把它与“宿主停播”区分开，因此不放行。
            // 真正起播时 kPlaying 会升起，`transport_active` 照常由 `playing` 打开 ——
            // 这次容差只影响“没播放”的那段，不会吞掉任何一帧真实音频。
            playing_rising: playing_rising
                || recording_rising
                || (!had && !playing && !is_offline && audio_evidence)
                || (stream_window_eligible
                    && matches!(
                        phase_before,
                        SessionPhase::Idle | SessionPhase::Paused | SessionPhase::Stopped
                    )),
            recording_rising,
            // 域切换不是 seek：不能让它触发 host_reset 的新 epoch。
            // 【钉住流里也没有 seek】它没有宿主位置可言，raw 的抖动只是宿主自己的记账。
            host_reset: host_rewound && !clock.switched && !pinned_before,
            offline: is_offline,
            frames: frames32,
            // 【钉住 = 宿主这一块报的位置与上一块相同】它不是"宿主在走"的反证，
            // 而是"宿主没在报"的正证 —— 提级成喂入流的判据之一。
            // 开关见 `hifishifter_capture::transport::pinned_feed_enabled`（`HFS_PINNED_FEED=0`
            // 一键退回旧行为）。
            pinned: had
                && raw_start == last_raw
                && hifishifter_capture::transport::pinned_feed_enabled(),
            // 【有信号 = 内容彼此不同且非静音】停播反复投递同一份缓冲（FL Studio 形状）
            // 在这一位上恒为假，于是它永远不会被误认成时间轴。
            signal: !silent && !repeated_nonzero,
            // 【录制中绝不发明时间】录制的时间只能来自宿主。
            armed: self.capture().is_armed(),
            // 【喂入域的起点要用它记一次诊断】见 `FeedTimeline::first_raw`。
            raw_start,
            had_previous: had,
        });
        // 【这三格必须写回】它们跨块存活（见上面 `TransportSession` 的构造）。
        geometry
            .window_spent
            .store(session.window_spent, Ordering::Release);
        geometry
            .pinned_signal_frames
            .store(session.pinned_signal_frames, Ordering::Release);
        geometry
            .feed_frames_total
            .store(session.tape.frames, Ordering::Release);
        geometry
            .feed_first_raw
            .store(session.tape.first_raw, Ordering::Release);
        geometry
            .feed_promoted
            .store(session.feed == FeedKind::Pinned, Ordering::Release);
        // 【预览候选也算有权推进】候选期间宿主 kPlaying=0，但它送来的正是预览
        // 要录的音频；不把候选算进来，起播窗口一过位置就冻结，预览只剩 1 秒。
        let preview_candidate = self.processing_pass.phase() == PreviewPhase::Candidate;
        let transport_active =
            decision.transport_active || playing || is_offline || preview_candidate;
        let new_epoch = decision.new_epoch;
        let start_window_open = decision.start_window_open;
        // A：新一次播放。域切换不是新 pass；真 seek / 新 epoch / 循环回卷才是。
        // 【Starting 里的上升沿不是新 pass】那是 pre-roll -> 正文；从 Rolling 里的
        // 上升沿则是新一次起播（宿主可能没有先送 kPlaying=0 的块）。
        // 【域切换不是新 pass】VEGAS Event FX 的 kPlaying 上升沿同时是域切换；
        // 把它当新 pass 会把一条连续演奏切成两段（第一段留在绝对域）。
        let playing_edge_new_pass = playing_rising
            && phase_before != SessionPhase::Starting
            && !clock.switched
            // 【钉住的喂入流里没有"起播"这回事】这一位可能来自宿主，也可能来自我们
            // 自己合成的容差上升沿。只要宿主在喂一条钉住的时间轴，它就不许把连续音频
            // 切成两遍 —— 现场正是每 1.024 s 切一次。真正的 kPlaying 升起会让
            // `playing=true`，那时 feed 已经被规则 1 复位成 Transport，不会被这一条挡住。
            && decision.feed == FeedKind::Transport;
        // 【钉住喂入流有自己的时间轴】它的位置不来自宿主读数，而来自这条流已经喂进来的
        // 帧数。候选块也算 —— 否则前 0.5 s 会留在 raw 域里，接缝处出现一个洞。
        let feed_local = decision.feed == FeedKind::Pinned || decision.candidate;
        // 【一次喂入流只有一个 pass】钉住流里"新一遍"这个概念不成立：宿主只是在按块
        // 交付一条连续内容。允许 seek / 循环 / 上升沿在这里宣布新 pass，就会把同一条
        // 时间轴切成几段（现场 31 次"每 1.024 s 重来一遍"正是这样来的）。
        let new_pass = if feed_local {
            !had
        } else {
            new_epoch || clock.seek || cycle_wrap || playing_edge_new_pass
        };
        // 【这一遍是被哪一闸宣布的】四个候选闸各一位。没有这一位，现场只能靠把产物
        // 切块算互相关来猜是哪一闸 —— 本轮就是这么查出问题的，不该让下一个人再走一遍。
        let pass_reason = if new_epoch {
            Some(PassReason::Epoch)
        } else if clock.seek {
            Some(PassReason::Seek)
        } else if cycle_wrap {
            Some(PassReason::Cycle)
        } else if playing_edge_new_pass {
            Some(PassReason::Edge)
        } else {
            None
        };

        let time_base_switch = clock.switched;
        let rebase_frames = clock.rebase_frames;
        let timebase_after = timebase_of(clock.domain);

        // 本块位置的"锚 + 偏移"。R1/R3 时锚就是宿主刚报的值、偏移为 0；
        // R2 时锚保持不动、偏移是已送来的帧数。两条路径因此共用同一句
        // `anchor + advance`，不存在"两个域"。
        let (anchor, advance) = if new_pass || host_moved || time_base_switch {
            (clock.local_start, 0_u64)
        } else {
            (anchor_before, advance_before)
        };

        // 【停播重复投递的判据】同一份**非零**内容逐块重复 ⇒ 宿主在停播时反复送同一
        // 段缓冲，那不是播放时间。它与 VEGAS 起播窗口的区分点是内容：窗口送的是静音，
        // FL Studio 停播送的是同一份非零内容。（`silent` / `repeated_nonzero` 已在
        // 会话判定之前读出 —— 见 `stream_window_eligible` —— 此处直接复用。）

        let mut position = clock.local_start;
        let mut source = if time.cycle_active {
            PositionSource::Cycle
        } else {
            PositionSource::Project
        };
        let mut counted = false;

        if !transport_active {
            // 【冻结】kPlaying=0 且不在有界起点窗口里：位置不得前进。宿主在停播时
            // 仍会送块，甚至送变化的内容/静音；那些都不是播放时间。位置取最后
            // 一个真实位置，而不是宿主此刻报的读数（VEGAS 停播时会报远处假位置）。
            if had {
                position = last_position;
            }
            geometry.counted_run.store(0, Ordering::Release);
            geometry.frames_since_anchor.store(0, Ordering::Release);
        } else if new_pass || host_moved || time_base_switch {
            // A / C：宿主给了位置，它就是权威。
            if host_moved && !new_pass && !time_base_switch {
                let expected = anchor_before.saturating_add(advance_before as i64);
                let jump = raw_start.saturating_sub(expected);
                if jump != 0 {
                    geometry.jumps.fetch_add(1, Ordering::Relaxed);
                    geometry.last_jump.store(jump, Ordering::Release);
                }
            }
            if new_pass {
                // A：新一次播放 / 真 seek。宿主的域重新成为权威；若 HostClock 已经
                // 解析出 Event 域（例如从组件 state 恢复的 origin），直接采用它的映射。
                geometry.domain_offset.store(0, Ordering::Release);
                geometry.counted_run.store(0, Ordering::Release);
                geometry
                    .timebase_kind
                    .store(timebase_after.code(), Ordering::Release);
                geometry
                    .timebase_offset
                    .store(clock.timebase_offset, Ordering::Release);
                position = if new_epoch || playing_edge_new_pass || cycle_wrap {
                    // 新一次演奏 / 循环回卷：宿主的原始读数重新成为权威（R2 的
                    // “上一块终点”属于上一遍，不能拿来当起点）。
                    raw_start.saturating_add(clock.timebase_offset)
                } else {
                    clock.local_start
                };
                geometry.pass.fetch_add(1, Ordering::Relaxed);
                // 【两个读数】`pass_reason` 回答"为什么"，`pass_rewinds` 回答"有没有
                // 把位置拉回去"。后者补的是 `clock_rewinds` 的洞：那一位带
                // `&& !new_pass`，于是"每一遍都重锚回同一个点"在旧读数里完全不可见。
                let reason = pass_reason.unwrap_or(PassReason::Reset);
                geometry.pass_reason.store(reason.code(), Ordering::Release);
                if had && position < last_position {
                    geometry.pass_rewinds.fetch_add(1, Ordering::Relaxed);
                }
                // 【音频线程零日志】这一行此前是**实时线程**上的 `log::debug!`：
                // 它要取日志的全局互斥锁，`speed` 那一段还要 `format!` 分配 —— 而
                // VST3 边界测试把"process 期间零分配"钉成了不变量。一次不可预测的
                // 阻塞就是一次爆音 / 丢帧，而这条行描述的是**正常**的换遍。
                //
                // 现在音频线程只做几次 store，由宿主节拍拼成同一行（见
                // `ExtensionOwner::report_capture_passes`）。读到的仍然是逐遍的
                // 原始读数，只是晚了一拍。
                geometry.pass_raw.store(raw_start, Ordering::Release);
                geometry.pass_local.store(position, Ordering::Release);
                geometry.pass_frames.store(frames as u32, Ordering::Release);
                geometry
                    .pass_kind
                    .store(self.processing_pass.pass_kind().code(), Ordering::Release);
            } else if time_base_switch {
                // 【时间基切换：把整条流挪到新域里】不是 seek，不能新开段。
                geometry
                    .timebase_kind
                    .store(timebase_after.code(), Ordering::Release);
                geometry
                    .timebase_offset
                    .store(clock.timebase_offset, Ordering::Release);
                position = clock.local_start;
                geometry.last_rebase.store(rebase_frames, Ordering::Release);
                geometry.rebase_count.fetch_add(1, Ordering::Relaxed);
                geometry.counted_run.store(0, Ordering::Release);
                geometry.position_resyncs.fetch_add(1, Ordering::Relaxed);
                self.position_resyncs.fetch_add(1, Ordering::Relaxed);
            } else {
                // C：宿主报了新位置（同域）。
                position = clock.local_start;
                geometry.counted_run.store(0, Ordering::Release);
            }
            geometry.anchor.store(position, Ordering::Release);
            geometry.continuous_anchor.store(
                time.continuous.unwrap_or(last_continuous),
                Ordering::Release,
            );
            geometry.music_anchor.store(
                time.music.unwrap_or(last_music).to_bits(),
                Ordering::Release,
            );
            geometry
                .frames_since_anchor
                .store(frames as u64, Ordering::Release);
        } else {
            // B：宿主没报新位置。用最好的宿主时钟，最后才是计数器（**无上限**）。
            let sane = (frames as i64).saturating_mul(4).max(64);
            let mut offset = advance as i64;
            let mut advanced = false;
            if !time.cycle_active {
                if let Some(continuous) = time.continuous {
                    let from_anchor = continuous
                        .saturating_sub(geometry.continuous_anchor.load(Ordering::Acquire));
                    let step = from_anchor.saturating_sub(offset);
                    if from_anchor >= 0 && step >= 0 && step <= sane {
                        offset = from_anchor;
                        position = anchor.saturating_add(from_anchor);
                        source = PositionSource::Continuous;
                        advanced = true;
                        self.continuous_used.fetch_add(1, Ordering::Relaxed);
                        geometry.continuous_used.fetch_add(1, Ordering::Relaxed);
                    }
                }
                if !advanced {
                    if let (Some(music), Some(tempo)) = (time.music, time.tempo) {
                        let anchor_music =
                            f64::from_bits(geometry.music_anchor.load(Ordering::Acquire));
                        let beats = music - anchor_music;
                        if beats > 0.0 {
                            let from_anchor = (beats * 60.0 / tempo * rate).round() as i64;
                            let step = from_anchor.saturating_sub(offset);
                            if step >= 0 && step <= sane {
                                offset = from_anchor;
                                position = anchor.saturating_add(from_anchor);
                                source = PositionSource::Music;
                                advanced = true;
                                self.music_used.fetch_add(1, Ordering::Relaxed);
                                geometry.music_used.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                }
            }
            if advanced {
                geometry.counted_run.store(0, Ordering::Release);
            } else if transport_active && geometry.flowing() {
                // 计数器：只在 transport_active 时才有权推进。停播块永远走不到这里。
                position = anchor.saturating_add(offset);
                counted = true;
                advanced = true;
                geometry.counted_blocks.fetch_add(1, Ordering::Relaxed);
                geometry
                    .counted_frames
                    .fetch_add(frames as u64, Ordering::Relaxed);
                geometry
                    .counted_run
                    .fetch_add(frames as u64, Ordering::Relaxed);
            }
            if !advanced {
                position = anchor;
                offset = 0;
                // 停播期间送来的帧不是播放时间；下一次真正流动时必须从当前锚点
                // 重新起算，而不是把停播时长一次性加到位置上。
                geometry.frames_since_anchor.store(0, Ordering::Release);
                geometry.counted_run.store(0, Ordering::Release);
            }
            geometry.frames_since_anchor.store(
                offset.saturating_add(frames as i64).max(0) as u64,
                Ordering::Release,
            );
        }

        // ── 钉住的喂入流：两个域，两个变量，永不互相赋值 ──────────────
        //
        // 【为什么必须在既有记账之后覆盖】上面那一段回答的是"宿主给了什么位置"，而
        // 钉住流的宿主**没有**给出位置：它要么把 raw 钉住不动，要么停在最后一次播放/
        // 停止的播放头（VEGAS Render As 实测 r3 = 893720 = 18.62 s）。它给出的只有
        // **内容顺序**。
        //
        // 【为什么是两个变量】"磁带走带位置"与"工程时间"是两个域。此前它们共用一个
        // `i64`，于是"喂入域的 0 是不是工程 0"只能靠一个环境变量回答 —— 而两个答案
        // 都是错的。现在：
        //
        //   * `position`（磁带记账域）= 本块之前喂进来的帧数，**永远从 0 起**；
        //   * `project_position`（工程域）= 由 `project_map` 从片段位置算出，
        //     没有映射时是 `NO_POSITION`（输出退回直通，UI 保持上一拍）。
        //
        // 【为什么锚点也要跟着写】`last_position` 是下一块判"续接 / 回退"的依据；
        // 留着 raw 会让每一块都被记成一次跳变（`clock_rewinds` 虚高，`pass_rewinds`
        // 也就看不出真相）。
        let mut project_position = position;
        // 【缺席的原因跟着位置一起走】见 [`AnchorAbsence`]：`project_position_valid`
        // 只说「有没有」，输出仲裁还要知道「为什么没有」才能决定这条日志的级别。
        let mut anchor_absence = AnchorAbsence::None;
        if feed_local {
            let tape_position = i64::try_from(decision.tape_frames_before).unwrap_or(i64::MAX);
            // 【`frames_before` 就是这一块的喂入域起点】`capture_observe_block` 交上来
            // 的 `ProbeBlock` 只知道样本，不知道它在喂入域的哪里；那个数只有这里知道
            // （它是 `TapeCursor` 在**本块之前**的计数）。
            let probe = probe.map(|probe| hifishifter_capture::anchor_proof::ProbeBlock {
                frames_before: tape_position,
                ..probe
            });
            project_position = self.project_position_for_stream_probed(
                stream,
                tape_position,
                session.tape.first_raw,
                raw_start,
                probe,
            );
            anchor_absence = AnchorAbsence::from_code(
                self.streams[stream.index()]
                    .anchor_absent
                    .load(Ordering::Acquire),
            );
            position = tape_position;
            geometry.anchor.store(position, Ordering::Release);
            geometry
                .frames_since_anchor
                .store(frames as u64, Ordering::Release);
        }

        // ── 前导静音（诊断 + 门控）────────────────────────────────────
        let mut preceding_silent_frames = geometry.trailing_silent_frames.load(Ordering::Acquire);
        let mut discard_pre_roll = false;
        // 【停播静音 vs 起播窗口静音】两者都是"全零块"，但只有后者是播放时间。
        //
        // 真正能区分它们的是**上升沿之前那一块在做什么**：
        //   * 起播窗口：宿主先送**静音**，内容出现时才把播放位置置 1；
        //   * 停播重复投递：宿主在**停播**状态下把同一段有内容的音频反复送。
        // 旧判据是"计数器已经累积超过一个窗口"—— 那是一个额度而不是事实（而且它在
        // 非实时预览 / 离线渲染里恒为真）。现在直接问上一块的 kPlaying。
        if (playing_rising || recording_rising)
            && !geometry.last_playing.load(Ordering::Acquire)
            && !silent
            && preceding_silent_frames > 0
        {
            preceding_silent_frames = 0;
            discard_pre_roll = true;
        }
        // 宿主没报新位置时，静音块才是"播放中的静音"；停播重复投递不累积。
        let pinned_since_last = !had || raw_start == last_raw;
        if silent && pinned_since_last {
            geometry.trailing_silent_frames.store(
                preceding_silent_frames
                    .saturating_add(frames as u64)
                    .min(pre_roll_cap),
                Ordering::Release,
            );
        } else if !silent {
            geometry.trailing_silent_frames.store(0, Ordering::Release);
        }

        // ── 相位 ──────────────────────────────────────────────────────
        let activity_moving = geometry.activity_moving();
        let phase = if !transport_active {
            geometry.same_start.fetch_add(1, Ordering::AcqRel);
            TransportPhase::Resting
        } else if !had {
            geometry.same_start.store(0, Ordering::Release);
            geometry.extension_used.store(false, Ordering::Release);
            TransportPhase::Start
        } else if cycle_wrap || position != last_position || activity_moving {
            // 【为什么音频在流动也算 Rolling】起播窗口里宿主可以把位置钉住，而音频
            // 已经在按块长流动。此时"位置没变"不成立 —— 我们刚刚按块长推进了它。
            geometry.same_start.store(0, Ordering::Release);
            geometry.extension_used.store(false, Ordering::Release);
            TransportPhase::Rolling
        } else if playing_rising || recording_rising {
            geometry.same_start.store(0, Ordering::Release);
            geometry.extension_used.store(false, Ordering::Release);
            TransportPhase::Start
        } else {
            geometry.same_start.fetch_add(1, Ordering::AcqRel);
            let extension_min = (rate / 20.0).round().max(1.0) as u32;
            let last_frames = geometry.last_frames.load(Ordering::Acquire);
            if frames32 > last_frames.saturating_add(extension_min)
                && !geometry.extension_used.swap(true, Ordering::AcqRel)
            {
                TransportPhase::Rolling
            } else {
                TransportPhase::Resting
            }
        };

        if playing_rising || recording_rising {
            geometry.rising_edges.fetch_add(1, Ordering::Relaxed);
        }
        match phase {
            TransportPhase::Resting => {
                geometry.resting_blocks.fetch_add(1, Ordering::Relaxed);
                self.stream_resting_blocks[stream.index()].fetch_add(1, Ordering::Relaxed);
            }
            TransportPhase::Start | TransportPhase::Rolling => {
                geometry.rolling_blocks.fetch_add(1, Ordering::Relaxed);
                self.stream_rolling_blocks[stream.index()].fetch_add(1, Ordering::Relaxed);
            }
        }
        if cycle_wrap {
            self.cycle_wraps.fetch_add(1, Ordering::Relaxed);
            geometry.cycle_wraps.fetch_add(1, Ordering::Relaxed);
        } else if time.cycle_active && had && raw_start == last_raw && !playing_rising {
            // 同一块首、cycle 有效但没有可用的回卷证据：可能是短循环，也可能是停播。
            // 不能据此写入；只记一个读数，交给捕获侧的判据解释。
            geometry.cycle_wrap_unknown.fetch_add(1, Ordering::Relaxed);
        }

        // ── I-3 的读数：位置是否逐块续接 ─────────────────────────────
        //
        // 稳态下 `position - last_position` 恒等于块长。它不等于块长只有三种解释：
        // ① 宿主真的 seek（用户动作，可接受）；② pass 边界（可接受）；
        // ③ **我们的记账漏了一项**（不可接受，且它就是咔）。
        if had && !new_pass && !cycle_wrap {
            let step = position.saturating_sub(last_position);
            if step < 0 {
                geometry.clock_rewinds.fetch_add(1, Ordering::Relaxed);
            }
            let magnitude = step.unsigned_abs();
            if geometry.clock_deltas.load(Ordering::Acquire) == 0 {
                geometry.clock_delta_min.store(magnitude, Ordering::Release);
            } else {
                geometry
                    .clock_delta_min
                    .fetch_min(magnitude, Ordering::Relaxed);
            }
            geometry
                .clock_delta_max
                .fetch_max(magnitude, Ordering::Relaxed);
            geometry.clock_deltas.fetch_add(1, Ordering::Relaxed);
        }

        // ── 喂入流的起止（一次渲染应当只有一条 begin + 一条 end）────────
        //
        // 【为什么要单独记】`[capture] clock` 每 20 ms 一行、按内容去重，看不清"这条
        // 时间轴是什么时候开始被当成时间轴的"。而"一次渲染有几条 begin"正是本轮要修的
        // 那个病：不止一条就说明位置被重锚过。
        {
            let before = geometry.feed.load(Ordering::Acquire);
            let now = decision.feed.code();
            if before != now {
                let blocks = geometry.feed_blocks.load(Ordering::Acquire);
                let fed = geometry.feed_frames.load(Ordering::Acquire);
                geometry.feed.store(now, Ordering::Release);
                geometry.feed_blocks.store(0, Ordering::Release);
                geometry.feed_frames.store(0, Ordering::Release);
                if decision.feed == FeedKind::Pinned {
                    geometry.feed_blocks.store(1, Ordering::Release);
                    geometry.feed_frames.store(frames as u64, Ordering::Release);
                    // 【钉住流的 UI 修正量必须归零】见下面 `playhead_offset` 的说明。
                    geometry.render_lead_valid.store(false, Ordering::Release);
                    // 【origin / first_raw 是这一轮的关键读数】它们回答"这条时间轴从哪
                    // 起算"。origin 恒为 0 是本轮的修复点；first_raw 只作诊断，它可以是
                    // 任意值（VEGAS 会把它留在最后播放头），**不参与**读位置。
                    // 【两个域各报一位】`tape=` 是喂入域（永远从 0 起），`project=`
                    // 是工程域（由片段位置算出；`n/a` = 映射还没发布）。
                    // 【为什么必须分开报】此前只有一位 `local`，而它同时被当成两种东西
                    // —— 于是"这一块到底被当成工程哪一段"只能靠读者自己算。
                    log::info!(
                        "[capture] feed begin kind=pinned raw={} tape={} frames={} project={} \
                         mapping={} anchor={} probe={} first_raw={} attempts={} frames_before={}",
                        raw_start,
                        decision.tape_frames_before,
                        frames,
                        format_project_position(project_position),
                        format_project_mapping(project_position),
                        format_anchor_source(geometry.anchor_source.load(Ordering::Acquire)),
                        format_probe(
                            geometry.anchor_score.load(Ordering::Acquire),
                            geometry.anchor_second.load(Ordering::Acquire),
                            geometry.anchor_probe_offset.load(Ordering::Acquire),
                            geometry.anchor_source.load(Ordering::Acquire),
                        ),
                        session.tape.first_raw,
                        // 【为什么把「试了几次」报出来】锚点没定稿时先问「探测跑了没有」：
                        // 1 = 首块就试过；0 = 被策略 / 开关挡掉了。frames_before 用来
                        // 核对 verdict.offset 的域（它是「喂入域第 0 帧的工程帧」）。
                        geometry.anchor_probe_attempts.load(Ordering::Acquire),
                        geometry.anchor_probe_frames_before.load(Ordering::Acquire),
                    );
                } else {
                    log::info!(
                        "[capture] feed end blocks={blocks} frames={fed} reason=transport first_raw={} last_raw={} passes={}",
                        session.tape.first_raw,
                        raw_start,
                        geometry.pass.load(Ordering::Acquire),
                    );
                    // 【喂入流结束，锚点跟着作废】留着它，下一条流在"首块还没到"的那一块
                    // 就会读到一个属于上一条流的零点 —— 而那条流的内容早就播完了。
                    geometry.anchor_source.store(0, Ordering::Release);
                    geometry.anchor_feed_end.store(0, Ordering::Release);
                    geometry
                        .anchor_first_raw
                        .store(NO_POSITION, Ordering::Release);
                    // 【探测读数跟着作废】它们描述的是**上一条**喂入流。留着会让下一条流
                    // 的 `feed begin` 报出一份属于别人的分数。
                    geometry.anchor_score.store(0, Ordering::Release);
                    geometry.anchor_second.store(0, Ordering::Release);
                    geometry.anchor_probe_offset.store(0, Ordering::Release);
                    geometry.anchor_probe_logged.store(0, Ordering::Release);
                    geometry.anchor_probe_attempts.store(0, Ordering::Release);
                    geometry.anchor_proof_kind.store(0, Ordering::Release);
                    geometry.anchor_hint_proofs.store(0, Ordering::Release);
                    geometry.anchor_boundary_proofs.store(0, Ordering::Release);
                    geometry.anchor_proof_ncc.store(0, Ordering::Release);
                    geometry
                        .anchor_ignored_interior_matches
                        .store(0, Ordering::Release);
                    geometry
                        .anchor_probe_frames_before
                        .store(0, Ordering::Release);
                    // 【内容候选也跟着作废】它属于上一条喂入流：留着会让下一条流的
                    // 第一块把上一份的 `blocks` 接上（单块就确认）或把 `next` 当连续。
                    clear_anchor_candidate(geometry);
                    geometry
                        .anchor_candidate_rejected
                        .store(0, Ordering::Release);
                    geometry
                        .anchor_content_candidates
                        .store(0, Ordering::Release);
                    geometry.anchor_ambiguous_seen.store(0, Ordering::Release);
                    geometry
                        .anchor_confirm_latency_frames
                        .store(0, Ordering::Release);
                }
            } else if decision.feed == FeedKind::Pinned {
                geometry.feed_blocks.fetch_add(1, Ordering::Relaxed);
                geometry
                    .feed_frames
                    .fetch_add(frames as u64, Ordering::Relaxed);
            }
        }

        // 【不在喂入域里的块不属于这条候选】候选只属于产生它的那条喂入流。
        // 候选阶段（`decision.candidate`）结束不一定有 `feed end`（`decision.feed`
        // 仍是 Transport）—— 只靠那条转换会把候选留到下一次起播。
        if !feed_local && geometry.anchor_candidate_blocks.load(Ordering::Acquire) > 0 {
            clear_anchor_candidate(geometry);
        }

        // ── UI 播放头修正量（`playhead_offset`）───────────────────────
        //
        // 【喂入位置 ≠ 宿主 UI 播放头】VEGAS 的渲染缓存让 FX 的喂入位置领先宿主自己的
        // 播放头：按下播放后先把 ~0.66 s 音频灌进 FX（kPlaying=0、raw 钉在按下点），
        // 随后 kPlaying 连同**前进了 Δ 的传输位**一起交给插件（现场 Δ=36016~38084 帧）。
        // 宿主光标在这段时间里从按下点往前走了一段 —— 走多远取决于宿主启动播放的耗时，
        // 插件读不到。所以修正量**不是** Δ，也不是简单的 Δ−W：
        //
        //   * 预热窗内（kPlaying=0、raw 钉住、位置在推进）：offset = position − raw。
        //     发布位 = raw —— 光标钉在按下点；
        //   * 停播那一块：宿主把光标停在 raw_start，而喂入位已经走到 last_position。
        //     两者之差就是**实测的渲染领先量** `render_lead`（只在"上一块还在播"的
        //     停播跃迁上可信；seek 落点不算），下一次升起直接用它；
        //   * kPlaying 升起那一块：有实测领先量就用它；没有（本次会话还没停过播）
        //     就发布**预热窗中点** —— 光标落在 [按下点, 窗口终点] 之间的无偏估计。
        //     扣整个 Δ 会左偏（现场 -0.6 s），按窗口终点发布会右偏（现场 +0.3 s）；
        //   * 新 pass / 新流 / 停播假位置：归零（喂入域重新对齐，无窗口证据不修正）。
        //     播放中保持不变（两边都按 1× 前进，差值恒定）。
        //
        // 【为什么只在 UI 发布上生效】磁带记账必须留在**喂入域** —— 捕获素材落点的
        // 正确性（昨天修的"起拍错位"）就建立在"位置 = 宿主喂这块内容的工程位置"上。
        // 修正量只跟着 `publish_capture_block` 与 realtime 通道的 UI 读数走。
        let was_playing = geometry.last_playing.load(Ordering::Acquire);
        // 【先量领先量，再处理"停播归零"】停播那一块本身 `transport_active=false`，
        // 走不到下面的 `!playing` 分支；但它正是唯一能测出宿主渲染领先量的时刻：
        // 宿主把光标停在 raw_start，而喂入位已经走到 last_position。只在"上一块还在播"
        // 的停播跃迁上量（seek 落点不是领先量），且必须落在上一次预热窗之内。
        // 【为什么允许 new_pass】停播的位置回退本身就可能被时钟判成 seek/new pass；
        // 那不影响"这是停播"这个事实 —— `was_playing && !playing` 才是判据。
        if had && !playing && was_playing && raw_start != last_raw {
            let lead = last_position.saturating_sub(raw_start);
            let window = geometry.pre_roll_window.load(Ordering::Acquire);
            if lead >= 0 && lead <= window {
                geometry.render_lead.store(lead, Ordering::Release);
                geometry.render_lead_valid.store(true, Ordering::Release);
            }
        }
        let mut playhead_offset = geometry.playhead_offset.load(Ordering::Acquire);
        // 【钉住流没有 UI 播放头可言】修正量的全部依据是"喂入位置领先宿主光标多少"，
        // 而钉住流根本没有宿主光标在走。留一个非零值只会把 UI 读数也一起推歪。
        if !had || new_pass || !transport_active || feed_local {
            // 新流 / 新 pass / 停播：喂入域与宿主读数对齐，修正量作废。
            playhead_offset = 0;
        } else if !playing {
            if raw_start == last_raw && position != last_position {
                // 预热窗：raw 钉住而位置按块推进（计数器或 continuous/music 回退），
                // 宿主光标此刻停在 raw 上 —— 修正量就是位置领先它的量。窗口宽度同时
                // 记下来，作为停播时实测领先量的合理上界。
                let window = position.saturating_sub(raw_start).max(0);
                if window > 0 {
                    geometry.pre_roll_window.store(window, Ordering::Release);
                }
                playhead_offset = window;
            } else if raw_start != last_raw {
                // 停播假位置（VEGAS 停播报远处位置，已被冻结拒收）：不是窗口证据。
                playhead_offset = 0;
            }
        } else if playing_rising && playhead_offset != 0 {
            // 升起：喂入位一次性跳到 按下点+Δ。宿主光标从按下点走了多远只有宿主知道；
            // 有实测领先量就用它，没有就取预热窗中点。发布位 = raw_start − offset，
            // 因此 offset = Δ − 光标走过的距离。
            let delta = raw_start.saturating_sub(last_raw).max(0);
            let window = last_position.saturating_sub(last_raw).max(0);
            let lead = if geometry.render_lead_valid.load(Ordering::Acquire) {
                geometry.render_lead.load(Ordering::Acquire)
            } else {
                // 中点：发布位 = 按下点 + W/2。
                delta.saturating_sub(window / 2)
            };
            // 缓存设置变化会让旧领先量落在本次窗口之外；夹回 [Δ−W, Δ] 保证发布位
            // 仍在 [按下点, 按下点+W] 内（W=0 时退化为不修正）。
            playhead_offset = lead.clamp(delta.saturating_sub(window), delta);
        }

        geometry.seen.store(true, Ordering::Release);
        geometry.last_start.store(position, Ordering::Release);
        geometry.last_frames.store(frames32, Ordering::Release);
        geometry
            .last_end
            .store(position.saturating_add(frames as i64), Ordering::Release);
        geometry.last_position.store(position, Ordering::Release);
        geometry.last_raw_start.store(raw_start, Ordering::Release);
        geometry
            .playhead_offset
            .store(playhead_offset, Ordering::Release);
        geometry.last_continuous.store(
            time.continuous.unwrap_or(last_continuous),
            Ordering::Release,
        );
        geometry.last_music_bits.store(
            time.music.unwrap_or(last_music).to_bits(),
            Ordering::Release,
        );
        geometry.last_source.store(source.code(), Ordering::Release);
        geometry.last_playing.store(playing, Ordering::Release);
        geometry
            .session_phase
            .store(decision.phase.code(), Ordering::Release);
        geometry
            .session_epoch
            .store(session.epoch, Ordering::Release);
        geometry
            .session_frames
            .store(session.session_frames, Ordering::Release);
        if stream == ProcessStream::Realtime {
            self.realtime_flow
                .store(phase != TransportPhase::Resting, Ordering::Release);
        }
        // 第一次真正有权的块把 Unknown 落成 ProjectAbsolute：Event FX 的首段在
        // 切换前本来就报绝对位置，落成 project 不会改变映射，只让诊断可读。
        // 【为什么由 HostClock 决定】没有事件证据时它只能诚实地保持工程绝对域；
        // 绝不能靠“猜一个 0..5 s 的候选”伪造事件起点。
        if transport_active && is_offline {
            geometry
                .timebase_kind
                .store(TimebaseKind::OfflineLocal.code(), Ordering::Release);
        } else if transport_active && clock_state.domain == ClockDomain::Unknown {
            clock_state.confirm_project();
            geometry
                .timebase_kind
                .store(timebase_of(clock_state.domain).code(), Ordering::Release);
        }
        // 把本块最终采用的位置写回 HostClock：R2 的 continuous/music 校正可能
        // 与它自己的 last_local_end 不同，下一块必须从真实终点继续。
        clock_state.note_final_local(position, frames as i64);
        geometry.store_clock_state(&clock_state);

        // 【resync：宿主纠正了我们数出来的位置】这不是 seek，是记账纠正 —— 真正的
        // 差值判定在捕获侧（它才持有 `expected_next`），这里只给上限与意图。
        //
        // 【上限为什么取 `counted_before ∨ advance_before`】捕获侧要回答的是"我们的
        // 时钟最多可能错过多少帧"。那个数是**我们自己推进过的全部帧**——无论是
        // 计数器（R2）还是 continuous/music 回退推进的；只数计数器会在"窗口由 music
        // 回退推进"的形状里读出 0（VEGAS 起播窗口正是这个形状：位置回退被 music
        // 表接管，counted_run 被清零），于是 ~5.3k 帧的记账差被判成 Gap，take 在
        // 接缝处断开。`advance_before` 正是"锚点以来我们自己加的帧数"，两者取大。
        let resync = had
            && !time.cycle_active
            && !new_pass
            && !time_base_switch
            && host_moved
            && (counted_before > 0 || advance_before > 0);
        StreamBlock {
            position,
            project_position,
            project_position_valid: project_position != NO_POSITION,
            anchor_absence,
            raw_start,
            phase,
            had_previous: had,
            cycle_wrap,
            new_pass,
            activity_moving,
            resync,
            resync_limit_frames: counted_before.max(advance_before),
            preceding_silent_frames,
            counted,
            discard_pre_roll,
            // 【起播窗口 = 计数器此刻有权威，且它还没数满一个前导窗口】它只服务
            // 门控的"窗口内静音也要放行"，**不约束位置推进**（见 PRE_ROLL_CAP_SEC）。
            start_window: start_window_open,
            repeated_nonzero,
            position_source: source,
            epoch: session.epoch,
            transport_active,
            new_epoch,
            rebase_frames,
            prune_before: clock.prune_before,
            position_trusted: clock.position_trusted,
            playhead_offset,
            publish_deferred: clock.publish_deferred,
            transport_generation: self.transport_generation.load(Ordering::Acquire),
            preview: false,
            timebase: TimebaseKind::from_code(geometry.timebase_kind.load(Ordering::Acquire))
                .unwrap_or(TimebaseKind::Unknown),
        }
    }

    /// 会话边界：清空“上一遍”的流几何与输出锁存。
    ///
    /// 【为什么必须同时清四样东西】问题 3 的完整触发链是：
    /// 1. 停止时只暂停 capture，StreamGeometry.seen/last_position/last_playing
    ///    与 stream_playing/stream_recording 留在“上一遍”；
    /// 2. 再播第一块 raw 与停止前相同，没有 kPlaying 上升沿 ⇒ phase=Resting；
    /// 3. 输出仲裁据此回到上一张 take 的 processed 快照；
    /// 4. latch_rung 按 pass 锁存，pass 号不变 ⇒ 整个新一遍都继续读旧档位。
    ///
    /// 四样东西缺一不可：流几何、每流播放/录音位、rung latch、捕获时钟。
    /// 本函数只写原子量，可从音频线程调用（setProcessing(false) 就是音频线程）。
    pub(crate) fn reset_transport_session(&self, reason: &str) {
        let _ = reason;
        // 【输出权威】同一 capture 会话里停止再播时 capture epoch 不变；只有这个
        // 代次能告诉输出仲裁“这一块属于上一遍”。
        self.transport_generation.fetch_add(1, Ordering::AcqRel);
        for stream in [
            ProcessStream::Realtime,
            ProcessStream::Prefetch,
            ProcessStream::Offline,
        ] {
            let geometry = &self.streams[stream.index()];
            geometry.seen.store(false, Ordering::Release);
            geometry.last_start.store(0, Ordering::Release);
            geometry.last_end.store(0, Ordering::Release);
            geometry.last_frames.store(0, Ordering::Release);
            geometry.last_position.store(0, Ordering::Release);
            geometry.last_raw_start.store(0, Ordering::Release);
            geometry.last_playing.store(false, Ordering::Release);
            geometry.anchor.store(0, Ordering::Release);
            geometry.frames_since_anchor.store(0, Ordering::Release);
            geometry.counted_run.store(0, Ordering::Release);
            geometry.same_start.store(0, Ordering::Release);
            geometry.extension_used.store(false, Ordering::Release);
            geometry.session_frames.store(0, Ordering::Release);
            geometry
                .session_phase
                .store(SessionPhase::Idle.code(), Ordering::Release);
            // 【喂入流在这次复位里结束】不复位它就是一条跨会话的"钉住"：下一次起播
            // 会被当成上一遍的延续，位置从头一块就开始错。
            if geometry.feed.load(Ordering::Acquire) == FeedKind::Pinned.code() {
                log::info!(
                    "[capture] feed end blocks={} frames={} reason=reset first_raw={} last_raw={} passes={}",
                    geometry.feed_blocks.load(Ordering::Acquire),
                    geometry.feed_frames.load(Ordering::Acquire),
                    geometry.feed_first_raw.load(Ordering::Acquire),
                    geometry.last_raw_start.load(Ordering::Acquire),
                    geometry.pass.load(Ordering::Acquire),
                );
            }
            geometry
                .feed
                .store(FeedKind::Transport.code(), Ordering::Release);
            geometry.feed_blocks.store(0, Ordering::Release);
            geometry.feed_frames.store(0, Ordering::Release);
            geometry.window_spent.store(false, Ordering::Release);
            geometry.pinned_signal_frames.store(0, Ordering::Release);
            // 【时间轴必须跟着清】留着 frames 会让下一次起播从上一条喂入流的末尾接着数
            // —— 一次复位就凭空多出几十秒的偏移。
            geometry.feed_frames_total.store(0, Ordering::Release);
            geometry
                .feed_first_raw
                .store(NO_POSITION, Ordering::Release);
            geometry.feed_promoted.store(false, Ordering::Release);
            // 【锚点属于这一条喂入流】会话边界之后它没有任何意义：留着它，下一次起播
            // 的第一块会按上一条流的零点去读快照。
            geometry.anchor_source.store(0, Ordering::Release);
            geometry.anchor_feed_end.store(0, Ordering::Release);
            geometry.anchor_revision.store(0, Ordering::Release);
            geometry.anchor_proof_kind.store(0, Ordering::Release);
            geometry.anchor_hint_proofs.store(0, Ordering::Release);
            geometry.anchor_boundary_proofs.store(0, Ordering::Release);
            geometry.anchor_proof_ncc.store(0, Ordering::Release);
            geometry
                .anchor_ignored_interior_matches
                .store(0, Ordering::Release);
            geometry
                .anchor_first_raw
                .store(NO_POSITION, Ordering::Release);
            // 【内容候选同一生命周期】会话边界之后它也没有意义（候选的「下一块」属于
            // 上一遍）；不清就会让下一遍的第一块把上一遍的 `blocks` 接上。
            clear_anchor_candidate(geometry);
            geometry
                .anchor_candidate_rejected
                .store(0, Ordering::Release);
            geometry
                .anchor_content_candidates
                .store(0, Ordering::Release);
            geometry.anchor_ambiguous_seen.store(0, Ordering::Release);
            geometry
                .anchor_confirm_latency_frames
                .store(0, Ordering::Release);
            geometry
                .timebase_kind
                .store(TimebaseKind::Unknown.code(), Ordering::Release);
            geometry.timebase_offset.store(0, Ordering::Release);
            geometry.reset_clock_session();
        }
        // pass 号必须推进：所有按 pass 锁存的状态（rung / read_position_jump）都以它
        // 为“是不是同一次播放”的判据。
        let realtime = &self.streams[ProcessStream::Realtime.index()];
        realtime.pass.fetch_add(1, Ordering::AcqRel);
        // 【这一次 pass 是"复位"宣布的】见 `PassReason`：`[capture] clock` 会把它读出来，
        // 于是"这一遍为什么从头开始"在同一行里就有答案。
        realtime
            .pass_reason
            .store(PassReason::Reset.code(), Ordering::Release);
        for flag in &self.stream_recording {
            flag.store(false, Ordering::Release);
        }
        self.capture().clear_stream_flags();
        self.clear_rung_latch();
        self.rt_last_emitted_valid.store(false, Ordering::Release);
        self.rt_last_emitted_frames.store(0, Ordering::Release);
        self.rt_last_read_position.store(0, Ordering::Release);
        if let Some(clock) = self.clock.get() {
            clock.clear_capture();
        }
    }

    /// 磁带帧号 → 工程帧号。**这是唯一的换算入口**。
    ///
    /// 【为什么只有一处】三个消费者（参数曲线、处理快照、UI 播放头）都要工程位置，
    /// 而"磁带走到第几帧"只有一个来源。把换算写成一处，任何一条通路都不再有自己
    /// 发明位置的机会 —— 上一轮的两个错位正是"两条通路各发明了一个起点"。
    ///
    /// 【`first_raw` 与 `hint` 是两件事】`first_raw` 是这条喂入流第一块的宿主读数
    /// （`HFS_CAPTURE_MAP=raw` 的回退起点）；`hint` 是**本块**的宿主读数（多 take 时
    /// 用来挑出"这一遍喂的是哪一片"）。两者都不可信，都不参与默认换算。
    /// 【只给测试】生产路径都带显式的流（见 [`Self::project_position_for_stream`]）。
    #[cfg(test)]
    pub(super) fn project_position_for_tape(
        &self,
        tape_frame: i64,
        first_raw: i64,
        hint: i64,
    ) -> i64 {
        self.project_position_for_stream(ProcessStream::Realtime, tape_frame, first_raw, hint)
    }

    /// 与 [`Self::project_position_for_tape`] 相同，但显式指定**哪一条喂入流**。
    ///
    /// 【为什么锚点要按流存】几何是每流一份的（`feed_frames_total` 也是），三条流各有
    /// 自己的喂入流。锚点若只有一份，prefetch / offline 的喂入会复用实时流那一条的零点。
    #[cfg(test)]
    pub(super) fn project_position_for_stream(
        &self,
        stream: ProcessStream,
        tape_frame: i64,
        first_raw: i64,
        hint: i64,
    ) -> i64 {
        self.project_position_for_stream_probed(stream, tape_frame, first_raw, hint, None)
    }

    /// 与 [`Self::project_position_for_stream`] 相同，但把**这一块的样本**交给内容探测。
    pub(super) fn project_position_for_stream_probed(
        &self,
        stream: ProcessStream,
        tape_frame: i64,
        first_raw: i64,
        hint: i64,
        probe: Option<hifishifter_capture::anchor_proof::ProbeBlock<'_>>,
    ) -> i64 {
        use hifishifter_capture::transport::{capture_map_mode, CaptureMapMode};
        let geometry = &self.streams[stream.index()];
        // 【一个数 + 它缺席的原因】两者必须由同一次求解写出：分成两处写，任何一条
        // 返回路径漏掉其中一半，输出仲裁就会拿上一块的结论解释这一块。
        let (position, absence) = match capture_map_mode() {
            CaptureMapMode::Clip => {
                let (anchor, absence) = self.feed_anchor(stream, first_raw, hint, probe);
                let position = anchor.and_then(|anchor| match anchor {
                    ResolvedAnchor::Origin(origin) => {
                        self.capture().project_frame_for_origin(&origin, tape_frame)
                    }
                    ResolvedAnchor::Positional(anchor) => anchor.project(tape_frame),
                });
                match position {
                    Some(position) => (position, AnchorAbsence::None),
                    // 有锚点但喂入帧已越过这一片的末尾：片尾之后的预取块。
                    None if absence == AnchorAbsence::None => (NO_POSITION, AnchorAbsence::PastEnd),
                    None => (NO_POSITION, absence),
                }
            }
            CaptureMapMode::Origin => (tape_frame, AnchorAbsence::None),
            CaptureMapMode::Raw => {
                if first_raw == hifishifter_capture::transport::NO_RAW {
                    (NO_POSITION, AnchorAbsence::NoRaw)
                } else {
                    (first_raw.saturating_add(tape_frame), AnchorAbsence::None)
                }
            }
        };
        geometry
            .anchor_absent
            .store(absence.code(), Ordering::Release);
        position
    }

    /// 本喂入流的锚点：**位置证明确认一次**，之后每块只读原子量。
    ///
    /// 【为什么"选一次"是硬要求】锚点必须对整条喂入流恒定：中途按当前块重算，位置就会
    /// 跟着宿主读数的抖动而抖动。位置证明确认之后永不重锚；确认前的候选由
    /// `AnchorProofTracker` 跨块续证。
    fn feed_anchor(
        &self,
        stream: ProcessStream,
        first_raw: i64,
        hint: i64,
        probe: Option<hifishifter_capture::anchor_proof::ProbeBlock<'_>>,
    ) -> (Option<ResolvedAnchor>, AnchorAbsence) {
        use hifishifter_capture::anchor_proof::AnchorProofKind;
        use hifishifter_capture::project_map::{AnchorOrigin, AnchorSource, FeedAnchor};
        let capture = self.capture();
        let revision = capture.project_map_revision();
        let geometry = &self.streams[stream.index()];
        let cached_source = AnchorSource::from_code(geometry.anchor_source.load(Ordering::Acquire));
        if let Some(source) = cached_source {
            if geometry.anchor_revision.load(Ordering::Acquire) == revision
                && geometry.anchor_first_raw.load(Ordering::Acquire) == first_raw
            {
                let resolved = if source == AnchorSource::Content {
                    ResolvedAnchor::Origin(AnchorOrigin {
                        project_zero: geometry.anchor_project_zero.load(Ordering::Acquire),
                        take: geometry.anchor_take.load(Ordering::Acquire),
                        source,
                        proof: AnchorProofKind::from_code(
                            geometry.anchor_proof_kind.load(Ordering::Acquire),
                        ),
                    })
                } else {
                    ResolvedAnchor::Positional(FeedAnchor {
                        project_zero: geometry.anchor_project_zero.load(Ordering::Acquire),
                        feed_end: geometry.anchor_feed_end.load(Ordering::Acquire),
                        take: geometry.anchor_take.load(Ordering::Acquire),
                        source,
                    })
                };
                return (Some(resolved), AnchorAbsence::None);
            }
        }
        let block = probe;
        let mut tracker = AnchorProofTracker::from_candidate(load_anchor_candidate(geometry));
        let expiry = tracker.expire(block.map(|block| block.frames_before), revision, first_raw);
        self.handle_anchor_proof_action(stream, geometry, expiry);
        let candidate_zero = tracker.candidate().map(|candidate| candidate.zero);
        let outcome = capture.feed_anchor_probed_with_candidate(
            hint,
            hifishifter_capture::transport::capture_anchor_mode(),
            probe,
            hifishifter_capture::project_map::AnchorPositionDomain::Pinned,
            candidate_zero,
        );
        if outcome.position_anchor_suppressed {
            geometry
                .anchor_position_suppressed
                .fetch_add(1, Ordering::Relaxed);
        }
        // 诊断：这一条喂入流里证明到底跑了没有。
        geometry
            .anchor_probe_attempts
            .fetch_add(1, Ordering::Relaxed);
        if let Some(block) = block {
            geometry
                .anchor_probe_frames_before
                .store(block.frames_before, Ordering::Release);
        }
        if let Some(proof) = outcome.proof {
            self.note_anchor_proof(stream, proof, hint);
        } else if let Some(failure) = outcome.proof_failure {
            self.note_anchor_proof_failure(
                stream,
                failure,
                hint,
                block.map_or(0, |block| block.frames_before),
            );
        }
        let action = match block {
            Some(block) => tracker.observe(
                outcome.proof,
                outcome.continuation,
                block.frames_before,
                block.frames() as u32,
                revision,
                first_raw,
                anchor_tracker::fast_confirm_enabled(),
            ),
            None => AnchorProofAction::None,
        };
        store_anchor_candidate(geometry, tracker.candidate());
        if let AnchorProofAction::Confirmed {
            candidate,
            previous,
            fast,
        } = action
        {
            if let Some(previous) = previous {
                geometry
                    .anchor_candidate_rejected
                    .fetch_add(1, Ordering::Relaxed);
                self.log_anchor_candidate(
                    stream,
                    "reject",
                    &previous,
                    AnchorRejectReason::Replaced.as_str(),
                );
            }
            let block = block.expect("confirmed candidate has a proof block");
            geometry.anchor_confirm_latency_frames.store(
                block
                    .frames_before
                    .saturating_sub(candidate.first_evidence_before),
                Ordering::Release,
            );
            let ncc = outcome
                .proof
                .map(|proof| proof.ncc)
                .or(outcome.continuation)
                .unwrap_or(0.0);
            self.log_anchor_candidate(stream, "confirm", &candidate, "content");
            self.log_anchor_confirm(stream, &candidate, block, ncc, fast);
            let origin = AnchorOrigin {
                project_zero: candidate.zero,
                take: candidate.take,
                source: AnchorSource::Content,
                proof: candidate.kind,
            };
            return self.commit_feed_anchor(
                stream,
                ResolvedAnchor::Origin(origin),
                revision,
                first_raw,
            );
        }
        self.handle_anchor_proof_action(stream, geometry, action);
        if tracker.candidate().is_some() {
            return (None, AnchorAbsence::Unconfirmed);
        }
        if let Some(anchor) = outcome.anchor {
            return self.commit_feed_anchor(
                stream,
                ResolvedAnchor::Positional(anchor),
                revision,
                first_raw,
            );
        }
        let absence = match outcome.proof_failure {
            Some(failure) => AnchorAbsence::from_proof_failure(failure),
            None => AnchorAbsence::Mapping,
        };
        (None, absence)
    }

    /// 处理候选状态变化：记诊断、写候选日志、累加拒绝/建立计数。
    fn handle_anchor_proof_action(
        &self,
        stream: ProcessStream,
        geometry: &StreamGeometry,
        action: AnchorProofAction,
    ) {
        match action {
            AnchorProofAction::None | AnchorProofAction::Confirmed { .. } => {}
            AnchorProofAction::Started { candidate } => {
                geometry
                    .anchor_content_candidates
                    .fetch_add(1, Ordering::Relaxed);
                self.log_anchor_candidate(stream, "set", &candidate, "proof");
            }
            AnchorProofAction::Advanced { candidate } => {
                self.log_anchor_candidate(stream, "advance", &candidate, "proof");
            }
            AnchorProofAction::Replaced {
                previous,
                candidate,
            } => {
                geometry
                    .anchor_candidate_rejected
                    .fetch_add(1, Ordering::Relaxed);
                geometry
                    .anchor_content_candidates
                    .fetch_add(1, Ordering::Relaxed);
                self.log_anchor_candidate(
                    stream,
                    "reject",
                    &previous,
                    AnchorRejectReason::Replaced.as_str(),
                );
                self.log_anchor_candidate(stream, "set", &candidate, "proof");
            }
            AnchorProofAction::Rejected { candidate, reason } => {
                geometry
                    .anchor_candidate_rejected
                    .fetch_add(1, Ordering::Relaxed);
                self.log_anchor_candidate(stream, "reject", &candidate, reason.as_str());
            }
            AnchorProofAction::Expired { previous } => {
                geometry
                    .anchor_candidate_rejected
                    .fetch_add(1, Ordering::Relaxed);
                self.log_anchor_candidate(
                    stream,
                    "reject",
                    &previous,
                    AnchorRejectReason::Expired.as_str(),
                );
            }
            AnchorProofAction::Cleared { previous } => {
                geometry
                    .anchor_candidate_rejected
                    .fetch_add(1, Ordering::Relaxed);
                self.log_anchor_candidate(
                    stream,
                    "reject",
                    &previous,
                    AnchorRejectReason::Stale.as_str(),
                );
            }
        }
    }

    /// 候选状态变化的一行（set / advance / confirm / reject）。
    fn log_anchor_candidate(
        &self,
        stream: ProcessStream,
        state: &str,
        candidate: &AnchorProofCandidate,
        reason: &str,
    ) {
        log::info!(
            "[capture] anchor proof candidate: stream={} state={} offset={} kind={} \
             support_blocks={} support_frames={} first_before={} last_end={} misses={} reason={}",
            stream.as_str(),
            state,
            candidate.zero,
            candidate.kind.as_str(),
            candidate.support_blocks,
            candidate.support_frames,
            candidate.first_evidence_before,
            candidate.last_evidence_end,
            candidate.misses,
            reason,
        );
    }

    /// 确认日志：证据种类、NCC 与快路径都写进同一行。
    fn log_anchor_confirm(
        &self,
        stream: ProcessStream,
        candidate: &AnchorProofCandidate,
        block: hifishifter_capture::anchor_proof::ProbeBlock<'_>,
        ncc: f32,
        fast: bool,
    ) {
        log::info!(
            "[capture] anchor confirm: stream={} offset={} evidence={} support_blocks={} \
             support_frames={} frames_before={} frames={} ncc={:.3} first_evidence_before={} \
             confirm_before={} fast={} reason=content",
            stream.as_str(),
            candidate.zero,
            candidate.kind.as_str(),
            candidate.support_blocks,
            candidate.support_frames,
            block.frames_before,
            block.frames(),
            ncc,
            candidate.first_evidence_before,
            block.frames_before,
            u8::from(fast),
        );
    }

    /// 写一条**已定稿**的锚点。
    fn commit_feed_anchor(
        &self,
        stream: ProcessStream,
        anchor: ResolvedAnchor,
        revision: u64,
        first_raw: i64,
    ) -> (Option<ResolvedAnchor>, AnchorAbsence) {
        let geometry = &self.streams[stream.index()];
        match anchor {
            ResolvedAnchor::Origin(origin) => {
                geometry
                    .anchor_project_zero
                    .store(origin.project_zero, Ordering::Release);
                geometry.anchor_feed_end.store(0, Ordering::Release);
                geometry.anchor_take.store(origin.take, Ordering::Release);
                geometry.anchor_revision.store(revision, Ordering::Release);
                geometry
                    .anchor_first_raw
                    .store(first_raw, Ordering::Release);
                geometry
                    .anchor_source
                    .store(origin.source.code(), Ordering::Release);
                geometry
                    .anchor_proof_kind
                    .store(origin.proof.code(), Ordering::Release);
            }
            ResolvedAnchor::Positional(anchor) => {
                geometry
                    .anchor_project_zero
                    .store(anchor.project_zero, Ordering::Release);
                geometry
                    .anchor_feed_end
                    .store(anchor.feed_end, Ordering::Release);
                geometry.anchor_take.store(anchor.take, Ordering::Release);
                geometry.anchor_revision.store(revision, Ordering::Release);
                geometry
                    .anchor_first_raw
                    .store(first_raw, Ordering::Release);
                geometry
                    .anchor_source
                    .store(anchor.source.code(), Ordering::Release);
                geometry.anchor_proof_kind.store(0, Ordering::Release);
            }
        }
        clear_anchor_candidate(geometry);
        (Some(anchor), AnchorAbsence::None)
    }

    /// 记一次合法的位置证明（HintProof / ClipBoundaryProof），并按种类只打一行日志。
    fn note_anchor_proof(
        &self,
        stream: ProcessStream,
        proof: hifishifter_capture::anchor_proof::AnchorProof,
        hint: i64,
    ) {
        use hifishifter_capture::anchor_proof::AnchorProofKind;
        let geometry = &self.streams[stream.index()];
        geometry
            .anchor_proof_ncc
            .store(proof.ncc.to_bits(), Ordering::Release);
        geometry
            .anchor_proof_kind
            .store(proof.kind.code(), Ordering::Release);
        // 兼容 feed begin 的 probe= 读数：主相关 = 证明 NCC，次优不再有。
        geometry
            .anchor_score
            .store(proof.ncc.to_bits(), Ordering::Release);
        geometry.anchor_second.store(0, Ordering::Release);
        geometry
            .anchor_probe_offset
            .store(proof.project_zero, Ordering::Release);
        match proof.kind {
            AnchorProofKind::Hint => {
                geometry.anchor_hint_proofs.fetch_add(1, Ordering::Relaxed);
            }
            AnchorProofKind::ClipBoundary => {
                geometry
                    .anchor_boundary_proofs
                    .fetch_add(1, Ordering::Relaxed);
            }
            AnchorProofKind::None => {}
        }
        let bit = match proof.kind {
            AnchorProofKind::Hint => 1_u32,
            AnchorProofKind::ClipBoundary => 1_u32 << 1,
            AnchorProofKind::None => return,
        };
        if geometry.anchor_probe_logged.fetch_or(bit, Ordering::AcqRel) & bit != 0 {
            return;
        }
        let policy = hifishifter_capture::transport::capture_anchor_mode();
        log::info!(
            "[capture] anchor proof: stream={} kind={} project_zero={} frames_before={} \
             offset_in_block={} frames={} ncc={:.3} hint={} policy={}",
            stream.as_str(),
            proof.kind.as_str(),
            proof.project_zero,
            proof.frames_before,
            proof.offset_in_block,
            proof.frames,
            proof.ncc,
            hint,
            policy.as_str(),
        );
    }

    /// 记一次没有证明的块（silent / short / no-proof），每类只打一行。
    fn note_anchor_proof_failure(
        &self,
        stream: ProcessStream,
        failure: hifishifter_capture::anchor_proof::AnchorProofFailure,
        hint: i64,
        frames_before: i64,
    ) {
        use hifishifter_capture::anchor_proof::AnchorProofFailure;
        let geometry = &self.streams[stream.index()];
        let bit = match failure {
            AnchorProofFailure::Silent => 1_u32 << 2,
            AnchorProofFailure::Short => 1_u32 << 3,
            AnchorProofFailure::NoProof => 1_u32 << 4,
        };
        if geometry.anchor_probe_logged.fetch_or(bit, Ordering::AcqRel) & bit != 0 {
            return;
        }
        let policy = hifishifter_capture::transport::capture_anchor_mode();
        log::info!(
            "[capture] anchor proof miss: stream={} reason={} frames_before={} hint={} policy={}",
            stream.as_str(),
            failure.as_str(),
            frames_before,
            hint,
            policy.as_str(),
        );
    }

    /// 宿主此刻**确实在推进工程位置**（无锁、无分配，可从音频线程调用）。
    ///
    /// 【为什么要这个判据而不是 `kPlaying`】`kPlaying` 与 `projectTimeSamples` 不是原子
    /// 更新的：宿主从"停止"切到"播放"的那几块里，位置已经在走、播放位可能还没置上。
    /// 而"位置在前进"是宿主无关的硬事实 —— 真在播就必然前进，钉住不动就是在停。
    ///
    /// 它服务的唯一决定是"停播时要不要清输出"：清是对的（固定光标处不清就会把同一小段
    /// 反复送出去，听起来是个嗡嗡声），但**不能拿播放位当唯一的判据** —— 那会让每次
    /// 播放都吞掉开头（用户报障：播放后约 1 秒没有输出）。
    ///
    /// 【判据的粒度是"当前块 vs 上一块"】见 [`Self::note_block_position`]：
    /// 块首移动或同头块变长即算在走。门控**不会**被停播/预渲染留下的历史位置卡住。
    ///
    /// 【为什么 ARA 实例恒为假】它的输出语义由 ARA 通路决定，这个守卫必须对它完全无效
    /// （见 `a_bound_instance_keeps_its_output`）。返回假 ⇒ 保持"停播即静音"的既有行为。
    #[allow(dead_code)]
    pub(crate) fn capture_transport_running(&self) -> bool {
        if self.is_bound() || self.bound_once.load(Ordering::Acquire) {
            return false;
        }
        self.realtime_flow.load(Ordering::Acquire)
    }

    /// 门控问“本块是否可以不清空”。
    ///
    /// 【真值表】offline / prefetch：恒真（它们的输出稍后才被播放，不能用此刻的传输
    /// 状态挖洞）。实时流：`kPlaying` **或** 位置判据（[`Self::emit_allowed`]）任一成立就
    /// 出声 —— 两者都是"这一块会被真的播出来"的证据，缺一个就整块写零。
    ///
    /// 【为什么实时流不能只看 `kPlaying`】`kPlaying` 与 `projectTimeSamples` 不是原子
    /// 更新的（见 [`Self::capture_transport_running`] 的说明），而且宿主会在**预取 / 擦洗 /
    /// 循环折返**这些"输出稍后照播"的块上合法地报 `kPlaying == 0`。此前 bound 实例的
    /// 实时流只读 `kPlaying`：那些块被 `apply_gate_fade_out` 写满整块零 —— 用户听到的就是
    /// "每隔一小会儿一个静音断点，又恢复正常"。位置判据是宿主无关的硬事实（真在播就必然
    /// 前进），把它加进来之后，只有"既没有播放位、位置也不推进"才会静音，而那正是
    /// "停播光标反复重写同一小段"的嗡鸣形态。
    pub(crate) fn capture_should_emit(
        &self,
        evidence: Option<BlockEvidence>,
        playing: bool,
    ) -> bool {
        if self.is_bound() || self.bound_once.load(Ordering::Acquire) {
            // 【为什么 ARA 实例也要区分流】REAPER 在预取 / 擦洗 / 循环折返时会
            // **合法地**以 `kPlaying == 0` 调用 `process`，而这些块会被它缓存并真的播
            // 出来 —— 按 `kPlaying` 清零等于往缓存里写静音（"有概率完全没声音"）。
            // offline / prefetch 与 Capture 实例同一判据：输出稍后才被播放，此刻的
            // 传输状态不适用。实时流保留"停播即静音"：光标处的重复块不该循环出声，
            // 但判据换成"`kPlaying` 或位置在推进"（见函数文档）—— 只认播放位会让
            // 上面那三种块在一部分宿主上照样被清成零。
            return match evidence {
                Some(evidence) => match evidence.stream {
                    ProcessStream::Offline | ProcessStream::Prefetch => true,
                    ProcessStream::Realtime => playing || Self::emit_allowed(Some(evidence)),
                },
                None => playing,
            };
        }
        match evidence {
            Some(_) => Self::emit_allowed(evidence),
            // 没有上下文证据时退回宿主播放位（旧测试/退化路径）。
            None => playing,
        }
    }

    /// 本块是否允许写出内容。**三道门共用这一个谓词**。
    ///
    /// 【为什么必须只有一个】此前三道门各写各的：`capture_should_emit` 的第一道放行
    /// 起播窗口（`start_window && !repeated_nonzero`），而 `capture_stage` 的第二道只看
    /// `allow_output`，于是前者放行的每一块都被后者淡成零 —— "窗口内输出应当连续"
    /// 这条承诺从未生效，用户听到的仍然是起播那一下咔。
    ///
    /// 【真值表】离线 / prefetch：永远允许（它们的输出稍后才被播放，此刻的传输状态
    /// 与内容正确性无关，且重复请求可能是参数变化后的重算）。实时：`allow_output`
    /// 为真，或本 pass 的计数器窗口还开着且内容不是"逐块相同的非零重复"。
    pub(super) fn emit_allowed(evidence: Option<BlockEvidence>) -> bool {
        match evidence {
            Some(evidence) => match evidence.stream {
                ProcessStream::Offline | ProcessStream::Prefetch => true,
                ProcessStream::Realtime => {
                    // 【为什么起播窗口要放行】窗口内的前段可能是静音；按
                    // `allow_output == false` 清掉它，内容出现时就是一次零→内容的
                    // 阶跃（"咔"）。窗口本身是"宿主刚开始播放"的证据，输出应当
                    // 连续。`repeated_nonzero` 仍然阻止 FL 停播继续出声。
                    evidence.allow_output || (evidence.start_window && !evidence.repeated_nonzero)
                }
            },
            None => true,
        }
    }

    /// 已发布的**处理结果**是否对应当前活动 take。
    ///
    /// 【为什么只比 take、不比编辑代次】编辑代次在会话那一侧，音频线程取不到。而"曲线
    /// 改了但合成还没跑完"这一档若回落到原始磁带，用户刚调完音高就会听到**未处理的原声**
    /// —— 那是倒退。只比 take 号：曲线编辑不改 take，于是仍然读处理结果（听到上一版处理，
    /// 与既有行为一致）；换 take 才回落。
    /// 此刻音频线程**能不能**服务一份已发布的快照。
    ///
    /// 【为什么需要它】「渲染中」此前绑在"有没有一个渲染任务"上，而那回答的是
    /// "后台在做一件事"，不是"你听到的是不是旧的"。一次**刷新**（旧快照仍可服务）
    /// 在听感上什么都没发生，把它显示成「渲染中」等于把「后台在忙」说成「你听到的是错的」。
    ///
    /// capture：有素材且（处理结果或原始磁带）能对上当前 take；
    /// ARA：发布过一份 prepared 快照。
    pub(crate) fn has_serviceable_snapshot(&self) -> bool {
        if self.is_bound() || self.bound_once.load(Ordering::Acquire) {
            return self.prepared.lock_or_recover().is_some();
        }
        self.capture.has_material() && (self.processed_ready() || self.raw_tape_ready())
    }

    pub(super) fn processed_ready(&self) -> bool {
        if !self.capture.has_material() {
            return false;
        }
        let revision = self.capture.revision();
        self.capture_ready_revision.load(Ordering::Acquire) == revision
            // 【为什么不能 any()】实际读取的是
            // `snapshots[snapshot_index_for_rate(...)]`；只就绪另一份发布器时
            // `any()` 会误判"就绪"，随后在空发布器上逐样本写零 ⇒ 从有声阶跃到零。
            && self.processed_snapshot_ready()
    }

    /// 已发布的**原始磁带**是否对应当前活动 take。
    ///
    /// 【为什么要比 take 号】否则换 take 之后会继续播上一份原始磁带 —— 用户听到的是
    /// 上一次录制的内容，而界面上已经是新 take。
    pub(super) fn raw_tape_ready(&self) -> bool {
        if !self.capture.has_material() {
            return false;
        }
        self.raw_tape_revision.load(Ordering::Acquire) == self.capture.revision()
            && self.raw_tape.is_ready()
    }

    /// 每个音频块的**观察与捕获**：只依赖输入总线与工程位置，**不依赖输出形状**。
    ///
    /// 【为什么必须与输出阶段分开 —— 这是"录制与输出全静音"的一个直接原因】
    /// 这两件事此前都长在 [`Self::capture_stage`] 里，而后者被 `process` 在
    /// `num_samples == 0 || num_outputs == 0` 的早退**之后**才调用。于是"宿主没接我们的
    /// 输出总线"这一个与录制**无关**的事实，会让插件：
    ///
    ///   * 永远捕获不到任何东西（录制静音）；
    ///   * `saw_context` 永不置位 ⇒ 界面上的录制键一直是灰的（连录都录不了）。
    ///
    /// 录制只关心两件事：宿主给的**工程位置**、宿主给的**输入**。
    ///
    /// 捕获观察的**唯一**实现：吃一个中立块与中立时间事实。
    ///
    /// 【为什么块与时间分开】缓冲（`InputBlock`）描述"这一段样本是什么"，时间事实
    /// （`BlockContext`）描述"它在宿主时间轴上处于哪一刻"。两者来源不同：VST3 把它们
    /// 分别放在 `ProcessData` 与 `ProcessContext`，CLAP 放在 `clap_process_t` 与
    /// `clap_event_transport_t`。合成一个结构只会逼每种格式再造一次。
    pub(crate) fn capture_observe_block(
        &self,
        block: crate::capture::recorder::InputBlock<'_>,
        stream: ProcessStream,
        context: impl Into<crate::block_context::BlockContext>,
        effective_position: Option<i64>,
    ) -> Option<BlockEvidence> {
        let context = context.into();
        let capture = self.capture();
        // 【为什么离线也要记】它决定前端显示哪一条引导：走过 bounce 的宿主可以
        // "点一次 Capture 然后导出"，而实时宿主必须真的播一遍。
        if stream == ProcessStream::Offline {
            capture.note_offline();
        }
        // 【为什么采样率有兜底】宿主不填采样率的情形真实出现过，而没有率就无法把
        // 工程帧换算成秒，捕获会把每一块都当成"没有位置"丢掉（用户看到"录了 0.0 秒"）。
        // 声明过的率是同一件事的权威来源，用它兜底不引入新语义。
        let rate = if block.sample_rate.is_finite() && block.sample_rate > 0.0 {
            block.sample_rate
        } else {
            self.setup_sample_rate()
        };
        let playing = context.playing;
        let recording = context.recording;
        let requested_position = effective_position;
        // 块的起点就是调用方已经算好的有效位置（适配层用同一个值构造 `InputBlock`）。
        let effective_position = effective_position.unwrap_or(block.start);
        // 诊断环里的 `mode` 与宿主声明的处理模式同值（`ProcessStream` 的 index 就是它）。
        let mode = stream.index() as i32;
        // 【为什么未武装也要观察】观察位描述"宿主实际做了什么"，而录制按钮的门
        // （`canCapture`）读的正是 `saw_context`。此前观察发生在武装**之后**，于是
        // "必须先录一次才能录"——按钮永远是灰的，Capture 在所有宿主上都用不了。
        // 代价是几个原子写 + 一次缓冲形状检查（不分配、不读样本）。
        let playing_rising = capture.observe_with_stream(&block, stream);
        let was_recording = self.stream_recording[stream.index()].swap(recording, Ordering::AcqRel);
        let recording_rising = recording && !was_recording;
        // 【为什么要在相位判定之前记】`note_stream_geometry` 的"音频在流动"证据
        // 来自本块的指纹与上一块的比较；晚一步记录就永远读到上一块的结论。
        //
        // 【为什么零帧块不记】它是参数 flush，不代表时间轴在走。把它记成一次"内容
        // 变化"会让紧随其后的真实块被当成新素材（多出一块本不该有的位移）。
        let mut block_fingerprint_value = 0_u64;
        let mut block_silent = true;
        if block.frames > 0 {
            // 【一次扫描给出两个结论】内容指纹（重复投递判定）与静音（休止判定）
            // 都要遍历整块；分开写就是两遍。见 `block_fingerprint`。
            let (fingerprint, silent) = block_fingerprint(&block);
            block_fingerprint_value = fingerprint;
            block_silent = silent;
            self.streams[stream.index()].note_activity(fingerprint);
            // 【边界连续性探针】相邻块在时间上并不重叠，尾/头点积没有意义；
            // 这里量的是边界处的一阶差分（见 `note_boundary`）。
            self.streams[stream.index()].note_boundary(block.planes[0]);
            // 【T12：不再要求 `has_audio()`】宿主在 pre-roll 期间标 `silence_flags` /
            // 给空输入平面是**正常**的（`capture.rs` 的 `let silent = !block.has_audio();`
            // 就在用同一语义判定"这一块是静音"）。把它当成"没有证据"，等于告诉自己
            // "宿主标了静音 ⇒ 不是静音" —— 整段起播窗口的静音一次都记不下来，
            // `take_pre_roll` 永远是 0。空平面与全零平面对本判据是同一件事。
            //
            // 注意：`has_audio()` 的其它读点（"这条总线接没接"）保持原样，本次只改
            // 沉默累积这一个调用点。
            self.streams[stream.index()].note_block_silence(silent);
        }
        // 【为什么位置是否推进要按流记】它决定"停播时要不要清输出"与捕获的
        // lookbehind。两条流的块会交替到达；跨流比较会把 prefetch 的移动当成
        // 实时流“在前进”的证据（用户听到的开头小段循环）。
        // 【处理 pass 必须先于 HostClock】mode=0 的冻结预览 raw 固定、kPlaying=0；
        // 若先走实时会话，它会在 1 秒起播窗口后被判成 Paused，预览永远只录 1 秒。
        // 【这一遍是渲染还是实时监听】见 `CapturePassKind`。只喂实时流：prefetch 与
        // offline 的节奏不是"宿主在按墙钟喂我们"，它们的速度不说明任何事。
        if stream == ProcessStream::Realtime {
            self.processing_pass.note_feed_progress(
                u32::try_from(block.frames).unwrap_or(u32::MAX),
                rate,
                self.processing_pass.is_offline(),
                playing,
            );
        }
        let stream_time = StreamTime::from_context(&context);
        let phase_before = SessionPhase::from_code(
            self.streams[stream.index()]
                .session_phase
                .load(Ordering::Acquire),
        )
        .unwrap_or_default();
        let processing = if let Some(position) = requested_position {
            Some(ProcessingBlock {
                kind: ProcessingKind::Offline,
                pass_id: self.processing_pass.pass_id(),
                local_start: position,
                rebase_frames: 0,
                new_pass: position == 0,
            })
        } else if stream != ProcessStream::Realtime {
            // prefetch 的 raw 是渲染进度，不是播放头；从它进入预览会把 cursor 建在
            // 错误的位置上。预览只认实时流。
            None
        } else {
            // 预览确认要知道 HostClock 此刻在哪个域：Event 域里候选块写的是
            // 本地位置（raw - origin），确认时不能再平移一次。
            let clock_domain = self.streams[stream.index()].clock_domain();
            let clock_is_local = clock_domain.is_event();
            let clock_offset = clock_domain.local_offset();
            let clock_pending = clock_domain == ClockDomain::PendingAbsolute;
            match self.processing_pass.note_preview_block(
                mode,
                context.project_time_samples,
                block.frames,
                rate,
                block_fingerprint_value,
                block_silent,
                playing,
                self.capture_preview_allowed(),
                phase_before,
                capture.capture_started(),
                self.setup_process_mode(),
                self.event_origin_samples(),
                stream_time.music,
                stream_time.tempo,
                clock_is_local,
                clock_offset,
                clock_pending,
                &self.pass_sequence,
            ) {
                PreviewDecision::Block(processing) => Some(processing),
                PreviewDecision::None => None,
            }
        };
        let mut stream_block = if let Some(processing) = processing {
            self.capture()
                .set_preview_active(processing.kind == ProcessingKind::FrozenPreview);
            self.note_processing_block(stream, context, block.frames, processing)
        } else {
            self.capture().set_preview_active(false);
            // 【这一块的样本交给位置证明】只有钉住喂入流才值得比（见
            // `CaptureStore::feed_anchor_probed_with_candidate`），而「值不值得」由 `playback` 侧的
            // `feed_local` 判 —— 这里只负责把样本原样递过去。
            // 【空平面就是静音】宿主在 pre-roll 期间给空输入平面是正常形状；`&[]` 会让
            // 探测回答「太短 / 没信号」，两者都是「这一轮不定稿」。
            let probe = hifishifter_capture::anchor_proof::ProbeBlock {
                left: block.planes[0].unwrap_or(&[]),
                right: block.planes[1].unwrap_or(&[]),
                frames_before: 0,
            };
            self.note_stream_block_at_probed(
                stream,
                context,
                block.frames,
                playing_rising,
                recording_rising,
                Some(effective_position),
                Some(probe),
            )
        };
        // 【候选期间位置不可发布】HostClock 可能已经把 PendingAbsolute 探针走完
        // 并落成 Project；但预览还没确认，把宿主光标（现场 70.375 s）画出去就是
        // 用户看到的那次跳变。候选确认后由处理 pass 的 cursor 接管发布。
        if self.processing_pass.phase() == PreviewPhase::Candidate {
            // 候选块由 HostClock 按 raw / R2 记账写入（transport_active 已在
            // note_stream_geometry 里由“候选”这一事实打开）；位置在确认前不可发布。
            stream_block.position_trusted = false;
            stream_block.publish_deferred = true;
        }
        if stream_block.new_pass {
            self.clear_rung_latch();
        }
        // 新播放会话：允许同一区间再出音一次。
        if stream == ProcessStream::Realtime && (playing_rising || stream_block.new_epoch) {
            self.rt_last_emitted_valid.store(false, Ordering::Release);
            // 【为什么帧数也要清】起播第一块与停播最后一块可能同起点、同长度；
            // 只清 `valid` 已经足够，但把帧数一并归零让"下一次比较"不依赖旧值。
            self.rt_last_emitted_frames.store(0, Ordering::Release);
            // 【T3：新的播放会话从零开始】读位置也必须清：上一轮停在任意位置，
            // 新会话第一块的位置天然与它不同 —— 那不是读游标跳变，是一次新的起播。
            self.rt_last_read_position.store(0, Ordering::Release);
        }
        // 【几何量一律用工程位置】循环切分、循环区间与门控都在**工程时间**上定义。
        // 钉住喂入流里 `position` 是磁带帧号（从 0 起），拿它算出来的切分与区间会
        // 整体偏移片段起点的距离 —— 那正是"处理结果出现在错误的时间上"。
        let spatial_position = if stream_block.project_position_valid {
            stream_block.project_position
        } else {
            stream_block.position
        };
        let split = self.block_split(context, block.frames, rate, spatial_position);
        let (cycle_start, cycle_end) = self
            .cycle_region(context, rate, spatial_position)
            .map_or((None, None), |(start, end)| (Some(start), Some(end)));
        let allow_output = self.allow_output_for(
            stream,
            &block,
            spatial_position,
            stream_block.phase,
            playing_rising,
            recording_rising,
        );
        // 【为什么捕获不再需要外面的门】`on_block` 自己先读一次 `is_armed` 就早退，
        // 代价与这里再判一次相同；而少一层门就少一处"两个判据漂移"的机会。
        let mut outcome = crate::capture::CaptureBlockOutcome::Idle;
        for (index, part) in split.iter().enumerate() {
            let planes = [
                slice_plane(block.planes[0], part),
                slice_plane(block.planes[1], part),
            ];
            let sub = crate::capture::recorder::InputBlock {
                start: part.position,
                frames: part.frames,
                sample_rate: block.sample_rate,
                planes,
                playing,
            };
            let part_outcome = capture.on_block_with_context(
                sub,
                BlockContext {
                    stream,
                    capture_epoch: self.capture().capture_epoch(),
                    playing,
                    recording,
                    phase: stream_block.phase,
                    playing_rising,
                    recording_rising,
                    cycle_wrap: stream_block.cycle_wrap,
                    cycle_start,
                    cycle_end,
                    new_pass: stream_block.new_pass,
                    transport_active: stream_block.transport_active,
                    start_window: stream_block.start_window,
                    epoch: stream_block.epoch,
                    new_epoch: index == 0 && stream_block.new_epoch,
                    rebase_frames: if index == 0 {
                        stream_block.rebase_frames
                    } else {
                        0
                    },
                    part: index.min(u8::MAX as usize) as u8,
                    advancing: stream_block.activity_moving,
                    resync: stream_block.resync,
                    resync_limit_frames: stream_block.resync_limit_frames,
                    // 循环切分的第二段不是起播起点：前导静音/钉住纠正只属于第一段。
                    preceding_silent_frames: if index == 0 {
                        stream_block.preceding_silent_frames
                    } else {
                        0
                    },
                    counted: index == 0 && stream_block.counted,
                    position_source: stream_block.position_source,
                    discard_pre_roll: index == 0 && stream_block.discard_pre_roll,
                    // 记账域位置：起播窗口里宿主位置被钉住，`part.position` 已经是插件
                    // 按块长推进后的值，与宿主管道域不同（见 `BlockContext` 的说明）。
                    raw_start: stream_block.raw_start,
                    position_trusted: stream_block.position_trusted,
                    publish_deferred: stream_block.publish_deferred,
                    prune_before: if index == 0 {
                        stream_block.prune_before
                    } else {
                        0
                    },
                    pass_sequence: self.pass_sequence.load(Ordering::Acquire),
                    transport_generation: stream_block.transport_generation,
                    preview: stream_block.preview,
                },
            );
            outcome = if index == 0 {
                part_outcome
            } else {
                combine_capture_outcomes(outcome, part_outcome)
            };
        }
        let _ = stream_block.timebase;
        // 【Capture / 离线本地时钟】Event FX 捕获时 kPlaying 可能全程为 0，
        // 而捕获仍在按块推进；把这条本地位置发布给 TransportClock，前端才能
        // 用 60 Hz 视觉播放头画带子。停播/未录制时 playing=false，不贡献播放位。
        if let Some(clock) = self.clock.get() {
            let recording = matches!(outcome, crate::capture::CaptureBlockOutcome::Capturing);
            if stream == ProcessStream::Prefetch {
                // prefetch 的位置是渲染进度，不是播放头；不能发布到 UI。
            } else if !self.capture.is_armed() && stream != ProcessStream::Offline {
                // 未武装的实时块不贡献 Capture 时钟；否则每个宿主块都会推进
                // sample_seq，前端会把空采样当成新读数。
            } else if !stream_block.position_trusted {
                // 【证据不足不发布】PendingAbsolute 期间宿主报的是绝对域预卷
                // （现场 60.000 s）；把它画出去就是用户看到的“光标跳到 60 s 再跳回”。
                // 保持上一位置，等域解析完成再发布。
                clock.hold_capture();
            } else {
                // 【发布 UI 播放头，不是喂入位置】`position` 是宿主喂这块内容的工程
                // 位置（磁带记账域）；VEGAS 的渲染缓存喂入领先它自己的播放头一个预热
                // 窗（见 `playhead_offset` 的维护说明），UI 必须减掉它才能与宿主光标
                // 对齐。无窗口的宿主（REAPER 等）修正量恒为 0，行为不变。
                // 【发布的是工程位置】钉住喂入流的 `position` 是磁带帧号（从 0 起），
                // 把它画出去会让 UI 播放头从 0 开始 —— 而声音在工程 28 s。
                if !stream_block.project_position_valid {
                    clock.hold_capture();
                } else {
                    clock.publish_capture_block(
                        (stream_block
                            .project_position
                            .saturating_sub(stream_block.playhead_offset))
                            as f64
                            / rate.max(1.0),
                        recording || stream == ProcessStream::Offline || stream_block.preview,
                        stream == ProcessStream::Offline,
                        stream_block.preview,
                        self.capture().capture_epoch(),
                    );
                }
            }
        }
        self.note_block_trace(
            context.state_bits(),
            mode,
            stream,
            stream_block.raw_start,
            stream_block.position,
            block.frames,
            playing,
            stream_block.phase,
            playing_rising,
            stream_block.cycle_wrap,
            split.count,
            stream_block.had_previous,
            allow_output,
            outcome.code(),
            capture.capture_started(),
            stream_time,
            rate,
            stream_block.counted,
        );
        Some(BlockEvidence {
            stream,
            position: stream_block.position,
            project_position: stream_block.project_position,
            project_position_valid: stream_block.project_position_valid,
            anchor_absence: stream_block.anchor_absence,
            frames: block.frames,
            playing,
            recording,
            playing_rising,
            recording_rising,
            phase: stream_block.phase,
            had_previous: stream_block.had_previous,
            allow_output,
            start_window: stream_block.start_window,
            transport_active: stream_block.transport_active,
            transport_paused: SessionPhase::from_code(
                self.streams[stream.index()]
                    .session_phase
                    .load(Ordering::Acquire),
            ) == Some(SessionPhase::Paused),
            repeated_nonzero: stream_block.repeated_nonzero,
            cycle_wrap: stream_block.cycle_wrap,
            rebase_frames: stream_block.rebase_frames,
            split,
            capture_epoch: self.capture().capture_epoch(),
            processing: processing.map_or(0, |block| block.kind.code()),
            position_trusted: stream_block.position_trusted,
            playhead_offset: stream_block.playhead_offset,
            publish_deferred: stream_block.publish_deferred,
            prune_before: stream_block.prune_before,
            pass_sequence: self.pass_sequence.load(Ordering::Acquire),
            transport_generation: stream_block.transport_generation,
            preview: stream_block.preview,
        })
    }

    /// VST3 适配层：把宿主 `ProcessData` 变成中立块，再走同一条捕获逻辑。
    ///
    /// 【为什么留着它】它是 VST3 音频回调唯一认识的形状；真正的观察在
    /// [`Self::capture_observe_block`] 里。CLAP 侧从 `clap_audio_buffer_t` 直接造
    /// `InputBlock`，两边之后走的是同一段代码。
    /// # Safety
    /// `data` 必须指向宿主本次音频回调传入、且本次调用期间可读的
    /// `ProcessData`（与 [`crate::audio_abi::validate`] 的前提一致）。
    pub unsafe fn capture_observe(
        &self,
        data: *mut crate::audio_abi::ProcessData,
        context: crate::block_context::BlockContext,
    ) -> Option<BlockEvidence> {
        // SAFETY: 调用方保证 data 在本回调期间可读。
        let mode = unsafe { (*data).process_mode };
        let stream = ProcessStream::from_mode(mode)?;
        let rate = if context.sample_rate.is_finite() && context.sample_rate > 0.0 {
            context.sample_rate
        } else {
            self.setup_sample_rate()
        };
        // 【为什么起点先按工程位置给】离线 pass 的本地起点由 `observe_input_block`
        // 算出来并覆盖（它必须先记账再观察）。这里传工程位置只是让非离线块有一个
        // 与 `capture_view` 契约一致的值。
        // SAFETY: 与 `audio_process_inner` 同一份宿主提供的 ProcessData；切片只在本次
        // 回调内有效，而消费方同步读完就返回。
        let block = unsafe {
            crate::audio_abi::capture_view(
                data,
                context.project_time_samples,
                rate,
                context.playing,
            )
        };
        self.observe_input_block(block, context, stream)
    }

    /// 把宿主音频喂进共享捕获路径；返回"本块位置是否可信"。
    ///
    /// 【为什么返回 bool 而不是证据结构】证据里的相位、切分与门控是 VST3 音频通路的
    /// 输入；别的格式要的只是"这一块的位置能不能当绝对位置用"。
    pub fn capture_block(
        &self,
        block: crate::capture::recorder::InputBlock<'_>,
        stream: ProcessStream,
        context: impl Into<crate::block_context::BlockContext>,
        effective_position: Option<i64>,
    ) -> bool {
        self.capture_observe_block(block, stream, context, effective_position)
            .is_some_and(|evidence| evidence.position_trusted)
    }

    /// 循环区域在工程采样域中的 `[start, end)`（`None` = 元数据不足）。
    ///
    /// 【为什么返回整个区域而不只是起点】循环身份 = `(loop_start, loop_end)`：
    /// 只按起点分组会把"用户改了循环长度后在同一位置录的两次"误合成一个区域。
    /// 终点同时是投影合成时的区域长度来源，两处各算一次长度必然漂移。
    ///
    /// 【为什么用音乐时间算】`ProcessContext` 不提供"循环终点对应的采样位置"，
    /// 但给了 `projectTimeMusic` / `cycleStartMusic` / `cycleEndMusic` / `tempo`。
    /// 三者有效时，`(music − cycleStartMusic) × 60/tempo × rate` 就是本块起点到
    /// 循环起点的帧数；`(cycleEnd − cycleStart) × 60/tempo × rate` 是区域长度。
    pub(super) fn cycle_region(
        &self,
        context: impl Into<crate::block_context::BlockContext>,
        rate: f64,
        position: i64,
    ) -> Option<(i64, i64)> {
        let context = context.into();
        let time = StreamTime::from_context(&context);
        if !time.cycle_active || !time.cycle_valid {
            return None;
        }
        let (Some(tempo), Some(music)) = (time.tempo, time.music) else {
            return None;
        };
        // 【为什么不用 `!(tempo > 0.0)`】Clippy 的 `neg_cmp_op_on_partial_ord`
        // 会在 `f64` 上拒绝否定比较；这里要同时挡住 0、负值与 NaN。
        if !tempo.is_finite() || tempo <= 0.0 {
            return None;
        }
        let loop_beats = time.cycle_end_music - time.cycle_start_music;
        if !loop_beats.is_finite() || loop_beats <= 0.0 {
            return None;
        }
        let beats = music - time.cycle_start_music;
        let start = position
            .saturating_sub((beats * 60.0 / tempo * rate).round() as i64)
            .max(0);
        let end = start.saturating_add((loop_beats * 60.0 / tempo * rate).round() as i64);
        (end > start).then_some((start, end))
    }

    /// 计算循环边界切分。只有在 cycle 元数据完整、且本块确实横跨 loop 终点时才切。
    ///
    /// 【为什么用音乐时间算】`ProcessContext` 不提供“循环终点对应的采样位置”，但
    /// 给了 `projectTimeMusic` / `cycleEndMusic` / `tempo`。三者有效时，
    /// `(cycle_end − project_time_music) × 60/tempo × rate` 就是本块到终点的帧数。
    pub(super) fn block_split(
        &self,
        context: impl Into<crate::block_context::BlockContext>,
        frames: usize,
        rate: f64,
        position: i64,
    ) -> BlockSplit {
        let context = context.into();
        let time = StreamTime::from_context(&context);
        let (Some(tempo), Some(music)) = (time.tempo, time.music) else {
            return BlockSplit::whole(position, frames);
        };
        if !time.cycle_active || !time.cycle_valid {
            return BlockSplit::whole(position, frames);
        }
        let loop_beats = time.cycle_end_music - time.cycle_start_music;
        // 【为什么写成 `<= 0.0` 而不是 `!(x > 0.0)`】两者在有限数上等价，但否定的
        // 比较让"这里到底要不要 NaN"变得要读者自己想。这里要的就是"循环长度必须是正的"
        // 这一个陈述。
        if loop_beats <= 0.0 {
            return BlockSplit::whole(position, frames);
        }
        let beats_to_end = time.cycle_end_music - music;
        let to_end = (beats_to_end * 60.0 / tempo * rate).round();
        // 同上：直接陈述"到循环尾的距离必须是正的、且必须在本块之内"。
        if to_end <= 0.0 || to_end >= frames as f64 {
            return BlockSplit::whole(position, frames);
        }
        // 【为什么长度从 `cycle_region` 取】区域起点与终点是同一个计算；
        // 这里再乘一遍 `loop_beats` 就是第二份真相，迟早与捕获身份漂移。
        let Some((region_start, region_end)) = self.cycle_region(context, rate, position) else {
            return BlockSplit::whole(position, frames);
        };
        let length = region_end - region_start;
        if length <= 0 {
            return BlockSplit::whole(position, frames);
        }
        let to_end = to_end as usize;
        let wrapped = position
            .saturating_add(to_end as i64)
            .saturating_sub(length)
            .max(0);
        self.cycle_splits.fetch_add(1, Ordering::Relaxed);
        BlockSplit::split(
            SubBlock {
                position,
                input_offset: 0,
                frames: to_end,
            },
            SubBlock {
                position: wrapped,
                input_offset: to_end,
                frames: frames - to_end,
            },
        )
    }

    /// 本块是否允许写出内容。
    ///
    /// 【真值表】离线/prefetch：永远允许（它们的输出稍后才被播放，此刻的传输状态
    /// 与内容正确性无关）。实时：`kPlaying`、本流推进、或“这个区间还没出过音”
    /// 允许；同一区间在停播光标处重复到达则抑制（避免小段循环/嗡嗡声）。
    pub(super) fn allow_output_for(
        &self,
        stream: ProcessStream,
        block: &crate::capture::recorder::InputBlock<'_>,
        position: i64,
        phase: TransportPhase,
        playing_rising: bool,
        recording_rising: bool,
    ) -> bool {
        // 【bound 实例必须一起参与】此前这里对 ARA 实例直接返回真，理由是"它的
        // 停播即静音由 `capture_should_emit` 读 `kPlaying` 决定"。而 `kPlaying` 在
        // 预取 / 擦洗 / 循环折返上会被宿主合法地报成 0（见那里的说明），于是那条
        // 通路既没有位置判据、又依赖一个不可靠的位 —— 每一块被误判的块都被整块
        // 淡成零。现在两条通路共用同一个谓词（这也是 `emit_allowed` 文档要求的
        // "三道门只认一个判据"）：位置在推进 ⇒ 这是新内容，绝不能因为播放位缺席
        // 就丢掉；位置钉住且反复到达同一处 ⇒ 才是该淡出的嗡鸣形态。
        // 【零帧块不参与门控】它是参数 flush，不代表时间轴在走；把它算进
        // "连续多少块没推进"会让紧随其后的真实块被吞掉 10–20 ms。
        if block.frames == 0 {
            return true;
        }
        match stream {
            ProcessStream::Offline => true,
            // prefetch 的输出稍后才被播放；重复请求可能是参数变化后的重算，
            // 抑制会留下旧结果。
            ProcessStream::Prefetch => true,
            ProcessStream::Realtime => {
                if playing_rising || recording_rising {
                    self.gate_resting_run.store(0, Ordering::Release);
                    return true;
                }
                // 【重复的判据只有"起点相同"】块长**不参与**：宿主的块长会变（实测
                // VEGAS 在 1200/848 之间交替），而同一段内容被重复投递时起点不变。
                // 把块长拌进来，重复抑制在块长交替的宿主上就完全失效 —— 停播时每块
                // 都被当成新内容放行，用户听到的是固定光标处那一小段在循环。
                let same = self.rt_last_emitted_valid.load(Ordering::Acquire)
                    && self.rt_last_emitted_start.load(Ordering::Acquire) == position;
                let quiet = phase == TransportPhase::Resting || same;
                if !quiet {
                    self.gate_resting_run.store(0, Ordering::Release);
                    return true;
                }
                // 【T20：单块抖动不静音】见 `gate_resting_run` 的字段说明。
                //
                // 【为什么不用 `kPlaying` 当分界】试过，会把 FL Studio 的回归打破：
                // 那边停播时 `kPlaying` 常置 1，而同一位置的重复块**必须**被淡出，
                // 否则固定光标处同一小段会被反复重写（用户听到嗡嗡声）。因此判据
                // 只能是"连续多少块不推进"——`a_repeated_realtime_block_is_silenced`
                // 与 `a_pinned_block_with_playing_one_is_silenced` 两条用例把这个
                // 契约钉在两侧：单块抖动必须出声，连续不推进必须淡出。
                let run = self.gate_resting_run.fetch_add(1, Ordering::AcqRel) + 1;
                if run < GATE_SETTLE_BLOCKS {
                    return true;
                }
                self.repeats_suppressed.fetch_add(1, Ordering::Relaxed);
                false
            }
        }
    }

    /// 记录“本块确实写出了内容”（由 [`Self::capture_stage`] 在写入分支调用）。
    pub(super) fn note_emitted(&self, evidence: Option<BlockEvidence>) {
        let Some(evidence) = evidence else {
            return;
        };
        if evidence.stream != ProcessStream::Realtime
            || self.is_bound()
            || self.bound_once.load(Ordering::Acquire)
        {
            return;
        }
        // 【T3：读位置单独记一份】输出侧按 `position` 读快照；跳变就是读游标阶跃。
        // 【为什么连帧数一起记】下一块的"预期续接"是 `位置 + 帧数`；只记位置会把
        // 每一次正常推进都算成跳变（见 `read_position_jump`）。
        self.rt_last_read_position
            .store(evidence.position, Ordering::Release);
        self.rt_last_read_frames.store(
            u32::try_from(evidence.frames).unwrap_or(u32::MAX),
            Ordering::Release,
        );
        self.rt_last_read_pass.store(
            self.streams[ProcessStream::Realtime.index()]
                .pass
                .load(Ordering::Acquire),
            Ordering::Release,
        );
        self.rt_last_emitted_start
            .store(evidence.position, Ordering::Release);
        self.rt_last_emitted_frames.store(
            u32::try_from(evidence.frames).unwrap_or(u32::MAX),
            Ordering::Release,
        );
        self.rt_last_emitted_valid.store(true, Ordering::Release);
    }

    /// 测试专用：直接写"上一块读到哪个位置"（T3 判据的唯一输入）。
    #[cfg(test)]
    pub(crate) fn note_read_position_for_test(&self, position: i64) {
        self.rt_last_read_position
            .store(position, Ordering::Release);
    }

    /// 测试专用：写"上一块读了多少帧"（预期续接的第二个输入）。
    #[cfg(test)]
    pub(crate) fn note_read_frames_for_test(&self, frames: u32) {
        self.rt_last_read_frames.store(frames, Ordering::Release);
    }
    /// 测试专用：标记"上一块写出过内容"（T3 判据的第二个输入）。
    #[cfg(test)]
    pub(crate) fn mark_emitted_for_test(&self) {
        self.rt_last_emitted_valid.store(true, Ordering::Release);
    }
    /// 【T3】这一块的读位置与上一块差了多少帧（`None` = 不存在跳变）。
    ///
    /// 四条纪律（都是纯函数，可单测）：
    /// 1. **没有上一块就不存在跳变**：`rt_last_read_position <= 0` 或上一块没写出过
    ///    内容 ⇒ `None`。否则会话刚开始的两次不同位置会被当成跳变。
    /// 2. **跨 pass 不是跳变**：那是"重新开始"，由起播接缝处理。
    /// 3. **位置相同不是跳变**。
    /// 4. **小于一个淡化带的差被淡化吸收**：那种场合读快照的那一小段与上一块只差几帧，
    ///    64 帧的交叉淡化足够；再淡一次反而多一次能量塌陷。
    pub(super) fn read_position_jump(&self, evidence: Option<BlockEvidence>) -> Option<u64> {
        let evidence = evidence?;
        // 【循环回卷不是跳变】回卷让块首回到循环起点，而本函数的判据是"本块起点与
        // 上一块终点的差"。不排除它，每一圈都会多装一次接缝淡化（每圈开头一下咔）。
        if evidence.cycle_wrap || evidence.rebase_frames != 0 {
            // 循环回卷与时间基切换都让块首变化，但音频是连续的；那不是读游标跳变。
            return None;
        }
        // 【不可信的位置不参与判据】PendingAbsolute 的预卷块位置可能仍在绝对域，
        // 拿它和上一块比只会制造一次假跳变。预览 cursor 是另一条本地时间轴，
        // 与实时流的读游标无关。
        if !evidence.position_trusted || evidence.preview {
            return None;
        }
        // 【起播窗口里的位置纠正不是 seek】宿主可能在 pre-roll 里先报一个陈旧位置，
        // 再回到真实播放头；那不是读游标跳变，不该装一次起播淡入。
        if evidence.start_window {
            return None;
        }
        let previous = self.rt_last_read_position.load(Ordering::Acquire);
        let previous_frames = i64::from(self.rt_last_read_frames.load(Ordering::Acquire));
        if previous <= 0 || !self.rt_last_emitted_valid.load(Ordering::Acquire) {
            return None;
        }
        // 【跨 pass 不是跳变】pass 边界是"重新开始"，不是"读游标跳了"。上一块输出的
        // 尾巴属于另一个位置的内容，拿它做交叉淡化只会叠出两段不相干信号。
        // 起播的接缝由 `Seam::FirstBlock` / `Seam::FadeIn` 在种类变化时处理。
        let pass = self.streams[ProcessStream::Realtime.index()]
            .pass
            .load(Ordering::Acquire);
        if pass != self.rt_last_read_pass.load(Ordering::Acquire) {
            return None;
        }
        // 【核心判据：预期续接，而不是"上一块起点"】上一块读了 `previous_frames` 帧，
        // 那么本块的起点**应当**是 `previous + previous_frames`。旧实现直接拿本块起点
        // 减上一块起点，于是任何连续播放（差值 = 块长 > 64）都被判成跳变 ⇒ 整块直通
        // 宿主原声 ⇒ 每一块都在干声与合成结果之间硬接一次。那就是"咔"。
        let expected = previous.saturating_add(previous_frames);
        let jump = evidence.position.saturating_sub(expected).unsigned_abs();
        (jump > u64::try_from(OUTPUT_DECLICK_FRAMES).unwrap_or(u64::MAX)).then_some(jump)
    }
    /// 诊断（基准测试 / 预热）进行中时，**实时**输出必须静音。
    ///
    /// 【为什么必须静音】诊断与实时音频线程抢同一批核（ORT 的 CPU EP 默认自旋
    /// 等待），线程预算只能降低概率，给不出"一定不出声"的保证。与独立 App 的音频
    /// 回调同一判据（`hifishifter_kernel::diagnostics_busy`，`src-tauri` 的 `mix.rs`
    /// 有同款注释）—— 此前只有 App 侧消费它，模块文档承诺的插件读数并不存在。
    ///
    /// 【为什么只压实时流】导出/bounce 的离线渲染要的是**产物**；诊断静音只对
    /// "现在正在听"负责，把离线产物也写成静音是最难发现的一类错误。
    ///
    /// 【为什么不动采集与时钟】`capture_observe` 是独立阶段照常录制，位置照常推进
    /// —— 静音的含义是"这段时间的输出是零"，不是"这块没发生过"。
    pub(super) fn diagnostic_silence_applies(evidence: Option<BlockEvidence>) -> bool {
        matches!(evidence, Some(evidence) if evidence.stream == ProcessStream::Realtime)
            && hifishifter_kernel::diagnostics_busy::active()
    }

    /// 音频线程上的 Capture **输出**阶段。
    ///
    /// 【为什么未录制时要早退而不是统一处理】本函数在**每个音频块**上被调用。
    /// 未录制时它只读几个原子就返回，代价与"没写这段代码"相同 —— 这是它能被放在
    /// 所有既有逻辑之前的前提。
    ///
    /// 【为什么录制中不走快照输出】正在录的那一段，插件手上还没有对应的素材；
    /// 输出上一次的快照会让用户听到**旧内容盖在新演奏上**。所以录制中按选项输出
    /// 直通（默认，让用户听到宿主原声）或静音。
    ///
    /// 【为什么捕获不在这里】见 [`Self::capture_observe`]：它必须发生在任何输出形状
    /// 判定之前，否则"宿主没接输出"会让录制一起失效。
    ///
    /// # 诊断静音
    ///
    /// 基准测试 / 预热进行中时，实时输出由 [`Self::diagnostic_silence_applies`] 压成
    /// 静音（见该判据的说明）—— 这是模块文档承诺的"诊断期间音频通路静音"在插件侧
    /// 的落点，与独立 App 音频回调同判据。
    /// # Safety
    /// `block` 的平面由宿主提供，非空平面至少含 `frames` 帧；本函数只在本回调内使用
    /// 它们，不保留任何指针。
    pub(crate) unsafe fn capture_stage(
        &self,
        block: &mut crate::audio_block::AudioBlock<'_>,
        evidence: Option<BlockEvidence>,
    ) -> CaptureStage {
        let capture = self.capture();
        let offline = block.is_offline() || self.processing_pass.is_offline();
        // 选项是无锁快照（见 `CaptureStore::options`）。
        let options = capture.options();
        // 去咔状态按进程流隔离；块长取宿主本回调声明的帧数。
        let stream = evidence.map_or(ProcessStream::Realtime, |evidence| evidence.stream);
        let frames = block.frames;
        // 【为什么先仲裁、再做防御性清空】录制中的输出是**宿主正在送进来的原声**
        // （用户监听自己），它不该被"停播重复抑制"影响 —— 那个判据描述的是"同一段
        // 内容又来了"，而录制中来的每一块都是要录的新内容。此前防御清空排在仲裁之前，
        // 于是一次误判就能把监听整块抹掉。
        let mut output = self.capture_output_with(evidence);
        // 【没有工程映射就不许读快照】快照是按**工程域**发布的（`origin_sample` 是
        // 片段的工程起点）。没有映射就等于"不知道这一块该读哪一段" —— 此时唯一
        // 诚实的输出是直通：它是宿主本来会播的东西，不引入任何新内容。此前这里
        // 照读不误，于是落在快照窗口之外的位置由 `layered` 回退宿主原声：
        // 读数说 `output=processed`，听感是"前 N 秒是原声"。
        if matches!(output, CaptureOutput::Processed | CaptureOutput::Raw)
            && evidence.is_some_and(|evidence| !evidence.project_position_valid)
        {
            // 【级别由原因决定，而不是由"没有位置"这个事实决定】见 [`AnchorAbsence`]：
            // 渲染开头的 1~4 块是 −102 dBFS 的数字静音与 128 帧的过短块，探测按设计
            // 不为它们定稿，直通输出的是**同一份静音** —— 一个样本都没变。那既不是
            // 故障，也不该长得像故障：它在现场与老缺陷同形，只会误导下一次判断。
            let absence = evidence.map_or(AnchorAbsence::Mapping, |e| e.anchor_absence);
            let level = if absence.is_expected() {
                log::Level::Debug
            } else {
                log::Level::Warn
            };
            hifishifter_kernel::log_limiter::emit_limited_key(
                level,
                "capture.no-project-mapping",
                format_args!(
                    "[capture] no project mapping for this block (reason={}); passing the host input \
                     through instead of reading a snapshot at an unknown position",
                    absence.as_str(),
                ),
            );
            output = CaptureOutput::PassThrough;
        }
        if output == CaptureOutput::Recording {
            // 录制中不锁存：录完之后的那一遍必须重新仲裁内容源。
            self.rung_locked.store(0, Ordering::Release);
        }
        // 【T3：读游标跳变 ⇒ 这一块做一次去咔】种类与代次都没变，但这一块读的位置与
        // 上一块不同（pass 边界、宿主纠正记账、流交接）。那时读快照等于把**另一段**
        // 内容写进总线 —— 一次单样本阶跃。判据在 `read_position_jump`，纯函数、可单测。
        //
        // 【为什么不再"整块直通"】直通本身就是**换了一个信号源**：一个块最长可达 6 s，
        // 把它整块换成宿主原声，前后各是一次硬切换 —— 用户听到的那一下"咔"其实是这个
        // 保护动作自己（代码自己的注释早就这么写过）。现在位置只有一个权威
        // （`note_stream_geometry` 的 R1–R4），跳变只可能发生在 pass 边界，而 pass
        // 边界本来就要重新开始，一次交叉淡化就够。
        if let Some(jump) = self.read_position_jump(evidence) {
            self.position_corrections.fetch_add(1, Ordering::Relaxed);
            self.max_correction_frames
                .fetch_max(jump, Ordering::Relaxed);
            self.force_declick[stream.index()].store(true, Ordering::Release);
        }
        self.output_token[stream.index()].store(self.output_token_for(output), Ordering::Release);
        self.note_output_rung(output);
        // 【防御】门控已经在 `vst3.rs` 里判过一次；这里再判一次实时流，避免未来
        // 改动绕过门控时把停播重复块写出去。ARA 实例保持原语义（不参与）。
        if output != CaptureOutput::Recording {
            if let Some(evidence) = evidence {
                if evidence.stream == ProcessStream::Realtime
                    && !Self::emit_allowed(Some(evidence))
                    && !self.is_bound()
                    && !self.bound_once.load(Ordering::Acquire)
                {
                    // 从上一块尾巴淡到零。本函数写满整块，**不能**再调 `clear_outputs`
                    // —— 那会把刚写好的淡出一起抹掉（见其文档）。
                    self.apply_gate_fade_out(stream, &mut block.output, frames);
                    return CaptureStage::Handled;
                }
            }
        }
        // 【诊断期间必须静音】见 [`Self::diagnostic_silence_applies`]。同一套淡出
        // 写法：淡到零并写满整块，不用再清（也**不能**再清）。
        if Self::diagnostic_silence_applies(evidence) {
            self.apply_gate_fade_out(stream, &mut block.output, frames);
            return CaptureStage::Handled;
        }
        match output {
            // 不介入：与改动前的 `return false` 完全等价，继续走既有快照通路。
            //
            // 【为什么快照没就绪时要 layered】这是 ARA 实例（`is_bound()` / `bound_once`）
            // 唯一会走到的输出分支。快照被 `clear_renderers()` / `stop_editor()` /
            // `document_closed()` 清空后，`copy_block_at` 的读闭包逐样本返回 `0.0`，
            // 而 `layered == false` 时 `audio_process_inner` 既不预清也不兜底 ——
            // 于是每个音频块都是纯零，用户听到的就是"有概率完全没声音"。
            // layered 让 `copy_block_layered_at` 在快照缺失处回退取宿主输入
            // （`snapshot.rs` 的 `input_at`），至少保住宿主原声而不是静音。
            CaptureOutput::Untouched => {
                let ready = self.processed_snapshot_ready();
                self.note_bound_snapshot_fallback(!ready);
                // 【layered 恒为真：bound 实例不得凭空写出静音】
                //
                // 这一支是 ARA 实例唯一会走到的输出通路。旧写法是 `layered: !ready`
                // —— 快照没就绪时回退宿主输入，就绪之后改成"快照之外逐样本写 0"。
                // 于是只要请求位置落在已发布快照的范围之外（越界预取、包尾对齐、
                // 快照重建瞬间的旧原点），那一块就变成一串**真正的零**，而宿主会把它
                // 烘进自己的 ARA 渲染缓存：之后每次播放都原样重放那些零，只有整段重渲
                // （用户说的"重新加载"）才清掉。
                //
                // 【为什么"回退宿主输入"才是 ARA 的正确语义】ARA 的播放渲染器本来就
                // 会收到这条 item 的**原始音频**作为输入总线，插件只负责"改哪一段"。
                // 实测（REAPER 7.85，快照尚未发布的那一段）：我们写出去的每一块都与
                // 源文件逐块峰值相同 —— 那就是这条输入总线。所以"我们没有内容"的地方，
                // 宿主原声恰好就是宿主本来会播的东西；写 0 等于我们单方面把它吞掉。
                // 反过来，宿主若在输入总线上给静音（ARA-only 宿主常这样），回退结果与
                // 旧行为**逐样本相同** —— 这个改动只可能把静音换成原声，不可能把原声
                // 换成静音。
                //
                // 【为什么这也让读数变真】`uncovered` / `input_peak` 只由分层拷贝记录。
                // `layered == false` 时它们恒为 `0` / `n/a`，于是"这一块有多少帧不是我们"
                // 在 ARA 通路上**从来不可见**——那正是"断断续续"查了三轮都没有读数的原因。
                CaptureStage::Snapshot {
                    source: SnapshotSource::Processed,
                    layered: true,
                }
            }
            CaptureOutput::Recording => {
                // 【为什么离线那一趟不监听】离线渲染（bounce / 导出）若只有一趟，直通会把
                // **输入原声**写进产物 —— 而用户会把它当成"处理后的结果"，那是最难发现的一类
                // 错误。静音是诚实的：这一趟的唯一作用是把素材拿进来；第二趟（解除武装后再
                // 导出）才是结果。实时播放则照旧监听，因为用户要听到自己正在录的东西。
                //
                // 【为什么 `!offline` 一个人不够】VEGAS 的 Render As **不置** `kOffline`
                // （现场整段 `setupProcessing mode=0`），于是"监视"这一位在渲染那一趟也为真
                // ⇒ 直通把输入原声写进产物。判据补上两条**宿主行为的正证据**：
                //
                //   * `pass_kind == Realtime`：这一遍没被速度 / 长度判成渲染；
                //   * `host_is_live`：宿主说它在播，或起播窗口还开着 —— "这一块会被真的
                //     播出来"。渲染那一趟 `kPlaying` 全程为 0，窗口 1 秒后就用掉了。
                //
                // 两条都成立才监听。`HFS_PASS_KIND=off` 只关掉前一条（回到第三轮的判据）。
                if live_monitor_allowed(
                    options.monitor,
                    offline,
                    self.processing_pass.pass_kind(),
                    evidence,
                ) {
                    // SAFETY: 与上面同一份数据；`pass_through` 自己会校验形状。
                    let _ = unsafe { block.pass_through() };
                    self.note_emitted(evidence);
                } else {
                    // 【为什么"不监听"必须显式清空】本分支**整块都不写**，而调用方拿到
                    // `Handled` 就立刻返回（见 `audio_process_inner`）—— 于是输出缓冲里
                    // 留着上一次的内容：in-place 宿主下那是**输入原声**（关掉监听反而
                    // 听得见），非 in-place 宿主下是未定义字节。本文件头那条纪律正是
                    // "只有本通路确实不写整块时才清"，这里就是那种情形。
                    block.clear_output();
                }
                self.apply_output_declick(stream, &mut block.output, frames);
                CaptureStage::Handled
            }
            // 【为什么区间外要直通】只录了 10 秒的素材不该把整条轨变成静音：快照覆盖的
            // 那段被替换成处理结果，其余保持宿主原声。见 `copy_block_layered`。
            CaptureOutput::Processed => {
                self.note_emitted(evidence);
                CaptureStage::Snapshot {
                    source: SnapshotSource::Processed,
                    layered: options.outside_passthrough,
                }
            }
            CaptureOutput::Raw => {
                self.note_emitted(evidence);
                CaptureStage::Snapshot {
                    source: SnapshotSource::Raw,
                    layered: options.outside_passthrough,
                }
            }
            // 【为什么与 `PassThrough` 输出相同】素材在，但还没有任何可播的版本；
            // 唯一诚实的输出仍是宿主原声（静音会让整条轨"哑掉"）。区别只在**读数**：
            // 这一档让界面能说"素材已就绪，等待合成"，从而把"合成没跑"暴露出来。
            // `capture_output` 已置好 `render_wanted`，actor 会补排一次合成。
            CaptureOutput::PendingSynthesis | CaptureOutput::PassThrough => {
                // SAFETY: 与上面同一份数据；`pass_through` 自己会校验形状。
                let _ = unsafe { block.pass_through() };
                self.note_emitted(evidence);
                self.apply_output_declick(stream, &mut block.output, frames);
                CaptureStage::Handled
            }
        }
    }
}
/// 录制中这一块该不该直通（= 让用户听到自己正在录的东西）。
///
/// 【为什么是一个纯函数】它是"渲染产物里混进输入原声"的唯一判据，而那条缺陷的
/// 现场读数与正确行为**完全同形**（都是 `output=recording`）。把它提成纯函数，
/// 三种形状（实时监听 / 渲染 / 宿主明说离线）就能被逐个断言。
///
/// 三条同时成立才监听：
///
///   * `monitor`：用户打开了监听；
///   * `!offline`：宿主明说这是离线渲染；
///   * `host_is_live`：宿主说它在播，或起播窗口还开着 —— "这一块会被真的播出来"；
///   * `pass_kind == Realtime`：这一遍没有被速度 / 长度判成渲染。
pub(super) fn live_monitor_allowed(
    monitor: bool,
    offline: bool,
    pass_kind: CapturePassKind,
    evidence: Option<BlockEvidence>,
) -> bool {
    if !monitor || offline {
        return false;
    }
    let host_is_live = evidence.is_none_or(|evidence| evidence.playing || evidence.start_window);
    host_is_live && (pass_kind == CapturePassKind::Realtime || !pass_kind_enabled())
}

/// 清掉一条流的**内容锚点候选**（所有候选字段一起）。
///
/// 【为什么一次全清】它们是一份证据的各个面：只清 `blocks` 会让上一份的 `last_end`
/// 被下一份接上；只清 `zero` 会让 `blocks` 继续数 —— 都会把单块放成确认。
fn clear_anchor_candidate(geometry: &StreamGeometry) {
    geometry
        .anchor_candidate_zero
        .store(NO_POSITION, Ordering::Release);
    geometry.anchor_candidate_kind.store(0, Ordering::Release);
    geometry.anchor_candidate_take.store(0, Ordering::Release);
    geometry
        .anchor_candidate_last_end
        .store(0, Ordering::Release);
    geometry.anchor_candidate_blocks.store(0, Ordering::Release);
    geometry
        .anchor_candidate_support_frames
        .store(0, Ordering::Release);
    geometry
        .anchor_candidate_first_before
        .store(0, Ordering::Release);
    geometry.anchor_candidate_misses.store(0, Ordering::Release);
    geometry
        .anchor_candidate_revision
        .store(0, Ordering::Release);
    geometry
        .anchor_candidate_first_raw
        .store(NO_POSITION, Ordering::Release);
}

/// 从每条流的原子量读出一份候选快照（没有候选 = `None`）。
fn load_anchor_candidate(geometry: &StreamGeometry) -> Option<AnchorProofCandidate> {
    let support_blocks = geometry.anchor_candidate_blocks.load(Ordering::Acquire);
    if support_blocks == 0 {
        return None;
    }
    Some(AnchorProofCandidate {
        zero: geometry.anchor_candidate_zero.load(Ordering::Acquire),
        kind: hifishifter_capture::anchor_proof::AnchorProofKind::from_code(
            geometry.anchor_candidate_kind.load(Ordering::Acquire),
        ),
        take: geometry.anchor_candidate_take.load(Ordering::Acquire),
        support_blocks,
        support_frames: geometry
            .anchor_candidate_support_frames
            .load(Ordering::Acquire),
        first_evidence_before: geometry
            .anchor_candidate_first_before
            .load(Ordering::Acquire),
        last_evidence_end: geometry.anchor_candidate_last_end.load(Ordering::Acquire),
        misses: geometry.anchor_candidate_misses.load(Ordering::Acquire),
        revision: geometry.anchor_candidate_revision.load(Ordering::Acquire),
        first_raw: geometry.anchor_candidate_first_raw.load(Ordering::Acquire),
    })
}

/// 把候选快照写回每条流的原子量（`None` = 清掉）。
fn store_anchor_candidate(geometry: &StreamGeometry, candidate: Option<AnchorProofCandidate>) {
    let Some(candidate) = candidate else {
        clear_anchor_candidate(geometry);
        return;
    };
    geometry
        .anchor_candidate_zero
        .store(candidate.zero, Ordering::Release);
    geometry
        .anchor_candidate_kind
        .store(candidate.kind.code(), Ordering::Release);
    geometry
        .anchor_candidate_take
        .store(candidate.take, Ordering::Release);
    geometry
        .anchor_candidate_last_end
        .store(candidate.last_evidence_end, Ordering::Release);
    geometry
        .anchor_candidate_blocks
        .store(candidate.support_blocks, Ordering::Release);
    geometry
        .anchor_candidate_support_frames
        .store(candidate.support_frames, Ordering::Release);
    geometry
        .anchor_candidate_first_before
        .store(candidate.first_evidence_before, Ordering::Release);
    geometry
        .anchor_candidate_misses
        .store(candidate.misses, Ordering::Release);
    geometry
        .anchor_candidate_revision
        .store(candidate.revision, Ordering::Release);
    geometry
        .anchor_candidate_first_raw
        .store(candidate.first_raw, Ordering::Release);
}

/// 本块用的锚点来源（`none` = 这一块没有工程位置）。
fn format_anchor_source(code: u8) -> &'static str {
    hifishifter_capture::project_map::AnchorSource::from_code(code)
        .map(|source| source.as_str())
        .unwrap_or("none")
}

/// `feed begin` 的 `probe=` 字段：`主相关/次优相关@实测 offset`。
///
/// 【为什么只在 `anchor=content` 时有值】另外两种来源是**位置规则**的结论，它们没有
/// 分数可言。给它们印一个 0 只会让读者以为「探测跑了但没找到」。
fn format_probe(score_bits: u32, second_bits: u32, offset: i64, source: u8) -> String {
    if hifishifter_capture::project_map::AnchorSource::from_code(source)
        != Some(hifishifter_capture::project_map::AnchorSource::Content)
    {
        return "n/a".to_owned();
    }
    format!(
        "{:.3}/{:.3}@{}",
        f32::from_bits(score_bits),
        f32::from_bits(second_bits),
        offset
    )
}

/// 工程位置的诊断写法（`n/a` = 映射还没发布）。
fn format_project_position(position: i64) -> String {
    if position == NO_POSITION {
        "n/a".to_owned()
    } else {
        position.to_string()
    }
}

/// 这个工程位置是哪一种映射算出来的。
fn format_project_mapping(project_position: i64) -> &'static str {
    if project_position == NO_POSITION {
        return "n/a";
    }
    hifishifter_capture::transport::capture_map_mode().as_str()
}

/// HostClock 域 -> 诊断时基编码。
fn timebase_of(domain: ClockDomain) -> TimebaseKind {
    match domain {
        ClockDomain::Unknown => TimebaseKind::Unknown,
        ClockDomain::Project => TimebaseKind::ProjectAbsolute,
        ClockDomain::PendingAbsolute => TimebaseKind::Unknown,
        ClockDomain::Event {
            raw_domain: super::host_clock::RawDomain::Absolute,
            ..
        } => TimebaseKind::EventAbsolute,
        ClockDomain::Event {
            raw_domain: super::host_clock::RawDomain::Relative,
            ..
        } => TimebaseKind::EventRelative,
    }
}

/// 取宿主缓冲中属于某个循环切分段的那一片。
pub(super) fn slice_plane<'a>(plane: Option<&'a [f32]>, part: &SubBlock) -> Option<&'a [f32]> {
    plane.and_then(|samples| {
        let end = part.input_offset.checked_add(part.frames)?;
        samples.get(part.input_offset..end)
    })
}

/// 合并循环切分两段的捕获结论：只要有一段真的写了，就报 `Capturing`。
pub(super) fn combine_capture_outcomes(
    first: crate::capture::CaptureBlockOutcome,
    second: crate::capture::CaptureBlockOutcome,
) -> crate::capture::CaptureBlockOutcome {
    use crate::capture::CaptureBlockOutcome;
    if first == CaptureBlockOutcome::Capturing || second == CaptureBlockOutcome::Capturing {
        return CaptureBlockOutcome::Capturing;
    }
    if first != CaptureBlockOutcome::Idle {
        first
    } else {
        second
    }
}
