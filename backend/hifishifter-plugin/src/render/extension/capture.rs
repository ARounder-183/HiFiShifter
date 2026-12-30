//! 捕获通路：渲染输入、准备作业、输出仲裁与读数。
use super::*;

/// `[click]` 读数的合并窗口（不可归因的那一半）。
///
/// 【为什么是 5 s】它们描述的是内容，不是故障；人看日志时问的是"这一段里有没有
/// 异常"，5 秒的粒度正好匹配一次渲染的尺度。窗口里保留**最强**的一条，位置仍在
/// 行里，所以放大窗口不损失定位。
const CLICK_READOUT_WINDOW: std::time::Duration = std::time::Duration::from_secs(5);

/// `[click]` 证据的合并窗口（可归因的那一半）。
///
/// 【为什么只有 1 s】证据要回答的是"这一下在第几秒"。窗口越短，留在手里的位置越
/// 多；而 1 s 已经足够把"每一块都中招"这种系统性缺陷压成一行计数。
const CLICK_BLAME_WINDOW: std::time::Duration = std::time::Duration::from_secs(1);

/// 事件停下这么久就把桶冲出去。
///
/// 【为什么必须有】一次渲染的最后一次点击落在窗口末尾时，等不到窗口结束就会随
/// 会话一起消失 —— 而"最后那一下有没有咔"恰恰是最常被问的问题。
const CLICK_READOUT_QUIET: std::time::Duration = std::time::Duration::from_millis(300);

/// 一桶待输出的 `[click]` 读数：同类、同归因结论。
#[derive(Default)]
struct ClickBucket {
    /// 桶里第一条的时刻（窗口从它算起）。
    since: Option<std::time::Instant>,
    /// 最近一条的时刻（"安静了多久"从它算起）。
    touched: Option<std::time::Instant>,
    /// 桶里一共几条。
    count: u32,
    /// 桶里最强的一条：severity 与读数主体。
    best: Option<(f32, String)>,
}

/// `[click]` 读数按（类别 × 归因）合并的累加器。**只在非实时线程上使用**。
///
/// 【为什么合并而不是限流】限流会丢掉"第一条之后的全部位置"，而排查"咔"要的正是
/// 位置。合并把同一窗口里的 N 条压成一行，但仍留着最强那条的完整读数 —— 计数回答
/// "有多少"，正文回答"在哪一下"。
#[derive(Default)]
pub(super) struct ClickReadout {
    buckets: [ClickBucket; crate::render::click::ClickClass::COUNT * 2],
}

impl ClickReadout {
    /// 记一条读数（非实时线程）。
    pub(super) fn push(
        &mut self,
        report: crate::render::click::ClickReport,
        now: std::time::Instant,
    ) {
        let index = report.class.index() * 2 + usize::from(report.blamed);
        let Some(bucket) = self.buckets.get_mut(index) else {
            return;
        };
        bucket.count = bucket.count.saturating_add(1);
        if bucket.since.is_none() {
            bucket.since = Some(now);
        }
        bucket.touched = Some(now);
        // "更强"的留下：同一条读数里 severity 越大越说明问题（见 ClickReport）。
        if bucket
            .best
            .as_ref()
            .is_none_or(|(severity, _)| report.severity >= *severity)
        {
            bucket.best = Some((report.severity, report.body));
        }
    }

    /// 取走到期的桶，每桶一行。
    ///
    /// 行的形状：只有一条时与逐条输出完全一致（`[click] envelope ratio=… block=…`），
    /// 多条时前面加 `xN in T`，正文前标 `worst:`。
    pub(super) fn flush_due(&mut self, now: std::time::Instant) -> Vec<(log::Level, String)> {
        let mut out = Vec::new();
        for (index, bucket) in self.buckets.iter_mut().enumerate() {
            let (Some(since), Some(touched)) = (bucket.since, bucket.touched) else {
                continue;
            };
            let blamed = index % 2 == 1;
            let window = if blamed {
                CLICK_BLAME_WINDOW
            } else {
                CLICK_READOUT_WINDOW
            };
            let aged = now.duration_since(since) >= window;
            let quiet = now.duration_since(touched) >= CLICK_READOUT_QUIET;
            if !aged && !quiet {
                continue;
            }
            let Some((_, body)) = bucket.best.take() else {
                *bucket = ClickBucket::default();
                continue;
            };
            let class = crate::render::click::ClickClass::ALL
                .get(index / 2)
                .copied()
                .unwrap_or(crate::render::click::ClickClass::Envelope);
            let line = if bucket.count <= 1 {
                format!("[click] {} {body}", class.as_str())
            } else {
                format!(
                    "[click] {} x{} in {:.1}s worst: {body}",
                    class.as_str(),
                    bucket.count,
                    now.duration_since(since).as_secs_f32(),
                )
            };
            let level = if blamed {
                log::Level::Warn
            } else {
                log::Level::Debug
            };
            out.push((level, line));
            *bucket = ClickBucket::default();
        }
        out
    }
}

/// `[capture] ctx` 在形状不变时补一行的间隔。
///
/// 【为什么要有它】这一行的去重键不含位置（位置一直在走 ⇒ 按整行去重等于每块一行，
/// 现场日志里它占 10162/26617 行）。但位置是用户真正想看的那一栏，所以形状不变时
/// 也要定期补一行 —— 10 秒足够让人看见"宿主把位置钉在 7.375 s"，又不至于刷屏。
const CONTEXT_SUMMARY_MS: std::time::Duration = std::time::Duration::from_secs(10);

/// Capture 渲染输入的版本键：`(素材代次, 编辑代次, 带不带用户曲线)`。
///
/// 【为什么必须只有一份实现】版本闸（`capture_prepare_job_inner`）、离线就绪读数
/// （`capture_offline_ready`）与空转预检（`capture_render_up_to_date`）答的是同一个
/// 问题：“这份输入还需要准备吗”。三处各写一个位运算表达式，改版本键时漏掉任何
/// 一处，预检就会与真闸对不上 —— 该重算的被跳过（用户听到旧曲线），不该重算的在
/// 空转。`with_curves` 位的存在理由见 `capture_render_input` 的文档。
fn capture_render_version(revision: u64, edit: u64, with_curves: bool) -> u64 {
    revision ^ (edit << 32) ^ if with_curves { 0 } else { 1 << 63 }
}

impl ExtensionOwner {
    /// Capture 形态的渲染准备（不经过 ARA 文档）。
    ///
    /// 【为什么必须有一份独立的实现】`prepare_job` 的第一件事就是取 ARA 文档，
    /// 取不到直接返回错误。Capture 实例**永远**没有文档，所以那条路对它等于
    /// "永远不准备 ⇒ 永远静音"。
    ///
    /// 【为什么复用 `RenderInput` 而不是另写一条】Capture 的投影产出的正是
    /// `(TimelineState, Vec<AraPlaybackRegion>, sources)` —— 与 ARA 路径同一组类型
    /// （见 `capture::CaptureStore::render_input`）。于是校验、渲染、压缩、双率发布
    /// 全部是同一份代码，Capture 不需要第二条渲染通路。
    /// Capture 形态的渲染输入，以及它的版本 `(take, edit)`。
    ///
    /// 【为什么只有 owner 够得着两边】几何与 PCM 在捕获存储上，用户曲线在编辑器会话上。
    /// **播放与导出共用这一份** —— 于是"导出的音频与听到的不一样"这一类漂移不可能发生。
    ///
    /// 【为什么优先用会话的那份时间线】它带着用户的参数曲线，而曲线就是 Capture 形态下
    /// "处理"的全部内容。用捕获存储那份（只有几何）会让"改了音高却不重算"变成一个静默的
    /// 失效：界面变了，声音还是旧的。
    /// 返回 `(素材代次, 编辑代次, 这份时间线带不带用户曲线, 渲染输入)`。
    ///
    /// 【为什么"带不带曲线"要作为一项返回】会话还没加载时拿到的是**不含用户曲线**的
    /// 几何，而那时 `edit` 恒为 0 —— 若调用方把它当成"已准备"，会话加载之后版本不变、
    /// 这次渲染被跳过，用户画完线永远听不到变化（见 `capture_prepare_job` 的版本闸）。
    /// `require_curves` 决定"会话正在加载"时要不要**放弃这一趟**：
    ///
    ///   * `true`（离线导出 / bounce）：放弃。那是**一次性**的机会，发布一份没有用户
    ///     曲线的结果等于把"编辑没生效"烘焙进产物，用户永远发现不了。
    ///   * `false`（实时播放）：照常发布。播放有无数次机会，而"什么都不发布"意味着
    ///     **永远直通**（用户报的"关着窗口就没有处理结果"）。版本号里的
    ///     `with_curves` 位保证会话一加载就会重算一次。
    pub(crate) fn capture_render_input(
        &self,
        require_curves: bool,
    ) -> Result<Option<(u64, u64, bool, super::input::RenderInput)>, String> {
        if !self.capture.has_material() {
            return Err("no Capture material".into());
        }
        let revision = self.capture.revision();
        if require_curves && self.capture_session_pending() {
            return Ok(None);
        }
        let session = self
            .capture_session
            .get()
            .and_then(|session| session.as_ref().ok())
            .filter(|session| session.is_loaded())
            .cloned();
        let (mut timeline, edit, with_curves) = match &session {
            // 【为什么用"发布代次"而不是"编辑代次"】渲染读的就是这份被发布的时间线，
            // 而 `generation` 只由 `mark_dirty` 推进 —— 有命令改了曲线却不标脏
            // （`convert_mix_param`），只认 `generation` 会让那种改动不推进版本 ⇒
            // 渲染被跳过 ⇒ 曲线永远不生效。
            Some(session) => (
                session.render_timeline()?,
                session.timeline_revision(),
                true,
            ),
            // 会话还没加载（窗口还没开、或前端还没问过时间线）：退回捕获存储的几何。
            // 那时也没有用户在编辑，两者等价 —— 但**必须把这个事实带进版本号**
            // （见 `capture_prepare_job` 的 `with_curves` 位）。
            None => (self.capture.session_timeline().0, 0, false),
        };
        if require_curves && !with_curves {
            log::debug!(
                "[capture] offline render requested curves but no editor session is loaded; deferring"
            );
            return Ok(None);
        }
        // 【内容身份跟着 PCM 走】Capture 的分析缓存键优先读 content_id；这里把
        // 内容哈希也写进 clip 的内容指纹，保证“同 take 号、不同内容”必定 miss，
        // “同内容、不同 take”必定 hit。ARA 的指纹由 refresh_source_fingerprints 负责。
        let fingerprints = self.capture.content_fingerprints();
        for clip in &mut timeline.clips {
            if let Some(content_id) = clip.content_id.as_deref() {
                if let Some(stamp) = fingerprints.get(content_id) {
                    clip.source_file_fingerprint = Some(*stamp);
                }
            }
        }
        // 【这句日志此前是错的】它写"the material domain starts at project time 0"，
        // 而片段在工程 28.000 s 的工程里素材域明明从 28.000 s 开始。真正被裁掉的只有
        // **负**工程时间（`start_sec < 0`）—— 那是 pre-roll，宿主的时间轴里没有它。
        // 一句错误的注释会让人以为"裁到 0"是设计，而它正是"非零起点整段偏移"的诱因。
        let trimmed = crate::capture::timeline::clamp_timeline_to_project(&mut timeline);
        if trimmed > 0 {
            log::warn!(
                "[capture] trimmed {trimmed} clip(s) that started before project time 0;                  every remaining clip keeps its own start"
            );
        }
        let input = super::input::RenderInput {
            regions: crate::capture::ara_regions(self.capture.regions_for_timeline(&timeline)),
            sources: self.capture.material_sources(),
            timeline: Some(timeline),
            project_sample_rate: Some(self.setup_sample_rate()).filter(|rate| *rate > 0.0),
            // 【为什么参数曲线这里为空】Capture 的曲线就在时间线里（它**就是**参数权威），
            // 于是 `mix_interleaved` 走"直接按时间线合成"那一支。ARA 需要图谱投影是因为
            // 它的时间线每次都被宿主重建、clip 身份由 region key 派生 —— Capture 没有
            // 那个问题（见 `render/input.rs::mix_interleaved` 的第一支）。
            clip_parameters: std::collections::BTreeMap::new(),
            window: None,
            gain_scope: hifishifter_kernel::gain::GainScope::HostOwned,
        };
        Ok(Some((revision, edit, with_curves, input)))
    }

    /// 会话**存在但还没加载完**（窗口刚打开、actor 正在读盘/建模型）。
    ///
    /// 【为什么它不是"没有会话"】"没有会话"= 用户从没开过窗口 ⇒ 确实没有曲线可读，
    /// 照常渲染是对的。"有会话但没加载" = 用户**有**曲线，只是还读不出来 ⇒ 这一趟
    /// 渲染必须**放弃**：发布一份没有曲线的结果会让宿主把它烘焙进产物（离线只有
    /// 一次机会），而下一拍就能拿到带曲线的版本。
    ///
    /// 此前这两种状态被合成一个"没有会话"分支（`with_curves = false`），于是
    /// "窗口开过、actor 正在加载"时渲染会发布一份**没有用户编辑**的产物 —— 用户
    /// 听到的正是"我改的东西没生效"。
    pub(crate) fn capture_session_pending(&self) -> bool {
        match self.capture_session.get() {
            Some(Ok(session)) => !session.is_loaded(),
            // 会话创建失败：那是终态，不是"还在加载"。让它走"没有会话"那一支，
            // 免得离线渲染永远等一个不会到来的加载。
            Some(Err(_)) | None => false,
        }
    }

    pub fn capture_prepare_job(
        &self,
        cancel: Arc<std::sync::atomic::AtomicBool>,
    ) -> Result<(), String> {
        let require_curves = self.capture_prepare_wants_curves();
        if require_curves {
            if let Some(session) = self.capture_session_if_initialized() {
                session.request_reload();
            }
        }
        self.capture_prepare_job_inner(cancel, require_curves)
    }

    /// 这一轮实时准备要不要**带用户曲线**。
    ///
    /// 【离线块之后的实时准备也必须带曲线】宿主可能用 setup mode=0 进入离线
    /// 预览（VEGAS 的“应用非实时事件 FX”就是一例）。只看 setup mode 会漏掉；
    /// `offline_pass_active` 由第一个 mode=2 块置位，随后 actor 的普通准备
    /// 就必须走 require_curves 版本，不能再发布“只有几何”的快照。
    ///
    /// 【为什么单独成方法】渲染的**空转预检**（`capture_render_up_to_date`）必须与
    /// 真正执行时的 `require_curves` 判定完全一致，否则“预检说空转、执行说要等”
    /// 会各自漂移 —— 唯一的定义只有一份。
    pub(crate) fn capture_prepare_wants_curves(&self) -> bool {
        self.offline_pass_active()
            || self.processing_pass.is_preview()
            || self.setup_process_mode() == 2
    }

    /// 离线准备：**要求**这一份结果带着用户曲线（见 `capture_render_input`）。
    pub(crate) fn capture_prepare_job_offline(
        &self,
        cancel: Arc<std::sync::atomic::AtomicBool>,
    ) -> Result<(), String> {
        self.capture_prepare_job_inner(cancel, true)
    }

    /// 离线渲染是否已经拥有“带当前编辑代次”的完整快照。
    ///
    /// 【为什么不能只看 capture_session_pending】它只回答“会话在不在加载”。
    /// 版本闸还必须确认发布的快照属于当前的 (take, edit, with_curves) 组合；
    /// 否则参数线刚改完就点“确定”时，会把上一版曲线烘焙进产物。
    pub(crate) fn capture_offline_ready(&self) -> Result<bool, String> {
        if !self.capture.has_material() {
            return Ok(true);
        }
        let Some((revision, edit, with_curves, _)) = self.capture_render_input(true)? else {
            return Ok(false);
        };
        if !with_curves {
            return Ok(false);
        }
        Ok(self.capture_prepared.load(Ordering::Acquire)
            == capture_render_version(revision, edit, with_curves)
            && self.snapshots.iter().all(|snapshot| snapshot.is_ready()))
    }

    /// 这一轮渲染是否**注定空转**：发布器里的快照已经是“当前 (素材代次, 编辑代次,
    /// 曲线) 组合”的成品，再跑一遍也不会改变任何输出。
    ///
    /// 【为什么要在门口问这一句】渲染请求的来源只知道“该问一次”，不知道“问出来的
    /// 这一轮有没有活”：音频线程的 `render_wanted` 闩锁、重载后的无条件置位……
    /// 没有这道闸，一次空转轮也会发 `playback_rendering_state {active:true}` 并
    /// spawn 一个 worker —— 左下角“渲染中”闪一下，代价是整轮线程往返。播放头停在
    /// 素材之外（工程 0 点、take 在 33 s）时，ACID Pro 实测就是每 100 ms 一轮的
    /// 常亮闪烁。UI 的口径应当是“有一轮真的会产出结果的渲染在进行”。
    ///
    /// 【为什么判定与 `capture_prepare_job_inner` 的版本闸共用一份实现】两个闸答的
    /// 是同一个问题（“这份输入还需要准备吗”），分开写必然漂移 —— 见
    /// [`capture_render_version`]。
    ///
    /// 【为什么返回值偏保守（“不空转”）而不是偏乐观】这里只省成本，不出正确性：
    /// 预检漏判 ⇒ 这一轮照常执行，里面还有版本闸兜底；预检误判 ⇒ 真需要的一轮被
    /// 跳过 ⇒ 声音停在旧版本。所以判定必须**只会漏判（返回 false）、不会误判**。
    pub(crate) fn capture_render_up_to_date(&self, require_curves: bool) -> bool {
        if !self.capture.has_material() {
            return true;
        }
        if require_curves && self.capture_session_pending() {
            // 会话还在加载：这一轮要等（离线渲染只有一次机会，见
            // `capture_render_input`）—— 无论如何都不是“空转”。
            return false;
        }
        // 【为什么不用构建完整输入】版本键只由三个原子/锁内读数决定；把
        // `capture_render_input` 的整份 RenderInput（时间线、源表）建一遍只为算
        // 一个版本号，是每轮空转预检都要白付的拷贝。
        let session = self
            .capture_session
            .get()
            .and_then(|session| session.as_ref().ok())
            .filter(|session| session.is_loaded());
        let (edit, with_curves) = match session {
            Some(session) => {
                // 【为什么还要看 clips 是否为空】版本闸之前还有一道“空时间线直接
                // 返回”的门（那份输入不会推进 `capture_prepared`）；不把这一支算进
                // 来，空时间线的会话会在这里永远“不空转”。
                if session
                    .timeline
                    .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
                    .clips
                    .is_empty()
                {
                    return true;
                }
                (session.timeline_revision(), true)
            }
            None => (0, false),
        };
        let revision = self.capture.revision();
        self.capture_prepared.load(Ordering::Acquire)
            == capture_render_version(revision, edit, with_curves)
            && self.snapshots.iter().all(|snapshot| snapshot.is_ready())
    }

    fn capture_prepare_job_inner(
        &self,
        cancel: Arc<std::sync::atomic::AtomicBool>,
        require_curves: bool,
    ) -> Result<(), String> {
        if !self.capture.has_material() {
            return Ok(());
        }
        // 【为什么这里也要补一次】命令那条路（`request_capture_reload`）只在用户动作时
        // 发生；从组件 state 恢复 take 的会话不走那里。这一份是兜底，且幂等。
        self.sync_raw_tape();
        let Some((revision, edit, with_curves, input)) =
            self.capture_render_input(require_curves)?
        else {
            // 【会话正在加载：这一趟不发布】见 `capture_session_pending`。离线渲染只有
            // 一次机会，发布一份没有用户曲线的结果等于把"编辑没生效"烘焙进产物。
            // 返回 Ok 让调用方继续等（见 `prepare_offline_until` 的重试循环）。
            log::debug!("[capture] the editor session is still loading; the snapshot is deferred");
            return Ok(());
        };
        // MIDI 试听与 ARA 共用同一份调度：Capture 的本地 MIDI 也必须能听见。
        if let Some(timeline) = input.timeline.as_ref() {
            self.midi_preview.store(std::sync::Arc::new(
                hifishifter_kernel::midi_preview::MidiPreviewSchedule::from_timeline(timeline),
            ));
        }
        // 【T-S1-6】发布前把"素材里有多少个洞"变成可读的数（去重打印）。
        self.note_tape_coverage(&input);
        // 【为什么要版本闸】它被 UI 定时器与命令两条路径驱动；没有这道闸，一次 8 秒的
        // 合成会被排队几百次。版本里必须**带上编辑代次**：只认 take 会让参数改动
        // 永远不重算。
        //
        // 【为什么还要带上"这份时间线有没有曲线"】会话没加载时拿到的是**不含用户曲线**
        // 的几何（`edit` 恒为 0）。若把它算作"已准备"，会话加载之后版本不变 ⇒ 这次
        // 渲染被跳过 ⇒ 用户画完线永远听不到变化。把这个事实编进版本号，会话一加载
        // 版本就变，于是恰好补一次渲染，而没加载时也不会反复重算。
        let version = capture_render_version(revision, edit, with_curves);
        if self.capture_prepared.load(Ordering::Acquire) == version
            && self.snapshots.iter().all(|snapshot| snapshot.is_ready())
        {
            return Ok(());
        }
        if input
            .timeline
            .as_ref()
            .is_none_or(|timeline| timeline.clips.is_empty())
        {
            return Ok(());
        }
        for publisher in &self.snapshots {
            publisher.collect_retired();
        }
        // 【为什么要量这一步】"起播 0.4–0.7 s 一次咔"的两个候选成因（起播窗口 vs
        // 处理结果晚到）在这一个数上就能分开：若 `render_ms` 与用户听到的时间同量级，
        // 那一段就是"素材在、结果还没算出来"；若它远大于 0.7 s，那 0.4 s 只能来自
        // 起播窗口。没有这个数时，两者在日志里完全同形。
        // 【这一行是先于代码修改的判定实验】渲染错位有两个互相独立的成因，而它们在
        // 产物上**完全同形**：
        //
        //   * 输出**读位置**错了（喂入域的时间轴，见 `FeedTimeline`）；
        //   * 快照的**源窗口**本身就从偏移处开始（`source_start_sec > 0`）。
        //
        // 只有"这次渲染到底喂了什么"能把两者分开。它只在版本变化时打一次，不进音频
        // 线程 —— 与 `[capture] prepared material` 同一条纪律。
        if let Some(timeline) = input.timeline.as_ref() {
            let clips = timeline
                .clips
                .iter()
                .take(8)
                .map(|clip| {
                    format!(
                        "{{start={:.3}, source_start={:.3}, length={:.3}}}",
                        clip.start_sec, clip.source_start_sec, clip.length_sec
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            log::info!(
                "[capture] render input: clips=[{clips}], project_sec={:.3}, rate={}",
                timeline.project_sec,
                self.setup_sample_rate(),
            );
        }
        let render_started = std::time::Instant::now();
        // 【这一轮没有可渲染内容】上面那道 `clips.is_empty()` 已经挡住最常见的形状；
        // 这里兜住"有 clip、却没有一条能落进渲染窗口"的退化情形。发布空快照会让
        // 处理结果整体消失（播放侧逐样本读 0），所以**什么都不发布**：版本号不动，
        // 下一轮再试。
        let snapshots = match input.render(cancel)? {
            crate::render::input::RenderOutcome::Snapshots(snapshots) => snapshots,
            crate::render::input::RenderOutcome::Nothing => {
                log::debug!("[capture] this round has no renderable clip; nothing is published");
                return Ok(());
            }
            crate::render::input::RenderOutcome::Silence => {
                log::debug!("[capture] timeline has no audio content; silence is expected");
                return Ok(());
            }
        };
        let render_ms = render_started.elapsed().as_millis() as u64;
        if self.is_closed() {
            return Ok(());
        }
        if !self
            .snapshots
            .iter()
            .zip(&snapshots)
            .all(|(publisher, snapshot)| publisher.has_capacity(snapshot))
        {
            return Err("retired snapshot budget exhausted".into());
        }
        for (publisher, snapshot) in self.snapshots.iter().zip(snapshots) {
            publisher
                .publish_shared(snapshot)
                .map_err(|e| format!("snapshot publish failed: {e:?}"))?;
        }
        self.capture_prepared.store(version, Ordering::Release);
        // 处理结果与当前 take 的对应关系：音频线程据此在"处理结果"与"原始磁带"之间选
        // （见 `processed_ready`）。换 take 之后这里才更新，所以中间那段空窗由原始磁带兜底。
        self.capture_ready_revision
            .store(revision, Ordering::Release);
        log::warn!("[capture] prepared material revision {revision} edit {edit} in {render_ms} ms");
        Ok(())
    }

    /// 把这一份渲染输入里"我们没录到"的帧数记成读数（诊断线程读）。
    ///
    /// 【为什么不打印逐源的明细】一条 take 通常只有一份源；有洞时真正想知道的是
    /// "有几个洞、一共多少帧"。源数为 0（全是 ARA 通路那种"整份都算"）时这一行
    /// 不会出现 —— 那正是"没有洞可谈"的正确表达。
    pub(super) fn note_tape_coverage(&self, input: &super::input::RenderInput) {
        let mut holes = 0_u64;
        let mut hole_frames = 0_u64;
        let mut covered_sources = 0_u64;
        for pcm in input.sources.values() {
            if pcm.covered.is_empty() {
                continue;
            }
            covered_sources += 1;
            let total = pcm.planes.first().map_or(0, Vec::len) as i64;
            let covered: i64 = pcm
                .covered
                .iter()
                .map(|range| (range.end - range.start) as i64)
                .sum();
            let gap = total.saturating_sub(covered);
            if gap <= 0 {
                continue;
            }
            hole_frames = hole_frames.saturating_add(gap as u64);
            // 首/尾之外的每一段都算一个洞；段与段之间的空档也算一个。
            holes = holes.saturating_add((pcm.covered.len() as u64).saturating_sub(1));
            if pcm.covered.first().is_some_and(|range| range.start > 0) {
                holes = holes.saturating_add(1);
            }
            if pcm
                .covered
                .last()
                .is_some_and(|range| (range.end as i64) < total)
            {
                holes = holes.saturating_add(1);
            }
        }
        self.tape_holes.store(holes, Ordering::Relaxed);
        self.tape_hole_frames.store(hole_frames, Ordering::Relaxed);
        if covered_sources == 0 {
            return;
        }
        let line = format!(
            "[capture] tape coverage: sources={covered_sources} holes={holes} \
             hole_frames={hole_frames}"
        );
        let mut last = self.last_tape_diag.lock_or_recover();
        if last.as_deref() != Some(line.as_str()) {
            *last = Some(line.clone());
            log::info!("{line}");
        }
    }

    /// 本块在 Capture 通路上该怎么输出。**无锁、无分配**，可从音频线程调用。
    ///
    /// 【为什么要有这个枚举】"没素材时会听到什么"此前要读者把 `capture_stage` 的早退
    /// 与 `vst3` 的后续分支拼起来才能回答。收敛成一个值之后，每个分支都能被单独断言，
    /// 而"静音"只剩下"确实没有素材"这一个含义。
    pub(crate) fn capture_output(&self) -> CaptureOutput {
        self.capture_output_with(None)
    }

    /// 与 [`Self::capture_output`] 相同，但使用**本块**的流/播放证据。
    ///
    /// # 四层仲裁（问题 3 的修复点）
    ///
    /// 旧实现先问“是不是在录”，而那个判据在 Resting 上早退；随后只要有素材就读
    /// **上一张 take** 的 processed 快照。于是“停止 -> 再播”的前 250 ms 永远在放
    /// 上一轮缓存。现在判据是**捕获世代**：
    ///
    /// 1. 本世代、本块有权推进（transport_active / start_window / Start|Rolling）
    ///    ⇒ 一定是这一遍的输入，输出 `Recording`；
    /// 2. 本世代、已停播（Paused）⇒ 这一遍已经录到东西才允许回放它，否则 `Recording`；
    /// 3. 旧世代的迟到块 ⇒ 不能替当前世代作决定；有权推进时仍按 `Recording`；
    /// 4. 没有本块证据 ⇒ 只有“待命”（本世代还没写下任何样本）才允许试听上一张 take。
    pub(crate) fn capture_output_with(&self, evidence: Option<BlockEvidence>) -> CaptureOutput {
        // 【为什么 ARA 实例完全不走这里】它的素材由 ARA 逐个 region 授权，"区间外静音"
        // 是那条通路的既有语义（宿主自己的原声已被 ARA 取代）。这一条必须排在武装之前：
        // 形态一旦是 ARA，任何 Capture 结论都不适用。
        if self.is_bound() || self.bound_once.load(Ordering::Acquire) {
            return CaptureOutput::Untouched;
        }
        if !self.capture.is_armed() {
            // 未武装：保留既有“有素材就播结果”的契约（待命试听上一张 take）。
            if !self.capture.has_material() {
                return CaptureOutput::PassThrough;
            }
            return self.capture_candidate_output(evidence);
        }

        // 【armed 路径没有“读旧 take”的分支】这是问题 3 的核心：
        // 同一次 capture 会话里停止再播时 capture epoch 不变，旧实现据此合法地返回
        // 上一张 take 的 processed 快照，新一遍前 250 ms 于是永远在放上一轮缓存。
        // 现在权威是 transport 代次：本遍的每一块都只监听输入。
        let generation = self.transport_generation.load(Ordering::Acquire);
        let Some(evidence) = evidence else {
            // 没有本块证据的旧入口（capture_output / 诊断）：监听输入。
            return CaptureOutput::Recording;
        };
        if evidence.transport_generation != generation {
            // 旧代次的迟到块（prefetch / 补写）：不能替本遍作决定，也不能读旧 take。
            return if evidence.transport_active {
                CaptureOutput::Recording
            } else {
                CaptureOutput::PassThrough
            };
        }
        // 本遍的块：无论 kPlaying、相位、是否已写样本，输出都是这一遍的输入。
        // 暂停时读上一张 take 的那条分支已经删除（见上）。
        CaptureOutput::Recording
    }

    /// 当前可播的素材档位（Processed / Raw / PendingSynthesis）。
    ///
    /// 【只允许未武装调用】armed 路径必须监听本遍输入；读旧 take 只属于待命试听。
    /// 违反这条就会回到问题 3（停止再播的前 250 ms 放上一轮缓存）。
    fn capture_candidate_output(&self, evidence: Option<BlockEvidence>) -> CaptureOutput {
        debug_assert!(
            !self.capture.is_armed(),
            "capture_candidate_output must not be used while armed"
        );
        let candidate = if self.processed_ready() {
            CaptureOutput::Processed
        } else if self.raw_tape_ready() {
            self.render_wanted.store(true, Ordering::Release);
            CaptureOutput::Raw
        } else {
            self.render_wanted.store(true, Ordering::Release);
            CaptureOutput::PendingSynthesis
        };
        self.latch_rung(candidate, evidence)
    }

    /// 撤掉本 pass 锁存的内容源（换 take / 清空之后）。
    ///
    /// 【为什么必须在换 take 时清】锁存的意义是"这一遍只播一个源"，而"这一遍"
    /// 的前提是内容没变。换了 take 之后，上一遍锁存的 `Raw`/`Processed` 指向的是
    /// **另一份素材** —— 继续沿用等于用旧录音盖住新演奏。
    pub(crate) fn clear_rung_latch(&self) {
        self.rung_locked.store(0, Ordering::Release);
        self.rung_pass.store(0, Ordering::Release);
        self.rung_capture_epoch.store(0, Ordering::Release);
        self.rung_take_epoch.store(0, Ordering::Release);
    }

    /// 把本块的候选档位**锁存到本 pass**（I-2：一次播放只有一个内容源）。
    ///
    /// # 为什么必须锁存
    ///
    /// 旧实现每块都重新仲裁，于是 `Raw → Processed` 可以发生在**音乐中途** ——
    /// 而那恰好出现在"刚录完、后台合成刚好跑完"的那一刻，也就是用户起播后的
    /// 0.4–0.7 s。一次换源就是一次咔，而它不是用户做错了什么。
    ///
    /// 锁存之后，一次 pass 只有一个内容源；换源只可能发生在 pass 边界，而那时
    /// 本来就要重新开始（第一块走 `Seam::FirstBlock` / `Seam::FadeIn`）。
    ///
    /// # 代价与它为什么值得
    ///
    /// 若某一遍恰好在"处理结果还没算出来"时起播，那一遍会全程播 `Raw`（原始捕获，
    /// **仍然是这一份 take 的内容**，只是没处理）。用户听到的是"这一遍没生效"，
    /// 而不是"听到一半突然换了"。前者可解释、可重试；后者不可解释。
    /// 真正的解法是让处理结果在播放头之前就绪（见方案 §4.2.8 的水位渲染），
    /// 那一步落地之后这个代价会消失。
    ///
    /// # 哪些档位不锁存
    ///
    /// * `Untouched`：绑定的 ARA 实例，根本不走这条通路（上面已早退）。
    /// * `Recording`：录制中必须直通输入，而且它本身意味着一次新的传输 ——
    ///   顺便把锁存清掉，让录完之后的那一遍重新选。
    pub(super) fn latch_rung(
        &self,
        candidate: CaptureOutput,
        evidence: Option<BlockEvidence>,
    ) -> CaptureOutput {
        // 没有本块证据（离线 / 预取 / 旧测试入口）时不锁存：它们的输出稍后才被播放，
        // "此刻的传输状态"对它们不适用。
        let Some(evidence) = evidence else {
            return candidate;
        };
        if evidence.stream != ProcessStream::Realtime {
            return candidate;
        }
        // 【armed 时不锁存】武装期间每一块都是本遍输入，锁存旧档位只会把上一遍的
        // 内容源带进新一遍。只有未武装的试听路径才需要“一次播放一个源”。
        if self.capture.is_armed() {
            self.rung_locked.store(0, Ordering::Release);
            return candidate;
        }
        if candidate == CaptureOutput::Recording {
            self.rung_locked.store(0, Ordering::Release);
            return candidate;
        }
        let pass = self.streams[ProcessStream::Realtime.index()]
            .pass
            .load(Ordering::Acquire);
        let capture_epoch = self.capture.capture_epoch();
        let take_epoch = self.capture.current_material_epoch();
        let locked = self.rung_locked.load(Ordering::Acquire);
        if locked != 0
            && self.rung_pass.load(Ordering::Acquire) == pass
            && self.rung_capture_epoch.load(Ordering::Acquire) == capture_epoch
            && self.rung_take_epoch.load(Ordering::Acquire) == take_epoch
        {
            // 本 pass / 本捕获世代已经选过：沿用，不重新仲裁。
            return CaptureOutput::from_code(locked).unwrap_or(candidate);
        }
        self.rung_locked.store(candidate.code(), Ordering::Release);
        self.rung_pass.store(pass, Ordering::Release);
        self.rung_capture_epoch
            .store(capture_epoch, Ordering::Release);
        self.rung_take_epoch.store(take_epoch, Ordering::Release);
        candidate
    }

    /// 输出源 token：种类 + 快照代次。任一项变化都意味着"用户听到的信号换了源"。
    pub(super) fn output_token_for(&self, output: CaptureOutput) -> u64 {
        let kind = u64::from(output.code());
        let revision = match output {
            // 处理结果换版（曲线编辑 / 换 take）也要去咔。
            //
            // 【为什么 `Untouched` 也要编进代次】bound 实例的输出仲裁恒为 `Untouched`
            // （它走既有快照通路），而 `capture_stage` 存下的 token 只含"种类"。
            // 于是快照第一次发布（此前逐样本写零）或换版时 token 不变 ⇒
            // `apply_output_declick` 认为"没有切换"⇒ 用户听到一次从零到有声的硬切。
            // 把两份发布器的代次编进来，ARA 的接缝也能拿到同样的 1.3 ms 淡化。
            //
            // 【为什么两份都编】真正被读的是 `snapshots[snapshot_index_for_rate(...)]`
            // （48 kHz 及倍率工程读索引 1）。只编索引 0 会让"实际读的是另一份"的宿主
            // 在换版时拿不到去咔。
            // 【为什么用 `content` 而不是 `generation`】token 的用途只有一个：
            // 让 `apply_output_declick` 判断"这一块与上一块是不是同一份输出"。
            // `generation` 回答的是"发布过几次"，于是同一份素材被重新合成一次
            // （曲线没变、只是版本号动了）就会让 token 变、装填一次 64 帧接缝 ——
            // 实测每 0.68 s 一次，正是用户听到的那个周期性"咔"。
            //
            // 【为什么仍然保留 `kind`】种类（Raw / Processed / Passthrough）回答的是
            // "这一侧是什么内容"，与内容指纹正交：两者都必须参与，缺一个就会把
            // 一次真实换源或一次重新合成判反。
            CaptureOutput::Processed | CaptureOutput::Untouched => {
                self.snapshots[0].content() ^ self.snapshots[1].content().rotate_left(32)
            }
            CaptureOutput::Raw => self.raw_tape.content(),
            _ => 0,
        };
        kind | (revision << 8)
    }

    /// 【B0】记下本块分层拷贝的覆盖读数（音频线程）。
    pub(crate) fn note_layered_probe(
        &self,
        stream: ProcessStream,
        probe: crate::render::snapshot::LayeredProbe,
    ) {
        let Some(cell) = self.layered_probe.get(stream.index()) else {
            return;
        };
        cell.uncovered
            .store(probe.uncovered as u32, Ordering::Relaxed);
        cell.input_peak.store(
            probe.input_peak.unwrap_or(f32::NAN).to_bits(),
            Ordering::Relaxed,
        );
        cell.edge.store(probe.edge, Ordering::Relaxed);
        cell.valid.store(true, Ordering::Release);
    }

    /// 【B0】取走本块的覆盖读数（音频线程；取走即失效，避免下一块读到陈旧值）。
    pub(super) fn take_layered_probe(&self, stream: ProcessStream) -> Option<(u32, f32, bool)> {
        let cell = self.layered_probe.get(stream.index())?;
        if !cell.valid.swap(false, Ordering::AcqRel) {
            return None;
        }
        Some((
            cell.uncovered.load(Ordering::Relaxed),
            f32::from_bits(cell.input_peak.load(Ordering::Relaxed)),
            cell.edge.load(Ordering::Relaxed),
        ))
    }

    /// 【B0】量一块输出的形状并记进账本。**音频线程**：只读缓冲、只写原子量。
    ///
    /// 【为什么量 `max_step` 而不是别的】"咔"在波形上就是相邻样本的一次大跳变。
    /// 峰值、RMS、过零率都看不见它 —— 一个 20 ms 的音乐片段可以峰值不变而中间
    /// 跳一下。相邻差分是唯一直接对应听感的读数。
    /// 逐块"咔"账本是否开启（由「高」档驱动，默认关闭）。
    ///
    /// 【为什么必须可关】`record_click_sample` 每块都要把整个输出缓冲扫一遍
    /// （两声道 × 块长），并且每次都在写 `[click]` 行。现场日志里 `[click]` 占了
    /// 9801/26617 行 —— 一个诊断工具的成本高到会改变被观测的行为，它就不再是诊断。
    /// 与输出写满审计共用同一份策略读数，默认关闭。
    /// 预热音频线程会读取的一次性开关（组件创建时调用，避免首块分配）。
    ///
    /// 【为什么公开】两个格式的实例创建都要调它（VST3 在组件构造、CLAP 在
    /// `create_plugin`）：不调的那一个会在**第一块音频**里做一次 `std::env::var`
    /// （分配一个 String）—— 那是实时线程上唯一一次堆分配。
    pub fn warm_audio_caches(&self) {
        let _ = Self::click_audit_enabled();
        // 写满审计的开关同样只在音频线程上读一次；不预热就等于首块一次堆分配。
        let _ = crate::audio_stats::buffer_audit_enabled();
    }

    fn click_audit_enabled() -> bool {
        hifishifter_kernel::log_policy::probes_enabled()
    }

    pub(super) fn record_click_sample(
        &self,
        stream: ProcessStream,
        kind: u8,
        seam: crate::render::click::SeamCode,
        first_of_stream: bool,
        output: &crate::audio_block::OutputBus<'_>,
        frames: usize,
    ) {
        if !Self::click_audit_enabled() {
            return;
        }
        let channels = output.channels();
        let mut max_step = 0.0_f32;
        let mut peak = 0.0_f32;
        let mut first = 0.0_f32;
        let mut last = 0.0_f32;
        let mut energy = 0.0_f64;
        let mut energy_frames = 0_u32;
        for channel in 0..channels {
            let plane = output.pointer(channel);
            if plane.is_null() {
                continue;
            }
            let mut previous = 0.0_f32;
            for index in 0..frames {
                // SAFETY: `index < frames`。
                let value = unsafe { *plane.add(index) };
                if !value.is_finite() {
                    continue;
                }
                peak = peak.max(value.abs());
                max_step = max_step.max((value - previous).abs());
                energy += f64::from(value) * f64::from(value);
                energy_frames += 1;
                if channel == 0 {
                    if index == 0 {
                        first = value;
                    }
                    last = value;
                }
                previous = value;
            }
        }
        let (uncovered, input_peak, edge) =
            self.take_layered_probe(stream)
                .unwrap_or((0, f32::NAN, false));
        // 【覆盖边也是一种接缝】没有源切换、但块内有"宿主原声 ↔ 处理结果"的翻转点：
        // 那一下同样是用户听到的一次信号更换。把它标进账本，round 23 那种"假洞"
        // 就不必再靠用户复述才能被发现。
        let seam = if seam == crate::render::click::SeamCode::None && edge {
            crate::render::click::SeamCode::CoverageEdge
        } else {
            seam
        };
        let rms = if energy_frames == 0 {
            0.0
        } else {
            (energy / f64::from(energy_frames)).sqrt() as f32
        };
        // 【本块读的位置】快照发布器已经记下了它（`copy_block_at` 的第一次 relaxed
        // store）。账本按块带着它，"这一下静音在工程第几秒"就不必再靠块序号推算 ——
        // 而块序号只在块严格相接时才等价于时间（`RecordedBlock::jump` 回答这件事）。
        let rate = self.setup_sample_rate();
        let publisher = &self.snapshots[self.snapshot_index_for_rate(rate)];
        let pos = publisher.last_sample_position();
        let pos_sec =
            if pos == crate::render::click::NO_POSITION || !rate.is_finite() || rate <= 0.0 {
                f32::NAN
            } else {
                (pos as f64 / rate) as f32
            };
        self.click.record(crate::render::click::BlockSample {
            stream: stream.index() as u8,
            pos,
            pos_sec,
            kind,
            seam,
            fade_len: self.declick[stream.index()]
                .fade_len
                .load(Ordering::Acquire),
            frames: frames as u32,
            first,
            last,
            max_step,
            peak,
            input_peak,
            uncovered,
            rms,
            edge,
            first_of_stream,
        });
    }

    /// 【B0】把尚未报告过的读数输出成 `[click]` 行。**非实时线程**（会话 actor / 界面定时器）。
    ///
    /// 【为什么由非实时定时器驱动】它是唯一稳定存在、且不在音频线程上的周期点；
    /// 音频线程只负责记录。报告本身是"扫 256 个原子 + 格式化"，与一次界面刷新同量级。
    ///
    /// # 为什么不再逐条打 WARN
    ///
    /// 现场 30 秒的渲染里有 182 条 `envelope` + 30 条 `step`，而它们全部来自正常
    /// 音乐动态（见 `click::blames_us`）。逐条以 WARN 打出来时，WARN 渠道就不再是"需要
    /// 人看一眼的东西"，而成了"全部输出" —— 用户只能靠过滤才看得见有用的行，一个
    /// 诊断工具走到这一步就不再是诊断。现在分成两条出口：
    ///
    ///   * **有证据**（这一块里有不属于我们的帧）⇒ WARN，但同类在 1 s 内合并成一行；
    ///   * **只是读数**（内容是自己在动）⇒ DEBUG，同类在 5 s 内合并成一行。
    ///
    /// 两条出口都保留"最强的那一条"的完整读数（含位置），所以合并**不损失定位**。
    pub(crate) fn log_click_report(&self) {
        let now = std::time::Instant::now();
        let reports = self.click.drain_reports();
        let mut readout = self.click_readout.lock_or_recover();
        for report in reports {
            readout.push(report, now);
        }
        for (level, line) in readout.flush_due(now) {
            if level >= log::Level::Warn {
                // 证据也要限流：一个系统性的覆盖缺陷会让每一块都带未覆盖帧，逐条打印
                // 只会把日志刷满。限流行自带"抑制了多少条"，所以"是系统性的"仍然可见。
                hifishifter_kernel::log_limiter::emit_limited_key(
                    level,
                    "capture.click.blame",
                    format_args!("{line}"),
                );
            } else {
                log::debug!("{line}");
            }
        }
    }

    /// 把"读快照时到底有没有拿到内容"打成一行（非实时线程；由 `prepare()` 驱动）。
    ///
    /// 【为什么这一行必须存在】"播放时断断续续的静音断点"有两种完全不同的成因，而在
    /// 现场日志里此前**完全不可区分**：
    ///
    ///   * **渲染内容里就有洞** —— 导出同样能听到，问题在合成；
    ///   * **播放时读不到内容** —— `copy_block_at` 在快照范围之外逐样本返回 `0.0`，
    ///     问题在"这一块没内容"而不是"内容错了"。
    ///
    /// 内核侧已经用逐帧对拍排除了第一种（倒放 / 循环 / 倒放+循环三档渲染的最长连续
    /// 静音都是 1 帧）。第二种此前**没有任何读数**：`SnapshotPublisher::misses` 只增
    /// 不读，`bound_snapshot_fallback` 也已无读者。两个数一起打出来，下一次报障就能
    /// 直接回答"这一下静音是我们没内容，还是内容本身静音"。
    pub(crate) fn log_snapshot_readout(&self) {
        let misses: u64 = self
            .snapshots
            .iter()
            .map(|publisher| publisher.misses.load(Ordering::Relaxed))
            .sum();
        let past_end: u64 = self
            .snapshots
            .iter()
            .map(|publisher| publisher.past_end.load(Ordering::Relaxed))
            .sum();
        let fallback = self.bound_snapshot_fallback.load(Ordering::Relaxed);
        // 【为什么要带出门控计数】前两项只回答"读快照时有没有内容"；而整块被
        // `apply_gate_fade_out` 写满零的那条路径**根本不经过读快照**，因此在前两类
        // 读数里完全不存在 —— 现场"听到静音、读数为零"的僵局正是这么来的。把它并列
        // 写在同一行里，"这一下是我们没内容、还是我们自己把门关了、还是下游掉帧"
        // 才是一次就能分开的三件事。
        //
        // 【为什么只报 Rolling 那一档】停播时的淡出是正确的，每块都会涨；只有
        // "位置在走、门却关了"才是缺陷证据（那个块会被真的播出来）。结构上线之
        // 后它应当恒为 0。
        let gate = self.gate_cleared_rolling.load(Ordering::Relaxed);
        // 【越界读只有在"位置在走"时才算缺陷】停播 / 光标钉在包尾时宿主照样按固定
        // 位置 process，读越界是必然的 —— 把它算进告警会让"停在素材末尾"永远刷一行，
        // 而那一条读数从来不需要人看一眼。与 `gate_cleared_rolling` 同一口径：
        // 只报"位置在走、内容却没了"的那一半。
        let rolling = self.transport_is_rolling();
        let past_end_alarming = rolling && past_end > 0;
        if misses == 0 && fallback == 0 && gate == 0 && !past_end_alarming {
            return;
        }
        // 【按"形状"边沿触发，不按计数】四个计数都只增不减：直接拿它们当键等于
        // 每块都变一次，与"每块打一行"没有区别（现场日志里它占 10162/26617 行正是
        // 这么来的）。真正携带信息的边沿是"这一类问题出现了"，于是键取四个布尔。
        // 计数本身仍在行里，读者看到的是"从会话开始累计了多少"。
        hifishifter_kernel::log_limiter::emit_on_change(
            log::Level::Warn,
            "ara.snapshot.readout",
            (misses > 0, past_end_alarming, fallback > 0, gate > 0),
            || {
                format!(
                    "[ara] snapshot readout: misses={misses} past_end={past_end} fallback_blocks={fallback} gate_rolling={gate} rolling={rolling} (misses>0 = 没有快照; past_end>0 且 rolling = 播放头越过了已发布快照的末尾; 这两种是逐样本的 0; gate_rolling>0 = 位置在走却把整块门成了零)"
                )
            },
        );
    }

    /// 传输此刻是不是在走（读最近一块留下的相位读数）。
    ///
    /// 【为什么不问宿主】本函数的调用方都在**非实时线程**上（会话 actor / 界面定时器），
    /// 而宿主的播放位只能由音频线程交付。`last_playing` 正是每个实时块写下的那一份
    /// 读数（`playback.rs` 每块一次 relaxed store）：读它不需要锁，也不会跨线程等宿主。
    ///
    /// 【为什么"最近一块"够用】读数只用来决定"越界读要不要算缺陷"。判断错一个块不
    /// 影响任何行为 —— 它只影响一行日志要不要打出来。
    pub(super) fn transport_is_rolling(&self) -> bool {
        self.streams[ProcessStream::Realtime.index()]
            .last_playing
            .load(Ordering::Acquire)
    }

    /// 把**最近一块**的宿主上下文打成一行（非实时线程；由会话 actor 驱动）。
    ///
    /// 【为什么必须有这一行】排查"起播窗口/位置钉住"时，唯一的硬事实是**宿主到底
    /// 给了什么**：`state` 的哪一位、`projectTimeSamples` 动不动、
    /// `continousTimeSamples` 有没有值、`projectTimeMusic` 有没有值。此前这些字段
    /// 一个都没有被打出来，于是每一轮都只能靠"用户再听一遍"来猜是哪一种形状。
    ///
    /// 【为什么读环形记录而不是新开一组原子】环里已经逐块记下了全部字段（音频线程
    /// 只写原子、不分配），复用它就不必再维护第二份会漂移的读数。
    pub(crate) fn log_capture_context(&self) {
        let Some(ring) = self.block_trace.get() else {
            return;
        };
        let Some((line, key)) = ring.last_context() else {
            return;
        };
        // 【去重键不含位置】见 `BlockTraceRing::last_context`：按整行去重等于每块一行
        // （位置一直在走 ⇒ 整行一直不同）。位置本身由每 `CONTEXT_SUMMARY_MS` 一行的
        // 汇总负责，形状真的变了才值得单独一行。
        let now = std::time::Instant::now();
        let mut last = self.last_ctx_diag.lock_or_recover();
        let unchanged = last.as_ref().is_some_and(|(key_before, at)| {
            key_before == &key && now.duration_since(*at) < CONTEXT_SUMMARY_MS
        });
        if unchanged {
            return;
        }
        *last = Some((key, now));
        // 【为什么是 DEBUG】这一行回答"宿主此刻给了什么形状"，不是"出了什么事"。
        // 日志档位就是按这个分的（log_policy：High = 逐回调 / 逐块诊断），而它此前以
        // WARN 打出来 —— 一次 30 秒的渲染里它占 91 行，WARN 渠道里全是读数。位置钉住、
        // music 冻结这类**形状**，选了 High 的人一定会看到。
        log::debug!("{line}");
    }

    /// 把**音频线程**记下的 pass 读数汇总成一行（非实时线程）。
    ///
    /// 【为什么必须搬出来】那一行此前直接在 `process` 里 `log::debug!`：取日志的全局
    /// 互斥锁、`speed` 那段还要 `format!` 分配，全都在实时线程上。一次不可预测的阻塞
    /// 就是一次爆音 / 丢帧，而它描述的绝大多数是**正常**的换遍。
    ///
    /// 【为什么按 30 s 汇总】一次 10 分钟的会话里逐遍打就是几百行，而"换了几遍、最后
    /// 一遍为什么"这两个问题一秒钟就能从汇总里读出来。
    pub(crate) fn report_capture_passes(&self) {
        const INTERVAL: std::time::Duration = std::time::Duration::from_secs(30);
        let total: u64 = self
            .streams
            .iter()
            .map(|geometry| geometry.pass.load(Ordering::Acquire))
            .sum();
        if total == 0 {
            return;
        }
        {
            let mut last = self.last_pass_report.lock_or_recover();
            if let Some((seen, at)) = *last {
                if seen == total || at.elapsed() < INTERVAL {
                    return;
                }
            }
            *last = Some((total, std::time::Instant::now()));
        }
        let streams = [
            ProcessStream::Realtime,
            ProcessStream::Prefetch,
            ProcessStream::Offline,
        ]
        .into_iter()
        .filter_map(|stream| {
            let geometry = &self.streams[stream.index()];
            let pass = geometry.pass.load(Ordering::Acquire);
            if pass == 0 {
                return None;
            }
            Some(format!(
                "{}:pass={pass},reason={},raw={},local={},frames={},kind={}",
                stream.as_str(),
                PassReason::from_code(geometry.pass_reason.load(Ordering::Acquire))
                    .map_or("none", |reason| reason.as_str()),
                geometry.pass_raw.load(Ordering::Acquire),
                geometry.pass_local.load(Ordering::Acquire),
                geometry.pass_frames.load(Ordering::Acquire),
                CapturePassKind::from_code(geometry.pass_kind.load(Ordering::Acquire)).as_str(),
            ))
        })
        .collect::<Vec<_>>()
        .join(" ");
        // 【这两个读数一并带上】它们此前只在音频线程那一行里出现过（`speed=` 是
        // "这一遍是渲染还是实时监听"的直接证据，`fed=` 是喂入总帧数）。搬走那一行
        // 之后必须有人继续报它们，否则判读那一段的依据就消失了。
        log::debug!(
            "[capture] passes total={total} [{streams}] speed={} fed={}",
            self.processing_pass
                .feed_speed()
                .map(|speed| format!("{speed:.0}x"))
                .unwrap_or_else(|| "n/a".to_owned()),
            self.processing_pass.feed_total_frames(),
        );
    }
    /// 【B0】把 I-2 / I-3 的读数打成两行。**非实时线程**（UI 定时器）。
    ///
    /// 【为什么要这两行】本轮之前，排查"咔"只能靠"用户再听一遍"：插件里没有
    /// "这一块换了源"与"这一块位置回退了"的读数，于是同一个症状被反复归因到
    /// 不同机理。这两行把它变成可判定的数字：
    ///
    ///   * `[capture] pass` —— 一次播放里换了几次内容源（I-2，理想为 0）；
    ///
    ///   * `[capture] clock` —— 位置是否逐块续接（I-3，`rewinds` 理想为 0）。
    ///
    /// 【为什么去重】它们由 20 ms 的界面定时器驱动；不去重就是每秒 50 行。判据取
    /// "内容变没变"：所有计数都进了指纹，变了才打印。
    pub(crate) fn log_capture_report(&self) {
        if self.is_bound() || self.bound_once.load(Ordering::Acquire) {
            // ARA 实例不走 Capture 仲裁：这两行的数字对它是无意义的零。
            return;
        }
        if !self.capture.has_material() && !self.processing_pass.is_preview() {
            return;
        }
        let switches = self.rung_switches.load(Ordering::Acquire);
        let from = self.rung_last_from.load(Ordering::Acquire);
        let to = self.rung_last_to.load(Ordering::Acquire);
        let pass_switches = self.pass_switches.load(Ordering::Acquire);
        let output = self.capture_output();
        let prepared = self.capture_prepared.load(Ordering::Acquire);
        let ready = self.capture_ready_revision.load(Ordering::Acquire);
        // 【真机诊断】预览 pass 的相位 / 原点 / 游标：回答“它有没有确认、从哪开始、
        // 走到哪”。没有这一行，1 s 截断只能靠用户复述。
        let (preview_phase, preview_origin, preview_cursor) = self.processing_pass.preview_state();
        let line = format!(
            "[capture] pass: take={} prepared={prepared} ready_revision={ready} \
             output={} switches={switches} pass_switches={pass_switches} last={}->{} \
             preview_phase={preview_phase} preview_origin={preview_origin:?} \
             preview_cursor={preview_cursor}",
            self.capture.revision(),
            output.as_str(),
            CaptureOutput::from_code(from as u8).map_or("none", |value| value.as_str()),
            CaptureOutput::from_code(to as u8).map_or("none", |value| value.as_str()),
        );
        {
            let mut last = self.last_pass_diag.lock_or_recover();
            if last.as_deref() != Some(line.as_str()) {
                *last = Some(line.clone());
                // 【为什么是 DEBUG】switches 看着像故障计数，其实**不是**：一次正常
                // 渲染里它一定有值 —— 每个 pass 的第一块都会从上一遍的源切到这一遍的
                // 源（现场 30 秒 11 次，全部落在 pass 边界）。真正的故障计数在
                // [capture] clock（位置倒退）与 [click]（未覆盖帧）那两行里。
                log::debug!("{line}");
            }
        }
        // 【为什么按流遍历而不是挑一个下标】旧实现用 `snapshot_index_for_rate(工程率)`
        // 去索引 `streams[]` —— 那是**快照发布器**的下标（0/1），不是进程流的下标
        // （0=realtime/1=prefetch/2=offline）。48 kHz 工程因此永远读到 prefetch，
        // 而实时流一个块都没被记过 ⇒ 这一行在现场日志里**一行都没打出来**。
        for stream in [
            ProcessStream::Realtime,
            ProcessStream::Prefetch,
            ProcessStream::Offline,
        ] {
            self.log_clock_line(stream);
        }
    }

    /// 一条进程流的位置续接读数（非实时线程）。
    fn log_clock_line(&self, stream: ProcessStream) {
        let geometry = &self.streams[stream.index()];
        let blocks = geometry.blocks.load(Ordering::Acquire);
        if blocks == 0 {
            return;
        }
        // 【这一行的判读方式】稳态下 `delta_min == delta_max == 块长` 且
        // `rewinds == 0`。任何别的形状都说明位置记账漏了一项 —— 而那就是咔。
        //
        // `counted=` 是"位置由计数器推进的块数"，`jumps=` 是"宿主报的位置与计数器
        // 不同"的次数。两者都大而 `rewinds` 为 0 是**健康**的：说明宿主确实钉住过
        // 位置，而每次它恢复报告时我们都跟上了。
        // `ui_offset=` / `lead=` / `window=` 是 UI 播放头域的读数：offset 是当前
        // 喂入位与光标之间的差；lead 是停播时实测到的宿主渲染领先量（`none` = 本次
        // 会话还没停过播，升起时会退回预热窗中点）；window 是最近一次预热窗宽度。
        let line = format!(
            "[capture] clock: stream={} blocks={blocks} pass={} pass_reason={} counted={} frames={} \
             jumps={} last_jump={} rewinds={} pass_rewinds={} delta_min={} delta_max={} \
             resyncs={} rising={} continuous={} music={} ui_offset={} lead={} window={} feed={}",
            stream.as_str(),
            geometry.pass.load(Ordering::Acquire),
            PassReason::from_code(geometry.pass_reason.load(Ordering::Acquire))
                .map_or("none", |reason| reason.as_str()),
            geometry.counted_blocks.load(Ordering::Acquire),
            geometry.counted_frames.load(Ordering::Acquire),
            geometry.jumps.load(Ordering::Acquire),
            geometry.last_jump.load(Ordering::Acquire),
            geometry.clock_rewinds.load(Ordering::Acquire),
            // 【为什么必须与 `rewinds` 并排】那一位不数 pass 边界，于是"每 1.024 s
            // 重锚一次"在旧读数里完全不可见（现场 passes 20→51 而 rewinds=1）。
            geometry.pass_rewinds.load(Ordering::Acquire),
            geometry.clock_delta_min.load(Ordering::Acquire),
            geometry.clock_delta_max.load(Ordering::Acquire),
            geometry.position_resyncs.load(Ordering::Acquire),
            geometry.rising_edges.load(Ordering::Acquire),
            geometry.continuous_used.load(Ordering::Acquire),
            geometry.music_used.load(Ordering::Acquire),
            geometry.playhead_offset.load(Ordering::Acquire),
            if geometry.render_lead_valid.load(Ordering::Acquire) {
                geometry.render_lead.load(Ordering::Acquire).to_string()
            } else {
                "none".to_string()
            },
            geometry.pre_roll_window.load(Ordering::Acquire),
            match geometry.feed.load(Ordering::Acquire) {
                1 => "pinned",
                _ => "transport",
            },
        );
        // 【读数归读数，事件归事件】这一行是**周期性读数**：只要 `jumps` 变了它就
        // 变，而 `jumps` 在正常会话里一直在动（宿主每次恢复报位置都算一次）。于是
        // 它每 100 ms 就可能打一行，30 秒的渲染里占 110 行 —— 全是 WARN。
        //
        // 它真正想报警的只有一件事：**位置倒退**（`rewinds` / `pass_rewinds` 增长）。
        // 那是「内容被重播一遍」的签名，用户听到的就是一次咔。所以读数降到 DEBUG
        // （High 档），倒退增长时另发一条 WARN **事件** —— 一次一条，带前后读数。
        let rewinds = geometry.clock_rewinds.load(Ordering::Acquire)
            + geometry.pass_rewinds.load(Ordering::Acquire);
        let seen = self.clock_rewinds_seen[stream.index()].swap(rewinds, Ordering::AcqRel);
        if rewinds > seen {
            log::warn!(
                "[capture] clock regression: stream={} rewinds {}->{} (delta_min={} delta_max={} pass={} feed={}) — content was replayed backwards, a click is audible there",
                stream.as_str(),
                seen,
                rewinds,
                geometry.clock_delta_min.load(Ordering::Acquire),
                geometry.clock_delta_max.load(Ordering::Acquire),
                geometry.pass.load(Ordering::Acquire),
                match geometry.feed.load(Ordering::Acquire) {
                    1 => "pinned",
                    _ => "transport",
                },
            );
        }
        let mut last = self.last_clock_diag.lock_or_recover();
        if last.as_deref() != Some(line.as_str()) {
            *last = Some(line.clone());
            log::debug!("{line}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::click::{ClickClass, ClickReport};
    use std::time::{Duration, Instant};

    fn report(class: ClickClass, blamed: bool, severity: f32, body: &str) -> ClickReport {
        ClickReport {
            class,
            blamed,
            severity,
            body: body.to_owned(),
        }
    }

    /// **同一窗口里的同类读数合并成一行，且留下最强的那一条。**
    ///
    /// 【为什么这条必须钉住】现场 30 秒的渲染有 182 条 `envelope` 读数。逐条打出来时
    /// 日志只剩噪声；而只计数不保留正文时，「这一下在工程第几秒」就丢了 —— 那正是
    /// 排查时要的东西。合并必须同时保住这两件事。
    #[test]
    fn a_window_of_readings_collapses_into_one_line_that_keeps_the_worst() {
        let mut readout = ClickReadout::default();
        let start = Instant::now();
        for index in 0..40 {
            readout.push(
                report(
                    ClickClass::Envelope,
                    false,
                    1.0 + index as f32,
                    &format!("ratio={:.3} block={index} at=1.000s", 0.5 + index as f32),
                ),
                start,
            );
        }
        assert!(
            readout
                .flush_due(start + Duration::from_millis(10))
                .is_empty(),
            "窗口没到就不许输出"
        );
        let lines = readout.flush_due(start + CLICK_READOUT_WINDOW + Duration::from_millis(1));
        assert_eq!(lines.len(), 1, "同类必须合并成一行：{lines:?}");
        let (level, line) = &lines[0];
        assert_eq!(*level, log::Level::Debug, "只是读数：不许进 WARN");
        assert!(line.contains("x40"), "必须报出一共几条：{line}");
        assert!(
            line.contains("block=39"),
            "必须留下最强那一条的完整读数（含位置）：{line}"
        );
    }

    /// **可归因的那一半走 WARN，而且收口更早**：证据要回答「在第几秒」。
    #[test]
    fn an_attributable_reading_is_warned_and_closed_sooner() {
        assert!(
            CLICK_BLAME_WINDOW < CLICK_READOUT_WINDOW,
            "证据的窗口必须比读数短：证据的价值随位置精度衰减"
        );
        // 持续的证据：桶在 1 s 窗口处收口（不会攒到 5 s 的读数窗口）。
        let mut readout = ClickReadout::default();
        let start = Instant::now();
        let last = CLICK_BLAME_WINDOW - Duration::from_millis(10);
        readout.push(
            report(
                ClickClass::Step,
                true,
                0.8,
                "block=7 at=2.500s uncovered=96",
            ),
            start,
        );
        readout.push(
            report(
                ClickClass::Step,
                true,
                0.8,
                "block=8 at=2.520s uncovered=96",
            ),
            start + last,
        );
        assert!(
            readout
                .flush_due(start + CLICK_BLAME_WINDOW - Duration::from_millis(50))
                .is_empty(),
            "窗口没到、也还没安静下来，不许输出"
        );
        let lines = readout.flush_due(start + CLICK_BLAME_WINDOW + Duration::from_millis(1));
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert_eq!(lines[0].0, log::Level::Warn);
        assert!(lines[0].1.contains("uncovered=96"), "{}", lines[0].1);
    }

    /// **事件停下就把桶冲出去**：否则一次渲染的最后一条会随会话一起消失。
    #[test]
    fn a_quiet_bucket_is_flushed_before_its_window_ends() {
        let mut readout = ClickReadout::default();
        let start = Instant::now();
        readout.push(
            report(ClickClass::Hole, false, 50.0, "block=3 at=9.000s"),
            start,
        );
        let lines = readout.flush_due(start + CLICK_READOUT_QUIET + Duration::from_millis(1));
        assert_eq!(lines.len(), 1, "安静下来就必须落盘：{lines:?}");
        assert!(lines[0].1.starts_with("[click] hole "), "{}", lines[0].1);
    }

    /// 只有一条时，输出必须与逐条打印**逐字同形**（读者不该看出它是被合并的）。
    #[test]
    fn a_single_reading_keeps_the_historical_line_shape() {
        let mut readout = ClickReadout::default();
        let start = Instant::now();
        readout.push(
            report(
                ClickClass::Switch,
                false,
                0.0,
                "block=2 at=0.000s seam=fade-in",
            ),
            start,
        );
        let lines = readout.flush_due(start + CLICK_READOUT_QUIET + Duration::from_millis(1));
        assert_eq!(lines[0].1, "[click] switch block=2 at=0.000s seam=fade-in");
    }

    /// 不同归因结论各自成桶：一条读数不许把另一条「带上去」或「压下来」。
    #[test]
    fn blame_never_leaks_across_the_same_class() {
        let mut readout = ClickReadout::default();
        let start = Instant::now();
        readout.push(report(ClickClass::Envelope, false, 4.0, "a"), start);
        readout.push(report(ClickClass::Envelope, true, 1.0, "b"), start);
        let lines = readout.flush_due(start + CLICK_READOUT_WINDOW + Duration::from_millis(1));
        assert_eq!(lines.len(), 2, "两类各一行：{lines:?}");
        let levels: Vec<log::Level> = lines.iter().map(|(level, _)| *level).collect();
        assert!(levels.contains(&log::Level::Warn));
        assert!(levels.contains(&log::Level::Debug));
    }
}
