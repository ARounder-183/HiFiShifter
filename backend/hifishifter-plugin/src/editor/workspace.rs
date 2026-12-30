//! 工程编辑权限是同一活ARA文档renderer区域并集，音频输出仍按各renderer原分配隔离。
use crate::render::document::{DocumentSession, ImportClaims};
use crate::render::ownership::region_owners;
use crate::sync::{MutexExt, DOCUMENT_TRANSACTION};
use hifishifter_kernel::state::TimelineState;
use std::collections::BTreeSet;
use std::sync::atomic::Ordering;

/// 一个 item 没有 ARA 音频多久之后，就从"在途"改判为"等不到了"。
///
/// 【为什么是 2 秒】一次正常的 ARA 重认领（`begin_editing` … `end_editing`）在数百
/// 毫秒内完成；2 秒足够覆盖一次分割/粘贴/切换 active take 后的回流。超过它仍无源，
/// 再显示"正在等待"就是在骗用户 —— 转成带原因的 `unavailable`，让用户知道该做什么。
///
/// 【为什么 `pub(crate)`】应用状态（`EditorSession::state` 的 `pending`）也必须按同一
/// 口径判断"是否仍在争取"：只数"缺 `source_path` 的片段"会让终态（folder 父轨 /
/// 读取失败 / 超期）把状态永久钉在"进行中"。
pub(crate) const PENDING_MEDIA_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(2);

/// 把宿主的 **item 增益**投影到 item 层（`clip.clip_gain`）。
///
/// 【契约】只写 item 层，绝不写 `clip.gain`（active take 投影），也绝不写
/// `takes[].gain`。宿主已经在这个 item 上施加过 `D_VOL`，插件再乘一次就是
/// 把同一个旋钮乘两遍；而把 item 写进 take 投影会让下一次 `sync_take_from_flat`
/// 把 take 层覆盖成 item 值，用户的 take 音量静默消失。
/// 把宿主的**两层增益**各自投影到自己那一层。
///
/// 【为什么 `clip_gain` 必须在这里写】它才是前端读的那一栏
/// （`timeline/clipGain.ts`，画布与旋钮都用它）。而 `clip.gain` 是
/// `skip_serializing` 的 DSP 别名，序列化时不出门。缺了这一行，任何一次 `D_VOL`
/// 变化之后载荷都回吐旧值：旋钮与波形峰值回弹，回执也永远对不上
/// （"clip was edited in the host but its ARA geometry has not caught up"）。
///
/// 【take 层为什么取 `g.take_gain` 而不是 `g.item_gain`】`HostClipGeometry` 同时带着
/// 两层读数（`item_gain` = item 的 `D_VOL`，`take_gain` = 这条 take 的 `D_VOL`）。
/// 拿 item 层顶替 take 层，等于让"载荷里的 take 音量"变成 item 音量的副本：用户在 take
/// 属性面板里改的音量在界面上看不到，回执还会拿它当期望值报出必然的分歧。
///
/// 【为什么只写几何描述的那一条 take】一个 item 可以有多条 take，各自的 `D_VOL` 互不
/// 相干；`g` 只描述本实例绑定的那一条（`g.take_id`）。载荷里的 take id 带命名空间
/// 前缀，因此按**后缀**认领；认不到就**不写这一栏**，而不是拿 item 增益顶上。
fn decorate_item_gain(clip: &mut serde_json::Value, g: &crate::host::geometry::HostClipGeometry) {
    clip["clip_gain"] = serde_json::json!(g.item_gain);
    clip["gain"] = serde_json::json!(g.take_gain);
    if let Some(takes) = clip["takes"].as_array_mut() {
        if let Some(take) = takes.iter_mut().find(|take| {
            !g.take_id.is_empty()
                && take["id"]
                    .as_str()
                    .is_some_and(|id| id.ends_with(g.take_id.as_str()))
        }) {
            take["gain"] = serde_json::json!(g.take_gain);
        }
    }
    clip["host_gain"] = serde_json::json!({"item":g.item_gain,"take":g.take_gain});
}

/// 把宿主枚举到的全部 take 投影进显示用 Clip。
///
/// 【为什么只在集合或 active 变化时重建】take 集合稳定时不动它，才能保住 slip/trim 的
/// 乐观预览（它们写在 active take 的扁平 `source_start_sec`/`source_end_sec` 上）。
/// 一旦重建就 `normalize_takes()`，把 active take 重新物化 —— 所以只在该重建的时候重建。
/// active 变化必须算作"该重建"：宿主换了当前 take，界面却还指着旧的那条 lane，是错的。
///
/// 【安全底线】**除被 ARA 授权的那一个 take 外，任何 take 都不带 `source_path`**。
/// 这份清单是显示占位，PCM 只能经 ARA 授权取得（`render/source.rs`）；非 active take
/// 更不在本实例的 ARA 范围内。授权 take 由 `authorized_take` 指名（见
/// `DocumentSession::authorized_takes`），本函数只为它保留已有的授权媒体投影。
///
/// 【为什么无条件重建，而不是"未变则早退"】此前的早退判据是"active take id / take id
/// 列表 / `loop_enabled` 都没变就跳过"。那是一个**枚举型**判据：宿主能改、而判据没
/// 把一份**已授权媒体身份**搬到 `take` 上。
///
/// 【为什么只搬这些字段】源窗口 / 倍率 / 名字 / 声道模式都是宿主几何，由清单或 ARA
/// 映射提供；这里只补"这份采样是哪一个文件"这一族身份字段（与 `sync_host_takes` 的
/// 嫁接同一原则）。两条路径（清单重建、渲染派生）共用它，避免字段集再次分叉。
fn apply_take_media(
    take: &mut hifishifter_kernel::state::ClipTake,
    media: &hifishifter_kernel::state::ClipTake,
) {
    take.source_path = media.source_path.clone();
    take.source_path_relative = media.source_path_relative.clone();
    take.duration_sec = media.duration_sec;
    take.duration_frames = media.duration_frames;
    take.source_sample_rate = media.source_sample_rate;
    take.source_file_fingerprint = media.source_file_fingerprint;
    take.source_file_mtime = media.source_file_mtime;
    take.source_file_size = media.source_file_size;
    take.waveform_preview = media.waveform_preview.clone();
    take.pitch_range = media.pitch_range.clone();
}

/// 分割派生：把父段的授权媒体身份借给右半段。
///
/// 【为什么需要】宿主分割**不改变音频源** —— 两半指向同一个文件。父段已被 ARA 授权，
/// 所以右半段可以立刻显示波形，不必等宿主为它重新分配 region。缺了这条，分割后右半段
/// 会停在一段"等待 REAPER 提供音频"的占位里（用户报障过）。
///
/// 【为什么两条路径都要调】清单路径（`present_host_inventory`，经 `sync_host_takes`
/// 的 `inherited_media`）与渲染路径（`workspace_timeline_locked`）各建一份时间线。
/// 只给清单补，界面显示正常，但**渲染出来的右半段仍是无源静音**（上一篇 Plan 明写
/// "两处都要"，只做了一半）。
///
/// 【为什么只借媒体身份】源窗口 / 倍率 / 名字都是右半段自己的宿主几何；这里只补
/// `source_path` 一族字段，与 `sync_host_takes` 的嫁接同一原则：同一 `audio_source`、
/// 已在授权范围内。父段自己也可能还没拿到音频（例如它也是被隔离的倒放片段）—— 那就
/// 什么都不借，右半段照常显示为"在途"。
pub(crate) fn derive_split_media(
    timeline: &mut TimelineState,
    lineage: &std::collections::HashMap<String, String>,
    prefix: &impl Fn(&str) -> String,
) {
    for (right, left) in lineage {
        let right_id = prefix(&format!("ara-item-{right}"));
        let left_id = prefix(&format!("ara-item-{left}"));
        let Some(media) = timeline
            .clips
            .iter()
            .find(|clip| clip.id == left_id)
            .filter(|parent| parent.source_path.is_some())
            .map(|parent| parent.active_take().clone())
        else {
            continue;
        };
        let Some(clip) = timeline.clips.iter_mut().find(|clip| clip.id == right_id) else {
            continue;
        };
        // ARA 已经认领过这一条 ⇒ 它有自己的授权媒体，不覆盖。
        if clip.source_path.is_some() {
            continue;
        }
        if clip.takes.is_empty() {
            let mut take = hifishifter_kernel::state::ClipTake::from_clip(clip);
            apply_take_media(&mut take, &media);
            // 分割派生不改变分析所依据的源内容；借媒体的同时保留父段的音节缓存。
            take.syllable_analysis = media.syllable_analysis.clone();
            clip.takes.push(take);
            clip.active_take_id = clip.takes.first().map(|take| take.id.clone());
        } else {
            let index = clip
                .takes
                .iter()
                .position(|take| Some(take.id.as_str()) == clip.active_take_id.as_deref())
                .unwrap_or(0);
            apply_take_media(&mut clip.takes[index], &media);
        }
        clip.normalize_takes();
    }
}

/// 一次清单重建要用的**授权媒体**事实。
///
/// 【为什么收成一个结构体】这四个值回答的是同一个问题 —— "这条 item 的采样在哪、
/// 算不算已授权" —— 且只在重建 take 列表时一起使用。分成四个位置参数会让调用点出现
/// 一串 `Option<&_>`，读者无法判断哪个是哪个（其中两个还都是 `Option<&str>`）。
struct HostTakeMedia<'a> {
    /// ARA 授权那一刻 active take 的 GUID。
    authorized_take: Option<&'a str>,
    /// ARA 授权那一刻 active take 的**源文件路径**（`authorized_sources`）。
    /// 只在 GUID 对不上时作为回退身份（见 `granted`）。
    authorized_source: Option<&'a str>,
    /// 分割出来的右半段：父段已被授权的媒体身份（见 `present_host_inventory`）。
    /// 右半段没有自己的 region，所以 `authorized_take` 是 `None`；但它的源与父段是
    /// 同一个文件、父段已授权 ⇒ 可以借用。这是**显示**的补位，不是新的授权。
    inherited_media: Option<&'a hifishifter_kernel::state::ClipTake>,
    /// 本实例**手里有 PCM** 的那份身份（活着的 region 指向它，且它在 `edit_sources` 里）。
    ///
    /// 【为什么这一环比"保留上一轮"更强】它每一轮都能**重新求值**：clip 被整份重建
    /// （`ara-region-*` 升级成 `ara-item-*`）时"上一轮"已经不存在了，而 region → source →
    /// PCM 这条链仍然在。这正是"重开工程后全部 Clip 都在等音频"的那条断链。
    pcm_media: Option<&'a crate::editor::media_identity::PcmFacts>,
}

/// 重建一条 clip 的 take 列表（**每次**都重建，不做增量比对）。
///
/// 覆盖的属性（`channel_mode`、`reversed`、take 名、源窗口、倍率）改了之后增量比对会
/// 早退，界面停在旧值 —— 用户报的"改了声道模式，闪一下又变回去"就是它（乐观更新先亮，
/// 下一份权威 payload 又发旧值）。枚举永远补不完，所以现在**每次都重建**，并把宿主不
/// 报告的插件自有字段（MIDI 音符、声道判定档案、包络、拉伸标记）从旧 take **合并**过来。
fn sync_host_takes(
    clip: &mut hifishifter_kernel::state::Clip,
    item: &crate::host::UiItem,
    prefix: &impl Fn(&str) -> String,
    media: HostTakeMedia<'_>,
    track_has_instrument: bool,
) {
    let expected: Vec<String> = item
        .takes
        .iter()
        .map(|take| prefix(&take.geometry.take_id))
        .collect();
    if expected.is_empty() {
        return;
    }
    let active = item
        .takes
        .iter()
        .find(|take| take.active)
        .map(|take| prefix(&take.geometry.take_id));
    // 【为什么必须把授权媒体搬到新 take 上】这份重建从宿主元数据造 take，而宿主元数据
    // **按设计**不带 `source_path`；随后 `normalize_takes()` 会把 active take 物化到扁平
    // 投影上，于是 `clip.source_path` 被清空 —— 每个 ARA 已授权片段都会变成"等待宿主
    // 音频"的斜纹占位（连波形一起消失）。
    //
    // 授权媒体只挂到 GUID 与记录相等的那一个 take 上：用户在 REAPER 里换了 active take
    // 而 ARA 尚未重新认领时，GUID 对不上 ⇒ 一个都不挂（宁可显示占位，也不把上一个 take
    // 的采样挂到新 take 上）。
    let granted = media
        .authorized_take
        .and_then(|guid| {
            item.takes
                .iter()
                .position(|take| take.geometry.take_id == guid)
        })
        // 【回退：同一 item 内、源文件与授权那一刻相同的 take】用户把 active take 换成
        // **同一个文件**的另一个 take（复制 take、切换 take）时 GUID 变了，内容却没变。
        // 文件名相同即证明"同一份已授权 PCM"，可以安全地把授权媒体挂上去 —— 否则明明
        // 有音频的片段会显示占位。路径为空（读不到）时不回退，保持"宁可不挂"。
        .or_else(|| {
            let wanted = media.authorized_source.filter(|name| !name.is_empty())?;
            item.takes
                .iter()
                .position(|take| take.geometry.source_file_name.as_deref() == Some(wanted))
        });
    // 【为什么按 id 合并而不是整体替换】宿主元数据只描述**几何与媒体**；take 上的
    // 插件自有内容（MIDI 音符、声道判定档案、包络、拉伸标记、源声道数）宿主根本不报告。
    // 整体替换会在每次清单刷新时把它们抹掉。先按 id 建一份旧值索引，逐字段合并。
    let existing: std::collections::HashMap<String, &hifishifter_kernel::state::ClipTake> = clip
        .takes
        .iter()
        .map(|take| (take.id.clone(), take))
        .collect();
    let takes: Vec<serde_json::Value> = item
        .takes
        .iter()
        .map(|take| {
            let g = &take.geometry;
            let id = prefix(&g.take_id);
            let old = existing.get(&id);
            serde_json::json!({
                "id": id,
                "name": take.name,
                "source_start_sec": g.source_start_sec,
                "source_end_sec": g.source_start_sec + g.duration_sec * g.playback_rate,
                // 倍率由 `host::facts` 的唯一投影写入（见那里的说明）：这里再写一次，
                // 等于让两个写者各自维护同一份宿主事实。
                "channel_mode": g.channel_mode,
                // 宿主报告的方向；读不到时 `take_reversed` 已落成 false（按正放）。
                "reversed": take.reversed,
                // 循环源（item 级）。内核的 `loop_enabled` 语义与 REAPER 的循环源一致：
                // 对**整份媒体**取模回绕，而插件物化的 PCM 就是完整源。
                "loop_enabled": g.loop_source,
                // 宿主不报告、必须从旧 take 继承的插件自有内容。
                "source_channels": old.and_then(|take| take.source_channels),
                "channel_decision": old.and_then(|take| take.channel_decision),
                "midi_note_data": old.and_then(|take| take.midi_note_data.clone()),
                "midi_fill_gaps": old.is_some_and(|take| take.midi_fill_gaps),
                // 宿主 MIDI 快照优先。
                //
                // 【`or_else` 现在只覆盖一种情况：这一轮**没有**宿主快照】三种来源分别是
                // ① 宿主读到了（哪怕 0 个音符）⇒ 用宿主那份；② 这条 take 不是 MIDI
                // （换成音频 take / 宿主没有 MIDI 扩展）⇒ 保留插件上一轮内容；
                // ③ 宿主说是 MIDI 但**读失败** ⇒ 也保留上一轮，但 `degraded` 会变化，
                // 因此清单会重新发布、界面能显示"宿主 MIDI 读取失败"。
                //
                // 【为什么"空"不会走到这里】`read_midi_take` 对空 take 返回
                // `Ok(Some(空快照))` —— 空是一个值。旧实现把它压成 `None`，于是这里用
                // 上一轮内容补位，用户删光音符后画布永远停在删除前。
                "midi_take": take
                    .midi
                    .as_ref()
                    .map(|snapshot| {
                        let mut data = snapshot.data.clone();
                        // 【宿主乐器检测】有 VSTi 时默认关闭 HFS 试听，避免叠音。
                        // 用户显式设置由 EditState.midi_previews 覆盖（它 apply 在后）。
                        data.preview.enabled = !track_has_instrument;
                        data
                    })
                    .or_else(|| old.and_then(|take| take.midi_take.clone())),
                "syllable_analysis": old.and_then(|take| take.syllable_analysis.clone()),
                "stretch_markers": old.map(|take| take.stretch_markers.clone()).unwrap_or_default(),
                "envelopes": old.and_then(|take| take.envelopes.clone()),
            })
        })
        .collect();
    let Ok(mut rebuilt) = serde_json::from_value::<Vec<hifishifter_kernel::state::ClipTake>>(
        serde_json::Value::Array(takes),
    ) else {
        return;
    };
    /*
     * 【跨序列化边界必须重算规范哈希】
     *
     * `MidiTakeData::content_hash` 标了 `skip_serializing`（它是进程内缓存键，
     * 不该落盘、也不该跨边界传），而上面这一跳正是**一次 JSON 往返** —— 哈希必被清空。
     * 不重算的后果不是"少一个诊断字段"：`TimelineClipTake::midi_take_content_hash`
     * 会永远是 `None`，前端据此判"内容没变"，于是**任何等音符数的修改都进不来**
     * （删 4 个再加 4 个、改音高、改力度…）。
     *
     * 这与 `Take::set_midi_take` 里那句 `refresh_hash()` 是同一条纪律：谁把内容搬过
     * 边界，谁负责重算。
     */
    for take in &mut rebuilt {
        if let Some(data) = take.midi_take.as_mut() {
            data.refresh_hash();
        }
    }
    // 把媒体身份搬到该搬的那个 take 上。只搬**媒体身份**字段：源窗口 / 倍率 / 名字 /
    // 声道模式都是宿主几何，由上面的清单提供。
    //
    // 【搬到哪一个】判据收敛在 `media_identity::choose_link`（单一入口，可单测）：
    // - 宿主这一次的观察与 item 对得上（`granted`）→ 挂到 GUID 相等的那一个 take；
    // - 分割出来的右半段（`media.inherited_media`）→ 挂到自己的 active take；
    // - **本实例手里有 PCM**（`media.pcm_media`）→ 挂到 active take；
    // - 前三环都缺席 → 保留上一轮已有的身份；
    // - 宿主换了 take → 一个都不挂（宁可占位，也不挂错的采样）。
    let host_switched_take =
        granted.is_none() && (media.authorized_take.is_some() || media.authorized_source.is_some());
    // 授权媒体的来源取现有 active take（`normalize_takes` 保证它与扁平投影一致）；
    // 无 take 的扁平 clip 退回投影本身。
    let owned_media = || {
        if clip.takes.is_empty() {
            hifishifter_kernel::state::ClipTake::from_clip(clip)
        } else {
            clip.active_take().clone()
        }
    };
    let active_index = || item.takes.iter().position(|take| take.active);
    let inherited = media
        .inherited_media
        .and_then(|media| active_index().map(|index| (index, media.clone())));
    // 【T-C1】"知道它是哪个源"与"这一轮有采样"分开：前者永远成立，后者看 has_pcm。
    let pcm = media.pcm_media.and_then(|facts| {
        active_index().map(|index| {
            let mut media = owned_media();
            facts.apply(&mut media);
            (index, media)
        })
    });
    let has_pcm = media.pcm_media.is_some_and(|facts| facts.has_pcm);
    // 【T22：**没有记录**不等于**没有授权**】
    //
    // `authorized_takes` / `authorized_sources` 是"某一刻观察到的授权事实"，
    // 而它只有一个写者（`remap_and_log`），且要求 `region_items` 与 `ui_tracks`
    // 在同一刻都就绪。重开工程时这个条件常常不成立（几何缓存被 `clear_renderers`
    // 的 revision 推进作废、`assignments` 尚未重发、宿主 item 几何还没稳定），
    // 于是那张表被写成**空**的。
    //
    // 此前这里把"查不到记录"直接当成"未授权"：重建出来的 take 一个都不带
    // `source_path`，`normalize_takes()` 再把扁平投影一起清掉 ⇒ **一次清单轮次
    // 剥掉全部 clip 的源**。用户看到的就是"重开工程后所有 Clip 都在等宿主音频"。
    let last_known = || {
        // 只有"已经有源"时才保留；从未有过源的 clip 仍然显示占位（宁可不挂）。
        //
        // 【为什么两处都要看】扁平投影（`clip.source_path`）是 `normalize_takes()`
        // 的产物，而清单刷新可能跑在它之前；take 列表里那一份才是真正的存储。
        let owned = clip
            .takes
            .iter()
            .find(|take| take.source_path.is_some())
            .cloned()
            .or_else(|| {
                clip.source_path
                    .as_ref()
                    .map(|_| hifishifter_kernel::state::ClipTake::from_clip(clip))
            })?;
        Some((active_index()?, owned))
    };
    // 宿主换了 take ⇒ 一个都不挂，连"记忆"也不许用（见 `choose_link` 的说明）。
    let remembered = if host_switched_take {
        None
    } else {
        last_known()
    };
    let media = match crate::editor::media_identity::choose_link(
        host_switched_take,
        granted.is_some(),
        inherited.is_some(),
        has_pcm,
        remembered.is_some() || pcm.is_some(),
    ) {
        crate::editor::media_identity::Link::Authorized => {
            granted.map(|index| (index, owned_media()))
        }
        crate::editor::media_identity::Link::Inherited => inherited,
        // 【为什么 LastKnown 还要再退一次到 pcm】那是"只有身份、这一轮没有采样"的
        // 事实：采样会在下一次读到时回来，而身份一旦丢掉就再也找不回来。
        crate::editor::media_identity::Link::Pcm => pcm,
        crate::editor::media_identity::Link::LastKnown => remembered.or(pcm),
        crate::editor::media_identity::Link::None => None,
    };
    if let Some((index, media)) = media {
        apply_take_media(&mut rebuilt[index], &media);
    }
    clip.takes = rebuilt;
    clip.active_take_id = active;
    clip.normalize_takes();
    // 【take 增益按每一条 take 自己的 D_VOL 播种】放进 take 层，且保号；
    // 绝不能再从 item 层复制。normalize_takes 自 v8 起不再搬层，因此这里
    // 不会被“旧工程迁移”改写。
    for (take, host_take) in clip.takes.iter_mut().zip(item.takes.iter()) {
        take.gain = hifishifter_kernel::gain::clamp_take_gain(host_take.geometry.take_gain as f32);
    }
    // 逐 Take 播种的是权威值；再物化一次 active take 的投影，否则 `clip.gain`
    // 仍停在 normalize_takes 之前的旧值，载荷与回执会拿它当 take 层期望。
    clip.normalize_takes();
}

/// 文档级 clip id（无命名空间）→ 本回合**呈现**用的 id（带命名空间）。
///
/// 【为什么必须有这一层】`clip_ids` / `region_items` 是**文档**事实，值形如
/// `ara-region-{key}` / `ara-item-{guid}`；而 `present_host_inventory` 拿到的
/// 时间线是**编辑器**时间线，里面每一个 id 都被 `EditorSession::rewrite_ids` 加过
/// 命名空间前缀。两者的唯一差别就是前缀 —— 而这一点此前散落在四处、错了三处：
///
///   * `claimed_id` 用无前缀 id 去比带前缀的时间线 ⇒ 永远配不上 ⇒ **每轮新建一条
///     无前缀的副本 clip**，而 retain 又对无前缀 id 一律放行 ⇒ 同一个宿主 item 被
///     画成两条 clip（一条有波形、一条永远"等待宿主提供音频"，且后者盖住前者）；
///   * `resolve_model_track` 同理，于是宿主轨的模型身份解析永远失败。
///
/// 把换算收敛到**一个类型**之后，"文档 id 与呈现 id 混用"这件事在类型上就写不出来。
#[derive(Debug, Default)]
pub(crate) struct PresentedIds(std::collections::HashMap<u64, String>);

impl PresentedIds {
    fn build(
        prefix: &impl Fn(&str) -> String,
        ids: &std::collections::HashMap<u64, String>,
    ) -> Self {
        Self(
            ids.iter()
                .map(|(key, id)| (*key, prefix(id)))
                .collect::<std::collections::HashMap<_, _>>(),
        )
    }
    /// region key → 本回合的呈现 id。
    fn get(&self, key: u64) -> Option<&str> {
        self.0.get(&key).map(String::as_str)
    }
}

/// 用装配器的**同一个**构造器造一条呈现 clip，并把 id 换算到 GUI 命名空间。
///
/// 【为什么需要它】\`present_host_inventory\` 拿到的是一份**已经带命名空间**的时间线，
/// 而装配器产出的是**文档域**的 id（\`ara-item-{guid}\` / 宿主 take GUID）。两者的
/// 唯一差别就是前缀 —— 这个换算必须只有一处，否则"文档 id 与呈现 id 混用"会再一次
/// 散落成几个各写各的字符串拼接（它已经害过：\`claimed_id\` 用无前缀 id 去比带前缀的
/// 时间线，于是每轮新建一条副本 clip）。
/// 把一条**文档域**的 clip 换算到呈现域（id + 每个 take id + active take）。
///
/// 【为什么必须是同一个函数】文档域（`ara-item-{guid}` / 宿主 take GUID）与呈现域
/// （加过命名空间前缀）的唯一差别就是前缀；这个换算散落成几处各写各的字符串拼接时，
/// 它已经害过两次（`claimed_id` 用无前缀 id 去比带前缀的时间线 ⇒ 每轮新建一条副本
/// clip）。装配产物的克隆与占位构造都必须走这里。
pub(crate) fn present_document_clip(
    mut clip: hifishifter_kernel::state::Clip,
    id: &str,
    prefix: &impl Fn(&str) -> String,
) -> hifishifter_kernel::state::Clip {
    clip.id = id.to_string();
    for take in &mut clip.takes {
        take.id = prefix(&take.id);
    }
    clip.active_take_id = clip.active_take_id.as_deref().map(prefix);
    // 反序列化后再物化一次：`clip_for_item` 已调过 `normalize_takes`，但 take id 刚刚
    // 才被换算到命名空间，扁平投影必须跟着更新，否则 `active_take()` 会指回旧 id。
    clip.normalize_takes();
    clip
}

/// 装配结果 → 编辑器占位：**只**补媒体身份，不动任何几何。
///
/// 【为什么需要】`present_host_inventory` 的兜底占位是**按构造无源**的（它拿不到
/// region，也就拿不到 ARA 源身份）。而"先画占位、后装配出有源 clip"是粘贴/分割后的
/// 常态顺序：清单先看到新 item，装配在下一个安全点才产出结果。旧实现只在
/// `timeline.clips` **找不到**这条 id 时才用装配结果，于是已经画上去的占位永远
/// 不会被升级 —— 用户看到的就是"新 Clip 一直显示正在等待宿主完成音频分配，重开工程
/// 才恢复"。
///
/// 【为什么只补媒体身份】源窗口 / 方向 / 倍率 / 名字都是宿主几何（由清单提供），
/// 用装配的几何覆盖它们会把用户刚拖过的 item 弹回旧位置。
///
/// 【为什么 take 身份必须对上】`authorized_takes` 的纪律是"宁可显示占位，也不把
/// 上一个 take 的采样挂到新 take 上" —— 挂错采样是**听不见的错**，占位是看得见的。
/// 这里沿用同一条判据：active take 对不上就什么都不借。
fn adopt_assembled_media(
    clip: &mut hifishifter_kernel::state::Clip,
    assembled: Option<&hifishifter_kernel::state::Clip>,
    prefix: &impl Fn(&str) -> String,
) -> bool {
    let Some(assembled) = assembled else {
        return false;
    };
    // 已经有源 ⇒ 不覆盖（装配结果不是"更权威"，只是"另一条来源"）。
    if clip.source_path.is_some() || assembled.takes.is_empty() {
        return false;
    }
    let media = assembled.active_take();
    if media.source_path.is_none() {
        return false;
    }
    // 呈现域与文档域的 take id 只差命名空间前缀（见 `present_document_clip`）。
    if let Some(active) = clip.active_take_id.as_deref() {
        let expected = assembled.active_take_id.as_deref().map(prefix);
        if expected.as_deref() != Some(active) {
            return false;
        }
    }
    if clip.takes.is_empty() {
        let mut take = hifishifter_kernel::state::ClipTake::from_clip(clip);
        apply_take_media(&mut take, media);
        // 装配产物与这条 item 是同一份源内容：音节缓存可以直接继承，
        // 否则新 Clip 要等一次重新分析才有块（与 `derive_split_media` 同一理由）。
        take.syllable_analysis = media.syllable_analysis.clone();
        clip.takes.push(take);
        clip.active_take_id = clip.takes.first().map(|take| take.id.clone());
    } else {
        let index = clip.active_take_index().min(clip.takes.len() - 1);
        apply_take_media(&mut clip.takes[index], media);
    }
    clip.normalize_takes();
    true
}

pub(crate) fn materialise_presented_clip(
    item: &crate::host::UiItem,
    id: &str,
    track_id: &str,
    prefix: &impl Fn(&str) -> String,
) -> Option<hifishifter_kernel::state::Clip> {
    let row = crate::host::geometry::item_row_from_host(item, track_id);
    let mut clip =
        hifishifter_kernel::editor::assembly::clip_for_item(&row, track_id, None).ok()?;
    clip.track_id = track_id.to_string();
    Some(present_document_clip(clip, id, prefix))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct WorkspaceScope {
    pub regions: BTreeSet<u64>,
}
/// 该 clip 是否带插件私有的 MIDI 内容（MIDI Take / 音高参考）。
///
/// 【为什么按 `midi_content_kind` 判而不是按"有没有音频源"】MIDI item 在宿主里
/// **永远**没有可授权的音频源（ARA 只为音频 region 授权 PCM），所以"缺 source_path"
/// 对它不是"在途"，而是它的正常形状。此前它与音频占位共用同一条 pending 分支，
/// 界面上每个 MIDI item 都挂着「正在等待宿主完成音频分配」—— 而宿主根本不会给它音频。
///
/// 【为什么是 `midi_content_kind` 不是 `midi_role`】2026-12-03 的
/// `d4e828dc0`（a pitch source is a facet of the take, not a role）删掉了
/// `midi_role` 模型，载荷字段改叫 `midi_content_kind`。此处没跟改，判据恒 false，
/// 所有 MIDI clip 又掉回音频占位。判据只认 `midi_content_kind`（clip 或任一 take）。
fn clip_has_midi_content(clip: &serde_json::Value) -> bool {
    fn kind(value: &serde_json::Value) -> bool {
        value
            .get("midi_content_kind")
            .and_then(|kind| kind.as_str())
            .is_some_and(|kind| !kind.is_empty())
    }
    kind(clip)
        || clip
            .get("takes")
            .and_then(|takes| takes.as_array())
            .is_some_and(|takes| takes.iter().any(kind))
}

/// 这一轮**宿主几何确实说得出来**的呈现字段。
///
/// 【为什么是一张字段表，而不是一整条 clip】它是本轮的第二个核心类型：一个
/// **稀疏补丁**。「这一轮宿主没给几何」与「宿主说淡变是 0」在产物上完全同形（都是
/// 0），但在语义上是相反的两件事。旧实现交出的是一整份时间线，于是「没有答案」
/// 只能被读成「答案是 0」—— 现场的表现就是所有 clip 的淡变包络同时闪回 0 长度。
/// 把它做成字段表之后，「不在表里」就是「这一轮没有答案」，类型上无法被误读。
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct ClipFadeFields {
    /// Item 层增益（`Clip::clip_gain`），来自宿主 item 的 `D_VOL`。
    ///
    /// 【它为什么在这张表里】它不是淡变，但它与淡变来自**同一次**宿主几何读数。
    /// 把它留在补丁里，GUI 与渲染两条路径才会拿到同一个值。
    pub item_gain: f32,
    pub snap_offset_sec: f64,
    pub fade_in_sec: f64,
    pub fade_out_sec: f64,
    pub auto_fade_in_sec: f64,
    pub auto_fade_out_sec: f64,
    pub fade_in_shape: f64,
    pub fade_out_shape: f64,
    pub fade_in_dir: f64,
    pub fade_out_dir: f64,
    pub fade_in_s: f64,
    pub fade_out_s: f64,
}

/// 一次淡变投影的产物：**只有宿主几何覆盖到的 clip 在里面**。
///
/// 【为什么需要 `expected`】它让「这一轮覆盖了几条」变成一个可读的数（见
/// `refresh_ui_geometry` 的读数）。没有它，下一次现场只能靠复述「闪了一下」来
/// 描述缺陷。
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct FadeProjection {
    /// 取数时的宿主几何代次（诊断用）。
    pub revision: u64,
    /// 本文档的 region 身份表里有几条 clip（= 宿主**本可以**说得出来的条数）。
    pub expected: usize,
    /// clip id（**不带** GUI 命名空间前缀）→ 这一轮的字段。
    pub clips: std::collections::BTreeMap<String, ClipFadeFields>,
}

impl FadeProjection {
    /// 这一轮覆盖了几条 clip。
    pub(crate) fn covered(&self) -> usize {
        self.clips.len()
    }
}

/// 把一份稀疏淡变补丁盖到时间线上。
///
/// 【语义是补丁，不是替换】只有出现在 `projection.clips` 里的 clip 会被改写；
/// 不在里面的 clip **保持它当前的值**（在 GUI 路径上那是 `present_host_inventory`
/// 刚写下的宿主真值，在渲染路径上那是装配继承下来的上一轮发布值）。
///
/// 【为什么按 `namespace` 剥前缀而不是拼字符串】GUI 时间线里的 id 带命名空间
/// （`ui-ara-item-{guid}`），而身份表里的是裸 id。拼一遍 `format!` 等于每条 clip
/// 一次分配，而这条路径每 20 ms 跑一次。
pub(crate) fn apply_fade_projection(
    timeline: &mut TimelineState,
    projection: &FadeProjection,
    namespace: &str,
) {
    if projection.clips.is_empty() {
        return;
    }
    for clip in &mut timeline.clips {
        let Some(id) = clip.id.strip_prefix(namespace) else {
            continue;
        };
        let Some(fields) = projection.clips.get(id) else {
            continue;
        };
        clip.clip_gain = hifishifter_kernel::gain::clamp_gain(fields.item_gain);
        clip.snap_offset_sec = fields.snap_offset_sec;
        clip.fade_in_sec = fields.fade_in_sec;
        clip.fade_out_sec = fields.fade_out_sec;
        clip.auto_fade_in_sec = fields.auto_fade_in_sec;
        clip.auto_fade_out_sec = fields.auto_fade_out_sec;
        clip.fade_in_shape = fields.fade_in_shape;
        clip.fade_out_shape = fields.fade_out_shape;
        clip.fade_in_dir = fields.fade_in_dir;
        clip.fade_out_dir = fields.fade_out_dir;
        clip.fade_in_s = fields.fade_in_s;
        clip.fade_out_s = fields.fade_out_s;
    }
}

impl DocumentSession {
    /// 参数分组只沿宿主已校验的轨道GUID关联；namespace仅用于当前WebView显示身份。
    pub(crate) fn group_aliases(
        &self,
        namespace: &str,
    ) -> std::collections::BTreeMap<String, String> {
        self.ui_tracks_snapshot()
            .values()
            .map(|track| (track.guid.clone(), format!("{namespace}{}", track.id)))
            .collect()
    }
    /// GUI清单刷新不覆盖插件私有父级和顺序；新轨未出现在私有表中时保持根级。
    pub(crate) fn present_private_groups(&self, timeline: &mut TimelineState, namespace: &str) {
        // 锁序固定为 edits → host_owned（见 `host_folder_children` 的说明）：
        // `project_private_group_view` 等路径在持 edits 时读 host_owned，反向获取会死锁。
        let edits = self
            .edits
            .lock_or_recover_ranked(crate::sync::LockRank::Edits);
        let host_owned = self.host_folder_children.lock_or_recover().clone();
        edits
            .groups
            .apply(timeline, &self.group_aliases(namespace), &host_owned);
    }
    /// 显示参数根可包含无播放区域的空父轨；不创建任何clip或未经授权的源。
    fn add_group_view_tracks(&self, timeline: &mut TimelineState) {
        for host in self.ui_tracks_snapshot().values() {
            if !timeline.tracks.iter().any(|track| track.id == host.id) {
                // 【为什么不用 unwrap】这条路径跑在**宿主 UI 线程**的清单刷新里，一次
                // panic 会带走整个 DAW 会话（与同文件 `present_host_inventory` 的注释
                // 同一条纪律）。`host.name` 是宿主给的字符串，反序列化失败时降级为
                // "跳过这条轨道"，其余轨道照常呈现。
                match serde_json::from_value::<hifishifter_kernel::state::Track>(
                    serde_json::json!({"id":host.id,"name":host.name,"order":host.order,
                    "compose_enabled":true,"pitch_analysis_algo":"nsf_hifigan_onnx"}),
                ) {
                    Ok(track) => timeline.tracks.push(track),
                    Err(error) => {
                        log::warn!("[ara] skipping empty host track {}: {error}", host.id);
                    }
                }
            }
        }
    }
    /// 音频状态仍按物理轨道/区域保存；分组只改变GUI参数根投影。
    pub(crate) fn project_private_group_view(
        &self,
        timeline: &mut TimelineState,
        edits: &crate::state_channel::EditState,
    ) -> Result<(), String> {
        self.add_group_view_tracks(timeline);
        // 锁序 edits（调用方已持）→ host_owned，与 `present_private_groups` 一致。
        let host_owned = self.host_folder_children.lock_or_recover().clone();
        edits
            .groups
            .apply(timeline, &self.group_aliases(""), &host_owned);
        // 【第三轮：显示只认权威】图集是第二套编辑表示，`compose_root_views` 会**整份
        // 覆盖**这里已经合成好的数组 —— 而 authority 的编辑在那一路会被丢掉（用户看到的
        // 是"某些曲线不见了"）。现在唯一合成入口是 `compose_param_view_with`。
        self.materialize_into(timeline, edits);
        let roots = timeline
            .tracks
            .iter()
            .filter(|track| track.parent_id.is_none())
            .map(|track| track.id.clone())
            .collect::<BTreeSet<_>>();
        timeline
            .params_by_root_track
            .retain(|root, _| roots.contains(root));
        Ok(())
    }
    /// 为一次分组编辑冻结物理旧参数与分组旧投影；复制delta而非全父轨数组，保护独立子轨曲线。
    pub(crate) fn private_parameter_views(
        &self,
        selected: Option<String>,
        groups: Option<&super::private_groups::TrackGroups>,
    ) -> Result<(TimelineState, TimelineState), String> {
        let _transaction = self
            .transaction
            .lock_or_recover_named(DOCUMENT_TRANSACTION, crate::sync::LockRank::Transaction);
        let mut flat = self.workspace_timeline_locked()?;
        flat.selected_clip_id = selected;
        let edits = self
            .edits
            .lock_or_recover_ranked(crate::sync::LockRank::Edits);
        // 锁序 edits → host_owned（见 `present_private_groups` 的说明）。
        let host_owned = self.host_folder_children.lock_or_recover().clone();
        edits.apply(&mut flat);
        self.add_group_view_tracks(&mut flat);
        self.materialize_into(&mut flat, &edits);
        let mut grouped = flat.clone();
        groups
            .unwrap_or(&edits.groups)
            .apply(&mut grouped, &self.group_aliases(""), &host_owned);
        self.materialize_into(&mut grouped, &edits);
        let roots = grouped
            .tracks
            .iter()
            .filter(|track| track.parent_id.is_none())
            .map(|track| track.id.clone())
            .collect::<BTreeSet<_>>();
        grouped
            .params_by_root_track
            .retain(|root, _| roots.contains(root));
        Ok((flat, grouped))
    }
    /// item GUID → 它播放的 ARA 音频源（**显示用**的媒体身份边）。
    ///
    /// 【为什么装配的 spans 优先】`region_items` 是"region key → item GUID"的**几何**
    /// 换算边，它的唯一写者要求几何缓存、宿主 change count、region 唯一匹配、owner
    /// 分配同时成立 —— 新粘贴 / 拖动 / 循环延伸 / folder 父轨上它都可能晚一拍甚至
    /// 缺席。而 `assembly_spans` 是装配器**已经算出来**的 clip id → region 行下标，
    /// 它才是"这条 item 的音频来自哪个源"的稳定边。
    ///
    /// 把显示身份继续只挂在 `region_items` 上，就会在新粘贴的那几秒里让
    /// `pcm_by_item` 为空 ⇒ 占位拿不到媒体身份 ⇒ 用户看到"正在等待宿主完成音频分配"，
    /// 直到下一次重新加载。
    ///
    /// 【只用于显示】这条边不改变 PCM 授权：真正读采样仍走
    /// `edit_sources` / `source_states`（见 `present_host_inventory` 的说明）。
    pub(crate) fn item_source_pairs(&self) -> Vec<(String, String)> {
        // 【锁序】两张装配表只 clone 一次就释放，不与 `regions` / `region_items`
        // 同时持有 —— 不给锁序图加新边（`regions → region_items → …` 是既有顺序）。
        let (spans, rows) = {
            let spans = self.assembly_spans.lock_or_recover().clone();
            let rows = self.region_rows.lock_or_recover().clone();
            (spans, rows)
        };
        let mut pairs: Vec<(String, String)> = Vec::new();
        let mut by_item: std::collections::HashMap<String, String> =
            std::collections::HashMap::new();
        for (clip_id, indices) in &spans {
            let Some(item) = host_item_guid(clip_id) else {
                continue;
            };
            let Some(source) = indices
                .iter()
                .filter_map(|index| rows.get(*index))
                .map(|row| row.source_id.clone())
                .find(|id| !id.is_empty())
            else {
                continue;
            };
            by_item.insert(item.to_owned(), source);
        }
        pairs.extend(
            by_item
                .iter()
                .map(|(item, source)| (item.clone(), source.clone())),
        );
        // 映射侧作为回退/补充：它同时覆盖 ARA-only 宿主（没有 item 清单、没有 spans）。
        {
            let regions = self.regions.lock_or_recover();
            let items = self.region_items_snapshot();
            for (key, item) in items.iter() {
                let Some(region) = regions.get(key) else {
                    continue;
                };
                let source = &region.audio_source_persistent_id;
                if source.is_empty() {
                    continue;
                }
                match by_item.get(item) {
                    // 【冲突以装配为准】两个来源各说一套时，装配器那份来自"同一刻的两份
                    // 输入"，映射侧那份可能还停在上一代几何上。
                    Some(known) if known != source => {
                        hifishifter_kernel::log_limiter::emit_limited_key(
                            log::Level::Warn,
                            "ara.media.identity.conflict",
                            format_args!(
                                "[ara] media identity conflict for item {item}: assembly says                                  {known}, region mapping says {source}; keeping the assembly edge"
                            ),
                        );
                    }
                    Some(_) => {}
                    None => pairs.push((item.clone(), source.clone())),
                }
            }
        }
        pairs
    }

    /// 把宿主 MIDI 工作区作为独立一层叠到时间线，并登记来源。
    ///
    /// 只增/更新 HostMidi；不 retain、不删除其它层。ARA 的音频层与本地层各自
    /// 维护自己的存活规则。
    pub(crate) fn present_host_midi_locked(&self, timeline: &mut TimelineState, namespace: &str) {
        let clips: Vec<(String, String)> = self.host_midi.with_workspace(|workspace| {
            present_host_midi(timeline, workspace, namespace);
            workspace
                .targets()
                .map(|target| {
                    (
                        format!("{namespace}{}", target.clip_id),
                        target.track_guid.clone(),
                    )
                })
                .collect()
        });
        let mut origins = self.origins.lock_or_recover();
        for (clip_id, track_guid) in clips {
            origins.mark_clip(&clip_id, crate::editor::origins::ClipOrigin::HostMidi);
            origins.mark_track(
                &format!("{namespace}host-track-{track_guid}"),
                crate::editor::origins::TrackOrigin::Host,
            );
        }
        origins.prune(timeline);
    }

    pub(crate) fn present_host_inventory(&self, timeline: &mut TimelineState, namespace: &str) {
        let prefix = |id: &str| format!("{namespace}{id}");
        // 【兜底占位不许比装配产物更差】
        //
        // 下面那条 `materialise_presented_clip` 的兜底是**按构造无源**的（它拿不到
        // region，也就拿不到 ARA 源身份）。而"装配器已经为这个 item 产出过 clip、但那条
        // clip 被工作区过滤掉了"是另一回事：那份产物**有源**，只是没进这一份时间线
        // （`workspace_timeline_locked` 按 `clip_ids` retain，而 region 还没挂上时
        // `clip_ids` 里没有它）。用无源占位盖住有源产物，就把"装配失败"翻译成了一句
        // **永远成立的**等待 —— 用户看到的就是「正在等待宿主完成音频分配」，而且重开
        // 工程才恢复。
        //
        // 【为什么用 try-lock】本函数可能被"已经持有文档时间线"的路径调用（见上面的
        // 说明），阻塞取锁会在那里当场自锁。拿不到就退回原来的兜底：那是**行为不变**
        // 的一支，而不是错误。用仓库的 `try_lock_or_recover` 而不是裸 `try_lock`：
        // 毒化过的锁也要能读到（见 `hifishifter_plugin_core::sync` 的模块文档）。
        let assembled: std::collections::HashMap<String, hifishifter_kernel::state::Clip> =
            crate::sync::try_lock_or_recover_ranked(
                &self.timeline,
                crate::sync::LockRank::Timeline,
            )
            .and_then(|slot| {
                slot.as_ref().map(|timeline| {
                    timeline
                        .clips
                        .iter()
                        .filter(|clip| clip.id.starts_with("ara-item-"))
                        .map(|clip| (clip.id.clone(), clip.clone()))
                        .collect::<std::collections::HashMap<_, _>>()
                })
            })
            .unwrap_or_default();
        // 【媒体总时长索引整段删除】它此前只为"占位 clip 的源窗口解算"服务，而那段
        // 解算已经搬进 `hifishifter_kernel::editor::assembly::clip_for_item`（装配器
        // 在装配前会按 region 侧补齐每个 item 的媒体总时长，见
        // `DocumentSession::rebuild_timeline_locked`）。这里保留 `try_lock` 的教训：
        // 本函数可能被"已经持有文档时间线"的路径调用，任何取 `timeline` 的新代码
        // 都必须用 `try_lock` 或干脆不取。
        // 委托 fade 的样式（宿主把边界包络交给 HFS 渲染时，shape/dir 由插件状态决定）。
        // 一次取出，避免在 track/item 双层循环里反复取锁。
        let delegated_fades = self
            .edits
            .lock_or_recover_ranked(crate::sync::LockRank::Edits)
            .fades
            .clone();
        // 哪些 item 的边界包络被委托给 HFS（按 item GUID 收集，判据与
        // `project_ui_fades_locked` 相同）。
        let delegated_items: std::collections::BTreeSet<String> = {
            let regions = self.regions.lock_or_recover();
            let items = self.region_items_snapshot();
            items
                .iter()
                .filter(|(key, _)| {
                    regions.get(key).is_some_and(|region| {
                        region.has_content_based_fade_at_head
                            || region.has_content_based_fade_at_tail
                    })
                })
                .map(|(_, item)| item.clone())
                .collect()
        };
        // item GUID → 该 item 在 ARA 授权那一刻的 active take GUID。
        //
        // 一个 item 只有一个 active take，多个 region 认领同一 item 时记录的都是同一个
        // GUID，所以这里按 item 取一个即可（见 `DocumentSession::authorized_takes`）。
        let authorized_takes: std::collections::HashMap<String, String> = {
            let items = self.region_items_snapshot();
            let takes = self.authorized_takes.lock_or_recover();
            items
                .iter()
                .filter_map(|(key, item)| takes.get(key).map(|take| (item.clone(), take.clone())))
                .collect()
        };
        // item GUID → 授权那一刻 active take 的源文件路径（回退身份，见
        // `DocumentSession::authorized_sources`）。只在 take GUID 对不上时使用。
        let authorized_sources: std::collections::HashMap<String, String> = {
            let items = self.region_items_snapshot();
            let sources = self.authorized_sources.lock_or_recover();
            items
                .iter()
                .filter_map(|(key, item)| {
                    sources
                        .get(key)
                        .map(|source| (item.clone(), source.clone()))
                })
                .collect()
        };
        // item GUID → 本实例**手里那份 PCM** 的身份（`Pcm` 环，见 `media_identity`）。
        //
        // 【为什么这一环是"重开工程后全部 Clip 都在等音频"的断点】上面两张表都来自
        // **宿主的一次观察**（`authorized_takes` / `authorized_sources`），而它们的唯一
        // 写者要求 `region_items` 与 `ui_tracks` 在同一刻就绪 —— 重开工程时这个条件
        // 常常不成立，于是两张表是空的，重建出来的 take 一个都不带 `source_path`。
        // 而音频其实一直在 `edit_sources` 里，并且"活着的 region 指向哪个源"是**文档级**
        // 事实（`regions` 由 `addPlaybackRegion` 写入，与宿主几何无关）。
        //
        // Snapshot regions before item mappings; release both before reading PCM.
        let pcm_by_item: std::collections::HashMap<
            String,
            crate::editor::media_identity::PcmFacts,
        > = {
            let pairs = self.item_source_pairs();
            let sources = self.edit_sources.lock_or_recover();
            pairs
                .into_iter()
                .filter_map(|(item, source)| {
                    let pcm = sources.get(&source)?;
                    Some((
                        item,
                        crate::editor::media_identity::PcmFacts {
                            source_id: source,
                            sample_rate: pcm.sample_rate,
                            channels: pcm.planes.len().max(1) as u16,
                            frames: pcm.planes.first().map(Vec::len).unwrap_or(0),
                            has_pcm: true,
                        },
                    ))
                })
                .collect()
        };
        // item GUID → 本轮的媒体事实：**本轮 PCM 优先，其次历史事实**（只增不减）。
        //
        // 【为什么两层而不是只读 `edit_sources`】宿主收回样本访问时 `edit_sources` 的
        // 条目会保留，但**新文档**里它是空的；而"我们知道这条 item 的源是哪个 ARA
        // source"是文档级的既有事实，不该跟着采样一起消失。
        let media_by_item: std::collections::HashMap<
            String,
            crate::editor::media_identity::PcmFacts,
        > = {
            let mut facts: std::collections::HashMap<
                String,
                crate::editor::media_identity::PcmFacts,
            > = self
                .media_facts
                .lock_or_recover()
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            for (item, pcm) in &pcm_by_item {
                facts.insert(item.clone(), pcm.clone());
            }
            facts
        };
        // 【T-S2-1：文档 id → 呈现 id 的唯一换算点】
        //
        // 这里的 `timeline` 是**编辑器**时间线（id 带命名空间），而 `clip_ids` 是
        // **文档**事实（id 无命名空间）。取一次快照之后立刻释放锁，后面所有比较都用它 ——
        // 混用两者正是"同一个 item 被画成两条 clip"的根因（见 `PresentedIds`）。
        let (presented, clip_ids) = {
            let ids = self.clip_ids.lock_or_recover();
            (PresentedIds::build(&prefix, &ids), ids.clone())
        };
        let tracks = self.ui_tracks_snapshot();
        if tracks.is_empty() {
            // 【为什么在这里整体返回，而不是只跳过两条 retain】`present` / `owned` 两个集合
            // 都由**这份**宿主清单派生，所以清单一空，下面两条 `retain` 的条件就都恒不成立
            // （"不在 present 里就删"遇上空集 = 什么都不删）。真正决定 ARA-only 上
            // "哪些片段可见"的是 `workspace_timeline_locked` 的 `retain`（按已分配 region
            // key 过滤），不在这里。所以这里返回是**正确的**，但它是"可见性由别处决定"
            // 这件事的**唯一**落点 —— 改动可见性语义时要先看这里。
            return;
        }
        // 【唯一投影】本函数只负责「这条 clip 是哪个 item」与淡变委托样式；
        // 几何 / 倍率 / 方向 / 循环 / 声道 / 静音 / 增益全部由 HostFacts 写。
        let host_facts = crate::host::facts::HostFacts::from_tracks(tracks.values());
        // 分割出来的右半段：宿主还没为它分配 region，所以 `authorized_takes` 里没有它。
        // 但分割**不改变音频源**，父段已被授权 —— 于是把父段的授权媒体身份借给右半段，
        // 让它立刻有波形，而不是停在"等待 REAPER 提供音频"的占位里。
        //
        // 【为什么只借**媒体身份**】源窗口 / 倍率 / 名字都是右半段自己的宿主几何
        // （由下面的清单提供）；这里只补 `source_path` 一族的字段，与 `sync_host_takes`
        // 的嫁接同一原则：同一 `audio_source`、已在授权范围内。
        let inherited_media: std::collections::HashMap<
            String,
            hifishifter_kernel::state::ClipTake,
        > = {
            let lineage = self.split_media_from.lock_or_recover();
            lineage
                .iter()
                .filter_map(|(right, left)| {
                    let parent_id = prefix(&format!("ara-item-{left}"));
                    let parent = timeline.clips.iter().find(|clip| clip.id == parent_id)?;
                    // 父段自己也可能还没拿到音频（例如它也是被隔离的倒放片段）——
                    // 那就什么都不借，右半段照常显示为"在途"。
                    parent.source_path.as_ref()?;
                    Some((right.clone(), parent.active_take().clone()))
                })
                .collect()
        };
        timeline.tracks.retain(|track| track.id != "track_main");
        // 【T-S2-2：一个宿主身份只允许一条呈现 clip —— 而且必须在**清单投影之前**归并】
        //
        // 两个 region 认领同一个 item（循环延伸的 item 会按循环节给出多条 region）、
        // 或身份升级那一轮新旧两种形态各有一条，都会让同一个宿主实体被画成多条 clip。
        // 画布按数组顺序绘制，后画的盖住先画的 —— 而"后画的"很可能正是还没有源的那条。
        //
        // 【为什么必须挪到清单投影之前】这是"循环延伸的 item 在插件里多出若干 Clip"
        // 的修法。旧顺序是**先**按 item 写几何、**再**归并重复；而归并保留哪一条的判据
        // 里"有源"优先，于是幸存者很可能正是那条从没被写过 item 几何的 region clip ——
        // 它保留的是自己那一圈的长度。循环延伸 4 圈的 item 因此在界面上被画成 1 条只有
        // 一圈长的片段（其余被归并丢弃），而"多出来的那几条"正是用户看到的东西。
        //
        // 归并先行之后，item 的 `D_POSITION` / `D_LENGTH` 才会落到**幸存的那一条**上；
        // 循环本身由 `loop_enabled` + 内核的整份媒体回绕表达。一个 item 永远只产出一条
        // clip，这是 I-2。
        //
        // 判据取**宿主实体**（`HostIdentity`），不取 id 字符串相等 —— 字符串相等正是
        // 上一代实现漏掉这条副本的原因：`ara-region-{key}` 与 `ara-item-{guid}` 是
        // 同一个 item 的两个名字，而 `region_items` 正是那条换算边。
        // 【归并/折叠整段删除】
        //
        // 这里曾有三条启发式（按 `HostIdentity` 折叠、按"同一段时间"兜底、按 id 去重），
        // 全部在替"clip 有两个生产者"这件事擦屁股：映射层按 region 造一条、清单层按
        // item 再造一条，然后靠几何/时间/前缀猜"它们其实是同一个东西"。
        //
        // 而这一层**必然**漏掉"region 与 item 几何不一致"的全部情形 —— 循环延伸的
        // item 就是其中最典型的一个：宿主按循环节给出 N 条 region，每条都不与整段 item
        // 全等，于是它们既拿不到 item 身份、也不会被归并。用户看到的就是"延伸出一个
        // 循环，界面上多出 N 条片段，而且一条都拖不动"。
        //
        // 现在 clip 只有一个来源（`hifishifter_kernel::editor::assembly`），一个 item
        // 只可能产出一条 id 为 `ara-item-{guid}` 的 clip —— 没有第二条可归并。
        // 下面的 `[ara] clip identity` 断言因此是**真正的不变量检查**，
        // 而不是归并逻辑的副产品。
        let collapsed = 0_usize;
        // 【I-1 的运行时断言】一个宿主实体只允许一条 clip —— 而"clip 的 id 唯一"
        // 是它的必要条件。这条读数此前**完全不存在**：重复 id 会让六张按 id 索引的
        // 表同时换键（参数、几何台账、淡变、颜色、选中、剪贴板），而它的表现只是
        // "某条片段的线跑到别处去了"。逐轮比对是 O(n log n)，比任何一次误判都便宜。
        {
            let mut ids = timeline
                .clips
                .iter()
                .map(|clip| clip.id.as_str())
                .collect::<Vec<_>>();
            let total = ids.len();
            ids.sort_unstable();
            ids.dedup();
            if ids.len() != total {
                let mut duplicated = 0_usize;
                hifishifter_kernel::log_limiter::emit_limited_key(
                    log::Level::Warn,
                    "ara.clip-identity",
                    format_args!(
                        "[ara] clip identity: clips={total} unique-ids={} duplicated={} \
                         (I-1 violated; ids must be unique for the whole lifetime)",
                        ids.len(),
                        total - ids.len()
                    ),
                );
                let _ = &mut duplicated;
            }
        }
        self.presentation_dupes.store(collapsed, Ordering::Release);
        if collapsed > 0 {
            // 【为什么这条是 Warn】它意味着"宿主里的一个实体被我们画成了多条 clip" ——
            // 归并是对的，但产生重复本身就是缺陷的信号（循环延伸 / 多实例认领 /
            // 身份升级窗口）。限流只压重复，不压信号。
            hifishifter_kernel::log_limiter::emit_limited_key(
                log::Level::Warn,
                "ara.item-map.merged",
                format_args!(
                    "[ara] merged {collapsed} duplicate clip(s) into their host item: one item must \
                     present exactly one clip; the one carrying media was kept"
                ),
            );
        }

        // 这一轮学到的媒体事实（循环结束后一次性写回，避免在遍历中反复取锁）。
        let mut learned: Vec<(String, crate::editor::media_identity::PcmFacts)> = Vec::new();
        let mut present = std::collections::BTreeSet::new();
        let mut owned = std::collections::BTreeSet::new();
        // 由宿主 folder 得到父级的轨道；它们才是私有分组必须让路的那些（见
        // `host_folder_children`）。
        let mut folder_children = std::collections::BTreeSet::new();
        // 【T12：宿主轨的 id 只是**线索**，不是权威】
        //
        // `ui_tracks[guid].id` 是上一轮"重贴标签"的结果，而重贴标签依赖
        // `clip_ids[key]` 与已发布时间线里的 clip id **同形**。只要有一轮对不上
        // （`sync_session_derived_tables` 曾把它打回 `ara-region-` 形态），这里就会拿到
        // 一个**过期**的轨道 id：它在 `timeline.tracks` 里找不到 ⇒ 旧实现新建一条轨，
        // 并把这条宿主轨上的**所有 clip 无条件搬过去** ⇒ 用户看到"原轨空了、新轨全有"。
        //
        // 正确的顺序是**先解析、后使用**：这条宿主轨上的 item 若已被某条活 region 认领，
        // 那么真正的轨道身份来自那条 clip（模型侧），而不是宿主轨上残留的字符串。
        // 【为什么写成嵌套 `fn` 而不是闭包】闭包会不可变借用 `timeline`，而下面同一个
        // 循环要可变借用它（推轨、推 clip）。嵌套函数不捕获环境，借用冲突自然消失。
        fn resolve_model_track(
            timeline: &hifishifter_kernel::state::TimelineState,
            items: &std::collections::HashMap<u64, String>,
            presented: &PresentedIds,
            host: &crate::host::UiTrack,
        ) -> Option<String> {
            for item in &host.items {
                if item.is_midi() {
                    continue;
                }
                // 【第一条线索：region → item 的映射边】音频 item 一定有活 region，
                // 这条边也就是它唯一的模型身份来源。
                let clip_id = items
                    .iter()
                    .find(|(_, guid)| **guid == item.geometry.item_id)
                    .and_then(|(key, _)| presented.get(*key).map(str::to_owned))
                    // 【第二条线索：item GUID 本身】MIDI item **没有 ARA region**，
                    // 于是上面那条边永远不存在。而 clip 的 id 恒为 ara-item-{guid}
                    // （见装配器），按后缀就能认出"这条 clip 就是那个 item"。少了这条，
                    // 每个 MIDI item 的宿主轨都会解析失败 ⇒ 新建一条同 id 的轨，
                    // 装配补出来的占位轨则留在原地变成一条空轨。
                    .or_else(|| {
                        let wanted = item.geometry.item_id.as_str();
                        timeline
                            .clips
                            .iter()
                            .find(|clip| host_item_guid(&clip.id) == Some(wanted))
                            .map(|clip| clip.id.clone())
                    });
                let Some(clip_id) = clip_id else {
                    continue;
                };
                if let Some(clip) = timeline.clips.iter().find(|clip| clip.id == clip_id) {
                    return Some(clip.track_id.clone());
                }
            }
            None
        }
        // 【解析结果每轮只算一次】下面两遍扫描都要用同一份：第一遍让"自己的 id 正好是
        // 那条模型轨"的宿主轨先占位，第二遍才给其余轨道挑落点。两次现算会读到两份
        // 不同的 `region_items` 快照，于是"占位"与"落地"可能指向不同答案。
        let resolved_by_host: std::collections::HashMap<String, Option<String>> = {
            let items = self.region_items_snapshot();
            tracks
                .values()
                .map(|host| {
                    (
                        host.guid.clone(),
                        resolve_model_track(timeline, &items, &presented, host),
                    )
                })
                .collect()
        };
        // 【一轮里一条模型轨只能归一条宿主轨】—— 用户报的"两条轨折成一条、三条 clip
        // 全在它上面"就是这条不变量被打破的样子：宿主把 item 拖到另一条轨之后，ARA 侧
        // 的 region 仍报旧序列，于是**目标轨**的 item 解析出**源轨**的模型 id，两条
        // 宿主轨写进同一行（后写的那条把名字、order 一起覆盖了 —— 用户看到的是
        // "轨道 2 的名字 + 3 条 clip"）。
        //
        // 抢占的优先级：自己的 id 就是命中的那条模型轨 ⇒ 无条件归它。这条必须优先于
        // 遍历顺序 —— `ui_tracks` 是按 GUID 排的 `BTreeMap`，让顺序决定谁保住参数根
        // 等于掷骰子，而参数根正挂在这个 id 上。
        let mut claims: std::collections::HashMap<String, String> =
            std::collections::HashMap::new();
        for host in tracks.values() {
            let own = prefix(&host.id);
            if resolved_by_host
                .get(&host.guid)
                .and_then(|id| id.as_deref())
                == Some(own.as_str())
            {
                claims.entry(own).or_insert_with(|| host.guid.clone());
            }
        }
        for host in tracks.values() {
            let own = prefix(&host.id);
            let own_is_live = timeline.tracks.iter().any(|track| track.id == own);
            let resolved = resolved_by_host.get(&host.guid).cloned().flatten();
            let mut track_id = match resolved {
                // 自己的身份与 clip 指向同一条轨：没有歧义。
                Some(id) if id == own => id,
                // 自己的 id 是个**陈旧字符串**（上一轮没学会身份、`timeline` 里并没有
                // 这条轨）：听 clip 的 —— T12 的"先解析、后使用"正是为这一种。
                Some(id) if !own_is_live => id,
                // 自己的轨还活着，而 clip 指向**另一条**活轨 ⇒ 宿主刚把 item 拖过来、
                // ARA 侧还没跟上：宿主清单赢。否则用户拖过去的 item 会留在原轨上。
                Some(_) => own,
                None => own,
            };
            if let Some(owner) = claims.get(&track_id) {
                // 【例外：同一个 folder 里的兄弟轨】REAPER 把 ARA 挂在 folder 母轨上时，
                // 整组子轨由**同一个**实例处理，它们共用一个参数根是清单的真实形状，
                // 不是身份没跟上。只有"根级的两条轨抢一个模型轨"才一定是过渡态。
                let sibling = host.parent_guid.is_some()
                    && tracks
                        .get(owner)
                        .is_some_and(|other| other.parent_guid == host.parent_guid);
                if owner != &host.guid && !sibling {
                    // 这条模型轨已经属于别人 ⇒ 退回自己的宿主身份。宁可多一行**空**轨，
                    // 也不能把两条宿主轨并成一条：并了之后名字、参数根、选中项全跟着错，
                    // 而且用户没有任何线索能把它拆回去（只有重新加载才恢复）。
                    let claimed = track_id.clone();
                    track_id = prefix(&format!("host-track-{}", host.guid));
                    hifishifter_kernel::log_limiter::emit_limited_key(
                        log::Level::Warn,
                        "ara.inventory.track-claim-conflict",
                        format_args!(
                            "[ara] host track {guid} wanted model track {claimed}; it already \
                             belongs to another host track this round — keeping them separate as \
                             {track_id}",
                            guid = host.guid
                        ),
                    );
                }
            }
            claims.insert(track_id.clone(), host.guid.clone());
            owned.insert(track_id.clone());
            // 宿主 folder 父子 → 时间线参数根。
            //
            // 【为什么是参数根，而不是音频路由】REAPER 的 folder 会改变混音/路由语义，
            // 而 HFS 的父子只决定参数根（合成开关、分析算法、参数曲线归属）。这里只设
            // `parent_id`，不推断也不改动任何路由 —— 与既有私有分组同一条边界。
            //
            // 父轨必须真实存在于本次清单里才挂；否则保持根级，不凭空造一条不存在的轨。
            let parent_id = host.parent_guid.as_deref().and_then(|guid| {
                tracks
                    .get(guid)
                    .map(|parent| prefix(&parent.id))
                    .filter(|id| *id != track_id)
            });
            if parent_id.is_some() {
                folder_children.insert(track_id.clone());
            }
            if let Some(track) = timeline.tracks.iter_mut().find(|t| t.id == track_id) {
                track.name = host.name.clone();
                track.order = host.order;
                track.parent_id = parent_id;
            } else {
                // 【为什么不用 unwrap】`host.name` 是宿主给的字符串，理论上总能量进
                // 一个字符串字段；但这里跑在**宿主 UI 线程**的清单刷新路径上，一次
                // panic 会带走整个 DAW 会话。JSON 反序列化失败时降级为"跳过这条轨道"，
                // 其余轨道照常呈现。
                match serde_json::from_value::<hifishifter_kernel::state::Track>(
                    serde_json::json!({"id":track_id,"name":host.name,"order":host.order,"compose_enabled":true}),
                ) {
                    Ok(mut track) => {
                        track.parent_id = parent_id;
                        timeline.tracks.push(track);
                    }
                    Err(error) => {
                        // 【逐轨道的失败必须限流】一张解析不了的轨道会让整轮清单刷新
                        // 反复报同一条；限流之后"有几条轨道被跳过"仍然可见。
                        hifishifter_kernel::log_limiter::emit_limited_key(
                            log::Level::Warn,
                            "ara.host-track-skipped",
                            format_args!("[ara] skipping host track {track_id}: {error}"),
                        );
                        continue;
                    }
                }
            }
            for item in &host.items {
                // MIDI item 由宿主 MIDI 层呈现；它没有 ARA region，不能进入音频占位。
                if item.is_midi() {
                    continue;
                }
                let g = &item.geometry;
                // 【T3：同一个宿主 item 在一轮载荷里最多对应**一条** clip】
                //
                // clip 的身份会从 `ara-region-{key}` 升级成 `ara-item-{guid}`
                // （见 `remap_and_log`），而升级需要清单先枚举到它 —— 于是升级未完成
                // 的那一轮里，按 GUID 找不到已有 clip，旧实现就会**再造一条无源占位**：
                // 同一个 item 同时有"真 clip"与"占位 clip"。先按 region 边解析，
                // 解析得到就复用那条 clip 的身份，不再凭空造一条。
                //
                // 【第二条线索：同一段时间】升级窗口里 `region_items` 还没有这条边，
                // 于是按边找不到。此时**已经画在同一段时间上的那条未升级 clip** 多半
                // 就是它的另一个名字 —— 复用它的 id，而不是再叠一条占位上去。这正是
                // 用户看到的"编辑前的旧 Clip 与编辑后的新 Clip 同时保留"的直接来源。
                // 只认未升级的（`ara-region-`）形态：已升级的由上面的边解析负责，
                // 拿它兜底会让两个不同 item 抢同一条 clip。
                // 【身份只有一个算式】clip 由装配器产出，id 恒为 `ara-item-{guid}`
                // （呈现时加命名空间前缀）。此前这里有一条"按同一段时间兜底"的第二
                // 线索，理由是"身份升级窗口里按边找不到" —— 那正是两个生产者的症状。
                // 现在没有升级这回事：id 从第一次装配起就是这个形状，运行期不再改写。
                let id = prefix(&format!("ara-item-{}", g.item_id));
                present.insert(id.clone());
                if !timeline.clips.iter().any(|clip| clip.id == id) {
                    // 【兜底：装配器还没为这个 item 产出 clip】
                    //
                    // 生产路径上这不会发生 —— `rebuild_timeline_locked` 在每次清单刷新
                    // 之后都会跑一次，clip 由它产出。它存在是为了两类调用方：
                    // ① 手工搭出时间线的单元测试；② 剪贴板校验用的一次性呈现。
                    //
                    // **构造器是同一个**（`assembly::clip_for_item`），所以两条路径不会
                    // 分叉。此前这里是独立的一份 `serde_json::json!` 字面量，与映射层
                    // 那一份各自维护 —— 两份默认值迟早不同，而表现是"同一个 item 在两个
                    // 前端里字段不一样"。
                    // 【先问装配器】它已经为这个 item 产出过 clip ⇒ 直接复用那一条（带源），
                    // 而不是造一条按构造无源的占位。
                    let from_assembly = assembled
                        .get(&format!("ara-item-{}", g.item_id))
                        .map(|clip| present_document_clip(clip.clone(), &id, &prefix));
                    match from_assembly
                        .or_else(|| materialise_presented_clip(item, &id, &track_id, &prefix))
                    {
                        Some(clip) => timeline.clips.push(clip),
                        None => {
                            // 【逐 item 的失败必须限流】见上面同类的说明。
                            hifishifter_kernel::log_limiter::emit_limited_key(
                                log::Level::Warn,
                                "ara.host-item-skipped",
                                format_args!("[ara] skipping host item {id}: cannot build a clip"),
                            );
                            present.remove(&id);
                            continue;
                        }
                    }
                }
                let Some(clip) = timeline.clips.iter_mut().find(|clip| clip.id == id) else {
                    // 上面的 `continue` 已经移除了 `present`；这里只是防御性兜底。
                    present.remove(&id);
                    continue;
                };
                // 【占位 → 有源：只补媒体身份】装配器可能**晚于**清单一步才产出这条
                // clip（粘贴/分割后的常态顺序）。此时画布上已经有一条无源占位，而
                // `assembled` 里有同一 id 的有源产物 —— 借它的媒体身份，几何仍由下面
                // 的清单投影决定。没有这一步，占位就永远停在"正在等待宿主完成音频分配"。
                if adopt_assembled_media(
                    clip,
                    assembled.get(&format!("ara-item-{}", g.item_id)),
                    &prefix,
                ) {
                    // 【逐 item 的细节只留 trace】这是"占位 → 有源"的一次补全，
                    // 每一轮清单刷新都会为每个 item 各来一次。
                    log::trace!(
                        "[ara] adopted assembled media for item {} source={}",
                        g.item_id,
                        clip.source_path.as_deref().unwrap_or("-")
                    );
                }
                sync_host_takes(
                    clip,
                    item,
                    &prefix,
                    HostTakeMedia {
                        authorized_take: authorized_takes.get(&g.item_id).map(String::as_str),
                        authorized_source: authorized_sources.get(&g.item_id).map(String::as_str),
                        inherited_media: inherited_media.get(&g.item_id),
                        pcm_media: media_by_item.get(&g.item_id),
                    },
                    host.has_instrument,
                );
                // 【只增不减】把这一轮学到的身份记进事实表（没有 PCM 时 has_pcm=false）。
                if let Some(id) = clip.source_path.clone() {
                    learned.push((
                        g.item_id.clone(),
                        crate::editor::media_identity::PcmFacts {
                            source_id: id,
                            sample_rate: 0,
                            channels: 0,
                            frames: 0,
                            has_pcm: pcm_by_item.contains_key(&g.item_id),
                        },
                    ));
                }
                clip.track_id = track_id.clone();
                // 【为什么空名不覆盖】宿主 take 名可能为空（`GetTakeName` 返回空串）。
                // 用空串盖掉 ARA 映射带来的名字（region / source 名）会让片段在画布与
                // 浮标上都无字可显示 —— 名字是用户识别片段的主要线索。
                if !item.name.trim().is_empty() {
                    clip.name = item.name.clone();
                }
                clip.fade_in_sec = g.fade_in_sec;
                clip.fade_out_sec = g.fade_out_sec;
                clip.auto_fade_in_sec = g.auto_fade_in_sec;
                clip.auto_fade_out_sec = g.auto_fade_out_sec;
                clip.fade_in_shape = g.fade_in_shape;
                clip.fade_out_shape = g.fade_out_shape;
                // 【为什么按轴分流】"曲率"落在哪个宿主字段取决于宿主版本（≤7.80
                // `D_FADE*DIR`，≥7.81 `D_FADE*DIR_NEW`）。这里**必须**与
                // `project_ui_fades_locked` 同口径 —— 本函数在它**之后**跑（见
                // `ensure_loaded`：先 snapshot 再 inventory），无条件取旧轴会把刚投影好
                // 的新轴曲率覆盖成一个被重映射过的旧值（实测 7.81 上新轴 0.5 读回旧轴
                // 是 0）。表现就是"拖了曲率，滑杆/曲线又跳回另一个值"。
                let (in_dir, out_dir) = match g.fade_axes_v2 {
                    Some(true) => (g.fade_in_dir_new, g.fade_out_dir_new),
                    _ => (g.fade_in_dir, g.fade_out_dir),
                };
                clip.fade_in_dir = in_dir;
                clip.fade_out_dir = out_dir;
                // 委托 fade 的 item：宿主把边界包络交给 HFS 渲染，shape/dir 由插件状态
                // 决定 —— 与 `project_ui_fades_locked` 的同一分支、同一判据。
                if delegated_items.contains(&g.item_id) {
                    let style = delegated_fades.get(&g.item_id).cloned().unwrap_or_default();
                    clip.fade_in_shape = style.in_shape;
                    clip.fade_out_shape = style.out_shape;
                    clip.fade_in_dir = style.in_dir;
                    clip.fade_out_dir = style.out_dir;
                }
                // 【唯一投影】位置 / 长度 / 倍率 / 方向 / 循环 / 声道 / 静音 / 增益。
                //
                // 【为什么必须在这里写倍率】这条 clip 的 `playback_rate` 是原线布局键的成员：
                // 漏写它，「拉伸一个 item」在插件内部就不存在（布局键不变 ⇒ 原线不重组装
                // ⇒ 渲染 F0 映射停在旧倍率）。
                host_facts.project(clip, &g.item_id, crate::host::facts::ProjectScope::Editor);
                timeline.project_sec = timeline.project_sec.max(g.start_sec + g.duration_sec);
            }
        }
        // 【`[ara] item map` 已搬去 `DocumentSession::rebuild_timeline_locked`】
        //
        // 它此前在这里，从 `region_items` 反算 `max_regions_per_item`。而那张表的
        // 写入方当时自己去重（一个 item 只留一条 region），于是这个字段**结构上恒为
        // 1** —— 那行读数回答不了它被加进来要回答的问题。现在它从装配器的 `spans`
        // 算，并且带 `attached` / `loops` / `unbound` 明细。
        //
        // 【为什么必须只有一处】两处都用同一个限流键 `ara.item-map`，两种格式会互相
        // 压制 —— 真机日志里只剩先到的那一条。
        if !learned.is_empty() {
            let mut facts = self.media_facts.lock_or_recover();
            for (item, fact) in learned {
                // 【只增不减】永不用"这一轮没有 PCM"覆盖已有的真 PCM 事实。
                match facts.get(&item) {
                    Some(known) if known.has_pcm && !fact.has_pcm => {}
                    _ => {
                        facts.insert(item, fact);
                    }
                }
            }
        }
        // 【T8：clip 的去留按**实体**判定，不按 id 的字符串前缀】
        //
        // 旧实现有两条按前缀的 retain：`ara-item-*` 必须在本轮 `present` 里，
        // `ara-clip-*` 不得挂在 `owned` 轨上。而同一个 clip 的身份会从
        // `ara-region-{key}` 升级成 `ara-item-{guid}` —— 升级瞬间就换了一套过滤
        // 规则。于是"升级完成、清单尚未枚举到新 GUID"的那一轮，clip 被第一条删掉；
        // 尚未升级的反而两条都不匹配而存活。这正是用户报的"原轨 Clip 全消失、
        // 新轨 Clip 健康"。
        //
        // 【R4：存活判据必须是"当前证据"】一条 clip 要么由**活着的 region** 支撑
        // （ARA-only），要么由**当前清单里的 item** 支撑（原生）。旧实现只看 region：
        // 宿主删掉 item 之后，只要 region 还没被 `destroyPlaybackRegion` 回收，这条
        // clip 就永远留在画布上 —— 用户看到的正是"宿主里没有、插件里还在"的幽灵。
        // 现在带宿主身份的 clip 以 `present` 为唯一判据，并给两轮宽限期吸收
        // "清单滞后于删除"的正常窗口（撤销删除后它还会原样回来）。
        {
            let complete = self.inventory_is_complete();
            // 【存活判据收敛成一条】clip 的唯一来源是宿主 item，而 `present` 正是
            // "这一轮清单里有哪些 item"。此前这里还有五条兜底（region 还活着 /
            // 认领不到 GUID 的 ARA clip / 旧前缀残留 / 命名空间前缀……），它们全都在替
            // "clip 有两个生产者"擦屁股 —— 结果是一条已经没有任何 item 支撑的
            // region 形态 clip 可以永久留在画布上（用户报的"宿主里没有、插件里还在"）。
            //
            // 本函数只在**清单非空**时才走到这里（见开头的早退）：ARA-only 宿主的
            // 可见性由 `workspace_timeline_locked` 决定，不经过这一段。
            let origins_snapshot = self.origins.lock_or_recover().clone();
            timeline.clips.retain(|clip| {
                if present.contains(&clip.id) {
                    self.orphan_within_grace(&clip.id, true, complete);
                    return true;
                }
                // 本 presenter 只拥有 ARA 音频层：HostMidi / LocalAudio / LocalMidi
                // 由各自的 presenter 维护，绝不能因为"不在宿主音频清单里"被删掉。
                if origins_snapshot
                    .clip(&clip.id)
                    .is_some_and(|origin| origin != crate::editor::origins::ClipOrigin::HostAudio)
                {
                    return true;
                }
                // 【只有**带宿主 item 身份**的 clip 才享受宽限】它可能是"清单还没
                // 枚举到"（宿主刚分割、枚举被节流），留一轮能避免闪烁。
                // 【还必须带**本次呈现**的命名空间】一个无前缀的 `ara-item-{guid}` 在
                // 带命名空间的呈现里是**别的**会话留下的 id，不是"清单还没枚举到"——
                // 它一旦被造出来就再也不会消失（用户报的"永生副本"）。
                let ours = namespace.is_empty() || clip.id.starts_with(namespace);
                ours && host_item_guid(&clip.id).is_some()
                    && self.orphan_within_grace(&clip.id, false, complete)
            });
        }
        // 分割谱系回收：两段都不在宿主清单里时删掉这条边，免得它随分割次数无限增长
        // （与 `ParameterAtlas::split_parents` 的 retain 同一手法）。
        {
            let mut lineage = self.split_media_from.lock_or_recover();
            lineage.retain(|right, left| {
                present.contains(&prefix(&format!("ara-item-{right}")))
                    && present.contains(&prefix(&format!("ara-item-{left}")))
            });
        }
        // 与渲染路径共用同一份派生（`derive_split_media`）：宿主清单里没有、但作为 ARA
        // clip 存在的右半段也能借到父段媒体。已有源的片段会被跳过，所以与上面
        // `sync_host_takes` 的 `inherited_media` 嫁接不冲突（同值，幂等）。
        {
            let lineage = self.split_media_from.lock_or_recover().clone();
            derive_split_media(&mut *timeline, &lineage, &prefix);
        }
        /*
         * 【一个宿主轨只对应一条 HFS 轨】
         *
         * 旧条件 `!known.any(...) || owned.contains(...)` 会把"**既不是**宿主轨、
         * 又没有任何 clip"的轨道留下 —— 而 `ara-sequence-*`（region 侧的轨道身份）
         * 恰好就是这个形状：宿主清单给出的是 `host-track-{guid}`，region 侧给的是
         * `ara-sequence-{key}`，两者是同一个宿主实体的两个名字。
         *
         * 现场（2026-12-01 01:40）因此多出一条空轨：
         * `[ara] presenting 2 track(s), 1 of them without any clip:
         * ["hfs-ui-43632-1-ara-sequence-317438816"]`，随后 `selected_track_id` 取
         * `tracks.first()` 正好选中它 —— 前端的参数/波形请求全部打向一条没有 PCM 的
         * 空轨，`missing host PCM` 被进一步放大。
         *
         * 判据只有两条：
         * 1. 宿主清单里有的轨（哪怕是空 folder 父轨）一律保留；
         * 2. 其余轨只有"确实有 clip"才保留；`ara-sequence-*` 且无 clip = 别名，删掉。
         *    私有分组根不叫这个名字，因此不受影响。
         */
        let tracks_with_clips: std::collections::BTreeSet<String> = timeline
            .clips
            .iter()
            .map(|clip| clip.track_id.clone())
            .collect();
        // 【本轮清单的身份集合（含空轨）】`owned` 只有"这一轮真的有 item"的轨，
        // 而空 folder 父轨也在清单里 —— 判"还报不报"必须用这一份。
        let current: std::collections::BTreeSet<String> =
            tracks.values().map(|host| prefix(&host.id)).collect();
        {
            let known = self.ui_known_tracks.lock_or_recover();
            let mut dropped_aliases: Vec<String> = Vec::new();
            timeline.tracks.retain(|track| {
                // 【上一轮报过 ⇒ 只按"这一轮还报不报"判】`known` 在这里读到的仍是
                // **上一轮**的清单（下面才推进），所以这条分支就是"它刚离开清单"
                // 那一刻。旧实现无条件 `return true`，于是"离开清单的轨道"永远
                // 留一条空行，而 `known` 又已经推进 —— 它再也不会被剔掉。
                // 有 clip 的轨道仍然留住：剔除一条还挂着片段的轨只会让片段失去宿主。
                if known.iter().any(|id| prefix(id) == track.id) {
                    return current.contains(&track.id) || tracks_with_clips.contains(&track.id);
                }
                if owned.contains(&track.id) || tracks_with_clips.contains(&track.id) {
                    return true;
                }
                if track.id.contains("-ara-sequence-") || track.id.starts_with("ara-sequence-") {
                    dropped_aliases.push(track.id.clone());
                    return false;
                }
                true
            });
            if !dropped_aliases.is_empty() {
                // 【为什么不再过限流器】限流器只放行 Warn / Error：一条挂在它下面的
                // `Info` 在默认级别下**永远不会打印**，而这条消息正是"轨道为什么少了
                // 一条"的唯一解释 —— 诊断写着、现场却查不到，是比不写更坏的一种。
                //
                // 这里也不需要限流：`!is_empty()` 本身就是自然闸门，而别名轨一旦被剔除
                // 就不会在同一份时间线里重新长出来（见下面 `known` 的推进），因此它只在
                // 真正发生剔除的那一轮出现。
                log::info!(
                    "[ara] dropped {} empty region-sequence alias track(s) (one host track \
                     must yield exactly one workspace track): {:?}",
                    dropped_aliases.len(),
                    dropped_aliases
                );
            }
        }
        // 【为什么在这里把 `known` 推进到本轮清单，而不是只做并集】`known` 的语义是
        // "宿主清单里的轨道"，用来剔除**宿主已不再报告**的轨道。只做并集的话，一条曾经
        // 进过清单、后来离开 folder 的轨道会被永久记住，于是每一轮都被从时间线上剔掉 ——
        // 哪怕它仍有 ARA clip、本该作为普通 ARA 轨道显示。推进到本轮之后，剔除只发生在
        // "上次呈现有、这次没有"的那一次；此后它按普通 ARA 轨道对待。
        *self.ui_known_tracks.lock_or_recover() =
            tracks.values().map(|host| host.id.clone()).collect();
        // 记下"父级由宿主 folder 决定"的轨道，供私有分组呈现时让路
        // （见 `host_folder_children`）。
        *self.host_folder_children.lock_or_recover() = folder_children;
        // 【T9：让"多出一条轨"成为可归因事实】此前这里完全沉默 —— 删轨在渲染路径有
        // 日志，而清单侧的重复/过渡态没有任何痕迹，于是用户报的"分割后多出一条轨"
        // 只能靠肉眼复现。判据刻意取"多于一条轨且其中至少一条本轮没有任何 clip"：
        // 正常的单轨工程、以及真实的多轨工程都不会命中。
        if timeline.tracks.len() > 1 {
            let orphans: Vec<&str> = timeline
                .tracks
                .iter()
                .filter(|track| !timeline.clips.iter().any(|clip| clip.track_id == track.id))
                .map(|track| track.id.as_str())
                .collect();
            if !orphans.is_empty() {
                hifishifter_kernel::log_limiter::emit_limited_key(
                    log::Level::Warn,
                    "ara.inventory.orphan-track",
                    format_args!(
                        "[ara] presenting {} track(s), {} of them without any clip: {:?} \
                         (a split is likely publishing two identities for one host sequence)",
                        timeline.tracks.len(),
                        orphans.len(),
                        orphans
                    ),
                );
            }
        }
        timeline.tracks.sort_by_key(|track| track.order);
        /*
         * 【默认选中轨必须有 clip】空轨（别名、folder 父轨）不得成为当前轨：前端按
         * `selected_track_id` 取参数帧与波形，选中一条没有内容的轨等于让整块面板
         * 报"读不到数据"。保留用户已经选中的轨（只要它有 clip），否则退到第一条
         * 有 clip 的轨，再否则才退到第一条。
         */
        let selected_has_clips = timeline
            .selected_track_id
            .as_ref()
            .is_some_and(|id| tracks_with_clips.contains(id));
        if !selected_has_clips {
            timeline.selected_track_id = timeline
                .tracks
                .iter()
                .find(|track| tracks_with_clips.contains(&track.id))
                .or_else(|| timeline.tracks.first())
                .map(|track| track.id.clone());
        }
        // 【为什么导入的转正要挂在这一步之后】清单刚把 item 变成一条可见的占位 clip，
        // 这是"用户现在能看见它了"的第一个时刻。待定导入如果只在 ARA 发布时对账，
        // 那么"宿主建了 item、但还没建 region"这一段就永远没有转正的观测点。
        //
        // 【快照值，不是 guard】对账要问"这条 item 在不在清单里"，而答案正是上面这份
        // `tracks`。现在 `tracks` 是 Arc 快照、`region_items` 也走 snapshot，
        // 对账再读两张表时不会（也不可能）重入同一把锁。
        let claims = ImportClaims {
            present_items: tracks
                .values()
                .flat_map(|track| track.items.iter().map(|item| item.geometry.item_id.clone()))
                .collect(),
            clip_ids,
            region_items: (*self.region_items_snapshot()).clone(),
        };
        {
            let mut origins = self.origins.lock_or_recover();
            for id in &present {
                origins.mark_clip(id, crate::editor::origins::ClipOrigin::HostAudio);
            }
            for id in &owned {
                origins.mark_track(id, crate::editor::origins::TrackOrigin::Host);
            }
            origins.prune(timeline);
        }
        self.publish_pending_imports(&claims);
    }
    /// 组件保存/恢复仅操作其实际assigned clips的item GUID，防止另一个轨道的形状串入。
    pub(crate) fn fade_items_locked(
        &self,
        clips: &std::collections::BTreeSet<String>,
    ) -> std::collections::BTreeSet<String> {
        // 【先快照、再放锁】`host_geometries_locked` 可能触发一次几何求解，而那条
        // 路径要取 `transaction`。持着 `clip_ids` 去取 `transaction`，与
        // "`transaction` → `clip_ids`"（装配与工作区投影都走这条）构成 ABBA ——
        // 实测两个 `bound_tests` 用例因此永久挂起。快照之后立刻释放，方向就只剩一条。
        let identities = self.clip_ids.lock_or_recover().clone();
        self.renderer_owners()
            .iter()
            .flat_map(|owner| owner.host_geometries_locked(self))
            .filter_map(|bound| {
                identities
                    .get(&bound.region_key)
                    .filter(|id| clips.contains(*id))
                    .map(|_| bound.geometry.item_id)
            })
            .collect()
    }
    /// 创建item返回的GUID只用于等待它自己的真实ARA区域，不用文件名/位置匹配新clip。
    pub(crate) fn clip_for_host_item(&self, item: &str) -> Option<String> {
        let _transaction = self
            .transaction
            .lock_or_recover_named(DOCUMENT_TRANSACTION, crate::sync::LockRank::Transaction);
        if !self.is_alive() {
            return None;
        }
        // 同上：快照后放锁，避免 "`clip_ids` → `transaction`" 的反向边。
        let identities = self.clip_ids.lock_or_recover().clone();
        for owner in self.renderer_owners() {
            for bound in owner.host_geometries_locked(self) {
                if bound.geometry.item_id == item {
                    return identities.get(&bound.region_key).cloned();
                }
            }
        }
        None
    }
    /// 静音分割也等待真实GUI清单中的item；没有播放区域不等同片段不存在。
    pub(crate) fn gui_clip_for_host_item(&self, item: &str) -> Option<String> {
        if let Some(id) = self.clip_for_host_item(item) {
            return Some(id);
        }
        self.ui_tracks_snapshot()
            .values()
            .any(|track| {
                track
                    .items
                    .iter()
                    .any(|entry| entry.geometry.item_id == item)
            })
            .then(|| format!("ara-item-{item}"))
    }
    /// UI专用原始曲率不写进kernel状态或参数权威；普通fade最终声音仍由宿主负责。
    pub(crate) fn decorate_host_fades_locked(
        &self,
        payload: &mut serde_json::Value,
        namespace: &str,
        fades: &std::collections::BTreeMap<String, crate::fade::FadeStyle>,
    ) {
        let identities = self.clip_ids.lock_or_recover().clone();
        let Some(clips) = payload["clips"].as_array_mut() else {
            return;
        };
        for track in self.ui_tracks_snapshot().values() {
            for item in &track.items {
                if let Some(clip) = clips.iter_mut().find(|clip| {
                    clip["id"] == format!("{namespace}ara-item-{}", item.geometry.item_id)
                }) {
                    decorate_item_gain(clip, &item.geometry);
                    let g = &item.geometry;
                    clip["host_fades"] = serde_json::json!({"curve_mode":match g.fade_axes_v2 {Some(true)=>"continuous",Some(false)=>"legacy",None=>"unknown"},
                    "in_curvature":g.fade_in_dir_new,"out_curvature":g.fade_out_dir_new,"in_s":g.fade_in_dir2_new,"out_s":g.fade_out_dir2_new});
                }
            }
        }
        for owner in self.renderer_owners() {
            for bound in owner.host_geometries_locked(self) {
                let Some(id) = identities.get(&bound.region_key) else {
                    continue;
                };
                let ui_id = format!("{namespace}{id}");
                let Some(clip) = clips.iter_mut().find(|clip| clip["id"] == ui_id) else {
                    continue;
                };
                let g = bound.geometry;
                decorate_item_gain(clip, &g);
                clip["snap_offset_sec"] = serde_json::json!(g.snap_offset_sec);
                let delegated = self
                    .regions
                    .lock_or_recover()
                    .get(&bound.region_key)
                    .is_some_and(|region| {
                        region.has_content_based_fade_at_head
                            || region.has_content_based_fade_at_tail
                    });
                if delegated {
                    let style = fades.get(&g.item_id).cloned().unwrap_or_default();
                    clip["fade_in_shape"] = serde_json::json!(style.in_shape);
                    clip["fade_out_shape"] = serde_json::json!(style.out_shape);
                    clip["fade_in_dir"] = serde_json::json!(style.in_dir);
                    clip["fade_out_dir"] = serde_json::json!(style.out_dir);
                    // 委托端由 HFS 自己的曲线渲染，宿主 S 轴不参与 —— 显式归 0，
                    // 让"未变的 S"在写回去重里是一个稳定值而不是缺失字段。
                    clip["fade_in_s"] = serde_json::json!(0.0);
                    clip["fade_out_s"] = serde_json::json!(0.0);
                    clip["host_fades"] = serde_json::json!({"curve_mode":"hifishifter","in_curvature":style.in_dir,"out_curvature":style.out_dir,"in_s":0.,"out_s":0.});
                    continue;
                }
                // S 也作为**顶层字段**回流：完成门的收据按顶层字段比对，只有
                // `host_fades` 里的嵌套 S 是不够的（那会让门永远判"宿主没跟上"）。
                clip["fade_in_s"] = serde_json::json!(g.fade_in_dir2_new);
                clip["fade_out_s"] = serde_json::json!(g.fade_out_dir2_new);
                clip["host_fades"] = serde_json::json!({"curve_mode":match g.fade_axes_v2 {Some(true)=>"continuous",Some(false)=>"legacy",None=>"unknown"},
                    "in_curvature":g.fade_in_dir_new,"out_curvature":g.fade_out_dir_new,
                    "in_s":g.fade_in_dir2_new,"out_s":g.fade_out_dir2_new});
            }
        }
    }
    /// 无宿主getter的短事务装饰；调用者不得仍持编辑timeline锁。
    pub(crate) fn decorate_host_fades(&self, payload: &mut serde_json::Value, namespace: &str) {
        let _transaction = self
            .transaction
            .lock_or_recover_named(DOCUMENT_TRANSACTION, crate::sync::LockRank::Transaction);
        if self.is_alive() {
            self.decorate_host_fades_locked(
                payload,
                namespace,
                &self
                    .edits
                    .lock_or_recover_ranked(crate::sync::LockRank::Edits)
                    .fades,
            );
            self.decorate_host_media_locked(payload, namespace);
        }
    }
    /// 逐 clip 的宿主媒体状态（语言无关分类，文案由前端 catalog 本地化）。
    ///
    /// 【为什么需要它】前端此前用一个"没有 `source_path`"的布尔同时表示四种互不相容的
    /// 情形：刚分割/裁切后的**在途**、非 active take 的**正常**、folder 父轨的**永远
    /// 拿不到**、宿主换 take 后的**授权失效**。四者给出同一句"等待 REAPER 提供音频"，
    /// 于是"我刚分割了一下"看起来像"插件坏了"。
    ///
    /// 【为什么分类留在后端】与 `host_audio` 同一纪律：后端只给语言无关的分类名
    /// （`HostAudioState` 的先例），文案按 catalog 本地化。前端对不认识的分类名
    /// 沿用上一次已知值，不猜。
    pub(crate) fn decorate_host_media_locked(
        &self,
        payload: &mut serde_json::Value,
        namespace: &str,
    ) {
        // 被某个 region 认领的 item；不在集合里的还没拿到 ARA 音频。
        let claimed: std::collections::BTreeSet<String> =
            self.region_items_snapshot().values().cloned().collect();
        // item GUID → ARA 授权那一刻的 active take GUID。用来把"换了 active take 而
        // ARA 尚未重新认领"（`take_switched`）与"从未被认领"分开 —— 两者的处理方式
        // 完全不同，不能都压成一句"正在等待"。
        let authorized_by_item: std::collections::HashMap<String, String> = {
            let items = self.region_items_snapshot();
            let takes = self.authorized_takes.lock_or_recover();
            items
                .iter()
                .filter_map(|(key, item)| takes.get(key).map(|take| (item.clone(), take.clone())))
                .collect()
        };
        // item GUID → 该 item 所属 region 的 ARA 源身份。用来把"这条的源**已被授权却读
        // 不出来**"（`source_read_failed`）与"还没轮到它"分开：前者是宿主/样本侧的真故障，
        // 用户需要立刻知道，不该和"正在分配 region"共用同一句"等待中"。
        let source_by_item: std::collections::HashMap<String, String> =
            self.item_source_pairs().into_iter().collect();
        let failed_sources: std::collections::HashSet<String> = self
            .source_failures
            .lock_or_recover()
            .keys()
            .cloned()
            .collect();
        // 【T8】被宿主暂时收回访问的源：会自己好，但**不是**"还在分配 region"。
        let revoked_sources: std::collections::HashSet<String> = self
            .source_states
            .lock_or_recover()
            .iter()
            .filter(|(_, state)| **state == crate::render::document::SourceState::Revoked)
            .map(|(id, _)| id.clone())
            .collect();
        // folder 父轨：本实例**永远**拿不到组内子轨的音频（见 `HostAudioState`）。
        let folder_parent = self.renderer_owners().into_iter().any(|owner| {
            owner.host_audio_status().state
                == crate::render::extension::HostAudioState::FolderParentWithoutRegions
        });
        let now = std::time::Instant::now();
        let mut pending_since = self.pending_since.lock_or_recover();
        // 【T-B4：`ever_had_source` 已删除】它存在的唯一理由是"曾经有过源的 item 不走进
        // 超时终态"。既然终态本身被去掉了（见下面的等待分支），这张表就没有读者了 ——
        // 而它的两个写点用了**不同的键空间**（第一趟写 item GUID、第二趟写 clip id），
        // 保留它只会留下一个永远对不上的集合。
        let mut seen = std::collections::HashSet::new();
        // 这一趟载荷里出现过的 id（item GUID 或 clip id）。见 `retain` 处的说明。
        let mut present = std::collections::HashSet::new();
        let Some(clips) = payload["clips"].as_array_mut() else {
            return;
        };
        for track in self.ui_tracks_snapshot().values() {
            for item in &track.items {
                let item_id = item.geometry.item_id.clone();
                let Some(clip) = clips
                    .iter_mut()
                    .find(|clip| clip["id"] == format!("{namespace}ara-item-{}", item_id))
                else {
                    continue;
                };
                let has_source = clip["source_path"]
                    .as_str()
                    .is_some_and(|path| !path.is_empty());
                // `waiting` 表示"这条还在等 ARA 音频"：只有它继续计时。其余状态
                // （拿到源、folder 父轨）都必须清掉起点，否则陈旧的起点会让下一次
                // 掉回"在途"时立刻被判超期。
                //
                // 【为什么没有"倒放"这一态】倒放现在由本插件渲染
                // （`ReversePolicy::Materialize` + 内核装配期翻转），不再是"交给宿主
                // 处理"。它和正放一样走 `ready` —— 方向不再是用户需要处置的状态。
                let (state, reason, waiting) = if clip_has_midi_content(clip) {
                    // MIDI item：没有音频可等，也没有"在途"这回事。
                    //
                    // 【为什么不是 `ready`】`ready` 的含义是"这条片段的**音频**已经
                    // 就绪，可以取 PCM 了"。MIDI item 在宿主里永远没有 PCM（ARA 只为
                    // 音频 region 授权样本），把它报成 `ready` 会让"逐 clip 取波形"
                    // 的那条路径去要一份不存在的源，日志里则是 `media ready=8` 掩盖了
                    // "其中 7 条根本没有音频"。`midi_ready` 是同一件事实的**准确**名字：
                    // 内容已就绪（音符可画、可试听），但音频通路不适用。
                    ("midi_ready", None, false)
                } else if has_source {
                    ("ready", None, false)
                } else if claimed.contains(&item_id)
                    && source_by_item
                        .get(&item_id)
                        .is_some_and(|source| failed_sources.contains(source))
                {
                    // 源已授权、读取却失败：这不是"在途"，立刻报真因，不启动计时。
                    //
                    // 【为什么要求 `claimed`】"这条的源读不出来"只有在**这条有源身份**时才
                    // 是一句真话。没有被任何 region 认领的 item 根本没有源，而
                    // `source_by_item` / `source_states` 里记的是**同一个源上别的 item** 的
                    // 事实 —— 拿它给这一条定性，就是把别人的故障贴到它头上。
                    ("unavailable", Some("source_read_failed"), false)
                } else if claimed.contains(&item_id)
                    && source_by_item
                        .get(&item_id)
                        .is_some_and(|source| revoked_sources.contains(source))
                {
                    // 【T8："暂时被收回"必须与"还在分配 region"分开】两者的处置**相反**：
                    // 这一条要做的是"等一个 tick，插件自己会重读"，后者要做的是"去宿主里
                    // 做一次编辑让 observer 重跑"。此前它们共用 `pending` → `awaiting_region`，
                    // 于是"宿主收回了一次样本访问"被说成"宿主还在分配 region" ——
                    // 三轮排查都被引到分配的时序上，而真正的动作发生在**源**这一层。
                    ("unavailable", Some("source_revoked"), false)
                } else if folder_parent && !claimed.contains(&item_id) {
                    ("unavailable", Some("folder_parent"), false)
                } else if !claimed.contains(&item_id) {
                    // 【"没有 region 认领它"要排在 folder 父轨之后、take 切换之前】
                    // 排在 folder 父轨之后：那一态更具体（"这个实例永远拿不到组内音频"是
                    // 用法问题，处置是改轨道布局），而 unclaimed 只说"这一轮没有 region"。
                    // 排在 take 切换之前：换 take 是**已认领**的 item 才可能有的形状。
                    //
                    // 【现场为什么被报错】REAPER 52 item 里两条越界 region 的 item 被报成
                    // `unavailable/source_revoked`，而真相是"没有 region 认领它" —— 两者
                    // 的处置方向完全相反（一个要等一个 tick，一个要去宿主里做一次编辑）。
                    // 现在原因码说了实话；同时上面两条源状态分支都要求 `claimed`，所以
                    // 别人的故障再也不可能贴到这一条身上。
                    //
                    // 状态仍是 `pending`（它确实在等），只是原因码精确了。
                    let since = *pending_since.entry(item_id.clone()).or_insert(now);
                    clip["wait_seconds"] = serde_json::json!(now.duration_since(since).as_secs());
                    ("pending", Some("unclaimed"), true)
                } else if authorized_by_item.get(&item_id).is_some_and(|authorized| {
                    // 【为什么这一条**保留**终态】它是**可证明**的事实，不是计时器的产物：
                    // 我们手里同时有"授权那一刻的 take GUID"与"宿主现在报的 take GUID"，
                    // 两者不同就说明用户换过 take 而 ARA 还没重新认领。处置明确（撤销或
                    // 再编辑一次让 observer 重跑），所以值得立刻说出来。
                    item.takes
                        .iter()
                        .find(|take| take.active)
                        .is_none_or(|take| &take.geometry.take_id != authorized)
                }) {
                    ("unavailable", Some("take_switched"), false)
                } else {
                    // 【B4：不再把"我们没观察到"升级成"宿主不会来了"】
                    //
                    // 旧实现在这里等 2 s，然后把这一条判成 `unavailable:unclaimed /
                    // `awaiting_region` —— 而这两个原因码的**真实含义**只是"这一轮没看到"。
                    // 它们不是宿主说的话，是我们自己的计时器到点了。代价是：只要展示侧的身份
                    // 链断一次（见 `media_identity` 的四环），2 s 之后**每一个** clip 都会被
                    // 盖上一个断言了错误原因的终态，而终态在界面上是"等待宿主提供音频"——
                    // 用户看到的正是"无论什么情况，所有 Clip 都在等"。
                    //
                    // 现在：一直报 `pending`（"还在等"），并把 `wait_seconds` 作为读数发出去。
                    // 等待没有上界这件事由**读数**承担（用户与诊断包都能看到等了多久），
                    // 而不是由一句错误的断言承担。
                    let since = *pending_since.entry(item_id.clone()).or_insert(now);
                    clip["wait_seconds"] = serde_json::json!(now.duration_since(since).as_secs());
                    ("pending", None, true)
                };
                clip["host_media"] = serde_json::json!(state);
                if let Some(reason) = reason {
                    clip["host_media_reason"] = serde_json::json!(reason);
                }
                if !waiting {
                    seen.insert(item_id.clone());
                }
                // 【为什么要单独一份 `present`】`seen` 是"清计时"集合，而"这一趟还在载荷里"
                // 是另一件事。TTL 只能回收**从载荷里消失**的条目；把两者混用会让"超期但仍
                // 在载荷里"的条目被 20 s 后删掉、起点重置 ⇒ 状态在 pending / unavailable
                // 之间横跳（正是上面注释要避免的）。
                present.insert(item_id);
            }
        }
        // 【H2：所有宿主共有的媒体事实】上面那趟遍历挂在 `ui_tracks` 上，而它只在
        // **有原生扩展**的宿主上被填充（`refresh_ui_inventory` 在 `native_host()` 为
        // `None` 时直接 return）。于是 Cubase / Nuendo / Studio One 上这一整趟**从不
        // 执行**：每个 clip 都拿不到 `host_media`，前端只能按默认态显示，而
        // `media_in_flight_items` 又因 clip id 不是 `ara-item-` 而**无条件**算作在途
        // ⇒ 左下角永久转圈（"编辑后一直在等"）。
        //
        // 这一趟改用**任何 ARA 宿主都有**的事实给剩下的 clip 定态：
        //   * 有 `source_path` ⇒ `ready`（PCM 已授权；映射层给每条存活 region 都写了源）；
        //   * 源在 `source_failures` 里 ⇒ `unavailable:source_read_failed`（真故障，终态）；
        //   * 否则仍在等宿主授权 ⇒ `pending`，并**按 clip id 计时**（`pending_since`），
        //     超期后转 `unavailable:awaiting_region` 这个终态。
        //
        // 【为什么必须计时】"等宿主授权"没有上界：不设 TTL 会让应用状态永久停在
        // "进行中"，用户对着一个永远转不完的圈，却不知道什么都不会再发生。
        {
            let clips = payload["clips"].as_array_mut();
            if let Some(clips) = clips {
                // 【锁序红线】`regions` 必须先于 `source_failures`（见 `document.rs` 声明的
                // 层级，`media_in_flight_items` 也是这个顺序）。若在持有
                // `source_failures` 时去取 `regions`，就与那条路径构成 ABBA。
                // 所以先把 region→source 映射**取完再释放**，然后才锁 `source_failures`。
                //
                // 【为什么不再锁 `pending_since`】它在本函数**开头**就已经被取走并持有到
                // 结束（见 `let mut pending_since = ...`），标准库的 `Mutex` 不可重入 ——
                // 在这里再锁一次会当场自锁。实现这一趟时正是这样写的第一版，实测让整份
                // 测试套件挂死在 `undo_group_diagnostic::…` 上（同一线程二次加锁）。
                // 直接复用外层那个 guard。
                let region_source: std::collections::HashMap<u64, String> = self
                    .regions
                    .lock_or_recover()
                    .iter()
                    .map(|(key, region)| (*key, region.audio_source_persistent_id.clone()))
                    .collect();
                let failures = self.source_failures.lock_or_recover();
                let now = std::time::Instant::now();
                for clip in clips.iter_mut() {
                    if clip.get("host_media").is_some() {
                        continue;
                    }
                    let Some(id) = clip["id"].as_str().map(str::to_owned) else {
                        continue;
                    };
                    let has_source = clip["source_path"]
                        .as_str()
                        .is_some_and(|path| !path.is_empty());
                    if clip_has_midi_content(clip) {
                        // 与上面第一趟同一契约：MIDI 内容永远不是"等宿主音频"。
                        clip["host_media"] = serde_json::json!("midi_ready");
                        pending_since.remove(&id);
                        continue;
                    }
                    if has_source {
                        clip["host_media"] = serde_json::json!("ready");
                        // 拿到音频 ⇒ settled：清掉计时，否则下次掉回"在途"会立刻超期。
                        pending_since.remove(&id);
                        continue;
                    }
                    // 源身份：clip id 由 region key 派生，用它反查 ARA 源（映射已先取好）。
                    let failed = crate::render::document::parse_region_key_from_clip_id(&id)
                        .and_then(|key| region_source.get(&key).cloned())
                        .is_some_and(|source| failures.contains_key(&source));
                    if failed {
                        clip["host_media"] = serde_json::json!("unavailable");
                        clip["host_media_reason"] = serde_json::json!("source_read_failed");
                        pending_since.remove(&id);
                        continue;
                    }
                    // 【B4：与第一趟同一契约 —— 等待不升级成终态】
                    // 没有原生扩展的宿主（Cubase / Nuendo / Studio One）只走这一趟，
                    // 于是这里曾经是"这些宿主上所有 clip 都会在 2 s 后变成等待宿主音频"
                    // 的唯一来源。
                    let since = *pending_since.entry(id.clone()).or_insert(now);
                    clip["host_media"] = serde_json::json!("pending");
                    clip["wait_seconds"] = serde_json::json!(now.duration_since(since).as_secs());
                    // 仍在等 ⇒ 起点必须留着，所以只进 `present`（"还在载荷里"），
                    // 不进 `seen`（"清计时"）。
                    present.insert(id.clone());
                }
            }
        }
        // 【为什么要加 TTL】`seen` 只收"这一趟已经不在途"的 item，所以**从清单里彻底
        // 消失**的 GUID 永远进不了 `seen` —— 它会在表里留到文档关闭。那在长会话里是
        // 逐 GUID 的永久泄漏（用户删掉一个还没授权的 item 就留下一条）。给一个宽裕的
        // TTL：在途判定本身只用 2 s（`PENDING_MEDIA_TIMEOUT`），20 s 还没再出现就说明
        // 它确实不会再来了。
        let stale_after = PENDING_MEDIA_TIMEOUT * 10;
        pending_since.retain(|id, since| {
            // settled（拿到源 / 终态原因）⇒ 清计时。
            if seen.contains(id) {
                return false;
            }
            // 【为什么还要看 `present`】这一趟仍在载荷里的条目必须保留起点 —— 否则
            // "超期未认领"的条目会在 20 s 后被删掉、下一轮 `or_insert(now)` 重新计时，
            // 状态在 `pending` / `unavailable` 之间每 20 s 横跳一次，永不收敛
            // （用户看到占位在"转圈"和"报错"之间闪）。TTL 的职责只是回收**从载荷里
            // 消失**的条目。
            present.contains(id) || now.duration_since(*since) < stale_after
        });
        // 【T-B0-4】一行逐 clip 媒体读数：只要计数变了就打印一次。
        //
        // 【为什么是计数而不是逐条】用户报障时"所有 clip 都在等"与"两条在等"是两种
        // 完全不同的形状；计数能直接分开它们，而逐条会把日志刷成一份清单。
        {
            let (mut ready, mut midi_ready, mut pending, mut unavailable, mut unknown) =
                (0usize, 0usize, 0usize, 0usize, 0usize);
            let mut total = 0usize;
            // 【T-S2-7：把"哪一条"也打出来】只给计数时，"一个 item 两条 clip"与
            // "一条 clip 没源"在日志里完全同形。这里给**呈现 id**（去掉命名空间前缀）
            // 加上状态与原因码 —— 但**只列非 ready 的那些**：一切正常时这行仍然是一行。
            let mut notable: Vec<String> = Vec::new();
            if let Some(clips) = payload["clips"].as_array() {
                total = clips.len();
                for clip in clips {
                    let state = clip["host_media"].as_str().unwrap_or("unknown");
                    match state {
                        "ready" => {
                            ready += 1;
                            continue;
                        }
                        // MIDI 就绪单独一列：它与音频就绪在"要不要取 PCM"上结论相反，
                        // 混进 ready 会让"8 条 clip 全就绪"看起来像 8 条都有波形。
                        "midi_ready" => {
                            midi_ready += 1;
                            continue;
                        }
                        "pending" => pending += 1,
                        "unavailable" => unavailable += 1,
                        _ => unknown += 1,
                    }
                    if notable.len() >= 8 {
                        continue;
                    }
                    let id = clip["id"].as_str().unwrap_or("");
                    let id = id.strip_prefix(namespace).unwrap_or(id);
                    let reason = clip["host_media_reason"].as_str().unwrap_or("-");
                    let source = if clip["source_path"].is_null() {
                        "-"
                    } else {
                        "src"
                    };
                    notable.push(format!("{id}={state}/{reason}/{source}"));
                }
                let settled = ready + midi_ready;
                if notable.len() < total.saturating_sub(settled) {
                    notable.push(format!(
                        "+{}",
                        total.saturating_sub(settled) - notable.len()
                    ));
                }
            }
            let line = format!(
                "[hfs] media ready={ready} midi={midi_ready} pending={pending} \
unavailable={unavailable} unknown={unknown} clips={total} facts={} dupes={} notready=[{}]",
                self.media_facts.lock_or_recover().len(),
                self.presentation_dupes.load(Ordering::Acquire),
                notable.join(", ")
            );
            let mut last = self.last_media_diag.lock_or_recover();
            if last.as_deref() != Some(line.as_str()) {
                *last = Some(line.clone());
                // 【为什么这条必须是 WARN】`verbosity=low` ⇒ `LevelFilter::Warn`
                // （`kernel/log_policy.rs`），所以 `log::info!` 在用户的默认档日志里
                // **一行都没有**。而"哪一条 clip 没有源、为什么"正是"粘贴出来的片段
                // 一直等宿主音频"这个问题的第一现场 —— 它已经因此查了三轮。
                //
                // 内容变才发（上面那道比较），限流器再兜一层（同键 10 s 一行），
                // 稳态下不会刷屏。
                hifishifter_kernel::log_limiter::emit_limited_key(
                    log::Level::Warn,
                    "ara.media",
                    format_args!("{line}"),
                );
            }
        }
        // 被跳过的 playback region（MIDI / 零长度 item…）：只 log 会让它们静默消失。
        // 语言无关地报出数量与原因码，文案由前端 catalog 本地化。
        let skipped = self.skipped_regions.lock_or_recover();
        if !skipped.is_empty() {
            payload["skipped_regions"] = serde_json::json!({
                "count": skipped.len(),
                "items": skipped
                    .iter()
                    .map(|(index, reason)| serde_json::json!({"index": index, "reason": reason}))
                    .collect::<Vec<_>>(),
            });
        }
    }
    /// 仍在"争取宿主音频"的片段数（`0` = 没有在途项，应用状态不应停在"进行中"）。
    ///
    /// 【为什么不能只数"缺 `source_path` 的片段"】`unavailable` 的三类成因都是**终态**：
    /// folder 父轨（本实例永远拿不到组内音频）、样本读取失败、超期未认领。把它们也算作
    /// "进行中"会让应用状态永久停在 pending —— 用户对着一个永远转不完的转圈，却不知道
    /// 什么都不会再发生（这正是 `EditorSession::state` 的 `inventory_pending` 的缺陷）。
    ///
    /// 口径与 [`Self::decorate_host_media_locked`] 一致：只有"已开始等待且未超期"的
    /// item 才计入；没有宿主身份的 ARA 片段（还在等认领）同样计入。
    pub(crate) fn media_in_flight_items(&self, timeline: &TimelineState) -> usize {
        let missing: Vec<&str> = timeline
            .clips
            .iter()
            // 【MIDI 内容永远不算在途】MIDI item 没有音频源可等；把它计进来会让
            // 左下角的"进行中"永不停转（`EditorSession::state` 的 `inventory_pending`）。
            .filter(|clip| {
                !clip.muted && clip.source_path.is_none() && clip.midi_content_kind().is_none()
            })
            .map(|clip| clip.id.as_str())
            .collect();
        if missing.is_empty() {
            return 0;
        }
        // folder 父轨：整组永远拿不到音频 ⇒ 不是"进行中"。
        if self.renderer_owners().into_iter().any(|owner| {
            owner.host_audio_status().state
                == crate::render::extension::HostAudioState::FolderParentWithoutRegions
        }) {
            return 0;
        }
        // 已授权却读取失败的 item：终态，不计入。
        let failed_items: std::collections::HashSet<String> = {
            // 【锁序】`regions` 先于 `region_items`（见 `document.rs` 的声明）。
            let regions = self.regions.lock_or_recover();
            let items = self.region_items_snapshot();
            let failures = self.source_failures.lock_or_recover();
            items
                .iter()
                .filter_map(|(key, item)| {
                    let source = regions.get(key)?.audio_source_persistent_id.clone();
                    failures.contains_key(&source).then(|| item.clone())
                })
                .collect()
        };
        let since = self.pending_since.lock_or_recover();
        let now = std::time::Instant::now();
        missing
            .iter()
            .filter(|id| {
                let Some(guid) = id.strip_prefix("ara-item-") else {
                    // 还没有宿主身份的 ARA 片段：仍在等认领。
                    return true;
                };
                if failed_items.contains(guid) {
                    return false;
                }
                since
                    .get(guid)
                    .is_none_or(|at| now.duration_since(*at) < PENDING_MEDIA_TIMEOUT)
            })
            .count()
    }
    /// 把宿主音频读数写进 GUI 载荷（语言无关分类，文案由前端 catalog 本地化）。
    ///
    /// 【为什么取编辑器实例的读数】GUI 就挂在这个实例上，它才是用户看到的那个窗口；
    /// playback 实例没有 GUI。找不到编辑器实例时**不写**该字段 —— 前端沿用上一次已知值，
    /// 而不是凭空报一个"正常"。
    ///
    /// 【为什么判据是"非 playback 实例"而不是 `is_editor_only()`】后者还要求"文档上另有
    /// playback 实例"（它决定要不要透传）。而 GUI 挂在哪个实例上只取决于角色：Cubase 的
    /// 单实例形态（角色 `[editor, view]`、文档上没有任何 playback 实例）里那个实例同时是
    /// "唯一的窗口"和"接管渲染的那个"。用 `is_editor_only()` 会在这里直接找不到，
    /// 读数整段消失 —— 而那正是最需要读数的地方。
    ///
    /// 【为什么分类留在后端】与 `ara_host_fields:` 同一原则：后端只给语言无关的分类
    /// （见 `render::extension::HostAudioState`），文案按 catalog 本地化。
    pub(crate) fn decorate_host_audio(&self, payload: &mut serde_json::Value) {
        let owners = self.renderer_owners();
        // 【为什么必须比对文档身份】重开工程时常见"新旧文档各有一个 renderer"
        // （旧文档还没关）。此时 `owners` 非空，随便挑一个非 playback 实例会拿到
        // **另一份文档**的读数（通常是 `Ready`），而本会话的界面其实什么都没拿到 ——
        // 用户看到的是"没有报错、但没有片段，删掉插件再加才好"。
        let owner = owners
            .iter()
            .find(|owner| {
                owner.is_non_playback()
                    && owner
                        .editor_document()
                        .is_ok_and(|bound| bound.id == self.id)
            })
            .cloned();
        // 【读数只有一个来源】宿主音频读数是**文档级、每拍写下**的那一份（见
        // `DocumentSession::publish_host_audio`）。它不再挂在某个实例上，于是"编辑器
        // 实例这一次有没有当过枚举的写者"不再是读数能不能更新的前提 —— 那正是界面
        // 永远停在"等待宿主音频"的机理。
        let reading = self.host_audio_reading();
        let waiting = payload["clips"].as_array().map_or(0, |clips| {
            clips
                .iter()
                .filter(|clip| {
                    // MIDI 内容不算"在等音频"（理由见 `clip_has_midi_content`）。
                    !clip_has_midi_content(clip)
                        && clip
                            .get("source_path")
                            .and_then(|value| value.as_str())
                            .is_none_or(str::is_empty)
                })
                .count()
        });
        // 【T10】renderer 存在但都不属于本会话的文档：报一个**终态、可行动**的读数，
        // 而不是沿用另一份文档的 `Ready`。
        //
        // 【为什么不再要求 `is_non_playback()`】这里要表达的事实是"有 renderer，
        // 但都不服务于这份文档"，与它承担哪个角色无关。旧判据只看非 playback 实例，
        // 于是"所有 owner 都是 playback 且都绑在别的文档上"会落到下面那条完全沉默的
        // `return` —— 屏幕上什么都不更新，用户看到的是"没有报错、但片段一直等着"。
        let bound_elsewhere = owners.iter().any(|owner| {
            owner
                .editor_document()
                .is_ok_and(|bound| bound.id != self.id)
        });
        if bound_elsewhere {
            payload["host_audio"] = serde_json::json!({
                "state": "not_bound",
                "waiting_clips": waiting,
                "skipped_clips": self.skipped_regions.lock_or_recover().len(),
                "reason": "bound-to-other-document",
            });
            payload["ara_binding"] = serde_json::json!({
                "bound": false,
                "bound_once": self.ever_had_renderer(),
                "renderers": owners.len(),
                "reason": "bound-to-other-document",
                "documents": owners
                    .iter()
                    .filter_map(|owner| owner.bound_document_id())
                    .collect::<Vec<_>>(),
            });
            return;
        }
        // 【唯一保持沉默的情形】确实没有 renderer、从来没绑过、而且没有任何片段在等：
        // 那是一份空工程，报什么都多余。其余两种"没有 owner"的情形都必须说话 ——
        // 此前它们都是沉默的 `return`，前端于是沿用上一次的值，"停在等待"可以永久维持。
        if owner.is_none() && owners.is_empty() && !self.ever_had_renderer() && waiting == 0 {
            return;
        }
        payload["ara_binding"] = match owner.as_ref() {
            Some(owner) => serde_json::json!({
                "bound": owner.is_ara_bound(),
                "bound_once": owner.was_bound_before(),
                "document_alive": owner.editor_document().is_ok(),
                "native_host": owner.native_host().is_some(),
                "bound_document_id": owner.bound_document_id(),
                "closed": owner.is_closed(),
                "renderers": owners.len(),
            }),
            // 【有 renderer、但没有一个服务于这份文档】这一态此前是完全沉默的
            // `return`（注释写的是"GUI 挂在别的角色上"）：界面上什么都不更新，用户
            // 看到的是"没有报错、但片段一直等着"。现在如实报出，并把**本文档自己**的
            // 读数一起带上 —— 它不是另一份文档的读数，所以不会冒充。
            None => serde_json::json!({
                "bound": false,
                "bound_once": self.ever_had_renderer(),
                "renderers": owners.len(),
                "reason": "no-editor-instance",
                "documents": owners
                    .iter()
                    .filter_map(|owner| owner.bound_document_id())
                    .collect::<Vec<_>>(),
            }),
        };
        if owner.is_none() {
            payload["host_audio"] = serde_json::json!({
                "state": "not_bound",
                "waiting_clips": waiting,
                "skipped_clips": self.skipped_regions.lock_or_recover().len(),
                "reason": if owners.is_empty() { "no-renderer" } else { "no-editor-instance" },
            });
            return;
        }
        let status = reading.status;
        // 【为什么恢复读数要在这里写】恢复由**哪个实例**完成取决于宿主把载荷发给了谁；
        // 用户要回答"参数到底读回来没有"，所以看文档上全部 renderer，而不只是手里
        // 这一个。pending 不是失败：`pending_reason` 说明在等什么。
        let restore_failed = owners.iter().any(|owner| owner.restore_failed());
        let restore_pending = owners
            .iter()
            .any(|owner| owner.restore_status_name() == "pending");
        let restore_status = if restore_failed {
            "failed"
        } else if restore_pending {
            "pending"
        } else if owners
            .iter()
            .any(|owner| owner.restore_status_name() == "applied")
        {
            "applied"
        } else {
            "never"
        };
        payload["ara_restore"] = serde_json::json!({
            "status": restore_status,
            "applied_generation": owners
                .iter()
                .map(|owner| owner.restore_report().2)
                .max()
                .unwrap_or(0),
            "pending_reason": owners
                .iter()
                .find_map(|owner| owner.restore_pending_reason()),
            "error": owners
                .iter()
                .find_map(|owner| owner.restore_report().1),
        });
        // 【为什么 ARA-only 上不能直接报 `status`】没有原生扩展时
        // `refresh_ui_inventory` 早退并把 `host_audio` 复位成默认的 `Ready`（waiting 0），
        // 于是"一条 region 都没匹配上"也被报成一切正常，而左下角却在转圈
        // （`EditorSession::state` 用的是另一条 ARA 读数）—— 两个读数互相矛盾，
        // 排查时会把方向带偏。
        //
        // 所以这里用 ARA 侧的同一份在途计数（`media_in_flight_items`，与 `state()` 同源）
        // 把读数**上调**，让两个读数一致。注意是"补充"而不是"替换"：
        // `FolderParentWithoutRegions` 这类状态是宿主侧的真实分类，替换掉它会把
        // "这组永远拿不到音频"重新说成"正常"。所以只在宿主报 `Ready` 时上调。
        let mut state = status.state;
        let mut waiting = status.waiting_items;
        if state == crate::render::extension::HostAudioState::Ready {
            let timeline = self
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            let in_flight = timeline
                .as_ref()
                .map_or(0, |timeline| self.media_in_flight_items(timeline));
            if in_flight > 0 {
                state = crate::render::extension::HostAudioState::AwaitingRegions;
                waiting = in_flight;
            }
        }
        // 【为什么再分三档】"宿主还没交付 region"与"region 有了、样本访问还没开"
        // 对用户的可执行动作不同；读取失败则是终态，必须给出真因而不是继续转圈。
        // 而"插件自己拒收了 region"是第三档：它看起来和"还在等"一模一样，但再等也不
        // 会来 —— 报成 `awaiting_regions` 会让用户无限期等一个永不到达的东西。
        let failures = self.source_failures.lock_or_recover().len();
        // 拒绝真因只在"确实进了 RegionRejected 档"时才出现在载荷里；先克隆出来，
        // 避免下面按值绑走后再也取不到。
        let rejection = self.last_region_rejection();
        let rejection_reason = rejection.clone();
        if failures > 0 {
            state = crate::render::extension::HostAudioState::SourceReadFailed;
            waiting = failures;
        } else if rejection.is_some() {
            // 只在"我们确实一条 region 都没拿到"时上报：拒收之后宿主就不再交付了，
            // 这正是 `regions_assigned == 0` 的形状。已经拿到 region 的场合里，
            // 历史拒收（例如一次失败的分割）不该盖住正常工作。
            if state == crate::render::extension::HostAudioState::AwaitingRegions
                || state == crate::render::extension::HostAudioState::AwaitingSamplesAccess
            {
                state = crate::render::extension::HostAudioState::RegionRejected;
                waiting = waiting.max(1);
            }
        } else if state == crate::render::extension::HostAudioState::AwaitingRegions
            && !self.samples_access_granted.load(Ordering::Acquire)
        {
            state = crate::render::extension::HostAudioState::AwaitingSamplesAccess;
        }
        // 【为什么恢复失败要单独报】它与"等 region / 读不到样本"不是同一件事：音频通路
        // 是通的，用户丢的是参数与曲线。恢复由**哪个实例**完成取决于宿主把载荷发给了谁，
        // 所以要看文档上全部 renderer，而不是手里这一个。读取失败与拒收 region 更紧急，
        // 保持它们的优先级。
        // 【T-D6：只有"载荷还挂着"才算未解决】`restore_failed` 是一个**历史**读数：
        // 一次失败之后它就是真的，哪怕下一次已经合入成功。原来的条件只要它真就抬成
        // `RestoreUnresolved`，于是音频完全正常的片段也会被挂上"参数没读回来"的横幅。
        // 现在必须同时满足"手里确实还有未合入的载荷"——那一份才是用户真正缺的东西。
        let restore_failed = self
            .renderer_owners()
            .iter()
            .any(|owner| owner.restore_failed() && owner.has_pending_restore());
        if restore_failed
            && state != crate::render::extension::HostAudioState::SourceReadFailed
            && state != crate::render::extension::HostAudioState::RegionRejected
        {
            state = crate::render::extension::HostAudioState::RestoreUnresolved;
            waiting = waiting.max(1);
        }
        let restore_reason = if restore_failed {
            self.renderer_owners()
                .iter()
                .find_map(|owner| owner.restore_report().1)
        } else {
            None
        };
        // 被跳过的 playback region 数量随宿主读数一起给：只 log 会让 MIDI / 零长度 item
        // 在插件里静默消失（见 `DocumentSession::skipped_regions`）。放在 `host_audio`
        // 里是为了复用前端已有的读数通道，不必新增一条状态链。
        //
        // 【"跳过"≠"没显示"】有一条宿主清单时，装配器**为每个 item 产出一条 clip**
        // （I-2），于是被跳过的 region 所属的 item 仍然看得见（最差是一条静音/零长
        // 片段）—— 把它算进"未显示"就是在说一句假话。现场（REAPER 52 item）那条
        // 横幅正是这样说的：它报"2 个片段未能映射、没有显示"，而那 2 条**是显示的**。
        // 现在只在**没有宿主清单**（ARA-only 后端）时才把跳过算作"未显示"：那种宿主上
        // 一条被跳过的 region 确实没有任何替代物。
        let skipped = if self.ui_tracks_snapshot().is_empty() {
            self.skipped_regions.lock_or_recover().len()
        } else {
            0
        };
        let reason = match state {
            crate::render::extension::HostAudioState::RegionRejected => rejection_reason,
            crate::render::extension::HostAudioState::RestoreUnresolved => restore_reason,
            _ => None,
        };
        // 【T-C6】把"是哪一环断了"的计数一起给界面：用户截图就能指认，不必再要日志。
        let debug = serde_json::json!({
            // 【模型脏了多久】"参数线改完不动"的直因是模型没重新收口；把它变成可读的
            // 数字之后，用户截图就能指认"模型停在 4 秒前"，不必再要日志。
            "model_dirty_ms": self.model_dirty_elapsed().map(|elapsed| elapsed.as_millis()),
            "regions": self.regions.lock_or_recover().len(),
            "items": self.region_items_snapshot().len(),
            "authorized": self.authorized_takes.lock_or_recover().len(),
            "pcm": self.edit_sources.lock_or_recover().len(),
            "facts": self.media_facts.lock_or_recover().len(),
            "renderers": self.renderer_owners().len(),
        });
        // 【退化片段：在、但静音】I9 之后越界的 region 不再消失，它产出一条源窗口为空的
        // clip —— 用户看到一条"有名字、没声音"的片段。没有这个读数时，那件事与
        // "渲染失败"在界面上完全同形。语言无关地报数量，文案由前端 catalog 本地化。
        let degenerate = self
            .region_rows
            .lock_or_recover()
            .iter()
            .filter(|row| row.degenerate)
            .count();
        payload["host_audio"] = serde_json::json!({
            "state": state.as_str(),
            "waiting_clips": waiting,
            "skipped_clips": skipped,
            "degenerate_clips": degenerate,
            "debug": debug,
            // 只在真故障档带上真因：`awaiting_regions` 是正常的中间态，
            // 给它挂一个 null 只会让前端多一条要处理的分支。
            "reason": reason,
            // 【读数停摆必须可见】距上一次写下的毫秒数。前端在它超过 2 s 时把横幅从
            // "等待中"改成"读数已 N 秒未更新" —— 那是插件自己没在跑，与"宿主还没给"
            // 是两件完全不同的事，而此前两者在界面上完全同形。
            "age_ms": reading.age_ms(),
            // 【加载窗口的进度】`connecting` 只说"在接入"，`progress` 才回答"接到哪了"。
            "progress": {
                "created": reading.facts.instances,
                "assigned": reading.facts.assigned,
                "bound": reading.facts.bound,
            },
        });
    }
    /// 普通手动/自动fade和吸附偏移投影到原GUI，内核继续消费未烘焙fade的ARA时间线。
    /// 只沿已核对的唯一真实region key，不按轨名/位置猜关联。
    ///
    /// 【为什么返回补丁而不是改写时间线】见 [`FadeProjection`]。改写的版本必须先把整份
    /// 工作区时间线克隆一遍（含全部 clip / take / 参数），只为拷十个 f64 —— 而那份克隆
    /// 的淡变值在装配重跑之后是 0。稀疏补丁把这两件事一起解决：不再克隆，也不会把
    /// 「没有答案」写成 0。
    pub(crate) fn project_ui_fades_locked(
        &self,
        fades: &std::collections::BTreeMap<String, crate::fade::FadeStyle>,
    ) -> FadeProjection {
        let identities = self.clip_ids.lock_or_recover().clone();
        let mut projection = FadeProjection {
            revision: self.ui_geometry_revision.load(Ordering::Acquire),
            expected: identities
                .values()
                .collect::<std::collections::BTreeSet<_>>()
                .len(),
            clips: std::collections::BTreeMap::new(),
        };
        for owner in self.renderer_owners() {
            for bound in owner.host_geometries_locked(self) {
                let Some(id) = identities.get(&bound.region_key) else {
                    continue;
                };
                let geometry = bound.geometry;
                let mut fields = ClipFadeFields {
                    item_gain: geometry.item_gain as f32,
                    snap_offset_sec: geometry.snap_offset_sec,
                    fade_in_sec: geometry.fade_in_sec,
                    fade_out_sec: geometry.fade_out_sec,
                    auto_fade_in_sec: geometry.auto_fade_in_sec,
                    auto_fade_out_sec: geometry.auto_fade_out_sec,
                    fade_in_shape: geometry.fade_in_shape,
                    fade_out_shape: geometry.fade_out_shape,
                    ..ClipFadeFields::default()
                };
                // 【为什么按轴分流】「曲率」落在哪个宿主字段取决于宿主版本
                // （≤7.80 `D_FADE*DIR`，≥7.81 `D_FADE*DIR_NEW`）。取错的话滑杆
                // 显示和编辑的都是**不是权威**的那个值 —— 在 7.81+ 上表现为
                // 「拖了滑杆但淡变没变」。
                let (in_dir, out_dir) = match geometry.fade_axes_v2 {
                    Some(true) => (geometry.fade_in_dir_new, geometry.fade_out_dir_new),
                    _ => (geometry.fade_in_dir, geometry.fade_out_dir),
                };
                fields.fade_in_dir = in_dir;
                fields.fade_out_dir = out_dir;
                // S 是**新轴才有的第二根轴**（`D_FADE*DIR2_NEW`）。写进 clip 才能让
                // 载荷、写回去重、以及「未变的 S 不该触发写回」共用同一个权威值；
                // 旧轴宿主没有这根轴，恒为 0。
                let (in_s, out_s) = match geometry.fade_axes_v2 {
                    Some(true) => (geometry.fade_in_dir2_new, geometry.fade_out_dir2_new),
                    _ => (0.0, 0.0),
                };
                fields.fade_in_s = in_s;
                fields.fade_out_s = out_s;
                if self
                    .regions
                    .lock_or_recover()
                    .get(&bound.region_key)
                    .is_some_and(|region| {
                        region.has_content_based_fade_at_head
                            || region.has_content_based_fade_at_tail
                    })
                {
                    // 委托：曲线由 HFS 自己的 `FadeStyle` 渲染，宿主两轴不参与 ——
                    // S 在 `FadeStyle` 里没有位置，显式归 0（不是「漏了」）。
                    let style = fades.get(&geometry.item_id).cloned().unwrap_or_default();
                    fields.fade_in_shape = style.in_shape;
                    fields.fade_out_shape = style.out_shape;
                    fields.fade_in_dir = style.in_dir;
                    fields.fade_out_dir = style.out_dir;
                    fields.fade_in_s = 0.0;
                    fields.fade_out_s = 0.0;
                }
                projection.clips.insert(id.clone(), fields);
            }
        }
        projection
    }
    /// 只把宿主明确委托的一端写进原kernel；另一端仍归宿主，不能凭能力广告重复烘焙。
    pub(crate) fn project_audio_fades_locked(
        &self,
        timeline: &mut TimelineState,
        edits: &crate::state_channel::EditState,
    ) -> Result<(), String> {
        let identities = self.clip_ids.lock_or_recover().clone();
        let regions = self.regions.lock_or_recover().clone();
        // 先把所有 owner 的逐 region 绑定摊平成一张表：委托 fade 的 clip 可能属于
        // 多 region owner（folder 轨上的 FX），按 owner 逐个 find_map 会漏。
        let geometries = self
            .renderer_owners()
            .iter()
            .flat_map(|owner| owner.host_geometries_locked(self))
            .map(|bound| (bound.region_key, bound.geometry))
            .collect::<std::collections::HashMap<_, _>>();
        for clip in &mut timeline.clips {
            // 【为什么身份/区域缺席也只跳过】与下面缺宿主几何那条 `continue` 同一条
            // 纪律。此前这两处 `ok_or(...)?` 让"身份表这一轮还没跟上"（region 已建、
            // 派生表未同步的窗口）把整份 `project_audio_fades_locked` 打失败 ——
            // 而那经 `ara_render_input` 的后果是**整轨静音**。
            // 一条片段的淡化身份查不到，只是这一条不投影委托淡化。
            let Some(key) = identities
                .iter()
                .find(|(_, id)| id.as_str() == clip.id)
                .map(|(key, _)| *key)
            else {
                hifishifter_kernel::log_limiter::emit_limited_key(
                    log::Level::Warn,
                    "ara.fade-region-identity",
                    format_args!(
                        "[ara] clip {} has no fade region identity this round; its delegated \
                         fades are not projected (other clips are unaffected)",
                        clip.id
                    ),
                );
                continue;
            };
            let Some(region) = regions.get(&key) else {
                continue;
            };
            if !region.has_content_based_fade_at_head && !region.has_content_based_fade_at_tail {
                continue;
            }
            let Some(geometry) = geometries.get(&key).cloned() else {
                // 【为什么降级而不是整份失败】宿主几何在 ARA-only 宿主上**恒缺**
                // （没有原生扩展就没有 `D_FADE*LEN`）。此前这里 `?` 上抛，经
                // `ara_render_input` 让整条 renderer 永远不发布快照 ——
                // Studio One / Cubase / Nuendo / Logic 上只要有一个内容淡化，
                // **整轨彻底静音**。而"某一段的淡化长度取不到"只是局部信息缺失：
                // 保留 ARA 自己给的淡化信息，其余照常渲染。
                // 与 `ara::mapping` 对坏 region"跳过而不是整份失败"是同一条纪律。
                hifishifter_kernel::log_limiter::emit_limited_key(
                    log::Level::Warn,
                    "ara.delegated-fade-geometry",
                    format_args!(
                        "[ara] delegated content fade for clip {} has no host geometry; \
                         keeping the ARA-declared fades",
                        clip.id
                    ),
                );
                continue;
            };
            let style = edits
                .fades
                .get(&geometry.item_id)
                .cloned()
                .unwrap_or_default();
            if region.has_content_based_fade_at_head {
                clip.fade_in_sec = geometry.fade_in_sec;
                clip.auto_fade_in_sec = geometry.auto_fade_in_sec;
                clip.fade_in_shape = style.in_shape;
                clip.fade_in_dir = style.in_dir;
                // 委托端由 HFS 自己的 `FadeStyle` 渲染，宿主两轴不参与 ⇒ S 归 0。
                clip.fade_in_s = 0.0;
            }
            if region.has_content_based_fade_at_tail {
                clip.fade_out_sec = geometry.fade_out_sec;
                clip.auto_fade_out_sec = geometry.auto_fade_out_sec;
                clip.fade_out_shape = style.out_shape;
                clip.fade_out_dir = style.out_dir;
                clip.fade_out_s = 0.0;
            }
        }
        Ok(())
    }
    /// 宿主 take 事实投影：把 ARA 表达不到、但宿主能读到的渲染输入播种到时间线上。
    ///
    /// 【为什么必须每次重建后做】`ara::mapping::ara_document_to_timeline` 只能从 ARA
    /// 图重建 clip，而 ARA **没有**方向位、没有循环源、没有声道模式
    /// （见 `ara::mapping::LOST_FIELDS`）。不播种就等于：界面显示"倒放 · 由 REAPER
    /// 处理"，**渲染却在按正放合成**（`ara_render_input` 读的正是这条时间线）。
    /// 这与 [`Self::project_host_mutes_locked`] / [`Self::project_plugin_musical_context_locked`]
    /// 是同一条纪律：宿主权威的、影响渲染的状态，每次重建后重新投影。
    ///
    /// 【为什么按 item GUID 查而不是按 region】clip id 形如 `ara-item-{guid}`
    /// （`present_host_inventory` 建立的身份），与 `ui_tracks` 的 item 一一对应；
    /// region→item 的边只服务 ARA 授权，这里要的是"这个 item 现在的 active take 是什么
    /// 状态"，按 GUID 查最直接，且对没有 region 的 item（尚未授权）也成立。
    pub(crate) fn project_host_take_facts_locked(&self, timeline: &mut TimelineState) {
        // 媒体总时长：来自 ARA 的 `AudioSource.durationSeconds`（映射层已写进
        // `take.duration_sec`，见 `ara::mapping`），**与"是否已授权 PCM"无关**。
        //
        // 【为什么必须单独取一份，而不是读入参 clip 的字段】倒放的镜像坐标复原需要
        // 媒体总时长 D（`forward = [D − host_start − host_span, D − host_start]`），
        // 而 `clip.duration_sec` / `duration_frames` / `source_sample_rate` 只在
        // `sync_host_takes` 搬媒体身份时才写入 —— 分割瞬间两半都没有自己的 region，
        // 拿不到授权 ⇒ 三个字段全空 ⇒ 复原返回 `None` ⇒ 保留宿主**镜像**坐标，
        // 内核再取一次镜像 = 又变正放/偏移（用户报障：分割含倒放 Take 的 Item 后偏移）。
        // ARA 的源时长在映射阶段就存在，用它就能在认领前正确复原。
        let (media_by_item, media_by_source) = {
            let mapped = self
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            mapped
                .as_ref()
                .map(media_duration_indexes)
                .unwrap_or_default()
        };
        // region key → item GUID 的**快照**，立刻释放。
        //
        // 【为什么要克隆而不是持有】锁序是 `timeline` 先于 `region_items`
        // （见 `document.rs` 的层级声明），而本函数随后要取 `timeline`。持着
        // `region_items` 去取 `timeline` 是反向的，构成真实死锁窗口。
        let region_items: std::collections::HashMap<u64, String> =
            (*self.region_items_snapshot()).clone();
        // 这条 clip 的**宿主 item GUID**：两种 id 形态都能解析（见 `present_identity`）。
        //
        // 【为什么不再只认 `ara-item-` 形态】升级窗口里的 clip 还叫 `ara-region-{key}`，
        // 于是倒放 / 循环 / 声道 / 镜像窗口这些宿主事实**全都不投影到它身上** ——
        // 而那一条正是用户当时看到的那一条。
        let guid_of = |clip_id: &str| -> Option<String> {
            match present_identity(clip_id, &region_items) {
                Some(HostIdentity::Item(guid)) => Some(guid),
                _ => None,
            }
        };
        // item GUID → (方向, 循环源, 声道模式, 宿主源窗口)。取 **active take** 的几何：
        // 扁平投影描述的就是 active take，`normalize_takes` 之后 clip 的字段来自它。
        // 源窗口 `(start, span)` 只服务倒放的**镜像坐标复原**（见下）。
        let facts: std::collections::HashMap<String, HostItemFacts> = self
            .ui_tracks_snapshot()
            .values()
            .flat_map(|track| &track.items)
            .map(|item| {
                let active = item.takes.iter().find(|take| take.active);
                // 读不到方向 ⇒ 正放（`take_reversed` 已落成 `bool`）。
                let reversed = active.is_some_and(|take| take.reversed);
                // 循环源与声道模式是 item 级 / active take 级；缺 active take 时退回
                // item 的权威几何。
                let geometry = active.map(|take| &take.geometry).unwrap_or(&item.geometry);
                // 源窗口解算所需的全部宿主读数，逐 item 冻结一份。媒体总长不在其中：
                // 它按 clip 查（见下面的 `media_by_item` / `media_by_source`）。
                let host = active.map(|take| HostTakeFacts {
                    start_offset_sec: take.geometry.source_start_sec,
                    item_length_sec: take.geometry.duration_sec,
                    play_rate_signed: take.geometry.play_rate_signed,
                    section: take.geometry.section,
                });
                (
                    item.geometry.item_id.clone(),
                    HostItemFacts {
                        reversed,
                        loop_source: geometry.loop_source,
                        host,
                    },
                )
            })
            .collect();
        // 【唯一投影】方向 / 循环源 / 声道模式 / 倍率与位置一样由 `host::facts` 写；
        // 本函数只补它拿不到的那一半：倒放的镜像坐标复原（需要媒体总时长）。
        let host_facts =
            crate::host::facts::HostFacts::from_tracks(self.ui_tracks_snapshot().values());
        for clip in &mut timeline.clips {
            // 【为什么按后缀取键】编辑器时间线的 id 带 GUI namespace 前缀，
            // `strip_prefix("ara-item-")` 在它上面恒为 `None` ⇒ 整条投影静默空转
            // （见 `host_item_guid` 的说明）。
            let Some(guid) = guid_of(&clip.id) else {
                continue;
            };
            let Some(item_facts) = facts.get(&guid) else {
                continue;
            };
            host_facts.project(clip, &guid, crate::host::facts::ProjectScope::Render);
            // 【倒放的镜像坐标复原】ARA 报的 region 时间是**已镜像坐标**（真机实测）：
            // 倒放 take 的 `D_STARTOFFS` 是
            // `源长 − 正向起点 − 跨度`，而内核的倒放消费窗口
            // （`clip_playback_window_sec`）要的是**正向**窗口的终点 —— 直接用 ARA
            // 的区间会让内核二次镜像 = 又变正放。
            //
            // 【为什么调共享解算而不是就地再写一遍】这段数学必须与独立 App 的
            // `.rpp` 导入**逐位一致**（否则同一个工程两个前端听感不同）。解算收口在
            // `hifishifter_kernel::take_geometry`，本处只负责喂宿主读数。
            // 它由宿主事实直接推导，**幂等**（不读入参 clip 的当前窗口），因此重认领/
            // 重建不会累积镜像。
            // 【只有一个来源】宿主读数（解算已修好倒放的镜像翻转、Loop 的回绕锚点、
            // SECTION 的边界）。此前还有第二条路：已确认分割的条目从**左段**窗口按播放
            // 轴切出来（`SplitWindows`），理由是"右半段的 D_STARTOFFS 在分割瞬间不可信"。
            // 那条路在本轮删除 —— 它只在"宿主读数不可信"这个前提成立时才必要，而真机
            // 日志里 `derived` 与 `host` 的差异从来只在**起点**（终点恒等），说明宿主
            // 读数本身是自洽的，不一致的是我们自己的镜像约定。多一条推导就多一处
            // 需要与宿主对齐的数学，而它换来的只是"右半段看起来对了两轮"。
            let by_source = clip
                .active_take()
                .source_path
                .as_deref()
                .and_then(|source| media_by_source.get(source).copied());
            let media =
                reversed_media_duration(media_by_item.get(&guid).copied().or(by_source), clip);
            let host_window = item_facts.host.as_ref().and_then(|host| {
                host.to_geometry(media, item_facts.reversed, item_facts.loop_source)
                    .forward_source_window()
            });
            // 【读→写→读：读数只在**读**这一侧成立】镜像轴属于宿主的约定，而仓库里没有
            // 任何一处能证明 REAPER 用的是哪一条。把"宿主给的 soffs 经解算再折回去必须
            // 回到原值"变成一行运行时读数：残差为 0 ⇒ 约定正确；不为 0 ⇒ 约定反了，
            // 而日志直接给出残差、用到的轴与正向终点 —— 真机日志因此能定死这件事。
            //
            // 【为什么在这里而不是写回时】写回时窗口**本来就变了**，残差非零是正常的。
            // 这条不变量说的是"同一份宿主读数进出解算一圈不变"，那是读路径的性质。
            if let (Some(host), Some(window)) = (item_facts.host.as_ref(), host_window) {
                if item_facts.reversed {
                    let axis =
                        hifishifter_kernel::take_geometry::take_axis_sec(host.section, media, None);
                    let residual = hifishifter_kernel::take_geometry::roundtrip_residual(
                        window,
                        axis,
                        host.start_offset_sec,
                    );
                    if residual.is_some_and(|residual| residual.abs() > 1e-6) {
                        hifishifter_kernel::log_limiter::emit_limited_key(
                            log::Level::Warn,
                            "ara.reversed-roundtrip",
                            format_args!(
                                "[ara] reversed round-trip residual {:.9}s for item {guid}: \
                                 host soffs={:.6} axis={:?} forward=[{:.6},{:.6}]; the host and \
                                 the plugin disagree about the mirror convention",
                                residual.unwrap_or(0.),
                                host.start_offset_sec,
                                axis,
                                window.start(),
                                window.end(),
                            ),
                        );
                    }
                }
            }
            let window = host_window;
            if let Some(window) = window {
                clip.source_start_sec = window.start();
                clip.source_end_sec = window.end();
                // 窗口只写 **active take**（或全部，当 active 身份不可解析时）：
                // 多 take item 里各 take 的源窗口本可不同，把 active 的窗口盖到
                // 全部 take 上会污染 inactive take 的几何 —— 用户切过去时看到的是
                // 上一个 take 的窗口。
                for take in active_takes_of(clip) {
                    take.source_start_sec = window.start();
                    take.source_end_sec = window.end();
                }
            } else if clip.reversed {
                hifishifter_kernel::log_limiter::emit_limited_key(
                    log::Level::Warn,
                    "ara.reversed-window",
                    format_args!(
                        "[ara] reversed item {guid} has no active take geometry; the clip \
                         keeps the host's mirrored coordinates and will render shifted"
                    ),
                );
            }
        }
    }

    /// 把宿主清单里的 **item 几何**（位置 / 长度）投影到一条时间线的 clip 上。
    ///
    /// 【为什么需要它：这是"移动 item 之后声音不动"的直接成因】编辑器看到的片段位置
    /// 来自 REAPER 清单（`present_host_inventory` 把 `D_POSITION / D_LENGTH` 写进
    /// clip），而渲染输入读的是 `document.timeline`（ARA 映射产物）—— 后者只在
    /// `remap_and_log` 收口时重建。**移动 item 不保证产生收口**，于是 GUI 动了、渲染
    /// 没动、声音也没动；分割必然 destroy+create ⇒ 收口一次 ⇒ "分割之后才对"。
    ///
    /// 【为什么放在渲染输入之前】它必须与 GUI 读的是**同一份**清单。两份几何是这条
    /// 缺陷的根，收口到同一份投影是唯一的正解（方案 §3.2.1 的 `HostFacts::project`
    /// 的最小落地：清单侧先做，ARA 侧仍由 `remap_and_log` 供值）。
    ///
    /// 返回被改动的 clip 条数。
    pub(crate) fn project_host_item_geometry_locked(&self, timeline: &mut TimelineState) -> usize {
        // 【只有一个投影】见 `host::facts`：位置 / 长度 / 倍率 / 方向 / 循环 / 声道 /
        // 静音 / 增益由同一个函数写。此前这里只写 (start, length)，倍率永远停在
        // ARA 映射那一刻的值 —— 而倍率是原线布局键与渲染 F0 映射的成员。
        let facts = crate::host::facts::HostFacts::from_tracks(self.ui_tracks_snapshot().values());
        if facts.is_empty() {
            return 0;
        }
        let mut changed = 0_usize;
        for clip in &mut timeline.clips {
            // 【必须拿走一份拥有所有权的 GUID】`host_item_guid` 借的是 `clip.id`，
            // 而下一句要可变借用整个 clip。
            let Some(guid) = host_item_guid(&clip.id).map(str::to_owned) else {
                continue;
            };
            let report = facts.project(clip, &guid, crate::host::facts::ProjectScope::Render);
            if report.changed {
                changed += 1;
            }
        }
        changed
    }
    /// 有效item静音按同文档唯一region身份投影；不把它存成HFS自己的可写轨道状态。
    pub(crate) fn project_host_mutes_locked(&self, timeline: &mut TimelineState) {
        let identities = self.clip_ids.lock_or_recover();
        for owner in self.renderer_owners() {
            for bound in owner.host_geometries_locked(self) {
                let Some(id) = identities.get(&bound.region_key) else {
                    continue;
                };
                if let Some(clip) = timeline.clips.iter_mut().find(|clip| &clip.id == id) {
                    crate::host::facts::write_mute(clip, bound.geometry.muted);
                }
            }
        }
    }
    /// 插件自有的音阶投影：把 `PluginMusicalContext` 播种到时间线上。
    ///
    /// 【为什么必须每次重建后做】`ara::mapping::ara_document_to_timeline` 只从
    /// tracks/clips/bpm/project_sec 重建 `TimelineState`，`project_scale_notes` 与
    /// `tempo_map` 都不在其中 —— 不播种就等于"用户选了 Gb、内核按 C 渲染"，
    /// 且渲染缓存键（`scale-signature`）也一起错。这与
    /// [`Self::project_host_mutes_locked`] 是同一条纪律：**插件自有的、会影响渲染的
    /// 状态，每次重建后重新投影，而不是指望它留在时间线上**。
    ///
    /// 【为什么用缓存】本函数在每次 `workspace_timeline_locked` 里跑（渲染与 GUI
    /// 两条路径都经过它），而 `settings()` 会克隆整份 `UiSettings`。命中缓存时
    /// 只付一次原子读 + 一次互斥。
    pub(crate) fn project_plugin_musical_context_locked(
        &self,
        timeline: &mut TimelineState,
        plugin_tempo_map: Option<&[hifishifter_kernel::state::TempoPointData]>,
    ) {
        let host_tempo_map = self.effective_host_tempo_map();
        // 【为什么由调用方传入 EditState 的 tempo map】宿主没有 tempo map 时（TempoAuthority::
        // PluginOwned）用户编辑的 BPM / 拍号存在文档级 EditState 里；它是投影的输入。
        // 【为什么不在本函数里取 edits 锁】文档锁序是 `transaction → edits → timeline`，
        // 而 `workspace_view` / `workspace_snapshot` / `workspace_projection_locked` 都
        // 已经持有 `edits` 再调进来 —— 这里再取一次同一把非重入锁就是自死锁。
        let plugin_tempo_map =
            plugin_tempo_map.map(<[hifishifter_kernel::state::TempoPointData]>::to_vec);
        let key = crate::render::document::MusicalProjectionKey::new(
            crate::settings_store::revision(),
            *self.host_meter.lock_or_recover(),
            host_tempo_map.clone(),
            plugin_tempo_map.clone(),
        );
        let mut cache = self.musical_projection.lock_or_recover();
        if cache.as_ref().is_none_or(|(cached, _)| *cached != key) {
            let musical = crate::settings_store::settings().plugin_musical_context;
            let meter = *self.host_meter.lock_or_recover();
            let (project_scale_notes, _) = hifishifter_kernel::state::plugin_musical_projection(
                &musical,
                meter.bpm,
                meter.numerator,
                meter.denominator,
            );
            let base_scale = hifishifter_kernel::state::TempoScaleData {
                key: hifishifter_kernel::state::key_for_scale_notes(&project_scale_notes),
                name: None,
                notes: Some(project_scale_notes.clone()),
            };
            // 一条纯函数：宿主 map（有则用）→ 插件 map → 音阶点 → 确定性 Tempo Map。
            let tempo_map = hifishifter_kernel::state::compose_plugin_tempo_map(
                host_tempo_map.as_ref(),
                plugin_tempo_map.as_deref(),
                &musical.scale_points,
                &base_scale,
                meter.bpm,
                meter.numerator,
                meter.denominator,
            );
            *cache = Some((
                key,
                crate::render::document::PluginMusicalProjection {
                    project_scale_notes,
                    tempo_map,
                },
            ));
        }
        if let Some((_, projection)) = cache.as_ref() {
            timeline.project_scale_notes = projection.project_scale_notes.clone();
            timeline.tempo_map = projection.tempo_map.clone();
        }
    }
    /// 无PCM复制或host getter，pending曲线也可独立更新可见宿主fade。
    ///
    /// 【为什么不再克隆整份工作区时间线】见 [`FadeProjection`]：这一轮只交出「宿主
    /// 几何确实说得出来」的那几条，所以不需要 `workspace_timeline_locked()` —— 它会把
    /// 全部 clip / take / 参数整份克隆一遍，只为拷十二个浮点数，而且那份克隆的淡变值
    /// 在装配重跑之后还是 0。
    pub(crate) fn ui_fade_projection(&self) -> Result<FadeProjection, String> {
        let _transaction = self
            .transaction
            .lock_or_recover_named(DOCUMENT_TRANSACTION, crate::sync::LockRank::Transaction);
        if !self.is_alive() {
            return Err(crate::editor::errors::DOCUMENT_CLOSED.error());
        }
        let fades = self
            .edits
            .lock_or_recover_ranked(crate::sync::LockRank::Edits)
            .fades
            .clone();
        Ok(self.project_ui_fades_locked(&fades))
    }
    /// 非实时短事务读取完整授权scope；零分配只能返回零区域，不能等同全文档。
    // 非实时诊断入口，保留供授权范围核对。
    #[cfg(test)]
    pub(crate) fn workspace_scope(&self) -> Result<WorkspaceScope, String> {
        let _transaction = self
            .transaction
            .lock_or_recover_named(DOCUMENT_TRANSACTION, crate::sync::LockRank::Transaction);
        self.workspace_scope_locked()
    }
    /// 调用方已持transaction；真实model-ref所有权再次校验，拒绝跨文档或已销毁区域。
    pub(crate) fn workspace_scope_locked(&self) -> Result<WorkspaceScope, String> {
        if !self.is_alive() {
            return Err(crate::editor::errors::DOCUMENT_CLOSED.error());
        }
        let mut regions = BTreeSet::new();
        let mut derived = false;
        for owner in self.renderer_owners() {
            // 【T1：走同一个判据，并允许文档级派生】本函数的结果是**本文档全部 owner
            // 的并集**（工作区要显示整份工程），因此"本实例还没被告知分配"在这里
            // 完全可以用文档级的 `sequence_regions` 补上 —— 补出来的并集正是它要的。
            //
            // 【为什么不再用 `assigned_regions()`】那条路径是**逐实例**语义（渲染输入
            // 只许渲染自己那一份），且此前用整批 `resolve`：一条陈旧 key 就让整份
            // 工作区为空 ⇒ `ensure_loaded` 整份 Err ⇒ 界面回落到只有宿主清单占位的
            // 降级视图（"所有 Clip 都在等宿主音频"）。
            let scope = owner
                .assigned_scope(self, None, true)
                .map_err(|e| e.to_string())?;
            derived |= scope.source == crate::render::extension::ScopeSource::DocumentDerived;
            regions.extend(scope.keys);
        }
        if derived {
            // 这是**正常**的兜底（REAPER 的 `[editor, view]` 形态下常常没有渲染器分配）。
            // 【为什么必须限流】它挂在工作区刷新路径上：真机 52 个实例时每秒近千次，
            // 单这一句就能在十几秒内把 8 MiB 的轮转额度冲掉 —— 那不是"跟踪信息"，
            // 而是把真正的事故信号挤出去的噪声。键是常量，稳态下每 10 秒最多一行。
            // 【文案在**确认要输出之后**才构造】这条路径每秒被调近千次，限流只抑制输出、
            // 不抑制参数构造；`emit_limited_lazy` 把"要不要写"与"写什么"分开，被抑制的
            // 那一千次连一个 `Arguments` 都不产生。
            let region_count = regions.len();
            hifishifter_kernel::log_limiter::emit_limited_lazy(
                log::Level::Debug,
                "ara.workspace.document-derived",
                || {
                    format!(
                        "[ara] no renderer assignment this round; the workspace scope was derived \
                         from the document's region sequences ({region_count} region(s))"
                    )
                },
            );
        }
        if !regions.is_empty() {
            // 【为什么逐条过滤而不是整批 `resolve`】`resolve` 是**整批**语义：一批里只要
            // 有一条 key 未登记（已销毁、或宿主在 `addPlaybackRegion` 里把**已销毁父段的
            // key** 一并重发），整批就返回 `Err` ⇒ 工作区时间线整份失败 ⇒ 界面一条片段都
            // 不更新。写路径（`extension.rs` 的分配观察器）早已改成逐条 `owner_of`，
            // 读路径必须同口径，否则同一次分割在两处得到不同结论。
            let owners = region_owners().lock_or_recover();
            let mut dropped = 0_usize;
            regions.retain(|key| match owners.owner_of(*key) {
                Some(document) if document == self.id => true,
                Some(_) => {
                    dropped += 1;
                    false
                }
                None => {
                    dropped += 1;
                    false
                }
            });
            drop(owners);
            if dropped > 0 {
                hifishifter_kernel::log_limiter::emit_limited_key(
                    log::Level::Warn,
                    "ara.workspace.scope-dropped",
                    format_args!(
                        "[ara] {dropped} assigned region key(s) are not owned by this document \
                         (destroyed, or re-sent by the host after a split); the rest of the \
                         workspace scope is unaffected"
                    ),
                );
            }
        }
        Ok(WorkspaceScope { regions })
    }
    /// 原GUI的多轨快照只扩展查看/编辑范围，不更改任何播放renderer的混音归属。
    pub fn workspace_timeline(&self) -> Result<TimelineState, String> {
        let _transaction = self
            .transaction
            .lock_or_recover_named(DOCUMENT_TRANSACTION, crate::sync::LockRank::Transaction);
        self.workspace_timeline_locked()
    }
    pub(crate) fn workspace_timeline_locked(&self) -> Result<TimelineState, String> {
        // 调用方未持 `edits`：自己读一次插件自管 tempo map 再进合成。
        let plugin_tempo_map = self
            .edits
            .lock_or_recover_ranked(crate::sync::LockRank::Edits)
            .tempo_map
            .clone();
        self.workspace_timeline_locked_with(plugin_tempo_map.as_deref())
    }

    /// 工作区时间线（调用方**已经持有 `edits`** 时用）：由调用方传入
    /// `edits.tempo_map`。
    ///
    /// 【为什么必须由调用方传】文档锁序是 `transaction → edits → timeline`；
    /// `workspace_view` / `workspace_snapshot` / `workspace_projection_locked` 在
    /// 持有 `edits` 的状态下调进来，本函数若再取一次 `edits`（非重入锁）就是自死锁。
    pub(crate) fn workspace_timeline_locked_with(
        &self,
        plugin_tempo_map: Option<&[hifishifter_kernel::state::TempoPointData]>,
    ) -> Result<TimelineState, String> {
        let scope = self.workspace_scope_locked()?;
        let mut invalid_keys = 0_usize;
        let clips = scope
            .regions
            .iter()
            // 身份缺席时按 region key 派生（见 `clip_id_for`）：工作区投影跑在
            // region 分配之后、`clip_ids` 重算之前的窗口里，那不是致命错误。
            //
            // 【为什么 key==0 也只跳过】`clip_id_for` 只对 key==0 返回 `None`（那是
            // 无效键，`region_owners` 也拒它）。此前这里的 `ok_or(...)?` + `collect::<Result>()`
            // 会让**一个无效键**把整份工作区时间线打失败 ⇒ 界面一条片段都不更新。
            // 逐条过滤：无效键的那条 region 本次不进工作区，其余照常。
            .filter_map(|key| match self.clip_id_for(*key) {
                Some(id) => Some(id),
                None => {
                    invalid_keys += 1;
                    None
                }
            })
            .collect::<BTreeSet<_>>();
        if invalid_keys > 0 {
            hifishifter_kernel::log_limiter::emit_limited_key(
                log::Level::Warn,
                "ara.workspace.invalid-region-key",
                format_args!(
                    "[ara] {invalid_keys} assigned region(s) have no usable key this round; \
                     they are omitted from the workspace timeline"
                ),
            );
        }
        let mut timeline = self
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .clone()
            .ok_or("host timeline unavailable")?;
        // MIDI item 没有 ARA region，但仍必须出现在工作区时间线里；它是
        // 宿主 item 图的合法成员，不是第二套 clip。
        timeline.clips.retain(|clip| {
            clips.contains(&clip.id) || clip.takes.iter().any(|take| take.midi_take.is_some())
        });
        // 【一个 id 只允许一条 clip —— 渲染侧同样要归并】
        //
        // 两个 region 认领同一个 item 时，`clip_ids` 把两个 key 都映到**同一个** id，
        // 于是 `clips` 集合里只有一个元素，而上面那条 `retain` 会把**两条** clip 都
        // 留下。界面上（`present_host_inventory`）它们已被归并成一条，渲染侧却会
        // 把同一段素材渲染两遍 —— 听到的是 +6 dB 的叠加，看到的是一条片段。
        //
        // 保留"有源"的那一条：没有源的那条渲染出来必然是静音，留着只会盖住有源的。
        {
            // 先算出"每个 id 该留哪一条"，再一次性过滤。**不能**在 retain 里读
            // `timeline.clips`（它在 retain 期间被可变借用），所以判据必须提前冻结成
            // 一张 (id → 索引) 表。
            let mut best: std::collections::BTreeMap<String, usize> =
                std::collections::BTreeMap::new();
            for (index, clip) in timeline.clips.iter().enumerate() {
                let better = match best.get(&clip.id) {
                    None => true,
                    // 已有的那条没源、而这条有 ⇒ 换成这条。
                    Some(previous) => {
                        timeline.clips[*previous].source_path.is_none()
                            && clip.source_path.is_some()
                    }
                };
                if better {
                    best.insert(clip.id.clone(), index);
                }
            }
            let dropped = timeline.clips.len() - best.len();
            if dropped > 0 {
                let mut index = 0_usize;
                timeline.clips.retain(|clip| {
                    let keep = best.get(&clip.id) == Some(&index);
                    index += 1;
                    keep
                });
                hifishifter_kernel::log_limiter::emit_limited_key(
                    log::Level::Warn,
                    "ara.render.duplicate-clip",
                    format_args!(
                        "[ara] render timeline dropped {dropped} duplicate clip(s): one host item \
                         must render exactly once"
                    ),
                );
            }
        }
        // 宿主 MIDI item 是时间线的一等层：音频 retain 之后叠加，供 MIDI 试听与
        // 状态呈现；音频渲染按「没有 PCM」自然跳过。
        self.present_host_midi_locked(&mut timeline, "");
        {
            let local = self.local_timeline_cache.lock_or_recover().clone();
            let mut origins = crate::editor::origins::TimelineOrigins::default();
            crate::editor::local_timeline::present_local_layer(
                &mut timeline,
                &local,
                "",
                &mut origins,
            );
        }
        // 分割派生：右半段的授权媒体借自父段。**渲染路径**过去没有这一步，于是界面显示
        // 正常、渲染出来的右半段却是无源静音（见 `derive_split_media`）。
        {
            let lineage = self.split_media_from.lock_or_recover().clone();
            derive_split_media(&mut timeline, &lineage, &|id: &str| id.to_owned());
        }
        self.project_host_mutes_locked(&mut timeline);
        self.project_host_take_facts_locked(&mut timeline);
        self.project_plugin_musical_context_locked(&mut timeline, plugin_tempo_map);
        // 有效宿主 map 的 0 位置点是 BPM / 拍号的权威；不能停在上一轮 timeline 或播放头单点。
        if let Some(map) = self.effective_host_tempo_map() {
            if let Some(bpm) = map.bpm_at(0.0).filter(|bpm| bpm.is_finite() && *bpm > 0.0) {
                timeline.bpm = bpm.clamp(10.0, 960.0);
            }
        }
        let mut tracks = timeline
            .clips
            .iter()
            .map(|clip| clip.track_id.clone())
            .collect::<BTreeSet<_>>();
        for track in self.ui_tracks_snapshot().values() {
            if timeline.tracks.iter().any(|t| t.id == track.id) {
                tracks.insert(track.id.clone());
            }
        }
        // 原GUI分组根需要保留，父链只沿实际宿主图，未知/循环不能创建虚构轨道。
        for id in tracks.clone() {
            let mut current = id;
            let mut visited = BTreeSet::new();
            while visited.insert(current.clone()) {
                // 【为什么这里不再用 ? 传播】"轨道身份缺失"曾经是一个**致命**错误：
                // 只要有一条 clip 指向的轨不在表里，整份工作区时间线就打不开 —— 而
                // 那是 MIDI item 的常态（它们没有 ARA region，轨道行只能由装配器补位）。
                // 装配器现在保证"每条 clip 都有轨"，这里退化成**逐条**防御：真的缺了
                // 就停在这一层，并在下面把指向空轨的 clip 滤掉，其余轨道照常呈现。
                let Some(track) = timeline.tracks.iter().find(|track| track.id == current) else {
                    hifishifter_kernel::log_limiter::emit_limited_key(
                        log::Level::Warn,
                        "ara.workspace.track-identity-missing",
                        format_args!(
                            "[ara] workspace clip references a track that does not exist: {current}"
                        ),
                    );
                    break;
                };
                let Some(parent) = &track.parent_id else {
                    break;
                };
                tracks.insert(parent.clone());
                current = parent.clone();
            }
            if timeline
                .tracks
                .iter()
                .find(|track| track.id == current)
                .is_some_and(|track| track.parent_id.is_some())
            {
                return Err("workspace track parent cycle".into());
            }
        }
        // 【为什么留一行日志】"旧轨在第 2 次分割时才消失"曾是用户报障的一部分：
        // 一条 ARA 轨既没有 clip、也不在宿主清单里，它被丢掉本身是对的，但没有任何
        // 痕迹能回答"它是什么时候、为什么消失的"。限流日志让这条时序可归因。
        let dropped: Vec<String> = timeline
            .tracks
            .iter()
            .filter(|track| !tracks.contains(&track.id))
            .map(|track| track.id.clone())
            .collect();
        if !dropped.is_empty() {
            // 【为什么这条是 Warn】把一条轨道从工作区里**丢掉**是用户可见的数据消失
            // （「我的 Clip 不见了」）。它不是跟踪信息，必须在默认级别下可见；限流
            // 只压重复，不压信号。
            hifishifter_kernel::log_limiter::emit_limited_key(
                log::Level::Warn,
                "ara.workspace.track-dropped",
                format_args!(
                    "[ara] dropping {} track(s) with no clip and no host entry: {}",
                    dropped.len(),
                    dropped.join(",")
                ),
            );
        }
        // 【clip 与轨必须同时成立】上面的父链求解已经确定了"存在的轨"集合；任何
        // 指向不存在轨道的 clip 都只能是一条**无主**残留（装配器已保证新产物不会
        // 出现这种形状），留着它会让画布上的片段既选不中也拖不动。
        let before_clips = timeline.clips.len();
        timeline
            .clips
            .retain(|clip| tracks.contains(&clip.track_id));
        if timeline.clips.len() != before_clips {
            hifishifter_kernel::log_limiter::emit_limited_key(
                log::Level::Warn,
                "ara.workspace.orphan-clip",
                format_args!(
                    "[ara] dropped {} workspace clip(s) whose track does not exist",
                    before_clips - timeline.clips.len()
                ),
            );
        }
        timeline.tracks.retain(|track| tracks.contains(&track.id));
        timeline
            .params_by_root_track
            .retain(|id, _| tracks.contains(id));
        if !timeline
            .selected_track_id
            .as_ref()
            .is_some_and(|id| tracks.contains(id))
        {
            timeline.selected_track_id = timeline.tracks.first().map(|track| track.id.clone());
        }
        if !timeline
            .selected_clip_id
            .as_ref()
            .is_some_and(|id| clips.contains(id))
        {
            timeline.selected_clip_id = timeline.clips.first().map(|clip| clip.id.clone());
        }
        if let Some(tempo) = self.clock.tempo() {
            timeline.bpm = tempo;
        }
        Ok(timeline)
    }
}

/// 从 clip id 取回宿主 item GUID（`ara-item-{guid}` 的 `{guid}` 部分）。
///
/// 【为什么不能用 `strip_prefix("ara-item-")`】同一个插件里有**两种** clip id：
///
/// - **渲染时间线**（`document.timeline`）上是原生 `ara-item-{guid}`；
/// - **编辑器时间线**（`EditorSession::timeline`）上带 GUI namespace 前缀
///   `hfs-ui-{pid}-{n}-ara-item-{guid}`（见 `EditorSession::rewrite_ids`）。
///
/// 事实投影、媒体时长索引都按这个后缀取宿主身份。只认前缀的写法在编辑器路径上
/// **静默空转**（返回 `None` ⇒ 整条 clip 被跳过），于是"界面上倒放窗口是镜像、
/// 声音却是对的"—— 这正是用户报障的"倒放 Offset 逻辑不对"的根因之一。
/// 按**后缀**取键，两种 id 都能命中。
pub(crate) fn host_item_guid(clip_id: &str) -> Option<&str> {
    const ITEM_TAG: &str = "ara-item-";
    clip_id
        .rfind(ITEM_TAG)
        .map(|index| &clip_id[index + ITEM_TAG.len()..])
}

/// 从 clip id 取回 ARA region key（`ara-region-{key}` 的 `{key}` 部分）。
///
/// 与 [`host_item_guid`] 同一手法（按后缀取键），因此编辑器时间线的命名空间前缀
/// 不影响它。
pub(crate) fn region_key_of(clip_id: &str) -> Option<u64> {
    const REGION_TAG: &str = "ara-region-";
    clip_id
        .rfind(REGION_TAG)
        .and_then(|index| clip_id[index + REGION_TAG.len()..].parse().ok())
}

/// 一条呈现 clip 对应的**宿主实体**。
///
/// 【为什么需要"身份"而不是"id 相等"】"同一个宿主 item 被画成两条 clip"正是因为
/// 两条 clip 的 id **不相等**却指向同一个 item：一条是映射层按 region key 派生的
/// `ara-region-{key}`，另一条是清单侧按宿主 GUID 造的 `ara-item-{guid}`。
/// `region_items` 就是连接两者的那条边 —— 所以身份必须是**解析**出来的。
///
/// 【为什么是枚举而不是字符串】两种形态的**具体程度**不同：`Item` 是宿主保证跨会话
/// 稳定的身份，`Region` 只在本次会话内有效。把它们压成同一个字符串空间，就再也
/// 表达不了"折叠时优先保留哪一个"。
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub(crate) enum HostIdentity {
    /// 宿主 item（GUID）。**最具体**的一种。
    Item(String),
    /// 只有 ARA region key（还没认领到 item）。
    Region(u64),
}

/// 呈现 id → 宿主实体；认不出时 `None`。
///
/// 【为什么要传 `region_items` 而不是自己去取锁】本函数被三处调用，其中两处**已经**
/// 持有那张表的锁（折叠与保留都在同一个函数里）。再取一次是自锁死。
fn present_identity(
    clip_id: &str,
    region_items: &std::collections::HashMap<u64, String>,
) -> Option<HostIdentity> {
    if let Some(guid) = host_item_guid(clip_id) {
        return Some(HostIdentity::Item(guid.to_owned()));
    }
    let key = region_key_of(clip_id)?;
    // 已知的 region→item 边：这是**同一个东西的另一个名字**，必须归并。
    match region_items.get(&key) {
        Some(guid) => Some(HostIdentity::Item(guid.clone())),
        None => Some(HostIdentity::Region(key)),
    }
}

/// clip 的 **active take**；active 身份解析不出来时退回**全部** take。
///
/// 【为什么需要它】多 take item 里各 take 的源窗口/方向本可不同，把 active take 的
/// 事实盖到其它 take 上会污染它们的几何。但 `normalize_takes()` 只从 active take
/// 物化扁平字段 —— 所以**必须**保证 active take 拿到事实；身份不可解析时宁可写全部，
/// 也不能漏掉它。
fn active_takes_of(
    clip: &mut hifishifter_kernel::state::Clip,
) -> impl Iterator<Item = &mut hifishifter_kernel::state::ClipTake> {
    let wanted = clip
        .active_take_id
        .clone()
        .filter(|id| clip.takes.iter().any(|take| &take.id == id));
    let all = wanted.is_none();
    clip.takes
        .iter_mut()
        .filter(move |take| all || wanted.as_ref().is_some_and(|id| &take.id == id))
}

/// 倒放镜像复原要用的**媒体总时长**（秒）。
///
/// 【为什么优先 ARA 源时长而不是 clip 自带字段】`clip.duration_sec` /
/// `duration_frames` / `source_sample_rate` 只在 `sync_host_takes` 搬媒体身份时才写入，
/// 也就是**要求该片段已被 ARA 授权 PCM**。而分割瞬间两半都没有自己的 region ——
/// 于是三个字段全空 ⇒ 复原返回 `None` ⇒ 保留宿主镜像坐标 ⇒ 内核再取一次镜像 =
/// 内容偏移/变正放（用户报障：分割含倒放 Take 的 Item 后偏移）。
/// ARA 的 `AudioSource.durationSeconds` 在映射阶段就存在，与授权无关，因此优先用它。
fn reversed_media_duration(
    ara_source_duration: Option<f64>,
    clip: &hifishifter_kernel::state::Clip,
) -> Option<f64> {
    ara_source_duration
        .filter(|duration| duration.is_finite() && *duration > 0.0)
        .or_else(|| hifishifter_kernel::state::clip_source_media_duration_sec(clip))
}

/// 从 ARA 映射产物里取"媒体总时长"的两份索引。
///
/// 返回 `(按 item GUID, 按音频源 persistent id)`。
///
/// 【为什么两份都要】item GUID 是 `present_host_inventory` 建立的身份，**只在 region
/// 被认领进 `region_items` 之后**才出现在 clip id 上；而音频源 id（`take.source_path`，
/// 即 ARA 的 `AudioSource.persistentID`）在映射阶段就写好了，与认领、授权都无关。
/// 宿主分割的瞬间两个新 region 都还没有 item GUID —— 只按 GUID 索引会让倒放的镜像
/// 复原取不到媒体总长，clip 保留宿主镜像坐标、内核再镜像一次，内容整体偏移
/// （用户报障："分割含倒放 Take 的 Item 时 Take 的偏移计算有误"）。
fn media_duration_indexes(
    mapped: &TimelineState,
) -> (
    std::collections::HashMap<String, f64>,
    std::collections::HashMap<String, f64>,
) {
    let mut by_item = std::collections::HashMap::new();
    let mut by_source = std::collections::HashMap::new();
    for clip in &mapped.clips {
        let Some(duration) = clip.active_take().duration_sec else {
            continue;
        };
        if !(duration.is_finite() && duration > 0.0) {
            continue;
        }
        if let Some(guid) = host_item_guid(&clip.id) {
            by_item.insert(guid.to_owned(), duration);
        }
        if let Some(source) = clip.active_take().source_path.as_deref() {
            if !source.is_empty() {
                by_source.entry(source.to_owned()).or_insert(duration);
            }
        }
    }
    (by_item, by_source)
}

/// 一个 item 的宿主事实快照（源窗口解算与方向投影的输入）。
///
/// 【为什么逐 item 冻结而不是每次现读宿主】`project_host_take_facts_locked` 在
/// 渲染与 GUI 两条路径上都跑，逐 clip 再调宿主 API 会把一次投影变成 N 次跨 FFI
/// 查询。清单快照本来就是"一次枚举、多处消费"。
struct HostItemFacts {
    reversed: bool,
    loop_source: bool,
    /// active take 的读数；缺 active take 时为 `None`（此时无法解算窗口）。
    host: Option<HostTakeFacts>,
}

/// active take 上"解算源窗口"所需的宿主读数。
#[derive(Clone, Copy)]
struct HostTakeFacts {
    /// `D_STARTOFFS`（倒放时是**镜像**量，见 `take_geometry` 模块文档）。
    start_offset_sec: f64,
    /// `D_LENGTH`（item 长度，秒）。
    item_length_sec: f64,
    /// `D_PLAYRATE`，**保留符号**（负号是倒放的来源之一）。
    play_rate_signed: f64,
    /// `PCM_Source_GetSectionInfo` 给出的 SECTION 边界。
    section: Option<hifishifter_kernel::take_geometry::SourceSection>,
}

impl HostTakeFacts {
    fn to_geometry(
        self,
        media_duration_sec: Option<f64>,
        reversed: bool,
        loop_enabled: bool,
    ) -> hifishifter_kernel::take_geometry::TakeGeometry {
        hifishifter_kernel::take_geometry::TakeGeometry {
            start_offset_sec: self.start_offset_sec,
            item_length_sec: self.item_length_sec,
            play_rate_signed: self.play_rate_signed,
            media_duration_sec,
            section: self.section,
            // 【方向来自宿主清单】`UiTake.reversed` 是宿主读数，读不到时上游已落成
            // `false`（见 `take_direction_facts` 的读数）。这里如实传 `Some`，
            // 让内核的分支与宿主口径一致。
            reversed: Some(reversed),
            loop_enabled,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ara::model::ModelHandle;
    use crate::render::extension::ExtensionOwner;
    use ara2_bridge::core::ApiGeneration;
    use ara2_bridge::plugin::ExtensionRoles;
    use std::sync::Arc;

    /// **回归：载荷里前端读的那一栏（`clip_gain`）必须由宿主投影写出来。**
    ///
    /// 【现场】ARA 里拖 Clip 增益旋钮 / 右键"规格化"：REAPER 的 item 收到了增益，
    /// 插件时间线上的 Clip 却回弹，日志里是 `set_clips_state_bulk` 的
    /// "clip was edited in the host but its ARA geometry has not caught up"。
    /// 根因不是宿主慢，而是**字段选错了**：`display_item_gain` 只写 `gain`
    /// （`skip_serializing`，序列化时根本不出门），载荷里的 `clip_gain` 于是永远是
    /// 旧值 —— 前端按它整份回灌（旋钮 + 波形峰值回弹），完成门也拿它当判据
    /// （写入成功被判失败）。
    #[test]
    fn the_item_gain_the_ui_reads_is_projected_into_the_payload() {
        let host = crate::host::MockHost::new();
        host.enable_media();
        host.clear_markers();
        host.inventory_enabled.set(true);
        let api = Arc::new(host.client());
        let mut geometry = api.ui_track(&|| true).unwrap().items[0].geometry.clone();
        geometry.item_gain = 1.7;
        let mut payload = serde_json::json!({
            "clip_gain": 1.0,
            "gain": 1.0,
            "takes": [{"id": "t1", "gain": 1.0}],
        });
        decorate_item_gain(&mut payload, &geometry);
        assert_eq!(
            payload["clip_gain"],
            serde_json::json!(1.7),
            "前端读的是 clip_gain；漏写它等于让旋钮与波形峰值回弹"
        );
        assert_eq!(
            payload["gain"],
            serde_json::json!(geometry.take_gain),
            "载荷的 gain 是 take 层：写 item 增益会让回执拿它当 take 层期望值报分歧"
        );
        assert_eq!(payload["host_gain"]["item"], serde_json::json!(1.7));
        assert_eq!(
            payload["host_gain"]["take"],
            serde_json::json!(geometry.take_gain),
            "真实 take 音量必须原样保留，不能被 item 增益覆盖"
        );
    }

    /// **回归：两层增益在载荷里各占各的栏，谁也不许顶替谁。**
    ///
    /// 【现场】REAPER ARA 里把 Clip 增益 +12 dB 再归零，日志里恰好两条互为镜像的行：
    /// `gain=4.0 expected 1.0` / `gain=1.0 expected 4.0`。两次写入都没有失败 ——
    /// 是**投影**把 item 增益写进了 take 层（`clip["gain"]` 与每一条 `takes[].gain`），
    /// 于是"载荷里的 take 音量"永远是 item 音量的副本。
    #[test]
    fn the_payload_keeps_the_take_layer_separate_from_the_item_layer() {
        let host = crate::host::MockHost::new();
        host.enable_media();
        host.clear_markers();
        host.inventory_enabled.set(true);
        let api = Arc::new(host.client());
        let mut geometry = api.ui_track(&|| true).unwrap().items[0].geometry.clone();
        geometry.item_gain = 4.0;
        geometry.take_gain = 0.5;
        // take id 在载荷里带命名空间前缀，投影按后缀认领（见 `decorate_item_gain`）。
        let namespaced = format!("hfs-test-take-{}", geometry.take_id);
        let mut payload = serde_json::json!({
            "clip_gain": 1.0,
            "gain": 1.0,
            "takes": [
                {"id": namespaced, "gain": 1.0},
                {"id": "hfs-test-take-sibling", "gain": 0.25},
            ],
        });
        decorate_item_gain(&mut payload, &geometry);
        assert_eq!(
            payload["clip_gain"],
            serde_json::json!(4.0),
            "item 层只写 clip_gain"
        );
        assert_eq!(
            payload["gain"],
            serde_json::json!(0.5),
            "take 层取 g.take_gain，不许拿 item 增益顶上"
        );
        assert_eq!(
            payload["takes"][0]["gain"],
            serde_json::json!(0.5),
            "几何描述的那条 take 必须投影它自己的 D_VOL"
        );
        assert_eq!(
            payload["takes"][1]["gain"],
            serde_json::json!(0.25),
            "别的 take 有自己的音量，不许被同一条几何覆盖"
        );
    }

    /// **回归：认不到 take 时不写 take 层，而不是拿 item 增益顶上。**
    #[test]
    fn a_take_the_geometry_does_not_describe_keeps_its_own_gain() {
        let host = crate::host::MockHost::new();
        host.enable_media();
        host.clear_markers();
        host.inventory_enabled.set(true);
        let api = Arc::new(host.client());
        let mut geometry = api.ui_track(&|| true).unwrap().items[0].geometry.clone();
        geometry.item_gain = 2.0;
        geometry.take_gain = 0.5;
        let mut payload = serde_json::json!({
            "clip_gain": 1.0,
            "gain": 1.0,
            "takes": [{"id": "someone-elses-take", "gain": 0.25}],
        });
        decorate_item_gain(&mut payload, &geometry);
        assert_eq!(payload["takes"][0]["gain"], serde_json::json!(0.25));
    }

    /// **回归：item 增益只写 item 层，绝不写 take 投影。**
    #[test]
    fn item_gain_writes_only_the_item_layer() {
        let mut clip: hifishifter_kernel::state::Clip = serde_json::from_value(serde_json::json!({
            "id": "c1",
            "track_id": "t1",
            "name": "c",
            "start_sec": 0.0,
            "length_sec": 1.0,
            "clip_gain": 1.0,
            "gain": 1.0,
            "takes": [{"id": "k1", "gain": 0.5}],
        }))
        .unwrap();
        clip.normalize_takes();
        crate::host::facts::write_item_gain(&mut clip, 1.7);
        assert!((clip.clip_gain - 1.7).abs() < 1e-6);
        assert!(
            (clip.gain - 0.5).abs() < 1e-6,
            "clip.gain 是 take 投影，不能被 item 增益覆盖"
        );
        assert!((clip.takes[0].gain - 0.5).abs() < 1e-6);
    }

    /// **回归：宿主 take 音量穿过一次 normalize 仍存活。**
    #[test]
    fn a_host_take_volume_survives_a_normalize_roundtrip() {
        let mut clip: hifishifter_kernel::state::Clip = serde_json::from_value(serde_json::json!({
            "id": "c1",
            "track_id": "t1",
            "name": "c",
            "start_sec": 0.0,
            "length_sec": 1.0,
            "clip_gain": 2.0,
            "gain": 1.0,
            "takes": [{"id": "k1", "gain": 0.5}],
        }))
        .unwrap();
        clip.normalize_takes();
        assert!((clip.takes[0].gain - 0.5).abs() < 1e-6);
        assert!((clip.clip_gain - 2.0).abs() < 1e-6);
    }

    #[test]
    fn item_source_snapshot_does_not_hold_items_while_waiting_for_regions() {
        let document = DocumentSession::new(900001);
        let regions = document.regions.lock_or_recover();
        let (tx, rx) = std::sync::mpsc::channel();
        let concurrent = document.clone();
        let reader = std::thread::spawn(move || {
            tx.send(()).unwrap();
            concurrent.item_source_pairs()
        });
        rx.recv().unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(100);
        let mut inversion = false;
        while std::time::Instant::now() < deadline {
            if document.region_items.try_lock().is_err() {
                inversion = true;
                break;
            }
            std::thread::yield_now();
        }
        drop(regions);
        reader.join().unwrap();
        assert!(
            !inversion,
            "item mapping was acquired before the regions snapshot"
        );
        document.close();
    }

    /// **B4：等得再久也仍然是"在等"，不会升级成一句断言了原因的话。**
    ///
    /// 【为什么这条取代了 T14 的两个用例】T14 修的是"曾经有过源的不该走进超时"，
    /// 而超时本身才是病根：它把"我们这一轮没观察到"说成"宿主不会交付了"。那句断言
    /// 在界面上就是"等待宿主提供音频"，于是只要展示侧的身份链断一次，**每一个** clip
    /// 都会被盖上同一句话 —— 用户报的"无论什么情况全部 Clip 都在等"正是它。
    ///
    /// 现在等待没有终态：状态恒为 `pending`，等待时长作为读数（`wait_seconds`）发出。
    /// 走的是**任何宿主都会跑**的那一趟（不需要原生扩展）。
    #[test]
    fn a_clip_that_waits_forever_still_says_it_is_waiting() {
        let document = DocumentSession::new(40_002);
        let mut payload = serde_json::json!({
            "clips": [{"id": "ara-region-12", "track_id": "t",
                       "start_sec": 0.0, "length_sec": 1.0}],
        });
        // 起点早在 60 s 之前：旧实现会在这一轮判成终态。
        document.pending_since.lock_or_recover().insert(
            "ara-region-12".to_owned(),
            std::time::Instant::now() - std::time::Duration::from_secs(60),
        );
        document.decorate_host_media_locked(&mut payload, "");
        let clip = &payload["clips"][0];
        assert_eq!(clip["host_media"], "pending");
        assert!(
            clip.get("host_media_reason").is_none(),
            "等待不得附带原因码：原因码在界面上是一句断言"
        );
        assert_eq!(
            clip["wait_seconds"].as_u64(),
            Some(60),
            "等了多久必须作为读数发出，等待才有上界可言"
        );
    }

    /// 由真实的 `TimelineState::to_payload()` 生成载荷。
    ///
    /// 【为什么必须走真实投影】2026-12-03 删掉 `midi_role` 之后，这里的 fixture 还写着
    /// 旧字段 —— 判据与夹具一起错，门禁一直绿。字段名只能有一个来源：`to_payload()`。
    fn payload_from_clips(clips: serde_json::Value) -> serde_json::Value {
        let mut timeline: hifishifter_kernel::state::TimelineState =
            serde_json::from_value(serde_json::json!({
                "tracks": [{"id": "t", "name": "t", "order": 0}],
                "clips": clips,
                "bpm": 120.0,
                "project_sec": 2.0
            }))
            .unwrap();
        // 反序列化只填 takes；active take 的扁平投影（midi_take_note_count 等）
        // 要过 normalize_takes 才与真实加载后的时间线一致。
        for clip in &mut timeline.clips {
            clip.normalize_takes();
        }
        serde_json::to_value(timeline.to_payload()).unwrap()
    }

    /// 一条**真实** MIDI Take 的 clip 输入（经 `to_payload` 后带 `midi_content_kind`）。
    fn midi_take_clip(id: &str) -> serde_json::Value {
        serde_json::json!({
            "id": id, "track_id": "t", "name": "MIDI",
            "start_sec": 0.0, "length_sec": 1.0,
            "takes": [{
                "id": "take-1",
                "midi_take": {"notes": [], "length_sec": 1.0}
            }]
        })
    }

    /// 一条普通音频 clip 的输入（有源）。
    fn audio_clip(id: &str) -> serde_json::Value {
        serde_json::json!({
            "id": id, "track_id": "t", "name": "audio",
            "start_sec": 1.0, "length_sec": 1.0,
            "source_path": "C:/a.wav"
        })
    }

    /// 一条没有源、也没有 MIDI 内容的 clip 输入（音频占位）。
    fn placeholder_clip(id: &str) -> serde_json::Value {
        serde_json::json!({
            "id": id, "track_id": "t", "name": "placeholder",
            "start_sec": 0.0, "length_sec": 2.0
        })
    }

    /// **MIDI 片段的媒体状态是 `midi_ready`，不是 `ready`。**
    ///
    /// 【为什么这条是回归】两条都"就绪"，但在"要不要取 PCM"上结论**相反**：
    /// `ready` 的读者会去要一份波形，而 MIDI item 在宿主里没有可授权的音频源。
    /// 现场（REAPER 7.8.5，2026-12-01 01:40:39）`media ready=8` 里 7 条是 MIDI，
    /// 日志读起来像"8 条 clip 都有音频"，而实际上只有 1 条有。
    ///
    /// 【为什么载荷从 `to_payload()` 来】判据读 `midi_content_kind`；手写 JSON 会把
    /// 旧字段（`midi_role`）再抄一遍，判据和夹具一起错、测试空转。
    #[test]
    fn midi_clips_report_midi_ready_not_audio_ready() {
        let document = DocumentSession::new(40_003);
        let mut payload = payload_from_clips(serde_json::json!([
            midi_take_clip("ara-region-7"),
            audio_clip("ara-region-8")
        ]));
        assert_eq!(payload["clips"][0]["midi_content_kind"], "midi_take");
        assert!(
            payload["clips"][0].get("midi_role").is_none(),
            "midi_role 模型已在 2026-12-03 删除，载荷里不得再出现"
        );
        document.decorate_host_media_locked(&mut payload, "");
        assert_eq!(
            payload["clips"][0]["host_media"], "midi_ready",
            "MIDI 内容没有音频通路；报 ready 会让调用方去要一份不存在的 PCM"
        );
        assert_eq!(payload["clips"][1]["host_media"], "ready");
        // 等待计时与原因码都不该出现在 MIDI 片段上。
        assert!(payload["clips"][0].get("host_media_reason").is_none());
        assert!(payload["clips"][0].get("wait_seconds").is_none());
        document.close();
    }

    /// **MIDI item 没有 ARA region，但它必须照常出现在工作区里。**
    ///
    /// 【为什么这条是回归】MIDI item 的 clip 只能带宿主清单给的轨道 id
    /// （`host-track-{guid}`），而工作区时间线的轨道行来自 region 侧
    /// （`ara-sequence-*`）。旧实现在父链求解里用 `ok_or("workspace track identity
    /// missing")?` 直接失败 ⇒ **一个 MIDI item 就能让整份工作区时间线打不开**，
    /// 用户看到的是报错 + 所有 Clip 停在占位。
    #[test]
    fn a_midi_item_without_any_region_does_not_break_the_workspace_timeline() {
        let document = DocumentSession::new(40_004);
        *document.timeline.lock_or_recover_ranked(crate::sync::LockRank::Timeline) = Some(
            serde_json::from_value(serde_json::json!({
                "tracks":[{"id":"host-track-{midi}","name":"MIDI","order":0}],
                "clips":[{
                    "id":"ara-item-{midi}", "track_id":"host-track-{midi}", "name":"MIDI",
                    "start_sec":0.0, "length_sec":2.0,
                    "takes":[{"id":"t","midi_take":{"role":"midi_take","notes":[],"length_sec":2.0}}]
                }],
                "bpm":120,"project_sec":2.0
            }))
            .unwrap(),
        );
        let timeline = document
            .workspace_timeline_locked()
            .expect("MIDI item 不得让工作区时间线整体失败");
        assert_eq!(timeline.clips.len(), 1, "MIDI clip 必须仍然可见");
        assert!(
            timeline
                .tracks
                .iter()
                .any(|track| track.id == "host-track-{midi}"),
            "它的轨道必须被呈现出来（否则片段没有落脚处）"
        );
    }

    /// **MIDI 内容不是"在等宿主音频"。**
    ///
    /// 【为什么这条是回归】MIDI item 在宿主里永远没有可授权的音频源，所以
    /// 「缺 source_path」是它的正常形状；旧实现让它走音频占位的 pending 分支，
    /// 界面上每个 MIDI item 都挂着「正在等待宿主完成音频分配」。
    #[test]
    fn a_midi_clip_is_ready_instead_of_waiting_for_host_audio() {
        let document = DocumentSession::new(40_005);
        let mut payload =
            payload_from_clips(serde_json::json!([midi_take_clip("ara-item-{midi}")]));
        document.decorate_host_media_locked(&mut payload, "");
        // 【为什么是 midi_ready 而不是 ready】两者都不是占位，但 `ready` 的读者会去
        // 要一份波形，而 MIDI item 在宿主里没有可授权的音频源（见
        // `midi_clips_report_midi_ready_not_audio_ready`）。
        assert_eq!(
            payload["clips"][0]["host_media"], "midi_ready",
            "MIDI 内容没有音频可等，不得被标成占位，也不得冒充音频就绪"
        );
        assert!(payload["clips"][0].get("wait_seconds").is_none());
    }

    /// **判据是 `midi_content_kind`，不是音符数。**
    ///
    /// 【为什么必须单独钉一条】"0 个音符 ⇒ 空 ⇒ 不是 MIDI"是最容易写出来的错误
    /// 推断：用户删光音符之后那条 take **仍然**是 MIDI take（宿主 `TakeIsMidi`
    /// 为真，见 `host/reaper/midi.rs` 的读回校验），只是内容为空。把判据换成
    /// `midi_take_note_count > 0` 会让"删除全部音符"重新落进音频占位分支 ——
    /// 正是 `test.3` 的症状（重开工程显示「正在等待宿主完成音频分配」）。
    ///
    /// 两条断言合起来才有判据作用：有 kind ⇒ `midi_ready`，没有 kind ⇒ 仍是
    /// 音频占位（哪怕同样写着 0 个音符）。
    #[test]
    fn the_midi_content_kind_decides_not_the_note_count() {
        let document = DocumentSession::new(40_006);
        let mut with_midi =
            payload_from_clips(serde_json::json!([midi_take_clip("ara-item-{midi}")]));
        assert_eq!(
            with_midi["clips"][0]["midi_take_note_count"], 0,
            "零音符的 MIDI take 仍然是 MIDI take"
        );
        document.decorate_host_media_locked(&mut with_midi, "");
        assert_eq!(with_midi["clips"][0]["host_media"], "midi_ready");

        let document = DocumentSession::new(40_007);
        let mut without_kind =
            payload_from_clips(serde_json::json!([placeholder_clip("ara-item-{other}")]));
        // 没有 `midi_content_kind` 的 clip 即使同样写着 0 个音符计数，也仍是音频占位。
        without_kind["clips"][0]["midi_take_note_count"] = serde_json::json!(0);
        document.decorate_host_media_locked(&mut without_kind, "");
        assert_eq!(
            without_kind["clips"][0]["host_media"], "pending",
            "没有 midi_content_kind 的 item 仍是音频占位 —— 音符数不是判据"
        );
    }

    /// **不变量：一个宿主 item 只呈现一条 clip —— 身份升级窗口内也一样。**
    ///
    /// 【为什么这条是回归】宿主里移动 / 分割 / Slip 之后，时间轴上会同时出现
    /// `ara-region-{key}`（映射层按 region key 派生）与 `ara-item-{guid}`（清单侧
    /// 为"还没被认领的 item"造的占位）两条 clip。它们指向**同一个宿主 item**，
    /// 用户看到的就是"编辑前的旧 Clip 与编辑后的新 Clip 都保留在时间轴上"。
    ///
    /// 修法有两条腿：占位**复用同一段时间上那条未升级的 clip**（本用例钉的这条），
    /// 以及折叠按宿主实体而不是 id 字符串（下一条用例钉的那条）。
    #[test]
    fn a_host_item_presents_exactly_one_clip_during_the_identity_upgrade() {
        let document = DocumentSession::new(40_003);
        let key = 0x1234_u64;
        let clip_id = format!("ara-region-{key}");
        document
            .clip_ids
            .lock_or_recover()
            .insert(key, clip_id.clone());
        let mut timeline: TimelineState = serde_json::from_value(serde_json::json!({
            "tracks":[{"id":"track","name":"t","order":0}],
            "clips":[{"id":clip_id,"name":"A","track_id":"track",
                      "start_sec":0.0,"length_sec":1.0,
                      "takes":[{"id":"t1","source_start_sec":0.0,"source_end_sec":1.0}]}],
            "bpm":120,"project_sec":1.0
        }))
        .unwrap();
        // 宿主清单：一条 item，几何与映射出来的那条完全一致。
        let host = crate::host::MockHost::new();
        host.enable_media();
        host.clear_markers();
        host.inventory_enabled.set(true);
        let api = Arc::new(host.client());
        let mut track = api.ui_track(&|| true).unwrap();
        track.id = "track".into();
        let mut item = track.items[0].clone();
        item.geometry.start_sec = 0.0;
        item.geometry.duration_sec = 1.0;
        item.geometry.item_id = "{ITEM-1}".into();
        track.items = vec![item];
        Arc::make_mut(
            &mut *document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
        )
        .insert(track.guid.clone(), track);
        document.present_host_inventory(&mut timeline, "");
        assert_eq!(
            timeline.clips.len(),
            1,
            "同一个宿主 item 不得被画成两条 clip（升级窗口内也不行）"
        );
        // 幂等：再跑一轮不许多出一条。
        document.present_host_inventory(&mut timeline, "");
        assert_eq!(timeline.clips.len(), 1, "重复呈现必须是幂等的");
    }

    /// **不变量：region 形态的残留 clip 必须被剔除，不能与 item clip 并存。**
    ///
    /// 【契约反过来了，而且这次是对的】旧实现在这里做"折叠"：把
    /// `ara-region-{key}` 与 `ara-item-{guid}` 认成同一个实体的两个名字，留下有源的
    /// 那一条。那层逻辑存在的**唯一理由**是 clip 有**两个生产者**（映射层按 region 造、
    /// 清单层按 item 造）。
    ///
    /// 现在只有一个生产者（`hifishifter_kernel::editor::assembly`），
    /// `ara-item-{guid}` 是唯一形态。一条 region 形态的 clip 只可能是上一轮的残留 ——
    /// 留着它就是"同一个 item 两条 clip"（用户报的"多出来的片段"，而且其中一条
    /// 拖不动：写回报 `no unique directly bound host take`）。
    #[test]
    fn a_region_shaped_relic_is_dropped_when_the_host_exposes_items() {
        let document = DocumentSession::new(40_004);
        let key = 0x5678_u64;
        let region_id = format!("ara-region-{key}");
        let host = crate::host::MockHost::new();
        host.enable_media();
        host.clear_markers();
        host.inventory_enabled.set(true);
        let api = Arc::new(host.client());
        let mut track = api.ui_track(&|| true).unwrap();
        track.id = "track".into();
        let item_id = track.items[0].geometry.item_id.clone();
        let item_clip_id = format!("ara-item-{item_id}");
        document
            .clip_ids
            .lock_or_recover()
            .insert(key, region_id.clone());
        Arc::make_mut(
            &mut *document
                .region_items
                .lock_or_recover_ranked(crate::sync::LockRank::RegionItems),
        )
        .insert(key, item_id.clone());
        document
            .regions
            .lock_or_recover()
            .insert(key, crate::ara::AraPlaybackRegion::default());
        Arc::make_mut(
            &mut *document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
        )
        .insert(track.guid.clone(), track);
        let mut timeline: TimelineState = serde_json::from_value(serde_json::json!({
            "tracks":[{"id":"track","name":"t","order":0}],
            "clips":[
                {"id":region_id,"name":"A","track_id":"track","start_sec":0.0,"length_sec":1.0,
                 "source_path":"/pcm.wav",
                 "takes":[{"id":"t1","source_path":"/pcm.wav","source_start_sec":0.0,"source_end_sec":1.0}]}
            ],
            "bpm":120,"project_sec":1.0
        }))
        .unwrap();
        document.present_host_inventory(&mut timeline, "");
        let ids: Vec<&str> = timeline.clips.iter().map(|clip| clip.id.as_str()).collect();
        assert_eq!(
            ids,
            vec![item_clip_id.as_str()],
            "残留的 region 形态 clip 必须被剔除，只留下 item 形态的那一条"
        );
    }

    /// **不变量：一轮呈现里，一条模型轨最多属于一条宿主轨。**
    ///
    /// 【现场】两条宿主轨各挂一个实例：轨道 1 有 3 个 item、轨道 2 为空。用户把第 3 个
    /// item 从轨道 1 拖到轨道 2 之后，REAPER 的 ARA 侧不一定立刻跟随 —— 这条 item 的
    /// region 仍报**旧序列**，于是它的 clip 仍挂在旧轨的模型 id 上。旧实现把「clip 的
    /// 模型轨」当唯一权威：轨道 2 的 item 解析出轨道 1 的 id ⇒ 两条宿主轨写进同一条模型
    /// 轨 ⇒ 用户看到的正是「两条轨折成一条、三条 clip 全在它上面」，而且轨道 1 的名字被
    /// 轨道 2 覆盖（那段 write-back 只是在改同一条轨）。
    ///
    /// 【契约】宿主清单是**轨道的**权威：一条宿主轨在这份呈现里必须有自己的一行。它认领
    /// 不到**独占**的模型轨时退回自己的宿主身份，并且它名下的 clip 跟着它走 —— 否则
    /// 用户拖过去的 item 会留在原轨上，比「多一行空轨」更难解释。
    #[test]
    fn two_host_tracks_must_not_collapse_into_one_model_track() {
        let document = DocumentSession::new(41_001);
        let host = crate::host::MockHost::new();
        host.enable_media();
        host.clear_markers();
        host.inventory_enabled.set(true);
        let api = Arc::new(host.client());
        let base = api.ui_track(&|| true).unwrap();

        let item_a = base.items[0].geometry.item_id.clone();
        let mut item_b = base.items[0].clone();
        item_b.geometry.item_id = "{BBBBBBBB-0000-0000-0000-000000000002}".into();

        let mut track_a = base.clone();
        track_a.guid = "{AAAAAAAA-0000-0000-0000-000000000001}".into();
        track_a.id = "ara-sequence-a".into();
        track_a.name = "轨道 1".into();
        track_a.items = vec![base.items[0].clone()];
        let mut track_b = base.clone();
        track_b.guid = "{BBBBBBBB-0000-0000-0000-000000000002}".into();
        // 从未学到过 ARA 身份 —— 这正是「新建 / 空轨」的常态。
        track_b.id = "host-track-{BBBBBBBB-0000-0000-0000-000000000002}".into();
        track_b.name = "轨道 2".into();
        track_b.items = vec![item_b.clone()];
        {
            let mut guard = document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks);
            let tracks = Arc::make_mut(&mut *guard);
            tracks.insert(track_a.guid.clone(), track_a);
            tracks.insert(track_b.guid.clone(), track_b);
        }
        // ARA 侧滞后：两条 item 的 region 都仍报**第一条**序列。
        document
            .clip_ids
            .lock_or_recover()
            .insert(11, format!("ara-item-{item_a}"));
        document
            .clip_ids
            .lock_or_recover()
            .insert(22, format!("ara-item-{}", item_b.geometry.item_id));
        Arc::make_mut(
            &mut *document
                .region_items
                .lock_or_recover_ranked(crate::sync::LockRank::RegionItems),
        )
        .insert(11, item_a.clone());
        Arc::make_mut(
            &mut *document
                .region_items
                .lock_or_recover_ranked(crate::sync::LockRank::RegionItems),
        )
        .insert(22, item_b.geometry.item_id.clone());

        let mut timeline: TimelineState = serde_json::from_value(serde_json::json!({
            "tracks":[{"id":"ara-sequence-a","name":"轨道 1","order":0}],
            "clips":[
                {"id":format!("ara-item-{item_a}"),"name":"A","track_id":"ara-sequence-a",
                 "start_sec":0.0,"length_sec":1.0,
                 "takes":[{"id":"t-a","source_path":"/a.wav","source_start_sec":0.0,"source_end_sec":1.0}]},
                {"id":format!("ara-item-{}", item_b.geometry.item_id),"name":"B",
                 "track_id":"ara-sequence-a","start_sec":2.0,"length_sec":1.0,
                 "takes":[{"id":"t-b","source_path":"/b.wav","source_start_sec":0.0,"source_end_sec":1.0}]}
            ],
            "bpm":120,"project_sec":3.0
        }))
        .unwrap();

        document.present_host_inventory(&mut timeline, "");

        assert_eq!(
            timeline.tracks.len(),
            2,
            "两条宿主轨必须还是两条：{:?}",
            timeline
                .tracks
                .iter()
                .map(|track| track.id.as_str())
                .collect::<Vec<_>>()
        );
        let second = timeline
            .clips
            .iter()
            .find(|clip| clip.id == format!("ara-item-{}", item_b.geometry.item_id))
            .map(|clip| clip.track_id.clone())
            .expect("第二条 clip 必须还在");
        assert_ne!(
            second, "ara-sequence-a",
            "拖到第二条轨的 item 不得留在第一条轨上"
        );
        assert!(
            timeline.tracks.iter().any(|track| track.id == second),
            "它落到的轨道必须真的被呈现出来"
        );
        // 第一条轨的属性不能被第二条轨覆盖（旧实现里两轮写的是同一行）。
        let first = timeline
            .tracks
            .iter()
            .find(|track| track.id == "ara-sequence-a")
            .unwrap();
        assert_eq!(first.name, "轨道 1", "轨道 1 的名字被轨道 2 覆盖了");
    }

    fn fixture() -> (
        ModelHandle,
        Vec<Arc<ExtensionOwner>>,
        Vec<Box<u8>>,
        Vec<*const ara2_bridge::sys::ARAPlugInExtensionInstance>,
    ) {
        let model = ModelHandle::new();
        let document = model.session();
        *document.timeline.lock_or_recover_ranked(crate::sync::LockRank::Timeline)=Some(serde_json::from_value(serde_json::json!({
            "tracks":[{"id":"a","name":"same-name","order":0},{"id":"b","name":"same-name","order":1}],"bpm":120,"project_sec":1,
            "clips":[{"id":"ca","name":"A","track_id":"a","start_sec":0,"length_sec":0.5,"takes":[{"id":"ta","source_path":"shared-source"}]},
                {"id":"cb","name":"B","track_id":"b","start_sec":0,"length_sec":0.5,"takes":[{"id":"tb","source_path":"shared-source"}]}]
        })).unwrap());
        let identities = vec![Box::new(0_u8), Box::new(0_u8)];
        let mut owners = vec![];
        let mut interfaces = vec![];
        for (index, id) in ["ca", "cb"].into_iter().enumerate() {
            let key = (&*identities[index] as *const u8) as u64;
            region_owners()
                .lock_or_recover()
                .register(key, document.id, index)
                .unwrap();
            document.clip_ids.lock_or_recover().insert(key, id.into());
            let owner = Arc::new(ExtensionOwner::default());
            let raw = owner
                .bind_to_document(
                    document.clone(),
                    ApiGeneration::V2Final,
                    ExtensionRoles::all(),
                    ExtensionRoles::PLAYBACK_RENDERER,
                    None,
                )
                .unwrap();
            // SAFETY: 区域身份与原生extension保留到fixture销毁。
            unsafe {
                let ext = &*raw;
                ((*ext.playbackRendererInterface).addPlaybackRegion.unwrap())(
                    ext.playbackRendererRef,
                    key as *mut _,
                );
            }
            owners.push(owner);
            interfaces.push(raw);
        }
        document.model_settled.store(true, Ordering::Release);
        (model, owners, identities, interfaces)
    }
    /// 同名/同源不能被合成一条轨，多个renderer也不能把同一个区域重复显示。
    #[test]
    fn shared_source_tracks_form_one_deduplicated_document_workspace() {
        let (model, owners, ids, _) = fixture();
        let document = model.session();
        let (second, _other_owners, _other_ids, _other_interfaces) = fixture();
        assert_ne!(document.id, second.session().id);
        assert!(document
            .workspace_scope()
            .unwrap()
            .regions
            .is_disjoint(&second.session().workspace_scope().unwrap().regions));
        let extra = Arc::new(ExtensionOwner::default());
        let raw = extra
            .bind_to_document(
                document.clone(),
                ApiGeneration::V2Final,
                ExtensionRoles::all(),
                ExtensionRoles::PLAYBACK_RENDERER,
                None,
            )
            .unwrap();
        let key = (&*ids[0] as *const u8) as u64;
        unsafe {
            let ext = &*raw;
            ((*ext.playbackRendererInterface).addPlaybackRegion.unwrap())(
                ext.playbackRendererRef,
                key as *mut _,
            );
        }
        assert_eq!(document.workspace_scope().unwrap().regions.len(), 2);
        let timeline = document.workspace_timeline().unwrap();
        assert_eq!(timeline.tracks.len(), 2);
        assert_eq!(timeline.clips.len(), 2);
        assert_eq!(timeline.tracks[0].id, "a");
        assert_eq!(timeline.tracks[1].id, "b");
        owners[0].stop_editor();
        extra.stop_editor();
        let left = document.workspace_timeline().unwrap();
        assert_eq!(left.tracks.len(), 1);
        assert_eq!(left.tracks[0].id, "b");
    }
    /// 宿主真正移除assignment推进scope版本，空scope不能回退成全文档；关闭doc明确拒绝。
    #[test]
    fn assignments_and_component_close_revoke_workspace_scope_without_global_fallback() {
        let (model, owners, ids, interfaces) = fixture();
        let document = model.session();
        let before = document.scope_revision.load(Ordering::Acquire);
        let key = (&*ids[0] as *const u8) as u64;
        unsafe {
            let ext = &*interfaces[0];
            ((*ext.playbackRendererInterface)
                .removePlaybackRegion
                .unwrap())(ext.playbackRendererRef, key as *mut _);
        }
        assert!(document.scope_revision.load(Ordering::Acquire) > before);
        owners[1].stop_editor();
        let empty = document.workspace_timeline().unwrap();
        assert!(empty.clips.is_empty());
        assert!(empty.tracks.is_empty());
        document.close();
        assert!(document.workspace_scope().is_err());
    }

    /// 离开宿主清单的轨道只该被剔除**一次**，不能被永久记成"宿主轨道"。
    ///
    /// 【回归】`ui_known_tracks` 旧实现只做并集：一条曾进过清单、后来离开 folder 的
    /// 轨道会被永久记住，于是每一轮呈现都把它从时间线上剔掉 —— 哪怕它仍有 ARA clip、
    /// 本该作为普通 ARA 轨道显示。
    #[test]
    fn a_track_leaving_the_host_inventory_is_dropped_once_not_forever() {
        let model = ModelHandle::new();
        let document = model.session();
        let host = crate::host::MockHost::new();
        host.enable_media();
        host.clear_markers();
        host.inventory_enabled.set(true);
        let api = Arc::new(host.client());
        let base = api.ui_track(&|| true).unwrap();

        let mut staying = base.clone();
        staying.id = "host-staying".into();
        staying.guid = "{66666666-6666-6666-6666-666666666666}".into();
        staying.items.clear();
        let mut leaving = base.clone();
        leaving.id = "host-leaving".into();
        leaving.guid = "{77777777-7777-7777-7777-777777777777}".into();
        leaving.items.clear();

        let mut timeline = TimelineState::default();
        timeline.tracks.clear();
        {
            let mut guard = document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks);
            let tracks = Arc::make_mut(&mut *guard);
            tracks.insert(staying.guid.clone(), staying.clone());
            tracks.insert(leaving.guid.clone(), leaving.clone());
        }
        document.present_host_inventory(&mut timeline, "");
        assert!(timeline
            .tracks
            .iter()
            .any(|track| track.id == "host-staying"));
        assert!(timeline
            .tracks
            .iter()
            .any(|track| track.id == "host-leaving"));

        // 一条轨道离开清单（例如被拖出 folder），另一条还在 —— 清单非空，本轮照常呈现。
        Arc::make_mut(
            &mut *document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
        )
        .remove(&leaving.guid);
        document.present_host_inventory(&mut timeline, "");
        assert!(
            !timeline
                .tracks
                .iter()
                .any(|track| track.id == "host-leaving"),
            "离开清单的轨道必须被剔除一次"
        );
        assert!(
            !document
                .ui_known_tracks
                .lock_or_recover()
                .contains("host-leaving"),
            "剔除之后不得永久残留，否则此后每一轮都会被误剔"
        );

        // 关键回归：此后它以普通 ARA 轨道身份出现时必须留得住。
        let mut timeline = TimelineState::default();
        timeline.tracks = vec![serde_json::from_value(
            serde_json::json!({"id":"host-leaving","name":"now an ARA track","order":0}),
        )
        .unwrap()];
        document.present_host_inventory(&mut timeline, "");
        assert!(
            timeline
                .tracks
                .iter()
                .any(|track| track.id == "host-leaving"),
            "不再属于宿主清单的轨道要按普通 ARA 轨道保留"
        );
        document.close();
    }

    /// **清单滞后不删、清单缺席才删。**
    ///
    /// 【契约】\`orphan_within_grace\` 的判据是"**见过**没有"：
    ///
    /// * 从没见过 ⇒ 保留（宿主刚分割、枚举被节流，不能当删除证据）；
    /// * 见过、这一轮没了 ⇒ 立即撤下（否则就是"宿主里没有、插件里还在"的幽灵）；
    /// * 清单本轮不完整 ⇒ 一律保留（枚举失败不能当删除证据）。
    ///
    /// 【为什么存活判据不再看 region】clip 的存在由宿主 item 决定（装配器的唯一输入）。
    /// region 是"这段播放素材的哪一段"，它销毁不销毁都不能让一条已经没有 item 支撑的
    /// clip 继续留在画布上。
    #[test]
    fn a_clip_whose_item_leaves_the_inventory_is_dropped() {
        let model = ModelHandle::new();
        let document = model.session();
        let host = crate::host::MockHost::new();
        host.enable_media();
        host.clear_markers();
        host.inventory_enabled.set(true);
        let api = Arc::new(host.client());
        let mut track = api.ui_track(&|| true).unwrap();
        track.id = "host-only-track".into();
        let item_id = track.items[0].geometry.item_id.clone();
        let clip_id = format!("ara-item-{item_id}");
        Arc::make_mut(
            &mut *document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
        )
        .insert(track.guid.clone(), track);

        // 第一轮：item 在清单里 ⇒ clip 出现，并被记为"见过"。
        let mut timeline = TimelineState::default();
        document.present_host_inventory(&mut timeline, "");
        assert!(
            timeline.clips.iter().any(|clip| clip.id == clip_id),
            "清单里有这个 item 时它必须被呈现"
        );

        // 第二轮：宿主不再报告它 ⇒ 已经"见过"，立即撤下。
        for track in Arc::make_mut(
            &mut *document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
        )
        .values_mut()
        {
            track.items.clear();
        }
        document.present_host_inventory(&mut timeline, "");
        assert!(
            timeline.clips.is_empty(),
            "清单不再报告这个 item 时，clip 必须被剔除"
        );
        document.close();
    }

    /// 构造"宿主报镜像窗口 `[host_start, +host_span]`、速率 1.0"的**共享几何输入**。
    ///
    /// 【为什么在插件侧只造输入】插件不再有自带的镜像公式 —— 它已收口到
    /// `hifishifter_kernel::take_geometry`（公式本身由内核的用例覆盖）。这里测的是
    /// "喂进去的宿主读数对不对"，也就是投影层唯一的职责。
    fn mirrored_geometry(
        media: Option<f64>,
        host_start: f64,
        host_span: f64,
    ) -> Option<(f64, f64)> {
        hifishifter_kernel::take_geometry::TakeGeometry {
            start_offset_sec: host_start,
            item_length_sec: host_span,
            play_rate_signed: 1.0,
            media_duration_sec: media,
            section: None,
            reversed: Some(true),
            loop_enabled: false,
        }
        .forward_source_window()
        .map(|window| (window.start(), window.end()))
    }

    /// F-4 实测：源长 2.0、非对称裁切 `[0.25, 1.25]`、倒放后宿主报 `D_STARTOFFS=0.75`
    /// （镜像坐标）。复原必须得到正向窗口 `[0.25, 1.25]`，且**幂等**（同输入同输出），
    /// 否则重建会累积镜像 = 又变正放。
    #[test]
    fn a_reversed_host_window_is_mirrored_back_to_the_forward_window() {
        // 宿主 [0.75, 0.75+1.0]，源长 2.0 ⇒ 正向 [2.0−1.75, 2.0−0.75] = [0.25, 1.25]。
        assert_eq!(mirrored_geometry(Some(2.0), 0.75, 1.0), Some((0.25, 1.25)));
        // 幂等：只读宿主事实，不读 clip 当前窗口，重复调用结果相同。
        assert_eq!(mirrored_geometry(Some(2.0), 0.75, 1.0), Some((0.25, 1.25)));
    }

    /// **越界必须夹紧**：长 item / 短媒体时镜像端点会落到媒体之外，不夹紧就写出一个
    /// 越界窗口（负起点 / 超出媒体末端）。独立 App 的同类钳制同样不是静默的。
    #[test]
    fn an_out_of_range_reversed_host_window_is_clamped_into_the_media() {
        // 宿主窗口整体越过媒体末端：正向 [2.0−2.5, 2.0−1.5] = [−0.5, 0.5] ⇒ 夹到 [0, 0.5]。
        assert_eq!(mirrored_geometry(Some(2.0), 1.5, 1.0), Some((0.0, 0.5)));
        // 窗口完全在媒体之外 ⇒ 两端夹到同一端点，退化为零长度而不是负长度。
        assert_eq!(mirrored_geometry(Some(2.0), 5.0, 1.0), Some((0.0, 0.0)));
    }

    /// **媒体总长未知时不给窗口** —— 旧实现"退回原始读数"，把镜像量当成正向起点用。
    ///
    /// 【为什么这条是本轮推翻的旧结论之一】旧用例把"退回 soffs"钉成了正确
    /// （`(0.75, 1.0)` 的输入得到 `(0.0, 0.75)`），而那正是插件与 App 分歧的现场：
    /// 正确窗口是 `[0.25, 1.25]`，退回之后整段内容平移 `2·soffs − D`。两侧现在给
    /// **同一个**答案：不知道就不给（`None`），由调用方保留宿主镜像坐标并留读数。
    #[test]
    fn an_unknown_media_duration_yields_no_window() {
        assert_eq!(
            mirrored_geometry(None, 0.75, 1.0),
            None,
            "轴未知时不得把镜像量当成正向起点"
        );
    }

    /// **不变量：倒放镜像复原所需的媒体时长来自 ARA 源时长，不依赖"是否已授权 PCM"。**
    ///
    /// 【为什么这是回归测试】`clip.duration_sec` / `duration_frames` /
    /// `source_sample_rate` 只在 `sync_host_takes` 搬媒体身份时才写入 —— 也就是要求该
    /// 片段已被 ARA 授权。分割含倒放 Take 的 Item 时，两半都还没有自己的 region，
    /// 三个字段全空 ⇒ 复原拿不到 D ⇒ 保留宿主**镜像**坐标 ⇒ 内核再取一次镜像 =
    /// 内容偏移/变正放（用户报障："分割含倒放 Take 的 Item 时 Take 的偏移计算有误"，
    /// 独立 App 正常）。ARA 的源时长在映射阶段就存在，与授权无关。
    #[test]
    fn a_reversed_clip_without_authorized_media_still_restores_its_forward_window() {
        use hifishifter_kernel::state::Clip;
        // 未授权的倒放片段：没有任何"媒体身份"字段。
        let mut unclaimed: Clip = serde_json::from_value(serde_json::json!({
            "id":"ara-item-{11111111-1111-1111-1111-111111111111}","track_id":"track",
            "name":"half","start_sec":0,"length_sec":1,
            "takes":[{"id":"take","source_start_sec":0.75,"source_end_sec":1.75}]
        }))
        .unwrap();
        unclaimed.duration_sec = None;
        unclaimed.duration_frames = None;
        unclaimed.source_sample_rate = None;
        for take in &mut unclaimed.takes {
            take.duration_sec = None;
            take.duration_frames = None;
            take.source_sample_rate = None;
        }
        assert!(
            hifishifter_kernel::state::clip_source_media_duration_sec(&unclaimed).is_none(),
            "前提：未授权片段自身拿不到媒体时长（这正是缺陷的起点）"
        );

        // ARA 源时长 2.0 可用 ⇒ 复原照常成立。
        let media = reversed_media_duration(Some(2.0), &unclaimed);
        assert_eq!(media, Some(2.0));
        assert_eq!(
            mirrored_geometry(media, 0.75, 1.0),
            Some((0.25, 1.25)),
            "宿主镜像窗口 [0.75, 1.75] + 源长 2.0 ⇒ 正向 [0.25, 1.25]"
        );

        // 连 ARA 源时长也没有时，`reversed_media_duration` 明确返回 None ——
        // 调用方据此留痕，共享解算不给窗口（而不是编造一个媒体长）。
        assert_eq!(reversed_media_duration(None, &unclaimed), None);
        assert_eq!(
            mirrored_geometry(None, 0.75, 1.0),
            None,
            "没有轴就没有窗口：这一轮不呈现该片段，等宿主读数补齐"
        );
    }

    /// **回归：未认领的分割半段也要能拿到媒体总长。**
    ///
    /// 【为什么这条必须单独存在】上一条测试把时长**直接传进** `reversed_forward_window`，
    /// 绕过了索引 —— 于是"用 ARA 源时长"这个修复看似成立，实际在分割瞬间仍然落空：
    /// 两个新 region 还没有 item GUID，`media_by_item` 里根本没有它们（`a252a119` 的
    /// 缺陷）。这条钉住 `media_duration_indexes` 的**音频源 id 通路**：clip 仍是
    /// `ara-clip-N`（未认领，无 GUID 键），只有 `source_path` 可用。
    #[test]
    fn unclaimed_split_halves_resolve_media_duration_by_audio_source_id() {
        let mut timeline: TimelineState = serde_json::from_value(serde_json::json!({
            "tracks":[{"id":"a","name":"A","order":0}],
            "clips":[
                // 未认领：id 仍是 `ara-clip-N`，没有 item GUID 键。
                {"id":"ara-clip-7","track_id":"a","name":"half","start_sec":0,"length_sec":1,
                 "takes":[{"id":"take","source_path":"src-A","source_start_sec":0.75,
                           "source_end_sec":1.75,"duration_sec":2.0}]},
                // 已认领的对照项：GUID 键与源键都该有。
                {"id":"ara-item-{G}","track_id":"a","name":"claimed","start_sec":1,"length_sec":1,
                 "takes":[{"id":"take","source_path":"src-B","source_start_sec":0,
                           "source_end_sec":1,"duration_sec":3.0}]}
            ],
            "bpm":120,"project_sec":2
        }))
        .unwrap();
        for clip in &mut timeline.clips {
            clip.normalize_takes();
        }
        let (by_item, by_source) = media_duration_indexes(&timeline);
        assert!(
            by_source.get("src-A").copied() == Some(2.0),
            "未认领的半段必须能按音频源 id 取到媒体总长（这是分割偏移的根因）"
        );
        assert_eq!(by_item.get("{G}").copied(), Some(3.0));
        assert_eq!(by_source.get("src-B").copied(), Some(3.0));
    }

    /// 分割派生：只有**自己没源**的右半段才借父段媒体；已有源的片段不被覆盖。
    ///
    /// 【为什么这是回归测试】此前只有清单路径做了这件事（`sync_host_takes` 的
    /// `inherited_media`），渲染路径没有 ⇒ 界面显示正常、渲染出来的右半段却是无源静音。
    #[test]
    fn derive_split_media_lends_the_parent_media_only_to_a_sourceless_right_half() {
        let model = ModelHandle::new();
        let document = model.session();
        let mut timeline: TimelineState = serde_json::from_value(serde_json::json!({
            "tracks":[{"id":"a","name":"A","order":0}],
            "clips":[
                {"id":"ara-item-{P}","track_id":"a","name":"L","start_sec":0,"length_sec":0.25,
                 "takes":[{"id":"tl","source_path":"shared-source","source_end_sec":0.25}]},
                {"id":"ara-item-{R}","track_id":"a","name":"R","start_sec":0.25,"length_sec":0.25,
                 "takes":[{"id":"tr","source_end_sec":0.25}]},
                {"id":"ara-item-{O}","track_id":"a","name":"O","start_sec":0.5,"length_sec":0.25,
                 "takes":[{"id":"to","source_path":"own-source","source_end_sec":0.25}]}
            ],
            "bpm":120,"project_sec":1
        }))
        .unwrap();
        for clip in &mut timeline.clips {
            clip.normalize_takes();
        }
        let lineage = std::collections::HashMap::from([
            ("{R}".to_string(), "{P}".to_string()),
            ("{O}".to_string(), "{P}".to_string()),
        ]);
        derive_split_media(&mut timeline, &lineage, &|id: &str| id.to_owned());

        let right = timeline
            .clips
            .iter()
            .find(|clip| clip.id == "ara-item-{R}")
            .unwrap();
        assert_eq!(
            right.source_path.as_deref(),
            Some("shared-source"),
            "无源右半段必须借到父段媒体（渲染路径过去没有这一步）"
        );
        assert!(
            right
                .takes
                .iter()
                .all(|take| take.source_path.as_deref() == Some("shared-source")),
            "active take 也要带上，否则下一次 normalize_takes 会把扁平字段清空"
        );
        // 自己已经有源的片段不被覆盖。
        let own = timeline
            .clips
            .iter()
            .find(|clip| clip.id == "ara-item-{O}")
            .unwrap();
        assert_eq!(own.source_path.as_deref(), Some("own-source"));
        document.close();
    }

    /// "在途"必须排除**终态**，否则应用状态会永久停在"进行中"。
    ///
    /// 【为什么这条是回归测试】此前 `EditorSession::state` 的 `inventory_pending` 直接数
    /// "缺 `source_path` 的片段"。folder 父轨 / 样本读取失败 / 超期未认领都是终态，永远
    /// 不会再变成 ready ⇒ 状态片永远转圈。现在只有"已开始等待且未超期"的才计入。
    #[test]
    fn media_in_flight_items_excludes_terminal_states() {
        use std::time::{Duration, Instant};
        let model = ModelHandle::new();
        let document = model.session();
        let clip = |id: &str, source: Option<&str>| {
            let mut clip =
                serde_json::from_value::<hifishifter_kernel::state::Clip>(serde_json::json!({
                    "id": id, "track_id":"t", "name":"c", "start_sec":0., "length_sec":0.5,
                    "takes":[{"id":"tk","source_path":source,"source_start_sec":0.,"source_end_sec":0.5}]
                }))
                .unwrap();
            // 扁平字段来自 active take；不物化就测不到"有源"这一档。
            clip.normalize_takes();
            clip
        };
        let timeline = TimelineState {
            clips: vec![clip("ara-item-{G}", None)],
            ..Default::default()
        };
        // 无 `pending_since` 记录 ⇒ 视为刚进入在途。
        assert_eq!(document.media_in_flight_items(&timeline), 1);

        // 超期 ⇒ 终态（`unavailable`），不再计入。
        document.pending_since.lock_or_recover().insert(
            "{G}".into(),
            Instant::now() - PENDING_MEDIA_TIMEOUT - Duration::from_secs(1),
        );
        assert_eq!(document.media_in_flight_items(&timeline), 0);

        // 源读取失败 ⇒ 终态，即便还没超期也不计入。
        document.pending_since.lock_or_recover().clear();
        Arc::make_mut(
            &mut *document
                .region_items
                .lock_or_recover_ranked(crate::sync::LockRank::RegionItems),
        )
        .insert(7, "{G}".into());
        document.regions.lock_or_recover().insert(
            7,
            crate::ara::AraPlaybackRegion {
                audio_source_persistent_id: "ara://source".into(),
                ..Default::default()
            },
        );
        document
            .source_failures
            .lock_or_recover()
            .insert("ara://source".into(), "boom".into());
        assert_eq!(document.media_in_flight_items(&timeline), 0);

        // 有源 ⇒ 不计入；静音片段也不计入。
        document.source_failures.lock_or_recover().clear();
        let ready = TimelineState {
            clips: vec![clip("ara-item-{G}", Some("ara://source"))],
            ..Default::default()
        };
        assert_eq!(document.media_in_flight_items(&ready), 0);
        let mut muted = clip("ara-item-{G}", None);
        muted.muted = true;
        assert_eq!(
            document.media_in_flight_items(&TimelineState {
                clips: vec![muted],
                ..Default::default()
            }),
            0
        );
        document.close();
    }
    /// **回归（本次事故的根因）：倒放的镜像复原必须在编辑器（带 GUI namespace
    /// 前缀）时间线上也生效。**
    ///
    /// 【为什么这是根因】全仓只有 `project_host_take_facts_locked` 会做镜像复原，
    /// 而它按 `strip_prefix("ara-item-")` 取宿主身份 —— 编辑器时间线的 id 带
    /// `hfs-ui-{pid}-{n}-` 前缀（见 `EditorSession::rewrite_ids`），`strip_prefix`
    /// 恒为 `None` ⇒ **整条投影静默空转**。于是界面上的倒放窗口停留在宿主镜像坐标
    /// （0.75），而渲染路径（无前缀）复原成 0.25 —— 用户看到"倒放 Offset 逻辑不对、
    /// 方向与 REAPER 相反"。
    #[test]
    fn reversed_facts_project_onto_a_namespaced_editor_timeline() {
        let model = ModelHandle::new();
        let document = model.session();
        let host = crate::host::MockHost::new();
        host.enable_media();
        host.clear_markers();
        // `enable_takes` 同时给出方向读取所需的非空 `PCM_source` 哨兵。
        host.enable_takes(0);
        host.take_reversed.set(true);
        host.section_reports.set(true);
        // 宿主读数：item 长 1.0、速率 1.0、倒放镜像起点 0.75（媒体总长 2.0）。
        host.set_value("D_POSITION", 0.0);
        host.set_value("D_LENGTH", 1.0);
        host.set_value("D_STARTOFFS", 0.75);
        host.set_value("D_PLAYRATE", 1.0);

        let api = Arc::new(host.client());
        let track = api.ui_track(&|| true).expect("host inventory");
        let guid = track.items[0].geometry.item_id.clone();
        Arc::make_mut(
            &mut *document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
        )
        .insert(track.guid.clone(), track);

        // 文档时间线：一条 ARA clip。媒体总长来自 ARA 源（映射阶段就有，与授权无关）。
        let mut mapped: TimelineState = serde_json::from_value(serde_json::json!({
            "tracks":[{"id":"t","name":"T","order":0}],
            "clips":[{"id":format!("ara-item-{guid}"),"track_id":"t","name":"c","start_sec":0,
                      "length_sec":1.0,"takes":[{"id":"take","source_path":"src",
                      "source_start_sec":0.75,"source_end_sec":1.75,"duration_sec":2.0}]}],
            "bpm":120,"project_sec":1
        }))
        .unwrap();
        for clip in &mut mapped.clips {
            clip.normalize_takes();
        }
        *document
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline) = Some(mapped);

        // 编辑器时间线：id 带 GUI namespace 前缀 —— 与 `rewrite_ids(to_ui=true)` 同形。
        let namespace = "hfs-ui-1-1-";
        let mut editor: TimelineState = serde_json::from_value(serde_json::json!({
            "tracks":[{"id":format!("{namespace}t"),"name":"T","order":0}],
            "clips":[{"id":format!("{namespace}ara-item-{guid}"),
                      "track_id":format!("{namespace}t"),"name":"c","start_sec":0,
                      "length_sec":1.0,"takes":[{"id":format!("{namespace}take"),
                      "source_path":"src","source_start_sec":0.75,"source_end_sec":1.75,
                      "duration_sec":2.0}]}],
            "bpm":120,"project_sec":1
        }))
        .unwrap();
        for clip in &mut editor.clips {
            clip.normalize_takes();
        }

        // 【为什么把断言包进 `catch_unwind`】`UiItem` 里的 `HostClipTarget` 持有
        // `Arc<NativeHost>`；若它比夹具活得久，析构会经 vtable 回访**已释放**的夹具
        // （测试进程 STATUS_ACCESS_VIOLATION，断言失败被 AV 盖掉，看不出真实原因）。
        // 本文件其它用例插入的轨道 `items.clear()`，恰好绕开了这一点。这里先收尾、
        // 再让断言失败照常冒泡 —— 于是失败时看到的是断言消息，不是访问违例。
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            document.project_host_take_facts_locked(&mut editor);
            let clip = &editor.clips[0];
            assert!(clip.reversed, "方向必须投影到带前缀的时间线上");
            assert!(
                (clip.source_start_sec - 0.25).abs() < 1e-9,
                "镜像必须复原成正向起点，got {}",
                clip.source_start_sec
            );
            assert!(
                (clip.source_end_sec - 1.25).abs() < 1e-9,
                "镜像必须复原成正向终点，got {}",
                clip.source_end_sec
            );

            // 幂等：重复投影不得累积镜像（累积 = 又变正放）。
            document.project_host_take_facts_locked(&mut editor);
            let clip = &editor.clips[0];
            assert!((clip.source_start_sec - 0.25).abs() < 1e-9);
            assert!((clip.source_end_sec - 1.25).abs() < 1e-9);
        }));
        document.close();
        drop(model);
        if let Err(payload) = outcome {
            std::panic::resume_unwind(payload);
        }
    }
    /// **回归：缺宿主几何的委托淡化必须降级，而不是让整份合成失败。**
    ///
    /// 【为什么这是回归测试】宿主几何在 ARA-only 宿主上**恒缺**（没有原生扩展就没有
    /// `D_FADE*LEN`）。此前 `project_audio_fades_locked` 直接 `?` 上抛，经
    /// `ara_render_input` 让整条 renderer 永远不发布快照 —— Studio One / Cubase /
    /// Nuendo / Logic 上只要有一个内容淡化，**整轨彻底静音**。而"某一段的淡化长度取不到"
    /// 只是局部信息缺失：保留 ARA 自己声明的淡化，其余照常渲染。
    #[test]
    fn a_delegated_fade_without_host_geometry_degrades_instead_of_failing() {
        use crate::ara::AraPlaybackRegion;
        let model = ModelHandle::new();
        let document = model.session();
        // 一个已认领的 clip：`clip_ids` 把 region key 映射到它的 id。
        let key = 0x5150_u64;
        document
            .clip_ids
            .lock_or_recover()
            .insert(key, "clip-a".into());
        let mut region = AraPlaybackRegion::default();
        region.audio_source_persistent_id = "ara://source".into();
        region.has_content_based_fade_at_head = true;
        region.has_content_based_fade_at_tail = true;
        document.regions.lock_or_recover().insert(key, region);

        let mut timeline: TimelineState = serde_json::from_value(serde_json::json!({
            "tracks":[{"id":"t","name":"T","order":0}],
            "clips":[{"id":"clip-a","track_id":"t","name":"c","start_sec":0,"length_sec":1,
                      "takes":[{"id":"take","source_path":"ara://source"}]}],
            "bpm":120,"project_sec":1
        }))
        .unwrap();
        for clip in &mut timeline.clips {
            clip.normalize_takes();
        }

        // 没有任何 renderer owner ⇒ 宿主几何表为空，正是 ARA-only 的形状。
        let edits = crate::state_channel::EditState::default();
        let outcome = document.project_audio_fades_locked(&mut timeline, &edits);
        assert!(
            outcome.is_ok(),
            "缺宿主几何只能是局部降级，不能让整份合成失败：{outcome:?}"
        );
        document.close();
        drop(model);
    }

    /// **回归：装配的 spans 必须能独立供给媒体身份。**
    ///
    /// 【为什么这是用户报障的可执行形式】新粘贴的 item 先出现在宿主清单里，而
    /// `region_items`（region key → item GUID 的**几何**换算边）要等几何缓存、
    /// change count、region 唯一匹配同时成立才写得上。那段窗口里旧实现的
    /// `pcm_by_item` 是空的 ⇒ 已经画在画布上的占位拿不到媒体身份 ⇒ 用户看到
    /// "正在等待宿主完成音频分配"，直到重新加载。
    ///
    /// 装配器**已经算出来**了同一条边（`assembly_spans`），它才是稳定来源。
    #[test]
    fn assembly_spans_supply_media_identity_without_region_items() {
        use hifishifter_kernel::editor::assembly::RegionRow;
        let document = DocumentSession::new(40_010);
        assert!(
            document.item_source_pairs().is_empty(),
            "夹具必须先是一个没有任何映射的文档"
        );
        // 【用唯一写入口】装配输入只能通过 `replace_region_rows` 家族写入（静态门禁
        // 钉住"没有第二个写者"）。这条用例要的是"表里有行、但没有登记变化"这个形状，
        // 所以走测试专用的那一个。
        document.install_region_rows_unmarked(
            vec![RegionRow {
                key: 0x77,
                clip_id: "ara-item-{SPAN}".into(),
                track_id: "track".into(),
                start_sec: 0.0,
                duration_sec: 1.0,
                source_start_sec: 0.0,
                source_end_sec: 1.0,
                playback_rate: 1.0,
                name: "span".into(),
                source_id: "ara://span-source".into(),
                modification_id: "mod".into(),
                source_sample_rate: 48_000.0,
                source_duration_sec: 1.0,
                source_channels: 2,
                degenerate: false,
            }],
            vec![],
        );
        document
            .assembly_spans
            .lock_or_recover()
            .insert("ara-item-{SPAN}".into(), vec![0]);
        // region_items 故意保持为空：这正是粘贴后那几百毫秒的形状。
        assert!(document.region_items_snapshot().is_empty());
        assert_eq!(
            document.item_source_pairs(),
            vec![("{SPAN}".to_owned(), "ara://span-source".to_owned())],
            "装配 spans 必须能独立给出 item → 源 的显示边"
        );
        document.close();
    }

    /// **回归：映射侧的边仍然是回退，且与装配冲突时以装配为准。**
    #[test]
    fn region_items_remain_the_fallback_media_edge() {
        use crate::ara::AraPlaybackRegion;
        let document = DocumentSession::new(40_011);
        let key = 0x88_u64;
        let mut region = AraPlaybackRegion::default();
        region.audio_source_persistent_id = "ara://mapped".into();
        document.regions.lock_or_recover().insert(key, region);
        Arc::make_mut(
            &mut *document
                .region_items
                .lock_or_recover_ranked(crate::sync::LockRank::RegionItems),
        )
        .insert(key, "{MAPPED}".into());
        assert_eq!(
            document.item_source_pairs(),
            vec![("{MAPPED}".to_owned(), "ara://mapped".to_owned())],
            "没有装配结果时映射边必须照旧生效（ARA-only 宿主走的就是这一支）"
        );
        document.close();
    }

    /// **回归：先画占位、后装配出源 —— 占位必须被升级，而不是永远等下去。**
    ///
    /// 【为什么这条是用户报障的原形】REAPER 里复制/粘贴一个 item 时，清单先看到新
    /// item（`present_host_inventory` 于是先造了一条无源占位），装配器在下一个安全点
    /// 才产出有源 clip。旧实现只在 `timeline.clips` **找不到**这条 id 时才用装配结果，
    /// 于是占位永久保留 —— 界面一直显示"正在等待宿主完成音频分配"，只有重新加载
    /// （`workspace_timeline_locked` 直接给完整装配结果）才恢复。
    #[test]
    fn a_pending_placeholder_adopts_the_assembled_source() {
        let document = DocumentSession::new(40_012);
        let host = crate::host::MockHost::new();
        host.enable_media();
        host.clear_markers();
        host.inventory_enabled.set(true);
        let api = Arc::new(host.client());
        let mut track = api.ui_track(&|| true).unwrap();
        track.id = "track".into();
        let mut item = track.items[0].clone();
        item.geometry.start_sec = 0.0;
        item.geometry.duration_sec = 1.0;
        item.geometry.item_id = "{PASTE-1}".into();
        track.items = vec![item.clone()];
        let guid = track.guid.clone();
        Arc::make_mut(
            &mut *document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
        )
        .insert(guid, track);

        // ① 第一轮：装配还没有这条 clip ⇒ 只能画无源占位。
        let mut editor = TimelineState::default();
        document.present_host_inventory(&mut editor, "");
        let id = format!("ara-item-{}", item.geometry.item_id);
        assert_eq!(editor.clips.len(), 1);
        assert_eq!(editor.clips[0].id, id);
        assert!(
            editor.clips[0].source_path.is_none(),
            "夹具前提：第一轮必须是占位（装配还没产出这条 clip）"
        );

        // ② 装配完成：同一条 item 已经有源。
        let row = crate::host::geometry::item_row_from_host(&item, "track");
        let mut assembled =
            hifishifter_kernel::editor::assembly::clip_for_item(&row, "track", None).unwrap();
        assembled.track_id = "track".into();
        for take in &mut assembled.takes {
            take.source_path = Some("ara://pasted".into());
        }
        assembled.normalize_takes();
        let mut host_timeline = TimelineState::default();
        host_timeline.clips.push(assembled);
        *document
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline) = Some(host_timeline);

        // ③ 下一轮清单刷新必须把它升级成有源 clip。
        document.present_host_inventory(&mut editor, "");
        assert_eq!(editor.clips.len(), 1, "升级不得再造一条副本 clip");
        assert_eq!(
            editor.clips[0].source_path.as_deref(),
            Some("ara://pasted"),
            "占位必须采用装配结果里的媒体身份，否则界面永远显示“正在等待宿主完成音频分配”"
        );

        // ④ 宿主媒体分类也必须跟着变成 ready。
        //
        // 【为什么手工拼载荷】`Clip::source_path` 是 `skip_serializing` 的内存投影
        // （权威值在 take 上），生产路径的载荷由 take 补出这一层；这里按同一形状拼。
        let mut payload = serde_json::json!({"clips": editor
            .clips
            .iter()
            .map(|clip| {
                serde_json::json!({
                    "id": clip.id,
                    "source_path": clip.active_take().source_path,
                    "takes": clip.takes,
                })
            })
            .collect::<Vec<_>>()});
        document.decorate_host_media_locked(&mut payload, "");
        assert_eq!(
            payload["clips"][0]["host_media"], "ready",
            "媒体身份补上之后，逐 clip 分类不能还停在 pending"
        );
        document.close();
    }

    /// **安全底线：active take 对不上时一个字段都不借。**
    ///
    /// 把另一条 take 的采样挂上来是**听不见的错**（渲染读的是同一条 source_path）；
    /// 占位则是看得见的。`authorized_takes` 与 `choose_link` 已经按这条纪律写了，
    /// 装配侧的补位必须沿用同一条。
    #[test]
    fn adoption_never_borrows_across_a_take_switch() {
        let mut placeholder: hifishifter_kernel::state::Clip =
            serde_json::from_value(serde_json::json!({
                "id": "ara-item-{X}", "track_id": "track", "name": "p",
                "start_sec": 0.0, "length_sec": 1.0,
                "takes": [{"id": "take-host", "source_start_sec": 0.0, "source_end_sec": 1.0}]
            }))
            .unwrap();
        placeholder.normalize_takes();
        let mut assembled: hifishifter_kernel::state::Clip =
            serde_json::from_value(serde_json::json!({
                "id": "ara-item-{X}", "track_id": "track", "name": "a",
                "start_sec": 0.0, "length_sec": 1.0,
                "takes": [{"id": "take-other", "source_path": "ara://wrong",
                           "source_start_sec": 0.0, "source_end_sec": 1.0}]
            }))
            .unwrap();
        assembled.normalize_takes();
        let adopted = adopt_assembled_media(&mut placeholder, Some(&assembled), &|id: &str| {
            id.to_owned()
        });
        assert!(!adopted, "active take 不同就不许借");
        assert!(
            placeholder.source_path.is_none(),
            "宁可显示占位，也不能把另一条 take 的采样挂上来"
        );
    }

    /// **回归：待定导入在下一轮清单/发布时必须转正，而不是永远挂着。**
    ///
    /// 【现场原形】REAPER 里"文件 → 导入音频"：item 89 ms 就建成了，宿主发布 ARA 图
    /// 要 212~299 ms。旧的回执用"这一轮图里有没有它"当完成门，于是把一个**已经成功**
    /// 的写入判成失败（用户看到红色错误条），而波形请求又把"还没轮到"记成永久失败。
    /// 现在回执只回答"item 在不在"，转正由这张账本负责。
    #[test]
    fn a_pending_import_resolves_on_the_next_publish() {
        let document = DocumentSession::new(40_101);
        document.begin_pending_import(crate::render::document::PendingImport {
            item: "{IMPORT-1}".into(),
            source_path: "C:/audio/one.wav".into(),
            landed_track: Some("track".into()),
            requested_at: std::time::Instant::now(),
            rounds: 0,
            stall_reported: false,
        });
        // ① 清单里还没有这条 item ⇒ 不转正（也不是失败，只是"还没轮到"）。
        assert!(
            document
                .resolve_pending_imports(
                    &document
                        .import_claims()
                        .expect("the inventory is free in this test")
                )
                .is_empty(),
            "清单里没有它的时候不许凭空造一条 clip"
        );
        // ② 清单到了 ⇒ 同一轮就对账成功，并且给出的 id 是时间线里那一条。
        let host = crate::host::MockHost::new();
        host.enable_media();
        host.clear_markers();
        host.inventory_enabled.set(true);
        let api = Arc::new(host.client());
        let mut track = api.ui_track(&|| true).unwrap();
        track.id = "track".into();
        let mut item = track.items[0].clone();
        item.geometry.item_id = "{IMPORT-1}".into();
        track.items = vec![item];
        let guid = track.guid.clone();
        Arc::make_mut(
            &mut *document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
        )
        .insert(guid, track);
        let resolved = document.resolve_pending_imports(
            &document
                .import_claims()
                .expect("the inventory is free in this test"),
        );
        assert_eq!(resolved.len(), 1, "下一轮发布必须把它转正");
        assert_eq!(resolved[0].item, "{IMPORT-1}");
        assert_eq!(resolved[0].clip_id, "ara-item-{IMPORT-1}");
        assert_eq!(resolved[0].landed_track.as_deref(), Some("track"));
        assert_eq!(resolved[0].source_path, "C:/audio/one.wav");
        document.close();
    }

    /// **回归：转正只发生一次。**
    ///
    /// 【为什么这条要紧】账本如果只"报"不"划掉"，那么每一轮发布都会再发一条
    /// `import_ready` —— 前端于是每次都触发一次规格化，用户勾了"导入后规格化"就会
    /// 得到一串重复的增益。
    #[test]
    fn a_pending_import_is_dropped_once_resolved() {
        let document = DocumentSession::new(40_102);
        document.begin_pending_import(crate::render::document::PendingImport {
            item: "{IMPORT-2}".into(),
            source_path: "C:/audio/two.wav".into(),
            landed_track: None,
            requested_at: std::time::Instant::now(),
            rounds: 0,
            stall_reported: false,
        });
        let host = crate::host::MockHost::new();
        host.enable_media();
        host.clear_markers();
        host.inventory_enabled.set(true);
        let api = Arc::new(host.client());
        let mut track = api.ui_track(&|| true).unwrap();
        track.id = "track".into();
        let mut item = track.items[0].clone();
        item.geometry.item_id = "{IMPORT-2}".into();
        track.items = vec![item];
        let guid = track.guid.clone();
        Arc::make_mut(
            &mut *document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
        )
        .insert(guid, track);
        assert_eq!(
            document
                .resolve_pending_imports(
                    &document
                        .import_claims()
                        .expect("the inventory is free in this test")
                )
                .len(),
            1
        );
        assert!(
            document
                .resolve_pending_imports(
                    &document
                        .import_claims()
                        .expect("the inventory is free in this test")
                )
                .is_empty(),
            "同一条导入不许被转正两次"
        );
        document.close();
    }

    /// **回归：等太久只发一次通知，绝不伪造 clip。**
    ///
    /// 【为什么不能伪造】宿主的 Item 是用户能看见的既成事实，插件的占位来自宿主清单 ——
    /// 两者都不是这条账本造的。账本能做的只有"说一声"，超出这句话的任何动作都会让
    /// 时间线上出现一条宿主里并不存在的片段。
    #[test]
    fn a_stalled_import_never_fabricates_a_clip() {
        let document = DocumentSession::new(40_103);
        document.begin_pending_import(crate::render::document::PendingImport {
            item: "{IMPORT-3}".into(),
            source_path: "C:/audio/three.wav".into(),
            landed_track: None,
            requested_at: std::time::Instant::now() - std::time::Duration::from_secs(61),
            rounds: 0,
            stall_reported: false,
        });
        let timeline = TimelineState::default();
        assert!(timeline.clips.is_empty());
        let stalled = document.take_stalled_imports(std::time::Duration::from_secs(60));
        assert_eq!(stalled.len(), 1, "超过 60 s 必须报一次");
        assert_eq!(stalled[0].0, "{IMPORT-3}");
        assert!(
            document
                .take_stalled_imports(std::time::Duration::from_secs(60))
                .is_empty(),
            "同一条只报一次"
        );
        assert!(
            !document
                .resolve_pending_imports(
                    &document
                        .import_claims()
                        .expect("the inventory is free in this test")
                )
                .iter()
                .any(|done| done.item == "{IMPORT-3}"),
            "没有 region 也没有清单条目时，账本不许把它转正"
        );
        document.close();
    }

    /// **回归：账本被持有时，对账必须跳过而不是等它。**
    ///
    /// 【为什么这条是"永不挂死"的判据】结构修复让"对账在持锁作用域里跑"这件事不再
    /// 发生（见 `ImportClaims`）。这一条保证的是**万一它又发生**：`try_lock` 把
    /// "同一线程自锁"降级成"这一轮不动 + 一行 `[import] reconcile skipped`"，
    /// 而不是宿主整机未响应。对账本来就是机会性的，跳过一轮没有任何语义代价。
    #[test]
    fn a_busy_ledger_skips_the_reconcile() {
        let document = DocumentSession::new(40_106);
        document.begin_pending_import(crate::render::document::PendingImport {
            item: "{IMPORT-BUSY}".into(),
            source_path: "C:/audio/busy.wav".into(),
            landed_track: None,
            requested_at: std::time::Instant::now(),
            rounds: 0,
            stall_reported: false,
        });
        let claims = document
            .import_claims()
            .expect("the inventory is free in this test");
        // 同一线程先把账本拿在手上 —— 这正是曾经把宿主卡死的形状。
        let held = document.pending_imports.lock_or_recover();
        document.publish_pending_imports(&claims);
        assert!(
            document.pending_imports.try_lock().is_err(),
            "对账不许把别人持有的账本悄悄放掉"
        );
        drop(held);
        // 放掉之后下一轮照常对账：账本还在，只是这一轮什么都没发生。
        assert!(document.resolve_pending_imports(&claims).is_empty());
        assert!(
            document.pending_import_for_source("C:/audio/busy.wav"),
            "被跳过的那一轮不许划掉任何东西"
        );
        document.close();
    }

    /// **回归：导入之后的两轮清单 —— 第一轮什么都不报，第二轮才转正。**
    ///
    /// 【为什么要走 `present_host_inventory`】这是生产里的真实时序：`import_audio_item`
    /// 返回时宿主清单里已经有 item，而 region 还要 200~300 ms。于是第一轮对账只能
    /// 看见"清单里有、region 没有"，第二轮才看得见 region。它同时钉住两件事：
    /// 第一轮**什么都不许发**（发了就是替用户画一条假的"已就绪"），第二轮**必须**转正。
    #[test]
    fn the_first_inventory_pass_after_an_import_reports_nothing() {
        let document = DocumentSession::new(40_105);
        let host = crate::host::MockHost::new();
        host.enable_media();
        host.clear_markers();
        host.inventory_enabled.set(true);
        let api = Arc::new(host.client());
        // 清单非空（否则 `present_host_inventory` 在开口就早退），但**不含**这条导入。
        let mut other = api.ui_track(&|| true).unwrap();
        other.id = "other".into();
        other.items[0].geometry.item_id = "{SOMETHING-ELSE}".into();
        let other_guid = other.guid.clone();
        Arc::make_mut(
            &mut *document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
        )
        .insert(other_guid, other);

        document.begin_pending_import(crate::render::document::PendingImport {
            item: "{IMPORT-LATE}".into(),
            source_path: "C:/audio/late.wav".into(),
            landed_track: Some("track".into()),
            requested_at: std::time::Instant::now(),
            rounds: 0,
            stall_reported: false,
        });
        let mut timeline = TimelineState::default();
        document.present_host_inventory(&mut timeline, "");
        assert!(
            document.pending_import_for_source("C:/audio/late.wav"),
            "第一轮清单里还没有它：账本必须原样留着，不许提前划掉"
        );

        // 第二轮：宿主清单到了。
        let mut track = api.ui_track(&|| true).unwrap();
        track.id = "track".into();
        let mut item = track.items[0].clone();
        item.geometry.item_id = "{IMPORT-LATE}".into();
        track.items = vec![item];
        let guid = track.guid.clone();
        Arc::make_mut(
            &mut *document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
        )
        .insert(guid, track);
        document.present_host_inventory(&mut timeline, "");
        assert!(
            !document.pending_import_for_source("C:/audio/late.wav"),
            "第二轮必须转正：账本被划掉、`import_ready` 已发出"
        );
        assert!(
            timeline
                .clips
                .iter()
                .any(|clip| clip.id == "ara-item-{IMPORT-LATE}"),
            "转正之后时间线里必须有这条占位 clip"
        );
        document.close();
    }

    /// **回归：一次导入不许把清单函数锁死。**
    ///
    /// 【现场原形】REAPER ARA 里"文件 → 导入音频"：item 建成几百毫秒之后宿主整体未响应，
    /// Windows 记录 `AppHangB1`，状态栏同时报
    /// `BackendInvokeError: … plugin_get_apply_state` —— 那是宿主线程停止泵消息 **30 s 之后**
    /// 的读数，不是原因。
    ///
    /// 【为什么这条用例必须走 `present_host_inventory`】缺陷不在对账逻辑里，而在**组合**里：
    /// `present_host_inventory` 曾从 `ui_tracks.lock_or_recover()` 那一行起整段持有 guard，
    /// 并在函数末尾调对账；对账为了回答"这条 item 在不在清单里"**再取一次** `ui_tracks`。
    /// `std::sync::Mutex` 不可重入 ⇒ 同一线程自锁。现在两张表都是 Arc 快照
    /// （见 `DocumentSession` 的字段说明），这条用例钉住"整段持有 guard"不会回来。
    /// 单独调 `resolve_pending_imports` 的用例永远看不到旧缺陷 —— 这正是上一轮四条待定
    /// 导入用例全绿、现场却必挂的原因。
    ///
    /// 【为什么要一个线程加超时】自锁的表现是"永不返回"，直接调用的失败形态是整个测试
    /// 进程挂死 —— 那在 CI 上只会变成一次超时，看不出是哪一条。这里把"没有返回"本身
    /// 变成断言。
    #[test]
    fn an_import_does_not_deadlock_the_inventory_pass() {
        let document = Arc::new(DocumentSession::new(40_104));
        let host = crate::host::MockHost::new();
        host.enable_media();
        host.clear_markers();
        host.inventory_enabled.set(true);
        let api = Arc::new(host.client());
        let mut track = api.ui_track(&|| true).unwrap();
        track.id = "track".into();
        let mut item = track.items[0].clone();
        item.geometry.item_id = "{IMPORT-LOCK}".into();
        track.items = vec![item];
        let guid = track.guid.clone();
        Arc::make_mut(
            &mut *document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
        )
        .insert(guid, track);
        document.begin_pending_import(crate::render::document::PendingImport {
            item: "{IMPORT-LOCK}".into(),
            source_path: "C:/audio/lock.wav".into(),
            landed_track: Some("track".into()),
            requested_at: std::time::Instant::now(),
            rounds: 0,
            stall_reported: false,
        });

        let (done, wait) = std::sync::mpsc::channel();
        let worker = {
            let document = Arc::clone(&document);
            std::thread::spawn(move || {
                let mut timeline = TimelineState::default();
                document.present_host_inventory(&mut timeline, "");
                let _ = done.send(());
                document.close();
            })
        };
        let returned = wait.recv_timeout(std::time::Duration::from_secs(5)).is_ok();
        // 【不 join】自锁时它会永远停在那把锁上；join 只会把失败形态重新变回"进程挂死"。
        drop(worker);
        assert!(
            returned,
            "present_host_inventory 在有待定导入时没有返回：它在自己的 ui_tracks 作用域里又取了一次同一把锁"
        );
    }
    // ── 稀疏淡变补丁（第八轮 §2.4.2 / §2.4.3）────────────────────────────

    /// 两条 clip 的时间线，淡变都非 0 —— 补丁的对照组。
    fn fade_timeline(ids: &[&str]) -> TimelineState {
        serde_json::from_value(serde_json::json!({
            "tracks": [{"id": "t", "name": "t", "order": 0}],
            "clips": ids
                .iter()
                .map(|id| {
                    serde_json::json!({
                        "id": *id,
                        "track_id": "t",
                        "name": *id,
                        "start_sec": 0.0,
                        "length_sec": 1.0,
                        "fade_in_sec": 0.25,
                        "fade_out_sec": 0.5,
                        "auto_fade_in_sec": 0.1,
                        "snap_offset_sec": 0.125,
                    })
                })
                .collect::<Vec<_>>(),
            "bpm": 120.0,
            "project_sec": 1.0,
        }))
        .unwrap()
    }

    fn host_fields(fade_in: f64) -> ClipFadeFields {
        ClipFadeFields {
            item_gain: 1.0,
            fade_in_sec: fade_in,
            ..ClipFadeFields::default()
        }
    }

    /// **回归：补丁只覆盖它说得出来的那几条。**
    ///
    /// 【现场原形】宿主几何缓存这一轮只覆盖了一部分 clip（其余还没求解出来）。旧实现
    /// 交出的是一整份时间线，于是没覆盖到的那几条被写成装配刚产出的 0 —— 用户看到
    /// 「只有一部分 clip 的淡变闪了」。
    #[test]
    fn a_partial_projection_never_overwrites_an_unprojected_clip() {
        let mut timeline = fade_timeline(&["ui-ara-item-a", "ui-ara-item-b"]);
        let projection = FadeProjection {
            revision: 7,
            expected: 2,
            clips: [("ara-item-a".to_string(), host_fields(0.9))]
                .into_iter()
                .collect(),
        };
        apply_fade_projection(&mut timeline, &projection, "ui-");
        assert_eq!(timeline.clips[0].fade_in_sec, 0.9, "覆盖到的那条按宿主更新");
        assert_eq!(
            timeline.clips[1].fade_in_sec, 0.25,
            "没覆盖到的那条一个字都不许动"
        );
        assert_eq!(timeline.clips[1].fade_out_sec, 0.5);
        assert_eq!(timeline.clips[1].auto_fade_in_sec, 0.1);
        assert_eq!(timeline.clips[1].snap_offset_sec, 0.125);
    }

    /// 全覆盖时宿主值必须落地 —— 防止「为了不写 0 干脆不写」。
    #[test]
    fn a_full_projection_still_applies_the_host_values() {
        let mut timeline = fade_timeline(&["ui-ara-item-a", "ui-ara-item-b"]);
        let projection = FadeProjection {
            revision: 9,
            expected: 2,
            clips: [
                ("ara-item-a".to_string(), host_fields(0.9)),
                ("ara-item-b".to_string(), host_fields(0.0)),
            ]
            .into_iter()
            .collect(),
        };
        assert_eq!(projection.covered(), 2);
        apply_fade_projection(&mut timeline, &projection, "ui-");
        assert_eq!(timeline.clips[0].fade_in_sec, 0.9);
        assert_eq!(
            timeline.clips[1].fade_in_sec, 0.0,
            "宿主**明确说** 0 的时候必须写 0：空补丁与 0 值补丁是两件事"
        );
    }

    /// **本轮的契约：空补丁 ≠ 全 0 补丁。**
    ///
    /// 【为什么这条是本轮的核心】旧实现把「这一轮没有几何」表达成「一整份淡变为 0 的
    /// 时间线」，于是「没有答案」被读成「答案是 0」。这条用例把两者钉成不同的类型：
    /// `clips` 为空 ⇒ 一个字段都不许变。
    #[test]
    fn an_empty_projection_is_not_a_zero_projection() {
        let before = fade_timeline(&["ui-ara-item-a", "ui-ara-item-b"]);
        let mut after = before.clone();
        let projection = FadeProjection {
            revision: 11,
            expected: 2,
            clips: std::collections::BTreeMap::new(),
        };
        assert_eq!(projection.covered(), 0);
        assert!(
            projection.clips.is_empty(),
            "空补丁必须是空的，不是一份全 0 的时间线"
        );
        apply_fade_projection(&mut after, &projection, "ui-");
        for (left, right) in before.clips.iter().zip(after.clips.iter()) {
            assert_eq!(left.fade_in_sec, right.fade_in_sec);
            assert_eq!(left.fade_out_sec, right.fade_out_sec);
            assert_eq!(left.auto_fade_in_sec, right.auto_fade_in_sec);
            assert_eq!(left.auto_fade_out_sec, right.auto_fade_out_sec);
            assert_eq!(left.snap_offset_sec, right.snap_offset_sec);
        }
    }

    /// 命名空间不匹配的 clip 永远不在补丁的管辖范围内（跨文档 / 跨实例的 id 不许互串）。
    #[test]
    fn a_clip_outside_the_namespace_is_never_touched() {
        let mut timeline = fade_timeline(&["other-ara-item-a"]);
        let projection = FadeProjection {
            revision: 3,
            expected: 1,
            clips: [("ara-item-a".to_string(), host_fields(0.9))]
                .into_iter()
                .collect(),
        };
        apply_fade_projection(&mut timeline, &projection, "ui-");
        assert_eq!(timeline.clips[0].fade_in_sec, 0.25);
    }

    /// **WP-5 回归：旧的 `region_items → ui_tracks` 反向取锁不再阻塞。**
    ///
    /// 现场的三锁环里，`publish_host_audio` 先持 `region_items` 再等 `ui_tracks`，
    /// 而 `present_host_inventory` 正持着 `ui_tracks` 等 `region_items`。现在两张表
    /// 都是 Arc 快照：读者只在 clone 的那一刻取锁，不跨表持有。这里让一个线程持着
    /// `ui_tracks` 再取 `region_items`，同时让发布线程跑完 —— 旧实现会在后者等
    /// `ui_tracks` 时把两边一起锁死。
    #[test]
    fn publish_host_audio_does_not_block_region_items() {
        use std::sync::mpsc;
        let document = Arc::new(DocumentSession::new(40_105));
        let (holding, holding_rx) = mpsc::channel();
        let (proceed, proceed_rx) = mpsc::channel();
        let (holder_done, holder_done_rx) = mpsc::channel();
        let holder = {
            let document = Arc::clone(&document);
            std::thread::spawn(move || {
                let tracks = document
                    .ui_tracks
                    .lock_or_recover_ranked(crate::sync::LockRank::UiTracks);
                let _ = holding.send(());
                let _ = proceed_rx.recv_timeout(std::time::Duration::from_secs(5));
                // 旧 publish_host_audio 会持 region_items 等 ui_tracks；若它仍那样，
                // 这一句将永远拿不到 region_items。
                let _items = document
                    .region_items
                    .lock_or_recover_ranked(crate::sync::LockRank::RegionItems);
                drop(tracks);
                let _ = holder_done.send(());
            })
        };
        assert!(holding_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .is_ok());
        let (published, published_rx) = mpsc::channel();
        let publisher = {
            let document = Arc::clone(&document);
            std::thread::spawn(move || {
                let _ = document.publish_host_audio(None);
                let _ = published.send(());
            })
        };
        // 给发布线程时间走到第二张表；旧实现在这里会卡在 ui_tracks 上。
        std::thread::sleep(std::time::Duration::from_millis(80));
        let _ = proceed.send(());
        assert!(
            published_rx
                .recv_timeout(std::time::Duration::from_secs(2))
                .is_ok(),
            "publish_host_audio 没有返回：它仍持着 region_items 等 ui_tracks"
        );
        assert!(
            holder_done_rx
                .recv_timeout(std::time::Duration::from_secs(2))
                .is_ok(),
            "持 ui_tracks 的线程拿不到 region_items：快照仍在跨表持锁"
        );
        // 失败时这里会挂死；成功后线程都已结束。
        if !holder.is_finished() || !publisher.is_finished() {
            return;
        }
        let _ = holder.join();
        let _ = publisher.join();
    }

    /// **WP-5 回归：三线程重现 00:36:38 的三角，旧实现挂死、新实现有界完成。**
    ///
    /// T1 持 `transaction` 走 `workspace_timeline_locked`（transaction → timeline →
    /// region_items），T2 走 `publish_host_audio`（快照），T3 走
    /// `present_host_inventory`（旧实现持 ui_tracks → 再取 region_items）。
    #[test]
    fn three_thread_lock_order_no_cycle() {
        use std::sync::mpsc;
        let document = Arc::new(DocumentSession::new(40_106));
        let host = crate::host::MockHost::new();
        host.enable_media();
        host.clear_markers();
        host.inventory_enabled.set(true);
        let api = Arc::new(host.client());
        let mut track = api.ui_track(&|| true).unwrap();
        track.id = "track".into();
        Arc::make_mut(
            &mut *document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
        )
        .insert(track.guid.clone(), track);
        *document
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline) =
            Some(TimelineState::default());
        let barrier = Arc::new(std::sync::Barrier::new(3));
        let (done, done_rx) = mpsc::channel();
        const ROUNDS: usize = 40;
        let mut threads = Vec::new();
        {
            let document = Arc::clone(&document);
            let barrier = Arc::clone(&barrier);
            let done = done.clone();
            threads.push(std::thread::spawn(move || {
                for _ in 0..ROUNDS {
                    barrier.wait();
                    let _transaction = document.transaction.lock_or_recover_named(
                        crate::sync::DOCUMENT_TRANSACTION,
                        crate::sync::LockRank::Transaction,
                    );
                    let _ = document.workspace_timeline_locked();
                }
                let _ = done.send(());
            }));
        }
        {
            let document = Arc::clone(&document);
            let barrier = Arc::clone(&barrier);
            let done = done.clone();
            threads.push(std::thread::spawn(move || {
                for _ in 0..ROUNDS {
                    barrier.wait();
                    let _ = document.publish_host_audio(None);
                }
                let _ = done.send(());
            }));
        }
        {
            let document = Arc::clone(&document);
            let barrier = Arc::clone(&barrier);
            let done = done.clone();
            threads.push(std::thread::spawn(move || {
                for _ in 0..ROUNDS {
                    barrier.wait();
                    let mut timeline = TimelineState::default();
                    document.present_host_inventory(&mut timeline, "");
                }
                let _ = done.send(());
            }));
        }
        for worker in 0..3 {
            assert!(
                done_rx
                    .recv_timeout(std::time::Duration::from_secs(5))
                    .is_ok(),
                "worker {worker} 没有在有界时间内完成：三线程锁环仍然存在"
            );
        }
        for thread in threads {
            let _ = thread.join();
        }
    }
}
/// 把非 ARA 工作区里的 MIDI item 投影成编辑器时间线。
///
/// ARA 的 present_host_inventory 以 region 为身份来源，而普通插入没有 region；
/// 把 MIDI-only 轨道塞进那条函数会让音频可见性规则跟着变。这里只做一件事：
/// 把工作区里的 target 变成可编辑的 MIDI 片段。
pub(crate) fn present_host_midi(
    timeline: &mut hifishifter_kernel::state::TimelineState,
    workspace: &crate::host::midi_workspace::HostMidiWorkspace,
    namespace: &str,
) {
    let prefix = |id: &str| format!("{namespace}{id}");
    for host_track in workspace.tracks() {
        let targets: Vec<_> = workspace
            .targets()
            .filter(|target| target.track_guid == host_track.guid)
            .collect();
        if targets.is_empty() {
            continue;
        }
        let track_id = prefix(&format!("host-track-{}", host_track.guid));
        if !timeline.tracks.iter().any(|track| track.id == track_id) {
            if let Ok(mut track) =
                serde_json::from_value::<hifishifter_kernel::state::Track>(serde_json::json!({
                    "id": track_id,
                    "name": host_track.name,
                    "order": host_track.order,
                    "compose_enabled": false,
                }))
            {
                track.parent_id = host_track
                    .parent_guid
                    .as_ref()
                    .map(|guid| prefix(&format!("host-track-{guid}")));
                timeline.tracks.push(track);
            }
        }
        for target in targets {
            // 同一 item 已被 ARA 音频层认领时，音频层优先，避免同一实体两条 clip。
            let guid = target
                .clip_id
                .strip_prefix("host-item-")
                .unwrap_or(&target.clip_id);
            if timeline
                .clips
                .iter()
                .any(|clip| clip.id.ends_with(&format!("ara-item-{guid}")))
            {
                continue;
            }
            let clip_id = prefix(&target.clip_id);
            if !timeline.clips.iter().any(|clip| clip.id == clip_id) {
                let Some(mut clip) =
                    materialise_presented_clip(&target.item, &clip_id, &track_id, &prefix)
                else {
                    continue;
                };
                clip.track_id = track_id.clone();
                clip.name = if !target.item_name.trim().is_empty() {
                    target.item_name.clone()
                } else {
                    target.take_name.clone()
                };
                if let Some(data) = target.data() {
                    clip.set_midi_take(data.clone());
                }
                timeline.clips.push(clip);
            }
            let Some(clip) = timeline.clips.iter_mut().find(|clip| clip.id == clip_id) else {
                continue;
            };
            clip.track_id = track_id.clone();
            clip.start_sec = target.start_sec;
            clip.length_sec = target.length_sec;
            clip.playback_rate = target.playback_rate as f32;
            clip.reversed = target.reversed;
            clip.loop_enabled = target.item.geometry.loop_source;
            clip.muted = target.item.geometry.muted;
            clip.source_path = None;
            if !target.item_name.trim().is_empty() {
                clip.name = target.item_name.clone();
            } else if !target.take_name.trim().is_empty() {
                clip.name = target.take_name.clone();
            }
            if let Some(data) = target.data() {
                clip.set_midi_take(data.clone());
            }
            timeline.project_sec = timeline
                .project_sec
                .max(target.start_sec + target.length_sec);
        }
    }
}
