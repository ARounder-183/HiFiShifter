import { resolveClipContentKind } from "../../utils/clipContentKind";
/**
 * 宿主音频读数（插件模式）的解析与判定。
 *
 * 【为什么单独一个模块】这份读数有两个消费点 —— 时间轴上方的一次性提示条
 * （`HostAudioNotice`）与片段本身的"等待宿主音频"样式。两处必须对**同一个分类名**
 * 得出同一个结论，否则会出现"提示条说挂错了轨道、片段却看起来正常"这种自相矛盾。
 * 判定逻辑集中在这里，两边都从这里取。
 *
 * 【为什么必须校验分类名】后端将来可能加新的分类。旧前端若把不认识的字符串当成
 * 已知状态渲染，就会给出一条**错误的指引**（用户照着改工程，问题更糟）。所以只认
 * 白名单里的分类名，其余一律当作"本次没带该字段"，沿用上一次已知值。
 */
import type { HostAudioPayload, HostAudioState } from "../../types/api";

/** 已知分类名白名单；与后端 `render::extension::HostAudioState::as_str` 一一对应。 */
export const HOST_AUDIO_STATES: ReadonlySet<string> = new Set<HostAudioState>([
    "ready",
    "connecting",
    "awaiting_regions",
    "folder_parent_without_regions",
    "awaiting_binding",
    "unmatched_regions",
    "awaiting_samples_access",
    "source_read_failed",
    "region_rejected",
    "restore_unresolved",
    "not_bound",
]);

/**
 * 解析后端载荷。返回 `null` 表示"没有可用读数"（字段缺失、分类未知、类型不对），
 * 调用方应沿用上一次已知值而不是清空或猜测。
 */
export function parseHostAudio(raw: unknown): HostAudioPayload | null {
    if (typeof raw !== "object" || raw === null) return null;
    const candidate = raw as {
        state?: unknown;
        waiting_clips?: unknown;
        skipped_clips?: unknown;
        degenerate_clips?: unknown;
        reason?: unknown;
        restore?: unknown;
        age_ms?: unknown;
        progress?: unknown;
    };
    if (typeof candidate.state !== "string" || !HOST_AUDIO_STATES.has(candidate.state)) {
        return null;
    }
    const count = Number(candidate.waiting_clips);
    const skipped = Number(candidate.skipped_clips);
    const payload: HostAudioPayload = {
        state: candidate.state as HostAudioState,
        waiting_clips: Number.isFinite(count) && count > 0 ? Math.floor(count) : 0,
    };
    // 仅在 >0 时带上：0 与"旧后端不带该字段"同义，避免给所有消费端多一个无意义的字段。
    if (Number.isFinite(skipped) && skipped > 0) {
        payload.skipped_clips = Math.floor(skipped);
    }
    const degenerate = Number(candidate.degenerate_clips);
    if (Number.isFinite(degenerate) && degenerate > 0) {
        payload.degenerate_clips = Math.floor(degenerate);
    }
    // 【为什么必须保留 `reason`】它是后端给出的**机器可读**原因码；丢了它，界面只能说
    // "等待宿主音频"这一句话，而这句话同时覆盖"可等"与"用法错了"两种处置相反的处境。
    // 空串与缺失同义（一样按没有处理）。
    if (typeof candidate.reason === "string" && candidate.reason.length > 0) {
        payload.reason = candidate.reason;
    }
    // 【为什么必须保留 `restore`】参数/曲线恢复读数与宿主音频是两件事（前者丢的是
    // 参数、后者丢的是音频），但它出现在同一屏上。缺省 = 本实例没有可报的恢复事实。
    if (candidate.restore && typeof candidate.restore === "object") {
        payload.restore = candidate.restore as HostAudioPayload["restore"];
    }
    // 【读数的年龄必须保留】它回答"这份读数是不是还在更新"。丢掉它，界面上就只剩
    // "等待中"这一句话，而"插件没在跑"与"宿主还没给"会永远同形。
    const age = Number(candidate.age_ms);
    if (Number.isFinite(age) && age >= 0) {
        payload.age_ms = Math.floor(age);
    }
    // 【进度】只在两个数都合理时带上：缺一个就不是一份可读的进度。
    if (candidate.progress && typeof candidate.progress === "object") {
        const progress = candidate.progress as Record<string, unknown>;
        const created = Number(progress.created);
        const assigned = Number(progress.assigned);
        const bound = Number(progress.bound);
        if ([created, assigned, bound].every((value) => Number.isFinite(value) && value >= 0)) {
            payload.progress = {
                created: Math.floor(created),
                assigned: Math.floor(assigned),
                bound: Math.floor(bound),
            };
        }
    }
    return payload;
}

/**
 * 这份读数是不是**已经停止更新**了（返回陈旧的秒数，0 表示新鲜）。
 *
 * 【为什么这条必须存在】读数是插件每 20 ms 重算并写下的。它一旦停摆，屏幕上那份值
 * 会**永久**保持原样 —— 而"永久等待"看起来与"宿主还没给"一模一样。判据放在这里
 * （而不是让每个消费点各写一遍 2000 这个数），是为了让阈值只有一处。
 */
export function staleReadingSeconds(status: HostAudioPayload | null): number {
    const age = status?.age_ms ?? 0;
    if (!Number.isFinite(age) || age <= STALE_READING_MS) return 0;
    return Math.floor(age / 1000);
}

/**
 * 读数超过多久算停摆。
 *
 * 【为什么是 2 s】写者是 20 ms 一拍，2 s 是一百拍。任何一次短暂的忙（一次全量装配、
 * 一次宿主卡顿）都不该触发这条提示；而真正停摆之后，两秒足够让用户看见它。
 */
export const STALE_READING_MS = 2000;
/**
 * 是否有片段被宿主提供了、但插件**无法映射**而跳过（MIDI / 零长度 item…）。
 *
 * 【为什么必须提示】这些片段在插件里根本不存在 —— 用户看到"我明明有这一段"，
 * 界面却什么都没有。不给提示的话，唯一的线索是一行日志。
 */
export function needsSkippedClipsNotice(status: HostAudioPayload | null): number {
    const skipped = status?.skipped_clips ?? 0;
    return Number.isFinite(skipped) && skipped > 0 ? Math.floor(skipped) : 0;
}

/**
 * 有多少片段落在自己素材之外、因此只出静音（I9 的降级）。
 *
 * 【为什么值得单独一条提示】这些片段**看得见**（有名字、有几何、能拖），只是没有
 * 声音 —— 那与"渲染失败 / 插件坏了"在界面上完全同形，而真相是"映射层已经判定它
 * 没有可读素材"（素材被替换、宿主折算误差、浮点尾差）。用户能做的只有一件事：
 * 回宿主里核对那一条 item 的源窗口。
 */
export function needsDegenerateClipsNotice(status: HostAudioPayload | null): number {
    const degenerate = status?.degenerate_clips ?? 0;
    return Number.isFinite(degenerate) && degenerate > 0 ? Math.floor(degenerate) : 0;
}

/**
 * 是否需要"插件挂在轨道组父轨上"这条提示。
 *
 * 【为什么只有这一种情形提示】`awaiting_regions` 是加载过程中的正常中间态（状态栏
 * 已有的 `等待宿主音频` 读数覆盖了它），为它弹一条横条只会在每次打开工程时打扰用户。
 * 而 folder 父轨是**用法问题**：症状（轨道和片段都看得见、能拖、但没内容）极具
 * 误导性，不给提示用户根本无从判断。
 */
export function needsFolderTrackNotice(status: HostAudioPayload | null): boolean {
    return status?.state === "folder_parent_without_regions";
}

/**
 * 是否需要"宿主分配了区域，但没有一条能对上宿主片段"这条提示。
 *
 * 【为什么必须与 folder 父轨那条分开】两者的用户可见症状相同（片段是空的、能拖、
 * 没内容），但事实不同：folder 那条是"一个区域都没拿到"，这条是"拿到了但对不上"
 * （folder 父轨的 FX 会拿到整组区域，而候选片段数少于区域数，或几何不相等）。
 * 提示要给出**正确的原因**，否则用户会去改一件无关的事。
 *
 * 【为什么必须有它】这个读数此前**只存在于日志里** —— 而且是刷屏的那两条
 * （后端 `BindingReport`）。界面上没有任何对应物：时间线是空的，没有任何说明。
 */
export function needsUnmatchedRegionsNotice(status: HostAudioPayload | null): boolean {
    return status?.state === "unmatched_regions";
}

/**
 * 是否需要"宿主授权了样本，但插件读不出来"这条提示。
 *
 * 【为什么必须与 `awaiting_samples_access` 分开】前者是**终态故障**（等下去不会好），
 * 后者是正常加载中间态。把它们都说成"等待宿主音频"会让用户永远等一个不会来的结果。
 */
export function needsSourceReadFailedNotice(status: HostAudioPayload | null): boolean {
    return status?.state === "source_read_failed";
}

/**
 * 是否需要"本插件拒收了 region"这条提示。
 *
 * 【为什么必须与 `awaiting_regions` 分开】两者在界面上长得一样（都在等），但处置
 * 相反：`awaiting_regions` 该继续等，`region_rejected` 再等也不会来 ——
 * 用户唯一能做的是重载插件。混成一句话会让用户无限期等一个永不到达的东西。
 */
export function needsRegionRejectedNotice(status: HostAudioPayload | null): boolean {
    return status?.state === "region_rejected";
}

/**
 * 是否需要"上一次保存的参数/曲线没能读回来"这条提示。
 *
 * 【为什么必须单列】它和上面几条的**症状不同**：音频通路是通的（片段有内容、能播），
 * 用户丢的是参数与曲线。不提示的话，唯一的线索是一行后端日志 —— 而用户会以为自己
 * 记错了设置。
 */
export function needsRestoreUnresolvedNotice(status: HostAudioPayload | null): boolean {
    return status?.state === "restore_unresolved";
}

/**
 * 是否需要"这个实例根本没有绑定到 ARA 文档"这条提示。
 *
 * 【为什么必须与 `awaiting_regions` 分开】后者是"宿主还没分配 region，继续等会来"；
 * 这一态是 bind 失败 / 文档控制器缺失 / 旧文档仍占着实例 —— 再等也不会来，用户
 * 唯一能做的是重载插件。把终态显示成无限期等待，正是本轮要修的用户体验问题。
 */
export function needsNotBoundNotice(status: HostAudioPayload | null): boolean {
    return status?.state === "not_bound";
}

/**
 * 该片段是否**没有可画的音频源**。
 *
 * 【判据沿用既有的 `source_path` 缺失】占位片段没有 `source_path`（见后端
 * `present_host_inventory` 与 `retain_display_waveforms`：未经 ARA 授权不得读 PCM）。
 *
 * MIDI / 音高参考片段同样没有 `source_path`，但它有音符内容可画，不该被标成无源占位。
 *
 * 【这是纯呈现判据】插件里它表示"宿主还没给音频"，独立 App 里它表示"媒体源缺失"。
 * 两者画同一个无源斜纹占位，但悬停文案必须分开 —— 见 [`hostMediaState`]。
 */
export function needsAudioPlaceholder(clip: {
    sourcePath?: string | null;
    midiContentKind?: "midi_take" | "pitch_reference" | string | null;
    midiNoteCount?: number | null;
    midiTakeNoteCount?: number | null;
}): boolean {
    // 判据与 `hostMediaState` 共用同一个内容分类：MIDI 内容永远不是无源音频。
    if (resolveClipContentKind(clip) !== "audio") return false;
    return !clip.sourcePath?.trim();
}

/**
 * 插件模式：该片段是否**仍在等宿主音频**。
 *
 * 独立 App 没有宿主可等 —— 同样的"没有 source_path"只能说明媒体源缺失。
 * 把形态判断放在这里，而不是让调用方各自猜，才能保证 ARA 文案永远不出现在独立 App。
 */
export function isAwaitingHostAudio(
    clip: {
        sourcePath?: string | null;
        midiContentKind?: "midi_take" | "pitch_reference" | string | null;
        midiNoteCount?: number | null;
        midiTakeNoteCount?: number | null;
    },
    pluginMode: boolean,
): boolean {
    return pluginMode && needsAudioPlaceholder(clip);
}

/**
 * 后端给出的逐 clip 宿主媒体分类；与 `render::editor::workspace` 一一对应。
 *
 * `midi_ready` 是**内容就绪但音频通路不适用**：MIDI item 在宿主里没有可授权的
 * PCM，所以"缺 source_path"是它的正常形状。它与 `ready` 在"要不要取波形"上
 * 结论相反，因此必须是独立的一档 —— 混进 `ready` 会让"8 条 clip 全就绪"
 * 看起来像 8 条都有音频。
 */
export const HOST_MEDIA_STATES: ReadonlySet<string> = new Set([
    "ready",
    "midi_ready",
    "pending",
    "unavailable",
]);

export type HostMediaState =
    | "ready"
    | "midi_ready"
    | "pending"
    | "unavailable"
    /** 独立 App 的音频片段没有可用的 source_path：媒体源缺失，不是宿主在分配。 */
    | "source_missing";

/**
 * 该片段为什么没有（或已有）音频。
 *
 * 【为什么不能只用一个布尔】"没有 `source_path`"同时命中的情形里，只有一种是故障：
 * - `pending` —— 刚分割/裁切/粘贴，宿主还在分配 region。**在途**，会自己好。
 * - `unavailable` —— FX 挂在 folder 父轨上，本实例**永远**拿不到组内音频。**用法问题**。
 * - `ready` —— 正常。
 *
 * 三者此前共用一句"等待 REAPER 提供音频（未分配 ARA 区域）"，于是"我刚分割了一下"
 * 看起来像"插件坏了"。分类名由后端给（语言无关），文案在这里查 catalog。
 *
 * 【为什么没有"倒放"这一态】倒放现在由本插件渲染（内核装配期翻转），与正放同为
 * `ready`。方向是纯渲染输入，不是用户需要处置的状态。
 *
 * 形态由调用方显式传入：只有插件模式才读后端分类。独立 App 没有宿主，
 * 没有 `source_path` 只能是 `source_missing` —— 绝不借用宿主的"等待"文案。
 */
export function hostMediaState(
    clip: {
        sourcePath?: string | null;
        midiContentKind?: "midi_take" | "pitch_reference" | string | null;
        midiNoteCount?: number | null;
        midiTakeNoteCount?: number | null;
        hostMedia?: string | null;
    },
    pluginMode: boolean,
): HostMediaState {
    // 【MIDI 内容永远不是"等宿主音频"】MIDI item 在宿主里没有可授权的音频源，
    // 所以"缺 source_path"是它的正常形状。后端已经按同一判据给 `midi_ready`，
    // 这里再兜一次：旧载荷 / 竞态里的 `pending` 不该把 MIDI 片段渲染成占位。
    if (resolveClipContentKind(clip) !== "audio") return "midi_ready";
    // 【独立 App 没有宿主】这里必须先判形态，不能先读 host_media，也不能回落到
    // pending：一份从插件工程拷来的载荷可能残留 host_media；而独立 App 里
    // "没有 source_path"是**本地媒体源缺失**，唯一正确的下一步是重新链接/替换媒体，
    // 不是等一个永远不存在的宿主。
    if (!pluginMode) {
        return needsAudioPlaceholder(clip) ? "source_missing" : "ready";
    }
    const raw = clip.hostMedia;
    if (typeof raw === "string" && HOST_MEDIA_STATES.has(raw)) {
        return raw as HostMediaState;
    }
    // 【缺字段只能推"在途"，不能推"拿不到了"】
    //
    // "unavailable" 是一句**断言**（宿主要么没分配、要么用法错了、要么读不出来），
    // 它对应的文案是"等待宿主提供音频"。而"这份载荷没带 host_media"只是"这一轮
    // 没说"—— 直接推成 unavailable，会让任何一条没来得及装饰的 clip 都显示成
    // "等待"，而 20 轮排查里那个"所有 Clip 都在等"的症状正是这么来的。
    // 缺字段 ⇒ pending（在途，会自己好），只有后端明确说 unavailable 才允许断言。
    return isAwaitingHostAudio(clip, true) ? "pending" : "ready";
}

/**
 * `unavailable` 的**原因码**；与后端 `decorate_host_media_locked` 一一对应。
 *
 * 【为什么要有原因码】`unavailable` 单独一句"等待 REAPER 提供音频"回答不了用户最需要
 * 的那个问题：该等、该改用法、还是该撤销。原因码把三种完全不同的处置分开：
 * - `take_switched` —— 宿主换了这一条的当前 Take，而 ARA 尚未重新认领
 *   （典型来源：REAPER 的"倒放 Item 为新 Take"）。**可操作**：撤销或再编辑一次。
 * - `unclaimed` —— 这个 item 从未被本实例的 ARA region 认领。
 * - `folder_parent` —— FX 挂在 folder 父轨，本实例永远拿不到组内音频。**用法问题**。
 * - `awaiting_region` —— 等超时了仍没有 region；多半是宿主侧出了别的岔子。
 * - `source_read_failed` —— ARA 已授权样本访问，但读取失败（宿主样本侧故障）。
 *   与 `awaiting_region` 分开：这里不是"还没轮到它"，而是"拿不到就是拿不到"。
 * - `source_revoked` —— 宿主**暂时**收回了样本访问（后台、undo 历史、宿主整理缓存）。
 *   与 `awaiting_region` 分开的理由是处置**相反**：这一条要做的是"等一个 tick，
 *   插件自己会重读"，后者要做的是"去宿主里做一次编辑让 observer 重跑"。
 *   把它们压成一句，正是"后台切回来一直等音频"被误判成"还在分配 region"的原因。
 */
export const HOST_MEDIA_REASONS: ReadonlySet<string> = new Set([
    "take_switched",
    "unclaimed",
    "folder_parent",
    "awaiting_region",
    "source_read_failed",
    "source_revoked",
]);

export type HostMediaReason =
    | "take_switched"
    | "unclaimed"
    | "folder_parent"
    | "awaiting_region"
    | "source_read_failed"
    | "source_revoked";

/**
 * 该片段 `unavailable` 的原因码；未知或缺失返回 `null`（调用方退回通用文案）。
 */
export function hostMediaReason(clip: { hostMediaReason?: string | null }): HostMediaReason | null {
    const raw = clip.hostMediaReason;
    if (typeof raw === "string" && HOST_MEDIA_REASONS.has(raw)) {
        return raw as HostMediaReason;
    }
    return null;
}
