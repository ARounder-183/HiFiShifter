/**
 * 视图与设置：缩放、音高视图、内容长度、行栈、通道过滤、预览。
 *
 * 它们改的是"看见什么"与"偏好是什么"，不动音符 —— 因此没有一条会进撤销栈。
 */
import { projectToSourceInClip } from "../../../../features/timeline/clipConsumption";
import {
    addMidiLane,
    removeMidiLane,
    updateMidiLane,
    type MidiLaneSource,
    type MidiLaneSpec,
} from "../../../../features/midiEditor/lanes";
import { type MidiNote } from "../../../../features/midiEditor/types";
import { pitchSourceChannelMask } from "../../../../features/midiEditor/pitchSource";
import { resolveTakeExtent } from "../../../../features/midiEditor/takeExtent";
import { contentEndSec, resolveTakeLength } from "../../../../features/midiEditor/takeLength";

import {
    abandonTakeLengthDisplay,
    beginTakeLengthPending,
} from "../../../../features/midiEditor/takeLengthDisplay";
import { patchMidiSettings, patchPreview, type MidiCommandContext } from "./context";

/**
 * 只显示选区里出现的那几路通道（M-05）。
 *
 * 【为什么"隐藏其余"而不是一个可见性矩阵】用户想说的永远是"我只想编这条贝斯"，
 * 而选区已经表达了"这条贝斯是哪几路"。矩阵是查表工具，不是动作。
 */
export function hideUnselectedChannels(ctx: MidiCommandContext) {
    // 同一个数组既是菜单的准入判据，也是这里写下去的掩码（I25）。
    const mask = pitchSourceChannelMask(ctx.selectionChannels);
    if (mask === 0) return;
    patchMidiSettings(ctx, { visibleChannels: mask });
    /*
     * 藏起来之后必须说一句（D-12）。
     *
     * 【为什么这条反馈不是装饰】这条命令的**直接效果是让音符从屏幕上消失**。
     * 用户看到一条空卷帘时，唯一合理的推断是"导入失败 / 数据丢了"；而它其实只是
     * 被过滤掉了。状态片还会常驻一条"已隐藏 N 个通道"，这句是一次性确认。
     */
    ctx.showNotice(ctx.t("midi_hidden_channels_notice"));
}

/** 恢复"全部通道可见"。 */
export function showAllChannels(ctx: MidiCommandContext) {
    patchMidiSettings(ctx, { visibleChannels: 0xffff });
}

/**
 * 缩放至 take：把**这份 take** 铺满视口。
 *
 * 【为什么不是 `(0, lengthSec)`】`lengthSec` 是工程域长度。在 rate = 2、
 * sourceStart > 0 或裁剪的片段上，编辑器画的是源域 —— 从 0 开始适配会让内容整体
 * 跑到视口右侧，用户点「适配」之后看到的是片段之前的一片空白。
 *
 * 【为什么不是取用窗口】窗口在 Loop 片段上只有一个周期，Slip 之后还会整块移动。
 * 按它适配等于让「适配」的结果取决于片段怎么摆 —— 而用户按这个键时想的是
 * 「让我看见这份 take」。
 */
export function zoomToFit(ctx: MidiCommandContext) {
    const { baseNotes, viewportRef } = ctx;
    const notes = baseNotes();
    /*
     * 适配读的是**内容**（take 首尾 + 内容长度），不是画布。
     *
     * 【为什么内容长度要走 resolveTakeLength】画布现在是"take / 工程 / 草稿"三者的
     * 最大值（可能很远），按它适配等于让「适配」把内容缩成一条缝。内容长度是内容
     * 事实，`resolveTakeLength` 保证它已经把最后一个音符并进来。
     */
    const expression = ctx.expressionEventsRef.current;
    const extent = resolveTakeExtent({
        notes,
        expression,
        takeLengthSec: resolveTakeLength({
            explicitLengthSec: ctx.snapshotRef.current?.data?.lengthSec ?? 0,
            notes,
            expression,
        }),
    });
    viewportRef.current.zoomToRange(extent.startSec, extent.endSec);
    const pitches = notes.map((note) => note.note);
    if (pitches.length > 0) {
        viewportRef.current.zoomToPitchRange(Math.min(...pitches), Math.max(...pitches));
    }
}

/**
 * 内容长度的**唯一写路径**。
 *
 * 工具条字段、标尺手柄、溢出菜单、右键菜单都调用这一个函数；没有任何第二处
 * 拼 `set_length` 补丁。这既是"内容长度只有一个写入口"的实现，也是它的理由：
 * 两处各自拼补丁，迟早会有一处忘记走 `resolveTakeLength`，于是用户看到
 * "我把内容长度拖到 2 秒，它自己弹回 12 秒"（被内容末端抬高）却没有任何提示。
 *
 * 【为什么提交前先夹一次】夹取是**同一份算术**（`resolveTakeLength`），
 * 与后端 `normalize()` 逐字同构。前端先夹，用户看到的光标位置就是他松手后
 * 得到的位置；后端再夹一次是幂等的。
 *
 * 【为什么"先解释、再判无变化"】旧实现先比"夹完的值 == 当前值"就早退，于是
 * **缩短到内容末端之下**这条最常见的误操作既不写、也不提示 —— 用户拖到 2 秒，
 * 松手弹回 12 秒，一句话都没有。现在先说清"它不能更短"，再判"这一改有没有意义"。
 *
 * 【草稿态没有 IPC】空编辑器里内容长度是一个纯本地状态（物化时成为新片段长度），
 * 因此这里只 `setDraftTakeLength`。它同样走 `resolveTakeLength`，语义与真 take
 * 逐字相同。
 *
 * 【为什么要有返回值】标尺手柄是一条**位置连续**的线，它的显示值有三层
 * （拖动 → 待回执 → 事实，见 `takeLengthDisplay`）。而"这一改到底会不会落库"
 * 只有这里知道：让调用方去重算一遍 `resolveTakeLength` 等于把夹取算术复制一份。
 *
 * @returns `true` = 真的发出了一笔写（或写了草稿长度），显示层应当等回执；
 *          `false` = 什么都没写（无变化 / 只弹了夹取提示 / 写入被拒），
 *          显示层必须立刻回到事实 —— 否则线会停在一个不存在的数上。
 */
export async function commitTakeLength(
    ctx: MidiCommandContext,
    nextLengthSec: number,
): Promise<boolean> {
    const {
        baseNotes,
        commitOps,
        draftTakeLengthSec,
        setDraftTakeLength,
        showNotice,
        snapshotRef,
        t,
        takeLengthDisplayRef,
    } = ctx;
    const notes = baseNotes();
    // 内容末端包含控制器事件：一条 8 秒处的 CC 同样把内容撑到 8 秒。
    const expression = ctx.expressionEventsRef.current;
    const contentEnd = contentEndSec({ notes, expression });
    const currentEffective = resolveTakeLength({
        explicitLengthSec: draftTakeLengthSec ?? snapshotRef.current?.data?.lengthSec ?? 0,
        notes,
        expression,
    });
    const resolved = resolveTakeLength({ explicitLengthSec: nextLengthSec, notes, expression });

    // ① 先解释"为什么它不会变成你要的那个数"。
    if (nextLengthSec < contentEnd - 1e-6) showNotice(t("midi_take_length_short_notice"));

    // ② 再判"这一改有没有意义"。
    if (Math.abs(resolved - currentEffective) < 1e-9) return false;

    /*
     * 立起"待回执"层：屏幕**先于**回执存在（E-01）。
     *
     * 【为什么在写路径而不是在标尺手柄】这条线的第二层回答的是"我刚放下的那个值"，
     * 而"放下"这件事只有一个定义点 —— 这里。手柄、工具条字段、右键菜单三条入口
     * 因此共享同一层，不会出现"菜单改的那一次没有待回执层、线先停在旧值上"。
     */
    const pending = beginTakeLengthPending(resolved);
    takeLengthDisplayRef.current = pending;

    if (draftTakeLengthSec != null) {
        setDraftTakeLength(resolved);
        return true;
    }
    const written = await commitOps([{ type: "set_length", lengthSec: resolved }]);
    /*
     * 没写（被拒 / 被夹回同一个值）：屏幕必须回到事实，否则线会停在一个不存在的数上。
     * 只在"这一笔立起的仍是当前那一层"时才清 —— 连按时旧回执不能抹掉新的一层。
     */
    if (!written && takeLengthDisplayRef.current === pending) {
        takeLengthDisplayRef.current = abandonTakeLengthDisplay(pending);
    }
    return written;
}

/** 内容长度收口到内容末端（删掉尾部音符之后的一键整理）。 */
export function takeLengthToContent(ctx: MidiCommandContext) {
    void commitTakeLength(
        ctx,
        contentEndSec({ notes: ctx.baseNotes(), expression: ctx.expressionEventsRef.current }),
    );
}

/**
 * 内容长度对齐到播放头。
 *
 * 【为什么与标尺手柄右键的"对齐到播放头"是同一条命令】两者都是"把这条 take 的
 * 内容长度落在播放头所在的那一秒"。手柄那条写在组件里（它有自己的菜单），命令层
 * 这条走命令层 —— 但落点算术只有一个：`projectToSourceInClip` + `commitTakeLength`。
 *
 * 【为什么窗口之外什么都不做】播放头在片段之外时，"播放头那一秒"不是这条 take
 * 里的一秒 —— 拿它当内容长度就是把内容砍到一段用户没在听的地方。
 */
export function takeLengthToPlayhead(ctx: MidiCommandContext) {
    const { consumption, playheadSecRef } = ctx;
    const at = projectToSourceInClip(consumption, playheadSecRef.current);
    if (!at || at.sourceSec <= 0) return;
    void commitTakeLength(ctx, at.sourceSec);
}

/** 内容长度设为选中音符的末端（用一段内容决定循环长度）。 */
export function takeLengthFromSelection(ctx: MidiCommandContext) {
    const { baseNotes, selectedIndices } = ctx;
    const base = baseNotes();
    let end = 0;
    for (const index of selectedIndices()) {
        const note = base[index];
        if (note && Number.isFinite(note.endSec) && note.endSec > end) end = note.endSec;
    }
    if (end <= 0) return;
    void commitTakeLength(ctx, end);
}

/**
 * 适配音域（F-6）：**只**调纵向标尺，横向一动不动。
 *
 * 【为什么需要一个独立的命令】`适配宽度` 顺手也会适配音域，但它的主语是时间；
 * 用户想「把纵向调回内容范围」时不该被迫改变横向缩放。而且时间轴预览的最小跨度
 * 规则（`MIN_PITCH_SPAN_SEMITONES`）故意保守 —— 它宁可把单音符 take 画成细带，
 * 也不把退化的输入放大成夸张的输出。这条命令就是那个保守选择的**显式逃生门**：
 * 用户说「我知道这条只有几个音，按我的意思铺满」。
 *
 * 【为什么读音符而不是读事实层】`zoomToPitchRange` 的语义就是「这几个音铺满视口」，
 * 它天然带 ±1 个半音的留白（见实现里的 `span + 2`）。事实层的 `contentRange` 是同一
 * 组音符的整数对齐结果，两者在这里等价；直接读音符少一次缓存查询，也不会因为
 * 事实层还没算过而拿不到值。
 */
export function fitPitchRange(ctx: MidiCommandContext) {
    const { baseNotes, viewportRef } = ctx;
    const pitches = baseNotes()
        .map((note) => Number(note.note))
        .filter((pitch) => Number.isFinite(pitch));
    if (pitches.length === 0) return;
    viewportRef.current.zoomToPitchRange(Math.min(...pitches), Math.max(...pitches));
}

export function zoomToSelection(ctx: MidiCommandContext) {
    const { baseNotes, selectedIndices, viewportRef } = ctx;
    const indices = selectedIndices();
    const base = baseNotes();
    const picked = indices.map((index) => base[index]).filter(Boolean) as MidiNote[];
    if (picked.length === 0) return;
    viewportRef.current.zoomToRange(
        Math.min(...picked.map((note) => note.startSec)),
        Math.max(...picked.map((note) => note.endSec)),
    );
    viewportRef.current.zoomToPitchRange(
        Math.min(...picked.map((note) => note.note)),
        Math.max(...picked.map((note) => note.note)),
    );
}

/* ── 行栈（增删改）────────────────────────────────────────────── */

/** 行栈的唯一写入路径：一次改动 = 一次设置补丁（随 UI 设置落盘）。 */
function writeLanes(ctx: MidiCommandContext, lanes: readonly MidiLaneSpec[]) {
    patchMidiSettings(ctx, { lanes: [...lanes], laneVisible: true });
}

/** 加一条行（已满 / 源重复时静默不动，菜单项本身也已禁用）。 */
export function addLane(ctx: MidiCommandContext, source: MidiLaneSource) {
    writeLanes(ctx, addMidiLane(ctx.lanes, source));
}

/** 删掉一条行。删到空 = 行栈里没有行（`laneVisible` 不变：隐藏与清空是两件事）。 */
export function removeLane(ctx: MidiCommandContext, id: string) {
    patchMidiSettings(ctx, { lanes: [...removeMidiLane(ctx.lanes, id)] });
}

/** 改一条行的源（id 不变：手势 / 菜单上下文不会指向一个不存在的行）。 */
export function setLaneSource(ctx: MidiCommandContext, id: string, source: MidiLaneSource) {
    writeLanes(ctx, updateMidiLane(ctx.lanes, id, { source }));
}

/** 改一条行的通道过滤（null = 全部通道，只影响显示与命中）。 */
export function setLaneChannel(ctx: MidiCommandContext, id: string, channel: number | null) {
    writeLanes(ctx, updateMidiLane(ctx.lanes, id, { channel }));
}

/** 改一条行的高度（拖动结束时提交一次；拖动中只写 DOM）。 */
export function setLaneHeight(ctx: MidiCommandContext, id: string, heightPx: number) {
    patchMidiSettings(ctx, { lanes: [...updateMidiLane(ctx.lanes, id, { heightPx })] });
}

export function setLaneVisible(ctx: MidiCommandContext, next: boolean) {
    patchMidiSettings(ctx, { laneVisible: next });
}

export function toggleChannelFilter(ctx: MidiCommandContext) {
    const { baseNotes, midiSettings, snapshotRef, previewDraft, selectedIndices, showNotice, t } =
        ctx;
    const current = (previewDraft ?? snapshotRef.current?.data.preview)?.channels ?? 0xffff;
    if (current !== 0xffff) {
        // 关掉过滤：记住这一组，下次左键直接回到它。
        patchMidiSettings(ctx, { lastAudibleChannels: current & 0xffff });
        patchPreview(ctx, { channels: 0xffff });
        return;
    }
    const remembered = midiSettings.lastAudibleChannels & 0xffff;
    if (remembered !== 0xffff && remembered !== 0) {
        patchPreview(ctx, { channels: remembered });
        return;
    }
    const base = baseNotes();
    let mask = 0;
    for (const index of selectedIndices()) {
        const note = base[index];
        if (note) mask |= 1 << (Math.round(note.channel) & 15);
    }
    if (mask === 0) {
        showNotice(t("midi_channel_filter_no_selection"));
        return;
    }
    patchPreview(ctx, { channels: mask });
}

/**
 * 播放头按网格步进（M-07）。
 *
 * 这是**导航**（I30）：它按格走是因为它本身就是"走一格"，不是因为吸附。
 *
 * # 三条语义（旧实现只做到了第一条）
 *
 * 1. **窗口之内按格走**；
 * 2. **走到头就停在头**，不回绕 —— `seekToSource` 自己会做可达性，窗口之外
 *    没有位置，于是光标原地不动。旧实现的注释写着"夹在片段两端"，代码里却没有
 *    任何夹取：播放头在片段之外时，它从**外延值**继续步进，越走越远；
 * 3. **播放头在窗口之外时，第一步落回窗口的入口边缘**。否则这条命令在
 *    "播放头停在别处"时完全无响应 —— 用户按了键，什么都没发生，而且没有任何
 *    东西告诉他为什么。
 */
export function seekByGridStep(ctx: MidiCommandContext, direction: -1 | 1): void {
    const { consumption, grid, playheadSecRef, seekToSource } = ctx;
    const at = projectToSourceInClip(consumption, playheadSecRef.current);
    if (!at) {
        /*
         * 入口边缘：正放时"向右走"从窗口起点进、"向左走"从窗口末端进；倒放相反
         * （倒放片段的源域是递减的，右步进落在更早的源秒）。
         */
        const entersAtStart = direction > 0 !== consumption.reversed;
        seekToSource(entersAtStart ? consumption.passStartSec : consumption.passEndSec);
        return;
    }
    const step = grid.stepSecAt(at.sourceSec);
    seekToSource(at.sourceSec + direction * Math.max(1e-6, step));
}
