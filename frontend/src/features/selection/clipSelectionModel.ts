/**
 * 时间轴 Clip 的**选择快照**（唯一真值）。
 *
 * # 为什么需要它
 *
 * 旧状态是三个字段：
 *
 * ```ts
 * selectedClipId: string | null;
 * multiSelectedClipIds: string[];
 * multiSelectionIntentional: boolean;
 * ```
 *
 * 它们可以组合出至少五种互相矛盾的状态：单选但 multi 非空、multi 空但 selected
 * 非空、intentional 为 true 但集合为空、焦点不在集合里……渲染层只能靠
 * `selectedClipId === id || multi.includes(id)` 这种"或"去兜底，于是
 * **Ctrl 框选把 multi 清空之后，最后点击的那条 clip 仍然留着描边** —— 用户报告的
 * "框选全取消，还剩一个"正是这个组合。
 *
 * 现在只有一个快照：`ids` 是"被选中的全部"，`primaryId` 是"焦点"，
 * `anchorId` 是 Shift 范围选择的锚点。`ids.length === 0` 是**合法状态**，
 * 此时 `primaryId` 必须为 null —— 于是"焦点还在、但它没被选中"这种视觉谎言
 * 从类型上就不成立了。
 *
 * # 与旧字段的关系
 *
 * `session.clipSelection` 是唯一真值；`selectedClipId` / `multiSelectedClipIds` /
 * `multiSelectionIntentional` 保留为**投影**（由同一个 reducer 一次性写入），
 * 供尚未迁移的消费者读取。投影永远由快照推导，因此不可能再出现两个真值打架。
 *
 * # 选择语法（与 MIDI 音符选择同一张表）
 *
 * | 输入 | 结果 | 锚点 |
 * |---|---|---|
 * | 普通点击对象 | `ids = [对象]`，`primary = 对象` | `anchor = 对象` |
 * | Ctrl / ⌘ 点击对象 | 翻转该对象；`primary` 取翻转后末位 | 保持 |
 * | Shift 点击对象 | 锚点 → 点击点的矩形内全部**替换**当前集合 | `anchor = 对象` |
 * | 框选（无修饰键） | `ids = 命中` | 保持 |
 * | 框选 + Ctrl | `ids = 原集合与命中集的对称差` | 保持 |
 * | 框选 + Shift | `ids = 命中`（范围替换，不是追加） | `anchor = 框起点对象 / 原点` |
 * | 空白点击 | 清空集合与焦点 | `anchor = 空白点` |
 */

/** 一次框选的合并方式。**只有两种**：替换与翻转。 */
export type MarqueeCombineMode = "replace" | "toggle";

/** Clip 选择快照。 */
export interface ClipSelectionSnapshot {
    /** 当前真正被选中的全部 Clip（顺序 = 选择顺序，末位优先作为主目标）。 */
    readonly ids: readonly string[];
    /** 焦点 / 主目标；null = 没有焦点。必须为 null 或出现在 `ids` 中。 */
    readonly primaryId: string | null;
    /** 这次选择是否由用户显式选择产生（区别于粘贴 / 导入 / 分割等动作填充）。 */
    readonly intentional: boolean;
    /** Shift 范围选择的锚点；null = 没有锚点。 */
    readonly anchorId: string | null;
}

/** 空选择（合法状态）。 */
export const EMPTY_CLIP_SELECTION: ClipSelectionSnapshot = {
    ids: [],
    primaryId: null,
    intentional: false,
    anchorId: null,
};

/**
 * 收敛一份快照：去重、修正 primary 与 anchor。
 *
 * 【为什么 primary 的兜底是"末位"而不是"第一个"】`ids` 的顺序是选择顺序，
 * 末位就是用户最后碰的那个对象。焦点跟着它走符合"我刚点了它"的直觉。
 */
export function normalizeClipSelection(input: ClipSelectionSnapshot): ClipSelectionSnapshot {
    const ids = [...new Set(input.ids.filter((id): id is string => Boolean(id)))];
    const primaryId =
        input.primaryId != null && ids.includes(input.primaryId)
            ? input.primaryId
            : (ids[ids.length - 1] ?? null);
    return {
        ids,
        primaryId,
        intentional: input.intentional,
        anchorId: input.anchorId != null && ids.includes(input.anchorId) ? input.anchorId : null,
    };
}

/** 只选中一个对象（普通点击）。 */
export function selectOnlyClip(id: string): ClipSelectionSnapshot {
    return { ids: [id], primaryId: id, intentional: true, anchorId: id };
}

/** 清空选择与焦点（空白点击 / Esc）。 */
export function clearClipSelection(): ClipSelectionSnapshot {
    return EMPTY_CLIP_SELECTION;
}

/** 用给定集合替换选择（框选 / 全选 / 动作填充）。 */
export function replaceClipSelection(
    ids: readonly string[],
    options: { readonly intentional?: boolean } = {},
): ClipSelectionSnapshot {
    const unique = [...new Set(ids.filter(Boolean))];
    return normalizeClipSelection({
        ids: unique,
        primaryId: unique[unique.length - 1] ?? null,
        intentional: options.intentional ?? true,
        anchorId: null,
    });
}

/**
 * Ctrl / ⌘ 点击：翻转该对象。
 *
 * 【为什么 primary 取翻转后的末位】翻转掉的若是当前主目标，焦点必须落到仍然
 * 存在的末位上；否则 `primaryId` 会指向一个已经不在集合里的 id —— 那正是
 * "焦点还在、但它没被选中"的来源。
 */
export function toggleClipInSelection(
    current: ClipSelectionSnapshot,
    id: string,
): ClipSelectionSnapshot {
    const ids = [...current.ids];
    const at = ids.indexOf(id);
    if (at >= 0) ids.splice(at, 1);
    else ids.push(id);
    return normalizeClipSelection({
        ids,
        primaryId: at >= 0 ? null : id,
        intentional: true,
        anchorId: current.anchorId,
    });
}

/**
 * Shift 点击：从锚点到点击点的范围**替换**当前集合。
 *
 * 【为什么不是追加】时间轴的 Shift 一直是"取消其它选择、把这一段全选上"。
 * 追加会让"我想选这一句"变成"我又多选了一句"，而用户看不到自己原来选了什么。
 */
export function selectClipRange(
    rangeIds: readonly string[],
    targetId: string,
): ClipSelectionSnapshot {
    const ids = [...new Set(rangeIds.filter(Boolean))];
    return normalizeClipSelection({
        ids,
        primaryId: targetId,
        intentional: true,
        anchorId: targetId,
    });
}

/**
 * 按 id 集合合并框选结果（与按索引的 `mergeMarqueeIndices` 同构）。
 *
 * `replace` = 用命中集替换；`toggle` = 与旧集合做对称差。
 */
export function mergeClipSelection(args: {
    readonly origin: readonly string[];
    readonly hits: readonly string[];
    readonly mode: MarqueeCombineMode;
}): ClipSelectionSnapshot {
    const hits = [...new Set(args.hits.filter(Boolean))];
    if (args.mode === "replace") {
        return replaceClipSelection(hits);
    }
    const next = new Set(args.origin);
    for (const id of hits) {
        if (next.has(id)) next.delete(id);
        else next.add(id);
    }
    return normalizeClipSelection({
        ids: [...next],
        primaryId: null,
        intentional: true,
        anchorId: null,
    });
}

/** 快照里是否包含某个对象（渲染层唯一该问的问题）。 */
export function isClipSelected(selection: ClipSelectionSnapshot, id: string): boolean {
    return selection.ids.includes(id);
}
