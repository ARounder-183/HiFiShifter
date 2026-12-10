/**
 * **按需补水**：lite 载荷里没有音符数组的 MIDI Take，缺的时候补一次。
 *
 * # 为什么需要它
 *
 * 时间轴载荷为了体积把 `midi_take_note_data` 留空（见 `payload.rs`），只给
 * `midi_take_note_count` 与内容哈希。参数编辑器要画音符块、时间轴要画 lane 预览，
 * 就必须在**自己的**面板里补一次 —— 只依赖时间轴那个 effect 的话，独立窗口（或
 * 时间轴未挂载的布局）里参数编辑器永远画不出任何 MIDI。
 *
 * # 为什么是 **Take 级** 而不是 Clip 级
 *
 * 旧实现只补 `clip.midiTakeNoteData`（active Take 的扁平投影）。混合 Clip 里
 * 非活跃 MIDI Take 的音符于是**永远补不上** —— 展开全部 Take 之后，那条 lane 上
 * 什么都没有。现在逐个 Take 判断，并把 `takeId` 一起写回去。
 *
 * # 为什么键是 clip + take + hash
 *
 * 内容变了哈希就变，于是"同一条 take 编辑之后"会重新取一次；而同一份内容在多次
 * 渲染之间只请求一次。失败不重试（下一次内容变化会带来新键），避免网络/宿主异常
 * 时每个渲染帧都发一次 IPC。
 */
import React from "react";

import { paramsApi } from "../../../../services/api/params";
import { normalizeMidiTakeSnapshot } from "../../../../features/midiEditor/types";
import type { ClipInfo } from "../../../../features/session/sessionTypes";

interface HydrationTarget {
    readonly takeId: string | null;
    readonly count: number;
    readonly hash: string | undefined;
    readonly hasNotes: boolean;
}

/** 一条 Clip 里需要补水的 Take（有音符、缺数组、有哈希）。 */
function hydrationTargets(clip: ClipInfo, includeInactiveTakes: boolean): HydrationTarget[] {
    const takes = clip.takes ?? [];
    if (takes.length === 0) {
        return [
            {
                takeId: null,
                count: clip.midiTakeNoteCount ?? 0,
                hash: clip.midiTakeContentHash,
                hasNotes: (clip.midiTakeNoteData?.length ?? 0) > 0,
            },
        ];
    }
    const out: HydrationTarget[] = [];
    for (const take of takes) {
        // 非活跃 Take 只有在"展开全部 Take"时才值得补水：不展开就没有 lane 要画。
        const inactive = take.id !== clip.activeTakeId;
        if (inactive && !includeInactiveTakes) continue;
        out.push({
            takeId: take.id,
            count: take.midiTakeNoteCount ?? 0,
            hash: take.midiTakeContentHash,
            hasNotes: (take.midiTakeNoteData?.length ?? 0) > 0,
        });
    }
    return out;
}

export function useMidiTakeNoteHydration(args: {
    readonly clips: readonly ClipInfo[];
    /**
     * 是否也给**非活跃** Take 补水。
     *
     * 时间轴传 `session.showAllTakes`：不展开时每条非活跃 lane 根本不存在，补水
     * 只是白白打 IPC。参数编辑器不展开 lane，传 false。
     */
    readonly includeInactiveTakes?: boolean;
    readonly hydrate: (payload: {
        clipId: string;
        takeId?: string | null;
        contentHash: string;
        notes: ReturnType<typeof normalizeMidiTakeSnapshot>["data"]["notes"];
    }) => void;
}): void {
    const { clips, hydrate } = args;
    const includeInactiveTakes = args.includeInactiveTakes === true;
    const requestedRef = React.useRef(new Set<string>());
    React.useEffect(() => {
        for (const clip of clips) {
            for (const target of hydrationTargets(clip, includeInactiveTakes)) {
                if (target.count <= 0 || target.hasNotes || !target.hash) continue;
                const hash = target.hash;
                const key = clip.id + "|" + (target.takeId ?? "") + "|" + hash;
                if (requestedRef.current.has(key)) continue;
                requestedRef.current.add(key);
                void paramsApi
                    .getMidiTake(clip.id, target.takeId)
                    .then((result) => {
                        if (!result.ok || !result.snapshot) return;
                        const snapshot = normalizeMidiTakeSnapshot(result.snapshot);
                        if (snapshot.contentHash !== hash || snapshot.data.notes.length === 0)
                            return;
                        hydrate({
                            clipId: clip.id,
                            takeId: target.takeId,
                            contentHash: hash,
                            notes: snapshot.data.notes,
                        });
                    })
                    .catch(() => undefined);
            }
        }
    }, [clips, hydrate, includeInactiveTakes]);
}
