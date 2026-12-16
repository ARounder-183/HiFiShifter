/**
 * 鬼影音符：**同片段其他 take** + **同轨道其它 MIDI 片段**，画在最底下一层当参考。
 *
 * # 为什么要一个"内容键"
 *
 * 此前这个 effect 依赖的是 `clip.takes` 这个**数组身份**。时间线每 250ms 刷新一次，
 * 数组每次都是新的 ⇒ 只要有别的 take，每帧都会重发 N 次 `getMidiTake`。
 * 内容没变就不该重读；而"内容有没有变"只有一个稳定判据：哈希。于是这里把
 * `takeId:contentHash` 拼成一个字符串，它只在真的变了的时候才变。
 *
 * # 为什么逐个 take **串行**读
 *
 * 一次打出八条 IPC 会让主线程上的编辑回包排在它们后面 —— 用户刚松手的音符要等
 * 鬼影读完才落地。鬼影是参考，不是数据源，慢一点无所谓，挡路不行。
 *
 * # 为什么读不到就少画一层
 *
 * 鬼影只是参考。某个 take 读不到（被删、宿主拒绝）时不该让整块面板报错。
 *
 * # 邻居片段的坐标
 *
 * 同轨道其它片段的音符是**它自己的**源域秒，必须经"邻居源域 → 工程域 → 本片段源域"
 * 两次映射（见 `midiGhostItems`）。映射不出来 / 落在本片段之外的直接丢掉。
 */

import React from "react";

import type { MidiNote } from "../../../features/midiEditor/types";
import { normalizeMidiTakeSnapshot } from "../../../features/midiEditor/types";
import type { ClipInfo } from "../../../features/session/sessionTypes";
import type { ClipConsumption } from "../../../features/timeline/clipConsumption";
import { paramsApi } from "../../../services/api/params";
import { ghostNotesFromItems, type MidiGhostItemSource } from "./midiGhostItems";
import { projectClipForTake, resolveMidiTargetTake } from "./midiEditorTarget";

export function useMidiGhostNotes(args: {
    readonly clipId: string | null;
    readonly takeId: string;
    readonly takes: readonly { readonly id: string; readonly midiTakeContentHash?: string }[];
    /** 设置里的「显示鬼影」开关（take 与邻居片段共用它）。 */
    readonly enabled: boolean;
    /** 本片段（邻居鬼影要映射到它的源域）。 */
    readonly clip: ClipInfo | null;
    /** 同轨道的其它 MIDI 片段（已由调用方筛过）。 */
    readonly neighbourClips: readonly ClipInfo[];
    /** 本片段源域窗口：用来裁掉越界的鬼影。 */
    readonly consumption: ClipConsumption;
}): { readonly notes: MidiNote[]; readonly otherTakeNotes: MidiNote[] } {
    const { clip, clipId, consumption, enabled, neighbourClips, takeId, takes } = args;
    const [ghostNotes, setGhostNotes] = React.useState<MidiNote[]>([]);
    /*
     * **只有**其他 take 的音符（不含邻居片段）。
     *
     * 【为什么要单独一份】"差异高亮"（F-07）问的是"这两条 take 差在哪"。邻居片段
     * 是**另一段内容**，与它做 diff 只会得到"全部不同" —— 一份没有信息量的全红。
     */
    const [otherTakeNotes, setOtherTakeNotes] = React.useState<MidiNote[]>([]);

    const ghostKey = React.useMemo(
        () =>
            takes
                .filter((entry) => entry.id !== takeId)
                .map((entry) => entry.id + ":" + (entry.midiTakeContentHash ?? ""))
                .join(","),
        [takeId, takes],
    );

    /**
     * 邻居的"内容键"。
     *
     * 片段一旦移动 / 改长度 / 换活动 take，映射关系就变了 —— 三者任一变化都要重读。
     */
    /*
     * 邻居的**投影**：先按 Take 身份选 MIDI Take，再投影成窗口。
     *
     * 【为什么在这里算】映射（邻居源域 → 工程域）与读取（`getMidiTake` 的 takeId）
     * 必须是同一条 Take；分两处算就会出现"读的是 MIDI Take、映射按音频窗口"。
     */
    const neighbourTargets = React.useMemo(
        () =>
            neighbourClips.map((entry) => {
                const take = resolveMidiTargetTake(entry, null);
                return {
                    id: entry.id,
                    takeId: take?.id ?? null,
                    window: projectClipForTake(entry, take),
                };
            }),
        [neighbourClips],
    );
    const neighbourKey = React.useMemo(
        () => neighbourTargets.map((entry) => JSON.stringify(entry)).join(","),
        [neighbourTargets],
    );

    React.useEffect(() => {
        if (!enabled || !clipId) {
            setGhostNotes([]);
            setOtherTakeNotes([]);
            return;
        }
        if (ghostKey === "" && neighbourKey === "") {
            setGhostNotes([]);
            setOtherTakeNotes([]);
            return;
        }
        let cancelled = false;
        void (async () => {
            const collected: MidiNote[] = [];
            for (const id of ghostKey === ""
                ? []
                : ghostKey.split(",").map((part) => part.split(":")[0]!)) {
                try {
                    const result = await paramsApi.getMidiTake(clipId, id);
                    if (cancelled) return;
                    if (result?.ok && result.snapshot) {
                        collected.push(...normalizeMidiTakeSnapshot(result.snapshot).data.notes);
                    }
                } catch {
                    // 某个 take 读不到就少画一层：鬼影是参考，不是数据源。
                }
            }
            const sources: MidiGhostItemSource[] = [];
            for (const neighbour of neighbourTargets) {
                try {
                    const result = await paramsApi.getMidiTake(neighbour.id, neighbour.takeId);
                    if (cancelled) return;
                    if (result?.ok && result.snapshot) {
                        sources.push({
                            window: neighbour.window,
                            notes: normalizeMidiTakeSnapshot(result.snapshot).data.notes,
                        });
                    }
                } catch {
                    // 同上：邻居读不到就少画一层。
                }
            }
            if (cancelled) return;
            setOtherTakeNotes(collected);
            setGhostNotes([
                ...collected,
                ...ghostNotesFromItems({
                    sources,
                    clip,
                    consumption,
                }),
            ]);
        })();
        return () => {
            cancelled = true;
        };
    }, [clip, clipId, consumption, enabled, ghostKey, neighbourKey, neighbourTargets]);

    return { notes: ghostNotes, otherTakeNotes };
}
