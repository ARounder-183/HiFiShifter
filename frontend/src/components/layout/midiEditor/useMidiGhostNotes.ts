/**
 * 鬼影音符：**同片段其他 take** 的音符，画在最底下一层当参考。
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
 */

import React from "react";

import type { MidiNote } from "../../../features/midiEditor/types";
import { normalizeMidiTakeSnapshot } from "../../../features/midiEditor/types";
import { paramsApi } from "../../../services/api/params";

export function useMidiGhostNotes(args: {
    readonly clipId: string | null;
    readonly takeId: string;
    readonly takes: readonly { readonly id: string; readonly midiTakeContentHash?: string }[];
    /** 设置里的「显示其他 take」开关。 */
    readonly enabled: boolean;
}): MidiNote[] {
    const { clipId, enabled, takeId, takes } = args;
    const [ghostNotes, setGhostNotes] = React.useState<MidiNote[]>([]);

    const ghostKey = React.useMemo(
        () =>
            takes
                .filter((entry) => entry.id !== takeId)
                .map((entry) => entry.id + ":" + (entry.midiTakeContentHash ?? ""))
                .join(","),
        [takeId, takes],
    );

    React.useEffect(() => {
        if (!enabled || !clipId || ghostKey === "") {
            setGhostNotes([]);
            return;
        }
        let cancelled = false;
        void (async () => {
            const collected: MidiNote[] = [];
            for (const id of ghostKey.split(",").map((part) => part.split(":")[0]!)) {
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
            if (!cancelled) setGhostNotes(collected);
        })();
        return () => {
            cancelled = true;
        };
    }, [clipId, enabled, ghostKey]);

    return ghostNotes;
}
