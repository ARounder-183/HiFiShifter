/**
 * **按需补水**：lite 载荷里没有音符数组的 MIDI Clip，打开时补一次。
 *
 * # 为什么需要它
 *
 * 时间轴载荷为了体积把 `midi_take_note_data` 留空（见 `payload.rs`），只给
 * `midi_take_note_count` 与内容哈希。参数编辑器要画音符块，就必须在**自己的**
 * 面板里补一次 —— 只依赖时间轴那个 effect 的话，独立窗口（或时间轴未挂载的布局）
 * 里参数编辑器永远画不出任何 MIDI。
 *
 * # 为什么键是 clip + hash
 *
 * 内容变了哈希就变，于是"同一条 clip 编辑之后"会重新取一次；而同一份内容在多次
 * 渲染之间只请求一次。失败不重试（下一次内容变化会带来新键），避免网络/宿主异常
 * 时每个渲染帧都发一次 IPC。
 */
import React from "react";

import { paramsApi } from "../../../../services/api/params";
import { normalizeMidiTakeSnapshot } from "../../../../features/midiEditor/types";
import type { ClipInfo } from "../../../../features/session/sessionTypes";

export function useMidiTakeNoteHydration(args: {
    readonly clips: readonly ClipInfo[];
    readonly hydrate: (payload: {
        clipId: string;
        contentHash: string;
        notes: ReturnType<typeof normalizeMidiTakeSnapshot>["data"]["notes"];
    }) => void;
}): void {
    const { clips, hydrate } = args;
    const requestedRef = React.useRef(new Set<string>());
    React.useEffect(() => {
        for (const clip of clips) {
            if ((clip.midiTakeNoteCount ?? 0) <= 0) continue;
            if (clip.midiTakeNoteData != null && clip.midiTakeNoteData.length > 0) continue;
            const hash = clip.midiTakeContentHash;
            if (!hash) continue;
            const key = clip.id + "|" + hash;
            if (requestedRef.current.has(key)) continue;
            requestedRef.current.add(key);
            void paramsApi
                .getMidiTake(clip.id, clip.activeTakeId ?? null)
                .then((result) => {
                    if (!result.ok || !result.snapshot) return;
                    const snapshot = normalizeMidiTakeSnapshot(result.snapshot);
                    if (snapshot.contentHash !== hash || snapshot.data.notes.length === 0) return;
                    hydrate({ clipId: clip.id, contentHash: hash, notes: snapshot.data.notes });
                })
                .catch(() => undefined);
        }
    }, [clips, hydrate]);
}
