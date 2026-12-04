/**
 * **什么时候该重读 take**。
 *
 * 三条互相独立的信号，各自防一种"画布停在旧内容上"：
 *
 * | 信号 | 防的是什么 |
 * |---|---|
 * | `historyRevision` | 宿主 undo / redo 不一定推进 content hash，只看 hash 会永远不重读 |
 * | take 内容键 | 宿主**自己**改了 MIDI（REAPER 内置编辑器不经过 Redux） |
 * | 内容哈希缺失时的日志 | 变更信号退化成"音符数 + 角色"时，现场无从判断 |
 *
 * # 为什么重读前先作废在途写
 *
 * 迟到的写回包不得覆盖撤销结果。只 `refreshTake` 而不作废，就会先读到撤销后的
 * 内容、再被旧回包盖回去 —— 用户看到"撤销了，音符又回来了"。
 *
 * # 为什么要先取消手势
 *
 * 还挂着的手势草稿会盖住撤销结果 —— 用户会看到"撤销了但音符还是在拖到的位置"。
 */

import React from "react";

import { normalizePitchSourceState } from "../../../features/midiEditor/pitchSource";
import { frontendLog } from "../../../services/frontendLog";

export function useMidiTakeRefresh(args: {
    /** 历史跳转计数（undo / redo / 操作记录）。 */
    readonly historyRevision: number;
    readonly takes: readonly {
        readonly id: string;
        readonly midiTakeContentHash?: string;
        readonly midiTakeNoteCount?: number;
        readonly midiContentKind?: string;
        readonly midiPitchSource?: unknown;
    }[];
    readonly takeId: string;
    /** 作废在途写（迟到的回包不得覆盖重读结果）。 */
    readonly invalidateWrites: () => void;
    /** 取消当前手势（草稿会盖住重读结果）。 */
    readonly cancelGesture: () => void;
    /** 重读一次（静默）。 */
    readonly refreshTake: () => void;
}): void {
    const { cancelGesture, historyRevision, invalidateWrites, refreshTake, takeId, takes } = args;

    /*
     * 【为什么不再判 `historyRevision === 0`】版本号从 0 开始，第一次历史跳转之后
     * 它就是 1 —— 旧实现拿它当"还没有历史"的哨兵，于是**第一次**撤销被静默忽略
     * （用户按 Ctrl+Z，音符不动；再按一次才生效）。用"上一次看到的值"比较就够了。
     */
    const lastHistoryRevisionRef = React.useRef(historyRevision);
    React.useEffect(() => {
        if (lastHistoryRevisionRef.current === historyRevision) return;
        lastHistoryRevisionRef.current = historyRevision;
        invalidateWrites();
        cancelGesture();
        refreshTake();
    }, [cancelGesture, historyRevision, invalidateWrites, refreshTake]);

    /*
     * **宿主自己改了 MIDI** 的可见性来源。
     *
     * REAPER 内置编辑器改音符不经过 Redux：清单的 `content_matches` 含 `midi_hash`，
     * 下一轮清单会带回新的 `midiTakeContentHash`。这里观察它（外加音符数 / 角色，
     * 作为 hash 读不到时的兜底），变了就重读一次。
     */
    const boundTake = React.useMemo(
        () => takes.find((entry) => entry.id === takeId) ?? takes[0] ?? null,
        [takeId, takes],
    );
    const takeContentKey = boundTake
        ? [
              boundTake.midiTakeContentHash ?? "",
              String(boundTake.midiTakeNoteCount ?? -1),
              boundTake.midiContentKind ?? "",
              normalizePitchSourceState(boundTake.midiPitchSource).enabled ? "src" : "",
          ].join("|")
        : "";

    /*
     * 【为什么要有这条日志】`midiTakeContentHash` 缺失时，变更信号退化成"音符数 +
     * 角色"，于是"删 4 个再加 4 个"这类改动就看不见了。插件侧曾经**永远**缺失
     * （`workspace` 的 take 投影过了一次 JSON 往返，而 `content_hash` 是
     * `skip_serializing`，没人重算），而且完全静默 —— 现场只能靠猜。
     * 一次绑定只记一条，不刷屏。
     */
    const hashMissingLoggedRef = React.useRef(false);
    React.useEffect(() => {
        if (boundTake == null) return;
        if (boundTake.midiTakeContentHash) return;
        if (hashMissingLoggedRef.current) return;
        hashMissingLoggedRef.current = true;
        frontendLog(
            "warn",
            "[midi] take content hash missing; change detection falls back to note count",
        );
    }, [boundTake]);

    const lastTakeContentKeyRef = React.useRef(takeContentKey);
    React.useEffect(() => {
        if (lastTakeContentKeyRef.current === takeContentKey) return;
        const previous = lastTakeContentKeyRef.current;
        lastTakeContentKeyRef.current = takeContentKey;
        // 绑定切换的那一帧不算"宿主改了内容"（openBinding 会自己读一次）。
        if (!previous || !takeContentKey) return;
        invalidateWrites();
        cancelGesture();
        refreshTake();
    }, [cancelGesture, invalidateWrites, refreshTake, takeContentKey]);
}
