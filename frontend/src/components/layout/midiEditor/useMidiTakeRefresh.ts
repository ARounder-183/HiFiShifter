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

import {
    normalizePitchSourceState,
    pitchSourceSignature,
} from "../../../features/midiEditor/pitchSource";
import { frontendLog } from "../../../services/frontendLog";

/**
 * 重读的触发条件：**我看到的内容 ≠ 工程里的内容**（I117）。
 *
 * 【为什么不是"工程里的内容变过"】写回成功之后 store 的哈希立刻变成我们刚写进去的
 * 那一份 —— "变过"是真的，但画布上已经是对的。按"变过"判定，**每一次编辑**都会
 * 多出一次 `get_midi_take` + 一次全量 `applySnapshot`（还会顺带取消手势、作废
 * 在途写），而用户一个键都没按。
 *
 * 【两条兜底必须保留】不知道屏幕上是什么（还没有快照）、宿主不给哈希（插件侧老
 * 版本）时，只能读一次 —— 宁可多读，也不能让画布停在旧内容上。
 */
export function shouldRereadTake(args: {
    /** store 里那条 take 的哈希（宿主清单投影）。 */
    readonly storeHash: string | undefined;
    /** 屏幕上这一份的哈希（会话层的 `snapshot.contentHash`）。 */
    readonly snapshotHash: string | null;
}): boolean {
    if (args.snapshotHash == null) return true;
    if (!args.storeHash) return true;
    return args.storeHash !== args.snapshotHash;
}

export function useMidiTakeRefresh(args: {
    /** 历史跳转计数（undo / redo / 操作记录）。 */
    readonly historyRevision: number;
    readonly takes: readonly {
        readonly id: string;
        readonly midiTakeContentHash?: string;
        readonly midiTakeNoteCount?: number;
        readonly midiContentKind?: string;
        readonly midiPitchSource?: unknown;
        readonly midiPitchReference?: unknown;
    }[];
    readonly takeId: string;
    /** 作废在途写（迟到的回包不得覆盖重读结果）。 */
    readonly invalidateWrites: () => void;
    /** 取消当前手势（草稿会盖住重读结果）。 */
    readonly cancelGesture: () => void;
    /** 重读一次（静默）。 */
    readonly refreshTake: () => void;
    /**
     * 屏幕上这一份内容的哈希（会话层的 `snapshot.contentHash`）。
     *
     * 【为什么需要它】重读的触发条件是"**我看到的内容 ≠ 工程里的内容**"，而不是
     * "工程里的内容变过"。我们自己写出去的那一份到达时两者相等 —— 那时重读
     * 只会多一次 `get_midi_take` + 一次全量 `applySnapshot`，而用户什么都没改。
     */
    readonly readSnapshotHash: () => string | null;
    /**
     * 屏幕这一份的**派生状态**签名（开关 + 规则 + 出处）。
     *
     * 【为什么与哈希分开】开关 / 通道 / 压平 / 出处都不是内容，不进 content_hash；
     * 时间轴改了它们之后，只比较哈希的旧判据会让已打开的编辑器停在旧横幅上。
     */
    readonly readSnapshotPitchSourceSignature: () => string | null;
}): void {
    const {
        cancelGesture,
        historyRevision,
        invalidateWrites,
        readSnapshotHash,
        readSnapshotPitchSourceSignature,
        refreshTake,
        takeId,
        takes,
    } = args;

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
        /*
         * **自己写的那一份到达时不重读**（I117）。
         *
         * 写回成功之后 store 里的哈希立刻等于屏幕上这一份 —— 那一刻"内容变了"是
         * 我们自己造成的，画布上已经是对的。旧实现在这里照样重读一次，于是**每一次
         * 编辑**都多出一次 `get_midi_take` + 一次全量 `applySnapshot`（还会顺带
         * 取消手势、作废在途写）。判据因此必须落在"我看到的是不是工程里的那一份"。
         */
        if (
            !shouldRereadTake({
                storeHash: boundTake?.midiTakeContentHash,
                snapshotHash: readSnapshotHash(),
            })
        ) {
            return;
        }
        invalidateWrites();
        cancelGesture();
        refreshTake();
    }, [boundTake, cancelGesture, invalidateWrites, readSnapshotHash, refreshTake, takeContentKey]);

    /*
     * **派生状态**（开关 / 通道 / 压平 / 填隙 / 出处）的重读信号。
     *
     * 【为什么不看内容哈希】内容哈希不含派生规则；时间轴改了 `enabled` 或通道掩码
     * 之后哈希一个字节都没变，旧的 `takeContentKey` 又只用 enabled 参与字符串，
     * 于是「横幅还是旧的」「画布上没有派生线」。这里独立比较 store 与屏幕上的签名，
     * 只要不同就重读 —— 不受 `shouldRereadTake` 的哈希 gate 限制。
     */
    const pitchSourceKey = boundTake
        ? pitchSourceSignature(boundTake.midiPitchSource, boundTake.midiPitchReference)
        : "";
    const lastPitchSourceKeyRef = React.useRef(pitchSourceKey);
    React.useEffect(() => {
        if (lastPitchSourceKeyRef.current === pitchSourceKey) return;
        const previous = lastPitchSourceKeyRef.current;
        lastPitchSourceKeyRef.current = pitchSourceKey;
        // 绑定切换那一帧不算「状态变了」：openBinding 自己会读一次。
        if (!previous || !pitchSourceKey) return;
        const snapshotSignature = readSnapshotPitchSourceSignature();
        if (snapshotSignature == null) return;
        if (snapshotSignature === pitchSourceKey) return;
        invalidateWrites();
        cancelGesture();
        refreshTake();
    }, [
        cancelGesture,
        invalidateWrites,
        pitchSourceKey,
        readSnapshotPitchSourceSignature,
        refreshTake,
    ]);
}
