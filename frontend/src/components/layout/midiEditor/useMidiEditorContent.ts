/**
 * 内容三层 + 画布的**瞬态层**（ref 专用）。
 *
 * # 它管什么
 *
 * | 层 | 是什么 | 谁写 |
 * |---|---|---|
 * | confirmed | 宿主最后确认的音符表 | `commitConfirmed`（快照到达 / 撤销） |
 * | pending | 已发出未确认的一笔编辑 | `setPendingEdit`（松手那一刻） |
 * | draft | 手势进行中的草稿 | `setDraft`（每个 pointermove） |
 * | hold | 草稿 → 真实 take 交接期间必须继续显示的内容 | `setHold`（`commitOps`） |
 *
 * 画布永远画 `draft ?? hold ?? pending.after ?? confirmed`（见 `midiEditorTransaction`）。
 *
 * # 为什么瞬态层也在这里
 *
 * 悬停下标、框选矩形、吸附提示线、草稿表有**同一个性质**：画布通过 ref 读、变化时
 * 只 `repaint()`，从不触发 React 渲染。把它们的写入口与三层内容放在一起，
 * "谁能在手势期间改状态"就只有一处答案 —— 而这个 hook 里所有写入都**不 setState**，
 * 除了那两层真正需要重渲染的内容。
 *
 * # 为什么 `commitConfirmed` 要顺手收口悬停下标
 *
 * 表变了（删除 / 更短的快照）之后，旧下标可能越界，画布会按它画出"另一枚音符"的
 * 描边。收口放在**唯一**的写入口里，任何调用方都绕不过去。
 */

import React from "react";

import type { MidiNote } from "../../../features/midiEditor/types";
import { reconcileMidiHoverIndex, MIDI_NO_HOVER } from "./midiHoverState";
import { displayNotesOf, type MidiPendingEdit } from "./midiEditorTransaction";
import type { MidiMarquee } from "./midiGestureState";
import { clearMidiTransients } from "./midiInteractionScope";
import type { MidiSnapGuide } from "./midiSnapLatch";

export interface MidiEditorContent {
    /** 宿主最后确认的音符表（渲染用）。 */
    readonly notes: MidiNote[];
    /** 已提交未确认的一笔编辑（渲染用）。 */
    readonly pending: MidiPendingEdit | null;
    /** 画布应当画的那一份（`pending.after ?? notes`）。 */
    readonly displayNotes: MidiNote[];
    readonly notesRef: React.RefObject<MidiNote[]>;
    readonly pendingRef: React.RefObject<MidiPendingEdit | null>;
    readonly displayNotesRef: React.RefObject<MidiNote[]>;
    /** 手势草稿（null = 没有手势）。草稿只整体替换，从不原地改。 */
    readonly draftRef: React.RefObject<readonly MidiNote[] | null>;
    /**
     * **交接层**：草稿物化期间必须继续显示的音符表（null = 没有交接）。
     *
     * 【为什么需要第四层】空编辑器里第一次写入 = 建片段 → 绑定 → 等快照 →
     * 再提交。绑定一换，confirmed 变成新 take 的空内容；pending 要等快照才立得起来。
     * 中间这段时间画布没有内容 —— 用户画的第一枚音符会先消失几百毫秒。
     *
     * 【为什么不用 draft 兼任】draft 的语义是"手势还没结束"，松手就要清掉；而交接
     * 跨越了一次 IPC 往返与一次绑定切换，比手势长得多。两者混用会让"手势收尾清草稿"
     * 顺手把交接内容也清掉 —— 正是这条缺陷的成因。
     */
    readonly holdRef: React.RefObject<readonly MidiNote[] | null>;
    /** 写交接层并重绘（唯一写入口）。 */
    setHold(next: readonly MidiNote[] | null): void;
    /** 读交接层（绑定切换时据此决定要不要清 confirmed）。 */
    readHold(): readonly MidiNote[] | null;
    /** 框选（矩形 + 命中预览是同一个对象；null = 没有框选）。 */
    readonly marqueeRef: React.RefObject<MidiMarquee | null>;
    /** 吸附提示线（null = 不显示）。 */
    readonly snapGuideRef: React.RefObject<MidiSnapGuide | null>;
    /** confirmed / pending 变化的**唯一**写入口。 */
    commitConfirmed(next: MidiNote[], replacePending: MidiPendingEdit | null): void;
    /** 记下一条 pending（乐观层）。 */
    setPendingEdit(edit: MidiPendingEdit | null): void;
    /** 写手势草稿并重绘。 */
    setDraft(next: MidiNote[] | null): void;
    /** 清掉全部瞬态层（快照到达 / 手势取消）。 */
    clearTransient(): void;
    /** 当前可编辑的音符表：pending 的"改完之后"优先。 */
    baseNotes(): readonly MidiNote[];
    /** 手势期间真正在画的那一份（`draft ?? baseNotes`）。 */
    liveNotes(): readonly MidiNote[];
    /** 画布 / lane / 检查器唯一允许读的音符表。 */
    readDisplayNotes(): readonly MidiNote[];
    /** 悬停下标（-1 = 没有）。 */
    readHoverIndex(): number;
    /** 悬停下标的**唯一**写入口（同时重绘）。 */
    applyHoverIndex(next: number): void;
    /** 触发一次画布重绘（不经过 React）。 */
    repaint(): void;
    subscribePaint(listener: () => void): () => void;
}

export function useMidiEditorContent(): MidiEditorContent {
    /** 服务端最后一次确认的音符表（confirmed）。 */
    const [notes, setNotes] = React.useState<MidiNote[]>([]);
    /** 已提交未确认的编辑（pending）。 */
    const [pending, setPending] = React.useState<MidiPendingEdit | null>(null);

    const notesRef = React.useRef<MidiNote[]>([]);
    const pendingRef = React.useRef<MidiPendingEdit | null>(null);
    const displayNotesRef = React.useRef<MidiNote[]>([]);
    const draftRef = React.useRef<readonly MidiNote[] | null>(null);
    const holdRef = React.useRef<readonly MidiNote[] | null>(null);
    const marqueeRef = React.useRef<MidiMarquee | null>(null);
    const snapGuideRef = React.useRef<MidiSnapGuide | null>(null);
    const hoverIndexRef = React.useRef(MIDI_NO_HOVER);
    const paintListenersRef = React.useRef(new Set<() => void>());

    const repaint = React.useCallback(() => {
        for (const listener of paintListenersRef.current) listener();
    }, []);

    const subscribePaint = React.useCallback((listener: () => void) => {
        paintListenersRef.current.add(listener);
        return () => {
            paintListenersRef.current.delete(listener);
        };
    }, []);

    const commitConfirmed = React.useCallback(
        (next: MidiNote[], replacePending: MidiPendingEdit | null) => {
            notesRef.current = next;
            pendingRef.current = replacePending;
            displayNotesRef.current = replacePending?.after ?? next;
            // 表变了：悬停下标可能越界（删除 / 更短的快照），统一收口。
            hoverIndexRef.current = reconcileMidiHoverIndex(hoverIndexRef.current, next.length);
            setNotes(next);
            setPending(replacePending);
            repaint();
        },
        [repaint],
    );

    const setPendingEdit = React.useCallback(
        (edit: MidiPendingEdit | null) => {
            pendingRef.current = edit;
            displayNotesRef.current = edit?.after ?? notesRef.current;
            setPending(edit);
            repaint();
        },
        [repaint],
    );

    const setDraft = React.useCallback(
        (next: MidiNote[] | null) => {
            draftRef.current = next;
            repaint();
        },
        [repaint],
    );

    const setHold = React.useCallback(
        (next: readonly MidiNote[] | null) => {
            holdRef.current = next;
            repaint();
        },
        [repaint],
    );

    const readHold = React.useCallback(() => holdRef.current, []);

    /**
     * 清掉内容层的三个瞬态（草稿 / 框选 / 吸附线）。
     *
     * 【为什么走 `clearMidiTransients`】"谁允许把框选矩形写回 null"必须只有一处
     * 答案（I13 的机械判据）。这里只是"快照到达"这一个触发点，清理动作本身住在
     * `midiInteractionScope`。
     */
    const clearTransient = React.useCallback(() => {
        clearMidiTransients({ draftRef, marqueeRef, snapGuideRef });
    }, []);

    /*
     * 【为什么 baseNotes 要读 hold】命令层用它算"改之前是什么"：交接期间
     * confirmed 是空的新 take，只有 hold 里有用户刚画的东西。少这一层，
     * 物化时提交的补丁就会基于空表算出来（`insert_notes` 变成 `replace_notes`）。
     */
    const baseNotes = React.useCallback(
        () => pendingRef.current?.after ?? holdRef.current ?? notesRef.current,
        [],
    );

    const liveNotes = React.useCallback(() => draftRef.current ?? baseNotes(), [baseNotes]);

    const readDisplayNotes = React.useCallback(
        (): readonly MidiNote[] =>
            displayNotesOf({
                draft: draftRef.current,
                hold: holdRef.current,
                pending: pendingRef.current,
                confirmed: notesRef.current,
            }),
        [],
    );

    const applyHoverIndex = React.useCallback(
        (next: number) => {
            if (hoverIndexRef.current === next) return;
            hoverIndexRef.current = next;
            repaint();
        },
        [repaint],
    );

    const readHoverIndex = React.useCallback(() => hoverIndexRef.current, []);

    const displayNotes = React.useMemo(() => pending?.after ?? notes, [notes, pending]);

    return {
        notes,
        pending,
        displayNotes,
        notesRef,
        pendingRef,
        displayNotesRef,
        draftRef,
        holdRef,
        marqueeRef,
        snapGuideRef,
        commitConfirmed,
        setPendingEdit,
        setDraft,
        setHold,
        readHold,
        clearTransient,
        baseNotes,
        liveNotes,
        readDisplayNotes,
        readHoverIndex,
        applyHoverIndex,
        repaint,
        subscribePaint,
    };
}
