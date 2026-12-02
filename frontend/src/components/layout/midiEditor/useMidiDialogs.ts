/**
 * 对话框联合的**状态与草稿记忆**（见 `midiDialogs` 头注）。
 *
 * 【它不做什么】它不知道任何对话框长什么样，也不执行任何命令。它只保证两件事：
 *
 * 1. 同一时刻至多一个 `kind`（状态就是一个值，不是 11 个布尔）；
 * 2. 关闭再打开同一个 kind 时，草稿回到用户上次调到的值。
 */
import React from "react";

import {
    NO_DIALOG,
    defaultMidiDialog,
    type MidiDialog,
    type MidiDialogKind,
    type MidiDialogsApi,
} from "./midiDialogs";

export function useMidiDialogs(): MidiDialogsApi {
    const [current, setCurrent] = React.useState<MidiDialog>(NO_DIALOG);
    /**
     * 按 kind 记住的草稿。
     *
     * 【为什么是 ref 而不是 state】写记忆不应该触发渲染 —— 它只是"下次打开时用哪份值"。
     * 放进 state 会让每次 `patch` 都多一次提交，而画面完全一样。
     */
    const memoryRef = React.useRef<Partial<Record<MidiDialogKind, MidiDialog>>>({});

    const open = React.useCallback((kind: MidiDialogKind) => {
        const remembered = memoryRef.current[kind];
        setCurrent(remembered ?? defaultMidiDialog(kind));
    }, []);

    const patch = React.useCallback((next: MidiDialog) => {
        if (next.kind !== "none") memoryRef.current[next.kind] = next;
        setCurrent(next);
    }, []);

    /** 带着这一次的载荷打开：写记忆（下次 `open` 会带回），并立刻显示。 */
    const openWith = React.useCallback((next: MidiDialog) => {
        if (next.kind !== "none") memoryRef.current[next.kind] = next;
        setCurrent(next);
    }, []);

    const close = React.useCallback(() => {
        setCurrent((previous) => (previous.kind === "none" ? previous : NO_DIALOG));
    }, []);

    return React.useMemo(
        () => ({ current, open, openWith, patch, close }),
        [close, current, open, openWith, patch],
    );
}
