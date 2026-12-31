/**
 * 对话框联合的**状态与草稿记忆**（见 `midiDialogs` 头注）。
 *
 * 【它不做什么】它不知道任何对话框长什么样，也不执行任何命令。它只保证三件事：
 *
 * 1. 同一时刻至多一个 `kind`（状态就是一个值，不是 11 个布尔）；
 * 2. 关闭再打开同一个 kind 时，草稿回到用户上次调到的值；
 * 3. **换绑定就关闭** —— 对话框是"关于这条 take"的，不是"关于这个面板"的。
 */
import React from "react";

import {
    NO_DIALOG,
    defaultMidiDialog,
    type MidiDialog,
    type MidiDialogKind,
    type MidiDialogsApi,
} from "./midiDialogs";

/**
 * @param bindingKey 当前绑定的键（`clipId|takeId`）。
 *
 * 【为什么对话框也要感知它】菜单早就有这条判据（`useMidiEditorMenu`：绑定一变就
 * 收起），对话框没有 —— 于是"打开量化对话框，用快捷键切到另一个片段，再点确定"
 * 会把参数写到**另一个片段**上。同一个缺陷，上一轮只修了一半（F-11）。
 */
export function useMidiDialogs(bindingKey: string): MidiDialogsApi {
    const [current, setCurrent] = React.useState<MidiDialog>(NO_DIALOG);
    /**
     * 按 kind 记住的草稿。
     *
     * 【为什么是 ref 而不是 state】写记忆不应该触发渲染 —— 它只是"下次打开时用哪份值"。
     * 放进 state 会让每次 `patch` 都多一次提交，而画面完全一样。
     */
    const memoryRef = React.useRef<Partial<Record<MidiDialogKind, MidiDialog>>>({});

    /*
     * 换绑定 = 关掉当前对话框（与菜单同一条判据、同一时刻）。
     *
     * 【为什么连记忆一起清】记忆里存的是"用户调过的设置"，那些是**跨 take 有意义**的
     * （量化强度、移调半音数）；但带载荷的对话框（音高参考提取的作用域）记的是
     * "上一次的选区"，跨 take 就是错的。因此载荷不进记忆（见 `openWith`），
     * 记忆本身保留。
     */
    React.useEffect(() => {
        setCurrent((previous) => (previous.kind === "none" ? previous : NO_DIALOG));
    }, [bindingKey]);

    /**
     * 打开一个 kind，可带**这一次**的预设字段。
     *
     * 【为什么合并成一条】"从哪条命令进来"决定的是**方式**（赋值 / 缩放 / 渐变），
     * 而"用户上次调到多少"是**参数**。两条入口各写一份，就会出现"从缩放进来
     * 看到的是赋值上一次的值"。这里先取记忆、再叠预设，两件事各归各的。
     */
    const open = React.useCallback(
        <T extends MidiDialogKind>(kind: T, preset?: Partial<Extract<MidiDialog, { kind: T }>>) => {
            const remembered = memoryRef.current[kind];
            const next = (remembered ?? defaultMidiDialog(kind)) as MidiDialog as Extract<
                MidiDialog,
                { kind: T }
            >;
            const merged = (preset ? { ...next, ...preset } : next) as MidiDialog;
            if (merged.kind !== "none") memoryRef.current[merged.kind] = merged;
            setCurrent(merged);
        },
        [],
    );

    const patch = React.useCallback((next: MidiDialog) => {
        if (next.kind !== "none") memoryRef.current[next.kind] = next;
        setCurrent(next);
    }, []);

    /**
     * 带着**这一次的**载荷打开。
     *
     * 【为什么**不**写记忆】载荷里装的是"这一次的选区 / 下标 / 内容哈希"。写进记忆
     * 之后，下次从另一个入口打开同一个对话框，看到的是上一次的作用域 —— 用户从
     * "按通道"进来，界面却是"选中音符"（F-17）。
     */
    const openWith = React.useCallback((next: MidiDialog) => {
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
