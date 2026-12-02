/**
 * 对话框的**打开状态与草稿**。
 *
 * # 为什么集中成一张表
 *
 * 每个对话框都有自己的草稿（量化目标、移调半音数、连奏模式…），但"现在开着哪一个"
 * 是**同一个**问题。分散成十几个布尔，就会同时开出两个互相矛盾的对话框
 * （量化 + 人性化），而且每个新对话框都要改三处。
 *
 * # 为什么草稿留在对话框打开期间
 *
 * 用户调了三次量化参数、取消、再打开 —— 他看到的是上次的值，而不是被重置的默认值。
 * 这是 DAW 的通行行为，也是"取消"该有的语义：取消的是**这一次提交**，不是这次调节。
 */

import React from "react";

import { EMPTY_DIALOGS, type MidiEditorDialogs } from "./midiEditorDialogs";

export interface MidiEditorDialogState {
    readonly dialogs: MidiEditorDialogs;
    readonly setDialogs: React.Dispatch<React.SetStateAction<MidiEditorDialogs>>;
    /**
     * 打开一个对话框，**覆盖**当前那一个（同一时刻至多一个）。
     *
     * 所有打开路径都必须走这里：`setDialogs` 仍然公开（设置片式的局部更新要用它），
     * 但只要经过 `openDialog`，"两个对话框叠在一起"就不可能发生。
     */
    readonly openDialog: (kind: keyof MidiEditorDialogs) => void;
    /** 关闭当前对话框（没有打开的就什么都不做，保持引用稳定）。 */
    readonly closeDialog: () => void;
    readonly quantizeTarget: "start" | "end" | "both";
    readonly setQuantizeTarget: React.Dispatch<React.SetStateAction<"start" | "end" | "both">>;
    readonly quantizeStrength: number;
    readonly setQuantizeStrength: React.Dispatch<React.SetStateAction<number>>;
    readonly transposeSemitones: number;
    readonly setTransposeSemitones: React.Dispatch<React.SetStateAction<number>>;
    readonly legatoMode: "next" | "overlap" | "fixed";
    readonly setLegatoMode: React.Dispatch<React.SetStateAction<"next" | "overlap" | "fixed">>;
    readonly legatoOverlapMs: number;
    readonly setLegatoOverlapMs: React.Dispatch<React.SetStateAction<number>>;
    readonly legatoFixedSec: number;
    readonly setLegatoFixedSec: React.Dispatch<React.SetStateAction<number>>;
    readonly velocityFixedValue: number;
    readonly setVelocityFixedValue: React.Dispatch<React.SetStateAction<number>>;
    /** 人性化的两个半径（力度 / 毫秒）。对话框只改草稿，确定时一次提交。 */
    readonly humanizeVelocityRange: number;
    readonly setHumanizeVelocityRange: React.Dispatch<React.SetStateAction<number>>;
    readonly humanizeTimingMs: number;
    readonly setHumanizeTimingMs: React.Dispatch<React.SetStateAction<number>>;
}

export function useMidiEditorDialogState(): MidiEditorDialogState {
    const [dialogs, setDialogs] = React.useState<MidiEditorDialogs>(EMPTY_DIALOGS);
    const [quantizeTarget, setQuantizeTarget] = React.useState<"start" | "end" | "both">("both");
    const [quantizeStrength, setQuantizeStrength] = React.useState(100);
    const [transposeSemitones, setTransposeSemitones] = React.useState(1);
    const [legatoMode, setLegatoMode] = React.useState<"next" | "overlap" | "fixed">("next");
    const [legatoOverlapMs, setLegatoOverlapMs] = React.useState(10);
    const [legatoFixedSec, setLegatoFixedSec] = React.useState(0.5);
    const [velocityFixedValue, setVelocityFixedValue] = React.useState(100);
    const [humanizeVelocityRange, setHumanizeVelocityRange] = React.useState(12);
    const [humanizeTimingMs, setHumanizeTimingMs] = React.useState(8);

    const openDialog = React.useCallback((kind: keyof MidiEditorDialogs) => {
        setDialogs((previous) => {
            if (previous[kind]) return previous;
            const next: Record<string, boolean> = { ...EMPTY_DIALOGS };
            next[kind] = true;
            return next as unknown as MidiEditorDialogs;
        });
    }, []);

    const closeDialog = React.useCallback(() => {
        setDialogs((previous) =>
            Object.values(previous).some(Boolean) ? EMPTY_DIALOGS : previous,
        );
    }, []);

    return {
        dialogs,
        setDialogs,
        openDialog,
        closeDialog,
        quantizeTarget,
        setQuantizeTarget,
        quantizeStrength,
        setQuantizeStrength,
        transposeSemitones,
        setTransposeSemitones,
        legatoMode,
        setLegatoMode,
        legatoOverlapMs,
        setLegatoOverlapMs,
        legatoFixedSec,
        setLegatoFixedSec,
        velocityFixedValue,
        setVelocityFixedValue,
        humanizeVelocityRange,
        setHumanizeVelocityRange,
        humanizeTimingMs,
        setHumanizeTimingMs,
    };
}
