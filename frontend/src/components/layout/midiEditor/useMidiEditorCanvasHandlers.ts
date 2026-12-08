/**
 * 画布表面的**指针入口**：命中什么、按了什么修饰键、于是开哪一种手势。
 *
 * # 为什么与手势状态机分开
 *
 * 状态机（`useMidiEditorGestures`）回答"这一笔怎么进行、怎么收尾"；这里回答
 * "按下的一刻发生了什么"。混在一起时，改一个命中容差要读穿 700 行状态机。
 *
 * # 指针表（REAPER 出厂默认）
 *
 * | 区域 | 输入 | 动作 |
 * |---|---|---|
 * | 卷帘空白 | 左键单击 | 播放光标跳到该处（不创建音符） |
 * | 卷帘空白 | 左键拖拽 | 画音符（越过 4px 才创建） |
 * | 音符主体 | 左键 | 选中并移动（Ctrl=复制、Shift=免吸附、Alt=擦除） |
 * | 音符边缘 | 左键 | 改起点 / 终点 |
 * | 任意位置 | 右键点 | 上下文菜单 |
 * | 任意位置 | 右键拖 | 框选（Shift = 矩形范围替换、Ctrl = 切换单枚） |
 * | 任意位置 | 中键拖 | 平移视图 |
 * | 音符 | 双击 | 删除 |
 * | 卷帘空白 | 双击 | 在指针处新建一枚音符（默认长度 / 力度 / 通道） |
 *
 * 没有"工具模式"。用户不需要先想"我现在在哪个模式"。
 */

import React from "react";

import type { MidiNote } from "../../../features/midiEditor/types";
import type { Keybinding } from "../../../features/keybindings/types";
import type { GestureEndReason } from "../pianoRoll/gestures/pointerGesture";
import type { MidiCursor } from "./midiCursor";
import {
    makeGesture,
    type MidiContentPoint,
    type MidiGesture,
    type MidiGestureBase,
} from "./midiGestureState";
import type { MidiNoteHandle } from "./midiNoteIdentity";
import type { MidiEditorViewportApi } from "./useMidiViewportState";
import { midiCursorFor } from "./midiCursor";
import { resolveMidiGestureKind } from "./midiGesturePlanner";
import { latchSnap } from "./midiSnapLatch";
import { addErasedIndex, primaryIndexOf } from "./midiEditorState";
import { indicesOfHandles } from "./midiNoteIdentity";
import { edgeBandForInput, hitNote } from "./midiHitTest";
import {
    anchorFromNote,
    anchorFromPoint,
    applyClickSelection,
    resolveMidiSelectionModifiers,
} from "./midiSelection";
import { isModifierActive } from "../../../features/keybindings/keybindingsSlice";
import { pitchAtY, xToSec } from "./midiViewport";
import type { MidiMusicalGrid } from "../../../features/midiEditor/musicalGrid";

/** 触摸长按打开上下文菜单的时延。 */
const MIDI_LONG_PRESS_MENU_MS = 500;

export interface MidiEditorCanvasHandlersApi {
    readonly onCanvasPointerDown: (event: React.PointerEvent<HTMLCanvasElement>) => void;
    readonly onCanvasPointerMove: (event: React.PointerEvent<HTMLCanvasElement>) => void;
    readonly onCanvasPointerLeave: (event: React.PointerEvent<HTMLCanvasElement>) => void;
    readonly onCanvasDoubleClick: (event: React.MouseEvent<HTMLCanvasElement>) => void;
    readonly onCanvasContextMenu: (event: React.MouseEvent<HTMLCanvasElement>) => void;
}

export interface MidiEditorCanvasHandlersArgs {
    /**
     * 这块画布现在能不能接受指针交互。
     *
     * 【为什么不再是"有没有快照"】空编辑器也是编辑器：草稿片段、标尺、播放头、
     * 框选、平移全都要能用（见 §9）。"有没有内容"是**读取**的事，"能不能交互"
     * 是**载入状态**的事 —— 旧实现把两者焊死在 `if (!snapshotRef.current) return`
     * 里，于是没打开片段时整块卷帘是一张只读海报。
     */
    readonly interactive: boolean;
    readonly canWrite: boolean;
    readonly gestureRef: React.RefObject<MidiGesture | null>;
    readonly gestureEndRef: React.RefObject<((reason?: GestureEndReason) => void) | null>;
    readonly beginGesture: (state: MidiGesture, captureTarget: Element | null) => void;
    readonly canvasPoint: (event: { clientX: number; clientY: number }) => { x: number; y: number };
    readonly readViewport: () => ReturnType<MidiEditorViewportApi["readViewport"]>;
    readonly applyCursor: (next: MidiCursor, canvas: HTMLCanvasElement | null) => void;
    readonly toolDefaultCursor: MidiCursor;
    readonly clearHover: () => void;
    readonly showNoteHoverAt: (clientX: number, clientY: number) => void;
    readonly clearHoverKeepPointer: (clientX: number, clientY: number) => void;
    readonly openMenuAt: (
        clientX: number,
        clientY: number,
        point: { sec: number; pitch: number },
    ) => void;
    readonly repaint: () => void;
    readonly baseNotes: () => readonly MidiNote[];
    readonly liveNotes: () => readonly MidiNote[];
    readonly draftRef: React.RefObject<readonly MidiNote[] | null>;
    readonly selectionRef: React.RefObject<ReadonlySet<MidiNoteHandle>>;
    readonly selectionIntentionalRef: React.RefObject<boolean>;
    readonly selectionAnchorRef: React.RefObject<unknown>;
    readonly applySelection: (next: ReadonlySet<MidiNoteHandle>, intentional: boolean) => void;
    readonly selectAgainst: (
        table: readonly MidiNote[],
        indices: readonly number[],
        intentional: boolean,
    ) => void;
    readonly commitOps: (
        ops: { type: "remove_notes"; indices: number[] }[],
        keepKeys?: ReadonlySet<MidiNoteHandle> | null,
    ) => Promise<boolean>;
    /**
     * 在指针处新建一枚音符（源域秒 + 音高）。
     *
     * 【为什么由模型给、而不是在这里拼】"新建一枚"要读默认力度 / 默认通道 /
     * 默认长度 / 吸附格，还要走唯一的写路径（`insertNotesAt`）。那全是命令层的知识；
     * 画布处理器只回答"点在哪"。
     */
    readonly createNoteAtPoint: (sec: number, pitch: number) => void;
    readonly startAudition: (midi: number, velocity: number, channel?: number | null) => void;
    readonly longPressTimerRef: React.RefObject<number | null>;
    readonly kbMultiSelect: Keybinding;
    readonly kbRangeSelect: Keybinding;
    readonly kbCopyDrag: Keybinding;
    readonly kbNoSnap: Keybinding;
    /** 「擦除」（默认 Alt）：点击音符 / 控制器点 = 删掉它。 */
    readonly kbErase: Keybinding;
    /** 音乐网格（I18）：按下那一刻冻结进 latch。 */
    readonly grid: MidiMusicalGrid;
    readonly snapEnabled: boolean;
    /**
     * 可见通道掩码：被隐藏的音符**点不到**。
     *
     * 【为什么交互也要过滤】画布不画它们只是"看不见"；如果点击仍然命中，用户会
     * 拖走一批自己看不见的音符（与框选同一条理由，见 `visibleChannels`）。
     */
    readonly visibleChannels: number;
}

export function useMidiEditorCanvasHandlers(
    args: MidiEditorCanvasHandlersArgs,
): MidiEditorCanvasHandlersApi {
    const {
        applyCursor,
        applySelection,
        baseNotes,
        beginGesture,
        canWrite,
        canvasPoint,
        clearHover,
        clearHoverKeepPointer,
        commitOps,
        createNoteAtPoint,
        draftRef,
        gestureEndRef,
        gestureRef,
        grid,
        kbCopyDrag,
        kbMultiSelect,
        kbNoSnap,
        kbErase,
        kbRangeSelect,
        liveNotes,
        longPressTimerRef,
        openMenuAt,
        readViewport,
        repaint,
        selectAgainst,
        selectionAnchorRef,
        selectionIntentionalRef,
        selectionRef,
        showNoteHoverAt,
        interactive,
        snapEnabled,
        visibleChannels,
        startAudition,
        toolDefaultCursor,
    } = args;

    // ── 画布指针 ────────────────────────────────────────────────────
    const onCanvasPointerDown = React.useCallback(
        (event: React.PointerEvent<HTMLCanvasElement>) => {
            if (!interactive) return;
            const native = event.nativeEvent;
            const target = event.currentTarget;
            // 一次只允许一个手势。第二根手指（掌压）、笔尖切换、以及“上一笔的
            // pointerup 丢了”都会走到这里；宁可丢掉这一次按下。
            if (gestureRef.current) return;
            /*
             * 【按下这里不碰悬停】收口（`midiInteractionScope.begin`）会把屏上那枚悬停
             * 读数**移交**给手势读数，再清掉悬停下标。若在这里先 `clearHover()`，气泡
             * 会在按下的一刻被藏掉，直到第一次 `showPointer` 才回来 —— 用户看到的就是
             * "按住鼠标读数消失、一动又出现"。
             *
             * 早退路径（只读 take、侧键、选区解析失败）本来就没有开始手势，悬停理应
             * 留在原处：指针还在那一枚音符上，什么都没发生。
             */

            const { x, y } = canvasPoint(native);
            const view = readViewport();
            const point: MidiContentPoint = { sec: xToSec(view, x), pitch: pitchAtY(view, y) };
            const base = liveNotes();
            const mods = resolveMidiSelectionModifiers({
                event: native,
                multiSelectKb: kbMultiSelect,
                rangeSelectKb: kbRangeSelect,
            });
            /**
             * 这次按下的**基础事实**（所有手势共享，按下即冻结）。
             *
             * 【为什么是一个函数】四种手势共用同一批字段；每处各写一遍的话，
             * 漏一个字段只会在"某一种手势少了一个事实"时才发现。
             */
            const noteGestureBase = (): MidiGestureBase => ({
                pointerId: native.pointerId,
                captureTarget: target,
                startX: x,
                startY: y,
                downMods: mods,
                anchorPoint: point,
                originSelection: selectionRef.current,
                startLatch: latchSnap({
                    grid,
                    snapEnabled,
                    noSnapModifier: isModifierActive(kbNoSnap, native),
                }),
                base,
                laneHeight: 0,
                dragging: false,
                lastPoint: point,
                lastX: x,
                lastY: y,
            });

            /*
             * 中键拖动 = 平移视图（不改任何音符）。
             *
             * 【为什么必须有】128 行音高 + 长片段，没有中键平移就只能去够那两条
             * 8px 的滚动条。
             */
            const hit = hitNote({
                notes: base,
                v: view,
                xPx: x,
                yPx: y,
                edgeBandPx: edgeBandForInput(native.pointerType === "touch"),
                channelMask: visibleChannels,
            });
            /*
             * 【按了什么 → 开哪种手势】三条优先级住在纯函数里（见
             * `resolveMidiGestureKind`）：中键 > 右键 > 左键；左键上「擦除」修饰键
             * 旁路一切选择修饰键。写成一串 if 时，这三条顺序只能靠读代码确认。
             */
            const pressKind = resolveMidiGestureKind({
                button: native.button,
                eraseModifier: isModifierActive(kbErase, native),
                copyModifier: isModifierActive(kbCopyDrag, native),
                hit,
            });
            if (pressKind == null) return;

            // 右键：按下只记录，拖动升级为框选，松开（未拖动）才开菜单。
            if (pressKind === "menu") {
                native.preventDefault();
                beginGesture(
                    makeGesture(noteGestureBase(), "menu", { marqueeMode: "normal" }),
                    target,
                );
                return;
            }

            // 触摸没有右键：长按 = 上下文菜单。
            if (native.pointerType === "touch") {
                if (longPressTimerRef.current != null) {
                    window.clearTimeout(longPressTimerRef.current);
                }
                longPressTimerRef.current = window.setTimeout(() => {
                    longPressTimerRef.current = null;
                    const current = gestureRef.current;
                    if (!current || current.dragging) return;
                    openMenuAt(native.clientX, native.clientY, current.lastPoint);
                    gestureEndRef.current?.("cancel");
                }, MIDI_LONG_PRESS_MENU_MS);
            }

            // 「擦除」修饰键（`modifier.noteErase`，默认 Alt）旁路一切选择修饰键。
            if (pressKind === "erase") {
                if (!canWrite) return;
                const erased = new Set<number>();
                if (hit) addErasedIndex(erased, hit.index);
                draftRef.current = base.filter((_note, index) => !erased.has(index));
                beginGesture(makeGesture(noteGestureBase(), "erase", { erased }), target);
                repaint();
                return;
            }

            if (hit) {
                let indices = indicesOfHandles(base, selectionRef.current);
                let intentional = selectionIntentionalRef.current;
                if (mods.multiSelectToggleActive) {
                    const result = applyClickSelection({
                        notes: base,
                        selection: selectionRef.current,
                        index: hit.index,
                        mods,
                    });
                    applySelection(result.selection, true);
                    indices = indicesOfHandles(base, result.selection);
                    intentional = true;
                } else if (!mods.rangeSelectActive && !indices.includes(hit.index)) {
                    /*
                     * 【为什么这里要排除 Shift】范围选择在**松手**时算（见
                     * `releaseAsRangeSelection`）。按下时若先把选区收成这一枚，
                     * 用户会看到"闪一下单选、松手才跳到范围" —— 而锚点还在，
                     * 于是那次闪动纯粹是噪声。
                     */
                    selectAgainst(base, [hit.index], false);
                    indices = [hit.index];
                    intentional = false;
                }
                /*
                 * 锚点：**只有普通点击才更新**。
                 *
                 * 【为什么范围选择不能更新它】Shift 点击的语义是"从上次锚点扩到这里"。
                 * 若按下时无条件把锚点改成按下点，松手时 `anchor === target`，范围选择
                 * 算出的矩形恒为零宽 —— 用户看到的是"Shift 点击只选中了它自己"。
                 * 这与 `midiSelection` 三处注释（"Shift 点击 = 从锚点范围选择"）直接矛盾。
                 */
                if (!mods.rangeSelectActive) {
                    selectionAnchorRef.current = anchorFromNote(
                        base,
                        hit.index,
                        point.sec,
                        point.pitch,
                    );
                }
                if (indices.length === 0) return;

                /*
                 * 点音符短促试听：用户第一件想知道的事是"这枚音符是什么音"。
                 *
                 * 【为什么在 canWrite 之前】试听是**监控**，不是内容编辑（I1）。旧实现
                 * 把它放在 `if (!canWrite) return;` 之后，于是只读 take（非活动 take、
                 * 只读宿主）上点音符完全不发声 —— 用户以为音频引擎坏了。
                 */
                const auditioned = base[hit.index];
                if (auditioned) {
                    startAudition(auditioned.note, auditioned.velocity, auditioned.channel);
                }

                // 只读：选中与试听照常，但不开始手势（拖动不改内容）。
                if (!canWrite) return;

                void intentional;
                beginGesture(
                    makeGesture(noteGestureBase(), pressKind, {
                        indices,
                        primaryIndex: primaryIndexOf(base, indices),
                    }),
                    target,
                );
                return;
            }

            /*
             * 空白：左键 = **空手势**。
             *
             * 按下时只记录锚点（以及吸附判定的冻结值），**不创建任何音符**：
             * - 松手时没有越过 4px ⇒ 这是单击 ⇒ 移动播放光标；
             * - 越过 4px ⇒ 在 move 里升级为 `draw`，那一刻才创建预览。
             *
             * 只读不是"不能移动播放头"：空手势在只读 take 上同样成立，只是永远
             * 不会升级成绘制。
             */
            // 同音符分支：范围选择的锚点必须留给"上一次普通点击"。
            if (!mods.rangeSelectActive) {
                selectionAnchorRef.current = anchorFromPoint(point.sec, point.pitch);
            }
            // 无修饰键的空白按下 = 开始一次全新选择（与 DAW 一致）；带多选 / 范围
            // 修饰键时保留当前选区 —— 用户辛苦选出的和弦不该被一次空白点击丢掉。
            if (!mods.multiSelectToggleActive && !mods.rangeSelectActive) {
                applySelection(new Set(), false);
            }
            const startLatch = latchSnap({
                grid,
                snapEnabled,
                noSnapModifier: isModifierActive(kbNoSnap, native),
            });
            beginGesture(makeGesture({ ...noteGestureBase(), startLatch }, "empty", {}), target);
            repaint();
        },
        [
            applySelection,
            beginGesture,
            canWrite,
            canvasPoint,
            gestureEndRef,
            grid,
            kbCopyDrag,
            kbNoSnap,
            kbErase,
            snapEnabled,
            kbMultiSelect,
            kbRangeSelect,
            draftRef,
            gestureRef,
            liveNotes,
            longPressTimerRef,
            openMenuAt,
            readViewport,
            repaint,
            selectAgainst,
            selectionAnchorRef,
            selectionIntentionalRef,
            selectionRef,
            interactive,
            startAudition,
            visibleChannels,
        ],
    );

    /**
     * 悬停：只改光标，不做别的。
     *
     * 命中需要 draft（拖动中的草稿），而 draft 是模型的 ref。画布只负责画，
     * 光标由模型算 —— 两者共用同一份几何。
     */
    const onCanvasPointerMove = React.useCallback(
        (event: React.PointerEvent<HTMLCanvasElement>) => {
            if (gestureRef.current) return;
            const { x, y } = canvasPoint(event.nativeEvent);
            const view = readViewport();
            const base = liveNotes();
            const hit = hitNote({
                notes: base,
                v: view,
                xPx: x,
                yPx: y,
                edgeBandPx: edgeBandForInput(event.pointerType === "touch"),
                channelMask: visibleChannels,
            });
            applyCursor(
                midiCursorFor({
                    hit,
                    dragging: false,
                    overVelocityBar: false,
                    canWrite,
                    eraseModifier: isModifierActive(kbErase, event.nativeEvent),
                }),
                event.currentTarget,
            );
            if (hit) {
                showNoteHoverAt(event.clientX, event.clientY);
            } else {
                clearHoverKeepPointer(event.clientX, event.clientY);
            }
        },
        [
            applyCursor,
            canWrite,
            canvasPoint,
            clearHoverKeepPointer,
            kbErase,
            gestureRef,
            liveNotes,
            readViewport,
            showNoteHoverAt,
            visibleChannels,
        ],
    );

    /** 指针离开画布：光标回到默认值（不留在 move / ew-resize 上）。 */
    const onCanvasPointerLeave = React.useCallback(
        (event: React.PointerEvent<HTMLCanvasElement>) => {
            if (gestureRef.current) return;
            applyCursor(toolDefaultCursor, event.currentTarget);
            clearHover();
        },
        [applyCursor, clearHover, gestureRef, toolDefaultCursor],
    );

    /**
     * 双击。
     *
     * REAPER 的工厂默认是**双击音符 = 删除**（不是打开检查器）。检查器移到
     * 右键菜单 / Alt+Enter —— 那是低频动作，不该占用最高频的双击。
     */
    const onCanvasDoubleClick = React.useCallback(
        (event: React.MouseEvent<HTMLCanvasElement>) => {
            // 【为什么不再需要"有没有快照"的守卫】空表的 `hitNote` 恒为 null，
            // 于是这里本来就只有"什么都不发生"这一条路径。
            const { x, y } = canvasPoint(event.nativeEvent);
            const view = readViewport();
            const base = baseNotes();
            const hit = hitNote({
                notes: base,
                v: view,
                xPx: x,
                yPx: y,
                edgeBandPx: 5,
                channelMask: visibleChannels,
            });
            if (hit) {
                if (!canWrite) return;
                void commitOps([{ type: "remove_notes", indices: [hit.index] }], new Set());
                return;
            }
            /*
             * 空白双击 = **在指针处新建一枚音符**。
             *
             * 【为什么改】它此前是空操作（注释自己写着"两次空手势单击，各自 seek
             * 一次，然后什么都不发生"），而控制器行的空白双击是"插入一个点" ——
             * 两个表面自称同一套语法，实际不同。而"双击空白加一枚"是
             * REAPER / Cubase / Logic 的同一个默认。
             *
             * 拖动仍然是主路径（画多长由拖动决定）；双击只回答"就在这一格、
             * 按默认长度来一枚"。只读时完全不生效。
             */
            if (!canWrite) return;
            createNoteAtPoint(xToSec(view, x), pitchAtY(view, y));
        },
        [
            baseNotes,
            canWrite,
            canvasPoint,
            commitOps,
            createNoteAtPoint,
            readViewport,
            visibleChannels,
        ],
    );

    /** 右键菜单事件只吞掉浏览器菜单；真正的菜单由 pointerup 决定。 */
    const onCanvasContextMenu = React.useCallback((event: React.MouseEvent<HTMLCanvasElement>) => {
        event.preventDefault();
    }, []);

    return {
        onCanvasPointerDown,
        onCanvasPointerMove,
        onCanvasPointerLeave,
        onCanvasDoubleClick,
        onCanvasContextMenu,
    };
}
