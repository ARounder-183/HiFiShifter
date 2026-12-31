/**
 * 选区：**一个集合 + 一个锚点**。
 *
 * # 为什么是 handle 而不是下标
 *
 * 下标是"第几枚"，而音符表随时会变（宿主回读、撤销、重基）。用下标记选区，删掉
 * 一枚音符之后选区会指到**另一枚**上 —— 用户看到的是"我选的是 C4，怎么删了 E4"。
 * handle（值键 + 同值序号，见 `midiNoteIdentity`）在表变化时自然掉出选区，这正是
 * 要的语义。
 *
 * # 为什么框选预览留在 ref 里
 *
 * 每个 pointermove 一次 `setSelection` + `setSelectionIntentional` 会让整块面板
 * （工具条、菜单、lane、画布 props）重渲染一次；120Hz 触控板上就是每秒 120 次全树
 * 协调。REAPER 也是松手才更新"已选 N"。因此预览只写 ref 并请求一帧，松手时一次
 * `applySelection`。
 */

import React from "react";

import type { MidiNote } from "../../../features/midiEditor/types";
import {
    handleAt,
    handlesOfIndices,
    indicesOfHandles,
    type MidiNoteHandle,
} from "./midiNoteIdentity";
import { mergeMarqueeSelection, type MidiSelectionAnchor } from "./midiSelection";
import { mergeMarqueeIndices } from "../../../features/selection/marqueeSelection";
import { hitNotesInMarquee } from "./midiHitTest";
import { normalizeContentRect } from "./midiEditorState";
import type {
    MidiContentPoint,
    MidiGesture,
    MidiGestureBase,
    MidiMarquee,
} from "./midiGestureState";

export interface MidiEditorSelection {
    readonly selection: ReadonlySet<MidiNoteHandle>;
    readonly selectionIntentional: boolean;
    readonly selectionRef: React.RefObject<ReadonlySet<MidiNoteHandle>>;
    readonly selectionIntentionalRef: React.RefObject<boolean>;
    readonly selectionAnchorRef: React.RefObject<MidiSelectionAnchor | null>;
    readonly selectedNotes: MidiNote[];
    /** 选中下标（与画布同一份音符表）。 */
    readonly selectedIndexSet: ReadonlySet<number>;
    /** 选区变化的**唯一**写入口。 */
    applySelection(next: ReadonlySet<MidiNoteHandle>, intentional: boolean): void;
    /** 当前选区在当前音符表里的下标。 */
    selectedIndices(): number[];
    /** 按下标改选区（下标 → handle 的唯一一次换算）。 */
    applySelectionIndices(indices: readonly number[], intentional: boolean): void;
    /** 用**指定的**音符表解释下标 → 选区（绘制中 draft 比 baseNotes 多一枚）。 */
    selectAgainst(
        table: readonly MidiNote[],
        indices: readonly number[],
        intentional: boolean,
    ): void;
    /**
     * **当前有效选中下标**（ref，手势期间也是最新的）。
     *
     * 【它包含框选预览】框选期间返回的是"松手后会得到的集合"（`effective`），
     * 不是原始命中集。画布、力度行、控制器行读的都是它 —— 因此框选期间三处
     * 高亮永远一致，而且**预览就是结果**。
     */
    readSelected(): ReadonlySet<number>;
    /**
     * 框选预览命中的下标（null = 没有预览）。
     *
     * @deprecated 只给"框选命中统计"这类诊断用。任何"高亮哪几枚"的绘制都必须读
     * `readSelected()`，否则 Ctrl 框选会把已选中的音符画成未选中。
     */
    readSelectionPreview(): ReadonlySet<number> | null;
    /** 框选**预览**：只写 ref + 请求一帧。 */
    updateMarqueePreview(gesture: MidiGesture, current: MidiContentPoint): void;
    /** 框选**提交**：松手时一次 setState。 */
    commitMarqueeSelection(gesture: MidiGestureBase, indices: ReadonlySet<number>): void;
}

export function useMidiEditorSelection(args: {
    /** confirmed 音符表（渲染用）。 */
    readonly notes: readonly MidiNote[];
    /** 画布画的那一份（`pending.after ?? notes`）。 */
    readonly displayNotes: readonly MidiNote[];
    /** 可编辑的音符表（`pending.after ?? confirmed`）。 */
    readonly baseNotes: () => readonly MidiNote[];
    /** 请求一帧（框选矩形每帧都要动）。 */
    readonly requestFrame: () => void;
    /** 框选（矩形 + 命中预览；画布通过 ref 读矩形，选区读命中）。 */
    readonly marqueeRef: React.RefObject<MidiMarquee | null>;
    /**
     * 可见通道掩码：被隐藏的音符不参与框选。
     *
     * 【为什么放在选区层而不是画布层】画布不画它们只是"看不见"；如果框选仍然命中，
     * 用户下一次拖动就会移动一批自己看不见的音符。隐藏必须同时是"不可选中"。
     */
    readonly visibleChannels: number;
}): MidiEditorSelection {
    const { baseNotes, displayNotes, marqueeRef, notes, requestFrame, visibleChannels } = args;
    const [selection, setSelection] = React.useState<ReadonlySet<MidiNoteHandle>>(() => new Set());
    const [selectionIntentional, setSelectionIntentional] = React.useState(false);

    const selectionRef = React.useRef<ReadonlySet<MidiNoteHandle>>(new Set());
    const selectionIntentionalRef = React.useRef(false);
    const selectionAnchorRef = React.useRef<MidiSelectionAnchor | null>(null);

    const applySelection = React.useCallback(
        (nextSelection: ReadonlySet<MidiNoteHandle>, intentional: boolean) => {
            selectionRef.current = nextSelection;
            selectionIntentionalRef.current = intentional;
            setSelection(nextSelection);
            setSelectionIntentional(intentional);
        },
        [],
    );

    const selectedIndices = React.useCallback(
        () => indicesOfHandles(baseNotes(), selectionRef.current),
        [baseNotes],
    );

    const applySelectionIndices = React.useCallback(
        (indices: readonly number[], intentional: boolean) => {
            applySelection(handlesOfIndices(baseNotes(), indices), intentional);
        },
        [applySelection, baseNotes],
    );

    const selectAgainst = React.useCallback(
        (table: readonly MidiNote[], indices: readonly number[], intentional: boolean) => {
            applySelection(handlesOfIndices(table, indices), intentional);
        },
        [applySelection],
    );

    const selectedNotes = React.useMemo(
        () =>
            indicesOfHandles(notes, selection)
                .map((index) => notes[index]!)
                .filter(Boolean),
        [notes, selection],
    );

    /*
     * 选中下标：**模型里唯一一次**把 handle 换成下标。
     *
     * 【为什么要有 ref】画布在 `useLayoutEffect` 里画，而它在**同一次提交**里读到的
     * props 已经是最新的 —— 但 `paint` 还是 `subscribePaint` 的订阅者，会在视口变化时
     * 被内核直接调用（那时没有任何 props 更新）。ref 保证两条路径读到同一份集合。
     *
     * 【为什么依赖 displayNotes 而不是 notes】画布画的是 `pending.after`（提交后、回包前
     * 的乐观层）。若这里用 `notes`（confirmed），下标就会与画布上的音符表错位一格。
     */
    const selectedIndexSet = React.useMemo(
        () => new Set(indicesOfHandles(displayNotes, selection)),
        [displayNotes, selection],
    );
    const selectedIndexSetRef = React.useRef<ReadonlySet<number>>(selectedIndexSet);
    selectedIndexSetRef.current = selectedIndexSet;
    /*
     * 【为什么读 `effective` 而不是 `selectedIndexSetRef`】框选期间选区还没有提交，
     * 但用户已经在看"哪几枚会留下"。`effective` 是 `merge(origin, hits, mode)`
     * 的结果 —— 与松手后提交的集合逐位相同。旧实现画的是原始命中集，于是
     * Ctrl 框选时"框内原本已选的音符"反而变成未高亮。
     */
    const readSelected = React.useCallback(
        () => marqueeRef.current?.effective ?? selectedIndexSetRef.current,
        [marqueeRef],
    );

    /*
     * 【预览从哪来】就是框选对象自己带的命中集合。
     *
     * 旧实现有第二个 ref（`previewSelectionRef`），松手时只清它 —— 于是"框消失了
     * 但预览还在"与"预览没了但框还在"这两种分叉都能发生，而后者真的发生了：
     * 选择框在松手后永久留在画布上（用户报障第 5 条）。
     */
    const readSelectionPreview = React.useCallback(
        (): ReadonlySet<number> | null => marqueeRef.current?.hits ?? null,
        [marqueeRef],
    );

    /**
     * 框选**预览**：只写 ref + 请求一帧。
     *
     * 【为什么返回下标而不是 handle】handle 是"值键 + 出现序号"的字符串，为 300 个
     * 命中音符各拼一次是每个 move 的主要分配来源。下标在提交时才转成 key。
     */
    const updateMarqueePreview = React.useCallback(
        (gesture: MidiGesture, current: MidiContentPoint) => {
            const rect = normalizeContentRect(gesture.anchorPoint, current);
            const mode = gesture.kind === "menu" ? gesture.marqueeMode : "normal";
            const hits = hitNotesInMarquee({
                notes: gesture.base,
                mode,
                startSec: rect.startSec,
                endSec: rect.endSec,
                lowPitch: rect.lowPitch,
                highPitch: rect.highPitch,
                channelMask: visibleChannels,
            });
            /*
             * **有效选择** = merge(旧集合, 命中集, 合并方式)。
             *
             * 旧集合来自手势起手时冻结的选区（`originSelection`）—— 它必须在
             * 整个手势里保持不变，否则"翻转"会随着命中集每帧变化而自我累加。
             */
            const originIndices = new Set(indicesOfHandles(gesture.base, gesture.originSelection));
            const effective = mergeMarqueeIndices({
                origin: originIndices,
                hits: new Set(hits),
                mode: gesture.downMods.multiSelectToggleActive ? "toggle" : "replace",
            });
            // 矩形、模式、命中与有效选择写在**同一次**赋值里：画布与选区永远看到同一个框。
            marqueeRef.current = {
                anchor: gesture.anchorPoint,
                current,
                mode,
                hits: new Set(hits),
                effective,
            };
            // 框本身每帧都要动，因此这里每帧请求一次（合并到 rAF）。
            requestFrame();
        },
        [marqueeRef, requestFrame, visibleChannels],
    );

    /** 框选**提交**：松手时一次 setState。 */
    const commitMarqueeSelection = React.useCallback(
        (gesture: MidiGestureBase, indices: ReadonlySet<number>) => {
            const hitKeys = new Set<MidiNoteHandle>();
            for (const index of indices) {
                const handle = handleAt(gesture.base, index);
                if (handle) hitKeys.add(handle);
            }
            /*
             * Shift 框选 = **范围替换**（与 Shift 点击一致），不是追加。
             * 追加会让"我想选这一句"变成"我又多选了一句"，而用户看不到自己
             * 原来选了什么。
             */
            const mode = gesture.downMods.multiSelectToggleActive ? "toggle" : "replace";
            applySelection(
                mergeMarqueeSelection({
                    originSelection: gesture.originSelection,
                    hitKeys,
                    mode,
                }),
                true,
            );
        },
        [applySelection],
    );

    return {
        selection,
        selectionIntentional,
        selectionRef,
        selectionIntentionalRef,
        selectionAnchorRef,
        selectedNotes,
        selectedIndexSet,
        applySelection,
        selectedIndices,
        applySelectionIndices,
        selectAgainst,
        readSelected,
        readSelectionPreview,
        updateMarqueePreview,
        commitMarqueeSelection,
    };
}
