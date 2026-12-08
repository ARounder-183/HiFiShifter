/**
 * 控制器行的**右键菜单与键盘**入口。
 *
 * 这两条不产生手势草稿（右键只开菜单，按键只做"插入 / 删除 / 上下微调"），因此与
 * 指针那四条分开：改菜单结构的人不需要读命中容差。
 */
import React from "react";

import type { MidiLaneSpec } from "../../../features/midiEditor/lanes";
import { isModifierActive } from "../../../features/keybindings/keybindingsSlice";
import {
    applyStroke,
    movePoint,
    removePoints,
    snapExpressionTime,
    type MidiExpressionSource,
} from "./midiExpressionEdit";
import { toBackendExpression } from "../../../features/midiEditor/types";
import { buildOpsForNextNotes } from "./midiEditorState";
import { expressionIndexFor } from "./midiExpressionIndex";
import { handleAt, indicesOfHandles, type MidiNoteHandle } from "./midiNoteIdentity";
import { hitMidiExpressionPoint } from "./midiLaneModel";
import { velocityBarAtPoint } from "./midiVelocityLayout";
import { velocityKeyEdit, withVelocity } from "./midiVelocityKeyMap";
import { xToSec } from "./midiViewport";
import type { MidiLaneMenuContext } from "./useMidiEditorMenu";
import type { MidiLaneMenuSurface } from "./midiMenuModel";
import {
    expressionPointOf,
    laneEventChannel,
    laneEventValue,
    matchesLaneSource,
} from "./midiLanePointGeometry";
import type { MidiLaneHandlerDeps } from "./midiLaneHandlerDeps";

export function useMidiLaneMenuHandlers(deps: MidiLaneHandlerDeps) {
    const {
        baseNotes,
        canWrite,
        clearLanePointSelection,
        commitOps,
        expressionEditChannelFor,
        expressionEventsRef,
        grid,
        kbNoSnap,
        kbRangeSelect,
        laneMenuRef,
        laneReadonlyFor,
        maxTimeSec,
        openVelocityDialog,
        pointSelectionRef,
        readPlayheadSourceSec,
        readSelectedPointIndex,
        readViewport,
        rememberLanePoint,
        selectLanePoint,
        selectionRef,
        setLaneMenu,
        snapEnabled,
        velocityBarsFor,
    } = deps;

    /** 右键（同一条纪律：拦默认菜单，开项目菜单）。 */
    const onLaneContextMenu = React.useCallback(
        (spec: MidiLaneSpec, event: React.MouseEvent<HTMLCanvasElement>) => {
            event.preventDefault();
            /*
             * 【菜单在草稿态也要能开】旧门槛问的是"有没有快照"，于是空编辑器里
             * 右键控制器行什么都不发生 —— 而"插入控制器点 / 清空这条控制器"正是
             * 空编辑器里最需要的两条命令。可写性由 `canWrite` 判，逐项能力由菜单
             * 自己按 `laneWritable` 隐藏 / 禁用。
             */
            if (!canWrite) return;
            const rect = event.currentTarget.getBoundingClientRect();
            const view = readViewport();
            const base = baseNotes();
            const x = event.clientX - rect.left;
            const y = event.clientY - rect.top;
            let context: MidiLaneMenuContext;
            if (spec.source.kind === "velocity") {
                const hit = velocityBarAtPoint({
                    notes: base,
                    v: view,
                    xPx: x,
                    yPx: y,
                    heightPx: Math.max(1, Math.round(rect.height)),
                    tolerancePx: 6,
                    rects: velocityBarsFor(base, rect),
                });
                const note = hit ? base[hit.index] : undefined;
                context = {
                    laneId: spec.id,
                    surface: (hit ? "laneVelocityBar" : "laneVelocityEmpty") as MidiLaneMenuSurface,
                    barIndices: hit?.indices ?? [],
                    pointIndex: -1,
                    timeSec: xToSec(view, x),
                    value: note ? Math.round(note.velocity) : 0,
                    muted: hit ? hit.indices.every((index) => base[index]?.muted === true) : false,
                    bend: false,
                };
            } else {
                const source: MidiExpressionSource = spec.source;
                const point = expressionPointOf(source, event.currentTarget, event, {
                    grid,
                    maxTimeSec,
                    readViewport,
                    snapEnabled,
                    noSnap: isModifierActive(kbNoSnap, event.nativeEvent),
                });
                const hit = hitMidiExpressionPoint({
                    events: expressionEventsRef.current,
                    source,
                    channel: spec.channel,
                    view,
                    xPx: x,
                    yPx: y,
                    heightPx: point.heightPx,
                    tolerancePx: 6,
                });
                /*
                 * 右键一个点 = **先选中它，再开菜单**。菜单里的"设值 / 删除 / 吸附"
                 * 都指向这个点；不先选中，用户看到的菜单与屏幕上高亮的对象不一致。
                 */
                if (hit) selectLanePoint(spec, hit.index);
                else clearLanePointSelection();
                context = {
                    laneId: spec.id,
                    surface: (hit ? "laneExprPoint" : "laneExprEmpty") as MidiLaneMenuSurface,
                    barIndices: [],
                    pointIndex: hit?.index ?? -1,
                    timeSec: point.timeSec,
                    value: Math.round(point.value),
                    muted: false,
                    bend: spec.source.kind === "pitch_bend",
                };
            }
            laneMenuRef.current = context;
            setLaneMenu({ x: event.clientX, y: event.clientY, ...context });
        },
        [
            baseNotes,
            canWrite,
            clearLanePointSelection,
            expressionEventsRef,
            grid,
            kbNoSnap,
            laneMenuRef,
            maxTimeSec,
            readViewport,
            selectLanePoint,
            setLaneMenu,
            snapEnabled,
            velocityBarsFor,
        ],
    );

    /**
     * 控制器行的**键盘路径**。
     *
     * 【为什么必须补齐】控制器行此前只有指针路径：键盘用户无法建点、删点、调值，
     * 而它在视觉上是一块完全可编辑的表面（上一轮把它登记成未完成项 N-6）。
     *
     * 每条 handled 的分支都 `preventDefault + stopPropagation` —— 否则全局的
     * `midiEditor.nudge`（方向键）与 `midiEditor.delete` 会先一步抢走它们。
     * 未 handled 的键（Tab / 其它）一律不拦截。
     */
    const onLaneKeyDown = React.useCallback(
        (spec: MidiLaneSpec, event: React.KeyboardEvent<HTMLCanvasElement>) => {
            if (!canWrite || laneReadonlyFor(spec)) return;
            const handled = () => {
                event.preventDefault();
                event.stopPropagation();
            };
            /*
             * 力度行：与控制器行**同一份契约**（I126）。
             *
             * 【为什么它此前没有这一段】它只能鼠标。同一个行栈里，控制器行可 Tab、
             * 可 ←→↑↓ / Home / End / Enter，力度行 —— 最常用的那一条 —— 键盘用户
             * 连焦点都进不来。映射表本身是纯函数（见 `midiVelocityKeyMap`）。
             */
            if (spec.source.kind === "velocity") {
                const edit = velocityKeyEdit(
                    event.key,
                    // 细调修饰键与控制器行的"±10"是**同一个绑定**：同一条行栈里
                    // 同一个语义不能有两个键。
                    isModifierActive(kbRangeSelect, event),
                );
                if (edit == null) return;
                const base = baseNotes();
                const indices = indicesOfHandles(base, selectionRef.current);
                // 没有选中时什么都不做，但也不吃按键（那一下属于别处）。
                if (indices.length === 0) return;
                handled();
                if (edit.kind === "dialog") {
                    /*
                     * 预填值 = 选中音符里**最大**的那一个，与聚合柱显示的数同一个
                     * （见 `velocityBarValue`）：用户看到最高的那根柱，对话框里就是它。
                     */
                    let value = 0;
                    for (const index of indices) {
                        const note = base[index];
                        if (note && note.velocity > value) value = note.velocity;
                    }
                    openVelocityDialog(value);
                    return;
                }
                const wanted = new Set(indices);
                const next = base.map((note, index) =>
                    wanted.has(index)
                        ? withVelocity(
                              note,
                              edit.kind === "delta" ? note.velocity + edit.amount : edit.value,
                          )
                        : note,
                );
                const keep = new Set<MidiNoteHandle>();
                for (const index of indices) {
                    const handle = handleAt(next, index);
                    if (handle) keep.add(handle);
                }
                // 力度调整：op 形状与"拖一下音符"相同，种类必须显式标注。
                void commitOps(buildOpsForNextNotes(base, next), keep, { step: "velocity" });
                return;
            }
            // 走到这里只剩下控制器源（力度已在上面 return）—— 类型收窄即证明。
            const source: MidiExpressionSource = spec.source;
            const events = expressionEventsRef.current;
            const selectedIndex = readSelectedPointIndex(spec);
            const selectedEvent = selectedIndex == null ? undefined : events[selectedIndex];
            const selectedValue = selectedEvent ? laneEventValue(selectedEvent) : null;
            /** 选中点的身份跟着一次纯时间 / 纯值的改动走。 */
            const retarget = (patch: { timeSec?: number; value?: number }) => {
                const record = pointSelectionRef.current;
                if (!record) return;
                pointSelectionRef.current = { ...record, ...patch };
            };

            switch (event.key) {
                case "Delete":
                case "Backspace": {
                    if (selectedIndex == null) return;
                    handled();
                    clearLanePointSelection();
                    void commitOps(
                        [
                            {
                                type: "set_expression",
                                expression: removePoints({ events, indices: [selectedIndex] }).map(
                                    toBackendExpression,
                                ),
                            },
                        ],
                        null,
                    );
                    return;
                }
                case "ArrowLeft":
                case "ArrowRight": {
                    if (!selectedEvent || selectedIndex == null) return;
                    handled();
                    const direction = event.key === "ArrowLeft" ? -1 : 1;
                    const stepSec = grid.stepSecAt(selectedEvent.timeSec);
                    const nextTimeSec = snapExpressionTime({
                        timeSec: selectedEvent.timeSec + direction * stepSec,
                        grid,
                        snapEnabled,
                        noSnap: false,
                        lengthSec: maxTimeSec,
                    });
                    if (Math.abs(nextTimeSec - selectedEvent.timeSec) < 1e-9) return;
                    retarget({ timeSec: nextTimeSec });
                    const next = movePoint({
                        events,
                        index: selectedIndex,
                        timeSec: nextTimeSec,
                        value: selectedValue ?? 0,
                        lengthSec: maxTimeSec,
                    });
                    void commitOps(
                        [{ type: "set_expression", expression: next.map(toBackendExpression) }],
                        null,
                    );
                    return;
                }
                case "ArrowUp":
                case "ArrowDown": {
                    if (!selectedEvent || selectedIndex == null) return;
                    handled();
                    // ±10 走「范围选择」修饰键（默认 Shift），±1 是常态 —— 与键位设置同源，
                    // 不在这里写死 Shift。
                    const magnitude = isModifierActive(kbRangeSelect, event) ? 10 : 1;
                    const direction = event.key === "ArrowUp" ? 1 : -1;
                    const range =
                        source.kind === "pitch_bend"
                            ? { min: -8192, max: 8191 }
                            : { min: 0, max: 127 };
                    const nextValue = Math.max(
                        range.min,
                        Math.min(range.max, (selectedValue ?? 0) + direction * magnitude),
                    );
                    retarget({ value: nextValue });
                    const next = movePoint({
                        events,
                        index: selectedIndex,
                        timeSec: selectedEvent.timeSec,
                        value: nextValue,
                        lengthSec: maxTimeSec,
                    });
                    void commitOps(
                        [{ type: "set_expression", expression: next.map(toBackendExpression) }],
                        null,
                    );
                    return;
                }
                case "Home":
                case "End": {
                    const points = expressionIndexFor(events, source, spec.channel).points;
                    if (points.length === 0) return;
                    handled();
                    const target = event.key === "Home" ? points[0]! : points[points.length - 1]!;
                    rememberLanePoint(spec, events, target.index);
                    return;
                }
                case "Enter": {
                    handled();
                    const channel = expressionEditChannelFor(spec);
                    const playhead = readPlayheadSourceSec();
                    const timeSec = snapExpressionTime({
                        timeSec: playhead ?? selectedEvent?.timeSec ?? 0,
                        grid,
                        snapEnabled,
                        noSnap: false,
                        lengthSec: maxTimeSec,
                    });
                    const value = selectedValue ?? (source.kind === "pitch_bend" ? 0 : 64);
                    const inserted = applyStroke({
                        events,
                        source,
                        channel,
                        samples: [{ timeSec, value }],
                    });
                    const index = inserted.findIndex(
                        (entry) =>
                            matchesLaneSource(entry, source) &&
                            Math.abs(entry.timeSec - timeSec) < 1e-9 &&
                            laneEventChannel(entry) === channel,
                    );
                    if (index >= 0) rememberLanePoint(spec, inserted, index);
                    void commitOps(
                        [{ type: "set_expression", expression: inserted.map(toBackendExpression) }],
                        null,
                    );
                    return;
                }
                case "Escape": {
                    // 没有选中时不拦：那一下属于全局的"清空选区"。
                    if (pointSelectionRef.current == null) return;
                    handled();
                    clearLanePointSelection();
                    return;
                }
                default:
                    return;
            }
        },
        [
            baseNotes,
            canWrite,
            clearLanePointSelection,
            commitOps,
            expressionEditChannelFor,
            expressionEventsRef,
            grid,
            kbRangeSelect,
            laneReadonlyFor,
            pointSelectionRef,
            maxTimeSec,
            openVelocityDialog,
            snapEnabled,
            readPlayheadSourceSec,
            readSelectedPointIndex,
            rememberLanePoint,
            selectionRef,
        ],
    );

    return {
        onLaneContextMenu,
        onLaneKeyDown,
    };
}
