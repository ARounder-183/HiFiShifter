/**
 * 控制器行的**指针入口**：按下 / 移动 / 离开 / 双击。
 *
 * 四条事件共用同一份"命中了哪个点 / 哪根柱"的算术；右键与按键在
 * `useMidiLaneMenuHandlers`（它们只读菜单上下文，不碰手势草稿）。
 */
import React from "react";

import type { MidiLaneSpec } from "../../../features/midiEditor/lanes";
import { isModifierActive } from "../../../features/keybindings/keybindingsSlice";
import {
    applyStroke,
    expressionValueAt,
    removePoints,
    type MidiExpressionSource,
} from "./midiExpressionEdit";
import { toBackendExpression } from "../../../features/midiEditor/types";
import { isMidiLaneGesture, makeLaneGesture } from "./midiGestureState";
import { indicesOfHandles } from "./midiNoteIdentity";
import { hitMidiExpressionPoint } from "./midiLaneModel";
import { planVelocityBarEdit, velocityBarAtPoint } from "./midiVelocityLayout";
import { xToSec } from "./midiViewport";
import { expressionPointOf } from "./midiLanePointGeometry";
import type { MidiLaneHandlerDeps } from "./midiLaneHandlerDeps";

export function useMidiLanePointerHandlers(deps: MidiLaneHandlerDeps) {
    const {
        applyCursor,
        baseNotes,
        beginLaneGesture,
        canWrite,
        clearLanePointSelection,
        commitOps,
        draftRef,
        expressionEditChannelFor,
        expressionEventsRef,
        gestureBase,
        gestureRef,
        grid,
        kbErase,
        kbNoSnap,
        kbVelocityRamp,
        laneReadonlyFor,
        maxTimeSec,
        openVelocityDialog,
        readViewport,
        readout,
        readoutPosition,
        requestFrame,
        selectAgainst,
        selectLanePoint,
        selectionRef,
        setHoverLanePoint,
        snapEnabled,
        t,
        tVars,
        velocityBarsFor,
        writeExpressionDraft,
    } = deps;

    const onLanePointerDown = React.useCallback(
        (spec: MidiLaneSpec, event: React.PointerEvent<HTMLCanvasElement>) => {
            /*
             * 【门槛不再问"有没有快照"】空编辑器里 `snapshotRef.current` 恒为 null，
             * 旧门槛让整条行栈**按下去什么都不发生**，而外观与可写时完全一致。
             * 现在唯一的门槛是"这一行能不能写" —— 草稿态由 `laneReadonlyFor` 明确
             * 回答"先画一个音符"，而不是静默失效。
             */
            if (event.button !== 0) return;
            if (gestureRef.current) return;
            if (!canWrite || laneReadonlyFor(spec)) return;
            const rect = event.currentTarget.getBoundingClientRect();
            const base = baseNotes();
            const baseFields = gestureBase(event, rect, base);

            if (spec.source.kind === "velocity") {
                const hit = velocityBarAtPoint({
                    notes: base,
                    v: readViewport(),
                    xPx: baseFields.lastX,
                    yPx: baseFields.lastY,
                    heightPx: baseFields.laneHeight,
                    tolerancePx: 6,
                    rects: velocityBarsFor(base, rect),
                });
                if (hit == null) {
                    /*
                     * 空白处按下 = 力度涂抹：这一笔划过哪些柱，就把它们刷成指针的高度。
                     * 起点不选中、不改选区：涂抹是"改值"，不是"选谁"。
                     */
                    draftRef.current = base;
                    beginLaneGesture(
                        makeLaneGesture(baseFields, "velocity-paint", {
                            indices: [],
                            primaryIndex: -1,
                        }),
                        event.currentTarget,
                    );
                    return;
                }
                /*
                 * 【为什么"命中柱在选区里"要改整组】和弦的柱是**一根**，而选区可能是
                 * 八枚音符。此时用户按下的意思是"把这批一起调"，不是"只调这一枚"；
                 * 反之若命中的柱不在选区里，选区先被替换成这一根柱代表的全部音符。
                 */
                let indices = indicesOfHandles(base, selectionRef.current);
                if (!hit.indices.some((index) => indices.includes(index))) {
                    selectAgainst(base, hit.indices, false);
                    indices = [...hit.indices];
                }
                draftRef.current = base;
                /*
                 * Alt + 拖动 = 力度**渐变**（起点值 → 终点值，区间内线性插值）。
                 * 与自由笔画互斥：按下时的修饰键决定这一笔走哪条路径。
                 */
                beginLaneGesture(
                    isModifierActive(kbVelocityRamp, event)
                        ? makeLaneGesture(baseFields, "velocity-ramp", {
                              indices,
                              primaryIndex: hit.index,
                          })
                        : makeLaneGesture(baseFields, "velocity", {
                              indices,
                              primaryIndex: hit.index,
                          }),
                    event.currentTarget,
                );
                return;
            }

            const source: MidiExpressionSource = spec.source;
            const channel = expressionEditChannelFor(spec);
            const events = expressionEventsRef.current;
            const point = expressionPointOf(source, event.currentTarget, event, {
                grid,
                maxTimeSec,
                readViewport,
                snapEnabled,
                noSnap: isModifierActive(kbNoSnap, event.nativeEvent),
            });
            const hit = hitMidiExpressionPoint({
                events,
                source,
                channel: spec.channel,
                view: point.view,
                xPx: point.x,
                yPx: point.y,
                heightPx: point.heightPx,
                // 点只有 3px，命中容差要比它宽：抓得住才算"能编辑"。
                tolerancePx: 7,
            });
            const expressionExtra = { laneId: spec.id, source, channel, baseEvents: events };
            /*
             * 三种按下，三种**都不写草稿**（Alt 例外：它按下就写"删掉后的结果"）。
             *
             * 空白按下不写草稿，是"单击 = 定位、双击 = 插入"能成立的全部原因：
             * 旧实现在这里立刻造点，于是单击空白会写事件、双击空白会先建后删。
             */
            if (isModifierActive(kbErase, event)) {
                const erased = new Set<number>(hit ? [hit.index] : []);
                /*
                 * Alt + 点中一个点：草稿**当场**就是"删掉它"的结果。
                 *
                 * 旧实现写的是原表，松手时 `releaseExpression` 判定"没有变化"
                 * 于是什么都不提交 —— Alt+单击一个控制器点永远不会删掉它。
                 */
                writeExpressionDraft(
                    spec.id,
                    hit ? removePoints({ events, indices: [hit.index] }) : events,
                );
                beginLaneGesture(
                    makeLaneGesture({ ...baseFields, dragging: false }, "expression-erase", {
                        ...expressionExtra,
                        erased,
                    }),
                    event.currentTarget,
                );
                requestFrame();
                return;
            }
            if (hit) {
                // 按下一个点 = **选中它**。只有真的拖动才移动（见 expressionPointMove）。
                selectLanePoint(spec, hit.index);
                beginLaneGesture(
                    makeLaneGesture({ ...baseFields, dragging: false }, "expression-point", {
                        ...expressionExtra,
                        pointIndex: hit.index,
                    }),
                    event.currentTarget,
                );
                return;
            }
            clearLanePointSelection();
            beginLaneGesture(
                makeLaneGesture({ ...baseFields, dragging: false }, "expression-empty", {
                    ...expressionExtra,
                    anchorTimeSec: point.timeSec,
                    anchorValue: point.value,
                }),
                event.currentTarget,
            );
        },
        [
            baseNotes,
            beginLaneGesture,
            canWrite,
            clearLanePointSelection,
            draftRef,
            expressionEditChannelFor,
            expressionEventsRef,
            gestureBase,
            gestureRef,
            grid,
            kbErase,
            kbNoSnap,
            kbVelocityRamp,
            laneReadonlyFor,
            maxTimeSec,
            readViewport,
            requestFrame,
            selectAgainst,
            selectLanePoint,
            selectionRef,
            snapEnabled,
            velocityBarsFor,
            writeExpressionDraft,
        ],
    );

    // ── 悬停 ────────────────────────────────────────────────────────
    const onLanePointerMove = React.useCallback(
        (spec: MidiLaneSpec, event: React.PointerEvent<HTMLCanvasElement>) => {
            const active = gestureRef.current;
            if (active) {
                /*
                 * 拖动中：纵向值拖拽的光标是 `ns-resize`，**不是**抓取手。
                 *
                 * 抓取手表达的是"我在搬一个对象"（控制器点就是那种东西）；力度柱拖的是
                 * "这根柱子的高度"，而高度是上下调的。光标是"这一下会发生什么"的承诺，
                 * 两个方向相反的承诺不能共用一个符号。
                 */
                if (spec.source.kind === "velocity") {
                    applyCursor("ns-resize", event.currentTarget);
                    return;
                }
                if (!isMidiLaneGesture(active)) return;
                switch (active.kind) {
                    case "expression-point":
                        applyCursor("grabbing", event.currentTarget);
                        break;
                    case "expression-erase":
                        applyCursor("not-allowed", event.currentTarget);
                        break;
                    case "expression-empty":
                    case "expression-stroke":
                        applyCursor("crosshair", event.currentTarget);
                        break;
                    default:
                        break;
                }
                return;
            }
            const rect = event.currentTarget.getBoundingClientRect();
            const view = readViewport();
            const base = baseNotes();
            /*
             * 【只读行不承诺任何动作】悬停光标此前不看 `laneReadonlyFor`：只读的控制器行
             * 照样给 `ns-resize` 与力度气泡，按下去却什么都不发生。只读是**行**的属性，
             * 两个绘图区必须用同一条判据 —— 这里与 `MidiLaneRow` 传给画布的是同一个函数。
             *
             * 读数**保留**：只读 = 不能改，不是不能看。
             */
            const readonly = laneReadonlyFor(spec);
            if (spec.source.kind === "velocity") {
                const hit = velocityBarAtPoint({
                    notes: base,
                    v: view,
                    xPx: event.clientX - rect.left,
                    yPx: event.clientY - rect.top,
                    heightPx: Math.max(1, Math.round(rect.height)),
                    tolerancePx: 6,
                    rects: velocityBarsFor(base, rect),
                });
                applyCursor(readonly || hit == null ? "default" : "ns-resize", event.currentTarget);
                const note = hit == null ? undefined : base[hit.index];
                if (note) {
                    readout.showHover(event, [
                        tVars("midi_velocity_value", {
                            lane: t("midi_velocity_lane"),
                            value: Math.round(note.velocity),
                        }),
                    ]);
                } else {
                    readout.hideHover();
                }
                return;
            }
            const source: MidiExpressionSource = spec.source;
            const events = expressionEventsRef.current;
            /*
             * 悬停先回答"指针下面有没有一个点" —— 它决定**光标**（能抓 / 能画 / 只读）。
             * 旧实现无论悬停在哪里都是 `default`，用户没有任何办法知道这一下按下去
             * 会发生什么。
             */
            const point = expressionPointOf(source, event.currentTarget, event, {
                grid,
                maxTimeSec,
                readViewport,
                snapEnabled: false,
                noSnap: true,
            });
            const hit = hitMidiExpressionPoint({
                events,
                source,
                channel: spec.channel,
                view: point.view,
                xPx: point.x,
                yPx: point.y,
                heightPx: point.heightPx,
                tolerancePx: 7,
            });
            setHoverLanePoint(hit ? spec.id : null, hit ? hit.index : 0);
            applyCursor(readonly ? "default" : hit ? "move" : "crosshair", event.currentTarget);
            /*
             * 读数回答"这一刻的曲线值是多少"。CC 是阶梯、弯音是折线 —— 两者的取值
             * 方式不同（见 `expressionValueAt`），旧实现统一取"最后一个点"，
             * 于是弯音在两点之间显示的永远是左边那个点的值。
             */
            const sec = xToSec(view, event.clientX - rect.left);
            const value = expressionValueAt({
                events,
                source,
                channel: spec.channel,
                sec,
            });
            if (value == null) {
                readout.hideHover();
                return;
            }
            const rounded = Math.round(value);
            if (source.kind === "pitch_bend") {
                readout.showHover(event, [
                    tVars("midi_readout_pitch_bend_at", {
                        time: readoutPosition(sec),
                        value: (rounded > 0 ? "+" : "") + String(rounded),
                    }),
                ]);
                return;
            }
            readout.showHover(event, [
                tVars("midi_readout_cc_at", {
                    n: source.controller,
                    time: readoutPosition(sec),
                    value: rounded,
                }),
            ]);
        },
        [
            applyCursor,
            baseNotes,
            expressionEventsRef,
            gestureRef,
            grid,
            laneReadonlyFor,
            maxTimeSec,
            readViewport,
            readout,
            readoutPosition,
            setHoverLanePoint,
            t,
            tVars,
            velocityBarsFor,
        ],
    );

    /** 离开一行：读数与悬停环必须跟着消失（拖动中不清 —— 那时读数由手势层接管）。 */
    const onLanePointerLeave = React.useCallback(
        (_spec: MidiLaneSpec) => {
            if (gestureRef.current) return;
            setHoverLanePoint(null, 0);
            readout.hideHover();
        },
        [gestureRef, readout, setHoverLanePoint],
    );

    /**
     * 双击一行。
     *
     * - 控制器点：删掉它（与卷帘双击音符同一条手势语言）；
     * - 力度柱：打开"固定力度"对话框并预填该柱的值（D-15）—— 删的是音符而不是
     *   力度，所以不能照抄"双击 = 删除"，但"就地改这一个值"是同一种期望。
     */
    const onLaneDoubleClick = React.useCallback(
        (spec: MidiLaneSpec, event: React.MouseEvent<HTMLCanvasElement>) => {
            if (!canWrite || laneReadonlyFor(spec)) return;
            if (spec.source.kind === "velocity") {
                const base = baseNotes();
                const rect = event.currentTarget.getBoundingClientRect();
                const plan = planVelocityBarEdit({
                    notes: base,
                    v: readViewport(),
                    xPx: event.clientX - rect.left,
                    yPx: event.clientY - rect.top,
                    heightPx: Math.max(1, Math.round(rect.height)),
                    tolerancePx: 6,
                    selectedIndices: indicesOfHandles(base, selectionRef.current),
                    rects: velocityBarsFor(base, rect),
                });
                if (!plan) return;
                // 双击选区之外的柱 = "我要改的是这一根"；选区内的柱保留整段选区。
                if (!plan.keepSelection) selectAgainst(base, plan.indices, false);
                openVelocityDialog(plan.value);
                return;
            }
            const source: MidiExpressionSource = spec.source;
            const point = expressionPointOf(source, event.currentTarget, event, {
                grid,
                maxTimeSec,
                readViewport,
                snapEnabled,
                noSnap: isModifierActive(kbNoSnap, event.nativeEvent),
            });
            const events = expressionEventsRef.current;
            const hit = hitMidiExpressionPoint({
                events,
                source,
                channel: spec.channel,
                view: point.view,
                xPx: point.x,
                yPx: point.y,
                heightPx: point.heightPx,
                tolerancePx: 7,
            });
            if (hit) {
                // 双击一个点 = 删除它（与卷帘双击音符同一条手势语言）。
                clearLanePointSelection();
                void commitOps(
                    [
                        {
                            type: "set_expression",
                            expression: removePoints({
                                events,
                                indices: [hit.index],
                            }).map(toBackendExpression),
                        },
                    ],
                    null,
                );
                return;
            }
            /*
             * 双击空白 = **插入一个点**。
             *
             * 旧实现到这里直接 return，而"插入"发生在 pointerdown 的立即造点里 ——
             * 于是双击空白是"先建一个、再删掉"：两条撤销，点闪一下就没了。
             * 单点创建走双击，与"单击 = 定位、拖动 = 绘制"一起构成一套完整语法。
             */
            const inserted = applyStroke({
                events,
                source,
                channel: expressionEditChannelFor(spec),
                samples: [{ timeSec: point.timeSec, value: point.value }],
            });
            void commitOps(
                [{ type: "set_expression", expression: inserted.map(toBackendExpression) }],
                null,
            );
        },
        [
            baseNotes,
            canWrite,
            clearLanePointSelection,
            commitOps,
            expressionEditChannelFor,
            expressionEventsRef,
            grid,
            kbNoSnap,
            laneReadonlyFor,
            maxTimeSec,
            openVelocityDialog,
            readViewport,
            selectAgainst,
            selectionRef,
            snapEnabled,
            velocityBarsFor,
        ],
    );

    return {
        onLanePointerDown,
        onLanePointerMove,
        onLanePointerLeave,
        onLaneDoubleClick,
    };
}
