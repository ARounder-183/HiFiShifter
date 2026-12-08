/**
 * 控制器行事件处理器的**依赖表**。
 *
 * # 为什么单独一份
 *
 * 六个处理器分成两份文件（指针 / 菜单与键盘），但依赖是同一张表。表放在这里，两份
 * 实现各 import 一次 —— 而不是各写一份"我要哪些句柄"，再在类型上慢慢漂移。
 */
import type React from "react";

import type { MidiExpressionEvent, MidiNote } from "../../../features/midiEditor/types";
import type { MidiLaneSpec } from "../../../features/midiEditor/lanes";
import type { VelocityBarRect } from "./midiVelocityLayout";
import type { MidiGestureBase, MidiLaneGesture } from "./midiGestureState";
import type { LanePointSelectionRecord } from "./midiLanePointGeometry";
import type { MidiEditorLaneGesturesArgs } from "./useMidiEditorLaneGestures";

export interface MidiLaneHandlerDeps extends MidiEditorLaneGesturesArgs {
    readonly beginLaneGesture: (gesture: MidiLaneGesture, captureTarget: Element | null) => void;
    readonly clearLanePointSelection: () => void;
    readonly gestureBase: (
        event: React.PointerEvent<HTMLCanvasElement>,
        rect: DOMRect,
        base: readonly MidiNote[],
    ) => MidiGestureBase;
    readonly pointSelectionRef: React.RefObject<LanePointSelectionRecord | null>;
    readonly readSelectedPointIndex: (spec: MidiLaneSpec) => number | null;
    readonly rememberLanePoint: (
        spec: MidiLaneSpec,
        events: readonly MidiExpressionEvent[],
        index: number,
    ) => void;
    readonly selectLanePoint: (spec: MidiLaneSpec, index: number) => void;
    readonly setHoverLanePoint: (laneId: string | null, index: number) => void;
    readonly velocityBarsFor: (
        notes: readonly MidiNote[],
        rect: DOMRect,
    ) => readonly VelocityBarRect[];
    readonly writeExpressionDraft: (
        laneId: string,
        events: readonly MidiExpressionEvent[] | null,
    ) => void;
}
