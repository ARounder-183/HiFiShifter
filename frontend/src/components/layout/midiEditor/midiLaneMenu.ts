/**
 * 控制器**行栈菜单**与**手势表**：用户在一条 lane 上能做的全部动作。
 *
 * 菜单是纯数据（"哪一条命令 + 什么载荷"），手势表是"每种手势移动 / 松手做什么"。
 * 两者共享同一份 `MidiLaneGestureContext` 与同一条命令注册表。
 */
import type React from "react";

import type { AppMenuItemSpec } from "../../../ui/Menu";
import type { MessageKey } from "../../../i18n/messages";
import {
    MAX_MIDI_LANES,
    hasMidiLaneTarget,
    midiLaneSourceEquals,
    midiLaneTargetEquals,
    midiLaneWritesEvents,
    type MidiLaneSource,
    type MidiLaneSpec,
} from "../../../features/midiEditor/lanes";
import { midiLaneLabel } from "../../../features/midiEditor/labels";
import type {
    ExpressionRoundTrip,
    MidiEditOp,
    MidiEditStep,
    MidiExpressionEvent,
    MidiNote,
} from "../../../features/midiEditor/types";
import { MIDI_CHANNEL_INDICES } from "../../../features/midiEditor/channels";
import { isModifierActive } from "../../../features/keybindings/keybindingsSlice";
import type { Keybinding } from "../../../features/keybindings/types";
import type { MidiEditorViewportApi } from "./useMidiViewportState";
import type { MidiReadoutApi } from "./useMidiReadout";
import type { MidiCommitToken } from "./useMidiTakeSession";
import { buildOpsForNextNotes, planVelocity } from "./midiEditorState";
import { planVelocityRamp } from "./midiVelocityRamp";
import { velocityBarAtColumnX } from "./midiVelocityLayout";
import { velocityDeltaAtY, velocityFineDeltaAtY, velocityValueAtY } from "./midiLaneGeometry";
import {
    expressionEmptyMove,
    expressionEmptyRelease,
    expressionEraseMove,
    expressionPointMove,
    expressionStrokeMove,
    releaseExpression,
} from "./midiLaneModel";
import { formatSignedIntDelta, withDeltaText } from "../shared/deltaText";
import { readDevicePixelRatio } from "../../../utils/devicePixelLine";
import { handleAt, type MidiNoteHandle } from "./midiNoteIdentity";
import {
    type MidiContentPoint,
    type MidiLaneGesture,
    type MidiLaneGestureOf,
} from "./midiGestureState";
import { xToSec, type MidiViewport } from "./midiViewport";
import type { MidiMusicalGrid } from "../../../features/midiEditor/musicalGrid";
import type { MidiRunCommand } from "./midiCommandSpecs";
import { encodeLaneSource, encodeLaneTarget } from "./midiCommandPayloads";

/** 控制器分页（每页 32 个，闭区间）。 */
const MIDI_LANE_CC_PAGES: readonly { readonly from: number; readonly to: number }[] = [
    { from: 0, to: 31 },
    { from: 32, to: 63 },
    { from: 64, to: 95 },
    { from: 96, to: 127 },
];

/** 菜单输入。 */
export interface MidiLaneMenuInput {
    readonly lanes: readonly MidiLaneSpec[];
    readonly laneVisible: boolean;
    /** 往返能力位：决定菜单里有没有"只读"标注。 */
    readonly expressionRoundTrip: ExpressionRoundTrip;
    /** 目标行（左侧标签的菜单）；null = 工具条按钮（增删 + 显隐）。 */
    readonly targetLaneId: string | null;
    readonly t: (key: MessageKey) => string;
    /** 模板文案（CC 号、分页标签这类需要插值的）。 */
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
    /** 命令分发（与右键菜单、命令带同一条路径）。 */
    readonly runCommand: MidiRunCommand;
}

/**
 * 构建行栈菜单。
 *
 * 工具条：显隐 / 添加行 ▸ / 删除行 ▸
 * 头部：  数据源 ▸ / 通道 ▸ / 删除这一行
 *
 * 【为什么没有「行高 ▸ 紧凑/标准/高」】行高只有一个入口：行带顶边的抓手。它是一条
 * 连续可拖的带（`[min, max]` 任意高度），而三档菜单只能表达三个值 —— 用户拖到 73px
 * 之后打开菜单，三个 `radio` 一个都不亮：菜单在说"这条行的高度不属于这三档里的
 * 任何一个"，而它同时又不给第四档。同一个量两个入口、其中一个只会说谎（R-01）。
 */
export function buildMidiLaneStackMenu(input: MidiLaneMenuInput): AppMenuItemSpec[] {
    const { lanes, runCommand, t, tVars } = input;
    // 只在"写回会丢事件"时标注；可写时一个"只读"字样都不该出现。
    const readonlyHint =
        input.expressionRoundTrip === "notesAndControllersOnly"
            ? t("midi_lane_roundtrip_partial")
            : undefined;
    const full = lanes.length >= MAX_MIDI_LANES;
    const target =
        input.targetLaneId == null
            ? undefined
            : lanes.find((lane) => lane.id === input.targetLaneId);

    /**
     * 一个源能不能加进行栈。
     *
     * 【判重看"源 + 通道"】CC 11 · CH 1 已经在行栈里，仍然可以再开一条 CC 11 · CH 2
     * —— 那是两条**不同**的曲线。力度行只比源（它的通道是显示过滤）。
     */
    const addChannelFor = (source: MidiLaneSource): number | null =>
        midiLaneWritesEvents(source) ? 0 : null;
    const canAdd = (source: MidiLaneSource): boolean =>
        !full && !hasMidiLaneTarget(lanes, source, addChannelFor(source));

    /**
     * 改源时能不能选这个源：**别的行**已经有的不能再选。
     *
     * 【为什么不是一律可选】行栈里出现两条 CC11，用户会以为"一条是旧的"，而它们
     * 画的是同一份数据、改哪条都一样 —— 一个不可能被理解的界面状态。
     */
    const canReplace = (source: MidiLaneSource): boolean => {
        // 改源时这一行保留它自己的通道（控制器行永远有具体通道）。
        const channel = midiLaneWritesEvents(source) ? (target?.channel ?? 0) : null;
        return !lanes.some(
            (lane) => lane.id !== target?.id && midiLaneTargetEquals(lane, { source, channel }),
        );
    };

    /**
     * 一串"选源"的条目（添加 / 改源共用，只有命令不同）。
     *
     * 【为什么把命令名当参数】两个表面摆的是**同一份**清单（力度 / 弯音 / 四页 CC），
     * 只有点下去的那条命令不同：工具条是 `laneAdd`，行头部是 `laneSetSource`。
     * 写成两份清单的那一天，两处就会开始漂移（"工具条能加 CC 11、标签里没有"）。
     */
    const sourceItems = (
        selected: MidiLaneSource | null,
        mode: "add" | "replace",
        laneId: string,
    ): AppMenuItemSpec[] => {
        const pickable = (source: MidiLaneSource): boolean =>
            mode === "add" ? canAdd(source) : canReplace(source);
        /*
         * 点一个源 = **一条命令**（I309）：工具条发 `laneAdd`，行头部发
         * `laneSetSource`（载荷带"哪一行"）。两个分支都写成显式的 `runCommand`，
         * 而不是一个中间函数 —— 门禁按这个形状判断"菜单里没有内联动作"。
         */
        const ccPages: AppMenuItemSpec[] = MIDI_LANE_CC_PAGES.map((page) => ({
            key: "lane-cc-page-" + String(page.from),
            // 模板键：分页标签里有两个占位符，`replace` 链在五语系里都会漏一个。
            label: tVars("midi_lane_cc_page", { from: page.from, to: page.to }),
            items: Array.from({ length: page.to - page.from + 1 }, (_unused, offset) => {
                const controller = page.from + offset;
                const source: MidiLaneSource = { kind: "control_change", controller };
                return {
                    key: "lane-cc-" + String(controller),
                    label: tVars("midi_lane_cc", { n: controller }),
                    radio: true,
                    checked: selected != null && midiLaneSourceEquals(selected, source),
                    disabled: !pickable(source),
                    hint: pickable(source) ? readonlyHint : t("midi_lane_duplicate"),
                    onSelect: () =>
                        mode === "add"
                            ? runCommand("laneAdd", encodeLaneSource(source))
                            : runCommand(
                                  "laneSetSource",
                                  encodeLaneTarget(laneId, encodeLaneSource(source)),
                              ),
                };
            }),
        }));
        return [
            {
                key: "lane-source-velocity",
                label: t("midi_velocity_lane"),
                radio: true,
                checked: selected != null && selected.kind === "velocity",
                disabled: !pickable({ kind: "velocity" }),
                hint: pickable({ kind: "velocity" }) ? undefined : t("midi_lane_duplicate"),
                onSelect: () =>
                    mode === "add"
                        ? runCommand("laneAdd", encodeLaneSource({ kind: "velocity" }))
                        : runCommand(
                              "laneSetSource",
                              encodeLaneTarget(laneId, encodeLaneSource({ kind: "velocity" })),
                          ),
            },
            {
                key: "lane-source-pitch-bend",
                label: t("midi_expression_pitch_bend"),
                radio: true,
                checked: selected != null && selected.kind === "pitch_bend",
                disabled: !pickable({ kind: "pitch_bend" }),
                hint: pickable({ kind: "pitch_bend" }) ? readonlyHint : t("midi_lane_duplicate"),
                onSelect: () =>
                    mode === "add"
                        ? runCommand("laneAdd", encodeLaneSource({ kind: "pitch_bend" }))
                        : runCommand(
                              "laneSetSource",
                              encodeLaneTarget(laneId, encodeLaneSource({ kind: "pitch_bend" })),
                          ),
            },
            {
                key: "lane-source-cc",
                label: t("midi_expression_cc"),
                separatorBefore: true,
                items: ccPages,
            },
        ];
    };

    if (target) {
        return [
            {
                key: "lane-source",
                label: t("midi_lane_source"),
                items: sourceItems(target.source, "replace", target.id),
            },
            {
                key: "lane-channel",
                label: t("midi_lane_channel"),
                separatorBefore: true,
                items: [
                    /*
                     * 【控制器行没有「全部通道」】它的通道是**写入通道**：新点必须落到
                     * 一个具体通道上。一条"全部通道"的曲线无法定义"这个点写进哪个通道"
                     * —— 旧实现因此藏了一个默认值（选区唯一通道，否则 CH 1），用户画完
                     * 切一下过滤就"消失"了。
                     *
                     * 力度行保留它：那里的通道是**显示过滤**，不是写入通道。
                     */
                    ...(target.source.kind === "velocity"
                        ? [
                              {
                                  key: "lane-channel-all",
                                  label: t("midi_lane_all_channels"),
                                  radio: true,
                                  checked: target.channel == null,
                                  // 空字符串 = 「全部通道」（见 `laneSetChannel` 的载荷说明）。
                                  onSelect: () =>
                                      runCommand("laneSetChannel", encodeLaneTarget(target.id, "")),
                              },
                          ]
                        : []),
                    ...MIDI_CHANNEL_INDICES.map((channel) => ({
                        key: "lane-channel-" + String(channel),
                        label: String(channel + 1),
                        radio: true,
                        checked: target.channel === channel,
                        onSelect: () =>
                            runCommand("laneSetChannel", encodeLaneTarget(target.id, channel)),
                    })),
                ],
            },
            {
                key: "lane-remove",
                label: t("midi_lane_remove"),
                separatorBefore: true,
                danger: true,
                onSelect: () => runCommand("laneRemove", target.id),
            },
        ];
    }

    // 删除项的标签必须带通道：同一条 CC 11 可以在两行里（CH 1 / CH 2），
    // 只写 "CC 11" 的话两条菜单项一模一样。
    const removeItems: AppMenuItemSpec[] = lanes.map((lane) => ({
        key: "lane-remove-" + lane.id,
        label: midiLaneLabel(t, tVars, lane.source, lane.channel),
        onSelect: () => runCommand("laneRemove", lane.id),
    }));

    return [
        {
            key: "lane-visible",
            label: t("midi_lane_menu"),
            checked: input.laneVisible,
            keepOpen: true,
            onSelect: () => runCommand("laneToggleVisible"),
        },
        {
            key: "lane-add",
            label: t("midi_lane_add"),
            separatorBefore: true,
            disabled: full,
            hint: full ? tVars("midi_lane_stack_full", { n: MAX_MIDI_LANES }) : undefined,
            items: sourceItems(null, "add", ""),
        },
        {
            key: "lane-remove",
            label: t("midi_lane_remove"),
            disabled: lanes.length === 0,
            items: removeItems,
        },
    ];
}

/**
 * 行栈手势层需要的全部句柄。
 *
 * 两组字段各服务一种数据：上半段写音符表（力度），下半段写事件表（控制器）。
 * 一次性打包，是因为手势期间不能碰 React —— 表里的函数只写 ref、只调稳定句柄。
 */
export interface MidiLaneGestureContext {
    /** 力度手势的草稿（音符表）。 */
    readonly draftRef: React.RefObject<readonly MidiNote[] | null>;
    /**
     * 控制器手势的草稿（事件表）。
     *
     * 【为什么是读写函数而不是一个 ref】草稿带着 `laneId`：只有正在拖的那一行读它，
     * 其余行照旧读 confirmed。把"带 laneId"这件事关在这两个函数里，表就不必知道
     * 草稿的形状，也不会有人绕过 laneId 直接写 ref。
     */
    readonly readExpressionDraft: (laneId: string) => readonly MidiExpressionEvent[] | null;
    readonly writeExpressionDraft: (
        laneId: string,
        events: readonly MidiExpressionEvent[] | null,
    ) => void;
    readonly repaint: () => void;
    readonly requestFrame: () => void;
    readonly readViewport: () => MidiViewport;
    readonly readout: MidiReadoutApi;
    readonly readoutPosition: (sec: number) => string;
    readonly t: (key: MessageKey) => string;
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
    readonly kbFineAdjust: Keybinding;
    readonly kbNoSnap: Keybinding;
    readonly kbValueOnly: Keybinding;
    readonly grid: MidiMusicalGrid;
    readonly snapEnabled: boolean;
    /** 编辑时间的**物理**上界（24 小时，见 `MIDI_TIME_MAX_SEC`）。 */
    readonly maxTimeSec: number;
    /** 当前速度下一小节的秒数（手势期间延长可滚范围的步长，见 `MidiGestureContext.barSec`）。 */
    readonly barSec: number;
    /** 视口 API（手势期间临时延长可滚范围）。 */
    readonly viewportRef: React.RefObject<MidiEditorViewportApi>;
    /**
     * 把播放头放到这一秒（源域）。
     *
     * 【为什么控制器行需要它】单击空白 = 定位，是**与卷帘音符同一条**语法
     * （见 `MidiExpressionLane` 头注）。手势层不能自己写传输层状态。
     */
    readonly seekToSource: (sourceSec: number) => void;
    /**
     * 把 `gestureRef` 里的那一支换成升级后的手势（空白 → 绘制）。
     *
     * 【为什么需要它】"按下时什么都不做、越过 4px 才决定"要求手势**换种类**。
     * 换种类必须换掉守卫里那个对象，否则松手时收尾的还是"空白"那一支。
     */
    readonly upgradeGesture: (next: MidiLaneGesture) => void;
    readonly beginCommit: (
        ops: MidiEditOp[],
        keepKeys?: ReadonlySet<MidiNoteHandle> | null,
        options?: { readonly step?: MidiEditStep },
    ) => MidiCommitToken | null;
    readonly flushCommit: (token: MidiCommitToken, attempt?: number) => Promise<boolean>;
    /** 控制器手势：一次手势 = 一条 `set_expression`。 */
    readonly commitOps: (
        ops: MidiEditOp[],
        keepKeys?: ReadonlySet<MidiNoteHandle> | null,
        options?: { readonly afterExpression?: readonly MidiExpressionEvent[] },
    ) => Promise<boolean>;
}

/** 一条行栈手势的两个入口。 */
export interface MidiLaneGestureHandler<G extends MidiLaneGesture = MidiLaneGesture> {
    readonly onMove: (
        gesture: G,
        ctx: MidiLaneGestureContext,
        point: MidiContentPoint,
        event: globalThis.PointerEvent,
    ) => void;
    readonly onRelease: (
        gesture: G,
        ctx: MidiLaneGestureContext,
        event: globalThis.PointerEvent | null,
    ) => void;
    /**
     * 取消（Esc / 窗口失焦）：草稿丢弃，一个字节都不写。
     *
     * 【为什么在表里】"取消时要不要清理别的东西"是这一种手势的知识：控制器手势
     * 还要把读数与 gesture-active 一起收掉。写在派发点就又是一条 kind 分支。
     */
    readonly onCancel?: (gesture: G, ctx: MidiLaneGestureContext) => void;
}

/** 力度手势收尾：把草稿变成一次 `update_notes`。 */
function commitVelocity(
    ctx: MidiLaneGestureContext,
    gesture: MidiLaneGesture,
    indices: readonly number[],
): void {
    const draft = ctx.draftRef.current;
    if (!draft) {
        ctx.repaint();
        return;
    }
    const keep = new Set<MidiNoteHandle>();
    for (const index of indices) {
        const handle = handleAt(draft, index);
        if (handle) keep.add(handle);
    }
    const ops = buildOpsForNextNotes(gesture.base, draft);
    /*
     * 【显式标注 `velocity`】力度手势发出去的 op 是 `update_notes`，与"拖一下音符"
     * 一模一样 —— 后端从形状反推不出来。不标注的话，撤销列表里二十次力度调整会
     * 全叫「编辑 MIDI 音符」。
     */
    const token = ops.length > 0 ? ctx.beginCommit(ops, keep, { step: "velocity" }) : null;
    ctx.draftRef.current = null;
    ctx.repaint();
    if (token) void ctx.flushCommit(token);
}

/**
 * 力度：整组按**同一个增量**移动。
 *
 * 【为什么不是"把指针高度当目标值"】柱身是一个 3px 宽、0..值 高的矩形，抓取点可以
 * 落在其中任意高度 —— 那个高度不编码任何值。把指针高度当目标值意味着"按住柱子
 * 中部"就等于"把力度改成一半"，于是按下的一瞬间值就跳了；多选时更糟：绝对映射
 * 只有**一个**目标值，于是 100 / 80 / 60 被压成 50 / 50 / 50 —— 那不是批量编辑，
 * 是批量覆盖。相对映射才有"一批增量"这种东西。
 *
 * 【为什么增量从 `startY` 量起】基准是按下点，不是上一帧。逐帧差分会在每一次移动
 * 里丢掉累计量（读数永远只显示最后 1px 的位移），夹取还会产生棘轮：推到 127 再
 * 拖回来时值回不到原处。从按下点量起，`draft` 每帧都是 `base + 总增量` 的函数 ——
 * 拖回起点就精确回到原值。
 *
 * 【为什么读数显示音符的值而不是指针的值】相对拖拽里指针高度不对应任何值。
 * 读数必须回答"我改成了多少、改了多少"：`力度 96 [+12]`。夹取之后"改了多少"
 * 与指针位移会不同 —— 那时读数说真话（显示净位移），而不是重复一遍指针。
 */
function velocityMove(
    gesture: MidiLaneGestureOf<"velocity">,
    ctx: MidiLaneGestureContext,
    _point: MidiContentPoint,
    event: globalThis.PointerEvent,
): void {
    const delta = isModifierActive(ctx.kbFineAdjust, event)
        ? velocityFineDeltaAtY(gesture.startY, gesture.lastY)
        : velocityDeltaAtY(gesture.startY, gesture.lastY, gesture.laneHeight);
    const draft = planVelocity({
        base: gesture.base,
        indices: gesture.indices,
        edit: { kind: "delta", delta },
    });
    ctx.draftRef.current = draft;
    const before = gesture.base[gesture.primaryIndex];
    const after = draft[gesture.primaryIndex];
    ctx.readout.showPointer(event, [
        withDeltaText(
            ctx.tVars("midi_velocity_value", {
                lane: ctx.t("midi_velocity_lane"),
                value: after ? Math.round(after.velocity) : 0,
            }),
            before && after ? formatSignedIntDelta(after.velocity - before.velocity) : null,
        ),
    ]);
    ctx.repaint();
}

/** 力度斜坡：按下点到当前位置画一条线性斜坡。 */
function velocityRampMove(
    gesture: MidiLaneGestureOf<"velocity-ramp">,
    ctx: MidiLaneGestureContext,
    _point: MidiContentPoint,
    event: globalThis.PointerEvent,
): void {
    const view = ctx.readViewport();
    const fromValue = velocityValueAtY(gesture.startY, gesture.laneHeight);
    const toValue = velocityValueAtY(gesture.lastY, gesture.laneHeight);
    ctx.draftRef.current = planVelocityRamp({
        notes: gesture.base,
        indices: gesture.indices,
        fromSec: xToSec(view, gesture.startX),
        toSec: xToSec(view, gesture.lastX),
        fromValue,
        toValue,
    });
    ctx.readout.showPointer(event, [
        ctx.tVars("midi_velocity_ramp_values", {
            label: ctx.t("midi_velocity_ramp"),
            from: fromValue,
            to: toValue,
        }),
    ]);
    ctx.repaint();
}

/** 力度涂抹：扫过的柱子刷成当前高度。 */
function velocityPaintMove(
    gesture: MidiLaneGestureOf<"velocity-paint">,
    ctx: MidiLaneGestureContext,
    _point: MidiContentPoint,
    event: globalThis.PointerEvent,
): void {
    const view = ctx.readViewport();
    const value = velocityValueAtY(gesture.lastY, gesture.laneHeight);
    /*
     * 【为什么这里可以看列而不看点】涂抹的语义是"我按在空白里，横着扫过去"：扫到
     * 哪一列就刷哪一根柱，与指针高度无关。这是**唯一**允许按列命中的地方
     * （见 `velocityBarAtColumnX`）。
     */
    const bar = velocityBarAtColumnX({
        notes: gesture.base,
        v: view,
        xPx: gesture.lastX,
        tolerancePx: 1,
        dpr: readDevicePixelRatio(),
    });
    if (bar) {
        const current = ctx.draftRef.current ?? gesture.base;
        const next = current.map((note, index) =>
            bar.indices.includes(index) ? { ...note, velocity: value } : note,
        );
        ctx.draftRef.current = next;
        // 触摸到的柱都记进 indices：收尾时选区保持在"被刷过的那几枚"上。
        const touched = new Set([...gesture.indices, ...bar.indices]);
        gesture.indices = [...touched];
    }
    ctx.readout.showPointer(event, [
        ctx.tVars("midi_velocity_value", { lane: ctx.t("midi_velocity_lane"), value }),
    ]);
    ctx.repaint();
}

/**
 * 每种行栈手势的移动 / 收尾。
 *
 * 【为什么力度与控制器在**同一张**表里】它们共享"一次手势 = 一次提交"与同一个
 * 守卫；分成两张表就等于承认"行栈里可以同时有两种手势"，而那不是真的。
 */
export const MIDI_LANE_GESTURE_TABLE = {
    velocity: {
        onMove: (gesture, ctx, point, event) => velocityMove(gesture, ctx, point, event),
        onRelease: (gesture, ctx) => commitVelocity(ctx, gesture, gesture.indices),
    },
    "velocity-ramp": {
        onMove: (gesture, ctx, point, event) => velocityRampMove(gesture, ctx, point, event),
        onRelease: (gesture, ctx) => commitVelocity(ctx, gesture, gesture.indices),
    },
    "velocity-paint": {
        onMove: (gesture, ctx, point, event) => velocityPaintMove(gesture, ctx, point, event),
        onRelease: (gesture, ctx) => commitVelocity(ctx, gesture, gesture.indices),
    },
    "expression-empty": {
        onMove: (gesture, ctx, point, event) => expressionEmptyMove(gesture, ctx, point, event),
        onRelease: (gesture, ctx) => expressionEmptyRelease(gesture, ctx),
        onCancel: (gesture, ctx) => {
            ctx.writeExpressionDraft(gesture.laneId, null);
            ctx.requestFrame();
        },
    },
    "expression-stroke": {
        onMove: (gesture, ctx, point, event) => expressionStrokeMove(gesture, ctx, point, event),
        onRelease: (gesture, ctx) => releaseExpression(gesture, ctx, "commit"),
        onCancel: (gesture, ctx) => releaseExpression(gesture, ctx, "cancel"),
    },
    "expression-point": {
        onMove: (gesture, ctx, point, event) => expressionPointMove(gesture, ctx, point, event),
        onRelease: (gesture, ctx) => releaseExpression(gesture, ctx, "commit"),
        onCancel: (gesture, ctx) => releaseExpression(gesture, ctx, "cancel"),
    },
    "expression-erase": {
        onMove: (gesture, ctx, point, event) => expressionEraseMove(gesture, ctx, point, event),
        onRelease: (gesture, ctx) => releaseExpression(gesture, ctx, "commit"),
        onCancel: (gesture, ctx) => releaseExpression(gesture, ctx, "cancel"),
    },
} satisfies {
    readonly [K in MidiLaneGesture["kind"]]: MidiLaneGestureHandler<MidiLaneGestureOf<K>>;
};

/** 取消一条行栈手势（Esc / 失焦）：草稿丢弃，一个字节都不写。 */
export function cancelMidiLaneGesture(gesture: MidiLaneGesture, ctx: MidiLaneGestureContext): void {
    const handler = MIDI_LANE_GESTURE_TABLE[gesture.kind] as MidiLaneGestureHandler;
    if (handler.onCancel) {
        handler.onCancel(gesture, ctx);
        return;
    }
    // 力度手势：草稿就是音符表，丢掉即可（与卷帘的取消同一条）。
    ctx.draftRef.current = null;
    ctx.repaint();
}
