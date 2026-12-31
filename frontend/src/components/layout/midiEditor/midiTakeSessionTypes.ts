/**
 * take 会话层的**公开形状**：阶段、草稿创建参数、提交令牌、hook 入参与返回。
 *
 * # 为什么单独一份
 *
 * 这些类型有二十多个消费者（工具条状态片、菜单、命令实现、面板模型…），而实现只有
 * 一个（`useMidiTakeSession`）。放在一起时，任何只想引用"这次提交的令牌长什么样"的
 * 模块都会 import 到那份一千行的 hook —— 循环依赖与"读不完"都从这里长出来。
 */
import type React from "react";

import type {
    MidiEditOp,
    MidiEditStep,
    MidiExpressionEvent,
    MidiNote,
    MidiPreviewSettings,
    MidiTakeSnapshot,
} from "../../../features/midiEditor/types";
import type { AppDispatch } from "../../../app/store";
import type { MessageKey } from "../../../i18n/messages";
import type { MidiEditorSessionViewport } from "./midiEditorSessionCache";
import type { MidiPendingEdit } from "./midiEditorTransaction";
import type { MidiNoteHandle } from "./midiNoteIdentity";

/** 会话阶段（只影响工具条状态片，不遮挡画布）。 */
export type MidiSessionPhase = "idle" | "opening" | "ready" | "refreshing";

/** 空编辑器物化时要用到的创建参数（见 `readDraftCreation`）。 */
export interface MidiDraftCreation {
    readonly trackId: string | null;
    readonly startSec: number;
    readonly lengthSec: number;
    readonly name: string;
}

/**
 * 刚建出来的那一条 take。
 *
 * `payload` = 这条命令带回来的**作用域**时间线载荷（只描述新片段）；
 * `null` = 宿主模式没有载荷（插件只回 id 与快照）。
 */
export interface MidiCreatedTake {
    readonly clipId: string;
    readonly takeId: string;
    readonly snapshot: MidiTakeSnapshot;
    readonly payload: unknown;
}

/**
 * 一次提交的可选项。
 *
 * 【为什么 `step` 在这里而不是单独一个参数】提交点有二十多处，每加一个位置参数
 * 都要改全部调用方；而"这一步是什么"只与"改完之后事件表长什么样"一起出现在
 * 少数几个地方（手势与命令层）。
 */
export interface MidiCommitOptions {
    /** 这笔编辑之后的控制器事件表（前端形状）。 */
    readonly afterExpression?: readonly MidiExpressionEvent[];
    /** 这一步的种类；缺省按 op 形状推导（见 `deriveStep`）。 */
    readonly step?: MidiEditStep;
    /**
     * 交接层已经立好（pending / hold 同步可见）时调用一次。
     *
     * 【为什么是回调而不是返回值】`beginCommit` 必须在**同一个 tick** 里先写
     * pending，再允许调用方清 draft。返回值要等函数返回，中间已经隔了一次
     * 重绘；回调把“staged”变成可观察事件，顺序不再靠注释。
     */
    readonly onStaged?: () => void;
}

/** 一次提交的令牌（序号 + 基准快照 + 这笔编辑）。 */
export interface MidiCommitToken {
    readonly snapshot: MidiTakeSnapshot;
    readonly edit: MidiPendingEdit;
    readonly writeSeq: number;
}

export interface MidiTakeSessionArgs {
    readonly clipId: string | null;
    readonly takeId: string;
    readonly isMidiTarget: boolean;
    /** 绑定的稳定键（`clipId` + `takeId`），缓存与"打开一次"都以它为准。 */
    readonly bindingKey: string;
    readonly dispatch: AppDispatch;
    readonly t: (key: MessageKey) => string;
    // ── 内容层（唯一写入者是它自己，这里只借它的镜像与写入口）──
    readonly notesRef: React.RefObject<MidiNote[]>;
    readonly pendingRef: React.RefObject<MidiPendingEdit | null>;
    readonly commitConfirmed: (next: MidiNote[], replacePending: MidiPendingEdit | null) => void;
    readonly setPendingEdit: (edit: MidiPendingEdit | null) => void;
    readonly clearTransient: () => void;
    /**
     * 交接层（见 `useMidiEditorContent`）：物化期间画布必须继续显示的内容。
     *
     * 【为什么会话层要能写它】"第一次写入"这件事只发生在 `commitOps` 里，
     * 而 `commitOps` 住在会话层。让调用方各自立交接层，就等于 20 条写入路径
     * 各记一次 —— 漏一条就是"画完第一枚音符它消失了"。
     */
    readonly setHold: (next: readonly MidiNote[] | null) => void;
    /** 控制器事件的交接层（与音符的 hold 同寿，见 MidiEditorContent）。 */
    readonly setHoldExpression: (next: readonly MidiExpressionEvent[] | null) => void;
    /** 当前应当显示的事件表（一笔编辑的"改之前"）。 */
    readonly readDisplayExpression: () => readonly MidiExpressionEvent[];
    /** 读交接层（绑定切换时据此决定要不要清 confirmed）。 */
    readonly readHold: () => readonly MidiNote[] | null;
    /** 当前目标是不是草稿（空编辑器）。读取器，因为目标在本层之后才解析出来。 */
    readonly isDraftTarget: () => boolean;
    // ── 选区层（快照到达时要按 handle 保住选区）──
    readonly selectionRef: React.RefObject<ReadonlySet<MidiNoteHandle>>;
    readonly selectionIntentionalRef: React.RefObject<boolean>;
    readonly applySelection: (next: ReadonlySet<MidiNoteHandle>, intentional: boolean) => void;
    /** 首次打开且没有任何缓存视口时，把音高中置到这一枚。 */
    readonly centerOnPitch: (pitch: number) => void;
    /**
     * 草稿物化的创建参数（空编辑器才有；返回 `null` = 这一刻不是草稿）。
     *
     * 【为什么是一个读取器而不是值】会话层建立在 `itemTarget` 之前（它要先提供
     * 快照，而目标要读快照的角色）。读取器在**调用那一刻**才取值，于是"这一笔
     * 该建在哪条轨、多长、叫什么"永远是最新的。
     */
    readonly readDraftCreation: () => MidiDraftCreation | null;
    /**
     * 把编辑器绑定到刚建出来的那条 take。
     *
     * 【为什么必须带 takeId】绑定键是 `clipId|takeId`，而新片段一定有 active take
     * （后端建完就补一条）。绑成 `clipId|` 会让会话缓存键与真实绑定键错开，
     * 于是"物化不中置音高"永远命中不了 —— 用户画完第一枚音符，视图跳一下。
     */
    readonly bindCreated: (next: { readonly clipId: string; readonly takeId: string }) => void;
    /**
     * 当前视口（种给新绑定）。
     *
     * 物化是**同一条 take 的诞生**，不是"打开另一个片段"：滚动与缩放一格都不该动。
     */
    readonly captureViewport: () => MidiEditorSessionViewport | null;
}

export interface MidiTakeSession {
    readonly snapshot: MidiTakeSnapshot | null;
    readonly snapshotRef: React.RefObject<MidiTakeSnapshot | null>;
    readonly phase: MidiSessionPhase;
    /**
     * 首次载入中（骨架屏）。
     *
     * 【为什么与 `phase` 分开】"正在打开"是过程，"还没有内容"是结论 —— 卷帘的
     * 交互门槛问的是后者：空编辑器（没有绑定）不是载入中，它**可以**直接编辑。
     */
    readonly loading: boolean;
    /** 试听设置的**乐观草稿**（草稿优先，见 `preview`）。 */
    readonly previewDraft: MidiPreviewSettings | null;
    readonly setPreviewDraft: React.Dispatch<React.SetStateAction<MidiPreviewSettings | null>>;
    readonly busy: boolean;
    /** 写一条错误（**已本地化**的文案 + 可选原文）。 */
    showError(text: string, detail?: string): void;
    /** 分类一次后端失败并上屏。 */
    reportFailure(cause: unknown): void;
    /** 一条 2.4s 的提示（冲突重同步 / 片段外提示）。 */
    showNotice(text: string): void;
    /** 应用一份快照（打开 / 静默刷新 / 写回包共用）。 */
    applySnapshot(
        next: MidiTakeSnapshot,
        options?: {
            keepSelection?: boolean;
            keepKeys?: ReadonlySet<MidiNoteHandle> | null;
            keepPending?: boolean;
        },
    ): void;
    /** 重读快照（open / silent refresh 共用）。 */
    refreshTake(options?: { silent?: boolean; centerOnFirstOpen?: boolean }): Promise<void>;
    /** 建立一笔 pending（**同步**，不 await）。 */
    beginCommit(
        ops: MidiEditOp[],
        keepKeys?: ReadonlySet<MidiNoteHandle> | null,
        options?: MidiCommitOptions,
    ): MidiCommitToken | null;
    /** 发出 IPC 并按序号采纳回包。 */
    flushCommit(token: MidiCommitToken, attempt?: number): Promise<boolean>;
    /**
     * 一次手势的提交：`beginCommit` + `flushCommit`。
     *
     * `options.afterExpression` 是**这笔编辑之后**的控制器事件表（前端形状）。
     * 控制器手势与控制器命令都传它：松手到回包之间画布必须画新的那一份，
     * 否则 CC 点会先消失、过一会儿再出现。
     */
    commitOps(
        ops: MidiEditOp[],
        keepKeys?: ReadonlySet<MidiNoteHandle> | null,
        options?: MidiCommitOptions,
    ): Promise<boolean>;
    /** 节流后的时间轴刷新。 */
    refreshTimeline(): void;
    /**
     * 作废所有在途写（撤销 / 换绑定 / 宿主改了内容）。
     *
     * 【为什么必须由会话层提供】序号是私有的；让调用方去碰 `writeSeqRef` 就等于
     * 让"谁能改 confirmed"重新变成一个开放问题。
     */
    invalidateWrites(): void;
}
