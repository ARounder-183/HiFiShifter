/**
 * 上下文菜单：**两套落点，一条打开路径**。
 *
 * # 为什么音符菜单与 lane 菜单分开存
 *
 * 两个菜单的"落点"不是同一种东西：音符菜单记时间 + 音高，lane 菜单记"哪根柱 /
 * 哪个点 / 哪个时间与值"。合成一个字段会让每条命令都要先判断"现在是哪种菜单"。
 *
 * # 为什么还要一份 ref 镜像
 *
 * `runCommand` 由菜单项触发，那时 React state 可能还没提交到闭包里 —— 命令必须
 * 读到"打开菜单那一刻"的事实（`menuPointerRef` / `laneMenuRef`）。
 *
 * # 为什么打开菜单要先收敛选区
 *
 * 右键一枚**不在选区里**的音符时，用户的意图是"对这一个动手"。若不先收敛，菜单里
 * 的「删除」会删掉上一次选中的那一批 —— 这是上下文菜单最典型的一类事故。
 */

import React from "react";

import type { MidiNote } from "../../../features/midiEditor/types";
import {
    projectToSourceInClip,
    type ClipConsumption,
} from "../../../features/timeline/clipConsumption";
import type { MessageKey } from "../../../i18n/messages";
import type { GridSize } from "../../../features/session/sessionTypes";
import type { MidiNoteHandle } from "./midiNoteIdentity";
import { handleAt } from "./midiNoteIdentity";
import { hitNote } from "./midiHitTest";
import type { MidiViewport } from "./midiViewport";
import {
    buildMidiMenu,
    midiSubmenuEntries,
    type MidiEditCommand,
    type MidiLaneMenuSurface,
    type MidiMenuCaps,
    type MidiMenuShortcuts,
} from "./midiMenuModel";
import type { AppMenuItemSpec } from "../../../ui/Menu";
import type { MidiCommandState } from "./midiCommandSpecs";
import type { MidiPitchSourceOptions } from "../../../features/midiEditor/pitchSource";

/** 音符菜单的落点（客户端坐标 + 内容坐标 + 命中面）。 */
export interface MidiNoteMenuState {
    readonly x: number;
    readonly y: number;
    readonly surface: "note" | "empty";
    readonly sec: number;
    readonly pitch: number;
    /** 命中音符的通道（0..15）；空白菜单为 null。 */
    readonly pointerNoteChannel: number | null;
}

/** 控制器行菜单的落点。 */
export interface MidiLaneMenuState {
    readonly x: number;
    readonly y: number;
    /** 哪一行（行栈里可能同时有 CC11 与弯音）。 */
    readonly laneId: string;
    readonly surface: MidiLaneMenuSurface;
    readonly barIndices: readonly number[];
    readonly pointIndex: number;
    readonly timeSec: number;
    readonly value: number;
    readonly muted: boolean;
    /** 命中的那一行是不是弯音（值域 ±8191，不是 0..127）。 */
    readonly bend: boolean;
}

/** lane 菜单的**同步镜像**（不含客户端坐标）。 */
export type MidiLaneMenuContext = Omit<MidiLaneMenuState, "x" | "y">;

export interface MidiEditorMenuApi {
    readonly menu: MidiNoteMenuState | null;
    readonly setMenu: React.Dispatch<React.SetStateAction<MidiNoteMenuState | null>>;
    readonly menuEntries: AppMenuItemSpec[];
    /**
     * 音高来源按钮的右键菜单条目（同一个盒子，见 `midiSubmenuEntries`）。
     *
     * 【为什么在这里生成】只有这里同时握着命令状态与派发入口；工具条自己拼一份，
     * 就会在注册表下一次改动时悄悄落后。
     */
    readonly pitchSourceMenuEntries: AppMenuItemSpec[];
    /** 打开菜单那一刻的指针内容坐标（命令读它）。 */
    readonly menuPointerRef: React.RefObject<{ sec: number; pitch: number }>;
    readonly laneMenu: MidiLaneMenuState | null;
    readonly setLaneMenu: React.Dispatch<React.SetStateAction<MidiLaneMenuState | null>>;
    readonly laneMenuEntries: AppMenuItemSpec[];
    readonly laneMenuRef: React.RefObject<MidiLaneMenuContext | null>;
    readonly closeLaneMenu: () => void;
    /**
     * 琴键列右键菜单的条目（第九个表面）。
     *
     * 【为什么是"按音高现造"而不是一份 state】琴键菜单的落点只有**一个数**（哪根键），
     * 而它属于琴键组件自己的 UI 状态（与 `menu` / `laneMenu` 的"打开时刻"是同一类
     * 东西）。把音高作为参数传进来，模型不必为它多存一个 state；而成员、顺序、
     * 文案、可用性仍然全部来自注册表 —— 与其余八个表面**同一条路径**。
     *
     * 【为什么还要传 close】菜单项生成时自带 `onSelect`，选中即派发；"派发之后收起
     * 菜单"是打开者的事（它才是持有开关的那一层）。`close` 由琴键组件给。
     */
    readonly midiKeysMenu: (pitch: number, close: () => void) => AppMenuItemSpec[];
    /**
     * 菜单输入里**与渲染无关**的那一半：命令的情境状态。
     *
     * 【为什么要暴露它】命令带（`Ctrl+K`）要的禁用判据与右键菜单**逐字相同**
     * （I303）。它是 `MidiMenuInput` 去掉指针/表面之后的同一份对象 ——
     * 让命令带自己再拼一份，就是第二套判据。
     */
    readonly commandState: MidiCommandState;
    /** 打开音符菜单（右键点 / 触摸长按共用）。 */
    openMenuAt(clientX: number, clientY: number, point: { sec: number; pitch: number }): void;
}

export interface MidiEditorMenuArgs {
    /**
     * 当前绑定的键（`clipId|takeId`）。
     *
     * 【为什么菜单要知道它】菜单是**指针锚定**的弹出表面，它上面每一条命令都指
     * 向"打开那一刻的那个片段"。绑定一换（切片段 / 新建 take），旧菜单里的
     * "删除 / 量化 / 收口"就会作用到另一份内容上 —— 用户看到的却是它仍停在
     * 原处。绑定变化即关闭，比让菜单自己重算情境诚实。
     */
    readonly bindingKey: string;
    /** 当前可编辑的音符表（`pending.after ?? confirmed`）。 */
    readonly baseNotes: () => readonly MidiNote[];
    readonly readViewport: () => MidiViewport;
    readonly scrollerRef: React.RefObject<HTMLDivElement | null>;
    readonly selectionRef: React.RefObject<ReadonlySet<MidiNoteHandle>>;
    readonly selectAgainst: (
        table: readonly MidiNote[],
        indices: readonly number[],
        intentional: boolean,
    ) => void;
    // ── 菜单内容的输入（全是纯数据）──
    readonly selectedNotes: readonly MidiNote[];
    /** 这条 take 怎么被片段消费（唯一换算器；草稿是草稿自己的窗口）。 */
    readonly consumption: ClipConsumption;
    readonly playheadSecRef: React.RefObject<number>;
    readonly canWrite: boolean;
    readonly caps: MidiMenuCaps;
    readonly showGhosts: boolean;
    readonly showMidiLayer: boolean;
    /** 这条 take 是不是音高来源（I20）。 */
    readonly pitchSource: boolean;
    /** 片段自己的循环开关（I307：编辑器不持有第二份状态，恒可用）。 */
    readonly loopEnabled: boolean;
    /** 来源规则；`null` = 不是来源。 */
    readonly pitchSourceOptions: MidiPitchSourceOptions | null;
    /** 选区出现的通道。 */
    readonly selectionChannels: readonly number[];
    /** 可见通道掩码：被隐藏的音符右键也点不到（它根本不在屏幕上）。 */
    readonly visibleChannels: number;
    readonly clipboardCount: number;
    readonly noteCount: number;
    readonly shortcuts: MidiMenuShortcuts;
    readonly midiSnapEnabled: boolean;
    readonly midiGrid: GridSize;
    /** 某一行是否只读（力度只看能否写音符；控制器还要看往返能力位）。 */
    readonly laneReadonlyFor: (laneId: string) => boolean;
    /**
     * 命令入口（稳定身份）。
     *
     * 【为什么由外部注入】菜单在命令层之前建立（它要提供 `menuPointerRef` /
     * `laneMenuRef`），而菜单项一生成就自带 `onSelect`。模型用一个 ref 间接层
     * 把两者接起来 —— 菜单因此不必知道"命令层是谁"。
     */
    readonly runCommand: (command: MidiEditCommand, payload?: string | number) => void;
    readonly t: (key: MessageKey) => string;
    /** 带插值的翻译（标题行"已选 {n} 枚音符"）。 */
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
}

export function useMidiEditorMenu(args: MidiEditorMenuArgs): MidiEditorMenuApi {
    const {
        baseNotes,
        bindingKey,
        canWrite,
        caps,
        clipboardCount,
        consumption,
        laneReadonlyFor,
        loopEnabled,
        midiGrid,
        midiSnapEnabled,
        noteCount,
        playheadSecRef,
        pitchSource,
        pitchSourceOptions,
        readViewport,
        scrollerRef,
        selectionChannels,
        selectAgainst,
        runCommand,
        selectedNotes,
        selectionRef,
        shortcuts,
        showGhosts,
        showMidiLayer,
        t,
        tVars,
        visibleChannels,
    } = args;

    const [menu, setMenu] = React.useState<MidiNoteMenuState | null>(null);
    const [laneMenu, setLaneMenu] = React.useState<MidiLaneMenuState | null>(null);
    const menuPointerRef = React.useRef<{ sec: number; pitch: number }>({ sec: 0, pitch: 60 });
    const laneMenuRef = React.useRef<MidiLaneMenuContext | null>(null);

    /*
     * 换绑定 = 菜单里的每一条命令都失效：它们指向"打开那一刻那个片段"的音符表。
     * 让菜单留在原处，用户下一次点击就会把命令作用到另一份内容上（最坏的是
     * "删除"删掉了另一个片段的音符）。
     */
    React.useEffect(() => {
        setMenu(null);
        laneMenuRef.current = null;
        setLaneMenu(null);
    }, [bindingKey]);

    /** 打开上下文菜单（右键点 / 触摸长按共用）。 */
    const openMenuAt = React.useCallback(
        (clientX: number, clientY: number, point: { sec: number; pitch: number }) => {
            const base = baseNotes();
            const view = readViewport();
            const rect = scrollerRef.current?.getBoundingClientRect();
            if (!rect) return;
            const x = clientX - rect.left;
            const y = clientY - rect.top;
            const hit = hitNote({
                notes: base,
                v: view,
                xPx: x,
                yPx: y,
                edgeBandPx: 5,
                channelMask: visibleChannels,
            });
            if (hit) {
                const hitHandle = handleAt(base, hit.index);
                if (hitHandle && !selectionRef.current.has(hitHandle)) {
                    selectAgainst(base, [hit.index], false);
                }
            }
            menuPointerRef.current = { sec: point.sec, pitch: point.pitch };
            setMenu({
                x: clientX,
                y: clientY,
                surface: hit ? "note" : "empty",
                sec: point.sec,
                pitch: point.pitch,
                pointerNoteChannel: hit ? (base[hit.index]?.channel ?? null) : null,
            });
        },
        [baseNotes, readViewport, scrollerRef, selectAgainst, selectionRef, visibleChannels],
    );

    const menuInput = React.useMemo(() => {
        /**
         * 一组值里**共同**的那一个；混合或为空时是 null。
         *
         * 【为什么需要它】勾选态要回答"这一批都在通道 3 吗"。旧实现只有 `single`，
         * 于是多选同一通道时通道菜单一个勾都没有（F-21）。
         */
        const commonValue = <T>(values: readonly T[]): T | null => {
            const first = values[0];
            if (first === undefined) return null;
            return values.every((value) => value === first) ? first : null;
        };
        const mixed = {
            pitch: new Set(selectedNotes.map((note) => Math.round(note.note))).size > 1,
            channel: new Set(selectedNotes.map((note) => Math.round(note.channel))).size > 1,
            velocity: new Set(selectedNotes.map((note) => Math.round(note.velocity))).size > 1,
            muted: new Set(selectedNotes.map((note) => note.muted)).size > 1,
        };
        const common =
            selectedNotes.length === 0
                ? null
                : {
                      channel: commonValue(selectedNotes.map((note) => Math.round(note.channel))),
                      muted: commonValue(selectedNotes.map((note) => note.muted)),
                  };
        const single =
            selectedNotes.length === 1
                ? {
                      pitch: selectedNotes[0]!.note,
                      startSec: selectedNotes[0]!.startSec,
                      lengthSec: selectedNotes[0]!.endSec - selectedNotes[0]!.startSec,
                      velocity: selectedNotes[0]!.velocity,
                      channel: selectedNotes[0]!.channel,
                      muted: selectedNotes[0]!.muted,
                  }
                : null;
        return {
            selectionCount: selectedNotes.length,
            selectionMixed: mixed,
            single,
            common,
            // 【为什么现读 ref】菜单只在打开时渲染一次；播放头由传输层高频更新，
            // 订阅它等于给整块面板加一条 33Hz 重渲染通路（见 playheadSecRef）。
            /*
             * 播放头在不在**播放窗口**里 —— 判据只有一处（`projectToSourceInClip`）。
             * 旧实现写的是 `clip != null && projectToSource(...) != null`，而后者
             * 只在零跨度时为 null：于是"在播放头处分割"只要绑定了片段就永远可点，
             * 点下去在片段之外静默不动。
             */
            playheadInClip: projectToSourceInClip(consumption, playheadSecRef.current) != null,
            canWrite,
            caps,
            view: { ghostNotes: showGhosts, showMidiLayer },
            pitchSource,
            pitchSourceOptions,
            loopEnabled,
            selectionChannels,
            clipboardCount,
            noteCount,
            shortcuts,
            midiSnapEnabled,
            midiGrid,
            // 卷帘表面没有"命中的控制器值"；控制器行菜单自己覆盖这两项。
            laneValue: null,
            laneBend: false,
            /*
             * 卷帘 / 控制器行都没有"命中的琴键音高"：琴键菜单自己覆盖这一项
             * （见 `keysMenuEntries`）。`null` 让三条琴键命令在别的表面上**整项消失**。
             */
            pointerPitch: null,
            // 音符菜单在构建条目时按打开那一刻的命中音符覆盖这一项；其余表面恒 null。
            pointerNoteChannel: null,
            t,
            tVars,
        };
    }, [
        canWrite,
        caps,
        consumption,
        clipboardCount,
        loopEnabled,
        midiGrid,
        midiSnapEnabled,
        noteCount,
        playheadSecRef,
        pitchSource,
        pitchSourceOptions,
        selectedNotes,
        selectionChannels,
        shortcuts,
        showGhosts,
        showMidiLayer,
        t,
        tVars,
    ]);

    /** 控制器行菜单的关闭（菜单项选中后也要走它）。 */
    const closeLaneMenu = React.useCallback(() => {
        laneMenuRef.current = null;
        setLaneMenu(null);
    }, []);

    /*
     * 条目在**打开那一刻**生成：每项自带 `onSelect`，选中即派发命令并收起菜单。
     * 于是渲染端不再需要"条目 + 回调"两份 props，也不可能出现"渲染端忘了接回调"。
     */
    const menuEntries: AppMenuItemSpec[] = React.useMemo(() => {
        if (!menu) return [];
        return buildMidiMenu({
            ...menuInput,
            surface: menu.surface,
            pointerNoteChannel: menu.surface === "note" ? menu.pointerNoteChannel : null,
            pointer: { sec: menu.sec, pitch: menu.pitch },
            onCommand: (command, payload) => {
                runCommand(command, payload);
                setMenu(null);
            },
        });
    }, [menu, menuInput, runCommand]);

    /**
     * 控制器行右键菜单的条目：**同一棵树**（I16），不是第二棵手写树。
     *
     * 【为什么 `canWrite` 要在这里折一次】行栈里"这一行只读"（往返能力受限）与
     * "整条 take 只读"是两件事，但菜单只需要一个答案：能不能写。折进 `canWrite`
     * 之后，写入类命令按 I8 **整项消失**，而不是灰着。
     */
    const laneMenuEntries: AppMenuItemSpec[] = React.useMemo(() => {
        if (!laneMenu) return [];
        const laneWritable = canWrite && !laneReadonlyFor(laneMenu.laneId);
        const isBar = laneMenu.surface === "laneVelocityBar";
        const isPoint = laneMenu.surface === "laneExprPoint";
        return buildMidiMenu({
            ...menuInput,
            surface: laneMenu.surface,
            canWrite: laneWritable,
            caps: { ...caps, canWrite: laneWritable },
            pointer: { sec: laneMenu.timeSec, pitch: 60 },
            // 命中的值只对"点 / 柱"两类落点有意义；空白落点没有命中值。
            laneValue: isBar || isPoint ? laneMenu.value : null,
            laneBend: isPoint && laneMenu.bend,
            onCommand: (command, payload) => {
                runCommand(command, payload);
                closeLaneMenu();
            },
        });
    }, [canWrite, caps, closeLaneMenu, laneMenu, laneReadonlyFor, menuInput, runCommand]);

    /*
     * 音高来源按钮的右键菜单 = 同一个盒子（`midiSubmenuEntries`），不是第二份清单。
     *
     * 【为什么在这里生成】只有这里同时握着"命令状态"与"派发入口"；工具条若自己
     * 拼一份，就会在注册表下一次改动时悄悄落后（比如新加的"烘焙"永远不会出现）。
     */
    const pitchSourceMenuEntries: AppMenuItemSpec[] = React.useMemo(
        () =>
            midiSubmenuEntries("pitchSource", "toolbarOverflow", {
                ...menuInput,
                onCommand: (command, payload) => runCommand(command, payload),
            }),
        [menuInput, runCommand],
    );

    /**
     * 琴键列右键菜单的条目：**同一棵树**的第九个表面。
     *
     * 【为什么 `pointer` 给 `{sec: 0, pitch}`】琴键列没有时间轴 —— 它的落点只有音高。
     * 树里需要 `pointer` 只是因为 `MidiMenuInput` 是九个表面共用的一份输入；三条
     * 琴键命令一条都不读 `sec`（它们只读 `pointerPitch` 与载荷）。
     */
    const midiKeysMenu = React.useCallback(
        (pitch: number, close: () => void): AppMenuItemSpec[] => {
            // 琴键命令读 `menuPointerRef`：它必须与菜单同一刻指向被右键的那根键。
            menuPointerRef.current = { sec: 0, pitch };
            return buildMidiMenu({
                ...menuInput,
                surface: "keys",
                pointer: { sec: 0, pitch },
                pointerPitch: pitch,
                onCommand: (command, payload) => {
                    runCommand(command, payload);
                    close();
                },
            });
        },
        [menuInput, menuPointerRef, runCommand],
    );

    return {
        commandState: menuInput,
        menu,
        setMenu,
        menuEntries,
        pitchSourceMenuEntries,
        menuPointerRef,
        laneMenu,
        setLaneMenu,
        laneMenuEntries,
        laneMenuRef,
        closeLaneMenu,
        midiKeysMenu,
        openMenuAt,
    };
}
