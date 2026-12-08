/**
 * MIDI 音符编辑器的**能力位**：谁能写、哪一行只读、菜单该显示什么。
 *
 * # 为什么这一份单独成文件
 *
 * "这个动作现在能不能做"是本面板里被问得最多的问题：工具条、菜单、快捷键、手势入口、
 * 行栈锁图标、对话框提交按钮全都在问它。此前这些判据散在两千行的模型里，任何一处
 * 事实变化都要在四个地方对齐。现在判据只在这一个文件里定义，别处只读答案。
 *
 * # 五个钩子，各答一个问题
 *
 * | 钩子 | 回答 |
 * |---|---|
 * | `useMidiEditorModifiers` | 八个滚轮语义与十一个手势修饰键分别绑到了什么 |
 * | `useMidiEditorHostAccess` | 宿主允不允许写这一条 take |
 * | `useMidiEditorItemTarget` | 编辑器现在作用于**哪一段**（片段边界、草稿长度） |
 * | `useMidiEditorLaneAccess` | 行栈里某一行能不能写、新点写进哪个通道 |
 * | `useMidiEditorCaps` | 菜单里哪些项该出现 |
 *
 * # 顺序不是随意的
 *
 * `HostAccess` → `ItemTarget` → `LaneAccess` / `Caps`：片段边界的判据之一是
 * "能不能写"，而行栈与菜单的判据之一是"作用于哪一段"。反过来就会形成
 * "命令层引用尚未声明的变量"。
 *
 * # 一条硬约束
 *
 * 这里的钩子**只读**：没有一个函数会写内容、写设置或发 IPC。判据是事实，不是动作。
 */

import React from "react";

import { useAppSelector } from "../../../app/hooks";
import type { ClipInfo } from "../../../features/session/sessionTypes";
import { isModifierActive, selectKeybinding } from "../../../features/keybindings/keybindingsSlice";
import { resolveClipContentKind } from "../../../utils/clipContentKind";
import {
    canReadHostMidi,
    canWriteHostMidi,
    isPluginMode,
} from "../../../services/hostCapabilities";
import type { MidiMenuCaps } from "./midiMenuModel";
import type { MidiLaneSpec } from "../../../features/midiEditor/lanes";
import type { MidiWheelBindings } from "./midiWheelMatrix";
import type { MidiDraftCreation } from "./useMidiTakeSession";
import { midiNewClipDefaultLengthSec, resolveMidiTakeTarget } from "./midiItemTarget";
import { MIDI_ITEM_LENGTH } from "../../../features/midiEditor/settings";
import type { MidiTakeSnapshot } from "../../../features/midiEditor/types";
import type { MidiEditorSettings } from "../../../features/midiEditor/settings";
import type { MidiTakeTarget } from "./midiItemTarget";
import type { MessageKey } from "../../../i18n/messages";

/** `useMidiEditorHostAccess` 的输入。 */
export interface MidiEditorHostAccessArgs {
    readonly clip: ClipInfo | null;
    readonly takeId: string;
}

/** `useMidiEditorItemTarget` 的输入（见 `midiItemTarget.resolveMidiTakeTarget`）。 */
export interface MidiEditorItemTargetArgs {
    readonly clip: ClipInfo | null;
    readonly isMidiClip: boolean;
    readonly takeId: string;
    readonly snapshot: MidiTakeSnapshot | null;
    readonly takeReadonly: boolean;
    readonly hostWritable: boolean;
    readonly selectedTrackId: string | null;
    readonly tracks: readonly { readonly id: string }[];
    readonly bpm: number;
    readonly beatsPerBar: number;
    readonly clips: readonly ClipInfo[];
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
    /** 空编辑器的原点是"进入草稿态那一刻"的播放头（见模型里的 `draftStartSecRef`）。 */
    readonly readDraftStartSec: () => number;
    /** "现在是不是草稿态"的同步镜像（会话层的 `isDraftTarget` 读它）。 */
    readonly draftTargetRef: { current: boolean };
    /** 草稿物化的创建参数（会话层的 `materialize` 现读）。 */
    readonly draftCreationRef: { current: MidiDraftCreation | null };
}

/** `useMidiEditorLaneAccess` 的输入：一行一判据。 */
export interface MidiEditorLaneAccessArgs {
    readonly midiSettings: MidiEditorSettings;
    readonly itemTarget: MidiTakeTarget;
    readonly snapshot: MidiTakeSnapshot | null;
    readonly t: (key: MessageKey) => string;
}

/** `useMidiEditorCaps` 的输入：菜单能力位的三个事实。 */
export interface MidiEditorCapsArgs {
    readonly canWrite: boolean;
    readonly itemTarget: MidiTakeTarget;
    readonly snapshot: MidiTakeSnapshot | null;
}
/** 八个滚轮语义 + 十一个手势修饰键：只在这里读，六个表面共用同一份。 */
function useMidiEditorModifiers() {
    /*
     * 滚轮语义的八个修饰键绑定（与时间轴/参数编辑器同一套 ActionId）。
     * 只有这一处读取，六个表面共用同一份 —— 写死 Ctrl/Alt/Shift 会让
     * “用户改了键位但只有时间轴生效”这种缺陷无法被察觉。
     */
    const kbWheelHorizontalZoom = useAppSelector((s) =>
        selectKeybinding(s, "modifier.horizontalZoom"),
    );
    const kbWheelVerticalZoom = useAppSelector((s) =>
        selectKeybinding(s, "modifier.pianoRollVerticalZoom"),
    );
    const kbWheelScrollHorizontal = useAppSelector((s) =>
        selectKeybinding(s, "modifier.scrollHorizontal"),
    );
    const kbWheelScrollVertical = useAppSelector((s) =>
        selectKeybinding(s, "modifier.scrollVertical"),
    );
    const kbKeysVerticalScroll = useAppSelector((s) =>
        selectKeybinding(s, "modifier.pianoKeysVerticalScroll"),
    );
    const kbKeysVerticalZoom = useAppSelector((s) =>
        selectKeybinding(s, "modifier.pianoKeysVerticalZoom"),
    );
    const kbKeysHorizontalZoom = useAppSelector((s) =>
        selectKeybinding(s, "modifier.pianoKeysHorizontalZoom"),
    );
    const kbScrollbarZoom = useAppSelector((s) => selectKeybinding(s, "modifier.scrollbarZoom"));
    const wheelBindings = React.useMemo<MidiWheelBindings>(
        () => ({
            horizontalZoom: kbWheelHorizontalZoom,
            verticalZoom: kbWheelVerticalZoom,
            scrollHorizontal: kbWheelScrollHorizontal,
            scrollVertical: kbWheelScrollVertical,
            keysVerticalScroll: kbKeysVerticalScroll,
            keysVerticalZoom: kbKeysVerticalZoom,
            keysHorizontalZoom: kbKeysHorizontalZoom,
            scrollbarZoom: kbScrollbarZoom,
        }),
        [
            kbKeysHorizontalZoom,
            kbKeysVerticalScroll,
            kbKeysVerticalZoom,
            kbScrollbarZoom,
            kbWheelHorizontalZoom,
            kbWheelScrollHorizontal,
            kbWheelScrollVertical,
            kbWheelVerticalZoom,
        ],
    );

    const kbMultiSelect = useAppSelector((s) => selectKeybinding(s, "modifier.noteMultiSelect"));
    const kbRangeSelect = useAppSelector((s) => selectKeybinding(s, "modifier.noteRangeSelect"));
    const kbCopyDrag = useAppSelector((s) => selectKeybinding(s, "modifier.noteCopyDrag"));
    const kbNoSnap = useAppSelector((s) => selectKeybinding(s, "modifier.noteNoSnap"));
    /** 来源 A/B 旁通（M-18）：按住 = 临时按"没有来源"观察。 */
    const kbSourceBypass = useAppSelector((s) => selectKeybinding(s, "modifier.sourceBypass"));
    const kbFineAdjust = useAppSelector((s) => selectKeybinding(s, "modifier.noteFineAdjust"));
    const kbValueOnly = useAppSelector((s) => selectKeybinding(s, "modifier.noteValueOnly"));
    const kbTransportSeek = useAppSelector((s) => selectKeybinding(s, "modifier.transportSeek"));
    const kbErase = useAppSelector((s) => selectKeybinding(s, "modifier.noteErase"));
    const kbVelocityRamp = useAppSelector((s) => selectKeybinding(s, "modifier.noteVelocityRamp"));

    /**
     * 事件是否按住「免吸附」修饰键。
     *
     * 【为什么由模型回答】绑定（`modifier.noteNoSnap`）只在这里读得到。任何
     * 组件自己写 `event.shiftKey` 都会在用户改绑之后失效 —— 那是可发现性最差
     * 的一类缺陷（"设置里明明改了，只有这个手柄不听话"）。
     */
    const isNoSnapEvent = React.useCallback(
        (event: {
            readonly altKey: boolean;
            readonly ctrlKey: boolean;
            readonly shiftKey: boolean;
            readonly metaKey?: boolean;
        }) => isModifierActive(kbNoSnap, event),
        [kbNoSnap],
    );

    /**
     * 事件是否按住「Home/End 移动播放头」修饰键。
     *
     * 【为什么不再写 `event.ctrlKey || event.metaKey`】卷帘滚动容器的 Home/End
     * 默认是"滚到内容首尾"；按住修饰键才移动播放头。写死之后这条按键在键位设置里
     * 没有任何对应项，用户改不了、也发现不了（I8）。
     */
    /**
     * 事件是否按住「精细调整」修饰键（`modifier.noteFineAdjust`）。
     *
     * 【为什么由模型回答】内容长度手柄的键盘步进要在按住它时走 10ms 细调。写死
     * `event.shiftKey` 的后果与别处一样：用户在键位设置里改绑之后，只有这一处
     * 不听话 —— 而它恰好是最不容易被发现的那一处（要拖一次内容长度才知道）。
     */
    const isFineAdjustEvent = React.useCallback(
        (event: {
            readonly altKey: boolean;
            readonly ctrlKey: boolean;
            readonly shiftKey: boolean;
            readonly metaKey?: boolean;
        }) => isModifierActive(kbFineAdjust, event),
        [kbFineAdjust],
    );

    const isTransportSeekEvent = React.useCallback(
        (event: {
            readonly altKey: boolean;
            readonly ctrlKey: boolean;
            readonly shiftKey: boolean;
            readonly metaKey?: boolean;
        }) => isModifierActive(kbTransportSeek, event),
        [kbTransportSeek],
    );

    return {
        wheelBindings,
        kbMultiSelect,
        kbRangeSelect,
        kbCopyDrag,
        kbNoSnap,
        kbSourceBypass,
        kbFineAdjust,
        kbValueOnly,
        kbTransportSeek,
        kbErase,
        kbVelocityRamp,
        isNoSnapEvent,
        isFineAdjustEvent,
        isTransportSeekEvent,
    };
}

/** 宿主允不允许写这一条 take（插件里只有活动 take 可写）。 */
function useMidiEditorHostAccess(args: MidiEditorHostAccessArgs) {
    const { clip, takeId } = args;
    // ── 能力位 ──────────────────────────────────────────────────────
    /*
     * 插件里**只有活动 take 可写**：宿主的 `MIDI_SetAllEvts` 只对活动 take 开放，对其它
     * take 的写请求会被回成一句英文错误（"MIDI editing is limited to the active take
     * of a host item"）。与其让用户点一下再看到那句英文，不如在这里就把"不可写"算出来：
     * 工具条显示「只读：宿主只允许编辑活动 Take」，写入口全部消失。
     *
     * 独立 App 不受此限（后端本来就允许写任意 take）。
     */
    const takeReadonly =
        isPluginMode() && clip?.activeTakeId != null && takeId !== clip.activeTakeId;
    /** 宿主是否允许写入（与 take 无关的那一半）。 */
    const hostWritable = !isPluginMode() || canWriteHostMidi();

    // ── 派生 ────────────────────────────────────────────────────────
    /** 两个条件同时成立才可写：宿主允许，且这一条 take 是活动的。 */
    const canWrite = hostWritable && !takeReadonly;
    /**
     * 释放力度能否**读回**。
     *
     * 【为什么插件里恒为假】REAPER 的 `MIDI_GetNote` 不返回 note-off velocity（见
     * `host/reaper/midi.rs`），写进去的值读回来永远是 0。因此该字段在插件里"只写不读"：
     * 编辑框仍可用（写是有效的），但界面要标注"宿主读回时不可用"，否则用户会以为
     * 自己刚填的 64 被吃掉了。
     */
    const releaseVelocityRoundTrip = !isPluginMode();

    return { takeReadonly, hostWritable, canWrite, releaseVelocityRoundTrip };
}

/** 编辑器现在作用于**哪一段**：片段边界 + 草稿长度。 */
function useMidiEditorItemTarget(args: MidiEditorItemTargetArgs) {
    const {
        clip,
        isMidiClip,
        takeId,
        snapshot,
        takeReadonly,
        hostWritable,
        selectedTrackId,
        tracks,
        bpm,
        beatsPerBar,
        clips,
        tVars,
        readDraftStartSec,
        draftTargetRef,
        draftCreationRef,
    } = args;

    /**
     * 草稿片段的默认长度：**4 小节**（按工程 BPM 换算）。
     *
     * 【为什么是 4 小节而不是 4 秒】DAW 的默认新片段是"几个小节"——用户下一步
     * 一定是画音符，而音符按小节思考。4 秒在 60 BPM 下是 4 拍、在 180 BPM 下是 12 拍。
     */
    const draftLengthDefaultSec = React.useMemo(
        () => midiNewClipDefaultLengthSec(bpm, beatsPerBar),
        [bpm, beatsPerBar],
    );
    /**
     * 用户显式改过的草稿长度（`null` = 还没改过，跟默认值走）。
     *
     * 【为什么草稿要有**自己的**长度】空编辑器里"这条 take 多长"是一个真实问题：
     * 用户先想好 8 小节再画，与画完再收口，是两种工作方式。此前草稿的长度是
     * 常量，工具条字段在草稿态直接禁用 —— 用户能看见一个 `0.050`，改不动。
     *
     * 【为什么覆盖值不跟着 BPM 变】它是用户**说过**的一个数（"我要 8 秒"），
     * 不是一个按拍算出来的默认值。跟着 BPM 走会让"我设了 8 秒"在改速之后变成
     * 别的数，而那个数用户从没输入过。
     */
    const [draftLengthOverrideSec, setDraftLengthOverrideSec] = React.useState<number | null>(null);
    const draftLengthSec = draftLengthOverrideSec ?? draftLengthDefaultSec;
    const setDraftTakeLength = React.useCallback((sec: number) => {
        setDraftLengthOverrideSec(sec);
    }, []);

    /**
     * 编辑器当前作用于哪一段（**片段边界的唯一真值**，见 `midiItemTarget`）。
     *
     * 【为什么在派生值之前】`lengthSec` 就是它给出的那条边界；派生值、视口内容宽、
     * 越界判定、末端命中带全部以它为输入（I14）。
     */
    const itemTarget = React.useMemo(
        () =>
            resolveMidiTakeTarget({
                clip,
                isMidiClip,
                takeId: takeId || null,
                role: snapshot?.pitchSource ? "pitch_reference" : null,
                takeReadonly,
                hostWritable,
                fallbackTrackId: selectedTrackId ?? tracks[0]?.id ?? null,
                draftLengthSec,
            }),
        [
            clip,
            draftLengthSec,
            hostWritable,
            isMidiClip,
            selectedTrackId,
            snapshot?.pitchSource,
            takeId,
            takeReadonly,
            tracks,
        ],
    );

    draftTargetRef.current = itemTarget.kind === "draft";

    /*
     * 物化之后草稿长度使命结束：覆盖值复位成默认值。
     *
     * 【为什么必须复位】否则"我上次在空编辑器里设的 8 秒"会悄悄变成下一条新片段
     * 的默认长度 —— 一个用户没有在这一刻做出的选择。
     */
    React.useEffect(() => {
        if (itemTarget.kind === "take") setDraftLengthOverrideSec(null);
    }, [itemTarget.kind]);

    /**
     * 工程内容的末端（工程秒）：所有片段 `startSec + lengthSec` 的最大值。
     *
     * 【为什么编辑器要读工程】画布必须比 take 宽：用户要能把第一枚音符画在
     * "这条片段之后"，而那时 take 还只有默认内容长度。工程末端是"用户已经在别处
     * 用到的最后时刻"，是画布最自然的下界之一（见 `useMidiEditorDerived`）。
     */
    const projectLengthSec = React.useMemo(() => {
        let end = 0;
        for (const entry of clips) {
            const start = Number(entry.startSec);
            const length = Number(entry.lengthSec);
            if (!Number.isFinite(start) || !Number.isFinite(length)) continue;
            const clipEnd = start + Math.max(0, length);
            if (clipEnd > end) end = clipEnd;
        }
        return end;
    }, [clips]);

    /** 新片段的默认名字（模板键 + 序号：五语言各自一份，不是硬编码 "MIDI 1"）。 */
    const nextDraftName = React.useCallback(
        () =>
            tVars("midi_default_clip_name", {
                n: clips.filter((entry) => resolveClipContentKind(entry) !== "audio").length + 1,
            }),
        [clips, tVars],
    );

    /*
     * 草稿物化的创建参数：填进 `draftCreationRef`，供会话层的 `materialize` 现读。
     *
     * 【为什么在渲染期写】与 `viewportRef.current = viewportApi` 同一条：写的是一个
     * ref，不触发渲染；而 `materialize` 只在用户落笔时读它，那时本次提交早已完成。
     * 非草稿态写 `null` —— "不是草稿"这件事只有一个表达。
     */
    draftCreationRef.current =
        itemTarget.kind === "draft"
            ? {
                  trackId: itemTarget.trackId,
                  startSec: readDraftStartSec(),
                  lengthSec: Math.max(MIDI_ITEM_LENGTH.min, draftLengthSec),
                  name: nextDraftName(),
              }
            : null;

    return { itemTarget, draftLengthSec, setDraftTakeLength, projectLengthSec };
}

/** 行栈里某一行能不能写、新点写进哪个通道。 */
function useMidiEditorLaneAccess(args: MidiEditorLaneAccessArgs) {
    const { midiSettings, itemTarget, snapshot, t } = args;

    /*
     * ── 行栈 ────────────────────────────────────────────────────────
     *
     * 行栈是**一份数组**（`midiSettings.lanes`），每一条自带源 / 高度 / 通道过滤。
     * 下面这组派生值回答"某一行现在能不能写、写进哪个通道、画哪份事件"。
     *
     * 【为什么提前到命令层之前】lane 右键菜单与命令都要读它们（只读时写入项禁用）。
     * 放在 `useMidiCommands` 之后会形成"命令层引用尚未声明的变量"。
     */
    const laneSpecs = midiSettings.lanes;
    const expressionRoundTrip = snapshot?.expressionRoundTrip ?? "full";
    /**
     * 这一行是否只读。
     *
     * 力度行只受"能不能写音符"约束；控制器行还要看**往返能力位**（含 SysEx / Meta
     * 的 take 写回去会丢事件）。逐行判断而不是全局一个布尔：同一份 take 上，力度
     * 可写而 CC 不可写是常态。
     */
    const laneReadonlyFor = React.useCallback(
        (spec: MidiLaneSpec): boolean => {
            /*
             * 力度属于**音符**：空编辑器里没有音符，也就没有力度可调。
             * 控制器事件可以**独立存在**：空编辑器同样可以先把 CC / 弯音画出来，
             * 创建命令的 init 本来就支持 notes 为空、expression 非空。
             *
             * 旧实现把"草稿态"当成整条行栈只读的理由，于是"先画控制器"变成不可能
             * —— 那正是用户觉得控制器行"坏了"的原因之一。
             */
            if (spec.source.kind === "velocity") return itemTarget.kind === "draft";
            return expressionRoundTrip !== "full";
        },
        [expressionRoundTrip, itemTarget.kind],
    );
    const laneReadonlyReasonFor = React.useCallback(
        (spec: MidiLaneSpec): string | null => {
            if (!laneReadonlyFor(spec)) return null;
            if (spec.source.kind === "velocity") return t("midi_lane_readonly_draft");
            return t("midi_lane_roundtrip_partial");
        },
        [laneReadonlyFor, t],
    );
    /**
     * 新点写进哪个通道。
     *
     * 【就是这一行自己的通道】控制器行没有"全部通道"（见 `MidiLaneSpec.channel`）：
     * 写入通道是这一行的身份，不是从选区推断出来的隐藏默认值。
     *
     * 旧实现会在 `spec.channel == null` 时悄悄用"选区里唯一的通道，否则通道 1" ——
     * 界面上没有任何地方说过这件事，用户画完切一下过滤，点就"消失"了。
     */
    const expressionEditChannelFor = React.useCallback(
        (spec: MidiLaneSpec): number => spec.channel ?? 0,
        [],
    );

    return {
        laneSpecs,
        expressionRoundTrip,
        laneReadonlyFor,
        laneReadonlyReasonFor,
        expressionEditChannelFor,
    };
}

/** 菜单里哪些项该出现（I8：能力不可用 ⇒ 整项消失）。 */
function useMidiEditorCaps(args: MidiEditorCapsArgs) {
    const { canWrite, itemTarget, snapshot } = args;

    const caps: MidiMenuCaps = React.useMemo(() => {
        /*
         * 草稿态（空编辑器 / 只绑了音频片段）没有 clip：复制 MIDI、导出、切角色、
         * 信息、宿主编辑器全部无处可去。I8：能力不可用 ⇒ **整项消失**，而不是
         * 让用户点了之后静默不动（F-06）。
         */
        const isItem = itemTarget.kind === "take";
        return {
            canWrite,
            canCopyMidi: isItem,
            canExportMidi: isItem,
            canOpenHostEditor: isItem && isPluginMode() && canReadHostMidi(),
            /*
             * 切角色是**写入**：它改 take 的角色、重建音高折线、进撤销栈。
             * 只读 take 上曾经照样显示「角色 ▸ 音高参考」，点下去静默不动 ——
             * 那是"能力关了但按钮还在"的典型形态（F-22）。
             */
            canChangePitchSource: isItem && canWrite,
            /*
             * "仅以选中音符为来源"是唯一会**改动音符**的音高来源命令：它把其余音符静音。
             * 插件形态下音符的权威在宿主，静音要写回宿主 chunk —— 那条路径没有接（见
             * `hifishifter-plugin` 的 `keep_indices: None`）。I8：能力不可用 ⇒ 整项消失，
             * 而不是点下去只写半套。
             */
            canMuteOthers: isItem && canWrite && !isPluginMode(),
            canShowInfo: isItem,
            // 烘焙要建新片段：草稿态无处可建，且派生行里至少要有一枚音符。
            canBakePitchSource: isItem && canWrite && (snapshot?.pitchSourceNotes.length ?? 0) > 0,
        };
    }, [canWrite, itemTarget.kind, snapshot]);

    return caps;
}

/** `useMidiEditorModifiers` 的返回类型（扁平模型的输入之一）。 */
export type MidiEditorModifiers = ReturnType<typeof useMidiEditorModifiers>;

/** `useMidiEditorLaneAccess` 的返回类型（扁平模型的输入之一）。 */
export type MidiEditorLanes = ReturnType<typeof useMidiEditorLaneAccess>;

export {
    useMidiEditorCaps,
    useMidiEditorHostAccess,
    useMidiEditorItemTarget,
    useMidiEditorLaneAccess,
    useMidiEditorModifiers,
};
