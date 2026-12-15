// hs-interaction-exempt: 标尺行内的内联控件（尺寸与行高耦合、随标尺滚动重建），已有正确的原生非被动滚轮接线；表单尺寸的原语不适用。
import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { registerDragAbort } from "../../../utils/gestureFocusGuard";
import { Checkbox, Flex, Select, TextField } from "@radix-ui/themes";
import { shallowEqual } from "react-redux";
import type { GridSize, TimelineSnapSettings } from "../../../features/session/sessionTypes";
import type { ScaleLike } from "../../../utils/musicalScales";
import { SCALE_KEYS, SCALE_LABELS } from "../../../utils/musicalScales";
import { shouldSuppressHoverSideEffects } from "../../../utils/penInput";
import { resolveTempoDragOffsetPx } from "./tempoPointDragOffset";
import { anchoredDeltaSec } from "./runtime/dragAnchor";
import { useNonPassiveWheel } from "../../../utils/useNonPassiveWheel";
import { wheelPolicyAllows } from "../../../utils/wheelPolicy";
import { canEditTempoMapTempo, capabilityReasonText } from "../../../services/hostCapabilities";
import type { CustomScalePreset } from "../../../utils/customScales";
import {
    clampBpm,
    clampDenominator,
    clampNumerator,
    createTempoPointAt,
    clampTempoPointSec,
    effectiveScaleAtSec,
    effectiveTimeSignatureAt,
    formatTempoBpm,
    formatTimeSignature,
    normalizeScaleData,
    parseTempoPointText,
    previousScaleAtSec,
    applyWheelToTempoText,
    removeTempoPoint,
    TEMPO_DENOMINATORS,
    tempoMapSegments,
    tempoFlagLabelWidthPx,
    tempoPointFlagLabel,
    tempoPointScaleShortLabel,
    updateTempoPoint,
} from "../../../utils/tempoMap";
import type { TempoMap, TempoPoint, TempoMapScaleData } from "../../../utils/tempoMap";
import { formatTemplate } from "../../../i18n/format";
import type { TimeFormatContext, TimeUnit, TimeUnitChoice } from "./timeFormat";
import { formatPositionText, type TimeValueFormatContext } from "./timeValueText";
import {
    snapTimelinePosition,
    computeEffectiveSnap,
    beginSnapGesture,
    endSnapGesture,
    type SnapCandidate,
} from "../../../utils/timelineSnapping";
import { publishFadeRichTooltip } from "./fadeTooltipText";
import {
    SNAP_HIGHLIGHT_GROUP,
    clearSnapHighlights,
    publishSingleTargetSnapHighlight,
} from "../../../utils/snapHighlight";
import { useAppSelector, useAppStore } from "../../../app/hooks";
import { isModifierActive, selectKeybinding } from "../../../features/keybindings/keybindingsSlice";
import { applySelectWheelChange } from "../../../utils/selectWheel";
import { AppDialog } from "../../../ui/Dialog";
import { AppField, AppForm } from "../../../ui/Field";

/** Tempo Map 行高度（不含分隔线）。 */
export const TEMPO_ROW_HEIGHT_PX = 17;

/**
 * “输入状态下拖动标签”的意图判定容差（px）：
 * 标签输入框内按住左键拖动时，只要指针保持在输入框边界（含该容差）
 * 以内，就保持 TextBox 的“选中内容”行为 —— 无论拖了多远（长标签
 * 的全选等操作不会被误判）；一旦指针明显越出输入框边界，才判定用户
 * 意图为“拖动标签”。比单纯的距离阈值更智能：输入框内部的任意距离
 * 拖动都属于选中文本，越出边界则几乎不可能还是“选中内容”的意图。
 */
const INLINE_DRAG_TO_MOVE_BOUNDARY_MARGIN_PX = 10;

export interface TempoPointEditRequest {
    /** 编辑已有变化点（为 null 表示新建）。 */
    pointId: string | null;
    /** 新建点的位置（秒）；编辑已有变化点时忽略。 */
    positionSec: number | null;
    /** 对话框初始焦点。 */
    focus: "tempo" | "timeSignature" | "scale" | null;
    /**
     * 编辑已有变化点的方式：`dialog` = 弹出“速度映射变化点”编辑窗口
     * （默认）；`inline` = 直接进入标签的输入编辑状态（悬浮标签双击）。
     */
    mode?: "dialog" | "inline";
}

interface TempoMapRulerRowProps {
    tempoMap: TempoMap | null;
    visible: boolean;
    pxPerSec: number;
    scrollLeft: number;
    viewportWidth: number;
    projectSec: number;
    grid: GridSize;
    snapEnabled: boolean;
    /** 完整吸附/网格设置（与工具栏一致）。 */
    snapSettings?: TimelineSnapSettings;
    /** 工程基准 BPM / 每小节拍数 / 拍号分母（无 Tempo Map 时新建首点用）。 */
    fallbackBpm: number;
    fallbackBeatsPerBar: number;
    fallbackDenominator?: number;
    /** 工程音阶（跟随工程音阶时显示用）。 */
    projectScale: ScaleLike | null;
    projectScaleName?: string;
    customScalePresets: readonly CustomScalePreset[];
    /** 时间单位与上下文（变化点 ToolTip 的“位置”行按用户主/副时间单位显示）。 */
    primaryUnit: TimeUnit;
    secondaryUnit: TimeUnitChoice;
    timeContext: TimeFormatContext;
    t: (key: string) => string;
    /** 本地即时更新（拖动过程中频繁调用，仅更新 Redux，不同步后端）。 */
    onChange: (next: TempoMap | null) => void;
    /** 离散提交（对话框确认、右键菜单、拖拽结束），同步后端。 */
    onCommit: (next: TempoMap | null) => void;
    /** 由时间标尺右键菜单 / 悬浮标签发出的编辑/新建请求。 */
    editRequest: TempoPointEditRequest | null;
    onEditRequestHandled: () => void;
    /** 编辑对话框打开/关闭通知（用于抑制标尺悬浮时间提示）。 */
    onDialogOpenChange?: (open: boolean) => void;
    /**
     * 内联输入框显示在视口左侧（覆盖悬浮标签位置）的状态通知：
     * 仅当双击悬浮标签（其管辖旗帜在画面外）进入编辑时才为 true；
     * 双击画面内的固定标签进入编辑时为 false —— 悬浮标签保持显示。
     */
    onFloatingInlineEditChange?: (overlaying: boolean) => void;
    /**
     * 变化点交互（悬停或拖拽）状态通知：为 true 时时间标尺应抑制自己的悬浮时间
     * 提示 —— 此时已经有一个内容更丰富的变化点提示，两个气泡叠在一起既看不清也
     * 互相遮挡。
     */
    onTempoInteractionChange?: (active: boolean) => void;
    /**
     * 本面板的视口总线订阅（`timelineViewportBus` / `pianoRollViewportBus`）。
     *
     * 【为什么必须由面板注入而不是直接用模块单例】标尺被时间轴与参数编辑器**共用**，
     * 而两个面板各持一条总线（互不干扰，见 `createViewportBus` 的说明）。拖拽期间的
     * 视口重放必须跟着**本面板**的视口走（见下方 replay effect），订阅错总线等于
     * 永远收不到通知。
     */
    subscribeViewport?: (listener: (scrollLeft: number, pxPerSec: number) => void) => () => void;
}

/** ScaleLike → 显示文本（键音阶显示 "C / Am"，自定义音阶显示名称）。 */
function scaleLikeLabel(scale: ScaleLike | null | undefined, name?: string): string | null {
    if (!scale) return null;
    if (Array.isArray(scale)) {
        return name || null;
    }
    return SCALE_LABELS[scale as keyof typeof SCALE_LABELS] ?? scale;
}

// ────────────────────────────────────────────────────────────────────────────
// 变化点编辑对话框
// ────────────────────────────────────────────────────────────────────────────

interface TempoPointDialogProps {
    open: boolean;
    point: TempoPoint | null;
    isFirst: boolean;
    /** “跟随之前的拍号”选项展示的上一变化点拍号标签。 */
    previousTimeSignatureLabel: string;
    /** “跟随之前的拍号”时字段展示/解除跟随用的上一变化点实际拍号。 */
    previousTimeSignature: { numerator: number; denominator: number };
    /** “跟随之前的音阶”选项展示的上一变化点音阶标签。 */
    previousScaleLabel: string;
    customScalePresets: readonly CustomScalePreset[];
    focus: "tempo" | "timeSignature" | "scale" | null;
    t: (key: string) => string;
    onCancel: () => void;
    onConfirm: (patch: {
        bpm: number;
        timeSignature: { numerator: number; denominator: number } | null;
        scale: TempoMapScaleData | null;
    }) => void;
    onDelete: () => void;
}

function TempoPointDialog({
    open,
    point,
    isFirst,
    previousTimeSignatureLabel,
    previousTimeSignature,
    previousScaleLabel,
    customScalePresets,
    focus,
    t,
    onCancel,
    onConfirm,
    onDelete,
}: TempoPointDialogProps) {
    // 对话框通过 key 重挂载来复位表单状态（打开新点时由父组件更换 key）。
    const [bpmText, setBpmText] = useState(() => (point ? formatTempoBpm(point.bpm) : "120"));
    /**
     * BPM / 拍号是**宿主权威**（插件里只读）：两者经 VST3 进程上下文读入，
     * 插件不写。音阶字段不受影响 —— 那一轴是 HiFiShifter 自有的。
     */
    const tempoEditable = canEditTempoMapTempo();
    // 【为什么用能力矩阵的文案而不是通用文案】BPM / 拍号在插件里不能改的**具体原因**是
    // 「宿主权威」；通用文案讲的是文件、片段几何、速度、拍号与播放全都归宿主，对这一个
    // 输入框来说太长也太笼统。
    const tempoReadOnlyReason = tempoEditable ? undefined : capabilityReasonText("tempo.bpm");
    // 拍号：跟随之前的拍号时，输入框展示“上一变化点实际生效”的拍号（禁用态）。
    // 初始点即工程基准记录，必须显式携带拍号，不能跟随。
    const [sigFollow, setSigFollow] = useState(() =>
        point ? !isFirst && point.timeSignature == null : false,
    );
    const [numText, setNumText] = useState(() =>
        point ? String(point.timeSignature?.numerator ?? previousTimeSignature.numerator) : "4",
    );
    const [denominator, setDenominator] = useState(
        () => point?.timeSignature?.denominator ?? previousTimeSignature.denominator,
    );
    const [scaleValue, setScaleValue] = useState(() => {
        if (!point?.scale) return "inherit";
        if (point.scale.key) return `key:${point.scale.key}`;
        // 尝试按音级匹配自定义预设；不匹配时保留原始数据。
        const preset = customScalePresets.find(
            (p) =>
                Array.isArray(point.scale?.notes) &&
                p.notes.length === point.scale!.notes!.length &&
                p.notes.every((n, i) => n === point.scale!.notes![i]),
        );
        return preset ? `custom:${preset.id}` : "custom:temp";
    });
    const [customNotes, setCustomNotes] = useState<number[] | null>(
        () => point?.scale?.notes ?? null,
    );
    const [customName, setCustomName] = useState(() => point?.scale?.name ?? "");
    const bpmRef = useRef<HTMLInputElement | null>(null);
    const numRef = useRef<HTMLInputElement | null>(null);

    // 修饰键“精细调整”：滚轮调节 BPM 时步长 0.1，否则 1（与左上角 BPM 控件一致）。
    const paramFineAdjustKb = useAppSelector((state) =>
        selectKeybinding(state, "modifier.paramFineAdjust"),
    );

    useEffect(() => {
        if (!open) return undefined;
        const frame = requestAnimationFrame(() => {
            if (focus === "tempo") bpmRef.current?.select();
            else if (focus === "timeSignature") numRef.current?.select();
        });
        // 对话框可能在 rAF 落地前就关闭/卸载：取消它，别对已卸载的输入框 select()。
        return () => cancelAnimationFrame(frame);
    }, [open, focus]);

    // 滚轮调值必须挂非被动原生监听：React root 上的 wheel 监听是 passive 的，
    // 合成事件里的 preventDefault() 是空操作，调值的同时会滚动对话框内容。
    // （应用后移除合成 onWheel，避免同一事件双重调节。）
    useEffect(() => {
        if (!open) return;
        const el = bpmRef.current;
        if (!el) return;
        const listener = (ev: WheelEvent) => {
            // 【归属判据】对话框正文是可滚动的：未聚焦时滚轮应当滚正文（见 wheelPolicy）。
            if (!wheelPolicyAllows(el, "auto")) return;
            ev.preventDefault();
            ev.stopPropagation();
            const direction = ev.deltaY < 0 ? 1 : -1;
            const step = isModifierActive(paramFineAdjustKb, ev) ? 0.1 : 1;
            const current = Number(bpmText);
            const base = Number.isFinite(current) ? current : Number(point?.bpm ?? 120);
            const next = Math.round((base + direction * step) * 1000) / 1000;
            setBpmText(formatTempoBpm(clampBpm(next)));
        };
        el.addEventListener("wheel", listener, { passive: false });
        return () => el.removeEventListener("wheel", listener);
    }, [open, bpmText, point?.bpm, paramFineAdjustKb]);

    useEffect(() => {
        if (!open) return;
        const el = numRef.current;
        if (!el) return;
        const listener = (ev: WheelEvent) => {
            if (!wheelPolicyAllows(el, "auto")) return;
            ev.preventDefault();
            ev.stopPropagation();
            const direction = ev.deltaY < 0 ? 1 : -1;
            const current = Number(numText);
            const base = Number.isFinite(current) && current >= 1 ? Math.round(current) : 4;
            setSigFollow(false);
            setNumText(String(Math.min(32, Math.max(1, base + direction))));
        };
        el.addEventListener("wheel", listener, { passive: false });
        return () => el.removeEventListener("wheel", listener);
    }, [open, numText]);

    const commit = useCallback(() => {
        if (!point) return;
        const bpm = clampBpm(Number(bpmText) || 120);
        let timeSignature: { numerator: number; denominator: number } | null = null;
        if (!sigFollow) {
            timeSignature = {
                numerator: clampNumerator(Number(numText) || 4),
                denominator: clampDenominator(denominator),
            };
        }
        let scale: TempoMapScaleData | null = null;
        if (scaleValue.startsWith("key:")) {
            const key = scaleValue.slice(4);
            if ((SCALE_KEYS as readonly string[]).includes(key)) scale = { key };
        } else if (scaleValue === "custom:temp") {
            scale = normalizeScaleData({ name: customName, notes: customNotes ?? undefined });
        } else if (scaleValue.startsWith("custom:")) {
            const presetId = scaleValue.slice(7);
            const preset = customScalePresets.find((p) => String(p.id) === presetId);
            if (preset) scale = { name: preset.name, notes: [...preset.notes] };
        }
        onConfirm({ bpm, timeSignature, scale });
    }, [
        point,
        bpmText,
        sigFollow,
        numText,
        denominator,
        scaleValue,
        customNotes,
        customName,
        customScalePresets,
        onConfirm,
    ]);

    // 滚轮选项：音阶 = 继承 + 内置键 + 自定义预设；拍号分母 = TEMPO_DENOMINATORS。
    const scaleWheelOptions = [
        "inherit",
        ...SCALE_KEYS.map((k) => `key:${k}`),
        ...customScalePresets.map((p) => `custom:${p.id}`),
    ];

    // 下拉滚轮换项必须挂非被动原生监听：React root 上的 wheel 是 passive 的，
    // applySelectWheelChange 里的 preventDefault() 是空操作，换项会同时滚动
    // 对话框内容（与同对话框 BPM 字段的原生监听同因同解）。
    const attachDenominatorWheel = useNonPassiveWheel<HTMLButtonElement>((event) => {
        const el = event.currentTarget;
        if (!(el instanceof Element) || !wheelPolicyAllows(el, "auto")) return;
        applySelectWheelChange({
            event,
            currentValue: String(denominator),
            options: TEMPO_DENOMINATORS.map((d) => String(d)),
            onChange: (v) => {
                setSigFollow(false);
                setDenominator(Number(v) || 4);
            },
        });
    });
    const attachScaleWheel = useNonPassiveWheel<HTMLButtonElement>((event) => {
        const el = event.currentTarget;
        if (!(el instanceof Element) || !wheelPolicyAllows(el, "auto")) return;
        applySelectWheelChange({
            event,
            currentValue: scaleValue,
            options: scaleWheelOptions,
            onChange: (v) => {
                if (v.startsWith("custom:")) {
                    const presetId = v.slice(7);
                    const preset = customScalePresets.find((p) => String(p.id) === presetId);
                    setCustomNotes(preset ? [...preset.notes] : null);
                    setCustomName(preset?.name ?? "");
                }
                setScaleValue(v);
            },
        });
    });

    if (!point) return null;

    return (
        <AppDialog
            open={open}
            onOpenChange={(next) => !next && onCancel()}
            title={isFirst ? t("tempo_map_dialog_title_initial") : t("tempo_map_dialog_title")}
            size="sm"
            actions={[
                {
                    id: "delete",
                    label: t("tempo_map_delete_point"),
                    intent: "danger",
                    align: "start",
                    disabled: isFirst,
                    autoClose: false,
                    onClick: onDelete,
                },
                {
                    id: "cancel",
                    label: t("cancel"),
                    autoClose: false,
                    onClick: onCancel,
                },
                {
                    id: "ok",
                    label: t("ok"),
                    intent: "primary",
                    autoClose: false,
                    onClick: commit,
                },
            ]}
        >
            <AppForm>
                <AppField label={t("common_bpm")}>
                    <Flex gap="2" align="center" wrap="wrap">
                        <TextField.Root
                            size="1"
                            ref={bpmRef}
                            value={bpmText}
                            disabled={!tempoEditable}
                            data-tooltip={tempoReadOnlyReason}
                            onChange={(e: React.ChangeEvent<HTMLInputElement>) =>
                                setBpmText(e.target.value)
                            }
                            onKeyDown={(e: React.KeyboardEvent<HTMLInputElement>) => {
                                if (e.key === "Enter") commit();
                            }}
                            style={{ width: 90 }}
                        />
                        <span className="hs-type-caption">{t("tempo_map_bpm_range")}</span>
                    </Flex>
                </AppField>
                <AppField label={t("tempo_map_time_signature")}>
                    <Flex gap="2" align="center" wrap="wrap">
                        <TextField.Root
                            size="1"
                            ref={numRef}
                            value={numText}
                            disabled={sigFollow || !tempoEditable}
                            data-tooltip={tempoReadOnlyReason}
                            onChange={(e: React.ChangeEvent<HTMLInputElement>) => {
                                if (sigFollow || !tempoEditable) return;
                                setNumText(e.target.value);
                            }}
                            onKeyDown={(e: React.KeyboardEvent<HTMLInputElement>) => {
                                if (e.key === "Enter") commit();
                            }}
                            style={{ width: 48 }}
                        />
                        <span className="hs-type-label">/</span>
                        <Select.Root
                            size="1"
                            value={String(denominator)}
                            disabled={sigFollow || !tempoEditable}
                            onValueChange={(v) => {
                                if (sigFollow || !tempoEditable) return;
                                setDenominator(Number(v) || 4);
                            }}
                        >
                            <Select.Trigger style={{ width: 56 }} ref={attachDenominatorWheel} />
                            <Select.Content>
                                {TEMPO_DENOMINATORS.map((d) => (
                                    <Select.Item key={d} value={String(d)}>
                                        {d}
                                    </Select.Item>
                                ))}
                            </Select.Content>
                        </Select.Root>
                    </Flex>
                </AppField>
                {/* 只读原因必须写出来：否则"改不动"看起来像 bug，而不是宿主权威。 */}
                {!tempoEditable && (
                    <span className="hs-type-caption" style={{ marginTop: -8 }}>
                        {tempoReadOnlyReason}
                    </span>
                )}
                {!isFirst ? (
                    <Flex gap="2" align="center" style={{ marginTop: -8 }} wrap="wrap">
                        <Checkbox
                            size="1"
                            checked={sigFollow}
                            disabled={isFirst || !tempoEditable}
                            onCheckedChange={(checked) => {
                                if (!tempoEditable) return;
                                setSigFollow(checked === true);
                            }}
                        />
                        <span className="hs-type-caption">
                            {t("tempo_map_ts_inherit")} ({previousTimeSignatureLabel})
                        </span>
                    </Flex>
                ) : null}
                <AppField label={t("tempo_map_scale")}>
                    <Select.Root
                        size="1"
                        value={scaleValue}
                        onValueChange={(v) => {
                            if (v.startsWith("custom:")) {
                                const presetId = v.slice(7);
                                const preset = customScalePresets.find(
                                    (p) => String(p.id) === presetId,
                                );
                                setCustomNotes(preset ? [...preset.notes] : null);
                                setCustomName(preset?.name ?? "");
                            }
                            setScaleValue(v);
                        }}
                    >
                        <Select.Trigger style={{ minWidth: 190 }} ref={attachScaleWheel} />
                        <Select.Content>
                            <Select.Item value="inherit">
                                {t("tempo_map_scale_inherit")} ({previousScaleLabel})
                            </Select.Item>
                            <Select.Group>
                                <Select.Label>{t("scale_builtin_group")}</Select.Label>
                                {SCALE_KEYS.map((key) => (
                                    <Select.Item key={key} value={`key:${key}`}>
                                        {SCALE_LABELS[key]}
                                    </Select.Item>
                                ))}
                            </Select.Group>
                            {customScalePresets.length > 0 ? (
                                <Select.Group>
                                    <Select.Label>{t("scale_custom_group")}</Select.Label>
                                    {customScalePresets.map((preset) => (
                                        <Select.Item key={preset.id} value={`custom:${preset.id}`}>
                                            {preset.name || preset.id}
                                        </Select.Item>
                                    ))}
                                </Select.Group>
                            ) : null}
                        </Select.Content>
                    </Select.Root>
                </AppField>
            </AppForm>
        </AppDialog>
    );
}

// ────────────────────────────────────────────────────────────────────────────
// Tempo Map 标尺行
// ────────────────────────────────────────────────────────────────────────────

export const TempoMapRulerRow: React.FC<TempoMapRulerRowProps> = ({
    tempoMap,
    visible,
    pxPerSec,
    scrollLeft,
    viewportWidth,
    projectSec,
    grid,
    snapEnabled,
    snapSettings,
    fallbackBpm,
    fallbackBeatsPerBar,
    fallbackDenominator,
    projectScale,
    projectScaleName,
    customScalePresets,
    primaryUnit,
    secondaryUnit,
    timeContext,
    t,
    onChange,
    onCommit,
    editRequest,
    onEditRequestHandled,
    onDialogOpenChange,
    onTempoInteractionChange,
    onFloatingInlineEditChange,
    subscribeViewport,
}) => {
    const [selectedId, setSelectedId] = useState<string | null>(null);
    /** 旗帜内联编辑（双击蓝色标签 → 原地 TextBox）。 */
    const [editingPointId, setEditingPointId] = useState<string | null>(null);
    const [editingText, setEditingText] = useState("");
    const [dialogState, setDialogState] = useState<{
        seq: number;
        pointId: string | null;
        point: TempoPoint | null;
        isFirst: boolean;
        focus: "tempo" | "timeSignature" | "scale" | null;
        /** 新建点暂存：对话框确认时一次性提交；取消不产生任何数据。 */
        pendingCreate: boolean;
        pendingPositionSec: number | null;
        pendingBaseMap: TempoMap | null;
    } | null>(null);
    const dragRef = useRef<{
        pointId: string;
        /** 按下时的指针客户端 X：拖拽启动阈值的判据（屏幕像素，与缩放无关）。 */
        startClientX: number;
        /** 按下时变化点的时间（吸附原点、冻结候选、位移基准）。 */
        startSec: number;
        /**
         * 按下时**指针**的时间 + 当时的缩放。
         *
         * 【为什么是这两个而不是"抓取偏移"】抓取偏移必须按**屏幕像素**恒定，而它的
         * 像素值只有在**按下时的缩放**下才有意义（见 `anchoredDeltaSec`）—— 因此这里
         * 存的是按下时刻的两个原始量，偏移由共享纯函数每次按当前缩放折算。
         *
         * 为什么不能存成"时间"：变化点旗帜左缘对齐变化点的实际位置，用户抓住的是
         * 旗帜（标签在锚点右侧），抓取点天然偏右几十像素。若把这段距离存成**时间**，
         * 拖拽中一旦缩放，同一段时间在当前缩放下代表的**像素**会按比例变化 ——
         * 放大 2 倍，40px 的偏移就变成 80px，光标与标签越拖越远
         *（用户报告："水平缩放时这个偏右的距离会越来越偏"）。
         */
        startPointerSec: number;
        startPxPerSec: number;
        /** 拖拽开始时的 Tempo Map 快照，用于吸附计算时固定网格，避免变化点自身移动改变网格。 */
        baseTempoMap: TempoMap;
        /**
         * 吸附网格专用快照：`baseTempoMap` **移除本点**后的结果。
         *
         * 被拖的点不参与自己要落位的网格（见 `snapTempoPosition.gridTempoMap`）。
         */
        snapTempoMap: TempoMap;
    } | null>(null);
    const [draggingId, setDraggingId] = useState<string | null>(null);
    /**
     * 行根元素（内容坐标 0 的位置）。
     *
     * 【为什么用它当参照】行位于被 `translateX(-scrollLeft)` 平移的内容层内，行根左缘
     * 就是"内容时间 0"在屏幕上的位置 —— 据此换算指针时间，滚动与缩放都自动成立，
     * 不需要额外读 scrollLeft。
     */
    const rowRef = useRef<HTMLDivElement | null>(null);
    /** 最近一次拖拽指针事件（视口变化后据此重放预览）。 */
    const lastDragPointerRef = useRef<PointerEvent | null>(null);
    /** 当前拖拽的 move 处理器（供"视口变化即重放"的 effect 调用）。 */
    const dragMoveHandlerRef = useRef<((event: PointerEvent) => void) | null>(null);
    /** 指针悬停中的变化点 id（与拖拽一起构成"交互中"）。 */
    const [hoveredFlagId, setHoveredFlagId] = useState<string | null>(null);
    /**
     * 变化点旗帜 DOM（按 id）。
     *
     * 【为什么要元素表】富提示必须挂在**收到 pointerdown 的那个元素**上：按下时
     * AppTooltip 会把"当前元素"固定下来并跟随光标，拖拽中即使指针离开旗帜也继续
     * 读取它的内容。此前提示字符串挂在旗帜内部的标签 `<div>` 上，指针按在外层
     * （1px 竖线 / 内边距）时固定的就不是它，拖拽期间内容不再更新。
     */
    const flagElementsRef = useRef(new Map<string, HTMLElement>());
    const setFlagElement = useCallback((id: string, element: HTMLElement | null) => {
        if (element) flagElementsRef.current.set(id, element);
        else flagElementsRef.current.delete(id);
    }, []);
    const dialogStateRef = useRef(dialogState);
    useEffect(() => {
        dialogStateRef.current = dialogState;
    }, [dialogState]);
    const dialogSeqRef = useRef(0);

    // Tempo Map 标签拖动使用与 Clip 相同的吸附候选/阈值逻辑，因此直接读取
    // 当前时间轴中的 Clip / 轨道 / 选区 / 播放头作为候选目标。
    const timelineClips = useAppSelector((state) => state.session.clips);
    const timelineTracks = useAppSelector((state) => state.session.tracks);
    // shallowEqual 阻断无关 dispatch 的重渲染：选择器每次通知都返回新数组
    // （[selectedClipId] 或 []，引用永远不等），播放期间 30Hz 的播放头提交会以
    // 相同元素反复触发本行重渲染。元素相等时保持旧引用。
    const selectedClipIds = useAppSelector(
        (state) =>
            state.session.multiSelectedClipIds.length > 0
                ? state.session.multiSelectedClipIds
                : state.session.selectedClipId
                  ? [state.session.selectedClipId]
                  : [],
        shallowEqual,
    );
    /**
     * 播放头**不进 React**。
     *
     * 【为什么不订阅】它每 33 ms 变一次（播放轮询），而本组件有 2000+ 行、含 tempo
     * flag、内联编辑器与多个 `useMemo` —— 只为把这个值转交给吸附计算而订阅它，
     * 就会在播放期间以约 30 Hz 整体重渲染。
     *
     * 【为什么现读也不会重建回调】吸附发生在**事件回调**里，按需读 store 即可；
     * `useAppStore()` 返回的是稳定引用，因此它进不进依赖数组都不影响回调身份，
     * 拖拽主 effect 也不会每帧重挂 window 监听（那正是原先用 ref 想避免的事）。
     * 同一手法见 `MenuBar` 的 `store.getState()` 读取。
     */
    const appStore = useAppStore();
    const noSnapKb = useAppSelector((state) => selectKeybinding(state, "modifier.clipNoSnap"));
    /** 精细调整修饰键（与 BPM 输入框同一绑定：普通步进 1，按住后 0.1）。 */
    const paramFineAdjustKb = useAppSelector((state) =>
        selectKeybinding(state, "modifier.paramFineAdjust"),
    );

    // 编辑对话框打开/关闭时通知父级（用于抑制标尺悬浮时间提示）。
    useEffect(() => {
        onDialogOpenChange?.(dialogState != null);
    }, [dialogState, onDialogOpenChange]);
    const dragDraftRef = useRef<TempoMap | null>(null);
    // 旗帜拖拽期间通过 ref 读取实时视口参数：mid-drag 缩放/滚动时
    // pxPerSec/scrollLeft 会变化，若在 effect 闭包里捕获旧值，拖拽位移
    // 会按旧比例换算（标记跳位），而把 pxPerSec 放进 effect 依赖又会让
    // effect 在缩放瞬间重挂监听、中断拖拽。
    const dragPxPerSecRef = useRef(pxPerSec);
    useEffect(() => {
        dragPxPerSecRef.current = pxPerSec;
    }, [pxPerSec]);
    // 拖拽期间经 ref 读取实时 tempoMap：拖拽每帧 onChange(draft) 都会更新
    // map，若把它放进拖拽 effect 的依赖，effect 会每帧卸载/重挂 3 个
    // window 监听 + abort 注册（与 dragPxPerSecRef 同理要避免）。
    const dragTempoMapRef = useRef<TempoMap | null>(tempoMap);
    const dragScrollLeftRef = useRef(scrollLeft);
    useEffect(() => {
        dragScrollLeftRef.current = scrollLeft;
    }, [scrollLeft]);
    const dragViewportWidthRef = useRef(viewportWidth);
    useEffect(() => {
        dragViewportWidthRef.current = viewportWidth;
    }, [viewportWidth]);
    // tempoMap 镜像保持与最新渲染同步（拖拽中每帧更新也持续跟随）。
    dragTempoMapRef.current = tempoMap;
    /** 已消费的编辑请求：防止同一个请求在 effect 重跑时被重复处理（重复建点）。 */
    const consumedEditRequestRef = useRef<TempoPointEditRequest | null>(null);

    const openDialogState = useCallback(
        (
            pointId: string | null,
            point: TempoPoint | null,
            isFirst: boolean,
            focus: "tempo" | "timeSignature" | "scale" | null,
            pending?: { positionSec: number; baseMap: TempoMap | null },
        ) => {
            dialogSeqRef.current += 1;
            setDialogState({
                seq: dialogSeqRef.current,
                pointId,
                point,
                isFirst,
                focus,
                pendingCreate: pending != null,
                pendingPositionSec: pending?.positionSec ?? null,
                pendingBaseMap: pending?.baseMap ?? null,
            });
        },
        [],
    );

    const visibleRow = visible && tempoMap != null && tempoMap.points.length > 0;
    const fallback = useMemo(
        () => ({
            bpm: fallbackBpm,
            beatsPerBar: fallbackBeatsPerBar,
            denominator: fallbackDenominator ?? 4,
        }),
        [fallbackBpm, fallbackBeatsPerBar, fallbackDenominator],
    );

    // 仅当内联输入框实际显示在视口左侧（覆盖悬浮标签位置，即双击悬浮标签进入
    // 编辑）时通知父级隐藏悬浮标签；双击画面内的固定标签进入编辑时不隐藏。
    const editingOverlaysFloatingLabel = useMemo(() => {
        if (!editingPointId || !tempoMap || !visibleRow) return false;
        const point = tempoMap.points.find((p) => p.id === editingPointId);
        if (!point) return false;
        const left = point.positionSec * pxPerSec;
        return left + tempoFlagLabelWidthPx(tempoPointFlagLabel(point)) < scrollLeft;
    }, [editingPointId, tempoMap, visibleRow, pxPerSec, scrollLeft]);

    useEffect(() => {
        onFloatingInlineEditChange?.(editingOverlaysFloatingLabel);
    }, [editingOverlaysFloatingLabel, onFloatingInlineEditChange]);

    /** 新建变化点用的工程基准值：有 Tempo Map 时取 0 位置点，否则取工程记录。 */
    const baseFallbackOf = useCallback(
        (base: TempoMap | null) => {
            if (base && base.points.length > 0) {
                const sig = base.points[0].timeSignature ?? { numerator: 4, denominator: 4 };
                return {
                    bpm: base.points[0].bpm,
                    beatsPerBar: sig.numerator,
                    denominator: sig.denominator,
                };
            }
            return fallback;
        },
        [fallback],
    );

    /** 使用与 Clip 完全相同的吸附引擎对 Tempo Map 位置进行吸附。
     *
     *  manageHighlight = true（拖拽路径）时同时管理吸附竖线高亮：
     *  变化点位于标尺行，其自身位置已可见（被拖拽的旗帜），因此只发布
     *  目标侧高亮 —— 命中的网格线/Clip 边缘等在轨道区以通栏线呈现。
     */
    const snapTempoPosition = useCallback(
        (
            sec: number,
            enabled: boolean,
            base: TempoMap | null,
            baseBpm: number,
            options?: {
                originSec?: number;
                manageHighlight?: boolean;
                /**
                 * 计算**网格候选**所用的地图；缺省取 `base`。
                 *
                 * 【为什么与 `base` 分开】拖动一个变化点时，该点本身会重塑它之后的
                 * 网格（段起点即网格原点）。若网格里包含"正在移动的那个点"，就会
                 * 出现"网格跟着标签跑"：例如 0.75s 处有点、工程网格为 0.5s 时，
                 * 段 [0, 0.75] 的候选被段末截断到只剩 {0, 0.5}，而 1.0s 落在第二段
                 * 的栅格 0.75+k×0.5 上，**根本不在候选集里** —— 用户拖不到 1.0s，
                 * 尽管没有这个点时 1.0s 明明是网格线。
                 *
                 * 正确语义：**被拖的点不参与自己要落位的网格**。因此拖拽时传
                 * `removeTempoPoint(base, pointId)`，其余场景不传（用 `base`）。
                 */
                gridTempoMap?: TempoMap | null;
                /** 冻结候选（拖拽起点等）：见 `TimelineSnapContext.extraCandidates`。 */
                extraCandidates?: readonly SnapCandidate[];
            },
        ) => {
            const originSec = options?.originSec;
            const manageHighlight = options?.manageHighlight;
            if (!enabled || !snapSettings?.enabled) {
                if (manageHighlight) clearSnapHighlights(SNAP_HIGHLIGHT_GROUP);
                return sec;
            }
            const beatsPerBar =
                base && base.points.length > 0
                    ? (base.points[0].timeSignature?.numerator ?? fallbackBeatsPerBar)
                    : fallbackBeatsPerBar;
            const result = snapTimelinePosition(
                {
                    settings: snapSettings,
                    grid,
                    bpm: baseBpm,
                    beatsPerBar,
                    tempoMap: options?.gridTempoMap === undefined ? base : options.gridTempoMap,
                    pxPerSec,
                    clips: timelineClips,
                    tracks: timelineTracks,
                    selectedClipIds,
                    playheadSec: appStore.getState().session.playheadSec,
                    object: "clip",
                    originSec,
                    anchorTrackId: null,
                    extraCandidates: options?.extraCandidates,
                },
                sec,
            );
            if (manageHighlight) {
                if (result.snapped && result.candidate) {
                    publishSingleTargetSnapHighlight({
                        group: SNAP_HIGHLIGHT_GROUP,
                        result,
                        surface: "all",
                    });
                } else {
                    clearSnapHighlights(SNAP_HIGHLIGHT_GROUP);
                }
            }
            return result.sec;
        },
        [
            snapSettings,
            grid,
            fallbackBeatsPerBar,
            pxPerSec,
            timelineClips,
            timelineTracks,
            selectedClipIds,
            // `useAppStore()` 返回稳定引用，列进来不会让回调每帧重建；它承载的是
            // 回调内按需现读的播放头（见上方说明）。
            appStore,
        ],
    );

    /** 防重复提交：Enter 提交后输入框卸载可能再次触发 blur；Esc 取消后同理。 */
    const inlineEditLockRef = useRef(false);
    /**
     * 内联输入框的滚轮调值（参考 BPM 输入框：普通 1、按住精细调整修饰键 0.1）。
     *
     * 【为什么必须是非被动监听】React 的 `onWheel` 是 passive 的，`preventDefault()`
     * 无效：输入框在标尺里，滚轮会同时被时间轴的缩放 / 滚动逻辑吃掉。
     *
     * 语义：只改**文本里的 BPM 数字**，其余内容（拍号 / 音阶 / 用户手打的片段）
     * 逐字符保留；同时把解析出的 BPM 应用到本地草稿，使标尺与提示实时跟随。
     */
    const inlineWheelRef = useNonPassiveWheel<HTMLInputElement>((e) => {
        // 【归属判据】内联输入框是 autoFocus 的（拥有焦点）⇒ 允许；焦点不在它身上时
        // 事件原样交给标尺的滚动/缩放（与对话框 BPM 的判据同一口径）。
        const inlineEl = e.currentTarget;
        if (!(inlineEl instanceof Element) || !wheelPolicyAllows(inlineEl, "auto")) return;
        // 必须先消费事件再判定编辑状态：标尺根的非被动监听会把它收到的任何 wheel
        // 一律 preventDefault 并转交滚动/缩放 —— 不在这里拦截的话，调整 BPM 的
        // 同一次滚轮还会平移/缩放时间轴（与对话框 BPM 滚轮同一约束）。
        e.preventDefault();
        e.stopPropagation();
        const id = editingPointId;
        if (!id) return;
        const direction = e.deltaY < 0 ? 1 : -1;
        const step = isModifierActive(paramFineAdjustKb, e) ? 0.1 : 1;
        const nextText = applyWheelToTempoText(editingText, direction, step);
        if (nextText === null) return;
        setEditingText(nextText);
        if (!tempoMap || tempoMap.points.findIndex((p) => p.id === id) < 0) return;
        const parsed = parseTempoPointText(nextText, customScalePresets);
        if (!parsed) return;
        onChange(updateTempoPoint(tempoMap, id, { bpm: parsed.bpm }));
    });

    /** 内联输入框 DOM 引用（全局"点击外部确认并退出"判定用）。 */
    const inlineInputRef = useRef<HTMLInputElement | null>(null);
    /**
     * 内联输入框的挂载回调：同时登记到普通 ref 与滚轮 ref。
     *
     * 【为什么用稳定回调】内联函数作为 ref 会在每次渲染时先摘除再挂载
     * （`null` → 元素），既产生无谓工作，也让"在 effect 里读取 ref"的代码有机会
     * 读到瞬时 null。稳定回调只在真正挂载/卸载时被调用。
     */
    const setInlineInputElement = useCallback(
        (element: HTMLInputElement | null) => {
            inlineInputRef.current = element;
            // 滚轮监听由回调 ref 直接挂/摘（见 `useNonPassiveWheel`）：这里必须
            // 转发调用，而不是赋值 —— 内联输入框是**条件挂载**的，靠 ref 赋值
            // 永远赶不上 effect 的时机（这正是它此前完全没反应的原因）。
            inlineWheelRef(element);
        },
        [inlineWheelRef],
    );

    const startInlineEdit = useCallback((point: TempoPoint) => {
        inlineEditLockRef.current = false;
        setSelectedId(point.id);
        setEditingPointId(point.id);
        setEditingText(tempoPointFlagLabel(point));
    }, []);

    // ── 处理时间标尺右键菜单 / 悬浮标签发来的编辑/新建请求 ──
    // 新建变化点采用“暂存”模式：先在本地构建临时点用于对话框初值，
    // 用户点“确定”时才一次性提交到 Redux/后端；点“取消”不产生任何数据。
    useEffect(() => {
        if (!editRequest) return;
        if (consumedEditRequestRef.current === editRequest) return;
        consumedEditRequestRef.current = editRequest;
        const { pointId, positionSec, focus, mode } = editRequest;
        onEditRequestHandled();

        if (pointId) {
            // 编辑已有变化点。
            if (!tempoMap) return;
            const point = tempoMap.points.find((p) => p.id === pointId);
            if (!point) return;
            if (mode === "inline") {
                // 悬浮标签双击：直接进入该变化点的输入编辑状态。
                queueMicrotask(() => {
                    startInlineEdit(point);
                });
                return;
            }
            queueMicrotask(() => {
                setSelectedId(point.id);
                openDialogState(point.id, point, tempoMap.points[0].id === point.id, focus);
            });
            return;
        }
        if (positionSec == null) return;

        // 新建变化点（暂存，不提交）。
        const base = tempoMap ?? null;
        const mapFallback = baseFallbackOf(base);
        // 与双击新增一致：跟随吸附总开关（菜单/对话框创建无拖拽修饰键语境）。
        let sec = positionSec;
        if (snapEnabled && base) {
            sec = snapTempoPosition(positionSec, snapEnabled, base, mapFallback.bpm);
        }
        const { map, point, created } = createTempoPointAt(base, sec, mapFallback, {
            projectScale: projectScale ?? undefined,
            projectScaleName,
        });
        queueMicrotask(() => {
            setSelectedId(point.id);
            // created=false（命中既有点）时不要标记 pendingCreate：
            // 此时要编辑的是既有点，没有任何"待创建"数据需要提交。
            openDialogState(
                point.id,
                point,
                map.points[0].id === point.id,
                focus,
                created ? { positionSec: sec, baseMap: base } : undefined,
            );
        });
    }, [
        editRequest,
        tempoMap,
        snapEnabled,
        snapTempoPosition,
        baseFallbackOf,
        projectScale,
        projectScaleName,
        onEditRequestHandled,
        openDialogState,
        startInlineEdit,
    ]);

    // ── 旗帜内联编辑（双击蓝色标签 → 原地 TextBox）──
    /**
     * “双击空白处新增”的待提交点：双击只做本地创建（onChange），
     * 与随后的内联编辑合并为一次后端提交（onCommit）——保证用户
     * 只需一次撤销即可完全撤销这次“添加变化点”的编辑；
     * Esc 取消内联编辑时按对话框“取消”语义一并放弃本次新增（纯本地回退，
     * 后端从未见过该点，不产生任何撤销步）。
     */
    const pendingInlineAddRef = useRef<{
        pointId: string;
        baseMap: TempoMap | null;
    } | null>(null);

    /** 离散提交（同步后端）并清空待提交标记（任何提交都会带上待提交点）。 */
    const commitMap = useCallback(
        (next: TempoMap | null) => {
            pendingInlineAddRef.current = null;
            onCommit(next);
        },
        [onCommit],
    );

    /**
     * 解析并应用内联编辑文本。
     * - `commitNow = true`：应用并提交后端（Enter / 失焦路径）；
     * - `commitNow = false`：仅本地应用（onChange），返回应用后的 map
     *   （供“输入中直接拖动标签”路径在指针抬起时随拖拽一并提交）。
     * - 解析失败：待提交的新增点保持现状（返回当前 map 以便提交），
     *   其它点静默放弃（返回 null）。
     * - 返回 null 表示没有任何需要提交的编辑结果。
     */
    const applyInlineEdit = useCallback(
        (commitNow: boolean): TempoMap | null => {
            const id = editingPointId;
            if (!id) return null;
            const pending = pendingInlineAddRef.current;
            if (!tempoMap) {
                // 行隐藏等异常状态：回退尚未提交的新增点。
                if (pending && pending.baseMap) onChange(pending.baseMap);
                pendingInlineAddRef.current = null;
                return null;
            }
            const pointIndex = tempoMap.points.findIndex((p) => p.id === id);
            const point = pointIndex >= 0 ? tempoMap.points[pointIndex] : null;
            if (!point) {
                // 点已不存在（如已被撤销）：清空待提交状态即可。
                pendingInlineAddRef.current = null;
                return null;
            }
            const parsed = parseTempoPointText(editingText, customScalePresets);
            if (!parsed) {
                // 解析失败：若该点是本次双击新增（尚未提交后端），保持现状
                // 并返回当前 map（由调用方决定何时提交），保证新增不丢失；
                // 否则静默放弃本次编辑。
                if (pending && pending.pointId === id) {
                    if (commitNow) {
                        commitMap(tempoMap);
                        return null;
                    }
                    return tempoMap;
                }
                pendingInlineAddRef.current = null;
                return null;
            }
            // 初始点（工程基准记录）不能“跟随之前的拍号”：输入未含拍号时保持原拍号。
            if (pointIndex === 0 && !parsed.timeSignature) {
                parsed.timeSignature = point.timeSignature ?? { numerator: 4, denominator: 4 };
            }
            const next = updateTempoPoint(tempoMap, id, parsed);
            if (commitNow) {
                commitMap(next);
                return null;
            }
            onChange(next);
            return next;
        },
        [editingPointId, editingText, tempoMap, customScalePresets, onChange, commitMap],
    );

    /** 确认：解析成功则应用到变化点；解析失败静默放弃（不应用）。 */
    const commitInlineEdit = useCallback(() => {
        const id = editingPointId;
        if (!id || inlineEditLockRef.current) return;
        inlineEditLockRef.current = true;
        setEditingPointId(null);
        applyInlineEdit(true);
    }, [editingPointId, applyInlineEdit]);

    /** commitInlineEdit 的每帧镜像：全局捕获监听里必须取最新闭包。 */
    const commitInlineEditRef = useRef(commitInlineEdit);
    useEffect(() => {
        commitInlineEditRef.current = commitInlineEdit;
    });

    const cancelInlineEdit = useCallback(() => {
        inlineEditLockRef.current = true;
        setEditingPointId(null);
        const pending = pendingInlineAddRef.current;
        if (pending) {
            // Esc：放弃本次双击新增（后端从未收到该点，纯本地回退，无撤销步）。
            pendingInlineAddRef.current = null;
            onChange(pending.baseMap);
        }
    }, [onChange]);

    /**
     * 拖拽期间**视口变化**（滚轮滚动/缩放、键盘滚动、跨面板同步）后按最后一次指针位置
     * 重算落点。
     *
     * 【为什么需要】落点 = `指针时间 − 抓取偏移 / 当前缩放`，而"指针时间"依赖
     * 当前视口。视口变了而指针没动时若不重算，标签会停在旧落点上、与光标脱开 —— 直到
     * 用户再动一下鼠标才归位（用户报告的"拖拽中滚动/缩放导致偏移"）。滚轮滚动本身
     * **不产生任何 pointermove**，所以这条重放是唯一能让标签跟住光标的路径。
     *
     * 【为什么订阅视口总线，而不是依赖 React 的 `pxPerSec` / `scrollLeft` 属性】
     * 那两个属性都是 rAF 量化的**提交值**：小于一个量化步长的滚动根本不会让它们变化，
     * 于是重放不触发（标签与光标持续错开）；即便变化，也要等下一帧 React 渲染。而落点
     * 换算读的是 `rowRef.getBoundingClientRect()`（**DOM 实时值**）—— 触发条件与真值
     * 来源必须同源，总线在每次视口提交时**同步**广播，重放与绘制落在同一帧。
     */
    useEffect(() => {
        if (!draggingId || !subscribeViewport) return;
        return subscribeViewport((liveScrollLeft, livePxPerSec) => {
            // 视口真值先落到 ref：紧接着的重放换算读的正是它们
            // （见 `pointerSecAtClientX` 与 `viewportEndSec` 的钳制上限）。
            dragPxPerSecRef.current = livePxPerSec;
            dragScrollLeftRef.current = liveScrollLeft;
            const event = lastDragPointerRef.current;
            if (!event) return;
            dragMoveHandlerRef.current?.(event);
        });
    }, [draggingId, subscribeViewport]);

    // ── 编辑中点击外部 → 确认并退出 ────────────────────────────────
    // 时间线画布/轨道/标尺等区域会在各自的 pointerdown 处理里
    // preventDefault（选中、seek、拖拽起手等），这会取消 Chromium 的默认
    // 焦点转移 → 输入框收不到 blur → onBlur 提交永不触发（"退出逻辑被拦截"）。
    // 与轨道改名同一兜底方案（TrackList.tsx 的 window 捕获阶段监听）：
    // 编辑期间在 window 捕获阶段先于一切目标处理器判定……点击落在输入框
    // 之外即提交退出；**不 preventDefault/stopPropagation**，同一个点击仍
    // 正常落到轨道/标尺执行其本职（选中、seek、拖拽）。
    useEffect(() => {
        if (!editingPointId) return;
        const handler = (e: PointerEvent) => {
            const target = e.target as Node | null;
            if (target && inlineInputRef.current?.contains(target)) return;
            commitInlineEditRef.current();
        };
        window.addEventListener("pointerdown", handler, true);
        return () => window.removeEventListener("pointerdown", handler, true);
    }, [editingPointId]);

    /**
     * “输入状态下直接拖动标签”的意图探测。
     *
     * 判定规则：指针保持在输入框边界（含容差）以内 → 选中文字；
     * 明显越出边界 → 判定为“拖动标签”，确认编辑并从当前指针位置
     * 开始拖动（指针抬起时把“编辑 + 移动”一次性提交后端）。
     *
     * ★ 已选中字符时的处理：WebView2（Chromium）在输入框内已有选区时，
     * 按下左键拖动会启动原生“拖拽选中文本”，pointermove 会被原生拖拽
     * 吞掉、永远到不了本监听器。因此在按下时若有选区就 preventDefault
     * 阻止原生拖拽（抬起时手动恢复“点击放置光标”），并对部分内核路径
     * 仍会触发的 `dragstart` 做兜底：取消原生拖拽并直接判定为拖动标签。
     * 初始点不可拖动，始终保留普通文本选择行为。
     */
    const inlineDragArmedRef = useRef(false);

    /**
     * 指针所在的**内容时间**（秒）。行根不可用（未挂载）时返回 NaN。
     *
     * 【为什么除数取 ref 而不是渲染期捕获的 `pxPerSec`】拖拽主 effect 刻意不把
     * `pxPerSec` 放进依赖（缩放会让 effect 重挂 window 监听、中断拖拽），于是它闭包
     * 里的 `pxPerSec` 会**永久停在拖拽开始时的缩放**上。拖拽中用滚轮缩放后，同一个
     * 指针位置仍按旧缩放换算，结果整体偏一个缩放比 —— 这正是"拖拽中滚动 / 缩放
     * 导致严重偏移"。行根左缘（`rowRef.getBoundingClientRect()`）本来就是 DOM
     * 实时值，除数必须同样实时，两者才同源。
     *
     * 【声明位置】必须先于 `armInlineDrag` / `startFlagDrag`：它们的依赖数组在
     * 渲染期求值，引用后置声明的 const 会命中 TDZ。
     */
    const pointerSecAtClientX = useCallback((clientX: number): number => {
        const left = rowRef.current?.getBoundingClientRect().left;
        if (left === undefined) return Number.NaN;
        return (clientX - left) / Math.max(1e-9, dragPxPerSecRef.current);
    }, []);

    /** 判定为“拖动标签”后的统一接管：确认编辑 + 从 (clientX, clientY) 开始拖动。 */
    const armInlineDrag = useCallback(
        (point: TempoPoint, clientX: number) => {
            if (inlineDragArmedRef.current) return;
            inlineDragArmedRef.current = true;
            try {
                document.getSelection()?.removeAllRanges();
            } catch {
                // 忽略选择清除失败
            }
            // 确认编辑（仅本地应用；指针抬起时随拖拽一并提交后端，
            // 保证“编辑 + 移动”只产生一个撤销步）。
            inlineEditLockRef.current = true;
            setEditingPointId(null);
            const appliedMap = applyInlineEdit(false);
            // 【拖拽起点对准光标】进入拖拽时，把变化点放到**光标当前所在的时间**上，
            // 而不是保留"光标与标签之间的初始偏移"。
            //
            // 拖动是从输入框里"拖出去"发起的：指针先离开输入框边界（`margin` 之外）
            // 才切换到拖拽，此时光标已经离标签有几十像素。若沿用初始偏移，变化点会
            // 永远落后光标那一段距离 —— 用户看到的是"拖到哪儿都不是我指的位置"。
            //
            // 表达方式：锚点与指针时间都取光标当前时间（抓取偏移为 0）。
            const secUnderCursor = pointerSecAtClientX(clientX);
            const dragBase = appliedMap ?? tempoMap ?? { points: [point] };
            dragRef.current = {
                pointId: point.id,
                startClientX: clientX,
                startSec: Number.isFinite(secUnderCursor) ? secUnderCursor : point.positionSec,
                startPointerSec: secUnderCursor,
                startPxPerSec: dragPxPerSecRef.current,
                baseTempoMap: dragBase,
                // 与 `startFlagDrag` 同一约定：吸附网格不含被拖的点。
                snapTempoMap: removeTempoPoint(dragBase, point.id) ?? dragBase,
            };
            // 即便指针抬起时没有任何进一步移动，也要把“确认的编辑/新增”
            // 提交出去（否则仅停留在本地 Redux）。
            dragDraftRef.current = appliedMap ?? (pendingInlineAddRef.current ? tempoMap : null);
            setDraggingId(point.id);
            setSelectedId(point.id);
        },
        [applyInlineEdit, pointerSecAtClientX, tempoMap],
    );

    const startInlineDragProbe = useCallback(
        (point: TempoPoint, isFirst: boolean, e: React.PointerEvent<HTMLInputElement>) => {
            if (isFirst || e.button !== 0) return;
            const inputEl = e.currentTarget;
            const rect = inputEl.getBoundingClientRect();
            const margin = INLINE_DRAG_TO_MOVE_BOUNDARY_MARGIN_PX;
            const startClientX = e.clientX;
            const startClientY = e.clientY;
            const hadSelection = inputEl.selectionStart !== inputEl.selectionEnd;
            inlineDragArmedRef.current = false;

            const cleanup = () => {
                window.removeEventListener("pointermove", onMove);
                window.removeEventListener("pointerup", onUp);
                window.removeEventListener("pointercancel", onUp);
            };

            const onMove = (ev: PointerEvent) => {
                if (inlineDragArmedRef.current) return;
                // 智能判定：指针仍在输入框边界（含容差）内 → 选中文字；
                // 越出边界 → 拖动标签。
                const inside =
                    ev.clientX >= rect.left - margin &&
                    ev.clientX <= rect.right + margin &&
                    ev.clientY >= rect.top - margin &&
                    ev.clientY <= rect.bottom + margin;
                if (inside) return;
                armInlineDrag(point, ev.clientX);
            };

            const onUp = (ev: PointerEvent) => {
                cleanup();
                unregisterAbort();
                if (inlineDragArmedRef.current) return;
                if (!hadSelection) return;
                // 按下时因存在选区而阻止了默认行为（防止原生文本拖拽吞掉
                // pointermove），这里手动恢复“点击放置光标”：
                // 位移很小（点击）时把插入光标放到点击位置。
                const dx = ev.clientX - startClientX;
                const dy = ev.clientY - startClientY;
                if (dx * dx + dy * dy > 36) return;
                const charWidth = 6; // 与标签宽度估算一致（9px 字号）
                const idx = Math.max(
                    0,
                    Math.min(
                        inputEl.value.length,
                        Math.round((ev.clientX - rect.left - 4 + charWidth / 2) / charWidth),
                    ),
                );
                try {
                    inputEl.setSelectionRange(idx, idx);
                } catch {
                    // 忽略光标放置失败
                }
            };

            // 失焦取消：切屏期间 pointerup/pointercancel 不送达本窗口，blur
            // 只做监听清理（不合成点击/拖拽语义；文本框状态由输入框自身持有）。
            let aborted = false;
            const unregisterAbort = registerDragAbort(() => {
                if (aborted) return;
                aborted = true;
                cleanup();
                unregisterAbort(); // 一次性事件：用完即注销，避免集合积累
            });

            window.addEventListener("pointermove", onMove);
            window.addEventListener("pointerup", onUp);
            window.addEventListener("pointercancel", onUp);
        },
        [armInlineDrag],
    );

    /**
     * 右键输入框 → 打开“速度映射变化点”编辑窗口：
     * 对话框初值继承自输入框中的参数（解析失败时回退为变化点当前值）。
     * 输入框关闭后由对话框的“确定”一次性提交（与输入编辑合并为
     * 一个撤销步）。
     */
    const openDialogFromInlineEdit = useCallback(() => {
        const id = editingPointId;
        if (!id || !tempoMap) return;
        const point = tempoMap.points.find((p) => p.id === id);
        if (!point) return;
        const parsed = parseTempoPointText(editingText, customScalePresets);
        const dialogPoint: TempoPoint = parsed
            ? {
                  ...point,
                  bpm: parsed.bpm,
                  timeSignature: parsed.timeSignature,
                  scale: parsed.scale,
              }
            : point;
        // 关闭输入框（不触发 blur 提交）；待提交状态保留，确认时一并提交。
        inlineEditLockRef.current = true;
        setEditingPointId(null);
        openDialogState(id, dialogPoint, tempoMap.points[0].id === id, null);
    }, [editingPointId, editingText, tempoMap, customScalePresets, openDialogState]);

    // ── 双击空白处：本地创建“继承前一个标签”的变化点并进入内联编辑 ──
    // 新变化点继承该位置生效的 BPM，拍号与音阶均为“跟随”（即 createTempoPointAt
    // 的默认语义：timeSignature: null、scale: null）；创建先只写入本地 Redux，
    // 待内联编辑确认（Enter / 失焦）时一次性提交后端 —— 添加与编辑合并为
    // 一个撤销步；Esc 取消时放弃本次新增。
    const handleRowDoubleClick = useCallback(
        (e: React.MouseEvent<HTMLDivElement>) => {
            // 行本身位于被 translateX(-scrollLeft) 平移的内容层内：
            // getBoundingClientRect().left 已包含滚动位移，直接相减即为
            // 内容坐标 x；若再额外加 scrollLeft 会重复计滚动，
            // 使新建点位置随滚动偏移（视图越靠右偏离越大）。
            const bounds = e.currentTarget.getBoundingClientRect();
            let sec = Math.max(0, (e.clientX - bounds.left) / Math.max(1e-9, pxPerSec));
            const base = tempoMap ?? null;
            const mapFallback = baseFallbackOf(base);
            // "拖动时切换吸附"同样作用于双击创建：修饰键取反吸附总开关。
            const effSnap = computeEffectiveSnap(snapEnabled, isModifierActive(noSnapKb, e));
            if (effSnap) {
                sec = snapTempoPosition(sec, effSnap, base, mapFallback.bpm);
            }
            const { map, point, created } = createTempoPointAt(base, sec, mapFallback, {
                projectScale: projectScale ?? undefined,
                projectScaleName,
            });
            // 与已有过近点（< 1e-6s）冲突时放弃本次双击：此时不存在可创建
            // 的新点，直接编辑既有点应由点击既有点自身的路径发起。
            if (!created) return;
            // 上一次双击的新增点若尚未提交，先合并提交（保持其存在），
            // 否则其“待提交”状态会被本次覆盖而无法单独取消。
            if (pendingInlineAddRef.current && tempoMap) {
                commitMap(tempoMap);
            }
            // 仅本地创建；随后进入该新标签的输入编辑状态。
            onChange(map);
            pendingInlineAddRef.current = { pointId: point.id, baseMap: base };
            startInlineEdit(point);
        },
        // eslint-disable-next-line react-hooks/exhaustive-deps -- noSnapKb 为 Redux 派生绑定对象，加入依赖会改变回调重建时机（既有 memo 模式）
        [
            tempoMap,
            pxPerSec,
            snapEnabled,
            snapTempoPosition,
            baseFallbackOf,
            projectScale,
            projectScaleName,
            onChange,
            commitMap,
            startInlineEdit,
        ],
    );

    // ── 拖拽移动变化点 ──
    const startFlagDrag = useCallback(
        (point: TempoPoint, isFirst: boolean, e: React.PointerEvent) => {
            // 数位笔 / 触摸不拖 tempo 标志：标志 ~15px 高，零阈值按下即拖。
            if (shouldSuppressHoverSideEffects(e.nativeEvent)) return;
            if (isFirst || e.button !== 0) return;
            e.preventDefault();
            e.stopPropagation();
            try {
                (e.currentTarget as HTMLElement).setPointerCapture?.(e.pointerId);
            } catch {
                // ignore
            }
            const baseTempoMap = tempoMap ?? { points: [point] };
            dragRef.current = {
                pointId: point.id,
                startClientX: e.clientX,
                startSec: point.positionSec,
                startPointerSec: pointerSecAtClientX(e.clientX),
                startPxPerSec: dragPxPerSecRef.current,
                baseTempoMap,
                // 吸附网格用**移除本点**后的地图（见 `snapTempoPosition.gridTempoMap`）：
                // 被拖的点不参与自己要落位的网格，否则它会把自己的段原点带进候选集，
                // 使"本该有的网格线"（如 1.0s）消失。快照仍在按下时固定，避免网格
                // 随标签实时漂移。
                snapTempoMap: removeTempoPoint(baseTempoMap, point.id) ?? baseTempoMap,
            };
            beginSnapGesture();
            setDraggingId(point.id);
            setSelectedId(point.id);
        },
        [pointerSecAtClientX, tempoMap],
    );

    useEffect(() => {
        if (!draggingId) return;
        // 拖拽主 effect 不依赖 tempoMap（经 dragTempoMapRef 读取）：拖拽每帧
        // onChange(draft) 都会更新 map，若作为依赖会让 effect 每帧卸载/重挂
        // window 监听与 abort 注册。“map 被外部清空”的取消逻辑由下方独立
        // 的小 effect 承担。
        if (!dragTempoMapRef.current) return;
        const handleMove = (e: PointerEvent) => {
            // 记下最近一次指针事件：视口在拖拽期间被改变（滚轮滚动/缩放）时要按它重放
            // （见下方"视口变化即重放"的 effect），否则标签会与光标脱开。
            lastDragPointerRef.current = e;
            const drag = dragRef.current;
            const liveMap = dragTempoMapRef.current;
            if (!drag || !liveMap) return;
            // 【落点 = 锚点跟随光标，抓取偏移按**屏幕像素**恒定】见 `startPointerSec`
            // 的说明：偏移恒定 ⇒ 标签始终贴在光标下的同一处，缩放不会把它越拉越远；
            // 而"光标时间"读的是行根的 DOM 实时位置 ⇒ 滚动/缩放后（含重放）都成立。
            const pointerSecNow = pointerSecAtClientX(e.clientX);
            if (!Number.isFinite(pointerSecNow)) return;
            // 【拖拽启动阈值】指针未越过阈值前**不改变**变化点。
            //
            // 双击标签进入编辑时，第一下点击的按下与抬起之间几乎总会有 1-2px 抖动；
            // 此前任何位移都会立刻进入"拖拽"并应用吸附，于是变化点被挪到最近的吸附位
            // —— 双击后输入框出现在**被挪动过**的位置，看起来"输入框偏移了"，而且
            // 挪到哪里取决于相邻变化点（它们决定吸附候选集），正好对应"和前一个
            // 变化点标签是否接近有关"。
            //
            // 判据用**指针的屏幕位移**（与缩放、滚动都无关），越过阈值才开闸；开闸后
            // 落点完全由光标决定（不再累加位移），因此不存在"按旧尺子解释起点"的问题。
            if (resolveTempoDragOffsetPx(e.clientX - drag.startClientX) === 0) return;
            const rawSec = Math.max(
                0,
                drag.startSec +
                    anchoredDeltaSec({
                        anchorSec: drag.startSec,
                        startPointerSec: drag.startPointerSec,
                        startPxPerSec: drag.startPxPerSec,
                        pointerSec: pointerSecNow,
                        pxPerSec: dragPxPerSecRef.current,
                    }),
            );
            // 吸附网格必须使用拖拽开始时的 Tempo Map 快照：变化点自身移动会改变
            // 其后的网格原点/BPM，若用实时 tempoMap 计算吸附，会使网格跟着标签移动，
            // 造成“刚脱离吸附又被自己拉回”的一顿一顿效果。
            const mapFallback = baseFallbackOf(drag.baseTempoMap);
            let sec = rawSec;
            // "拖动时切换吸附"：修饰键把吸附总开关临时取反（开→关 / 关→开）。
            const effectiveSnap = computeEffectiveSnap(snapEnabled, isModifierActive(noSnapKb, e));
            if (effectiveSnap) {
                sec = snapTempoPosition(rawSec, effectiveSnap, drag.baseTempoMap, mapFallback.bpm, {
                    originSec: drag.startSec,
                    manageHighlight: true,
                    gridTempoMap: drag.snapTempoMap,
                    // 起点作为**冻结候选**：允许精确拖回原位（它已不在网格上）。
                    extraCandidates: [{ sec: drag.startSec, kind: "grid", priority: 10 }],
                });
            } else {
                // 修饰键临时关闭吸附时必须显式清除高亮：否则此前帧发布的
                // 吸附竖线会冻结在画面上，直到 mouseup 才消失。
                clearSnapHighlights(SNAP_HIGHLIGHT_GROUP);
            }
            // 不与其它点重叠、不越过相邻点：用相邻点钳制实现
            // （最小间距按工程 BPM 折算 1/16 拍）。
            // 快速拖拽若跨越相邻点，点数组会乱序（updateTempoPoint 虽会
            // 防御性重排，但 UI 上点会互相穿插），钳制是正确行为。
            const minGapSec = 60 / Math.max(1, mapFallback.bpm) / 16;
            // 末点的上限不能再取 projectSec：它由 clips 末尾派生
            // （getDynamicProjectSec 对空工程返回 1 秒），拿它当速度标记的位置
            // 上限，会把标记一把钳到工程开头、且此后再也拖不动。速度标记属于
            // 时间轴本身，与 clip 分布无关，因此上限取"工程末尾与当前视口末尾"
            // 的较大者——保证标记始终落在用户看得见、够得着的范围内。
            const viewportEndSec =
                (dragScrollLeftRef.current + Math.max(0, dragViewportWidthRef.current)) /
                Math.max(1e-9, dragPxPerSecRef.current);
            sec = clampTempoPointSec({
                points: liveMap.points,
                pointId: drag.pointId,
                desiredSec: sec,
                minGapSec,
                maxSec: Math.max(projectSec, viewportEndSec),
            });
            const draft = updateTempoPoint(liveMap, drag.pointId, { positionSec: sec });
            dragDraftRef.current = draft;
            onChange(draft);
        };
        const handleUp = () => {
            unregisterAbort(); // 收尾第一步注销失焦守卫（幂等防双触发）
            const draft = dragDraftRef.current;
            dragRef.current = null;
            dragDraftRef.current = null;
            endSnapGesture();
            // 拖拽结束：清除吸附竖线高亮（endSnapGesture 深度归零亦会兜底）。
            clearSnapHighlights(SNAP_HIGHLIGHT_GROUP);
            setDraggingId(null);
            if (draft) commitMap(draft);
        };
        // 失焦取消：切屏期间 pointerup/pointercancel 不送达本窗口，blur 时
        // 走与 handleUp 完全相同的收尾（提交已拖到的位置，防止标签卡在
        // 拖拽态 / 吸附高亮冻结）。
        const unregisterAbort = registerDragAbort(handleUp);
        dragMoveHandlerRef.current = handleMove;
        window.addEventListener("pointermove", handleMove);
        window.addEventListener("pointerup", handleUp);
        window.addEventListener("pointercancel", handleUp);
        return () => {
            unregisterAbort();
            dragMoveHandlerRef.current = null;
            window.removeEventListener("pointermove", handleMove);
            window.removeEventListener("pointerup", handleUp);
            window.removeEventListener("pointercancel", handleUp);
        };
    }, [
        draggingId,
        snapEnabled,
        noSnapKb,
        snapTempoPosition,
        baseFallbackOf,
        onChange,
        commitMap,
        projectSec,
        // 引用恒稳定（useCallback([])：pxPerSec 经 dragPxPerSecRef 读取），
        // 加入不会引起监听重挂。
        pointerSecAtClientX,
    ]);

    // 拖拽进行中 Tempo Map 被外部清空（撤销/远程同步等）的兜底：独立小
    // effect 只在“清空”时收尾，避免把 tempoMap 放进拖拽主 effect 的依赖。
    useEffect(() => {
        if (tempoMap || !draggingId) return;
        if (dragRef.current) {
            dragRef.current = null;
            dragDraftRef.current = null;
            endSnapGesture();
            clearSnapHighlights(SNAP_HIGHLIGHT_GROUP);
            setDraggingId(null);
        }
    }, [tempoMap, draggingId]);

    useEffect(
        () => () => {
            if (dragRef.current) {
                dragRef.current = null;
                endSnapGesture();
            }
        },
        [],
    );

    // ── 可见性计算 ──
    const visibleState = useMemo(() => {
        if (!visibleRow || !tempoMap) return null;
        const bufferPx = Math.max(120, viewportWidth * 0.3);
        const leftPx = scrollLeft - bufferPx;
        const rightPx = scrollLeft + viewportWidth + bufferPx;
        const flags: Array<{ point: TempoPoint; left: number; isFirst: boolean; index: number }> =
            [];
        for (let i = 0; i < tempoMap.points.length; i += 1) {
            const left = tempoMap.points[i].positionSec * pxPerSec;
            if (left >= leftPx - 220 && left <= rightPx + 220) {
                flags.push({ point: tempoMap.points[i], left, isFirst: i === 0, index: i });
            }
        }
        const segments = tempoMapSegments(tempoMap, projectSec);
        // 段内参数不再以重复文字展示（由变化点旗帜 + 视口左侧悬浮标签承担）。
        return { flags, segments };
    }, [visibleRow, tempoMap, pxPerSec, scrollLeft, viewportWidth, projectSec]);

    const segmentsForBoundaries = visibleState?.segments ?? [];
    const segmentBoundaries = segmentsForBoundaries.map((seg) => seg.startSec * pxPerSec);

    const closeDialog = () => {
        // 从内联输入打开的对话框被取消时：待提交的新增点（双击新增）
        // 若仍未提交，按“点击别处确认新增”的语义提交，保持前后端一致。
        if (pendingInlineAddRef.current && tempoMap) {
            commitMap(tempoMap);
        }
        setDialogState(null);
    };

    const confirmDialog = (patch: {
        bpm: number;
        timeSignature: { numerator: number; denominator: number } | null;
        scale: TempoMapScaleData | null;
    }) => {
        const st = dialogStateRef.current;
        if (!st?.pointId) {
            setDialogState(null);
            return;
        }
        const pointId = st.pointId;
        // 初始点即工程基准记录，不能“跟随之前的拍号”：防御性保持显式拍号。
        if (st.isFirst && !patch.timeSignature) {
            patch.timeSignature = {
                numerator: Math.max(1, Math.min(32, Math.round(fallback.beatsPerBar || 4))),
                denominator: clampDenominator(fallback.denominator ?? 4),
            };
        }
        // 暂存的新建点：此刻一次性创建并应用表单值（取消则不产生任何数据）。
        if (st.pendingCreate && st.pendingPositionSec != null) {
            const base = st.pendingBaseMap ?? null;
            const mapFallback = baseFallbackOf(base);
            const { map, point: effectivePoint } = createTempoPointAt(
                base,
                st.pendingPositionSec,
                mapFallback,
                {
                    projectScale: projectScale ?? undefined,
                    projectScaleName,
                },
            );
            // created=false（创建被拒，返回既有点）时表单值应落到既有点上。
            commitMap(updateTempoPoint(map, effectivePoint.id, patch));
            setDialogState(null);
            return;
        }
        if (!tempoMap) {
            setDialogState(null);
            return;
        }
        commitMap(updateTempoPoint(tempoMap, pointId, patch));
        setDialogState(null);
    };

    const deleteDialogPoint = () => {
        const st = dialogStateRef.current;
        if (!st?.pointId) return;
        // 暂存的新建点尚未提交：直接关闭即可。
        if (st.pendingCreate) {
            setDialogState(null);
            setSelectedId(null);
            return;
        }
        if (!tempoMap) return;
        commitMap(removeTempoPoint(tempoMap, st.pointId));
        setDialogState(null);
        setSelectedId(null);
    };

    /** “跟随之前的音阶”选项展示的上一变化点音阶标签（初始点之前的音阶即工程音阶）。 */
    const previousScaleLabelFor = useCallback(
        (positionSec: number): string => {
            const prev = previousScaleAtSec(tempoMap, positionSec, projectScale ?? undefined);
            return scaleLikeLabel(prev, projectScaleName) ?? "—";
        },
        [tempoMap, projectScale, projectScaleName],
    );

    /** 某位置“之前”生效的拍号（用于“跟随之前的拍号”展示/解析；初始点之前即工程基准记录）。 */
    const previousTimeSignatureFor = useCallback(
        (positionSec: number): { numerator: number; denominator: number } => {
            if (positionSec <= 1e-9) {
                return {
                    numerator: Math.max(1, Math.min(32, Math.round(fallbackBeatsPerBar || 4))),
                    denominator: clampDenominator(fallbackDenominator ?? 4),
                };
            }
            if (!tempoMap || tempoMap.points.length === 0) {
                return {
                    numerator: Math.max(1, Math.min(32, Math.round(fallbackBeatsPerBar || 4))),
                    denominator: clampDenominator(fallbackDenominator ?? 4),
                };
            }
            const idx = tempoMap.points.findIndex((p) => p.positionSec >= positionSec - 1e-6);
            // 新点位于最后一个点之后时 findIndex 返回 -1：此时“之前的拍号”
            // 是末点的生效值 —— 原实现 Math.max(0, -2)=0 会把末段拍号误显示
            // 为第一个点的拍号。
            const prevIndex = idx === -1 ? tempoMap.points.length - 1 : Math.max(0, idx - 1);
            return effectiveTimeSignatureAt(tempoMap, prevIndex);
        },
        [tempoMap, fallbackBeatsPerBar, fallbackDenominator],
    );

    const previousTimeSignatureLabelFor = useCallback(
        (positionSec: number): string => formatTimeSignature(previousTimeSignatureFor(positionSec)),
        [previousTimeSignatureFor],
    );

    /**
     * 时刻格式化上下文：主/副单位 + 计时参数（含 Tempo Map）。
     *
     * 变化点位置是**绝对时刻**，因此走 `formatPositionText`（感知 Tempo Map），
     * 而不是时长口径 —— 两者不可互换，见 `timeValueText` 文件头的口径表。
     */
    const positionFormatCtx = useMemo<TimeValueFormatContext>(
        () => ({ ...timeContext, primaryTimeUnit: primaryUnit, secondaryTimeUnit: secondaryUnit }),
        [timeContext, primaryUnit, secondaryUnit],
    );

    /**
     * 变化点旗帜的自定义悬浮提示（项目统一 ToolTip 样式，data-tooltip + AppTooltip）：
     * 位置按用户主/副时间单位显示；拍号/音阶为“跟随”时展示实际生效值。
     */
    const buildFlagTooltip = useCallback(
        (pointIndex: number): string => {
            if (!tempoMap) return "";
            const point = tempoMap.points[pointIndex];
            const positionLine = formatPositionText(point.positionSec, positionFormatCtx);
            const sig = effectiveTimeSignatureAt(tempoMap, pointIndex);
            const effScale = effectiveScaleAtSec(
                tempoMap,
                point.positionSec,
                projectScale ?? undefined,
            );
            const effScaleLabel = scaleLikeLabel(effScale, projectScaleName) ?? "—";
            // 冒号/空格的语系差异由 `common_label_value` 模板决定，不在代码里写死。
            const line = (label: string, value: string) =>
                formatTemplate(t("common_label_value"), { label, value });
            return [
                line(t("tempo_map_tooltip_position"), positionLine),
                line(t("tempo_map_tooltip_bpm"), formatTempoBpm(point.bpm)),
                line(t("tempo_map_tooltip_time_signature"), formatTimeSignature(sig)),
                line(t("tempo_map_tooltip_scale"), effScaleLabel),
            ].join("\n");
        },
        [tempoMap, positionFormatCtx, projectScale, projectScaleName, t],
    );

    /**
     * 变化点富提示内容（结构化四行）。
     *
     * 与 `buildFlagTooltip` 的纯文本版同源同数据；这里给 React 节点是为了在拖拽
     * 期间**逐帧**发布（见下方 effect）—— 富内容经事件总线直接刷新气泡，不依赖
     * 元素属性变更被观察到，因此拖动中"位置"一行会实时跟着走。
     */
    const buildFlagTooltipContent = useCallback(
        (pointIndex: number): React.ReactNode => {
            if (!tempoMap) return null;
            const point = tempoMap.points[pointIndex];
            if (!point) return null;
            const positionLine = formatPositionText(point.positionSec, positionFormatCtx);
            const sig = effectiveTimeSignatureAt(tempoMap, pointIndex);
            const effScale = effectiveScaleAtSec(
                tempoMap,
                point.positionSec,
                projectScale ?? undefined,
            );
            const effScaleLabel = scaleLikeLabel(effScale, projectScaleName) ?? "—";
            const rows: Array<[string, string]> = [
                [t("tempo_map_tooltip_position"), positionLine],
                [t("tempo_map_tooltip_bpm"), formatTempoBpm(point.bpm)],
                [t("tempo_map_tooltip_time_signature"), formatTimeSignature(sig)],
                [t("tempo_map_tooltip_scale"), effScaleLabel],
            ];
            return (
                <div className="flex flex-col gap-[2px]">
                    {rows.map(([label, value]) => (
                        <div key={label} className="flex gap-2">
                            <span className="opacity-70">{label}</span>
                            <span className="font-medium">{value}</span>
                        </div>
                    ))}
                </div>
            );
        },
        [tempoMap, positionFormatCtx, projectScale, projectScaleName, t],
    );

    /**
     * 交互中的变化点 id：拖拽优先于悬停。
     *
     * 它是"实时提示"与"抑制标尺提示"两条链路的共同输入。
     */
    const activeFlagId = draggingId ?? hoveredFlagId;

    /**
     * 逐帧发布富提示。
     *
     * 依赖里带 `tempoMap`：拖拽每帧都会写新地图（`onChange(draft)`），因此内容
     * （尤其"位置"一行）逐帧刷新。发布是副作用而非渲染状态，不引起额外渲染。
     */
    useEffect(() => {
        if (!activeFlagId) return;
        const element = flagElementsRef.current.get(activeFlagId) ?? null;
        if (!element) return;
        const index = tempoMap?.points.findIndex((point) => point.id === activeFlagId) ?? -1;
        if (index < 0) return;
        publishFadeRichTooltip(element, buildFlagTooltipContent(index));
    }, [activeFlagId, tempoMap, buildFlagTooltipContent]);

    /** 交互状态上报（抑制时间标尺自己的悬浮提示）。 */
    useEffect(() => {
        onTempoInteractionChange?.(activeFlagId !== null);
    }, [activeFlagId, onTempoInteractionChange]);
    useEffect(() => {
        // 卸载时确保标尺提示恢复（组件被移除后没有机会再上报）。
        return () => onTempoInteractionChange?.(false);
    }, [onTempoInteractionChange]);

    /** 标签的内联输入框（输入编辑状态）。 */
    const renderInlineInput = (point: TempoPoint, isFirst: boolean) => (
        <input
            ref={setInlineInputElement}
            autoFocus
            value={editingText}
            onChange={(e: React.ChangeEvent<HTMLInputElement>) => setEditingText(e.target.value)}
            onFocus={(e) => e.target.select()}
            onKeyDown={(e: React.KeyboardEvent<HTMLInputElement>) => {
                e.stopPropagation();
                if (e.key === "Enter") {
                    e.preventDefault();
                    commitInlineEdit();
                } else if (e.key === "Escape") {
                    e.preventDefault();
                    cancelInlineEdit();
                }
            }}
            onBlur={commitInlineEdit}
            onPointerDown={(e) => {
                e.stopPropagation();
                if (isFirst || e.button !== 0) return;
                // 已有选中字符时，阻止 WebView2 的原生
                // “拖拽选中文本”（否则 pointermove 会被
                // 原生拖拽吞掉，拖拽判定失效）。
                const inputEl = e.currentTarget;
                if (inputEl.selectionStart !== inputEl.selectionEnd) {
                    e.preventDefault();
                }
                // 指针越出输入框边界时判定为“拖动标签”：
                // 确认编辑并从当前指针位置开始拖拽该标签。
                startInlineDragProbe(point, isFirst, e);
            }}
            onDragStart={(e) => {
                // 兜底：部分内核路径仍会触发原生文本拖拽的
                // dragstart —— 取消原生拖拽并直接判定为
                // “拖动标签”（确认编辑 + 开始拖拽）。
                if (isFirst) return;
                e.preventDefault();
                armInlineDrag(point, e.clientX);
            }}
            onMouseDown={(e) => e.stopPropagation()}
            onContextMenu={(e) => {
                // 右键输入框 → 打开“速度映射变化点”编辑窗口
                // （参数继承自输入框内容，确认后一步撤销）。
                e.preventDefault();
                e.stopPropagation();
                openDialogFromInlineEdit();
            }}
            onDoubleClick={(e) => e.stopPropagation()}
            className="text-qt-3xs leading-[11px] font-medium rounded-[2px] outline-hidden border-none"
            style={{
                backgroundColor: "var(--qt-panel)",
                color: "var(--qt-text)",
                width: Math.max(40, editingText.length * 6 + 18),
                padding: "0 4px",
                height: 15,
                boxShadow: "inset 0 0 0 1px color-mix(in srgb, var(--qt-border) 70%, transparent)",
            }}
        />
    );

    // 行隐藏（无 Tempo Map 数据）时对话框仍必须能打开：
    // “新建第一个变化点”是暂存模式，此时 map 尚未提交，行仍处于隐藏状态。
    if (!visibleRow) {
        return dialogState ? (
            <TempoPointDialog
                key={dialogState.seq}
                open
                point={dialogState.point}
                isFirst={dialogState.isFirst}
                previousTimeSignatureLabel={
                    dialogState.point
                        ? previousTimeSignatureLabelFor(dialogState.point.positionSec)
                        : "—"
                }
                previousTimeSignature={
                    dialogState.point
                        ? previousTimeSignatureFor(dialogState.point.positionSec)
                        : { numerator: 4, denominator: 4 }
                }
                previousScaleLabel={
                    dialogState.point ? previousScaleLabelFor(dialogState.point.positionSec) : "—"
                }
                customScalePresets={customScalePresets}
                focus={dialogState.focus}
                t={t}
                onCancel={closeDialog}
                onConfirm={confirmDialog}
                onDelete={deleteDialogPoint}
            />
        ) : null;
    }

    return (
        <div
            ref={rowRef}
            className="absolute left-0 select-none"
            style={{
                top: 48,
                height: TEMPO_ROW_HEIGHT_PX + 4,
                paddingTop: 4,
                // 行位于被 translateX(-scrollLeft) 平移的内容层内：`left-0 right-0`
                // 的宽度只等于视口宽度（内容坐标 0..viewportWidth），水平滚动后
                // 视口右侧区域不在行的命中范围内，双击“新增变化点”会失效
                // （事件落到标尺上并误移动播放头）—— 显式撑到视口右缘 + 标签余量。
                // 注意不要用 projectSec * pxPerSec（高倍缩放时可达数亿像素，
                // 浏览器布局开销巨大）；右侧只需覆盖可见区域即可。
                width: scrollLeft + viewportWidth + 400,
            }}
            onDoubleClick={handleRowDoubleClick}
        >
            {/* 与时间标尺的分隔横线由 TimeRuler 在标尺盒内渲染（视口固定宽度，不随缩放伸缩）。 */}
            {visibleState ? (
                <div className="absolute inset-0" style={{ top: 4 }}>
                    {/* 段分隔标记 */}
                    {segmentBoundaries.map((left, index) => (
                        <div
                            key={`b_${index}_${left}`}
                            className="absolute top-0 bottom-0 w-px"
                            style={{ left, backgroundColor: "var(--qt-border)", opacity: 0.9 }}
                        />
                    ))}
                    {/* 变化点旗帜 */}
                    {visibleState.flags.map(({ point, left, isFirst, index }) => {
                        const inlineEditing = editingPointId === point.id;
                        const sigText = point.timeSignature
                            ? formatTimeSignature(point.timeSignature)
                            : null;
                        const scaleText = tempoPointScaleShortLabel(point.scale);
                        const tooltipText = buildFlagTooltip(index);
                        // 旗帜完全滚出画面左侧时（悬浮标签双击进入编辑），
                        // 输入框改在视口左侧显示（即悬浮标签的位置）。
                        const flagFullyOffscreen =
                            left + tempoFlagLabelWidthPx(tempoPointFlagLabel(point)) < scrollLeft;

                        return (
                            <div
                                key={point.id}
                                className="absolute top-0 bottom-0 flex items-center group select-none"
                                style={{
                                    left,
                                    cursor: isFirst
                                        ? "pointer"
                                        : draggingId === point.id
                                          ? "grabbing"
                                          : "grab",
                                }}
                                ref={(element) => setFlagElement(point.id, element)}
                                // 提示必须挂在**收到指针的那个元素**上，且与富内容注册
                                // （`setFlagElement`）是同一个元素：悬停时指针落在这一层，
                                // 拖拽时 `pointerdown` 也在这一层。曾经字符串挂在内部标签、
                                // 富内容挂在外层，于是悬停走纯文本、拖拽走富文本 —— 同一个
                                // 提示在两种状态下排版不同（用户报告的"样式不一致"）。
                                data-tooltip={tooltipText}
                                onMouseEnter={() => setHoveredFlagId(point.id)}
                                onMouseLeave={() =>
                                    setHoveredFlagId((current) =>
                                        current === point.id ? null : current,
                                    )
                                }
                                // 指针在旗帜上移动时不再让时间标尺计算悬浮时间：
                                // 两层提示叠在一起既看不清也互相遮挡（与
                                // `onTempoInteractionChange` 是同一目的的两道保险，
                                // 这一道在 React 事件层即时生效）。
                                onMouseMove={(e) => e.stopPropagation()}
                                onPointerDown={(e) => startFlagDrag(point, isFirst, e)}
                                onDoubleClick={(e) => {
                                    e.stopPropagation();
                                    startInlineEdit(point);
                                }}
                                onClick={(e) => {
                                    e.stopPropagation();
                                    setSelectedId(point.id);
                                }}
                                onContextMenu={(e) => {
                                    // 右键标签 → 直接弹出“速度映射变化点”编辑窗口
                                    // （不再显示时间标尺的右键上下文菜单）。
                                    e.preventDefault();
                                    e.stopPropagation();
                                    openDialogState(point.id, point, isFirst, null);
                                }}
                            >
                                <div
                                    className="w-px h-full shrink-0"
                                    style={{ backgroundColor: "var(--qt-highlight)" }}
                                />
                                {inlineEditing && !flagFullyOffscreen
                                    ? renderInlineInput(point, isFirst)
                                    : null}
                                {!inlineEditing ? (
                                    <div
                                        className="px-1 rounded-[2px] text-qt-3xs leading-[11px] whitespace-nowrap font-medium"
                                        style={{
                                            backgroundColor: "var(--qt-panel)",
                                            color: "var(--qt-text)",
                                            boxShadow:
                                                "inset 0 0 0 1px color-mix(in srgb, var(--qt-border) 70%, transparent)",
                                            opacity: draggingId === point.id ? 1 : 0.92,
                                            outline:
                                                selectedId === point.id
                                                    ? "1px solid var(--qt-highlight)"
                                                    : "none",
                                            outlineOffset: 1,
                                        }}
                                    >
                                        {formatTempoBpm(point.bpm)}
                                        {sigText ? (
                                            <span className="opacity-85"> {sigText}</span>
                                        ) : null}
                                        {scaleText ? (
                                            <span className="opacity-85"> - {scaleText}</span>
                                        ) : null}
                                    </div>
                                ) : null}
                            </div>
                        );
                    })}
                    {/* 悬浮标签双击进入编辑：旗帜在画面外时，输入框显示在视口左侧
                        （与悬浮标签同一位置，覆盖其上方）。 */}
                    {(() => {
                        const offscreenFlag = visibleState.flags.find((f) => {
                            if (editingPointId !== f.point.id) return false;
                            return (
                                f.left + tempoFlagLabelWidthPx(tempoPointFlagLabel(f.point)) <
                                scrollLeft
                            );
                        });
                        if (!offscreenFlag) return null;
                        return (
                            <div
                                className="absolute top-0 bottom-0 flex items-center"
                                style={{ left: scrollLeft + 2, zIndex: 26 }}
                            >
                                {renderInlineInput(offscreenFlag.point, offscreenFlag.isFirst)}
                            </div>
                        );
                    })()}
                </div>
            ) : null}

            {dialogState ? (
                <TempoPointDialog
                    key={dialogState.seq}
                    open
                    point={dialogState.point}
                    isFirst={dialogState.isFirst}
                    previousTimeSignatureLabel={
                        dialogState.point
                            ? previousTimeSignatureLabelFor(dialogState.point.positionSec)
                            : "—"
                    }
                    previousTimeSignature={
                        dialogState.point
                            ? previousTimeSignatureFor(dialogState.point.positionSec)
                            : { numerator: 4, denominator: 4 }
                    }
                    previousScaleLabel={
                        dialogState.point
                            ? previousScaleLabelFor(dialogState.point.positionSec)
                            : "—"
                    }
                    customScalePresets={customScalePresets}
                    focus={dialogState.focus}
                    t={t}
                    onCancel={closeDialog}
                    onConfirm={confirmDialog}
                    onDelete={deleteDialogPoint}
                />
            ) : null}
        </div>
    );
};
