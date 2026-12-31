/**
 * 参数编辑器的「弹出展示参数」读数浮层：两枚气泡共用一个 portal 层。
 *
 * 【为什么必须 portal + fixed】此前指针读数住在 sticky 视口层内，而那个层
 * overflow: hidden（裁线正好在标尺下缘）；气泡底边对齐指针、向上展开，
 * 指针靠近画布顶边时上半截就被裁掉 —— z-index 再高也越不出裁切容器。
 * 把它挂到 menuPortalContainer()（.radix-themes，保住 --qt-* 令牌）并以
 * position: fixed 定位到视口坐标，就能完整盖过标尺且不被任何滚动视口裁切。
 *
 * axis 读数原先住在左轴列内；为让两枚读数共享一套坐标与层级，一并收进这里。
 * 读数文本 / 格式、开关、isMenuDismissOpen 清空逻辑均保持原样。
 */
import React from "react";
import { createPortal } from "react-dom";

import { menuPortalContainer } from "../../../../ui/portalContainer";
import { READOUT_OVERLAY_CLASS, viewportReadoutTransform } from "../../shared/readoutOverlay";
import { VibratoPresetGlyph } from "../../vibrato/VibratoPresetGlyph";
import { findVibratoPreset } from "../../../../features/vibrato/vibratoPresetList";
import {
    depthForParam,
    depthUnitLabelKey,
    formatNumber,
    vibratoPresetLabel,
} from "../../vibrato/vibratoDialogLogic";

/* eslint-disable @typescript-eslint/no-explicit-any -- 与面板 i18n 的 Translate 类型保持一致 */

/** 指针读数载荷（与面板模型同形，不含容器 rect）。 */
export interface PointerReadoutAnchor {
    readonly clientX: number;
    readonly clientY: number;
    readonly value: number;
    readonly displayText?: string;
}

/** 颤音拖拽 HUD 载荷（与面板模型同形，不含容器 rect）。 */
export interface VibratoDragHudAnchor {
    readonly presetId: string;
    readonly depthCents: number;
    readonly rateHz: number;
    readonly adjusted: boolean;
    readonly clientX: number;
    readonly clientY: number;
}

/** 左轴读数载荷（与面板模型同形，不含容器 rect）。 */
export interface AxisValuePreviewAnchor {
    readonly clientX: number;
    readonly clientY: number;
    readonly text: string;
}

export interface ParamReadoutOverlayProps {
    readonly show: boolean;
    readonly pointerPreview: PointerReadoutAnchor | null;
    readonly vibratoDragHud: VibratoDragHudAnchor | null;
    readonly axisPreview: AxisValuePreviewAnchor | null;
    readonly resolvedVibratoPresets: Parameters<typeof findVibratoPreset>[0];
    readonly editParam: Parameters<typeof depthForParam>[1];
    readonly currentParamRange: Parameters<typeof depthForParam>[2];
    readonly formatParamValuePreview: (value: number) => string;
    readonly t: (key: any) => string;
}

/** 浮层根样式：脱离滚动视口、高于面板级、低于菜单与对话框。 */
const OVERLAY_STYLE: React.CSSProperties = {
    position: "fixed",
    left: 0,
    top: 0,
    zIndex: "var(--qt-z-popover)",
    pointerEvents: "none",
};

export function ParamReadoutOverlay({
    show,
    pointerPreview,
    vibratoDragHud,
    axisPreview,
    resolvedVibratoPresets,
    editParam,
    currentParamRange,
    formatParamValuePreview,
    t,
}: ParamReadoutOverlayProps) {
    if (!show) return null;
    // 位置以值读数为准（它本就贴着指针）；只有 HUD 时（例如不产生值读数的路径）用 HUD 的位置。
    const pointerAnchor = pointerPreview ?? vibratoDragHud;
    const hudPreset = vibratoDragHud
        ? findVibratoPreset(resolvedVibratoPresets, vibratoDragHud.presetId)
        : undefined;
    const depthUnitKey = depthUnitLabelKey(editParam);

    return createPortal(
        <>
            {axisPreview ? (
                <div
                    data-hs-param-readout="axis"
                    className={READOUT_OVERLAY_CLASS}
                    style={{
                        ...OVERLAY_STYLE,
                        ...viewportReadoutTransform(axisPreview),
                        whiteSpace: "nowrap",
                    }}
                >
                    {axisPreview.text}
                </div>
            ) : null}
            {pointerAnchor ? (
                <div
                    data-hs-param-readout="pointer"
                    className={READOUT_OVERLAY_CLASS}
                    style={{
                        ...OVERLAY_STYLE,
                        ...viewportReadoutTransform(pointerAnchor),
                        whiteSpace: "nowrap",
                    }}
                >
                    {pointerPreview ? (
                        <div>
                            {pointerPreview.displayText ??
                                formatParamValuePreview(pointerPreview.value)}
                        </div>
                    ) : null}
                    {vibratoDragHud ? (
                        <div className={pointerPreview ? "mt-1" : undefined}>
                            <div className="flex items-center gap-1.5">
                                {hudPreset ? (
                                    <VibratoPresetGlyph preset={hudPreset} width={20} height={10} />
                                ) : null}
                                <span>
                                    {hudPreset ? vibratoPresetLabel(hudPreset, t) : ""}
                                </span>
                                {vibratoDragHud.adjusted ? ` · ${t("vibrato_adjusted")}` : ""}
                            </div>
                            <div className="text-qt-text-muted tabular-nums">
                                {`${formatNumber(depthForParam(vibratoDragHud.depthCents, editParam, currentParamRange))}${depthUnitKey ? ` ${t(depthUnitKey)}` : ""} · ${formatNumber(vibratoDragHud.rateHz)} ${t("vibrato_unit_hz")}`}
                            </div>
                        </div>
                    ) : null}
                </div>
            ) : null}
        </>,
        menuPortalContainer(),
    );
}
