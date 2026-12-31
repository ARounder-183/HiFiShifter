import { startPointerGesture, type GestureEndReason, type PointerGesture } from "../pointerGesture";
import { secToViewportPx } from "../../../renderKernel/timelineAxis.js";
import { clamp } from "../../../timeline";
import { isDynParam, restoreDynSentinels } from "../../paramRanges";
import { snapFrame } from "../../paramSelection";
import {
    buildPresentBitmap,
    fetchFullResCurve,
    uploadFullResCurveSegments,
} from "../../selectionEditData";
import type { ParamMorphOverlay, ParamViewSegment } from "../../types";
import type { PointerEvent as ReactPointerEvent } from "react";
import type { PointerDeps } from "../pointerDeps";
import { frontendLog } from "../../../../../services/frontendLog";

/** `handleSelectPointerDown` 作用域里的局部量。 */
type SelectLocals = {
    canvas: HTMLCanvasElement;
    existingMorph: ParamMorphOverlay[];
    pvForMorph: ParamViewSegment;
};

/** 本分支所需的全部上下文。 */
type Deps = Pick<
    PointerDeps,
    | "applyMorphOverlayPreview"
    | "axisFromRefs"
    | "buildMorphDense"
    | "bumpRefreshToken"
    | "clearActivePointerGestureEnd"
    | "createFineAdjustedPointerState"
    | "disposeFineAdjustedPointerState"
    | "editParam"
    | "ensureLiveEditBase"
    | "getFineAdjustedPointerPosition"
    | "liveEditActiveRef"
    | "liveEditOverrideRef"
    | "morphDragRef"
    | "morphModifierDownRef"
    | "morphOverlayRef"
    | "onParamCommitSucceeded"
    | "onParamValuePreviewChange"
    | "paramValuePopupEnabled"
    | "paramViewRef"
    | "pointerFrame"
    | "pointerValue"
    | "rootTrackId"
    | "setActivePointerGestureEnd"
    | "setCanvasCursor"
    | "setMorphOverlay"
    | "setParamView"
    | "valueToY"
    | "viewSizeRef"
> &
    SelectLocals;

/**
 * 处理形变覆盖层控制点上的指针按下。
 *
 * @param deps hook 作用域 + 局部量的上下文。
 * @param e 触发本次手势的指针事件。
 * @returns `true` = 已消费、调用方应停止；`false` = 未消费，调用方继续。
 */
export function handleMorphPointerDown(
    deps: Deps,
    e: ReactPointerEvent<HTMLCanvasElement>,
): boolean {
    const {
        applyMorphOverlayPreview,
        axisFromRefs,
        buildMorphDense,
        bumpRefreshToken,
        canvas,
        clearActivePointerGestureEnd,
        createFineAdjustedPointerState,
        disposeFineAdjustedPointerState,
        editParam,
        ensureLiveEditBase,
        existingMorph,
        getFineAdjustedPointerPosition,
        liveEditActiveRef,
        liveEditOverrideRef,
        morphDragRef,
        morphModifierDownRef,
        morphOverlayRef,
        onParamCommitSucceeded,
        onParamValuePreviewChange,
        paramValuePopupEnabled,
        paramViewRef,
        pointerFrame,
        pointerValue,
        pvForMorph,
        rootTrackId,
        setActivePointerGestureEnd,
        setCanvasCursor,
        setMorphOverlay,
        setParamView,
        valueToY,
        viewSizeRef,
    } = deps;

    const rect = canvas.getBoundingClientRect();
    const h = Math.max(1, rect.height || viewSizeRef.current.h || 1);
    const fp = Math.max(1e-6, pvForMorph.framePeriodMs);
    const stride = Math.max(1, pvForMorph.stride);
    // 多选区：控制线每段一条，命中取距离最近的一个控制点
    let hit: {
        overlayIndex: number;
        point: ParamMorphOverlay["points"][number];
    } | null = null;
    let hitDistance = Number.POSITIVE_INFINITY;
    for (let i = 0; i < existingMorph.length; i += 1) {
        for (const point of existingMorph[i].points) {
            const sec = (point.frame * fp) / 1000;
            const x = secToViewportPx(axisFromRefs(), sec);
            const mapped = editParam === "pitch" ? point.value + 0.5 : point.value;
            const y = valueToY(editParam, mapped, h);
            const dx = Math.abs(e.clientX - rect.left - x);
            const dy = Math.abs(e.clientY - rect.top - y);
            if (dx > 8 || dy > 8) continue;
            const distance = dx + dy;
            if (distance < hitDistance) {
                hitDistance = distance;
                hit = { overlayIndex: i, point };
            }
        }
    }

    if (hit && e.button === 0) {
        e.preventDefault();
        morphDragRef.current = {
            pointerId: e.pointerId,
            overlayIndex: hit.overlayIndex,
            pointKind: hit.point.kind,
        };
        setCanvasCursor("grabbing");
        ensureLiveEditBase(pvForMorph);
        if (liveEditActiveRef) liveEditActiveRef.current = true;
        const finePointerState = createFineAdjustedPointerState(
            e.nativeEvent,
            e.currentTarget as HTMLCanvasElement,
        );

        if (paramValuePopupEnabled) {
            onParamValuePreviewChange?.({
                clientX: e.clientX,
                clientY: e.clientY,
                value: hit.point.value,
            });
        }

        // 预览重算合帧到下一渲染帧（与拉伸 / 选区拖拽的
        // schedulePreview 同一模式）：pointermove 在高刷鼠标 / pen
        // 上可达数百 Hz，而 setMorphOverlay（整面板重渲）与
        // applyMorphOverlayPreview（每条 overlay 一次 buildMorphDense）
        // 逐事件执行纯属浪费。ref 同步保持逐事件（下一次 move 与
        // onUp 都要读到最新控制点），只有 React 状态 / live 预览 /
        // 浮窗延后到 rAF。
        let previewRafId: number | null = null;
        let pendingOverlays: ParamMorphOverlay[] | null = null;
        let pendingPopup: {
            clientX: number;
            clientY: number;
            value: number;
        } | null = null;
        /** 按下时的控制线：取消时必须恢复，否则下一次拖动从半截形状开始。 */
        const overlaysAtPress = existingMorph.map((overlay) => ({
            ...overlay,
            points: overlay.points.map((point) => ({ ...point })),
        }));
        /** 预览会就地改写 paramView.edit；取消时用它把曲线还原成按下前的值。 */
        const viewAtPress: ParamViewSegment = {
            ...pvForMorph,
            edit: pvForMorph.edit.slice(),
        };
        const flushPreview = () => {
            previewRafId = null;
            if (pendingOverlays != null) {
                const overlays = pendingOverlays;
                pendingOverlays = null;
                setMorphOverlay(overlays);
                applyMorphOverlayPreview(overlays);
            }
            if (pendingPopup != null) {
                onParamValuePreviewChange?.(pendingPopup);
                pendingPopup = null;
            }
        };

        /** 手势句柄（onMove 需要主动收尾，见 pan 分支的同名字段）。 */
        let gesture: PointerGesture | null = null;
        const onMove = (ev: globalThis.PointerEvent) => {
            if ((ev.buttons & 1) !== 1) {
                gesture?.end("up", ev);
                return;
            }
            const drag = morphDragRef.current;
            const overlayNow = morphOverlayRef.current;
            const pvNow = paramViewRef.current;
            if (!drag || drag.pointerId !== e.pointerId || !overlayNow || !pvNow) {
                return;
            }
            const target = overlayNow[drag.overlayIndex];
            if (!target) return;
            const adjusted = getFineAdjustedPointerPosition(finePointerState, ev);

            const nextPoints = target.points.map((pt) => {
                if (pt.kind !== drag.pointKind) return pt;
                const newValue = pointerValue(adjusted.clientY);
                if (pt.kind === "left" || pt.kind === "right") {
                    return { ...pt, value: newValue };
                }
                const rawFrame = Math.max(0, snapFrame(pointerFrame(adjusted.clientX)));
                const clampedFrame = clamp(
                    rawFrame,
                    target.selectionStartFrame,
                    target.selectionEndFrame,
                );
                return {
                    ...pt,
                    frame: clampedFrame,
                    value: newValue,
                };
            });

            // 只替换被拖动的那条控制线（其余段的控制线保持不动）
            const nextOverlays: ParamMorphOverlay[] = overlayNow.map((overlay, index) =>
                index === drag.overlayIndex ? { ...overlay, points: nextPoints } : overlay,
            );
            morphOverlayRef.current = nextOverlays;
            pendingOverlays = nextOverlays;

            if (paramValuePopupEnabled) {
                const movedPoint = nextPoints.find((pt) => pt.kind === drag.pointKind);
                pendingPopup = {
                    clientX: ev.clientX,
                    clientY: ev.clientY,
                    value: movedPoint?.value ?? pointerValue(adjusted.clientY),
                };
            }

            if (previewRafId == null) {
                previewRafId = requestAnimationFrame(flushPreview);
            }
        };

        const onEnd = (reason: GestureEndReason) => {
            const drag = morphDragRef.current;
            const overlayNow = morphOverlayRef.current;
            const pvNow = paramViewRef.current;
            morphDragRef.current = null;
            disposeFineAdjustedPointerState(finePointerState);
            if (reason === "cancel") {
                // OS 取消（pointercancel / 失焦登记的 cancel）：手势不可信 ——
                // **回滚**而不是提交，与自由绘制 / 块拖拽 / 选区平移的 cancel
                // 分支同一语义：挂起的预览帧不冲刷、live 覆盖层丢弃，曲线
                // 回到按下时的真实值。
                if (previewRafId != null) {
                    cancelAnimationFrame(previewRafId);
                    previewRafId = null;
                }
                pendingOverlays = null;
                pendingPopup = null;
                liveEditOverrideRef.current = null;
                if (liveEditActiveRef) liveEditActiveRef.current = false;
                // 取消不能只清 live 覆盖层：onMove 已把 morphOverlayRef 改成
                // 拖动后的控制线，下一次按下会接着这条半截形状继续形变。
                morphOverlayRef.current = overlaysAtPress;
                setMorphOverlay(overlaysAtPress);
                setParamView(viewAtPress);
                bumpRefreshToken();
                if (paramValuePopupEnabled) onParamValuePreviewChange?.(null);
                setCanvasCursor("default");
                return;
            }
            // 最后一次 move 的预览若还在 rAF 队列里，必须在提交前
            // 同步冲刷：提交读 overlayNow / live 层，漏冲刷会把
            // 末段位移丢掉（与选区拖拽"松手即取消"不同——这里
            // 提交数据就来自挂起的预览状态）。
            if (previewRafId != null) {
                cancelAnimationFrame(previewRafId);
                flushPreview();
            }

            if (!drag || !overlayNow || !pvNow || !rootTrackId) {
                // 早退同样必须复位 liveEdit（否则曲线刷新被永久搁置，
                // 与右键拖拽路径的处理一致）。
                if (liveEditActiveRef) liveEditActiveRef.current = false;
                setCanvasCursor("default");
                return;
            }

            // 每段各自的控制线 → 逐段 dense；整次提交一个撤销点。
            // 预览用 pv 步距采样（dense[k] ↔ startFrame + k×stride）；
            // 提交必须回源到 stride=1 的真实曲线。否则低缩放下只会把
            // 降采样值按线性插值展开 —— 采样间隔内的曲线细节已被显示
            // 数据丢掉，"读-变换-写回"会永久覆盖它们。
            const previewPacked = overlayNow.map((overlay) => ({
                packed: buildMorphDense(overlay, stride),
            }));

            const nextEdit = pvNow.edit.slice();
            const pvStepUp = Math.max(1, Math.floor(pvNow.stride));
            for (const { packed } of previewPacked) {
                for (let i = 0; i < packed.dense.length; i += 1) {
                    const frame = packed.startFrame + i * stride;
                    const globalIdx = Math.round((frame - pvNow.startFrame) / pvStepUp);
                    if (globalIdx >= 0 && globalIdx < nextEdit.length) {
                        nextEdit[globalIdx] = packed.dense[i];
                    }
                }
            }
            setParamView({ ...pvNow, edit: nextEdit });

            void (async () => {
                try {
                    const segments = await Promise.all(
                        overlayNow.map(async (overlay) => {
                            const startFrame = overlay.selectionStartFrame;
                            const endFrame = overlay.selectionEndFrame;
                            const fullRes = await fetchFullResCurve({
                                trackId: rootTrackId,
                                param: editParam,
                                startFrame,
                                endFrame,
                                forceAuthority: true,
                                withSentinel: isDynParam(editParam),
                                withEdited: true,
                            });
                            const baselineAt = (frame: number) => {
                                const index = frame - fullRes.startFrame;
                                return index >= 0 && index < fullRes.values.length
                                    ? fullRes.values[index]
                                    : 0;
                            };
                            const packed = buildMorphDense(overlay, 1, baselineAt);
                            const present = buildPresentBitmap({
                                startFrame: packed.startFrame,
                                values: packed.dense,
                                sourceAt: baselineAt,
                                editedAt: (frame) => {
                                    const index = frame - fullRes.startFrame;
                                    return index >= 0 && index < (fullRes.edited?.length ?? 0)
                                        ? fullRes.edited?.[index] === true
                                        : undefined;
                                },
                                sentinelAt: (frame) => {
                                    const index = frame - fullRes.startFrame;
                                    return index >= 0 && index < (fullRes.sentinel?.length ?? 0)
                                        ? fullRes.sentinel?.[index] === true
                                        : undefined;
                                },
                            });
                            if (isDynParam(editParam)) {
                                restoreDynSentinels(packed.dense, fullRes.sentinel);
                            }
                            return {
                                startFrame: packed.startFrame,
                                values: packed.dense,
                                present,
                            };
                        }),
                    );
                    await uploadFullResCurveSegments({
                        trackId: rootTrackId,
                        param: editParam,
                        segments,
                    });
                    // 提交成功：保留覆盖层让波形继续显示提交值，等
                    // 提交之后取的响度快照到达再撤下（消除松手闪屏）。
                    onParamCommitSucceeded();
                } catch (err) {
                    frontendLog("error", "[pianoRoll] morph upload failed", err);
                    // IPC 失败必须撤下覆盖层，否则冻结的预览值会一直
                    // 盖在真实曲线上。
                    liveEditOverrideRef.current = null;
                } finally {
                    if (liveEditActiveRef) liveEditActiveRef.current = false;
                    bumpRefreshToken();
                }
            })();

            if (morphModifierDownRef.current) {
                // 保持调整点位置不变；baselineValues 是进入形变模式时一次性捕获的，
                // 每次拖拽提交都在同一基准线上施加"总偏移"，不重置。
                // 只有松开修饰键再重新按下时，才会调用 buildMorphOverlaysFromSelection 重置。
            } else {
                setMorphOverlay(null);
            }
            setCanvasCursor("default");
        };

        gesture = startPointerGesture({
            pointerId: e.pointerId,
            captureTarget: e.currentTarget,
            onMove,
            onEnd,
            registerEnd: setActivePointerGestureEnd,
            clearEnd: clearActivePointerGestureEnd,
        });
        return true;
    }

    return false;
}
