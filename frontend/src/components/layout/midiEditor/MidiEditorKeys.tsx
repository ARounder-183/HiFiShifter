/**
 * 左列琴键（与参数编辑器**同一套几何**）。
 *
 * # 为什么不再自绘一套
 *
 * 旧实现是 48px 宽、黑键 `#14171c` / 白键 `#d9dde5` 的硬编码色，与参数编辑器的
 * 56px 轴、跟随主题的琴键完全不像同一个应用。这里改用
 * `buildKeyboardInstances`（参数编辑器 GL 轴用的同一个纯函数）产出矩形实例，
 * 再用 Canvas2D 画出来 —— 几何逐像素同构，配色来自 `resolvePianoRollColors`。
 */

import React from "react";
import { deviceSpan } from "../../../utils/devicePixelRect";
import { createPortal } from "react-dom";

import { AppContextMenu } from "../../../ui/Menu";
import { menuPortalContainer } from "../../../ui/portalContainer";
import type { MessageKey } from "../../../i18n/messages";

import { AXIS_W } from "../pianoRoll/constants";
import { buildKeyboardInstances } from "../pianoRoll/kernel/scene/keyboardInstances";
import { normalizeCssColor, resolvePianoRollColors } from "../pianoRoll/colors";
import { parseRgbaColor } from "../timeline/runtime/timelineClipGlRenderer";
import type { MidiAuditionController } from "../../../features/midiEditor/audition";
import { isBlackKey } from "../../../features/midiEditor/types";
import { useCanvasLayer, type CanvasFrame } from "../shared/canvasLayer";
import { useNonPassiveWheel } from "../../../utils/useNonPassiveWheel";
import { buildKeyboardLabelRequests } from "../pianoRoll/kernel/scene/keyboardLabels";
import { resolveMidiEditorColors } from "./midiEditorColors";
import { midiToLabel } from "../pianoRoll/utils";
import { pitchAtY, visiblePitchBounds, yOfPitch, type MidiViewport } from "./midiViewport";
import type { MidiReadoutApi } from "./useMidiReadout";

/**
 * `Rgba`（各分量 **0..1**）→ Canvas2D 认得的 `rgba()` 字符串。
 *
 * 【为什么必须换算】`buildKeyboardInstances` 产出的是 GL 实例颜色，分量是 0..1
 * 的浮点。把它们直接拼进 `rgba(...)` 会被 CSS 当成 **0..255 的通道值**：
 * 白键 `#ffffff` 变成 `rgba(1,1,1,1)` —— 近黑。实测症状正是"琴键列一片黑、
 * 只有 C 音名和几条分隔线看得见"，与用户截图里"只剩 C3/C2"完全一致。
 */
function cssRgba(rgba: readonly [number, number, number, number]): string {
    const channel = (value: number): number =>
        Math.max(0, Math.min(255, Math.round((Number.isFinite(value) ? value : 0) * 255)));
    const alpha = Math.max(0, Math.min(1, Number.isFinite(rgba[3]) ? rgba[3] : 1));
    return (
        "rgba(" +
        String(channel(rgba[0])) +
        "," +
        String(channel(rgba[1])) +
        "," +
        String(channel(rgba[2])) +
        "," +
        String(alpha) +
        ")"
    );
}

export function MidiEditorKeys({
    isDark,
    fontFamily,
    readViewport,
    subscribePaint,
    onCenterPitch,
    onZoomPitchRange,
    onResetPitchView,
    onWheel,
    readout,
    audition,
    label,
    scaleNotes,
    t,
}: {
    isDark: boolean;
    /** 用户选择的字体族（与参数编辑器同一个来源，见 shared/canvasText）。 */
    fontFamily: string;
    readViewport: () => MidiViewport;
    subscribePaint: (listener: () => void) => () => void;
    /** 双击琴键：把该音高滚到视口中心。 */
    onCenterPitch?: (pitch: number) => void;
    /** 右键菜单：把该音高附近（±6 半音）铺满视口。 */
    onZoomPitchRange?: (lowPitch: number, highPitch: number) => void;
    /** 右键菜单：复位音高视图（两个八度、以 C4 为中心）。 */
    onResetPitchView?: () => void;
    /**
     * 滚轮：**必须接**。
     *
     * 琴键列是 56px 的独立画布，不在卷帘的滚动容器里 —— 滚轮事件不会冒泡到那里。
     * 旧实现完全没挂监听，于是“在琴键上滚动什么都不发生”。语义由六表面矩阵决定：
     * 无修饰键纵向滚动、Alt 纵向缩放、Shift 横向滚动、Ctrl 横向缩放。
     */
    onWheel?: (event: WheelEvent) => void;
    /** 读数层：指针在琴键上移动时给出该行的**音名**（「弹出展示参数」开关内）。 */
    readout?: MidiReadoutApi;
    /**
     * 试听控制器（面板级）。
     *
     * 琴键**没有通道**（`channel = null`）：它不参与通道掩码过滤，但必须听
     * 试听开关 / 增益 / 音色 —— 否则"关掉试听点琴键还会响"。
     */
    audition: MidiAuditionController;
    /** 无障碍标签（含键盘操作说明）。 */
    label?: string;
    /**
     * 要画的音级集合（0..11）；空数组 = 不高亮。
     *
     * 【取值口径】琴键列没有时间轴，只能表达"一处"的音阶。调用方给的是**视口
     * 中心**那一秒生效的音级集合（见 `MidiEditorArea` 的 `keysScaleNotes`）：
     * 它随视野变化，而不是随播放头逐帧变化 —— 后者会让这列 128 个键每帧重画。
     */
    scaleNotes?: readonly number[];
    /** i18n 文案（右键菜单）。 */
    /**
     * 文案函数（**必填**）。
     *
     * 【为什么必填】它曾经是可选的，于是右键菜单里的三项各挂了一个英文兜底字面量
     * （`?? "Zoom to pitch"`）—— 在中文/日文/韩文界面里那三项永远是英文，
     * 而且五套词典里没有任何一条对应文案。必填之后"漏传"在编译期就报错。
     */
    t: (key: MessageKey) => string;
}) {
    /** 键盘试听的焦点音高（↑/↓ 移动、Enter 发声；见 C9）。 */
    const focusedPitchRef = React.useRef(60);
    /**
     * 琴键列是否持有键盘焦点。
     *
     * 【为什么是 ref + 重绘】焦点是"画布上多一条带子"，不是"面板要重渲染"。
     * 走 React state 会让整块面板在 Tab 进出时协调一次，而这条带子只需要一次重绘。
     */
    const keyboardFocusRef = React.useRef(false);
    const colors = React.useMemo(() => resolvePianoRollColors(isDark), [isDark]);
    const editorColors = React.useMemo(() => resolveMidiEditorColors(isDark), [isDark]);
    const [menu, setMenu] = React.useState<{ x: number; y: number; pitch: number } | null>(null);

    const paint = React.useCallback(
        (frame: CanvasFrame) => {
            const { ctx, width, height, dpr } = frame;
            /*
             * 【可见音高范围必须用**自己的 rect**】旧实现拿 readViewport() 的
             * viewportHeightPx 算 bounds，只把本画布的 height 用于 y 投影。镜像高度
             * 塌成 1 时 bounds 只剩 1–2 个音高 ⇒ 只画 1–2 个琴键（落在列顶），
             * 而 C 音名标签用的是本画布高度，照常画在正确位置 ——
             * 用户看到的就是"只剩 C3 / C2 两个蓝色音名"。
             * 现在整条投影链只认这一个 height，两者不可能再分叉。
             */
            const view: MidiViewport = { ...readViewport(), viewportHeightPx: height };
            const bounds = visiblePitchBounds(view);
            const instances = buildKeyboardInstances({
                view: {
                    center: (bounds.low + bounds.high) / 2,
                    span: Math.max(1, bounds.high - bounds.low),
                },
                absMin: 0,
                absMax: 127,
                heightPx: height,
                axisWidthPx: width,
                dpr,
                // 与参数编辑器同一投影语义：valueToY(p) 是音高 p 所在行的**上缘**。
                valueToY: (midi) => yOfPitch(view, midi),
                isBlackKey,
                whiteKeyRgba: parseRgbaColor(normalizeCssColor(colors.whiteKey)),
                blackKeyRgba: parseRgbaColor(normalizeCssColor(colors.blackKey)),
                blackKeyGradientRgba: parseRgbaColor(normalizeCssColor(colors.blackKeyGradient)),
                cSeparatorRgba: parseRgbaColor(normalizeCssColor(colors.cSeparator)),
                keySeparatorRgba: parseRgbaColor(normalizeCssColor(colors.keySeparator)),
                axisBorderRgba: parseRgbaColor(normalizeCssColor(colors.axisBorder)),
            });
            for (const item of instances) {
                ctx.fillStyle = cssRgba(item.rgba);
                const x = deviceSpan(item.x, item.w, dpr);
                const y = deviceSpan(item.y, item.h, dpr);
                ctx.fillRect(x.left, y.left, x.width, y.width);
            }

            /*
             * 音阶行高亮：与卷帘的 scaleRowBand 同一个色值、同一条投影。
             *
             * 【为什么画在琴键之后、标签之前】它必须在黑键 / 白键底色之上才看得见，
             * 又必须压在音名下面 —— 否则音名会被一条半透明色带蒙住。
             */
            if (scaleNotes && scaleNotes.length > 0) {
                const pitchClasses = new Set(
                    scaleNotes.map((pitch) => ((Math.round(pitch) % 12) + 12) % 12),
                );
                ctx.fillStyle = editorColors.scaleRowBand;
                for (let pitch = bounds.low; pitch <= bounds.high; pitch += 1) {
                    if (!pitchClasses.has(((pitch % 12) + 12) % 12)) continue;
                    const y = deviceSpan(yOfPitch(view, pitch), view.rowHeightPx, dpr);
                    ctx.fillRect(0, y.left, width, y.width);
                }
            }

            /*
             * 键盘焦点行：Tab 进来之后，↑/↓ 移动的就是这一行。
             *
             * 【为什么画在音名之前】带子要压在琴键底色与音阶带之上、音名之下 ——
             * 否则音名会被一条半透明色带蒙住（与音阶带同一条理由）。
             */
            if (keyboardFocusRef.current) {
                const row = yOfPitch(view, focusedPitchRef.current);
                ctx.fillStyle = editorColors.keyboardFocusRow;
                const y = deviceSpan(row, Math.max(1, view.rowHeightPx), dpr);
                ctx.fillRect(0, y.left, width, y.width);
            }

            /*
             * 音名标签：**与参数编辑器同一个生成器**（白键、黑键、C 强调色）。
             *
             * 旧实现只标 C（`LABEL_PITCHES`），而参数编辑器给每个键都写音名 —— 两个面板
             * 并排时"两架钢琴长得不一样"。规则现在只有一份（keyboardLabels.ts）。
             */
            const labels = buildKeyboardLabelRequests({
                lowPitch: bounds.low,
                highPitch: bounds.high,
                heightPx: height,
                valueToY: (pitch) => yOfPitch(view, pitch),
                fontFamily,
                colors: {
                    whiteKeyLabel: parseRgbaColor(normalizeCssColor(colors.whiteKeyLabel)),
                    blackKeyLabel: parseRgbaColor(normalizeCssColor(colors.blackKeyLabel)),
                    cLabel: parseRgbaColor(normalizeCssColor(colors.cLabel)),
                },
            });
            for (const label of labels) {
                ctx.font = label.fontKey;
                ctx.textBaseline = label.baseline ?? "alphabetic";
                ctx.textAlign = label.align ?? "left";
                ctx.fillStyle = cssRgba(label.rgba);
                ctx.fillText(label.text, label.x, label.y);
            }
        },
        [
            colors,
            editorColors.keyboardFocusRow,
            editorColors.scaleRowBand,
            fontFamily,
            readViewport,
            scaleNotes,
        ],
    );

    /*
     * 琴键列的重绘由**它自己依赖的那几个值**决定。
     *
     * 【为什么不是"每次提交都画"】它挂在卷帘左侧，选中一个音符、拖动一次、改一次
     * 悬停都会让父组件重渲染 —— 旧实现用无依赖的 `useLayoutEffect` 重画 128 个键，
     * 于是在输入框里敲一个字也会重画整列。它真正依赖的只有：主题色、字体、音阶。
     */
    const { canvasRef, repaint } = useCanvasLayer({
        data: null,
        paint,
        subscribe: subscribePaint,
        deps: [
            colors,
            editorColors.keyboardFocusRow,
            editorColors.scaleRowBand,
            fontFamily,
            scaleNotes,
        ],
    });

    /*
     * 非被动滚轮监听：React 的合成 wheel 在 root 上是 passive，preventDefault 无效。
     *
     * 【为什么改成共享挂载器】旧实现每次渲染都摘一次、挂一次监听（依赖数组里有
     * `onWheel`，而它每次渲染都是新闭包）—— 与全仓其余滚轮控件分叉成两套写法。
     * 现在用 `useNonPassiveWheel`（内部经 ref 转发 handler，因此只挂一次），
     * 并用一个回调 ref 把画布同时交给 `useCanvasLayer` 与它。
     */
    const onWheelRef = React.useRef(onWheel);
    React.useEffect(() => {
        onWheelRef.current = onWheel;
    });
    const attachWheel = useNonPassiveWheel<HTMLCanvasElement>((event) => {
        onWheelRef.current?.(event);
    });
    const setCanvas = React.useCallback(
        (element: HTMLCanvasElement | null) => {
            canvasRef.current = element;
            attachWheel(element);
        },
        [attachWheel, canvasRef],
    );

    /*
     * 试听：按下发声、按住拖动换音、抬起 / 离开 / 失焦停止。
     *
     * 五条收尾路径与 usePianoRollAxisInteractions 的第 1 段同构 —— 少任何一条都会
     * 出现"按着琴键 Alt+Tab 切走，回来发现那个音一直在响"。
     */
    React.useEffect(() => {
        const canvas = canvasRef.current;
        if (!canvas) return;
        let pointerDown = false;
        let activePitch: number | null = null;

        const pitchAt = (clientY: number): number => {
            const rect = canvas.getBoundingClientRect();
            const view: MidiViewport = {
                ...readViewport(),
                viewportHeightPx: Math.max(1, Math.round(rect.height)),
            };
            return Math.max(0, Math.min(127, Math.floor(pitchAtY(view, clientY - rect.top))));
        };
        const playIfChanged = (pitch: number) => {
            if (pitch === activePitch) return;
            if (activePitch !== null) audition.stop(activePitch);
            activePitch = pitch;
            audition.start(pitch, 100, null);
        };
        const stop = () => {
            if (activePitch === null) return;
            audition.stop(activePitch);
            activePitch = null;
        };

        const onPointerDown = (event: PointerEvent) => {
            if (event.button !== 0) return;
            pointerDown = true;
            playIfChanged(pitchAt(event.clientY));
        };
        const onPointerMove = (event: PointerEvent) => {
            if (!pointerDown) return;
            playIfChanged(pitchAt(event.clientY));
        };
        const onPointerUp = () => {
            pointerDown = false;
            stop();
        };
        const onPointerLeave = () => {
            /*
             * 【必须复位 pointerDown】只在离开时停音、却不复位按下状态，
             * 会让"按下 → 移出琴键 → 松手 → 回到琴键移动"继续发声：
             * pointerup 挂在 window 上会收到松手，但 pointermove 回到画布时
             * pointerDown 仍是 true。离开即视为一次手势结束。
             */
            pointerDown = false;
            stop();
        };
        const onDoubleClick = (event: MouseEvent) => {
            if (!onCenterPitch) return;
            // 双击是"把这一行移到中间"，不是"再弹一下"：先把试听停掉。
            stop();
            onCenterPitch(pitchAt(event.clientY));
        };

        canvas.addEventListener("pointerdown", onPointerDown);
        canvas.addEventListener("pointermove", onPointerMove);
        window.addEventListener("pointerup", onPointerUp);
        canvas.addEventListener("pointerleave", onPointerLeave);
        canvas.addEventListener("pointercancel", onPointerUp);
        window.addEventListener("blur", onPointerUp);
        canvas.addEventListener("dblclick", onDoubleClick);
        const onContextMenu = (event: MouseEvent) => {
            event.preventDefault();
            event.stopPropagation();
            setMenu({ x: event.clientX, y: event.clientY, pitch: pitchAt(event.clientY) });
        };
        canvas.addEventListener("contextmenu", onContextMenu);
        return () => {
            canvas.removeEventListener("pointerdown", onPointerDown);
            canvas.removeEventListener("pointermove", onPointerMove);
            window.removeEventListener("pointerup", onPointerUp);
            canvas.removeEventListener("pointerleave", onPointerLeave);
            canvas.removeEventListener("pointercancel", onPointerUp);
            window.removeEventListener("blur", onPointerUp);
            canvas.removeEventListener("dblclick", onDoubleClick);
            canvas.removeEventListener("contextmenu", onContextMenu);
            stop();
        };
    }, [audition, canvasRef, onCenterPitch, readViewport]);

    /*
     * 轴列悬停读数（与参数编辑器 `editParam === "pitch"` 分支**同一个** `midiToLabel`）。
     *
     * 只给音名、不给音分：左轴本来就是按琴键分行画出来的，"E4+12" 并不指向某个键，
     * 反而会被误读成另一个音。
     */
    React.useEffect(() => {
        const canvas = canvasRef.current;
        // 关掉「弹出展示参数」时不注册监听：每次移动做一次 getBoundingClientRect
        // 再加一次 getBoundingClientRect（pitchUnder 内部）是纯浪费。
        if (!canvas || !readout || !readout.enabled) return;
        const pitchUnder = (clientY: number): number => {
            const rect = canvas.getBoundingClientRect();
            const view: MidiViewport = {
                ...readViewport(),
                viewportHeightPx: Math.max(1, Math.round(rect.height)),
            };
            return Math.max(0, Math.min(127, Math.floor(pitchAtY(view, clientY - rect.top))));
        };
        const show = (event: PointerEvent) => {
            const pitch = pitchUnder(event.clientY);
            focusedPitchRef.current = pitch;
            // 锚点是**指针**（与参数编辑器同一契约），不是琴键列右缘。
            readout.showAxis(
                { clientX: event.clientX, clientY: event.clientY },
                midiToLabel(pitch),
            );
        };
        const onLeave = () => readout.hideAxis();
        canvas.addEventListener("pointerenter", show);
        canvas.addEventListener("pointermove", show);
        canvas.addEventListener("pointerleave", onLeave);
        return () => {
            canvas.removeEventListener("pointerenter", show);
            canvas.removeEventListener("pointermove", show);
            canvas.removeEventListener("pointerleave", onLeave);
            readout.hideAxis();
        };
    }, [canvasRef, readout, readViewport]);

    /*
     * 键盘可达（C9）：琴键列此前只能用鼠标点。`↑/↓` 移动试听焦点、`Enter` 发声，
     * 读数气泡同步显示当前音名。焦点音高单独记在 ref 里 —— 它不该触发重渲染，
     * 也不该在鼠标移开后丢失。
     */
    React.useEffect(() => {
        const canvas = canvasRef.current;
        if (!canvas) return;
        const announce = () => {
            const pitch = focusedPitchRef.current;
            const rect = canvas.getBoundingClientRect();
            const view: MidiViewport = {
                ...readViewport(),
                viewportHeightPx: Math.max(1, Math.round(rect.height)),
            };
            const y = rect.top + yOfPitch(view, pitch) + Math.max(1, view.rowHeightPx) / 2;
            // 键盘路径没有真实指针：合成一个"列右缘 / 焦点行"的锚点，
            // 让气泡落在琴键列旁边而不是凭空出现在某个鼠标位置上。
            readout?.showAxis({ clientX: rect.right, clientY: y }, midiToLabel(pitch));
        };
        const onKeyDown = (event: KeyboardEvent) => {
            if (event.key === "ArrowUp" || event.key === "ArrowDown") {
                // 键盘接管：这时才点亮"停在哪一行"（见 onPointerDown 的说明）。
                keyboardFocusRef.current = true;
                const delta = event.key === "ArrowUp" ? 1 : -1;
                focusedPitchRef.current = Math.max(
                    0,
                    Math.min(127, focusedPitchRef.current + delta),
                );
                audition.stopAll();
                audition.start(focusedPitchRef.current, 100, null);
                announce();
                event.preventDefault();
                return;
            }
            if (event.key === "Enter" || event.key === " ") {
                keyboardFocusRef.current = true;
                audition.stopAll();
                audition.start(focusedPitchRef.current, 100, null);
                announce();
                event.preventDefault();
            }
        };
        const onBlur = () => {
            keyboardFocusRef.current = false;
            readout?.hideAxis();
            repaint();
        };
        /*
         * **焦点属于键盘，不属于鼠标。**
         *
         * 那条带子的语义是"↑/↓ 现在停在哪一行"。它此前挂在 `focus` 上 ——
         * 而 Chromium 在 `mousedown` 时就会给可聚焦元素发 focus，于是**点一下
         * 琴键**（只是想听个音）也会在 128 行里留下一条高亮带，而且它不会自己消失。
         *
         * 现在只有真的用键盘时才点亮：方向键 / Enter 里置 true，指针一按下就置
         * false。"这一列有焦点"由 `:focus-visible` 的焦点环回答（鼠标点击不会
         * 触发它），两者分工不重叠。
         */
        const onPointerDown = () => {
            if (!keyboardFocusRef.current) return;
            keyboardFocusRef.current = false;
            repaint();
        };
        canvas.addEventListener("keydown", onKeyDown);
        canvas.addEventListener("blur", onBlur);
        canvas.addEventListener("pointerdown", onPointerDown);
        return () => {
            canvas.removeEventListener("keydown", onKeyDown);
            canvas.removeEventListener("blur", onBlur);
            canvas.removeEventListener("pointerdown", onPointerDown);
        };
    }, [audition, canvasRef, readout, readViewport, repaint]);

    return (
        <>
            {/*
             * 【为什么不加 `outline-none`】焦点环由 index.css 的
             * `[data-hs-midi-keys]:focus-visible` 给出（内嵌，跟随用户强调色）。
             * 在这里关掉它，等于让"Tab 到琴键列"完全没有视觉凭据。
             */}
            <canvas
                ref={setCanvas}
                data-hs-midi-keys
                tabIndex={0}
                className="absolute inset-0 h-full w-full"
                style={{ width: AXIS_W, height: "100%" }}
                aria-label={label}
            />
            {menu
                ? createPortal(
                      <AppContextMenu
                          x={menu.x}
                          y={menu.y}
                          ariaLabel={t("midi_keys_menu")}
                          items={[
                              {
                                  key: "zoom-pitch",
                                  label: t("midi_keys_zoom_to_pitch"),
                                  onSelect: () => {
                                      onZoomPitchRange?.(menu.pitch - 6, menu.pitch + 6);
                                      setMenu(null);
                                  },
                              },
                              {
                                  key: "center-pitch",
                                  label: t("midi_keys_center_pitch"),
                                  onSelect: () => {
                                      onCenterPitch?.(menu.pitch);
                                      setMenu(null);
                                  },
                              },
                              {
                                  key: "reset-pitch-view",
                                  label: t("midi_keys_reset_pitch_view"),
                                  onSelect: () => {
                                      onResetPitchView?.();
                                      setMenu(null);
                                  },
                              },
                          ]}
                          onClose={() => setMenu(null)}
                      />,
                      menuPortalContainer(),
                  )
                : null}
        </>
    );
}
