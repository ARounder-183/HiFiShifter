/**
 * useTimelineEventHandlers — 全局自定义事件监听
 *
 * 从 TimelinePanel.tsx 拆分而来，负责：
 * - hifi:timelineEditOp（时间轴编辑操作唯一入口：copy/cut/paste/pasteTracks/
 *   split/delete/normalize/group/ungroup/cycleTake/selectAll/deselect ——
 *   由全局路由 focusRouting.resolveEditOpRoute 按活动编辑表面定向派发，
 *   事件名即契约，消费者不再自行判断焦点）
 * - hifi:nudgePlayhead（播放头微移）
 * - hifi:selectAdjacentTrack（上/下切换当前轨道；换轨只改轨道焦点，不带
 *   `applySelectedClip` 恢复后端记住的 clip 选中，见该监听内的说明）
 * - hifi:zoomTimelineFocus（聚焦缩放）
 * - context menu dismiss（pointerdown 外部关闭）
 * - hifi:focusCursor（滚动到播放头中心；粘贴后的聚焦由
 *   pendingPlayheadRevealSec + TimelinePanel useLayoutEffect 驱动）
 *
 * 【视口来源必须模式无关】
 * 本模块的缩放与聚焦都要「读当前视口 + 写横向滚动」。渲染内核模式下旧滚动容器
 * 不挂载（`scrollRef.current === null`），因此统一经 `TimelineViewportAccess`：
 * 读走 `getScrollLeft/getViewportWidth`，写走 `setScrollLeft`（两种模式通用）；
 * 只有「缩放落地」需要区分模式（旧模式必须先提交 React state 重排内容宽度，
 * 内核模式可一次原子提交）。
 */
import { useEffect } from "react";
import { flushSync } from "react-dom";
import type { AppDispatch, RootState } from "../../../../app/store";
import { useAppStore } from "../../../../app/hooks";
import {
    cycleClipTakesRemote,
    removeClipsRemote,
    seekPlayhead,
    selectTrackRemote,
    setPlayheadSec,
    setSelectedClip,
    setSelectedClipPreservingTrack,
} from "../../../../features/session/sessionSlice";
import { getActiveSurface } from "../../../../features/uiFocus/focusSurface";
import { resolveHorizontalWheelZoom } from "../runtime/timelineScrollRange";
import { gridStepBeats, MIN_PX_PER_SEC, MAX_PX_PER_SEC } from "../";
import { beatToSec, secToBeat } from "../../../../utils/tempoMap";
import { computeFocusCursorScrollLeft } from "../../../../utils/autoFollowScroll";
import { resolveTimelineMinPxPerSec } from "../runtime/timelineZoomBounds";
import { resolveScrollableProjectSec } from "../../../../features/session/projectBoundary";
import { resolveCaptureScrollExtentSec } from "../../../../features/capture/captureRange";
import { expandClipIdsWithGroups } from "./useGroupExpansion";
import type { TimelineViewportAccess } from "./timelineViewportAccess";

// ── Args 类型 ─────────────────────────────────────────────────
export interface UseTimelineEventHandlersArgs {
    dispatch: AppDispatch;
    sessionRef: React.MutableRefObject<RootState["session"]>;
    /**
     * 读取当前播放头（秒）。播放中必须返回与绘制同源的视觉插值值
     * （rAF 逐帧更新），不能用 33Hz 轮询的 store 滞后值——以滞后值锚定
     * 会让缩放提交时播放头跳变 δ·Δpx。未提供时回退 sessionRef。
     */
    getPlayheadSec?: () => number;
    scrollRef: React.MutableRefObject<HTMLDivElement | null>;
    /**
     * 模式无关的视口访问器（原生 scroller 或渲染内核）。
     *
     * 缩放与聚焦都需要它：内核模式下 `scrollRef.current` 为 null，直接读会在
     * 第一步就 return（表现为「快捷键缩放/聚焦无反应」）。
     */
    viewport: TimelineViewportAccess;
    trackListScrollRef: React.MutableRefObject<HTMLDivElement | null>;
    pxPerSecRef: React.MutableRefObject<number>;
    viewportWidthRef: React.MutableRefObject<number>;
    keyboardZoomPendingRef: React.MutableRefObject<{
        nextScale: number;
        nextScrollLeft: number;
    } | null>;

    // state values
    pxPerSec: number;
    setPxPerSec: React.Dispatch<React.SetStateAction<number>>;
    /** 缩放时与 pxPerSec 同帧提交的 scrollLeft state。 */
    commitScrollLeftState: React.Dispatch<React.SetStateAction<number>>;
    rowHeight: number;

    // multi-select
    setMultiSelectedClipIds: (ids: string[] | ((prev: string[]) => string[])) => void;

    // clipboard
    copyClips: (ids: string[]) => Promise<boolean>;
    cutClips: (ids: string[]) => void;

    // clip actions
    pasteClipsAtPlayhead: (mode?: "selected" | "new_tracks") => void;
    splitSelectedAtPlayhead: () => void;
    normalizeClips: (ids: string[]) => void;
    groupClips: (ids: string[]) => void;
    ungroupClips: (ids: string[]) => void;

    // context menu
    contextMenu: {
        x: number;
        y: number;
        clipId: string;
        overlappingClipIds?: string[];
    } | null;
    trackAreaMenu: {
        x: number;
        y: number;
        trackId: string;
        /** 右键点击位置对应的时间轴时间（秒），供“关闭间隙”等位置锚定操作使用。 */
        timeSec: number;
    } | null;
    setContextMenu: React.Dispatch<
        React.SetStateAction<{
            x: number;
            y: number;
            clipId: string;
            overlappingClipIds?: string[];
        } | null>
    >;
    setTrackAreaMenu: React.Dispatch<
        React.SetStateAction<{
            x: number;
            y: number;
            trackId: string;
            timeSec: number;
        } | null>
    >;

    // auto-scroll
    syncScrollLeft: (next: number) => void;
}

// ── Hook 实现 ─────────────────────────────────────────────────
export function useTimelineEventHandlers(args: UseTimelineEventHandlersArgs): void {
    const {
        dispatch,
        sessionRef,
        getPlayheadSec,
        scrollRef,
        viewport,
        trackListScrollRef,
        pxPerSecRef,
        keyboardZoomPendingRef,
        pxPerSec,
        setPxPerSec,
        commitScrollLeftState,
        rowHeight,
        setMultiSelectedClipIds,
        copyClips,
        cutClips,
        pasteClipsAtPlayhead,
        splitSelectedAtPlayhead,
        normalizeClips,
        groupClips,
        ungroupClips,
        contextMenu,
        trackAreaMenu,
        setContextMenu,
        setTrackAreaMenu,
        syncScrollLeft,
    } = args;

    // 实时 store（事件监听器内同步读取，避免闭包捕获过期选区/状态）
    const store = useAppStore();

    // ── hifi:timelineEditOp（时间轴编辑操作唯一入口）──────────
    // 全局路由（focusRouting.resolveEditOpRoute）按「活动编辑表面」把
    // clip.* 快捷键与菜单编辑操作定向派发到这里 —— 事件名即契约，本消费
    // 者信任事件、不再自行判断焦点（旧版在此重猜 activeElement / body
    // 属性，与参数编辑器侧的判断互相矛盾，正是复制/剪切/粘贴冲突的根因）。
    // 选区在处理器内实时读取 store（同步、权威）：菜单打开时机与鼠标点击
    // 选择之间可能隔着未提交的渲染，闭包里的选区是旧值，会让复制/剪切
    // 作用到过期（甚至已删除）的 Clip 上而静默失败。
    useEffect(() => {
        function onTimelineEditOp(e: Event) {
            const op = (e as CustomEvent<{ op?: string }>).detail?.op;
            if (!op) return;
            const session = store.getState().session;
            const rawSelectedIds =
                session.multiSelectedClipIds.length > 0
                    ? [...session.multiSelectedClipIds]
                    : session.selectedClipId
                      ? [session.selectedClipId]
                      : [];
            // 过滤已删除/已不存在的 Clip id：让失效选区（如删除、胶合、
            // 拆分替换 id 后的残留）不再把死 id 传给后端造成静默失败。
            const selectedIds = rawSelectedIds.filter((id) =>
                session.clips.some((clip) => clip.id === id),
            );
            const expandedIds = () =>
                expandClipIdsWithGroups(
                    selectedIds,
                    session.clips,
                    session.ignoreGrouping,
                    session.disabledGroupIds,
                );

            switch (op) {
                case "copy": {
                    if (selectedIds.length === 0) return;
                    void copyClips(expandedIds());
                    return;
                }
                case "cut": {
                    if (selectedIds.length === 0) return;
                    cutClips(expandedIds());
                    return;
                }
                case "paste": {
                    // 只粘一次。**长按重复不在这里布防**：holdRepeat 只靠
                    // keyup / blur 终止，而本事件的来源不止键盘 —— 菜单里的
                    // 「粘贴」与记事本暂存块的「插入到时间轴」都是合成派发，
                    // 根本没有键可以松。在这里无条件布防，等于给它们装上一个
                    // 永远停不下来的 50ms 定时器：点一次就无限插入。
                    // 布防归派发方（App 的键盘路径，那里确实有键按着），与
                    // edit.pasteTracks 的既有分工一致。
                    pasteClipsAtPlayhead();
                    return;
                }
                case "pasteTracks": {
                    pasteClipsAtPlayhead("new_tracks");
                    return;
                }
                case "split": {
                    splitSelectedAtPlayhead();
                    return;
                }
                case "delete": {
                    if (selectedIds.length === 0) return;
                    setMultiSelectedClipIds([]);
                    void dispatch(removeClipsRemote(selectedIds));
                    return;
                }
                case "normalize": {
                    if (selectedIds.length === 0) return;
                    normalizeClips(selectedIds);
                    return;
                }
                case "group": {
                    if (selectedIds.length < 2) return;
                    groupClips(selectedIds);
                    return;
                }
                case "ungroup": {
                    if (selectedIds.length === 0) return;
                    ungroupClips(selectedIds);
                    return;
                }
                case "cycleTake": {
                    if (selectedIds.length === 0) return;
                    void dispatch(cycleClipTakesRemote({ clipIds: selectedIds, direction: 1 }));
                    return;
                }
                case "cycleTakePrev": {
                    if (selectedIds.length === 0) return;
                    void dispatch(cycleClipTakesRemote({ clipIds: selectedIds, direction: -1 }));
                    return;
                }
                case "selectAll": {
                    const allIds = session.clips.map((clip) => clip.id);
                    setMultiSelectedClipIds(allIds);
                    dispatch(setSelectedClipPreservingTrack(allIds[0] ?? null));
                    return;
                }
                case "deselect": {
                    setMultiSelectedClipIds([]);
                    dispatch(setSelectedClip(null));
                    return;
                }
            }
        }
        window.addEventListener("hifi:timelineEditOp", onTimelineEditOp as EventListener);
        return () =>
            window.removeEventListener("hifi:timelineEditOp", onTimelineEditOp as EventListener);
    }, [
        dispatch,
        store,
        copyClips,
        cutClips,
        pasteClipsAtPlayhead,
        splitSelectedAtPlayhead,
        normalizeClips,
        groupClips,
        ungroupClips,
        setMultiSelectedClipIds,
    ]);

    // ── hifi:selectAdjacentTrack ────────────────────────────
    useEffect(() => {
        function onSelectAdjacentTrack(e: Event) {
            const direction = Math.sign(
                Number((e as CustomEvent<{ direction?: number }>).detail?.direction ?? 0),
            );
            if (!direction) return;

            const tracks = sessionRef.current.tracks;
            if (tracks.length === 0) return;

            const currentTrackId = sessionRef.current.selectedTrackId ?? tracks[0]?.id ?? null;
            if (!currentTrackId) return;

            let currentIndex = tracks.findIndex((track) => track.id === currentTrackId);
            if (currentIndex < 0) currentIndex = 0;

            const nextIndex = Math.max(0, Math.min(tracks.length - 1, currentIndex + direction));
            if (nextIndex === currentIndex) return;

            const nextTrackId = tracks[nextIndex]?.id;
            if (!nextTrackId) return;

            // `applySelectedClip: false` —— Alt+方向键的全部意图是"上/下移当前轨道"
            // （参数编辑器随之重定向），不是"恢复某条 clip 的选中"。后端的选中记忆
            // 是**全工程唯一**的（`state.rs::select_track` 只改 `selected_track_id`），
            // 恢复出来的 clip 可能属于另一条轨道；纯字符串形式会让
            // `selectTrackRemote.fulfilled` 把用户刚做的"点空白取消选中"异步复活
            // （契约见 `TimelinePanel.handleKernelSeek` 与提交 019e93ed）。
            void dispatch(selectTrackRemote({ trackId: nextTrackId, applySelectedClip: false }));

            const trackScroller = trackListScrollRef.current;

            // 时间轴侧：**走模式无关的视口访问器**。旧实现直接写原生滚动容器的
            // `scrollTop`，内核自绘滚动后 `scrollRef.current` 恒为 null——原写法会
            // 整段跳过，只能指望"轨道头滚动 → 镜像回声 → 内核跟随"这条间接链路。
            // 目标行是否进入视野由轨道头的滚动范围决定（两者内容高同源），因此复用
            // 同一个期望值。
            if (trackScroller) {
                const desired = computeTrackVisibleScrollTop();
                if (desired !== null) {
                    viewport.setScrollTop(desired);
                    if (Math.abs(trackScroller.scrollTop - desired) > 0.5) {
                        trackScroller.scrollTop = desired;
                    }
                }
                return;
            }
            // 无轨道头（理论不可达）：退化为内核模式直接写时间轴。
            const fallback = computeTrackVisibleScrollTop();
            if (fallback !== null) viewport.setScrollTop(fallback);

            /** 计算「让目标轨道进入视野」所需的纵向位置（不区分载体）。 */
            function computeTrackVisibleScrollTop(): number | null {
                const trackTop = nextIndex * rowHeight;
                const trackBottom = trackTop + rowHeight;
                const viewportHeightPx = viewport.getViewportHeight();
                const current = viewport.getScrollTop();
                let next = current;
                if (trackTop < current) {
                    next = trackTop;
                } else if (trackBottom > current + viewportHeightPx) {
                    next = trackBottom - viewportHeightPx;
                }
                return Math.abs(next - current) > 0.5 ? next : null;
            }
        }

        window.addEventListener("hifi:selectAdjacentTrack", onSelectAdjacentTrack as EventListener);
        return () =>
            window.removeEventListener(
                "hifi:selectAdjacentTrack",
                onSelectAdjacentTrack as EventListener,
            );
    }, [dispatch, rowHeight, scrollRef, sessionRef, trackListScrollRef, viewport]);

    // ── hifi:nudgePlayhead ───────────────────────────────────
    useEffect(() => {
        function onNudge(e: Event) {
            const direction = Number(
                (e as CustomEvent<{ direction?: number }>).detail?.direction ?? 0,
            );
            if (!direction) return;
            const session = sessionRef.current;
            const stepBeats = gridStepBeats(session.grid);
            const fallbackBpm = Math.max(1, session.bpm);
            const current = Math.max(0, Number(session.playheadSec ?? 0) || 0);
            /*
             * 步长是**拍**，必须经 Tempo Map 换算。直接乘工程基准 BPM 只在
             * 单段恒定速度下成立：播放头位于 120 BPM 段、工程基准 60 BPM 时，
             * 一个 1/4 步只走了半拍（反方向则走两倍）。
             */
            const currentBeat = secToBeat(session.tempoMap, current, fallbackBpm);
            const nextBeat = Math.max(0, currentBeat + Math.sign(direction) * stepBeats);
            const next = Math.max(0, beatToSec(session.tempoMap, nextBeat, fallbackBpm));
            dispatch(setPlayheadSec(next));
            void dispatch(seekPlayhead(next));
        }

        window.addEventListener("hifi:nudgePlayhead", onNudge as EventListener);
        return () => window.removeEventListener("hifi:nudgePlayhead", onNudge as EventListener);
    }, [dispatch, sessionRef]);

    // ── hifi:zoomTimelineFocus ───────────────────────────────
    useEffect(() => {
        function onZoomFocused(e: Event) {
            const inTimeline = getActiveSurface() === "timeline";
            if (!inTimeline) return;

            const factor = Number((e as CustomEvent<{ factor?: number }>).detail?.factor ?? 1);
            if (!Number.isFinite(factor) || factor <= 0) return;

            // 视口来源模式无关：内核模式没有原生 scroller，真值在 ScrollKernel 里。
            const kernelMode = viewport.isKernel();
            const scroller = kernelMode ? null : scrollRef.current;
            if (!kernelMode && !scroller) return;
            const baseScrollLeft = kernelMode ? viewport.getScrollLeft() : scroller!.scrollLeft;
            const viewportWidthPx = kernelMode
                ? viewport.getViewportWidth()
                : scroller!.clientWidth;

            // 实时工程长度：本监听的依赖刻意不含 dynamicProjectSec（工程变化
            // 不重建监听），闭包值是挂载时的快照——工程变长后缩放上限仍钳在
            // 旧工程末端，视图无法到达当前允许的滚动范围。sessionRef 在
            // store 订阅内同步更新，事件触发时读取的必然是当前值。
            // 与视口/参数编辑器**同源**（`resolveScrollableProjectSec`）：此前用
            // clip 末端（59.5s）而视口已改用 max(projectSec, clipEnd)（120s），
            // 缩放上限被钳在旧末端，缩放会跳。
            const totalSec = resolveScrollableProjectSec(
                sessionRef.current.projectSec,
                sessionRef.current.clips,
                // 捕获中的实时位置不在 session 里；这里非订阅读取，事件触发时
                // 拿到的就是当前可滚上限，和视口 / 内核保持同源。
                resolveCaptureScrollExtentSec(sessionRef.current.projectSec),
            );
            const zoom = resolveHorizontalWheelZoom({
                factor,
                basePxPerSec: pxPerSecRef.current,
                baseScrollLeft,
                totalSec,
                viewportWidth: viewportWidthPx,
                playheadZoomEnabled: true,
                playheadSec: getPlayheadSec
                    ? getPlayheadSec()
                    : Number(sessionRef.current.playheadSec ?? 0) || 0,
                anchorScreenX: 0,
                minPxPerSec: resolveTimelineMinPxPerSec({
                    baseMinPxPerSec: MIN_PX_PER_SEC,
                    projectSec: totalSec,
                    viewportWidthPx,
                }),
                maxPxPerSec: MAX_PX_PER_SEC,
            });
            if (!zoom) return;

            if (kernelMode) {
                // 内核模式：缩放与横向位置一次原子提交（用**目标** pxPerSec 算上限，
                // 避免「用旧上限钳制新缩放」）。pxPerSec 变化由内核回调
                // onZoomChange → setPxPerSec 同步 React 派生量；这里再显式提交一次
                // scrollLeft state，让标尺刻度窗口立即跟上（同值提交会被 React 跳过）。
                const applied = viewport.setZoomAndScroll(zoom.nextPxPerSec, zoom.nextScrollLeft);
                setPxPerSec(applied.pxPerSec);
                commitScrollLeftState(applied.scrollLeft);
                return;
            }

            keyboardZoomPendingRef.current = {
                nextScale: zoom.nextPxPerSec,
                nextScrollLeft: zoom.nextScrollLeft,
            };
            pxPerSecRef.current = zoom.nextPxPerSec;
            // 原子缩放：flushSync 保证 DOM 按新缩放重排后，layout effect 在同
            // 一绘制帧内写滚动位置并同步重绘标尺与画布（与滚轮缩放的原子提交
            // 语义一致，避免画布先行的抽动；旧出处 TimelineScrollArea 已删除）。
            // 同帧提交 scrollLeft state，防止窗口化把屏内 Clip 裁掉。
            flushSync(() => {
                setPxPerSec(zoom.nextPxPerSec);
                commitScrollLeftState(zoom.nextScrollLeft);
            });
        }

        window.addEventListener("hifi:zoomTimelineFocus", onZoomFocused as EventListener);
        return () =>
            window.removeEventListener("hifi:zoomTimelineFocus", onZoomFocused as EventListener);
        // 工程长度经 sessionRef 实时读取，监听无需随工程变化重建。
    }, [
        commitScrollLeftState,
        getPlayheadSec,
        keyboardZoomPendingRef,
        pxPerSecRef,
        scrollRef,
        sessionRef,
        setPxPerSec,
        viewport,
    ]);

    // ── Context menu dismiss ─────────────────────────────────
    useEffect(() => {
        if (!contextMenu && !trackAreaMenu) return;
        function onAnyPointerDown(e: PointerEvent) {
            const target = e.target as HTMLElement | null;
            if (target?.closest?.("[data-hs-context-menu='1']")) return;
            setContextMenu(null);
            setTrackAreaMenu(null);
        }
        window.addEventListener("pointerdown", onAnyPointerDown, true);
        return () => window.removeEventListener("pointerdown", onAnyPointerDown, true);
    }, [contextMenu, setContextMenu, setTrackAreaMenu, trackAreaMenu]);

    // ── hifi:focusCursor（快捷键"聚焦播放光标"）──────────────
    // 粘贴后的视图聚焦不再走事件：由 reducer 记录的 pendingPlayheadRevealSec
    // 驱动，在 TimelinePanel 的 useLayoutEffect 中于状态与 DOM 均提交后执行。
    // （旧的事件方案会在工程全长扩充前触发，滚动被旧上限钳制导致聚焦失败。）
    useEffect(() => {
        // 无条件把当前播放光标滚到视口内固定偏移处。滚动上限使用“新滚动
        // 模型”（= 工程宽度）：光标接近工程末尾时也必须能正确进入画面，
        // 而不是被“工程宽 − 视口宽”的旧上限卡在画面右缘。
        function handler() {
            const next = computeFocusCursorScrollLeft({
                playheadSec: getPlayheadSec
                    ? getPlayheadSec()
                    : Number(sessionRef.current.playheadSec ?? 0) || 0,
                pxPerSec,
                // 与 zoomTimelineFocus 同源：实时读取工程长度（sessionRef 在
                // store 订阅内同步更新），不依赖渲染期闭包。
                //
                // ★ 必须用 `resolveScrollableProjectSec`：此处曾用 clip 末端
                //   （59.5s），而视口已改用 max(projectSec, clipEnd)（120s）。
                //   分叉的后果实测为**聚焦光标反而把播放头推出视野**——把视口滚到
                //   最右（16640）后触发本命令，contentWidth 只到 8925，视口被拉回
                //   8925 而播放头在 119s 处，落在视野之外。
                contentWidth:
                    resolveScrollableProjectSec(
                        sessionRef.current.projectSec,
                        sessionRef.current.clips,
                        resolveCaptureScrollExtentSec(sessionRef.current.projectSec),
                    ) * pxPerSec,
            });
            // 写后回读**实际生效值**再广播：请求值可能被钳制/量化/锚定修正
            // （旧实现经浏览器回读，内核经 ScrollKernel 回读），跟随视口的图层
            // 必须与真实视口使用同一偏移。
            syncScrollLeft(viewport.setScrollLeft(next));
        }
        window.addEventListener("hifi:focusCursor", handler);
        return () => window.removeEventListener("hifi:focusCursor", handler);
    }, [getPlayheadSec, pxPerSec, sessionRef, syncScrollLeft, viewport]);

    // ── hifi:revealTimelineSec（无障碍树焦点进入可见区，不改变缩放）──────
    useEffect(() => {
        function onReveal(e: Event) {
            const startSec = (e as CustomEvent<{ startSec?: number }>).detail?.startSec;
            if (startSec === undefined || !Number.isFinite(startSec)) return;
            const pps = pxPerSecRef.current;
            if (!(pps > 0)) return;
            const kernelMode = viewport.isKernel();
            const scroller = kernelMode ? null : scrollRef.current;
            if (!kernelMode && !scroller) return;
            const viewportWidth = Math.max(
                1,
                kernelMode ? viewport.getViewportWidth() : scroller!.clientWidth,
            );
            const current = kernelMode ? viewport.getScrollLeft() : scroller!.scrollLeft;
            const targetLeft = Math.max(0, startSec * pps);
            const margin = Math.min(96, viewportWidth / 4);
            let next = current;
            if (targetLeft < current + margin) next = Math.max(0, targetLeft - margin);
            else if (targetLeft > current + viewportWidth - margin) {
                next = Math.max(0, targetLeft - viewportWidth + margin);
            }
            if (Math.abs(next - current) > 0.5) syncScrollLeft(viewport.setScrollLeft(next));
        }
        window.addEventListener("hifi:revealTimelineSec", onReveal as EventListener);
        return () =>
            window.removeEventListener("hifi:revealTimelineSec", onReveal as EventListener);
    }, [pxPerSecRef, scrollRef, syncScrollLeft, viewport]);

    // ── hifi:focusTimelineRange（MCP hfs_editor_view 区间聚焦）──────────────
    useEffect(() => {
        function onFocusRange(e: Event) {
            const detail = (e as CustomEvent<{ startSec?: number; endSec?: number }>).detail;
            const startSec = detail?.startSec;
            const endSec = detail?.endSec;
            if (startSec === undefined && endSec === undefined) return;

            const kernelMode = viewport.isKernel();
            const scroller = kernelMode ? null : scrollRef.current;
            if (!kernelMode && !scroller) return;
            const viewportWidthPx = Math.max(
                1,
                kernelMode ? viewport.getViewportWidth() : scroller!.clientWidth,
            );
            const totalSec = resolveScrollableProjectSec(
                sessionRef.current.projectSec,
                sessionRef.current.clips,
                resolveCaptureScrollExtentSec(sessionRef.current.projectSec),
            );
            const minScale = resolveTimelineMinPxPerSec({
                baseMinPxPerSec: MIN_PX_PER_SEC,
                projectSec: totalSec,
                viewportWidthPx,
            });

            let nextScale = pxPerSecRef.current;
            let anchorSec = Math.max(0, startSec ?? endSec ?? 0);
            if (
                startSec !== undefined &&
                endSec !== undefined &&
                Number.isFinite(startSec) &&
                Number.isFinite(endSec) &&
                endSec > startSec
            ) {
                const spanSec = endSec - startSec;
                const paddedSpan = Math.max(0.05, spanSec * 1.2);
                nextScale = Math.min(
                    MAX_PX_PER_SEC,
                    Math.max(minScale, viewportWidthPx / paddedSpan),
                );
                anchorSec = Math.max(0, startSec - spanSec * 0.1);
            }
            const nextScrollLeft = Math.max(0, anchorSec * nextScale);

            if (kernelMode) {
                const applied = viewport.setZoomAndScroll(nextScale, nextScrollLeft);
                setPxPerSec(applied.pxPerSec);
                commitScrollLeftState(applied.scrollLeft);
                return;
            }
            keyboardZoomPendingRef.current = {
                nextScale,
                nextScrollLeft,
            };
            pxPerSecRef.current = nextScale;
            flushSync(() => {
                setPxPerSec(nextScale);
                commitScrollLeftState(nextScrollLeft);
            });
        }

        window.addEventListener("hifi:focusTimelineRange", onFocusRange as EventListener);
        return () =>
            window.removeEventListener("hifi:focusTimelineRange", onFocusRange as EventListener);
    }, [
        commitScrollLeftState,
        keyboardZoomPendingRef,
        pxPerSecRef,
        scrollRef,
        sessionRef,
        setPxPerSec,
        viewport,
    ]);
}
