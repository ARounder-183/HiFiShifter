/**
 * 参数编辑器的 Clip 源音高参考线懒取。
 *
 * 主窗口通过 clip_pitch_data 事件拿到曲线；detachBridge 的快照刻意剔除
 * clipPitchCurves（每 clip 数百到上千个浮点）。卫星窗口晚打开时事件早已
 * 发生，若不在这里补一次，参考线会永久空白。
 *
 * 【为什么这里要"校验 + 重试 + 退避"】补取与推送是两条独立通道。用户拖动 / 拉伸时
 * 几何每几毫秒就变一次，而请求是异步的：窗口 A 的请求可能比窗口 B 的请求晚回。
 * 旧实现只把 `(clip, window)` 记成"已请求"，收到旧窗口的回包既不校验也不重试，
 * 于是那条 clip 永久停在"有一条不匹配的曲线"—— overlay 判它 stale，补取又认为
 * 它已经有曲线。现在：回包必须与**当前**窗口逐字段相等才被采用，否则丢弃并按
 * 250 ms / 1 s / 2 s 退避重试（每条 clip 每个窗口最多 3 次）。
 *
 * 【为什么这个 effect 不再依赖曲线内容】它曾经把 `clipPitchCurves` 列进依赖，于是
 * "落一份曲线"本身就是"再补取一轮"的触发器：一次启动阶段 84 秒里补取 62 轮 ×
 * 104 条，把 actor 线程与出站字节全占满（现场 `[gui] outbound` 155 kB/s、
 * `marshal timeout` 5 次）。曲线内容变化**不是**"需要再取一次"的理由 —— 需要再取
 * 一次的只有"几何变了"与"分析算完了"这两件事，它们各自有独立的触发器。
 */

import { useEffect, useMemo, useRef, useState } from "react";

import type { AppDispatch } from "../../../../app/store";
import type { ClipInfo } from "../../../../features/session/sessionTypes";
import { clipConsumedSourceWindow } from "../clipPitchOverlay";
import { setClipPitchData } from "../../../../features/session/sessionSlice";
import { paramsApi } from "../../../../services/api";

/** 单条 clip 的补取上限：超过就不再自动重试，等下一次几何变化重新武装。 */
const MAX_ATTEMPTS = 3;
/** 退避阶梯（毫秒）。第一次失败最快，连续失败拉长，避免形成请求风暴。 */
const RETRY_DELAYS_MS = [250, 1000, 2000] as const;

function sameWindow(
    a: readonly [number, number] | undefined,
    b: readonly [number, number],
): boolean {
    if (!a) return false;
    return Math.abs(a[0] - b[0]) <= 1e-6 && Math.abs(a[1] - b[1]) <= 1e-6;
}

/** 一条候选：谁、要哪一段源、这次请求的键。 */
interface HydrationTarget {
    clipId: string;
    window: [number, number];
    key: string;
}

/** 请求键里带上源窗口（见文件头：换窗口就是一次新请求）。 */
function hydrationKey(clipId: string, window: readonly [number, number]): string {
    return `${clipId}|${window[0].toFixed(6)}|${window[1].toFixed(6)}`;
}

export function useClipPitchHydration(args: {
    dispatch: AppDispatch;
    editParam: string;
    clips: readonly ClipInfo[];
    session: { showClipPitchOverlay: boolean; clipPitchCurves: Record<string, unknown> };
}): void {
    const { dispatch, editParam, clips, session } = args;
    const { showClipPitchOverlay, clipPitchCurves } = session;
    /**
     * 在途请求：键是 `(clip, 源窗口)`。
     *
     * 【为什么键里必须有源窗口】补取的判据是"这条 clip 没有**当前几何**的曲线"。
     * 只按 clip id 去重，移动一次之后旧请求仍然占着位，新的几何永远等不到请求 ——
     * 而旧曲线又画不出来（源窗口变了），于是参考线永久消失。键里带上源窗口，
     * 换窗口就是一次新请求。
     */
    const requestedRef = useRef(new Map<string, HydrationTarget>());
    /**
     * 每条 clip 的重试计数（连同它所属的窗口）。
     *
     * 【为什么计数按 clip 而不是按窗口】窗口一变就该重新给机会（用户还在拖，
     * 每一次几何都是新的输入）；而同一个窗口连续失败才是"真的取不到"。
     */
    const attemptsRef = useRef(new Map<string, { windowKey: string; attempts: number }>());
    /**
     * 冷却截止时刻（`performance.now()` 毫秒）。
     *
     * 【为什么计数之外还要冷却】上限只回答"还该不该再试"，回答不了"什么时候试"。
     * 没有冷却时，任何一次无关的会话更新都会让**所有**已到期候选立刻重发一遍 ——
     * 启动阶段每 100 ms 就有一轮，等于把"最多 3 次"放大成"每秒 10 次"。
     */
    const cooldownRef = useRef(new Map<string, number>());
    /**
     * 每条 clip **此刻**的源窗口。
     *
     * 【为什么回包要按它校验，而不是按请求时的窗口】拖动期间 clip 已经从窗口 A 走到
     * 窗口 B；窗口 A 的回包此刻到达时，"它描述的是 A"这件事只说明**它过期了**。
     * 旧实现拿请求时的窗口比，等于永远自洽 —— 于是一份过期曲线被接受，而它的窗口
     * 又对不上几何，参考线就此消失。
     */
    const latestWindowRef = useRef(new Map<string, [number, number]>());
    /** 最新一份曲线表（只读快照；不进 effect 依赖，见文件头）。 */
    const curvesRef = useRef(clipPitchCurves);
    curvesRef.current = clipPitchCurves;
    const retryTimerRef = useRef<number | null>(null);
    // 分析完成代次：原线（`pitch_orig`）是异步算出来的，首次请求很可能还没算完。
    // 收到 `pitch_orig_updated` 就把"已请求"集合清空并重取一次 —— 否则这一屏
    // 永远停在"空白参考线"，而用户只能靠关掉再打开参考线来重试。
    const [analysisEpoch, setAnalysisEpoch] = useState(0);
    // 退避到点后重新跑一遍 effect。
    const [retryEpoch, setRetryEpoch] = useState(0);

    /**
     * 这一轮要看哪些 clip、各自的源窗口。
     *
     * 【只随几何变化】它由 `clips` 派生，与曲线内容无关。滚动 / 缩放不会改它，
     * 所以那些操作不会引起任何补取。
     */
    const targets = useMemo<HydrationTarget[]>(
        () =>
            clips.map((clip) => {
                const window = clipConsumedSourceWindow(clip);
                return { clipId: clip.id, window, key: hydrationKey(clip.id, window) };
            }),
        [clips],
    );

    useEffect(() => {
        let disposed = false;
        let unlisten: (() => void) | null = null;

        async function setup() {
            try {
                const mod = await import("../../../../services/hostEvents");
                unlisten = await mod.listen<{ rootTrackId?: string }>("pitch_orig_updated", () => {
                    if (disposed) return;
                    requestedRef.current.clear();
                    attemptsRef.current.clear();
                    cooldownRef.current.clear();
                    setAnalysisEpoch((value) => value + 1);
                });
                if (disposed) {
                    unlisten();
                    unlisten = null;
                }
            } catch {
                // 浏览器 / pywebview 构建没有宿主事件口：只在首次挂载时取一次。
            }
        }

        void setup();

        return () => {
            disposed = true;
            if (unlisten) unlisten();
            if (retryTimerRef.current !== null) {
                window.clearTimeout(retryTimerRef.current);
                retryTimerRef.current = null;
            }
        };
    }, []);

    useEffect(() => {
        if (editParam !== "pitch" || !showClipPitchOverlay) return;

        /**
         * 排一次退避重试。
         *
         * 【为什么用单个定时器】一次批量操作会同时有几十条 clip 需要重试；每条各排
         * 一个定时器就是几十个唤醒。合并成"最早到期的那一个"之后，一次唤醒会重跑
         * 整个 effect，把所有到期条目一起补上。
         */
        function scheduleRetry(clipId: string, windowKey: string) {
            const previous = attemptsRef.current.get(clipId);
            const attempts = (previous?.windowKey === windowKey ? previous.attempts : 0) + 1;
            attemptsRef.current.set(clipId, { windowKey, attempts });
            // 已经用满次数 ⇒ 不再排定时器（候选筛选也会把它挡掉，见下）。
            if (attempts >= MAX_ATTEMPTS) return;
            const delay = RETRY_DELAYS_MS[Math.min(attempts, RETRY_DELAYS_MS.length) - 1];
            cooldownRef.current.set(clipId, performance.now() + delay);
            if (retryTimerRef.current !== null) return;
            retryTimerRef.current = window.setTimeout(() => {
                retryTimerRef.current = null;
                setRetryEpoch((value) => value + 1);
            }, delay);
        }

        // 每一轮都刷新"当前窗口"表：回包要按它校验（见 `latestWindowRef`）。
        latestWindowRef.current = new Map(targets.map((entry) => [entry.clipId, entry.window]));

        const curves = curvesRef.current as Record<
            string,
            { sourceWindowSec?: [number, number] } | undefined
        >;
        /*
         * 【"缺"的判据是"没有当前几何的曲线"，不是"没有任何曲线"】
         * 旧判据只补"完全没有"的 clip。而一条曲线一旦存在就永远存在（除非被别的
         * 事件覆盖），于是移动 / 裁剪之后那条**属于旧窗口**的曲线既不画（几何不匹配）
         * 也不补（因为它"有"曲线）—— 用户看到的是参考线永久消失。
         *
         * 【退避与冷却必须在这里生效，不能只在失败回调里】旧实现的候选筛选只看
         * `requestedRef`：回包说"没有" ⇒ 删掉在途标记 ⇒ 下一轮 effect 又把它当候选。
         * 而 effect 的依赖每一轮会话更新都会变，于是"最多 3 次"形同虚设 —— 启动阶段
         * 实测 62 轮 × 104 条。
         */
        const now = performance.now();
        const candidates = targets.filter((entry) => {
            if (requestedRef.current.has(entry.key)) return false;
            const attempt = attemptsRef.current.get(entry.clipId);
            // 【次数用满就停在这里，而不是"下一次再停"】`attempts` 记的是**已经失败过
            // 几次**：用满 MAX_ATTEMPTS 之后，同一个窗口的候选必须直接被挡掉 —— 否则
            // 任何一次无关的会话更新都会让它再发一轮，"最多 3 次"就只是句口号。
            if (attempt?.windowKey === entry.key && attempt.attempts >= MAX_ATTEMPTS) return false;
            if (now < (cooldownRef.current.get(entry.clipId) ?? 0)) return false;
            const current = curves[entry.clipId]?.sourceWindowSec;
            if (current === undefined) return curves[entry.clipId] === undefined;
            return !sameWindow(current, entry.window);
        });
        // 【按 key 去重】同一个 clip 在同一份清单里出现两次（多选 / 分组展开）时，
        // 上一行还没把 key 写进 `requestedRef`，两条候选会同时通过过滤 —— 于是
        // 同一份曲线被请求两次，而"一次用户动作 = 一次请求"是这条链的既有纪律。
        const seen = new Set<string>();
        const missing = candidates.filter((entry) =>
            seen.has(entry.key) ? false : (seen.add(entry.key), true),
        );
        if (missing.length === 0) return;
        for (const entry of missing) {
            requestedRef.current.set(entry.key, entry);
        }
        const byClipId = new Map(missing.map((entry) => [entry.clipId, entry]));
        const missingIds = missing.map((entry) => entry.clipId);
        void paramsApi
            .getClipPitchData(missingIds)
            .then((result) => {
                if (!result?.ok) {
                    for (const entry of missing) {
                        requestedRef.current.delete(entry.key);
                        scheduleRetry(entry.clipId, entry.key);
                    }
                    return;
                }
                const answered = new Set<string>();
                /*
                 * 【同一条回包只能给一条 clip 排一次重试】窗口不匹配的那一条先排了一次，
                 * 收尾的"没取到"循环又会为它排一次 —— 于是次数被记成 2、冷却被推到 1 s，
                 * 而定时器已经在 250 ms 上跑过一轮。结果是"旧窗口回包被丢弃之后再也不
                 * 重试"，参考线永久停在旧窗口上（这正是旧实现最隐蔽的那处）。
                 */
                const scheduled = new Set<string>();
                const scheduleOnce = (clipId: string, windowKey: string) => {
                    if (scheduled.has(clipId)) return;
                    scheduled.add(clipId);
                    scheduleRetry(clipId, windowKey);
                };
                for (const payload of result.payloads ?? []) {
                    if (!payload?.clip_id || !Array.isArray(payload.midi_curve)) continue;
                    const entry = byClipId.get(payload.clip_id);
                    if (!entry) continue;
                    /*
                     * 【窗口校验是这里唯一的新增判据】回包描述的是**哪一段源**，必须
                     * 与这条 clip **此刻**的窗口逐字段相等。旧实现比的是请求时的
                     * 窗口，于是窗口 A 的晚到回包会覆盖窗口 B 的曲线。
                     */
                    const currentWindow = latestWindowRef.current.get(payload.clip_id);
                    // 旧后端没有 `source_window_sec`：保持旧行为（无法校验就不校验）。
                    if (
                        currentWindow !== undefined &&
                        payload.source_window_sec !== undefined &&
                        !sameWindow(payload.source_window_sec, currentWindow)
                    ) {
                        requestedRef.current.delete(entry.key);
                        // 按**当前**窗口重排一次，而不是沿用请求时的键。
                        scheduleOnce(payload.clip_id, hydrationKey(payload.clip_id, currentWindow));
                        continue;
                    }
                    answered.add(payload.clip_id);
                    requestedRef.current.delete(entry.key);
                    attemptsRef.current.delete(payload.clip_id);
                    cooldownRef.current.delete(payload.clip_id);
                    dispatch(
                        setClipPitchData({
                            clipId: payload.clip_id,
                            curveStartSec: Number(payload.curve_start_sec ?? 0),
                            sourceWindowSec: payload.source_window_sec,
                            midiCurve: payload.midi_curve,
                            framePeriodMs: Number(payload.frame_period_ms ?? 5),
                            geometryKey: payload.geometry_key,
                            emitSeq: payload.emit_seq,
                        }),
                    );
                }
                // 后端明确说"这些没给出来"（不存在 / 还没算完 / 超出预算）。
                for (const clipId of result.missing ?? []) {
                    const entry = byClipId.get(clipId);
                    if (!entry || answered.has(clipId)) continue;
                    requestedRef.current.delete(entry.key);
                    scheduleOnce(entry.clipId, entry.key);
                }
                // 旧后端既不回 payload 也不回 missing：按"没取到"处理，但只重试有限次。
                if ((result.missing ?? []).length === 0) {
                    for (const entry of missing) {
                        if (answered.has(entry.clipId)) continue;
                        requestedRef.current.delete(entry.key);
                        scheduleOnce(entry.clipId, entry.key);
                    }
                }
            })
            .catch(() => {
                // 后端分析未完成 / 旧版本没有该命令：事件推送路径仍可用。
                for (const entry of missing) {
                    requestedRef.current.delete(entry.key);
                    scheduleRetry(entry.clipId, entry.key);
                }
            });
    }, [
        analysisEpoch,
        retryEpoch,
        targets,
        dispatch,
        editParam,
        showClipPitchOverlay,
    ]);
}
