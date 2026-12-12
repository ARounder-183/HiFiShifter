/**
 * 参数编辑器的 Clip 源音高参考线懒取。
 *
 * 主窗口通过 clip_pitch_data 事件拿到曲线；detachBridge 的快照刻意剔除
 * clipPitchCurves（每 clip 数百到上千个浮点）。卫星窗口晚打开时事件早已
 * 发生，若不在这里补一次，参考线会永久空白。
 *
 * 【为什么这里要"校验 + 重试"】补取与推送是两条独立通道。用户拖动 / 拉伸时
 * 几何每几毫秒就变一次，而请求是异步的：窗口 A 的请求可能比窗口 B 的请求晚回。
 * 旧实现只把 `(clip, window)` 记成"已请求"，收到旧窗口的回包既不校验也不重试，
 * 于是那条 clip 永久停在"有一条不匹配的曲线"—— overlay 判它 stale，补取又认为
 * 它已经有曲线。现在：回包必须与**当前**窗口逐字段相等才被采用，否则丢弃并按
 * 250 ms / 1 s / 2 s 退避重试（每条 clip 最多 3 次）。
 */

import { useEffect, useRef, useState } from "react";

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
    const requestedRef = useRef(new Map<string, { clipId: string; window: [number, number] }>());
    /**
     * 每条 clip 的重试计数（连同它所属的窗口）。
     *
     * 【为什么计数按 clip 而不是按窗口】窗口一变就该重新给机会（用户还在拖，
     * 每一次几何都是新的输入）；而同一个窗口连续失败才是"真的取不到"。
     */
    const attemptsRef = useRef(new Map<string, { windowKey: string; attempts: number }>());
    const retryTimerRef = useRef<number | null>(null);
    // 分析完成代次：原线（`pitch_orig`）是异步算出来的，首次请求很可能还没算完。
    // 收到 `pitch_orig_updated` 就把"已请求"集合清空并重取一次 —— 否则这一屏
    // 永远停在"空白参考线"，而用户只能靠关掉再打开参考线来重试。
    const [analysisEpoch, setAnalysisEpoch] = useState(0);
    // 退避到点后重新跑一遍 effect。
    const [retryEpoch, setRetryEpoch] = useState(0);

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
            if (attempts > MAX_ATTEMPTS) return;
            if (retryTimerRef.current !== null) return;
            const delay = RETRY_DELAYS_MS[Math.min(attempts, RETRY_DELAYS_MS.length) - 1];
            retryTimerRef.current = window.setTimeout(() => {
                retryTimerRef.current = null;
                setRetryEpoch((value) => value + 1);
            }, delay);
        }

        /*
         * 【"缺"的判据是"没有当前几何的曲线"，不是"没有任何曲线"】
         * 旧判据只补"完全没有"的 clip。而一条曲线一旦存在就永远存在（除非被别的
         * 事件覆盖），于是移动 / 裁剪之后那条**属于旧窗口**的曲线既不画（几何不匹配）
         * 也不补（因为它"有"曲线）—— 用户看到的是参考线永久消失。
         */
        const candidates = clips
            .map((clip) => {
                const curve = clipPitchCurves[clip.id] as
                    { sourceWindowSec?: [number, number] } | undefined;
                const window = clipConsumedSourceWindow(clip);
                const key = `${clip.id}|${window[0].toFixed(6)}|${window[1].toFixed(6)}`;
                return { clipId: clip.id, curve, window, key };
            })
            .filter((entry) => {
                if (requestedRef.current.has(entry.key)) return false;
                const current = entry.curve?.sourceWindowSec;
                if (current === undefined) return entry.curve === undefined;
                return (
                    Math.abs(current[0] - entry.window[0]) > 1e-6 ||
                    Math.abs(current[1] - entry.window[1]) > 1e-6
                );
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
            requestedRef.current.set(entry.key, { clipId: entry.clipId, window: entry.window });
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
                for (const payload of result.payloads ?? []) {
                    if (!payload?.clip_id || !Array.isArray(payload.midi_curve)) continue;
                    const entry = byClipId.get(payload.clip_id);
                    if (!entry) continue;
                    /*
                     * 【窗口校验是这里唯一的新增判据】回包描述的是**哪一段源**，必须
                     * 与请求时那条 clip 的窗口逐字段相等。旧实现在这里直接 dispatch，
                     * 于是窗口 A 的晚到回包会覆盖窗口 B 的曲线。
                     */
                    // 旧后端没有 `source_window_sec`：保持旧行为（无法校验就不校验）。
                    if (
                        payload.source_window_sec !== undefined &&
                        !sameWindow(payload.source_window_sec, entry.window)
                    ) {
                        requestedRef.current.delete(entry.key);
                        scheduleRetry(entry.clipId, entry.key);
                        continue;
                    }
                    answered.add(payload.clip_id);
                    requestedRef.current.delete(entry.key);
                    attemptsRef.current.delete(entry.clipId);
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
                    scheduleRetry(entry.clipId, entry.key);
                }
                // 旧后端既不回 payload 也不回 missing：按"没取到"处理，但只重试有限次。
                if ((result.missing ?? []).length === 0) {
                    for (const entry of missing) {
                        if (answered.has(entry.clipId)) continue;
                        requestedRef.current.delete(entry.key);
                        scheduleRetry(entry.clipId, entry.key);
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
        clipPitchCurves,
        clips,
        dispatch,
        editParam,
        showClipPitchOverlay,
    ]);
}
