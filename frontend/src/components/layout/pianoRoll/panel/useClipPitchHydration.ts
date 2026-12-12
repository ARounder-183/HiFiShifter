/**
 * 参数编辑器的 Clip 源音高参考线懒取。
 *
 * 主窗口通过 clip_pitch_data 事件拿到曲线；detachBridge 的快照刻意剔除
 * clipPitchCurves（每 clip 数百到上千个浮点）。卫星窗口晚打开时事件早已
 * 发生，若不在这里补一次，参考线会永久空白。
 */

import { useEffect, useRef, useState } from "react";

import type { AppDispatch } from "../../../../app/store";
import type { ClipInfo } from "../../../../features/session/sessionTypes";
import { clipConsumedSourceWindow } from "../clipPitchOverlay";
import { setClipPitchData } from "../../../../features/session/sessionSlice";
import { paramsApi } from "../../../../services/api";

export function useClipPitchHydration(args: {
    dispatch: AppDispatch;
    editParam: string;
    clips: readonly ClipInfo[];
    session: { showClipPitchOverlay: boolean; clipPitchCurves: Record<string, unknown> };
}): void {
    const { dispatch, editParam, clips, session } = args;
    const { showClipPitchOverlay, clipPitchCurves } = session;
    /**
     * 已请求过的 (clip, 源窗口) 对。
     *
     * 【为什么键里必须有源窗口】补取的判据是"这条 clip 没有**当前几何**的曲线"。
     * 只按 clip id 去重，移动一次之后旧请求仍然占着位，新的几何永远等不到请求 ——
     * 而旧曲线又画不出来（源窗口变了），于是参考线永久消失。键里带上源窗口，
     * 换窗口就是一次新请求。
     */
    const requestedRef = useRef(new Set<string>());
    // 分析完成代次：原线（`pitch_orig`）是异步算出来的，首次请求很可能还没算完。
    // 收到 `pitch_orig_updated` 就把"已请求"集合清空并重取一次 —— 否则这一屏
    // 永远停在"空白参考线"，而用户只能靠关掉再打开参考线来重试。
    const [analysisEpoch, setAnalysisEpoch] = useState(0);

    useEffect(() => {
        let disposed = false;
        let unlisten: (() => void) | null = null;

        async function setup() {
            try {
                const mod = await import("../../../../services/hostEvents");
                unlisten = await mod.listen<{ rootTrackId?: string }>("pitch_orig_updated", () => {
                    if (disposed) return;
                    requestedRef.current.clear();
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
        };
    }, []);

    useEffect(() => {
        if (editParam !== "pitch" || !showClipPitchOverlay) return;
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
        for (const entry of missing) requestedRef.current.add(entry.key);
        const missingIds = missing.map((entry) => entry.clipId);
        void paramsApi
            .getClipPitchData(missingIds)
            .then((result) => {
                if (!result?.ok) return;
                for (const payload of result.payloads ?? []) {
                    if (!payload?.clip_id || !Array.isArray(payload.midi_curve)) continue;
                    dispatch(
                        setClipPitchData({
                            clipId: payload.clip_id,
                            curveStartSec: Number(payload.curve_start_sec ?? 0),
                            sourceWindowSec: payload.source_window_sec,
                            midiCurve: payload.midi_curve,
                            framePeriodMs: Number(payload.frame_period_ms ?? 5),
                        }),
                    );
                }
            })
            .catch(() => {
                // 后端分析未完成 / 旧版本没有该命令：事件推送路径仍可用。
                for (const entry of missing) requestedRef.current.delete(entry.key);
            });
    }, [analysisEpoch, clipPitchCurves, clips, dispatch, editParam, showClipPitchOverlay]);
}
