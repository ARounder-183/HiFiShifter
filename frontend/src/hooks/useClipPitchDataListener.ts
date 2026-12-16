import { useEffect } from "react";
import { useAppDispatch } from "../app/hooks";
import { setClipPitchData } from "../features/session/sessionSlice";

/**
 * 后端 `clip_pitch_data` 事件的 payload 结构，
 * 与 Rust 侧 `ClipPitchDataPayload` 对应。
 */
interface ClipPitchDataPayload {
    clip_id: string;
    curve_start_sec: number;
    /** 这条曲线描述的是哪一段源（源域秒）；旧后端没有，缺省时前端退回按位置判断。 */
    source_window_sec?: [number, number];
    midi_curve: number[];
    frame_period_ms: number;
    /** 生成这条曲线时的几何指纹；旧后端没有。 */
    geometry_key?: number;
    /** 推送序号（会话内单调）；旧后端没有。 */
    emit_seq?: number;
}

/**
 * 一条事件里可能带**多条**曲线。
 *
 * 【为什么是数组】52 条 Clip 一起移动是**一个**用户动作。逐条发 52 个事件，前端要
 * 重渲染 52 次、IPC 也要多跑 52 趟。插件因此按"这一轮变过的全部 clip"合并成一条；
 * App 仍按单条发送，所以这里两种形态都接受 —— 形状差异只在这一行里被吸收。
 */
interface ClipPitchDataEvent {
    payloads?: ClipPitchDataPayload[];
    clip_id?: string;
    curve_start_sec?: number;
    source_window_sec?: [number, number];
    midi_curve?: number[];
    frame_period_ms?: number;
    geometry_key?: number;
    emit_seq?: number;
}

/**
 * 监听后端推送的 `clip_pitch_data` 事件，将 per-clip MIDI 曲线存入 Redux store。
 *
 * 应在应用顶层（App.tsx）挂载一次。
 */
export function useClipPitchDataListener(): void {
    const dispatch = useAppDispatch();

    useEffect(() => {
        let disposed = false;
        let unlisten: (() => void) | null = null;

        async function setup() {
            try {
                const mod = await import("../services/hostEvents");
                unlisten = await mod.listen<ClipPitchDataEvent>("clip_pitch_data", (event) => {
                    if (disposed) return;
                    const payload = event.payload;
                    const list = Array.isArray(payload?.payloads)
                        ? payload.payloads
                        : payload?.clip_id
                          ? [payload as ClipPitchDataPayload]
                          : [];
                    for (const p of list) {
                        if (!p?.clip_id || !Array.isArray(p.midi_curve)) continue;
                        dispatch(
                            setClipPitchData({
                                clipId: p.clip_id,
                                curveStartSec: Number(p.curve_start_sec ?? 0),
                                sourceWindowSec: p.source_window_sec,
                                midiCurve: p.midi_curve as number[],
                                framePeriodMs: Number(p.frame_period_ms ?? 5),
                                // 【序号与指纹一起带上】reducer 用它们丢弃晚到的旧载荷。
                                geometryKey: p.geometry_key,
                                emitSeq: p.emit_seq,
                            }),
                        );
                    }
                });
                if (disposed && unlisten) {
                    unlisten();
                    unlisten = null;
                }
            } catch {
                // 非 Tauri 环境（浏览器/pywebview）下安全忽略。
            }
        }

        void setup();

        return () => {
            disposed = true;
            if (unlisten) unlisten();
        };
    }, [dispatch]);
}
