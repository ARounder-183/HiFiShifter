/**
 * **循环试听**的驱动（F-10）：把 loopAudition 的事件表按时间喂给试听控制器。
 *
 * # 为什么不用传输（transport）
 *
 * 传输播的是**整个工程**：想听这条片段的接缝，得先摆好播放头、再确保别的轨道
 * 不吵。而试听是「只听这一段」的那条通道（它与传输并列，不经过工程时钟）。
 *
 * # 时钟
 *
 * 零点 = 按下的那一刻。每一圈在**绝对时间**上排程（startAt + k × cycle），
 * 因此误差不会逐圈累积 —— 用「上一圈结束后再排下一圈」的写法，10 圈之后就能
 * 听出越来越拖。
 *
 * # 停止
 *
 * 三条路径都要停：用户再点一次、卸载、以及设置里关掉试听。每一条都走 stop()，
 * 它清定时器 + controller.stopAll() —— 漏掉任何一条都会留下**卡住的音**。
 */
import React from "react";

import type { MidiAuditionController } from "../../../features/midiEditor/audition";
import { planLoopAudition } from "../../../features/midiEditor/loopAudition";
import type { MidiNote } from "../../../features/midiEditor/types";

export interface MidiLoopAuditionApi {
    /** 现在是否在循环试听。 */
    readonly active: boolean;
    /** 这一条片段有没有可听的接缝（非 Loop 片段没有）。 */
    readonly available: boolean;
    /** 开 / 关。 */
    readonly toggle: () => void;
    /** 停（幂等）。 */
    readonly stop: () => void;
}

export interface MidiLoopAuditionArgs {
    readonly controller: MidiAuditionController;
    readonly readNotes: () => readonly MidiNote[];
    readonly readRegion: () => { readonly startSec: number; readonly endSec: number } | null;
    readonly readCycleSec: () => number;
    /** 可见通道掩码：看不见的通道不试听。 */
    readonly visibleChannels: number;
    /** 试听通道掩码。 */
    readonly audibleChannels: number;
    /** 试听总开关（关掉时立刻停）。 */
    readonly enabled: boolean;
    /** 片段是否 Loop（决定"有没有接缝可听"）。 */
    readonly available: boolean;
}

export function useMidiLoopAudition(args: MidiLoopAuditionArgs): MidiLoopAuditionApi {
    const [active, setActive] = React.useState(false);
    /*
     * 参数走 ref：调用方每次渲染都传一个新对象字面量，直接进依赖会让排程函数
     * 每次渲染都换身份 —— 而它在递归里被自己引用。
     */
    const argsRef = React.useRef(args);
    argsRef.current = args;

    const timersRef = React.useRef<number[]>([]);
    const startAtRef = React.useRef(0);

    const clearTimers = React.useCallback(() => {
        for (const id of timersRef.current) window.clearTimeout(id);
        timersRef.current = [];
    }, []);

    const stop = React.useCallback(() => {
        clearTimers();
        argsRef.current.controller.stopAll();
        setActive(false);
    }, [clearTimers]);

    /*
     * 排一圈。
     *
     * 【为什么每圈重新规划】用户可能在听的时候继续编辑：音符会变、周期也会变。
     * 每圈重新规划让「我改一枚音符」在半秒之内就能听到 —— 而缓存整张事件表会
     * 让试听与画布说的不是同一份内容。
     */
    const scheduleCycle = React.useCallback(
        (index: number) => {
            const current = argsRef.current;
            const region = current.readRegion();
            if (!region) {
                stop();
                return;
            }
            const cycle = Math.max(0.01, current.readCycleSec());
            const events = planLoopAudition({
                notes: current.readNotes(),
                regionStartSec: region.startSec,
                cycleSec: cycle,
                visibleChannels: current.visibleChannels,
                audibleChannels: current.audibleChannels,
            });
            const base = startAtRef.current + index * cycle * 1000;
            const now = performance.now();
            for (const event of events) {
                const at = base + event.atSec * 1000;
                timersRef.current.push(
                    window.setTimeout(
                        () => {
                            if (event.kind === "on") {
                                argsRef.current.controller.start(
                                    event.note,
                                    event.velocity,
                                    event.channel,
                                );
                            } else {
                                argsRef.current.controller.stop(event.note);
                            }
                        },
                        Math.max(0, at - now),
                    ),
                );
            }
            timersRef.current.push(
                window.setTimeout(
                    () => scheduleCycle(index + 1),
                    Math.max(0, base + cycle * 1000 - now),
                ),
            );
        },
        [stop],
    );

    const toggle = React.useCallback(() => {
        if (active) {
            stop();
            return;
        }
        const region = argsRef.current.readRegion();
        if (!region) return;
        startAtRef.current = performance.now();
        setActive(true);
        scheduleCycle(0);
    }, [active, scheduleCycle, stop]);

    /* 试听总开关关掉：立刻停（否则会出现「关掉试听却还在响」）。 */
    React.useEffect(() => {
        if (args.enabled) return;
        if (!active) return;
        stop();
    }, [active, args.enabled, stop]);

    /* 卸载：清定时器 + 停所有音（漏掉这一条就会留下卡住的音）。 */
    React.useEffect(
        () => () => {
            clearTimers();
            argsRef.current.controller.stopAll();
        },
        [clearTimers],
    );

    return React.useMemo(
        () => ({ active, available: args.available, toggle, stop }),
        [active, args.available, stop, toggle],
    );
}
