/**
 * 草稿片段的**物化**：空编辑器里的第一次写入先建一个真实片段。
 *
 * # 为什么要"先建后写"
 *
 * 乐观层（`beginCommit`）要求"提交那一刻快照已存在"：它要把这笔编辑套在
 * `contentHash` 上做 CAS，并在回包之前就画出结果。草稿态没有快照，因此顺序必须
 * 是**建片段 → 绑定 → 拿到快照 → 再提交**。
 *
 * # 三条纪律
 *
 * 1. **幂等**：已经有片段时立刻返回它的 id，不做任何 IPC；
 * 2. **并发去重**：连续两次快速绘制不该建出两个片段 —— 在途的 promise 直接复用；
 * 3. **失败不提交**：返回 `null` 时调用方**不**提交，草稿保留，用户可再试。
 *
 * # 为什么名字走模板键
 *
 * 硬编码 `"MIDI 1"` 在五种语言里都是英文，而且第 2、3 个片段都叫同一个名字。
 * 模板键让"MIDI 1 / MIDI 2 / …"按语系与序号生成。
 */
import React from "react";

import type { AppDispatch } from "../../../app/store";
import { fetchTimeline } from "../../../features/session/sessionSlice";
import type { MidiTakeSnapshot } from "../../../features/midiEditor/types";
import { MIDI_ITEM_LENGTH } from "../../../features/midiEditor/settings";
import { paramsApi } from "../../../services/api/params";
import { hostMode } from "../../../services/hostCapabilities";
import type { MidiTakeTarget } from "./midiItemTarget";
import {
    midiSessionBindingKey,
    writeMidiSession,
    type MidiEditorSessionViewport,
} from "./midiEditorSessionCache";

/**
 * 等新绑定生效的上限（毫秒）。
 *
 * 【为什么需要等】`bind(clipId)` 只是往会话里写一个绑定；真正加载 take 的是
 * 面板下一次渲染之后的那次 effect。提交必须等它落地，否则 `beginCommit` 会因为
 * "没有快照"直接返回 null —— 用户画的音符凭空消失。
 *
 * 【为什么用轮询而不是回调】回调需要会话层暴露"加载完成"事件，而它会与
 * "在途写期间不读"那条延迟逻辑互相纠缠。这里等的是一个**有界**的短状态，
 * 超时即失败（草稿保留），代价与风险都最小。
 */
const DRAFT_BIND_TIMEOUT_MS = 2000;
const DRAFT_BIND_POLL_MS = 16;

export interface MidiDraftItemArgs {
    /** 编辑器当前作用于哪一段（草稿态才物化）。 */
    readonly itemTarget: MidiTakeTarget;
    /** 草稿在工程域的起点（冻结值，见模型里的 `draftStartSecRef`）。 */
    readonly readDraftStartSec: () => number;
    /** 草稿长度（秒）：4 小节。 */
    readonly draftLengthSec: number;
    /** 会话当前的快照（等绑定生效时读它）。 */
    readonly readSnapshot: () => MidiTakeSnapshot | null;
    /**
     * 当前视口（物化前**种**给新绑定，让交接不重置滚动 / 缩放）。
     *
     * 【为什么必须种】新绑定没有会话缓存时，会话层会走"首次打开"分支：把音高
     * 重新中置。而用户此刻正看着一个他自己调好的视口 —— 物化是**同一条 take
     * 的诞生**，不是"打开另一个片段"。把当前视口先写进新绑定的缓存，那条分支
     * 就不会中置（它只在没有缓存视口时才中置）。
     */
    readonly readViewport: () => MidiEditorSessionViewport | null;
    /** 把编辑器绑定到新片段。 */
    readonly bind: (clipId: string) => void;
    /** 新片段的默认名字（模板键 + 序号）。 */
    readonly nextName: () => string;
    readonly dispatch: AppDispatch;
}

export interface MidiDraftItemApi {
    /** 保证有一个真实片段；草稿态下先创建再返回。 */
    ensureItem(): Promise<string | null>;
}

/** 等到新绑定的快照真的落到会话里。 */
async function waitForSnapshot(
    read: () => MidiTakeSnapshot | null,
    clipId: string,
): Promise<boolean> {
    const deadline = Date.now() + DRAFT_BIND_TIMEOUT_MS;
    for (;;) {
        if (read()?.clipId === clipId) return true;
        if (Date.now() >= deadline) return false;
        await new Promise((resolve) => setTimeout(resolve, DRAFT_BIND_POLL_MS));
    }
}

export function useMidiDraftItem(args: MidiDraftItemArgs): MidiDraftItemApi {
    const { bind, dispatch, nextName, readDraftStartSec, readSnapshot } = args;

    /** 把当前视口种进新绑定的会话缓存（没有缓存时它是"首次打开"的唯一依据）。 */
    const seedViewport = React.useCallback((clipId: string) => {
        const viewport = argsRef.current.readViewport();
        if (viewport) writeMidiSession(midiSessionBindingKey(clipId, null), { viewport });
    }, []);

    // 每次渲染都是最新的一份（`ensureItem` 因此可以拥有恒定身份）。
    const argsRef = React.useRef(args);
    argsRef.current = args;

    const inFlightRef = React.useRef<Promise<string | null> | null>(null);

    const ensureItem = React.useCallback(async (): Promise<string | null> => {
        const current = argsRef.current.itemTarget;
        if (current.kind === "take") return current.clipId;
        if (!current.writable) return null;
        if (inFlightRef.current) return inFlightRef.current;

        const run = (async (): Promise<string | null> => {
            const startSec = Math.max(0, readDraftStartSec());
            /*
             * 【必须读 ref，不能读闭包】`ensureItem` 的身份是稳定的（它在手势里被
             * 记住），闭包里的 `draftLengthSec` 因此是**创建那一帧**的值。用户在
             * 空编辑器里拖过末端之后才画第一枚音符时，闭包值仍是旧长度 ——
             * 物化出来的片段长度与屏幕上那条虚线不一致（F-07 的最后一公里）。
             */
            const lengthSec = Math.max(MIDI_ITEM_LENGTH.min, argsRef.current.draftLengthSec);
            const name = nextName();
            try {
                if (hostMode() === "plugin") {
                    const createdResult = await paramsApi.createMidiItem(
                        current.trackId,
                        startSec,
                        lengthSec,
                        name,
                        false,
                    );
                    // 业务回包失败时不能继续按名字/起点搜旧片段：可能绑定到
                    // 同名的既有片段，把用户的编辑写错对象。
                    if (createdResult?.ok === false) return null;
                    const timeline = await dispatch(fetchTimeline()).unwrap();
                    const created = timeline.clips.find(
                        (clip) =>
                            clip.name === name &&
                            Math.abs(clip.start_sec - startSec) < 1e-3 &&
                            clip.midi_content_kind != null,
                    );
                    if (!created) return null;
                    seedViewport(created.id);
                    bind(created.id);
                    return (await waitForSnapshot(readSnapshot, created.id)) ? created.id : null;
                }
                const result = await paramsApi.createMidiClip(
                    current.trackId,
                    startSec,
                    lengthSec,
                    name,
                    false,
                );
                if (result.ok === false) return null;
                const clipId = result.created_clip_ids?.[0] ?? null;
                await dispatch(fetchTimeline()).unwrap();
                if (!clipId) return null;
                seedViewport(clipId);
                bind(clipId);
                return (await waitForSnapshot(readSnapshot, clipId)) ? clipId : null;
            } catch {
                // 建不出来就**不提交**：草稿留在画布上，用户可以再试。
                return null;
            }
        })();

        inFlightRef.current = run;
        try {
            return await run;
        } finally {
            inFlightRef.current = null;
        }
        /*
         * 【为什么依赖里没有 `draftLengthSec`】长度是从 `argsRef.current` 现读的
         * （见上面那行），正是为了"拖过末端再落笔"时不拿到开面板那一刻的旧值；
         * 把它写进依赖只会造出一个"看起来更完整、实际读的不是它"的假依赖。
         */
    }, [bind, dispatch, nextName, readDraftStartSec, readSnapshot, seedViewport]);

    return React.useMemo<MidiDraftItemApi>(() => ({ ensureItem }), [ensureItem]);
}
