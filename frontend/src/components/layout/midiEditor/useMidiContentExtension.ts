/**
 * 手势期间的**临时可滚范围**（只增不减，且绝不小于文档）。
 *
 * # 为什么单独一份
 *
 * 这段逻辑有四条互相牵制的规则（只增不减 / 不小于文档 / 只改可滚上限 / 交还要等
 * 文档长度落地），而它们的读者只有手势派发与一次 layout effect。它和视口事务
 * （缩放 / 滚动）没有共享状态 —— 混在一起时，改缩放要读四条与缩放无关的注释。
 *
 * # 为什么延长写 `gestureScrollSec` 而不是 `lengthSec`
 *
 * 写 `lengthSec` 就是"拖一下就把文档改短"：滚动条的 thumb 立刻按短文档重算，
 * 用户看到的是"每次拖拽，总长度都在变"。
 */
import React from "react";

import type { MidiViewportKernel } from "./midiViewportController";

export interface MidiContentExtension {
    /** 读取当前的文档长度（React 每渲染写入）。 */
    readonly lengthSecRef: React.RefObject<number>;
    /** 手势期间把可滚上限推到这一秒（只增不减）。 */
    readonly extendContentTo: (sec: number) => void;
    /** 手势结束：登记"待交还"，等文档长度落地（或下一帧）再交还。 */
    readonly releaseContentExtension: () => void;
}

export function useMidiContentExtension(args: {
    readonly lengthSec: number;
    readonly kernel: MidiViewportKernel;
    readonly kernelRef: React.RefObject<MidiViewportKernel | null>;
}): MidiContentExtension {
    const { kernel, kernelRef, lengthSec } = args;
    /*
     * React 侧的文档长度（每渲染写入；与 `lengthRef` 同一做法）。
     *
     * `extensionRef` 是手势期间的**临时可滚范围**（只增不减，且**绝不小于文档**），
     * 手势结束交还。它写进内核的 `gestureScrollSec`，**不写 lengthSec** ——
     * 写 lengthSec 就是"拖一下就把文档改短"，也就是用户报告的滚动条总长度乱变。
     */
    const lengthSecRef = React.useRef(lengthSec);
    lengthSecRef.current = lengthSec;
    const extensionRef = React.useRef(0);
    /** 已登记"待交还"，等文档长度落地（或下一帧）再真正交还。 */
    const releaseRef = React.useRef<{ readonly docAtRelease: number } | null>(null);
    /** 交还的兜底 rAF（文档长度没变时，layout effect 不会跑）。 */
    const releaseRafRef = React.useRef<number | null>(null);

    const clearExtension = React.useCallback(() => {
        extensionRef.current = 0;
        releaseRef.current = null;
        if (releaseRafRef.current != null) {
            cancelAnimationFrame(releaseRafRef.current);
            releaseRafRef.current = null;
        }
        kernelRef.current?.setGestureScrollExtentSec(0);
    }, [kernelRef]);

    const extendContentTo = React.useCallback(
        (sec: number) => {
            if (!Number.isFinite(sec)) return;
            const documentSec = lengthSecRef.current;
            /*
             * 【关键】目标不能小于文档。
             *
             * 旧实现只和 `extensionRef` 比，于是"在 2 秒处按下并拖动"会把 30 秒的文档
             * 临时改成 4 秒 —— 滚动条的 thumb 立刻按短文档重算，用户看到的是
             * "每次拖拽，总长度都在变"。这里只允许**推远**可滚上限。
             */
            const target = Math.max(extensionRef.current, sec);
            if (!(target > documentSec) || !(target > extensionRef.current)) return;
            releaseRef.current = null;
            if (releaseRafRef.current != null) {
                cancelAnimationFrame(releaseRafRef.current);
                releaseRafRef.current = null;
            }
            extensionRef.current = target;
            kernelRef.current?.setGestureScrollExtentSec(target);
        },
        [kernelRef],
    );

    const releaseContentExtension = React.useCallback(() => {
        if (extensionRef.current === 0) return;
        /*
         * 不在这里立刻把内核缩回 `lengthSecRef.current`。
         *
         * 原因：`commitOps` 刚刚把新的内容长度排进 React，而这一次提交可能改变
         * `lengthSec`。此刻缩回**旧**文档，会先看到一次"缩回旧长度"，下一帧再长到
         * 新长度 —— 那就是"松手时滚动条又跳一下"。
         *
         * 于是只登记"待交还"：文档长度真的变了 ⇒ 下面的 layout effect 当场交还；
         * 没变（取消 / 无 op / 框选 / Alt+点击空）⇒ 下一帧兜底交还。
         */
        releaseRef.current = { docAtRelease: lengthSecRef.current };
        if (releaseRafRef.current != null) cancelAnimationFrame(releaseRafRef.current);
        releaseRafRef.current = requestAnimationFrame(() => {
            releaseRafRef.current = null;
            if (releaseRef.current == null) return;
            clearExtension();
        });
    }, [clearExtension]);

    /*
     * 文档长度落地：写进内核，并在"这一次提交真的改了文档"时交还扩展。
     *
     * 交还必须发生在**新**长度已经写进内核之后，否则会先画一帧"旧文档 + 旧滚动条"。
     */
    React.useLayoutEffect(() => {
        kernel.setLengthSec(lengthSec);
        const release = releaseRef.current;
        if (release == null) return;
        if (Math.abs(lengthSec - release.docAtRelease) > 1e-9) clearExtension();
    }, [clearExtension, kernel, lengthSec]);

    // 卸载：临时延长必须消失（否则它只活在这个内核里，没有意义也不该留）。
    React.useEffect(
        () => () => {
            extensionRef.current = 0;
            releaseRef.current = null;
            if (releaseRafRef.current != null) {
                cancelAnimationFrame(releaseRafRef.current);
                releaseRafRef.current = null;
            }
        },
        [],
    );
    return { lengthSecRef, extendContentTo, releaseContentExtension };
}
