/**
 * 画布图层的**唯一**装配点。
 *
 * # 它替六块画布做同一件事
 *
 * 卷帘的音符层、琴键列、力度行、控制器行、片段边界、播放头叠加层 —— 六块画布
 * 各自写过一遍同样的 25–35 行：量尺寸、算设备像素、改 backing store、取 2D
 * 上下文、设变换、清屏、注册订阅、在 layout 阶段画第一帧。抄六遍的后果不是"代码
 * 难看"，而是**每块画布的时序都可能不一样**：有一块把 `dataRef` 的赋值放进 passive
 * effect，于是它永远画上一帧的数据；有一块没有订阅，于是滚动时它不动。
 *
 * # 时序契约（与 React 的提交顺序绑定）
 *
 * 1. 每次提交后（`useLayoutEffect`，无依赖数组）先写 `dataRef`，再决定要不要画；
 * 2. 画的时候量的是**这块画布**（不是父容器）—— 卷帘的"左键选择有偏移"就是父容器
 *    尺寸与画布尺寸不一致造成的；
 * 3. 变换恒为 `setTransform(dpr, …)`，因此绘制代码里的坐标**永远是 CSS 像素**，
 *    线宽要设备像素的地方自己除 dpr（与 `devicePixelLine` 同一套约定）；
 * 4. 清屏清的是整块 backing store（先复位变换）—— 在缩放变换下清 CSS 盒子会留下
 *    亚像素残影，那正是播放头"发虚"的成因之一。
 *
 * # 什么时候重画
 *
 * - 默认：**每次提交都画**。内容层（音符 / 力度 / 控制器 / 边界）属于这一类 ——
 *   任何一次提交都可能改了它们读的那份数据，而判断"改没改"要付出比画一帧更高的
 *   代价（一千枚音符的逐字段比较）。
 * - 给了 `deps`：只有这些值变化时才画。琴键列属于这一类：它只依赖主题色、字体与
 *   音阶，选中一个音符不该让它重画 128 个键（D-25）。
 * - 订阅（`subscribe`）：视口帧、播放时钟这类"不经过 React"的驱动。
 *
 * `frameCount` 是给渲染预算门禁用的：jsdom 里"无关渲染不重绘"这件事只能数帧。
 */
import React from "react";

import { readDevicePixelRatio } from "../../../utils/devicePixelLine";

/** 一帧的绘制上下文：尺寸是 **CSS 像素**，ctx 已经按 dpr 设好变换。 */
export interface CanvasFrame {
    readonly ctx: CanvasRenderingContext2D;
    /** 画布 CSS 宽度（≥ 1）。 */
    readonly width: number;
    /** 画布 CSS 高度（≥ 1）。 */
    readonly height: number;
    /** 设备像素比（绘制设备像素线宽时要用）。 */
    readonly dpr: number;
}

export interface CanvasLayerOptions<T> {
    /** 这一帧要画的数据（每次渲染的新值；绘制时读的是**已提交**的那一份）。 */
    readonly data: T;
    /** 画一帧。清屏已经做过，这里只管往上画。 */
    readonly paint: (frame: CanvasFrame, data: T) => void;
    /** 额外驱动（视口帧 / 播放时钟）。必须是稳定引用。 */
    readonly subscribe?: (repaint: () => void) => () => void;
    /**
     * 「这次提交需要重画吗」的判据。
     *
     * 缺省 = 每次提交都画（内容层）；给了数组 = 只有元素变化时才画。
     */
    readonly deps?: readonly unknown[];
    /**
     * 尺寸从哪里来。
     *
     * - `rect`（默认）：`getBoundingClientRect`，跟随 transform 后的**视觉**尺寸；
     * - `client`：`clientWidth/clientHeight`，只取 CSS 布局盒（叠加层用 ——
     *   父级的 transform 不该改变它画的线宽）。
     */
    readonly measure?: "rect" | "client";
}

export interface CanvasLayer {
    readonly canvasRef: React.RefObject<HTMLCanvasElement | null>;
    /** 立刻画一帧（事件处理器与外部驱动用）。 */
    readonly repaint: () => void;
    /** 已经画过多少帧（渲染预算门禁的计数器）。 */
    readonly frameCount: () => number;
}

/** 把画布挂上：返回 ref、重绘入口与帧计数。 */
export function useCanvasLayer<T>(options: CanvasLayerOptions<T>): CanvasLayer {
    const { data, paint, subscribe, deps, measure = "rect" } = options;
    const canvasRef = React.useRef<HTMLCanvasElement | null>(null);
    /*
     * 【为什么数据与绘制都走 ref】`repaint` 必须是**稳定引用**：它是订阅的
     * 注销凭据，也是事件处理器里的同一份函数。稳定性靠"函数只读 ref"实现 ——
     * 于是每次渲染只更新 ref 的值，不产生新函数。
     */
    const dataRef = React.useRef(data);
    const paintRef = React.useRef(paint);
    const measureRef = React.useRef(measure);
    const framesRef = React.useRef(0);
    paintRef.current = paint;
    measureRef.current = measure;

    const repaint = React.useCallback(() => {
        const canvas = canvasRef.current;
        if (!canvas) return;
        const useClient = measureRef.current === "client";
        const width = Math.max(
            1,
            Math.round(useClient ? canvas.clientWidth : canvas.getBoundingClientRect().width),
        );
        const height = Math.max(
            1,
            Math.round(useClient ? canvas.clientHeight : canvas.getBoundingClientRect().height),
        );
        const dpr = readDevicePixelRatio();
        const backingWidth = Math.max(1, Math.round(width * dpr));
        const backingHeight = Math.max(1, Math.round(height * dpr));
        if (canvas.width !== backingWidth || canvas.height !== backingHeight) {
            canvas.width = backingWidth;
            canvas.height = backingHeight;
        }
        const ctx = canvas.getContext("2d");
        if (!ctx) return;
        // 清整块 backing store（先复位变换），再按 dpr 设回 CSS 像素坐标系。
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        framesRef.current += 1;
        paintRef.current({ ctx, width, height, dpr }, dataRef.current);
    }, []);

    /** 判据没变就不画（`deps` 缺省时恒为"要画"）。 */
    const lastDepsRef = React.useRef<readonly unknown[] | null>(null);
    const shouldPaint = React.useCallback(() => {
        if (deps === undefined) return true;
        const previous = lastDepsRef.current;
        lastDepsRef.current = deps;
        if (previous === null || previous.length !== deps.length) return true;
        return deps.some((value, index) => !Object.is(value, previous[index]));
    }, [deps]);

    /*
     * 提交后：先写数据，再画。
     *
     * 【为什么两件事必须在同一个 layout effect 里】passive effect 在浏览器绘制之后
     * 才跑；把 `dataRef` 的赋值放进去，画布就永远读上一次提交的数据 —— 选中态、
     * 主题、鬼影都要等下一次视口重绘才上屏。
     */
    React.useLayoutEffect(() => {
        dataRef.current = data;
        if (shouldPaint()) repaint();
    });

    React.useEffect(() => (subscribe ? subscribe(repaint) : undefined), [repaint, subscribe]);

    return { canvasRef, repaint, frameCount: () => framesRef.current };
}
