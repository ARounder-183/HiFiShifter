/**
 * 波形画布（WebGL2 主路径 + Canvas2D 回退）的 React 入口。
 *
 * 【主要内容】组装波形绘制所需的视口状态、调度场景与几何构建、管理渲染器
 * 生命周期（含 WebGL 上下文丢失恢复）、并在视口变化时同步重绘。
 *
 * 【作用】时间线与参数编辑器共用同一块波形面，本组件是它们与底层渲染器
 * 之间唯一的适配层：把「行数据 + 坐标投影」翻译成「场景 → 几何 → 顶点」。
 *
 * 【与其他模块的关系】
 * - 上游：`TimelineWaveformSurface` / `PianoRollWaveformSurface` 组装
 *   `WaveformSceneRow[]` 并传入 `TimelineAxis`。
 * - 横向：所有时间↔像素换算由 `timelineAxis.ts` 提供；本组件在总线驱动时用
 *   总线快照派生 axis（`withAxis`），保证与 DOM 内容层同帧。
 * - 下游：`sceneBuilder.ts` → `geometry.ts` → `surfaceRenderer.ts`。
 */

import { PANEL_REATTACHED_EVENT } from "../components/dock/useDockSlot";
import React from "react";

import { waveformMipmapStore } from "../utils/waveformMipmapStore";
import type { TimelineAxis } from "../components/layout/renderKernel/timelineAxis.ts";
import { withAxis } from "../components/layout/renderKernel/timelineAxis.ts";
import { LAYER_ORDER } from "../components/layout/timeline/runtime/timelineFrameCommitter.ts";
import type { TimelineLayer } from "../components/layout/timeline/runtime/timelineFrameCommitter.ts";
import { fitCssPxToDevicePx } from "../components/layout/renderKernel/canvasRaster.ts";
import { subscribeDevicePixelRatio } from "../hooks/useDevicePixelRatio";
import {
    buildWaveformGeometry,
    readAmplitudeRevision,
    type WaveformAmplitudeMap,
    type WaveformVertexSink,
} from "./geometry";
import {
    canReuseGeometry,
    type WaveformGeometryAnchor,
    type WaveformReuseQuery,
} from "./geometryCache";
import { buildWaveformScene, type WaveformSceneRow } from "./sceneBuilder";
import { computeWaveformWindow } from "./waveformWindow";
import {
    Canvas2dWaveformRenderer,
    WebGl2WaveformRenderer,
    type WaveformSurfaceRenderer,
} from "./surfaceRenderer";
import { frontendLog } from "../services/frontendLog";

export interface WaveformSurfaceProps {
    rows: readonly WaveformSceneRow[];
    heightPx: number;
    /**
     * 统一坐标投影：视口起点、缩放倍率、滚动位置的**唯一来源**。
     * 总线驱动时会被总线快照覆盖 scrollLeftPx / pxPerSec / scrollTopPx。
     * 绘制宽度取 axis.viewportWidthPx（props.widthPx 从未被 draw 使用，已移除）。
     */
    axis: TimelineAxis;
    color: string;
    className?: string;
    style?: React.CSSProperties;
    /** 行 topPx 坐标系（内容绝对）到画布的竖直偏移。
     * 仅在无 viewportSource（非总线驱动）时作为回退值；总线驱动时一律以
     * axis.scrollTopPx 为准。 */
    viewportTopPx?: number;
    /**
     * 视口来源（时间线或参数编辑器的总线）。
     * 提供时由总线的统一帧提交器驱动本图层的同步重绘。
     */
    viewportSource?: {
        getAxis(): TimelineAxis;
        register(layer: TimelineLayer, order: number): () => void;
    };
    /**
     * 幅度映射：把线性峰值投影到本面板纵轴的量纲。
     *
     * 缺省（不传）为线性直投 —— 时间线与绝大多数参数面板的行为。
     * 参数编辑器在「动态（DYN）」面板下传入 dB 映射，使波形与 DYN 曲线、
     * 原声基线共用同一坐标系。
     *
     * ⚠ 该函数**参与几何缓存键**（详见 draw() 内的复用判定）：换参数
     * 面板时必须传一个新引用，否则会复用旧映射构建的几何。
     */
    amplitudeMap?: WaveformAmplitudeMap;
    /**
     * `rows` 的**水平完整性**承诺：视口在水平方向移到任何位置，所需的 clip
     * 都已在 `rows` 中（即上游**不做水平窗口化**）。
     *
     * 【为什么这个承诺能换来一个数量级的性能】它为真时，平移帧可以只做一次
     * `u_viewOrigin` 更新 + `drawArrays`（`repaint()`），成本与 clip 数、
     * 像素列数**完全无关**；为假时每帧都要重建场景与几何（400 clip / 全览实测
     * ≈ 10.8 ms，占满 60 fps 预算的 2/3）。
     *
     * 【缺省 false 是刻意的保守默认】多数调用方的 `rows` 是按当前（量化提交的）
     * 视口窗口裁剪出来的，几何里可能不含刚进入视口的 clip —— 此时复用会把缺了
     * 内容的旧几何平移上去，表现为「波形消失、随滚动又恢复」。承诺为真才解锁
     * 复用，判定细节见 `geometryCache.canReuseGeometry`。
     *
     * 【时间轴为什么可以为真】`TimelineKernelView.waveformClipsByTrackId` 把每条
     * **可见轨道的全部 clip** 都放进 map，不做任何时间窗裁剪，因此视口移到哪儿
     * 都在 `rows` 里。⚠ 若将来上游改成按时间窗裁剪 `rows`，这里必须改回
     * `false`（或让裁剪余量 ≥ 几何余量 + React 提交滞后），否则波形会缺内容。
     */
    rowsCoverViewport?: boolean;
    /**
     * 调用方承诺「rows 已含数据模型的**最后一行**」。
     *
     * 为真时，视口底边越出几何底端的部分是内容终点之外的正确留白，竖直复用
     * 判定的底边检查让位（`geometryCache.canReuseGeometry`）。缺省 false：
     * 纵向窗口化的调用方在滚动提交滞后期间，末行之下可能真有新行要进视口，
     * 底边检查必须保留。
     */
    rowsEndAtContentBottom?: boolean;
}

export const WaveformSurface = React.memo(function WaveformSurface(props: WaveformSurfaceProps) {
    const webglCanvasRef = React.useRef<HTMLCanvasElement | null>(null);
    const fallbackCanvasRef = React.useRef<HTMLCanvasElement | null>(null);
    const webglRendererRef = React.useRef<WebGl2WaveformRenderer | null>(null);
    const fallbackRendererRef = React.useRef<Canvas2dWaveformRenderer | null>(null);
    const rafRef = React.useRef<number | null>(null);
    /**
     * 是否仍挂载。已出队但正在执行的 rAF、或 dispose 之后到达的 viewport paint
     * 仍会调 draw()，而那时 renderer 已被置 null —— 必须在这里挡住，否则解引用
     * 已释放的 renderer（StrictMode 双挂载 / dock 重挂时最容易撞上）。
     */
    const mountedRef = React.useRef(true);
    const drawRef = React.useRef<() => void>(() => {});
    const rootRef = React.useRef<HTMLDivElement | null>(null);
    /**
     * 顶点缓冲槽：跨帧复用，稳态零分配。
     *
     * 此前 `buildWaveformGeometry` 每帧末尾 `slice()` 出一份独立副本
     * （实测 703 KB/帧），而顶点在 `render()` 内上传 GPU 之后 CPU 侧就不
     * 再需要——那份拷贝纯属浪费，反而制造了周期性的 GC 压力。
     * 渲染器不得跨 `render()` 边界持有 `geometry.vertices`。
     */
    const vertexSinkRef = React.useRef<WaveformVertexSink>({ buffer: new Float32Array(0) });
    /**
     * 上一帧的 mipmap 选级（selectLevelStable 的迟滞基准），**按源路径各留一份**。
     *
     * 【为什么不能整个表面共享一个基准】getPeaks 解析器每帧对**每个可见片段**各调
     * 一次，而 `spp = sampleRate / pxPerSec` 带着各自的源采样率：44.1 kHz 与 96 kHz
     * 的片段在同一缩放下理想档位差约 2.18 倍。单一基准会让两个片段的选级互相覆盖
     * —— 迟滞判定"上一帧是哪档"时参照的是另一个片段的选择，表现为一方长期停在比
     * 自己 spp 更粗的档位、另一方则拉取比自己更细的档位，并且逐帧来回改写。按源
     * 路径分开后，迟滞的"上一帧"永远是自己那一帧。每一帧绘制后会把 map 收敛到
     * 本帧仍可见的路径（见 draw 内的裁剪），离场片段的条目不会累积。
     */
    const levelStickyByPathRef = React.useRef<Map<string, 0 | 1 | 2>>(new Map());
    /**
     * 几何缓存的锚点：记录「当前 GPU 上的几何是按什么窗口与缩放构建的」。
     *
     * 判定逻辑本身在 `geometryCache.canReuseGeometry`（纯函数、可单测）；
     * 这里只持有它的输入。任一字段变化或视口越出窗口都必须全量重建。
     */
    const geometryCacheRef = React.useRef<WaveformGeometryAnchor | null>(null);
    const [rendererKind, setRendererKind] = React.useState<"webgl2" | "canvas2d">("webgl2");

    // render 期写 ref 镜像（本仓库热路径既有模式；原出处 TimelineCanvasViewport 已随
    // 旧渲染路径删除，同一手法现仍见于 TimelineKernelView 等命令式绘制组件）。
    // 目的：`draw` 的引用必须稳定——它一旦每渲染都变，下面的 layout effect
    // 就会每帧执行，与视口总线驱动的 paint 重复画一遍。故所有 props 改从
    // ref 读取，`draw` 的依赖里只剩真正会变的东西。
    const propsRef = React.useRef(props);
    propsRef.current = props;

    const invalidate = React.useCallback(() => {
        if (!mountedRef.current || rafRef.current != null) return;
        rafRef.current = requestAnimationFrame(() => {
            rafRef.current = null;
            if (!mountedRef.current) return;
            drawRef.current();
        });
    }, []);

    /**
     * 同步绘制并撤掉挂起的 rAF。
     *
     * 【为什么同步画完要撤 rAF】layout effect / 总线 paint 会同步 draw；此前
     * `invalidate()` 排入且尚未到期的 rAF 不会被取消，同帧再画一次（通常命中
     * canReuse 走轻量 repaint，但 canvas2d 回退路径是一次完整重放）。
     */
    const drawNowAndCancelScheduled = React.useCallback(() => {
        if (rafRef.current != null) {
            cancelAnimationFrame(rafRef.current);
            rafRef.current = null;
        }
        if (!mountedRef.current) return;
        drawRef.current();
    }, []);

    /**
     * 停靠层把面板宿主搬回来时必须重绘。
     *
     * 【为什么这条不能省】搬移会把画布从文档里摘出去，浏览器随即丢掉它的 backing
     * store；搬回来时尺寸、dpr、数据全都没变 —— 上面每一条重绘依据都不会触发，
     * 于是波形一直空白，直到用户滚动或缩放。
     */
    React.useEffect(() => {
        window.addEventListener(PANEL_REATTACHED_EVENT, invalidate);
        return () => window.removeEventListener(PANEL_REATTACHED_EVENT, invalidate);
    }, [invalidate]);

    /**
     * DPR 变化（浏览器缩放 / 显示器切换）必须触发一次重绘。
     *
     * 【为什么需要】dpr 参与绘制结果的三处：包络列按设备像素网格枚举、dpr
     * 又是几何缓存键的一部分（`canReuseGeometry` 第 1 组），画布物理尺寸也
     * 随 dpr 变化（`rasterize`）。但 dpr 变化不带来任何 props / 视口变化，
     * 且 **`ResizeObserver` 不会触发**（它观察 CSS 布局盒，纯 dpr 变化不改
     * CSS 尺寸）—— 没有这条订阅，缩放/换屏后波形会停留在旧 dpr 的几何与
     * 画布尺寸上（发虚/糊边），直到下一次滚动或缩放才有机会重画。
     *
     * `draw()` 每帧现读 `window.devicePixelRatio`，故回调里只需作废几何缓存
     * 并请求重绘；换绑逻辑（`(resolution: N dppx)` 只在离开 N 时触发一次，
     * 必须用新 dpr 重新订阅）由 `subscribeDevicePixelRatio` 统一承担。
     */
    React.useEffect(
        () =>
            subscribeDevicePixelRatio(() => {
                geometryCacheRef.current = null;
                invalidate();
            }),
        [invalidate],
    );

    /**
     * 绘制一帧波形。
     *
     * 流程：
     * 1. 取视口快照（总线驱动时用总线快照，否则用 props.axis）；
     * 2. **复用判定**（`geometryCache.canReuseGeometry`）：缩放、尺寸、行数据、
     *    颜色、幅度映射都没变，调用方承诺了 `rowsCoverViewport`，且视口矩形仍落在
     *    已构建的「窗口 + 余量」之内 → 走 `repaint()`，只更新视口原点，不重建场景
     *    与几何（WebGL 路径退化为一次 uniform 更新 + drawArrays，成本与 clip 数
     *    完全无关）；
     * 3. 否则按窗口重建场景与几何，再 `render()`。
     *
     * 也就是说：**平移（水平或竖直）只要没滚出余量窗口就不重建**，这是「大量
     * 波形下拖动时间轴仍然顺滑」的关键；重建只发生在缩放、尺寸变化、行窗口切换、
     * clip 编辑、峰值数据到达，以及视口滚出余量窗口时。
     *
     * 【坐标系】几何顶点是**窗口局部坐标** = 内容坐标 − 窗口左上角。实现上
     * 不给 `buildWaveformScene` 改签名，而是传一个派生 axis：
     * `scrollLeftPx = windowStartPx`、`viewportWidthPx = windowWidthPx`
     * —— 于是它的 `secToViewportPx()` 恰好产出 `contentPx − windowStart`，
     * 即窗口局部坐标；`viewportStartSec/EndSec` 也自然落在窗口上，裁剪语义
     * 原样成立。竖直方向同理（`viewportTopPx = windowTopPx`）。
     * 屏幕上最终位置 = 局部坐标 − 视口原点，其中
     * `视口原点 = scrollLeft − windowStart`（竖直同理）。
     *
     * 【为什么只对水平方向留余量】竖直方向的行集合由 React 窗口化给出，本身
     * 已带 4 行 overscan；再留竖直余量只会多建不存在的行，所以竖直窗口直接
     * 取行数据的实际覆盖范围。
     *
     * 依赖说明：props 一律经 `propsRef` 读取，**不进依赖**——否则每次父组件
     * 渲染都会换掉本函数引用，让下方 layout effect 每帧触发一次与总线 paint
     * 重复的全量重绘。
     */
    const draw = React.useCallback(() => {
        const props = propsRef.current;
        // 总线驱动时以总线投影为准：滚动事件在绘制前触发，sticky 波形面必须与
        // 原生滚动的 DOM 内容层在同一帧提交位移（DAW 式无缝滚动）。
        const source = props.viewportSource;
        const axis = source ? source.getAxis() : props.axis;
        const pxPerSec = axis.pxPerSec;
        const dpr = window.devicePixelRatio || 1;
        // 绘制坐标系尺寸 = 整数设备像素 / dpr（`fitCssPxToDevicePx`）。两个作用：
        // 1. 与 `rasterize` 写回画布样式的值**完全一致**，几何坐标与画布内容
        //    严格 1:1，也与同容器上的 GL 网格层严格同尺寸（不再差 1 物理像素）；
        // 2. 吸附到设备像素后，容器宽度的亚像素抖动被吸收，几何缓存键稳定。
        // 【为什么不能 floor / ceil】旧实现宽取 floor、高取 ceil，方向相反且都不是
        // `round`：物理尺寸与 GL 层系统性错开，叠加后互相错位。取整只允许发生在
        // 设备像素空间（由 `rasterize` 统一完成），此处不再做任何 CSS 空间取整。
        const widthPx = fitCssPxToDevicePx(axis.viewportWidthPx, dpr);
        const heightPx = fitCssPxToDevicePx(props.heightPx, dpr);
        const scrollLeftPx = axis.scrollLeftPx;
        // 竖直锚点：行坐标是内容绝对值，滚动容器竖直滚动时必须同步平移，
        // 否则波形与 DOM Clip 在竖直方向分层。
        const scrollTopPx = source ? axis.scrollTopPx : (props.viewportTopPx ?? 0);

        const cache = geometryCacheRef.current;

        // 幅度映射修订号：引用不变也可能内部数据已变（响度映射的延迟取值），
        // 必须在复用判定之前取一次，并在重建时写入缓存。
        const amplitudeRevision = readAmplitudeRevision(props.amplitudeMap);
        // 复用判定是纯函数（见 geometryCache.canReuseGeometry）：它为真时本帧
        // 只更新一次 `u_viewOrigin` 并重发 draw call，成本与 clip 数、像素列数
        // **完全无关**；为假时才重建场景与几何。
        //
        // 判定的两组条件（锚点全等 + 视口仍落在构建窗口内）之外，还要求调用方
        // 承诺 `rowsCoverViewport`——即 rows 在水平方向不做窗口化，视口移到哪儿
        // 所需的 clip 都在里面。缺省 false（保守）：水平窗口化的调用方（参数
        // 编辑器）的 rows 会滞后于真值，复用会把缺内容的旧几何平移上去。
        const reuseQuery: WaveformReuseQuery = {
            pxPerSec,
            widthPx,
            heightPx,
            dpr,
            rows: props.rows,
            color: props.color,
            rendererKind,
            amplitudeMap: props.amplitudeMap,
            amplitudeRevision,
            scrollLeftPx,
            scrollTopPx,
            rowsCoverViewport: props.rowsCoverViewport === true,
            rowsEndAtContentBottom: props.rowsEndAtContentBottom === true,
        };

        if (canReuseGeometry(cache, reuseQuery) && cache !== null) {
            const renderer = cache.rendererKind === "webgl2" ? webglRendererRef.current : null;
            const active = renderer ?? fallbackRendererRef.current;
            if (active !== null) {
                active.repaint(
                    widthPx,
                    heightPx,
                    dpr,
                    scrollLeftPx - cache.windowStartPx,
                    scrollTopPx - cache.windowTopPx,
                );
                return;
            }
        }

        // ── 全量重建 ──────────────────────────────────────────────
        // 几何窗口与渲染原点由 `computeWaveformWindow` 统一计算。那里保证
        // **原点是整数个物理像素** —— 否则渲染器对原点的吸附会留下小数残差，
        // 整幅波形相对网格 / Clip 平移最多半个物理像素；水平余量随视口宽度变化，
        // 于是拖动窗口宽度时波形会反复跳变（详见该模块的文件头推导）。
        let firstRowTopPx = Number.POSITIVE_INFINITY;
        // 几何的**真实覆盖底端**：几何只画各行波形带，覆盖到
        // 「行顶 + 带内偏移 + 带高」为止。此前用「(末行 top − 首行 top) ÷ 行数」
        // 的平均行高外推底端、再加视口高作余量 —— 平均隐含行间距均匀的假设，
        // 余量则干脆高估覆盖；两者都会让竖直复用判定放过「视口底边越出几何」
        // 的帧，越出部分没有几何可画（快速竖直平移时视口底部出现空白条）。
        let geometryBottomPx = Number.NEGATIVE_INFINITY;
        for (const row of props.rows) {
            if (row.topPx < firstRowTopPx) firstRowTopPx = row.topPx;
            const bandBottomPx = row.topPx + row.waveformTopPx + row.waveformHeightPx;
            if (bandBottomPx > geometryBottomPx) geometryBottomPx = bandBottomPx;
        }
        const geometryWindow = computeWaveformWindow({
            scrollLeftPx,
            scrollTopPx,
            widthPx,
            heightPx,
            dpr,
            horizontalOverscan: rendererKind === "webgl2",
            firstRowTopPx,
            geometryBottomPx,
        });
        const { windowStartPx, windowEndPx, windowTopPx, windowBottomPx } = geometryWindow;

        const scene = buildWaveformScene({
            axis: withAxis(axis, {
                pxPerSec,
                scrollLeftPx: windowStartPx,
                scrollTopPx: windowTopPx,
                viewportWidthPx: windowEndPx - windowStartPx,
            }),
            widthPx: windowEndPx - windowStartPx,
            viewportTopPx: windowTopPx,
            rows: props.rows,
        });
        // 本帧仍出现的源路径：迟滞基准按路径各留一份，绘制后把 map 收敛到这份
        // 集合（离场片段的条目不累积；条目本身只是一个小整数，但源文件数量在
        // 长会话里可以很大）。
        const usedStickyPaths = new Set<string>();
        const geometry = buildWaveformGeometry({
            scene,
            color: props.color,
            getPeaks: (
                sourcePath,
                sampleRate,
                sourceStartSec,
                sourceDurationSec,
                channelMode,
                sourceChannels,
            ) => {
                // 迟滞选级：spp 在阈值附近时 selectLevel 会在两档间来回跳变
                // （每次跳变都拉取不同级别的 peaks → 几何反复重建）；用上一帧
                // 的选级做迟滞（与 mipmap store 的 selectLevelStable 同参数）。
                // 基准按**源路径**取 —— 见 levelStickyByPathRef 的说明。
                const spp = Math.max(1, Math.round(sampleRate / Math.max(1e-6, pxPerSec)));
                const previousLevel = levelStickyByPathRef.current.get(sourcePath) ?? null;
                usedStickyPaths.add(sourcePath);
                let level = waveformMipmapStore.selectLevelStable(spp, previousLevel);
                // 【选级必须等目标级别的数据到位】
                //
                // 迟滞选级只看 `spp`；目标级别尚未加载时 `getBestSliceView` 会退回
                // **另一个**级别，而那份数据覆盖的时长与本帧窗口不匹配，几何只能用上
                // 其中一部分——波形在这一帧"缺一截 / 变稀"，数据到达后又恢复。缩放
                // 过程中就看成一闪一闪。实测（级别 0→1 切档那一帧）：请求级别
                // `getPeaks(...) === null`（未加载，走了 fallback）。
                //
                // 因此目标级别没数据时**保持上一帧的级别**（画出来的内容与 fallback 相同，
                // 但级别不再来回跳），并借这次调用**发起该级别的加载**（`getPeaks` 对
                // 未加载级别会触发取数，见 mipmap store 的实现）；等它真正到位再切档。
                if (
                    previousLevel != null &&
                    level !== previousLevel &&
                    waveformMipmapStore.getPeaks(sourcePath, level) === null
                ) {
                    level = previousLevel;
                }
                levelStickyByPathRef.current.set(sourcePath, level);
                return waveformMipmapStore.getBestSliceView(
                    sourcePath,
                    level,
                    sourceStartSec,
                    sourceDurationSec,
                    channelMode,
                    sourceChannels,
                );
            },
            sink: vertexSinkRef.current,
            amplitudeMap: props.amplitudeMap,
            // 包络列按设备像素网格枚举（见 waveformColumnWidthDevicePx）：
            // 非整数 dpr 下若仍按 CSS 像素枚举，列宽会在 1~2 物理像素间抖动。
            dpr,
        });

        // 迟滞基准收敛到本帧仍可见的源路径（见 usedStickyPaths 的说明）。
        if (levelStickyByPathRef.current.size !== usedStickyPaths.size) {
            for (const path of levelStickyByPathRef.current.keys()) {
                if (!usedStickyPaths.has(path)) {
                    levelStickyByPathRef.current.delete(path);
                }
            }
        }

        // 渲染原点取自 `computeWaveformWindow`（= 视口左上角的窗口局部坐标）。
        // 它恒为整数个物理像素，渲染器对它的吸附因此是恒等操作 —— 波形不会随
        // 视口宽度变化而整体平移（详见该模块的文件头）。
        const originXPx = geometryWindow.originXPx;
        const originYPx = geometryWindow.originYPx;
        const commitCache = (renderer: WaveformSurfaceRenderer): void => {
            geometryCacheRef.current = {
                pxPerSec,
                widthPx,
                heightPx,
                dpr,
                rows: props.rows,
                color: props.color,
                rendererKind: renderer.kind,
                amplitudeMap: props.amplitudeMap,
                amplitudeRevision,
                windowStartPx,
                windowEndPx,
                windowTopPx,
                windowBottomPx,
            };
        };

        if (rendererKind === "webgl2" && webglRendererRef.current) {
            try {
                webglRendererRef.current.render(
                    geometry,
                    widthPx,
                    heightPx,
                    dpr,
                    originXPx,
                    originYPx,
                );
                commitCache(webglRendererRef.current);
                return;
            } catch (error) {
                frontendLog(
                    "warn",
                    "[WaveformSurface] WebGL2 render failed; using Canvas 2D",
                    error,
                );
                setRendererKind("canvas2d");
            }
        }
        if (fallbackRendererRef.current) {
            fallbackRendererRef.current.render(
                geometry,
                widthPx,
                heightPx,
                dpr,
                originXPx,
                originYPx,
            );
            commitCache(fallbackRendererRef.current);
        }
    }, [rendererKind]);

    /**
     * 视觉输入（行数据 / 颜色 / 尺寸 / 缩放）变化时必须在 layout effect
     * 内同步重绘：Clip 拖拽、trim/stretch、行窗口切换都由 React 在同一
     * commit 中更新 Clip DOM 与 Clip 体画布，波形面若再经 rAF 延迟一帧，
     * 就会在编辑手势中相对 Clip“甩出去”。
     * 视口滚动由 timelineViewportBus 的同步订阅负责，这里不重复绘制。
     *
     * **总线驱动时只把「缩放」留在签名里，滚动剔掉。**
     *
     * 总线驱动时视口取自 `source.getAxis()`，scrollLeft / scrollTop / 视口宽
     * 的变化都会 emit（滚动事件、ResizeObserver，时间线还有每帧对账兜底），
     * 因此它们不必进签名——放进来的话，滚动每帧都是一个新 axis 对象，于是每
     * 帧在总线 paint 之外又全量重绘一次，这正是 P1 要消除的重复绘制。
     *
     * 但**缩放不能剔**：参数编辑器缩放只 `flushSync` 写 state
     * （`usePianoRollPanelModel` 的缩放提交），若锚点恰好让 scrollLeft 不变就不会触发
     * 原生 scroll 事件 → 不 emit → 波形停帧。故单独保留 `pxPerSec`。
     * 非总线驱动时 axis 是唯一视口来源，整体进签名。
     */
    const visualSignature = React.useMemo(
        () => ({
            rows: props.rows,
            color: props.color,
            heightPx: props.heightPx,
            viewportTopPx: props.viewportTopPx,
            pxPerSec: props.axis.pxPerSec,
            axis: props.viewportSource ? null : props.axis,
            // 幅度映射参与签名：参数编辑器在「动态」面板下切换参数时换引用，
            // 必须触发一次重绘 —— 总线驱动模式下没有滚动/缩放就不会有其它
            // 的 draw() 入口，漏掉它会让波形停留在上一参数的映射结果上
            // （表现为"编辑动态时波形不更新"）。
            amplitudeMap: props.amplitudeMap,
        }),
        [
            props.rows,
            props.color,
            props.heightPx,
            props.viewportTopPx,
            props.axis,
            props.viewportSource,
            props.amplitudeMap,
        ],
    );
    const previousVisualSignatureRef = React.useRef(visualSignature);

    React.useLayoutEffect(() => {
        drawRef.current = draw;
        const busDriven = props.viewportSource != null;
        if (!busDriven || previousVisualSignatureRef.current !== visualSignature) {
            previousVisualSignatureRef.current = visualSignature;
            drawNowAndCancelScheduled();
        }
    }, [draw, props.viewportSource, rendererKind, visualSignature, drawNowAndCancelScheduled]);

    React.useEffect(() => {
        const fallbackCanvas = fallbackCanvasRef.current;
        const webglCanvas = webglCanvasRef.current;
        if (!fallbackCanvas || !webglCanvas) return;
        // 几何缓存必须随渲染器一起作废：新渲染器的顶点缓冲是空的，而缓存
        // 只认「缩放 / 尺寸 / 行数据 / 窗口」，不知道 GPU 侧已经重置。留着
        // 它会让首帧走 repaint、画出 0 个顶点（波形空白）。
        geometryCacheRef.current = null;
        fallbackRendererRef.current = new Canvas2dWaveformRenderer(fallbackCanvas);
        try {
            webglRendererRef.current = new WebGl2WaveformRenderer(webglCanvas);
            setRendererKind("webgl2");
        } catch (error) {
            frontendLog("warn", "[WaveformSurface] WebGL2 unavailable; using Canvas 2D", error);
            setRendererKind("canvas2d");
        }
        invalidate();

        const onContextLost = (event: Event) => {
            event.preventDefault();
            geometryCacheRef.current = null;
            setRendererKind("canvas2d");
            invalidate();
        };
        const onContextRestored = () => {
            try {
                webglRendererRef.current?.dispose();
                webglRendererRef.current = new WebGl2WaveformRenderer(webglCanvas);
                // 上下文丢失后 GPU 侧缓冲随之中断，必须重新上传。
                geometryCacheRef.current = null;
                setRendererKind("webgl2");
            } catch {
                setRendererKind("canvas2d");
            }
            invalidate();
        };
        webglCanvas.addEventListener("webglcontextlost", onContextLost);
        webglCanvas.addEventListener("webglcontextrestored", onContextRestored);

        return () => {
            webglCanvas.removeEventListener("webglcontextlost", onContextLost);
            webglCanvas.removeEventListener("webglcontextrestored", onContextRestored);
            webglRendererRef.current?.dispose();
            fallbackRendererRef.current?.dispose();
            webglRendererRef.current = null;
            fallbackRendererRef.current = null;
        };
    }, [invalidate]);

    React.useEffect(() => {
        const sourcePaths = Array.from(
            new Set(
                props.rows.flatMap((row) =>
                    row.clips.map((clip) => clip.sourcePath).filter(Boolean),
                ),
            ),
        );
        if (sourcePaths.length > 0) void waveformMipmapStore.batchPreload(sourcePaths);
    }, [props.rows]);

    React.useEffect(() => {
        const needed = new Set(
            props.rows.flatMap((row) => row.clips.map((clip) => clip.sourcePath)),
        );
        return waveformMipmapStore.addListener((sourcePath, status) => {
            if (!needed.has(sourcePath)) {
                // 不可见文件的驱逐：只需释放几何缓存里钉住的 subarray 视图
                // （buffer 已被淘汰），不触发数据型重建 —— 下一次因滚动/缩放
                // 发生的重绘自然会重建。
                if (status === "evicted") {
                    geometryCacheRef.current = null;
                }
                return;
            }
            // 数据就绪（done）或可见数据被驱逐（evicted）都会改变几何结果。
            // 「余量窗口」复用判定只看 rows 引用 / axis / 尺寸（见 draw 内
            // canReuse），不感知峰值数据是否已加载——若只 invalidate，draw 会
            // 命中 canReuse 走 repaint()，把**数据缺失时**构建的空几何原样
            // 重画一遍：表现为打开工程/导入音频并分析完成后波形仍空白，要等
            // 滚动滚出余量或缩放才出现。必须先作废几何缓存强制全量重建。
            // （7286592a 修的是视口宽度不发布，本处是同一症状的第二个根源。）
            if (status !== "done" && status !== "evicted") return;
            geometryCacheRef.current = null;
            invalidate();
        });
    }, [invalidate, props.rows]);

    React.useEffect(() => {
        const source = props.viewportSource;
        if (!source) return;
        const apply = () => {
            // 同步绘制：滚动事件在绘制前触发，波形面必须与原生滚动的 DOM
            // 内容层在同一帧内提交位移（DAW 式无缝滚动），禁止 rAF 延迟。
            drawNowAndCancelScheduled();
        };
        apply();
        // 注册到统一帧提交器：由它保证本图层与网格 / clip 体的绘制顺序固定，
        // 且同一帧内重复的视口提交只触发一次重绘。
        return source.register({ name: "waveform", paint: apply }, LAYER_ORDER.waveform);
    }, [props.viewportSource, drawNowAndCancelScheduled]);

    React.useEffect(() => {
        // StrictMode 双挂载：cleanup 置 false 后第二次挂载必须重新置 true。
        mountedRef.current = true;
        return () => {
            mountedRef.current = false;
            if (rafRef.current != null) {
                cancelAnimationFrame(rafRef.current);
                rafRef.current = null;
            }
        };
    }, []);

    const commonStyle: React.CSSProperties = {
        position: "absolute",
        inset: 0,
        pointerEvents: "none",
        ...props.style,
    };
    return (
        <div
            ref={rootRef}
            className={props.className}
            style={commonStyle}
            data-waveform-renderer={rendererKind}
        >
            <canvas
                aria-hidden="true"
                ref={webglCanvasRef}
                style={{
                    position: "absolute",
                    inset: 0,
                    opacity: rendererKind === "webgl2" ? 1 : 0,
                }}
            />
            <canvas
                aria-hidden="true"
                ref={fallbackCanvasRef}
                style={{
                    position: "absolute",
                    inset: 0,
                    opacity: rendererKind === "canvas2d" ? 1 : 0,
                }}
            />
        </div>
    );
});
