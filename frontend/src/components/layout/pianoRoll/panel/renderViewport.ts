/**
 * 参数编辑器的**渲染视口**：一帧之内所有绘制层共享的唯一投影。
 *
 * # 为什么必须只有一份
 *
 * 在此之前，"当前视口"有两个镜像：主画布 / 网格 / 轴列读 `pitchViewRef` 与
 * `paramViewsRef`，而参数编辑器里的 MIDI 背景层读 `pianoRollInteractionViewportBus`。
 * 两份镜像靠"写 ref 的时候顺手发布一下"维持同步，而**写 ref 的路径不止一条**：
 * 竖向逐帧回写（`onScrollTopFrame`）只写 ref、不发布，于是每滚动一帧，背景层就
 * 落后一帧；缩放路径若不经 `onFrame`，总线里的 `pxPerSec` 会停在旧值，偏移量
 * 随片段位置线性增大。用户看到的就是"MIDI 投影水平与竖直都在漂"。
 *
 * 修法不是"给偏移加个补偿"，而是**只留一个发布者**：`drawPianoRollFrame` 在
 * 每帧绘制之前，把它自己即将使用的那份投影原样发布出来。任何图层（主画布、
 * 波形、网格、轴列、MIDI 背景层、读数）都读同一份 —— 相对位移在结构上恒为 0。
 *
 * # 为什么轴也一起发布
 *
 * `createTimelineAxis` 是纯函数，但"用同样的入参再建一次"是一条**约定**，
 * 而约定会被破坏（历史上有过先除后乘与先乘后减两种写法）。把 axis 作为视口的
 * 派生字段发布，消费者拿到的就是主画布用的那一个对象 —— 不再是约定，而是同一性。
 *
 * # 谁可以发布
 *
 * 只有两处（`renderViewport.source.test.ts` 静态钉住）：
 * 1. `drawPianoRollFrame` 的入口（主画布即将绘制之前）；
 * 2. `usePianoRollScrollKernel` 的 `onScrollTopFrame`（竖向真值回写后，
 *    让"本帧稍后要画的"与"已经发布的"先对齐）。
 *
 * 手势重放需要的是另一件事（"拖拽中指针位置不变时重算内容坐标"），它读
 * `pianoRollGestureViewportBus`，与绘制无关，也不再有任何绘制层订阅它。
 */
import { createTimelineAxis, type TimelineAxis } from "../../renderKernel/timelineAxis";
import {
    resolvePianoRollSurfaceFrame,
    type PianoRollSurfaceFrame,
} from "../../../../features/midiEditor/projection/surfaceFrame";

/** 一帧的渲染视口（含派生轴）。 */
export interface PianoRollRenderViewport {
    /** 当前编辑的参数（只有 `pitch` 时 MIDI 背景层才画）。 */
    readonly param: string;
    /** 水平缩放：每秒多少 CSS 像素（**内核真值**，不是渲染期 ref）。 */
    readonly pxPerSec: number;
    /** 水平滚动位置（绘制坐标，已含与时间轴同步的偏移）。 */
    readonly scrollLeftPx: number;
    /** 可视区宽度（CSS 像素）。 */
    readonly widthPx: number;
    /** 可视区高度（CSS 像素）。 */
    readonly heightPx: number;
    /** 竖直值域中心。 */
    readonly valueCenter: number;
    /** 竖直值域跨度（半音 / 参数单位）。 */
    readonly valueSpan: number;
    /** 设备像素比。 */
    readonly dpr: number;
    /** 由上面这些标量派生的唯一轴；消费者不得自行重建。 */
    readonly axis: TimelineAxis;
    /** 本帧主画布使用的完整表面帧（axis + pitchLattice + 精确尺寸）。 */
    readonly surfaceFrame: PianoRollSurfaceFrame;
    /** 单调递增：任何字段变化 +1。绘制层可用它做 memo 键。 */
    readonly revision: number;
}

/** 发布入参：派生字段（axis / revision）由本模块填。 */
export type PianoRollRenderViewportInput = Omit<
    PianoRollRenderViewport,
    "axis" | "surfaceFrame" | "revision"
> & {
    /** 主画布这一帧的完整表面帧（由 `drawPianoRollFrame` 构造）。 */
    readonly surfaceFrame?: PianoRollSurfaceFrame;
};

const EMPTY_INPUT: PianoRollRenderViewportInput = {
    param: "pitch",
    pxPerSec: 150,
    scrollLeftPx: 0,
    widthPx: 1,
    heightPx: 1,
    valueCenter: 60,
    valueSpan: 24,
    dpr: 1,
    surfaceFrame: {
        axis: createTimelineAxis({
            pxPerSec: 150,
            scrollLeftPx: 0,
            viewportWidthPx: 1,
            dpr: 1,
        }),
        pitchLattice: {
            mode: "absolute",
            heightPx: 1,
            dpr: 1,
            rowHeightPx: 1,
            rowDevicePx: 1,
            edgePx: () => 0,
            topPx: () => 0,
            bottomPx: () => 1,
            centerPx: () => 0.5,
            centerRawPx: () => 0.5,
            blockHeightPx: 1,
            rowSpanPx: () => 1,
            firstPitch: 0,
            lastPitch: 0,
            rows: 1,
            compressed: true,
        },
        widthPx: 1,
        heightPx: 1,
        dpr: 1,
    },
};

function derive(input: PianoRollRenderViewportInput, revision: number): PianoRollRenderViewport {
    const { surfaceFrame: inputFrame, ...scalars } = input;
    const axis = createTimelineAxis({
        pxPerSec: input.pxPerSec,
        scrollLeftPx: input.scrollLeftPx,
        viewportWidthPx: input.widthPx,
        dpr: input.dpr,
    });
    const surfaceFrame: PianoRollSurfaceFrame = inputFrame
        ? { ...inputFrame, axis }
        : resolvePianoRollSurfaceFrame({
              axis,
              pitchAxis: {
                  mode: "absolute",
                  valueCenter: input.valueCenter,
                  valueSpan: input.valueSpan,
              },
              widthPx: input.widthPx,
              heightPx: input.heightPx,
              dpr: input.dpr,
          });
    return Object.freeze({
        ...scalars,
        axis,
        surfaceFrame,
        revision,
    });
}

let current: PianoRollRenderViewport = derive(EMPTY_INPUT, 0);
const listeners = new Set<(next: PianoRollRenderViewport) => void>();

/** 两份入参是否投影到同一像素结果（派生字段不参与比较）。 */
export function isSameRenderViewport(
    a: PianoRollRenderViewportInput,
    b: PianoRollRenderViewportInput,
): boolean {
    return (
        a.param === b.param &&
        a.pxPerSec === b.pxPerSec &&
        a.scrollLeftPx === b.scrollLeftPx &&
        a.widthPx === b.widthPx &&
        a.heightPx === b.heightPx &&
        a.valueCenter === b.valueCenter &&
        a.valueSpan === b.valueSpan &&
        a.dpr === b.dpr
    );
}

/**
 * 发布一帧的渲染视口。
 *
 * 【同步通知】订阅者必须在本任务内重绘：MIDI 背景层与主画布是两张 canvas，
 * 中间隔一个微任务就会在滚动时差一帧 —— 那正是"滚动中投影在漂"的观感来源。
 *
 * 【值不变不广播】滚动帧里同一个视口可能被提交多次（竖向回写 + 帧提交），
 * 重复广播等于让背景层每帧多画一次。
 *
 * @param next 本帧的标量视口。
 * @returns 生效后的视口（可能是上一份，如果这次没有变化）。
 */
export function publishRenderViewport(next: PianoRollRenderViewportInput): PianoRollRenderViewport {
    if (isSameRenderViewport(current, next)) return current;
    current = derive(next, current.revision + 1);
    for (const listener of listeners) listener(current);
    return current;
}

/** 读取当前视口（同步；挂载瞬间读到的是空视口，见 `EMPTY_INPUT`）。 */
export function readRenderViewport(): PianoRollRenderViewport {
    return current;
}

/** 订阅视口变化（同步回调）。返回取消订阅。 */
export function subscribeRenderViewport(fn: (next: PianoRollRenderViewport) => void): () => void {
    listeners.add(fn);
    return () => {
        listeners.delete(fn);
    };
}

/** 仅测试用：把模块级状态复位（模块是进程级单例）。 */
export function resetRenderViewportForTests(): void {
    current = derive(EMPTY_INPUT, 0);
    listeners.clear();
}
