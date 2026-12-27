/**
 * 捕获带 DOM 的**逐帧写者**（时间轴与参数编辑器共用）。
 *
 * 【为什么是共享模块】两个面板此前各写一份几何：参数编辑器在 `pianoRollKernelHost`
 * 的 `syncCaptureBands` 里（逐帧），时间轴在 `CaptureRangeLayer` 的 React + rAF 里。
 * 同一份「带子该多宽」的规则写两遍，就必然有一边落后（"时间轴带子对了、参数编辑器
 * 不对"这类报告已经出现过两次）。现在只有这一份：池化 div、算矩形、写 transform /
 * width 都在这里，两边只负责给出各自的视口与容器。
 *
 * 【为什么池化】这条路径在**每一帧提交**里都会跑（录制推进时带子必须跟着走）。
 * 每帧重建 DOM 会让浏览器反复分配、也让样式重算抖动；池子只在段数变化时增删，
 * 稳定时只写 transform / width（且写前比较旧字符串，避免无谓的 style 写）。
 */
import { captureBandGeometry } from "../../components/layout/pianoRoll/kernel/scene/captureBandGeometry";

/** 本帧的投影参数（与标尺 / 播放头线同一份视口真值）。 */
export interface CaptureBandViewport {
    pxPerSec: number;
    /** **绘制坐标**（原生滚动 − 同步偏移）；时间轴的内容坐标层传 0。 */
    scrollLeftPx: number;
    viewportWidthPx: number;
    dpr: number;
}

/** 新建带子元素时写死的样式与竖直布局。 */
export interface CaptureBandDomLayout {
    /** 元素标记属性（`data-capture-band` / `data-capture-range-band`）。 */
    readonly attribute: string;
    /** 新建元素的固定样式（不含 transform / width）。 */
    readonly baseStyle: string;
    /** 每段的竖直位置（CSS px）；undefined = 由 `baseStyle` 决定（如 `bottom: 0`）。 */
    readonly top?: number;
    /** 每段的竖直高度（CSS px）；undefined = 由 `baseStyle` 决定。 */
    readonly height?: number;
}

/** 一条带子在当前视口里的矩形（已裁剪、已按设备像素吸附）。 */
export interface CaptureBandRect {
    readonly left: number;
    readonly width: number;
}

/**
 * 把 `bands` 同步到 `container` 的子元素上：逐段一个 div，池化复用。
 *
 * `bands === null` 时清空池子（没有捕获）。容器的 overflow-hidden 负责最终裁剪；
 * `captureBandGeometry` 已按同一份视口裁好可见性（与标尺共用同一份纯函数）。
 */
export function syncCaptureBandElements(
    container: HTMLElement,
    bands: readonly { readonly startSec: number; readonly endSec: number }[] | null,
    viewport: CaptureBandViewport,
    layout: CaptureBandDomLayout,
): void {
    const rects =
        bands === null || !(viewport.viewportWidthPx > 0)
            ? []
            : bands
                  .map((band) =>
                      captureBandGeometry({
                          startSec: band.startSec,
                          endSec: band.endSec,
                          pxPerSec: viewport.pxPerSec,
                          scrollLeftPx: viewport.scrollLeftPx,
                          viewportWidthPx: viewport.viewportWidthPx,
                          dpr: viewport.dpr,
                      }),
                  )
                  .filter((rect) => rect.visible);
    const children = container.children;
    while (children.length < rects.length) {
        const band = document.createElement("div");
        band.setAttribute(layout.attribute, "");
        band.style.cssText = layout.baseStyle;
        container.appendChild(band);
    }
    while (children.length > rects.length) {
        children[children.length - 1].remove();
    }
    for (let index = 0; index < rects.length; index += 1) {
        const element = children[index] as HTMLElement;
        const rect = rects[index];
        // 竖直布局随行高（时间轴的竖直缩放）变化：写前比较，稳定时不写。
        if (layout.top !== undefined) {
            const top = layout.top + "px";
            if (element.style.top !== top) element.style.top = top;
        }
        if (layout.height !== undefined) {
            const height = layout.height + "px";
            if (element.style.height !== height) element.style.height = height;
        }
        const transform = "translateX(" + rect.left + "px)";
        if (element.style.transform !== transform) element.style.transform = transform;
        const width = rect.width + "px";
        if (element.style.width !== width) element.style.width = width;
    }
}
