/**
 * 滑块原语 —— 滑块的**唯一**实现。
 *
 * 【它内建了什么】
 *   1. **滚轮步进**：20 个滑块里有 4 个（全是 Radix `Slider`）完全不能滚轮调值；
 *   2. **精细调整修饰键**：5 个 Radix `Slider` 全部不支持；
 *   3. **统一外观**：15 个裸 `range` 里有 14 个没带 `.qt-range`，渲染成浏览器
 *      默认样式 —— 与应用其余部分格格不入。
 *
 * 统一走 Radix `Slider`（自带主题适配与键盘支持），因此不再需要 `.qt-range`
 * 这个为裸 `range` 准备的类。已有的裸 `range` 迁过来即可，不必逐个补 class。
 *
 * 【为什么不用裸 `range`】Radix `Slider` 已支持方向键/Home/End 与正确的
 * 无障碍角色；裸 `range` 的样式与键盘行为都要自己补，正是当初 14 处漏掉
 * `.qt-range` 的原因。
 */
import { Slider } from "@radix-ui/themes";
import type { ReactNode } from "react";

import { cx } from "./cx";
import { stepFor, stepValue, type StepUnit } from "./stepPolicy";
import { useFineAdjustModifier } from "./useFineAdjustModifier";
import { useNonPassiveWheel } from "../utils/useNonPassiveWheel";
import { wheelPolicyAllows, type WheelPolicy } from "../utils/wheelPolicy";
import { useFrameCommitter, useWheelStepAccumulator } from "./useFrameCommit";
import { radixSizeFor, useDensity, type AppDensity } from "./density";

/**
 * 滑块头的**装饰盒高**（CSS px）——滑块头本体加上它的焦点环。
 *
 * 由 Radix 的两条公式推出（`@radix-ui/themes/src/components/slider.css`）：
 *   `--slider-track-size`：size 1 = `space-2 × 0.75` = 6px，size 2 = `space-2` = 8px
 *   `--slider-thumb-size` = track + `space-1`  → size 1 = 10px，size 2 = 12px
 *   可见滑块头（`::after`）= thumb + 2 × (0.25 × track) → size 1 = 13px，size 2 = 16px
 * 即 `thumb + 0.5 × track`。盒高必须 ≥ 可见滑块头，否则滑块头上下会被裁平。
 *
 * 盒高同时也是**行高**（同一行里的读数文字也是 16px），因此不能再往上加：
 * 横向的余量走 `padding-inline`，纵向的焦点环走内嵌（见 `index.css` 的
 * `.hs-slider-box`）。
 */
/**
 * 各尺寸档的装饰盒高度（px）。
 *
 * `"3"` 是**触摸形态**用的档（Radix size=3，40px 控件）—— 它需要比桌面两档更高的
 * 装饰盒，否则滑块头在 40px 的控件里显得贴边。桌面永远用不到这一档
 * （`radixSizeFor` 只在触摸输入下返回 "3"）。
 */
const DECORATION_BOX_PX: Record<"1" | "2" | "3", number> = { "1": 13, "2": 16, "3": 24 };

export interface AppSliderProps {
    value: number;
    /** 拖动/滚轮过程中的实时回调（轻量，用于预览）。 */
    onChange: (next: number) => void;
    /**
     * 松手 / 滚轮一格后的提交回调（用于落盘、checkpoint、IPC）。
     * 省略时只在 `onChange` 上报。
     */
    onCommit?: (next: number) => void;
    /**
     * 单位语义，决定滚轮步长。
     * 拖动/方向键默认步长为 1；连续轴用 `step` 显式覆盖（例如曲率 0.01）。
     * 滚轮仍走粗/精步长：例如曲率的粗调 0.05、精调 0.01。
     */
    unit: StepUnit;
    min: number;
    max: number;
    /**
     * 拖动 / 方向键的数值步长；缺省 1（保持所有既有调用点不变）。
     * 需要小数连续轴时显式传入，例如曲率 0.01。
     */
    step?: number;
    disabled?: boolean;
    ariaLabel?: string;
    /** 密度覆盖，默认继承容器。 */
    density?: AppDensity;
    className?: string;
    /**
     * 滚轮步进策略。默认 `"auto"`（见 `utils/wheelPolicy.ts`）：没有可纵向滚动的
     * 祖先时与今天的 always 等价；有则只在滑块拥有焦点（焦点在 thumb 上）时才步进。
     */
    wheelPolicy?: WheelPolicy;
}

/**
 * 滑块。
 *
 * @example
 * <AppSlider
 *     value={snap.swingPercent}
 *     unit="percent"
 *     min={0}
 *     max={100}
 *     ariaLabel={t("snap_grid_swing_strength")}
 *     onChange={handleSwingPreview}
 *     onCommit={handleSwingCommit}
 * />
 */
export function AppSlider({
    value,
    onChange,
    onCommit,
    unit,
    min,
    max,
    step,
    disabled = false,
    density,
    ariaLabel,
    className,
    wheelPolicy = "auto",
}: AppSliderProps) {
    const size = radixSizeFor(useDensity(density));
    const isFine = useFineAdjustModifier();
    const resolvedStep = typeof step === "number" && Number.isFinite(step) && step > 0 ? step : 1;
    const decimals = stepFor(unit).decimals;
    /** 按 step 网格量化并收敛小数位，避免 0.1 + 0.2 类噪声写进工程数据。 */
    const quantize = (value: number): number => {
        const clamped = Math.min(max, Math.max(min, value));
        const snapped = min + Math.round((clamped - min) / resolvedStep) * resolvedStep;
        const factor = 10 ** decimals;
        return Math.round(snapped * factor) / factor;
    };

    /*
     * 滚轮走帧合并 + 手势累积（见 useFrameCommit.ts）。拖动本身由 Radix 以帧率
     * 回调，不需要节流；滚轮是每格一个事件，必须合并。
     */
    const committer = useFrameCommitter<number>((next) => {
        onChange(next);
        onCommit?.(next);
    });
    const accumulator = useWheelStepAccumulator<number>();

    const setWheelTarget = useNonPassiveWheel<HTMLSpanElement>((event) => {
        // 【判据最先】拒绝时不 preventDefault —— 事件原样冒泡给滚动容器（见 wheelPolicy）。
        const target = event.currentTarget;
        if (!(target instanceof Element) || !wheelPolicyAllows(target, wheelPolicy)) return;
        if (disabled) return;
        if (!Number.isFinite(event.deltaY) || event.deltaY === 0) return;
        event.preventDefault();
        const direction: 1 | -1 = event.deltaY < 0 ? 1 : -1;
        const fine = isFine(event);
        const next = accumulator.advance(value, (base) =>
            stepValue({ value: base, direction, unit, fine, min, max }),
        );
        if (next !== value) committer.schedule(next);
    });

    return (
        // Radix Slider 的根是 span；滚轮监听挂在它上面，指针落在滑块任意位置都生效。
        //
        // 【为什么要自带盒高并收住溢出】Radix 的滑块头是**绝对定位的装饰**：可见
        // 部分比轨道高（size 2 是 16px / 8px），另有放大命中区（`::before`，滑块头 × 3）。
        // 这份溢出**不会**被任何内在尺寸计算算进去（CSS 的 intrinsic sizing 从不含
        // scrollable overflow），却会被祖先的滚动容器算成"可滚动" —— 于是每一个含滑块的
        // 对话框都恒定挂着一条滚不动的竖直滚动条（实测正文 20px 高、scrollHeight 26px；
        // 参数编辑器右键菜单里的 8 个对话框有 7 个如此，唯一没有滑块的「添加颤音」没有）。
        //
        // 修法只能是把这份装饰溢出**收在自己的盒子里**：给足可见装饰需要的高度
        // （见 `DECORATION_BOX_PX`），再由 `index.css` 的 `.hs-slider-box` 裁掉多余
        // 部分（纵向的命中区余量）并留出横向余量（可见滑块头在 0% / 100% 时会越过
        // 轨道两端 2px）。被裁掉的只有那个 36px 命中区在纵向的余量 —— 它在 16px 高的
        // 行里本来就与相邻行重叠。
        <span
            ref={setWheelTarget}
            /*
             * 【点击必须真的拿得到焦点】`auto` 策略只在滑块拥有焦点时才接管滚轮，而
             * 焦点在 Radix 的 thumb（`[role="slider"]`）上。点轨道是否把焦点给 thumb
             * 取决于 Radix 内部实现 —— 这里显式补上，否则「点一下再滚」这条路走不通。
             * 不 preventDefault：拖拽/点击的默认语义照旧。
             */
            onPointerDown={(event) => {
                event.currentTarget
                    .querySelector<HTMLElement>('[role="slider"]')
                    ?.focus({ preventScroll: true });
            }}
            // 行高不变：盒高 ≤ 同一行里读数文字的 16px（紧凑表面里更是如此）。
            style={{ minHeight: DECORATION_BOX_PX[size] }}
            // `hs-touch-none`：滑块自己实现拖拽，触摸设备上必须收回手势所有权，
            // 否则浏览器会把拖动解释成页面滚动并派发 pointercancel（拖到一半就断）。
            //
            // 【为什么是块级 `flex` 而不是 `inline-flex`】包装盒必须**铺满所在行**。
            // 调用方多数把它放进 flex 行（那里 `flex-1` 生效），但浮窗里也有把它直接
            // 放在普通块级卡片中的用法（如 Clip 共振峰窗口的「强度」）—— 那种父元素
            // 不是 flex 容器，`flex-1` / `min-w-0` 全部失效，inline-flex 会收缩到内容
            // 宽度，内层 Radix 滑块的 `width: 100%` 随之塌成很小一截（用户报告：滑块
            // 缩在左边一小块）。块级 flex 容器在块级父元素里按 `width: auto` 铺满，在
            // flex 行里则被 blockify 成 flex 项，与改动前完全一致 —— 两种上下文都铺满。
            className={cx(
                "hs-slider-box hs-touch-none flex w-full min-w-0 flex-1 items-center",
                className,
            )}
        >
            <Slider
                value={[value]}
                size={size}
                min={min}
                max={max}
                step={resolvedStep}
                disabled={disabled}
                aria-label={ariaLabel}
                onValueChange={(values) => onChange(quantize(values[0] ?? value))}
                onValueCommit={(values) => onCommit?.(quantize(values[0] ?? value))}
                style={{ width: "100%" }}
            />
        </span>
    );
}

/**
 * 滑块的数值读数（右侧百分比/数值）。
 *
 * 与滑块成对使用，保证读数与滑块的排版一致（等宽数字、右对齐、固定宽度），
 * 而不是每处自己写 `style={{ width: 36, textAlign: "right" }}`。
 */
export function AppSliderReadout({
    children,
    minWidth = 40,
}: {
    children: ReactNode;
    /** 读数最小宽度；旧的各处用 40/52/56 不等，统一由调用方按需给出。 */
    minWidth?: number;
}) {
    return (
        <span className="hs-type-mono shrink-0 text-right" style={{ minWidth }}>
            {children}
        </span>
    );
}
