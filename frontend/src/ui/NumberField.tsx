/**
 * 数字输入原语 —— 数值型字段的**唯一**实现。
 *
 * 【它内建了什么】审查发现 34 个数字输入里只有 6 个支持滚轮、其中 12 个支持
 * 精细调整修饰键；另有 2 个各写一份的本地 `NumberField` 完全没有这两样。
 * 逐个补 `onWheel` 治标不治本 —— 下一处新字段还是会忘。
 *
 * 本组件把三件事内建，调用方无法遗漏：
 *   1. **滚轮步进**（`useNonPassiveWheel`，因此不会连带滚动祖先容器）；
 *   2. **精细调整修饰键**（走 `stepPolicy` 的粗/精二元组）；
 *   3. **步长按单位语义**（`unit="bpm"` 而不是 `step={1}`）。
 *
 * 【提交语义】打字过程中只更新本地草稿，**blur 或 Enter 才提交**；
 * 滚轮与方向键每格是离散动作，立即提交。这与设置类表单的心智一致：改到一半不会
 * 每敲一个字符就往 Redux / 后端写一次。
 *
 * 【为什么原生 `step` 是 `any` 而不是单位步长】原生 `step` 是**取值约束**，不是
 * "滚轮走多远"：`<input type="number" step="16">` 会把 4 判成 `stepMismatch`，
 * 于是提交表单时浏览器弹出"请输入一个有效的值。最接近的两个有效值为 0 和 16。"
 * 并**拦下提交** —— 用户看到的是一句与本应用无关的原生提示（实测：渲染缓存的
 * 「音频块大小下限」默认 4、步长 16，一按保存就触发）。任何 coarse 步长 > 1 的
 * 单位（percent 5、levelDb 3、milliseconds 10、kilobytes 16…）都有这个隐患，
 * 只是值为整数倍时才碰巧不触发。因此数值合法性只由「输入即夹紧 + 单位步长」表达，
 * 原生 step 一律 `any`；方向键的步进改由本组件自己按单位语义实现（见下方 onKeyDown）。
 */
import { TextField } from "@radix-ui/themes";
import { useState } from "react";
import type { KeyboardEvent, ReactNode } from "react";

import { cx } from "./cx";
import { stepFor, stepValue, type StepUnit } from "./stepPolicy";
import { useFineAdjustModifier } from "./useFineAdjustModifier";
import { useNonPassiveWheel } from "../utils/useNonPassiveWheel";
import { wheelPolicyAllows, type WheelPolicy } from "../utils/wheelPolicy";
import { useFrameCommitter, useWheelStepAccumulator } from "./useFrameCommit";
import { radixSizeFor, useDensity, type AppDensity } from "./density";

export interface AppNumberFieldProps {
    value: number;
    /**
     * 提交回调（失焦 / Enter / 滚轮手势停止后一帧）。
     *
     * 用于**落盘、IPC、checkpoint** 这类昂贵且需要"最终值"的动作。
     */
    onCommit: (next: number) => void;
    /**
     * 实时回调（每次输入 / 滚轮每帧）。
     *
     * 用于**实时预览** —— 例如导出对话框里"改区间就刷新路径示例"、
     * 共振峰工具窗里"改强度就刷新预览"。上一轮迁移时这些字段只接了
     * `onCommit`，于是预览要等失焦才更新（配套滑块却是实时的，同一量两种手感）。
     *
     * 与 `AppSlider` 的 `onChange` / `onCommit` 对称，语义由回调名表达，不需要 mode 开关。
     */
    onChange?: (next: number) => void;
    /**
     * 单位语义，决定步长与小数位。
     * 例：`bpm` → 粗调 1 / 精调 0.1；`percent` → 5 / 1。
     */
    unit: StepUnit;
    /**
     * 上下界。**可选** —— 省略即不夹紧。
     *
     * 【为什么不做必填】上一轮把它做成必填，于是每个迁移点都凭空发明了一组界限
     * （例如原本无上界的导出区间被加上 86400、vibrato 相位被夹到 0–360），
     * 用户已存数据下次编辑就被静默改掉。要求显式界限是好事，但不能由原语强制。
     */
    min?: number;
    max?: number;
    disabled?: boolean;
    /**
     * 宽度（px）。**省略即铺满控件列**（与 `AppField` 的其它控件一致）；
     * 紧凑表面（工具条）里缺省为 72px。
     *
     * 上一轮默认固定 72px，把 13 个原本满宽的字段（各编辑对话框的数值输入）
     * 压成了左对齐的小盒子。
     */
    width?: number;
    /** 密度覆盖，默认继承容器。 */
    density?: AppDensity;
    /** 字段后缀（如 `px`、`ms`）。 */
    suffix?: ReactNode;
    /** 无障碍名称；缺省时用 `aria-label` 传入。 */
    ariaLabel?: string;
    className?: string;
    /**
     * 滚轮步进策略。默认 `"auto"`（见 `utils/wheelPolicy.ts`）：没有可纵向滚动的
     * 祖先时与今天的 always 等价；有则只在控件拥有焦点（焦点在 input 内）时才步进。
     */
    wheelPolicy?: WheelPolicy;
}

/**
 * 数字字段。
 *
 * @example
 * <AppNumberField
 *     value={snap.gridMinSpacingPx}
 *     unit="pixels"
 *     min={2}
 *     max={200}
 *     suffix="px"
 *     ariaLabel={t("snap_grid_min_spacing_px")}
 *     onCommit={(v) => patch({ gridMinSpacingPx: v })}
 * />
 */
export function AppNumberField({
    value,
    onCommit,
    onChange,
    unit,
    min,
    max,
    disabled = false,
    width,
    density,
    suffix,
    ariaLabel,
    className,
    wheelPolicy = "auto",
}: AppNumberFieldProps) {
    const spec = stepFor(unit);
    const isFine = useFineAdjustModifier();
    const resolvedDensity = useDensity(density);
    // 表单里铺满控件列；紧凑表面里给一个够放 4~5 位数字的固定宽度。
    const resolvedWidth = width ?? (resolvedDensity === "compact" ? 72 : undefined);

    /*
     * 草稿状态。
     *
     * 【为什么记一个 source，而不是用 useEffect 同步】React 的官方做法是
     * "渲染期调整状态"：外部值与我们播种时的值不同，就地重新播种。用 effect
     * 同步会触发级联渲染（React Compiler 的 set-state-in-effect 规则直接报错），
     * 而且用户正在打字时上游刷新会与草稿打架。
     *
     * `source` 表示"这份 text 是从哪个外部值派生的"：打字时它不变（外部值也
     * 没变），提交后我们乐观地把它推进到新值，于是紧随其后的 props 更新不会
     * 覆盖草稿。
     *
     * 【聚焦期间跳过重播种】实时 `onChange` 会把**未取整的中间值**（例如
     * "5.5"，而该单位的小数位是 0）交给上游，上游按自己的域取整/夹紧后回流
     * 成 6 —— 若此刻就地重播种，`format(5.5, 0)` 会把用户打到一半的 "5.5"
     * 当场改写成 "6"（实测：ClipFormantToolWindow）。聚焦即"草稿期"，外部
     * 值在 blur / Enter 提交之前不是权威；失焦（或从未聚焦）后照旧重播种。
     * 原生受控输入在聚焦时同样不采纳外部回写，语义一致。
     *
     * 【为什么用 focus 状态而不是读 ref】渲染期读 `ref.current` 判聚焦是
     * react-hooks/refs 明确禁止的模式；onFocus/onBlur 各一次 setState，
     * 成本可以忽略。
     */
    const [focused, setFocused] = useState(false);
    const [draft, setDraft] = useState(() => ({
        source: value,
        text: format(value, spec.decimals),
    }));
    if (draft.source !== value && !focused) {
        setDraft({ source: value, text: format(value, spec.decimals) });
    }
    const text = draft.text;

    const commitText = () => {
        const parsed = Number(text);
        // 空串（含纯空白）必须先挡下：`Number("")` / `Number("  ")` 是 0（有限），
        // 放行会把"清空后回车/失焦"提交成 clamp(0, min, max) —— 正是相邻注释
        // 要防的"静默写入 0"（4096 MB / BPM / 百分比字段变成 0 或 min）。
        // 实时 onChange 路径已用 `raw.trim() !== ""` 同一口径挡住空串。
        if (text.trim() === "" || !Number.isFinite(parsed)) {
            // 输入非法时回退显示，不提交 —— 静默写入 0 会悄悄改掉用户的数据。
            setDraft({ source: value, text: format(value, spec.decimals) });
            return;
        }
        const clamped = clamp(parsed, min, max);
        setDraft({ source: clamped, text: format(clamped, spec.decimals) });
        if (clamped !== value) onCommit(clamped);
    };

    /*
     * 滚轮：非被动监听，因此 `preventDefault` 真正生效（React 的合成 `onWheel`
     * 是 passive，阻止不了祖先滚动）。每格立即提交。
     */
    /*
     * 滚轮走帧合并 + 手势累积（见 useFrameCommit.ts）：一次手势最多每帧提交一次，
     * 值一次走到位。调用方的 onCommit 可能是昂贵的（落盘 / IPC / checkpoint）。
     */
    const committer = useFrameCommitter(onCommit);
    const accumulator = useWheelStepAccumulator<number>();

    const setWheelTarget = useNonPassiveWheel<HTMLDivElement>((event) => {
        // 【判据最先】拒绝时不 preventDefault —— 事件原样冒泡给滚动容器（见 wheelPolicy）。
        const target = event.currentTarget;
        if (!(target instanceof Element) || !wheelPolicyAllows(target, wheelPolicy)) return;
        if (disabled) return;
        if (!Number.isFinite(event.deltaY) || event.deltaY === 0) return;
        event.preventDefault();
        const direction: 1 | -1 = event.deltaY < 0 ? 1 : -1;
        const fine = isFine(event);
        const next = accumulator.advance(value, (base) =>
            stepValue({
                value: base,
                direction,
                unit,
                fine,
                min: min ?? Number.NEGATIVE_INFINITY,
                max: max ?? Number.POSITIVE_INFINITY,
            }),
        );
        if (next === value) return;
        // 草稿立即跟随（本地、廉价）；实时回调立即上报；提交按帧合并。
        setDraft({ source: next, text: format(next, spec.decimals) });
        onChange?.(next);
        committer.schedule(next);
    });

    /*
     * 方向键：按**单位语义**走一格（与滚轮同一份 `stepValue`），按住精细调整修饰键
     * 走 fine 一档。
     *
     * 【为什么必须自己实现】原生 `step` 已经被设成 `any`（见文件头：它是取值约束，
     * 会把合法的 4 KB 判成非法值并拦下表单提交）。`step="any"` 下浏览器给方向键的
     * 默认步长是 1，对"占用上限"这种 GB 量级的字段等于没动。因此这里接管方向键，
     * 让键盘与滚轮给出同一种手感 —— 也与 `AppSlider` 的方向键语义对齐。
     */
    const stepByArrow = (event: KeyboardEvent<HTMLInputElement>, direction: 1 | -1) => {
        if (disabled) return;
        // 必须拦下默认行为：否则光标会移动、原生也会再走一格（步长 1）。
        event.preventDefault();
        const parsed = Number(text);
        const base = Number.isFinite(parsed) ? parsed : value;
        const next = stepValue({
            value: base,
            direction,
            unit,
            fine: isFine(event),
            min: min ?? Number.NEGATIVE_INFINITY,
            max: max ?? Number.POSITIVE_INFINITY,
        });
        if (next === value) return;
        setDraft({ source: next, text: format(next, spec.decimals) });
        onChange?.(next);
        committer.schedule(next);
    };

    return (
        <div
            ref={setWheelTarget}
            data-density={resolvedDensity}
            className={cx("flex items-center gap-1", className)}
            style={{ width: suffix || resolvedWidth === undefined ? undefined : resolvedWidth }}
        >
            <TextField.Root
                type="number"
                size={radixSizeFor(resolvedDensity)}
                value={text}
                min={min}
                max={max}
                // 见文件头：原生 step 是取值约束，会把合法值判成 stepMismatch 并拦下
                // 对话框的提交。步进语义由滚轮与方向键各自按单位实现。
                step="any"
                disabled={disabled}
                aria-label={ariaLabel}
                onChange={(event) => {
                    const raw = event.target.value;
                    setDraft({ source: draft.source, text: raw });
                    const parsed = Number(raw);
                    if (onChange && raw.trim() !== "" && Number.isFinite(parsed)) {
                        onChange(clamp(parsed, min, max));
                    }
                }}
                onBlur={() => {
                    setFocused(false);
                    commitText();
                }}
                onFocus={() => setFocused(true)}
                onKeyDown={(event) => {
                    if (event.key === "ArrowUp") {
                        stepByArrow(event, 1);
                        return;
                    }
                    if (event.key === "ArrowDown") {
                        stepByArrow(event, -1);
                        return;
                    }
                    if (event.key !== "Enter") return;
                    // Enter 提交本字段；不 `preventDefault` 的话会继续冒泡触发
                    // 对话框表单的默认动作（AppDialog 已在 submitter 层拦一道，
                    // 这里再拦一道保证"改完按 Enter 不会顺手关窗"）。
                    event.preventDefault();
                    commitText();
                }}
                style={
                    suffix && resolvedWidth !== undefined
                        ? { width: resolvedWidth }
                        : { width: "100%" }
                }
            />
            {suffix ? <span className="hs-type-caption shrink-0">{suffix}</span> : null}
        </div>
    );
}

/** 按需夹紧：上下界省略时不夹（保留调用方的原有行为）。 */
function clamp(value: number, min: number | undefined, max: number | undefined): number {
    let out = value;
    if (min !== undefined) out = Math.max(min, out);
    if (max !== undefined) out = Math.min(max, out);
    return out;
}

/** 按小数位格式化，避免 `0.30000000000000004` 出现在输入框里。 */
function format(value: number, decimals: number): string {
    const factor = 10 ** decimals;
    return String(Math.round(value * factor) / factor);
}
