import type { ReactNode } from "react";
import { useFrameCommitter, useWheelStepAccumulator } from "../../ui/useFrameCommit";
import { useNonPassiveWheel } from "../../utils/useNonPassiveWheel";
import { wheelPolicyAllows, type WheelPolicy } from "../../utils/wheelPolicy";

interface WheelSelectProps {
    value: string;
    onValueChange: (value: string) => void;
    disabled?: boolean;
    className?: string;
    children: ReactNode;
    /** 滚轮换项策略，默认 `"auto"`（见 `utils/wheelPolicy.ts`）。 */
    wheelPolicy?: WheelPolicy;
}

/**
 * 支持滚轮调整选项的下拉框（原生 `<select>` 外观，Qt 风格的表单行用它）。
 *
 * 【为什么不再手写滚轮监听】`ui/Select.tsx` 是滚轮换项能力的**唯一**实现所在地，
 * `ui/useFrameCommit.ts` 记录了真实事故："滚轮每格一次提交 → 同步 Tauri 命令打满
 * UI 线程 → Windows 判定未响应（5s 消息泵饥饿）"。这里的旧实现逐格立即提交、
 * 也没有手势累积，是能力层之外的第二份实现。现在复用同一套
 * `useNonPassiveWheel` + `useFrameCommitter` + `useWheelStepAccumulator`：
 * 每帧最多提交一次，连续 N 格一次走到位，同时保留原生 select 的排版。
 *
 * （自 `App.tsx` 拆出：它是这里裸 `<select>` 的唯一持有者，见
 * `araConformanceGates` 的白名单条目。）
 */
export function WheelSelect({
    value,
    onValueChange,
    disabled,
    className,
    children,
    wheelPolicy = "auto",
}: WheelSelectProps) {
    const committer = useFrameCommitter(onValueChange);
    const accumulator = useWheelStepAccumulator<string>();
    const setWheelTarget = useNonPassiveWheel<HTMLSelectElement>((event) => {
        if (disabled) return;
        const select = event.currentTarget as HTMLSelectElement | null;
        if (!select) return;
        // 【判据最先】拒绝时不 preventDefault —— 事件原样冒泡给滚动容器（见 wheelPolicy）。
        if (!wheelPolicyAllows(select, wheelPolicy)) return;
        const values = Array.from(select.options, (option) => option.value);
        if (values.length <= 1 || !Number.isFinite(event.deltaY) || event.deltaY === 0) return;
        // 先接管这次滚轮（阻止祖先滚动），再算值 —— 算不出下一格时也不该滚动容器。
        event.preventDefault();
        event.stopPropagation();
        const next = accumulator.advance(value, (base) => {
            const from = values.indexOf(base);
            if (from < 0) return base;
            const direction = event.deltaY > 0 ? 1 : -1;
            return values[from + direction] ?? base;
        });
        if (next !== value) committer.schedule(next);
    });

    return (
        <select
            ref={setWheelTarget}
            value={value}
            disabled={disabled}
            className={className}
            onChange={(event) => onValueChange(event.target.value)}
        >
            {children}
        </select>
    );
}
