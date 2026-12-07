/**
 * 内容长度字段的**读数**（工具条 / 标尺手柄共用的那一份字符串）。
 *
 * # 为什么需要一个纯函数
 *
 * 一个时长读数有三种坏法，而且都真实发生过：
 *
 * 1. **裸数字**：工具条显示 `0.050`，用户不知道那是秒、小节还是毫秒；
 * 2. **两种写法**：对话框里同时显示 `4.000 · 2.1.000`，同一个量两种表达；
 * 3. **单位跟着主时间单位乱跑**：工程切成小节之后，一个"秒"字段显示成小节，
 *    而用户填进去的却是秒 —— 输入框与读数是两个单位。
 *
 * 这里把读数收成**一个函数**：主单位格式化 + 只在"这个数字本身没有单位"时补后缀。
 *
 * # 为什么只有秒补后缀
 *
 * `2.1.000`（2 小节 1 拍 0 格）自带层级结构，`1:04.0` 自带冒号 —— 它们已经是
 * 有形状的读数。只有秒是一个**裸小数**，不补 `s` / `秒` 就无从判断。
 */
import type { TimeUnit } from "../../features/session/sessionTypes";
import {
    formatDurationUnit,
    type TimeFormatContext,
} from "../../components/layout/timeline/timeFormat";

/**
 * 内容长度字段的读数。
 *
 * @param args.sec 秒（源域）。
 * @param args.unit 工程当前的主时间单位。
 * @param args.ctx 时间格式化上下文（BPM / 拍号 / 网格）。
 * @param args.unitSuffix 单位后缀（已本地化；只有 `seconds` 会用到）。
 */
export function takeLengthFieldLabel(args: {
    readonly sec: number;
    readonly unit: TimeUnit;
    readonly ctx: Pick<TimeFormatContext, "bpm" | "beatsPerBar" | "grid">;
    readonly unitSuffix: string;
}): string {
    const text = formatDurationUnit(args.unit, args.sec, args.ctx);
    return args.unit === "seconds" ? `${text} ${args.unitSuffix}` : text;
}
