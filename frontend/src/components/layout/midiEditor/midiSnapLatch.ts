/**
 * 吸附**时机**（纯函数）。
 *
 * # 为什么一个布尔不够
 *
 * 旧实现把"吸附开不开"当成一个布尔，在三个地方各读一次：
 *
 * | 位置 | 读的是 | 问题 |
 * |---|---|---|
 * | 按下时建草稿 | 设置里的 `snapEnabled` | 不看修饰键：按住"临时关吸附"按下，起点照样吸 |
 * | 拖拽移动 | 实时事件的修饰键 | 拖到一半按 Shift，**起点也跟着跳** |
 * | 落点规划 | 一个 `snapEnabled` 管头也管尾 | 无法表达"头锁死、尾自由" |
 *
 * 用户要的语义只有一句话：**"这一笔从哪开始"在按下的那一刻就定了；之后的一切
 * 吸附只影响"到哪结束"。**
 *
 * # 三个函数
 *
 * - `latchSnap`：手势开始那一刻冻结网格、总开关与修饰键；
 * - `snapWithLatch`：按冻结值吸一个**时间位置**；
 * - `liveEndLatch`：终点用的实时判定（只改修饰键，网格与总开关沿用起点那一份）。
 */
import { snapSec } from "../../../features/midiEditor/midiEditorModel";

/** 一次吸附判定的全部输入（冻结后不再变）。 */
export interface MidiSnapLatch {
    readonly gridSec: number;
    readonly enabled: boolean;
    /** "临时关闭吸附"修饰键是否按下。 */
    readonly noSnap: boolean;
}

/** 手势开始时的输入。 */
export interface MidiSnapSource {
    readonly gridSec: number;
    readonly snapEnabled: boolean;
    readonly noSnapModifier: boolean;
}

/** 吸附提示线：起点（锁定，暗）与终点（实时，亮）。 */
export interface MidiSnapGuide {
    readonly startSec: number | null;
    readonly endSec: number | null;
}

/** 手势开始那一刻的判定：之后**永不**改变。 */
export function latchSnap(source: MidiSnapSource): MidiSnapLatch {
    const gridSec =
        Number.isFinite(source.gridSec) && source.gridSec > 1e-9 ? source.gridSec : 0.25;
    return {
        gridSec,
        enabled: Boolean(source.snapEnabled),
        noSnap: Boolean(source.noSnapModifier),
    };
}

/** 按 latch 吸一个位置（`enabled && !noSnap` 才吸）。 */
export function snapWithLatch(latch: MidiSnapLatch, sec: number): number {
    const value = Number.isFinite(sec) ? sec : 0;
    if (!latch.enabled || latch.noSnap || !(latch.gridSec > 1e-9)) return Math.max(0, value);
    return snapSec(value, latch.gridSec);
}

/** 终点用的实时判定：只改修饰键，网格与总开关沿用起点那一份。 */
export function liveEndLatch(base: MidiSnapLatch, noSnapNow: boolean): MidiSnapLatch {
    return { ...base, noSnap: Boolean(noSnapNow) };
}
