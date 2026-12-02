import { createMidiMusicalGrid, type MidiMusicalGrid } from "../features/midiEditor/musicalGrid";

/**
 * 测试夹具：步长恰好为 `stepSec` 的**直线**音乐网格。
 *
 * # 为什么不是直接构造一个假对象
 *
 * 旧测试用 `gridSec: 0.25` 表达"一格 0.25 秒"。音乐网格（I18）没有"步长"这个
 * 入参，但把 BPM 设成 `60 / stepSec`（一拍 = `stepSec` 秒）再取 1/4 划分，得到的
 * 就是完全等价的直线网格 —— 而且它走的是**产品代码**的换算，不是测试自己再写一遍
 * 算术。这样"测试通过"与"产品正确"是同一条推理。
 */
export function testGrid(stepSec = 0.25, beatsPerBar = 4): MidiMusicalGrid {
    const step = Number.isFinite(stepSec) && stepSec > 1e-9 ? stepSec : 0.25;
    return createMidiMusicalGrid({
        bpm: 60 / step,
        beatsPerBar: Math.max(1, Math.round(beatsPerBar)),
        grid: "1/4",
        tempoMap: null,
        swingPercent: 0,
    });
}
