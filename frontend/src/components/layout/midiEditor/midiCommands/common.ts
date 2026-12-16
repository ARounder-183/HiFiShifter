/**
 * 命令注册表的两条**情境判据**。
 *
 * 【为什么单独一份】它们曾经定义在 `midiCommandSpecs` 里，于是任何一条命令想用
 * 它们，就得先 import 整个注册表 —— 而注册表要从八个主题文件装配，两边 imports
 * 互相指向对方。搬到叶子模块之后，主题文件只依赖这个 20 行的文件。
 *
 * 两条判据都只读 `MidiCommandState`（纯值），因此菜单能在**不渲染面板**的情况下
 * 构建（纯模型测试靠的就是这件事）。
 */
import type { MidiCommandState } from "../midiCommandSpecs";

/** 没有选区 ⇒ 只禁用（"属性"类命令仍然看得见）。 */
export const noSelection = (state: MidiCommandState): boolean => state.selectionCount === 0;

/** 只读时**整项消失**的那一类（写入命令）。 */
export const writeOnly = (state: MidiCommandState): boolean => state.caps.canWrite;
