/**
 * 菜单条目的**纯数据规则**：分隔线收敛。
 *
 * # 为什么单独成文件
 *
 * `Menu.tsx` 只导出组件（Fast Refresh 的硬要求：一个文件混入普通函数会让整块
 * 菜单在编辑时丢失状态）。这条规则又必须能被纯模型测试直接调用 —— 于是它住在
 * 这里，渲染端与三个菜单模型都从这一处取。
 */
import type { AppMenuItemSpec } from "./Menu";

/**
 * 收敛分隔线并丢弃空子菜单。
 *
 * # 为什么在共享层
 *
 * 三个菜单模型（片段 / 轨道 / MIDI）都踩过同一个坑：段首带一条悬空线、两条线
 * 连在一起、子菜单里一条都没有却仍然画出"点不开的箭头"。规则只写一遍，任何
 * 声明式菜单都能用 —— 写三遍就会出现"时间轴菜单收拾干净了、MIDI 菜单还挂着线"。
 *
 * 规则：
 * 1. 递归处理子菜单；子菜单收敛后为空 ⇒ **整项丢弃**；
 * 2. 首项不带 `separatorBefore`；
 * 3. 连续两项都带 `separatorBefore` 时只保留第一个；
 * 4. 末项的 `separatorBefore` 保留（它分隔的是"最后一段"，不是段尾线）。
 */
export function collapseMenuSeparators(items: readonly AppMenuItemSpec[]): AppMenuItemSpec[] {
    const out: AppMenuItemSpec[] = [];
    for (const item of items) {
        if (item.items) {
            const children = collapseMenuSeparators(item.items);
            if (children.length === 0) continue;
            out.push({ ...item, items: children, separatorBefore: item.separatorBefore === true });
            continue;
        }
        out.push({ ...item, separatorBefore: item.separatorBefore === true });
    }
    if (out.length === 0) return out;
    out[0] = { ...out[0]!, separatorBefore: false };
    for (let index = 1; index < out.length; index += 1) {
        if (out[index]!.separatorBefore && out[index - 1]!.separatorBefore) {
            out[index] = { ...out[index]!, separatorBefore: false };
        }
    }
    return out;
}
