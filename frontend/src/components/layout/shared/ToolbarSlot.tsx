/**
 * 工具栏里的一个**可让位槽位** —— 参数编辑器与 MIDI 编辑器共用的唯一实现。
 *
 * 【它不做什么】它不测量、不决策、不读 store：只把"这个槽位在 `tier` 级该不该显示"
 * 翻译成一个 `display` 值与两个 `data-*` 属性。测量侧（`toolbarGauge`）读的就是这两个
 * 属性，因此"试"与"呈现"永远不会分叉。
 *
 * 【为什么它不是条件渲染】层级判据靠在真实行上逐级试显隐（见 `toolbarGauge`）。
 * 被让位的项若直接从 DOM 消失，判据就变成**自反馈** —— 藏得越多内容越少，越少越不用藏，
 * 于是"降级 → 内容变窄 → 升级"每帧一轮，永不收敛（用户看到的就是控件反复横跳）。
 * 常挂载 + 只改 `display` 之后，"同一层级的内容"与"层级本身"无关，判据才是宽度的纯函数。
 */
import React from "react";

import { slotDisplay } from "./toolbarOverflow";

/**
 * 工具栏里的一个可让位槽位。
 *
 * 【为什么是 `display: contents`】包装元素自己不参与 flex 布局，子元素直接成为祖父的
 * flex 项 —— 加了一层包装也不会改变原来的间距与对齐。
 */
export const ToolbarSlot: React.FC<{
    /** 达到这个层级时隐藏本槽位（开区间上界；缺省 = 不按"隐藏"判）。 */
    hideAt?: number;
    /**
     * 从这一级起**才**显示本槽位（闭区间下界；缺省 = 一直都在）。
     *
     * 唯一使用者是「⋯」按钮：前几级没有东西可收。它必须常挂载 —— 若按层级条件渲染，
     * 测量第 0 级时按钮却还在 DOM 里，量到的宽度比真实排版多一个按钮，于是"收窄到
     * 第 10 级之后要再拉宽 28px 才恢复"（同一宽度两个答案）。
     */
    showAt?: number;
    /** 当前层级。负数 = 不参与让位（「⋯」菜单里的副本用，见 `NEVER_HIDE_TIER`）。 */
    tier: number;
    children: React.ReactNode;
}> = ({ hideAt, showAt, tier, children }) => (
    <span
        data-hide-at={hideAt}
        data-show-at={showAt}
        /* 【判据只有一份】与测量侧 `toolbarGauge.applyTier` 共用 `slotDisplay`：
           各写一份，任何一处改动都会让"量的"与"画的"分叉。 */
        style={{ display: slotDisplay({ hideAt: hideAt ?? null, showAt: showAt ?? null }, tier) }}
    >
        {children}
    </span>
);
