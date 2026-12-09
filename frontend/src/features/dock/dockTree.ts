/*
 * 停靠布局树的纯操作。
 *
 * 全部是纯函数：输入树 + 参数 → 新树。没有 Redux、没有 DOM、没有 React。
 * 这样"停靠/拆分/合并/重排"这些最容易出错的几何逻辑可以在无 jsdom 的环境下
 * 直接单测（本仓库 vitest 未配置 jsdom，纯逻辑测试是唯一可行的自动化测试面）。
 *
 * 不变式（由 `normalizeTree` 保证，每次修改后都跑一遍）：
 * 1. 不存在空标签组 —— 摘掉最后一个标签的组会被剪掉；
 * 2. 不存在单子分割 —— 一侧被剪掉后，父分割塌缩为幸存的那一侧；
 * 3. `active` 必定是 `tabs` 的成员；
 * 4. `ratio` 已钳制到 [0.05, 0.95]（极端比例会让一侧退化成不可用的窄条）。
 */

import type { CSSProperties } from "react";

import {
    type DockLayout,
    type DockNode,
    type DockRect,
    type DockSplitDir,
    type DockSplitNode,
    type DockTabsetNode,
    DOCK_PANEL_FORM,
    MAIN_ROOT_ID,
} from "./dockTypes";

// ─────────────────────────────────────────────────────────────────
// 树查询：只读遍历。放在这里而不是 `dockTypes`，是为了让类型模块保持
// 纯声明（零运行时导出），也让"树怎么走"只有一处实现。
// ─────────────────────────────────────────────────────────────────

/** 本窗体是否是「面板」（容器窗体）：`panelId` 是保留字且持有根 id。 */
export function isPanelForm(form: DockLayout["forms"][string] | undefined): boolean {
    return form?.panelId === DOCK_PANEL_FORM && typeof form.childRootId === "string";
}

/** 读取一棵布局树；根条目缺失 = 空面板（返回 null，调用方渲染占位井）。 */
export function readRoot(layout: DockLayout, rootId: string): DockNode | null {
    return layout.roots[rootId] ?? null;
}

/** 查找包含指定窗体的标签组。 */
export function findTabsetOfForm(node: DockNode, formId: string): DockTabsetNode | null {
    if (node.t === "tabset") {
        return node.tabs.includes(formId) ? node : null;
    }
    return findTabsetOfForm(node.a, formId) ?? findTabsetOfForm(node.b, formId);
}

/** 深度优先收集全部标签组。 */
export function collectTabsets(node: DockNode, out: DockTabsetNode[] = []): DockTabsetNode[] {
    if (node.t === "tabset") {
        out.push(node);
    } else {
        collectTabsets(node.a, out);
        collectTabsets(node.b, out);
    }
    return out;
}

/** 深度优先收集全部分割节点。 */
export function collectSplits(node: DockNode, out: DockSplitNode[] = []): DockSplitNode[] {
    if (node.t === "split") {
        out.push(node);
        collectSplits(node.a, out);
        collectSplits(node.b, out);
    }
    return out;
}

/** 收集树上全部窗体 id（按深度优先顺序）。 */
export function collectDockedForms(node: DockNode, out: string[] = []): string[] {
    if (node.t === "tabset") {
        out.push(...node.tabs);
    } else {
        collectDockedForms(node.a, out);
        collectDockedForms(node.b, out);
    }
    return out;
}

/**
 * 窗体是否处于浮动状态。
 *
 * 判据是 `floating` 标志而不是 `float` 几何 —— 后者是"记住的浮窗尺寸"，停靠
 * 期间依然保留（见 `DockForm.float` 的说明）。
 */
export function isFormFloating(layout: DockLayout, formId: string): boolean {
    return layout.forms[formId]?.floating === true;
}

/**
 * 收集当前**可达**的布局根。
 *
 * 【为什么需要"可达"而不是"存在"】`roots` 里的每棵树都索引着若干窗体，但一个
 * 面板窗体自己可能是关闭的 —— 关闭面板时它的整棵子树随窗体记录一起休眠
 * （`closeForm` 只摘树的引用、留记录，这正是"重开即恢复"的机制）。于是
 * "可见"必须是递归定义：主根永远可达；浮动面板的根可达；停靠在可达根里的
 * 面板，其根也可达。用不动点迭代收敛（面板数量是个位数，代价可忽略）。
 */
export function collectReachableRootIds(layout: DockLayout): Set<string> {
    const reachable = new Set<string>([MAIN_ROOT_ID]);
    let changed = true;
    while (changed) {
        changed = false;
        for (const formId of layout.order) {
            const form = layout.forms[formId];
            if (!isPanelForm(form) || !form.childRootId) continue;
            if (reachable.has(form.childRootId)) continue;
            // 浮动面板的根直接可达；停靠中的面板要看它自己所在根是否可达。
            if (form.floating || formInRoots(layout, formId, reachable)) {
                reachable.add(form.childRootId);
                changed = true;
            }
        }
    }
    return reachable;
}

/** 窗体是否停靠在 `roots` 列出的某一棵树里（不含浮动态）。 */
function formInRoots(layout: DockLayout, formId: string, rootIds: ReadonlySet<string>): boolean {
    for (const rootId of rootIds) {
        const tree = layout.roots[rootId];
        if (tree && findTabsetOfForm(tree, formId)) return true;
    }
    return false;
}

/** 窗体停靠在哪棵树里；浮动态 / 已关闭返回 null（主根优先被扫到）。 */
export function rootOfForm(layout: DockLayout, formId: string): string | null {
    const main = layout.roots[MAIN_ROOT_ID];
    if (main && findTabsetOfForm(main, formId)) return MAIN_ROOT_ID;
    for (const rootId of Object.keys(layout.roots)) {
        if (rootId === MAIN_ROOT_ID) continue;
        if (findTabsetOfForm(layout.roots[rootId], formId)) return rootId;
    }
    return null;
}

/** 两个窗体的布局关系；视口同步先据此选择对齐语义。 */
export type DockFormRelation =
    "tabbed" | "stacked" | "sideBySide" | "floating" | "detached" | "unknown";

/**
 * 从根到目标窗体的路径（含根与叶标签组）。
 *
 * 只在同一棵根内调用；找不到返回 null。
 */
function pathToForm(node: DockNode, formId: string, path: DockNode[] = []): DockNode[] | null {
    const next = [...path, node];
    if (node.t === "tabset") {
        return node.tabs.includes(formId) ? next : null;
    }
    return pathToForm(node.a, formId, next) ?? pathToForm(node.b, formId, next);
}

/**
 * 判定两个窗体在当前停靠布局里的几何关系。
 *
 * tabbed 优先于树路径：同一标签组共享一个槽位，语义与上下/左右都不同。
 * 任一窗体浮动时返回 floating / detached（osWindow 优先），因为它们已离开树。
 * 不同根（例如一个在主根、一个在面板子根）或找不到路径时返回 unknown，由运行期
 * 几何是否可见兜底 —— 不猜一个可能错的对齐方式。
 */
export function resolveFormRelation(
    layout: DockLayout,
    formA: string,
    formB: string,
): DockFormRelation {
    if (formA === formB) return "unknown";
    const a = layout.forms[formA];
    const b = layout.forms[formB];
    if (!a || !b) return "unknown";

    if (a.floating === true || b.floating === true) {
        return a.floatMode === "osWindow" || b.floatMode === "osWindow" ? "detached" : "floating";
    }

    const rootA = rootOfForm(layout, formA);
    const rootB = rootOfForm(layout, formB);
    if (rootA === null || rootB === null || rootA !== rootB) return "unknown";
    const tree = layout.roots[rootA];
    if (!tree) return "unknown";

    const tabsetA = findTabsetOfForm(tree, formA);
    const tabsetB = findTabsetOfForm(tree, formB);
    if (tabsetA && tabsetB && tabsetA.id === tabsetB.id) return "tabbed";

    const pathA = pathToForm(tree, formA);
    const pathB = pathToForm(tree, formB);
    if (!pathA || !pathB) return "unknown";
    let common = 0;
    while (
        common + 1 < pathA.length &&
        common + 1 < pathB.length &&
        pathA[common + 1] === pathB[common + 1]
    ) {
        common += 1;
    }
    const ancestor = pathA[common];
    if (!ancestor || ancestor.t !== "split") return "unknown";
    return ancestor.dir === "col" ? "stacked" : "sideBySide";
}

/**
 * 窗体可见性 —— 派生而非存储。
 *
 * 在某棵**可达**的布局树里（已停靠）或处于浮动状态即为可见；两者皆无 = 已关闭。
 * 关闭只从树上摘除并清掉浮动标志，`forms` 记录保留，所以重开时标题、私有 props
 * 与浮窗尺寸都能回来。"可达"而非"存在"：关闭面板时它的整棵子树随之休眠
 * （见 `collectReachableRootIds`）。
 */
export function isFormVisible(layout: DockLayout, formId: string): boolean {
    if (isFormFloating(layout, formId)) return true;
    for (const rootId of collectReachableRootIds(layout)) {
        const tree = layout.roots[rootId];
        if (tree && findTabsetOfForm(tree, formId)) return true;
    }
    return false;
}

/**
 * 窗体的**活动可见性**：它不但没被关闭，而且它所在的标签组正把它显示为活动标签
 * （或它处于浮动状态）。
 *
 * 【为什么必须与 `isFormVisible` 分开】`isFormVisible` 回答"这个窗体有没有被关闭"，
 * 用于「窗口」菜单与"重开时复用记录"—— 那里"可见"的意思是"用户还能把它调出来"。
 * 而"它的像素此刻在不在屏幕上"是另一个问题：同一标签组里的**非活动标签**的宿主
 * 被停在视口外（`left: -20000px`，见 `panelHostRegistry.parkPanelHost`），它的
 * `getBoundingClientRect()` 不能用来做任何几何测量。
 *
 * 两者混用的后果是实测过的：插件默认视图把时间轴与参数编辑器放进同一标签组，
 * 于是两个面板都"可见"，同步偏移照旧套用上一次（上下堆叠时）测出的值 —— 而此刻
 * 两个面板根本不同屏，错位量恰好是轨道头宽度减去键盘列宽度。
 */
export function isFormActiveVisible(layout: DockLayout, formId: string): boolean {
    if (isFormFloating(layout, formId)) return true;
    for (const rootId of collectReachableRootIds(layout)) {
        const tree = layout.roots[rootId];
        if (!tree) continue;
        const host = findTabsetOfForm(tree, formId);
        if (!host) continue;
        // 与 `DockZone` 的"实际渲染谁"同一判据：`active` 非法时退回第一个标签。
        const shown = host.active && host.tabs.includes(host.active) ? host.active : host.tabs[0];
        if (shown === formId) return true;
    }
    return false;
}

/** 当前可见的窗体 id（停靠 + 浮动），供"窗口"菜单使用。 */
export function collectVisibleForms(layout: DockLayout): string[] {
    const docked: string[] = [];
    for (const rootId of collectReachableRootIds(layout)) {
        const tree = layout.roots[rootId];
        if (!tree) continue;
        for (const formId of collectDockedForms(tree)) {
            if (!docked.includes(formId)) docked.push(formId);
        }
    }
    const floating = layout.order.filter((id) => isFormFloating(layout, id));
    return [...docked, ...floating.filter((id) => !docked.includes(id))];
}

/** 分割比例的合法区间：留给两侧的最小可用空间。 */
export const MIN_SPLIT_RATIO = 0.05;
export const MAX_SPLIT_RATIO = 0.95;

/** 标签组的最小尺寸（px），用于拖拽时的钳制与规范化。 */
export const TABSET_MIN_PX = 80;

export function clampRatio(value: number): number {
    if (!Number.isFinite(value)) return 0.5;
    return Math.min(MAX_SPLIT_RATIO, Math.max(MIN_SPLIT_RATIO, value));
}

/**
 * 生成 Zone id 的分配器。
 *
 * 用 `z<递增整数>` 而不是随机串：布局 JSON 是给人看、给用户导入导出的
 * （预设文件），可读的 id 让 diff 与手工排错都容易得多。起始序号取"已有
 * 最大值 + 1"，保证重新加载后不会与历史 id 冲突；一次调用内连续分配多个
 * 时由分配器自己递增，避免"新节点还没进树、扫描看不到它"导致撞号。
 */
export function zoneIdAllocator(tree: DockNode): () => string {
    let max = 0;
    const scan = (node: DockNode) => {
        const matched = /^z(\d+)$/.exec(node.id);
        if (matched) max = Math.max(max, Number(matched[1]));
        if (node.t === "split") {
            scan(node.a);
            scan(node.b);
        }
    };
    scan(tree);
    return () => {
        max += 1;
        return `z${max}`;
    };
}

/** 生成一个未占用的 Zone id。 */
export function nextZoneId(tree: DockNode): string {
    return zoneIdAllocator(tree)();
}

/**
 * 生成一个**跨所有布局根**未占用的 Zone id。
 *
 * 【为什么需要布局级的分配器】zone id 此前只需在一棵树内唯一（`findZone` 只在
 * 一棵树里找）。多根之后，zone id 会以 `data-dock-zone` 的形式同时出现在同一份
 * DOM 里，而标签拖拽的重排是按 id 全局查 DOM 的（`resolveTabIndex`）—— 两棵
 * 树各有一个 `z1` 会让重排命中错误的标签条。因此新分配的 id 必须跨根唯一。
 */
export function zoneIdAllocatorForLayout(layout: DockLayout): () => string {
    let max = 0;
    const scan = (node: DockNode) => {
        const matched = /^z(\d+)$/.exec(node.id);
        if (matched) max = Math.max(max, Number(matched[1]));
        if (node.t === "split") {
            scan(node.a);
            scan(node.b);
        }
    };
    for (const tree of Object.values(layout.roots)) if (tree) scan(tree);
    return () => {
        max += 1;
        return `z${max}`;
    };
}

/** 便捷形式：取下一个跨根未占用的 Zone id。 */
export function nextZoneIdInLayout(layout: DockLayout): string {
    return zoneIdAllocatorForLayout(layout)();
}

/**
 * 生成一个未占用的布局根 id（`r<递增整数>`）。
 *
 * 与 zone id 同一套可读性约定：布局 JSON 是给人看的，`r1` / `r2` 让预设文件的
 * diff 可读。`main` 是保留键，分配器只扫 `r<n>` 形状的键。
 */
export function nextRootId(layout: DockLayout): string {
    let max = 0;
    for (const rootId of Object.keys(layout.roots)) {
        const matched = /^r(\d+)$/.exec(rootId);
        if (matched) max = Math.max(max, Number(matched[1]));
    }
    return `r${max + 1}`;
}

/**
 * 在指定的布局根上做一次变换。
 *
 * 【为什么要有它】多根之后，"取一棵树 → 变换 → 写回去"这个动作遍布所有 reducer。
 * 让它只有一个实现点：根不存在时原样返回（空面板的树本来就缺条目，写入前先
 * 由调用方决定要不要播种）。
 */
export function withRoot(
    layout: DockLayout,
    rootId: string,
    transform: (tree: DockNode) => DockNode,
): DockLayout {
    const tree = layout.roots[rootId];
    if (!tree) return layout;
    const next = transform(tree);
    if (next === tree) return layout;
    return { ...layout, roots: { ...layout.roots, [rootId]: next } };
}

/** 按 id 查找 Zone。 */
export function findZone(node: DockNode, zoneId: string): DockNode | null {
    if (node.id === zoneId) return node;
    if (node.t === "split") {
        return findZone(node.a, zoneId) ?? findZone(node.b, zoneId);
    }
    return null;
}

/** 在**所有**布局根里按 id 查找 Zone（zone id 跨根唯一，由分配器保证）。 */
export function findZoneInLayout(layout: DockLayout, zoneId: string): DockNode | null {
    for (const tree of Object.values(layout.roots)) {
        if (!tree) continue;
        const zone = findZone(tree, zoneId);
        if (zone) return zone;
    }
    return null;
}

/** 把树上某个 Zone 替换为新节点（id 不匹配则原样返回）。 */
export function replaceZone(node: DockNode, zoneId: string, next: DockNode): DockNode {
    if (node.id === zoneId) return next;
    if (node.t !== "split") return node;
    return { ...node, a: replaceZone(node.a, zoneId, next), b: replaceZone(node.b, zoneId, next) };
}

/** 替换一个标签组（用于原地改写标签集合，如整组搬家时补回全部标签）。 */
export function replaceTabset(node: DockNode, tabsetId: string, next: DockTabsetNode): DockNode {
    return replaceZone(node, tabsetId, next);
}

/**
 * 规范化：剪空组、塌缩单子分割、修正 active、钳制 ratio。
 *
 * 返回 `null` 表示整棵子树为空（调用方需要把它从父节点上摘掉）。所有会改变
 * 树结构的操作最后都过一遍这里，于是上面 4 条不变式只需在一处维护。
 */
export function pruneTree(node: DockNode): DockNode | null {
    if (node.t === "tabset") {
        const tabs = node.tabs.filter((id, index) => node.tabs.indexOf(id) === index);
        if (tabs.length === 0) return null;
        const active = tabs.includes(node.active) ? node.active : tabs[0];
        return { ...node, tabs, active };
    }

    const a = pruneTree(node.a);
    const b = pruneTree(node.b);
    if (a === null) return b;
    if (b === null) return a;
    if (a === node.a && b === node.b) return node;
    return { ...node, a, b, ratio: clampRatio(node.ratio) };
}

/**
 * 摘除一个窗体（不改变其它窗体的相对顺序）。
 *
 * 注意返回 `null` 的情形：整棵树只剩这一个窗体时，摘掉就什么都不剩了。
 * 调用方（`dockSlice`）必须拒绝把最后一个窗体关掉 —— 空布局无法渲染，
 * 也不该是一个可持久化的状态。
 */
export function removeForm(node: DockNode, formId: string): DockNode | null {
    if (node.t === "tabset") {
        if (!node.tabs.includes(formId)) return node;
        return pruneTree({ ...node, tabs: node.tabs.filter((id) => id !== formId) });
    }
    const a = removeForm(node.a, formId);
    const b = removeForm(node.b, formId);
    if (a === null) return b;
    if (b === null) return a;
    if (a === node.a && b === node.b) return node;
    return { ...node, a, b };
}

/** 摘除一个 Zone 子树（用于把整个标签组移到浮动层）。 */
export function removeZone(node: DockNode, zoneId: string): DockNode | null {
    if (node.t === "tabset") {
        return node.id === zoneId ? null : node;
    }
    if (node.id === zoneId) return null;
    const a = removeZone(node.a, zoneId);
    const b = removeZone(node.b, zoneId);
    if (a === null) return b;
    if (b === null) return a;
    if (a === node.a && b === node.b) return node;
    return { ...node, a, b };
}

/** 新建一个只含单个窗体的标签组。 */
export function makeTabset(zoneId: string, formId: string): DockTabsetNode {
    return { t: "tabset", id: zoneId, tabs: [formId], active: formId };
}

/** 把窗体并入已有标签组。`index` 缺省追加到末尾。 */
export function addFormToTabset(
    node: DockNode,
    tabsetId: string,
    formId: string,
    index?: number,
): DockNode {
    if (node.t === "tabset") {
        if (node.id !== tabsetId) return node;
        // 同一窗体重复插入只改顺序，不产生重复标签。
        const without = node.tabs.filter((id) => id !== formId);
        const at =
            index === undefined ? without.length : Math.max(0, Math.min(index, without.length));
        const tabs = [...without.slice(0, at), formId, ...without.slice(at)];
        return { ...node, tabs, active: formId };
    }
    return {
        ...node,
        a: addFormToTabset(node.a, tabsetId, formId, index),
        b: addFormToTabset(node.b, tabsetId, formId, index),
    };
}

/**
 * 在整个工作区的某一侧拆出新组。
 *
 * 与 `splitTabsetWith`（拆某个组）语义不同，这条用于**默认落点**：右侧停靠栏
 * 应当贴着工作区右边缘、贯通全高，而不是只在时间轴旁边开一列、下方还留着
 * 参数编辑器横跨整幅宽度。用户手动拖到某个组边缘时走的才是后者。
 *
 * `allocate` 允许调用方注入**布局级**的 id 分配器（见 `zoneIdAllocatorForLayout`）：
 * 多根之后 zone id 会同时出现在同一份 DOM 里，跨根唯一性要在分配时保证。
 */
export function splitRootWith(
    tree: DockNode,
    formId: string,
    side: "left" | "right" | "top" | "bottom",
    allocate: () => string = zoneIdAllocator(tree),
): DockNode {
    const dir: DockSplitDir = side === "left" || side === "right" ? "row" : "col";
    const newTabset = makeTabset(allocate(), formId);
    const before = side === "left" || side === "top";
    return {
        t: "split",
        id: allocate(),
        dir,
        ratio: 0.5,
        fixed: null,
        a: before ? newTabset : tree,
        b: before ? tree : newTabset,
    };
}

/** 让包含 `childId` 的分割节点把该侧设为固定像素。 */
export function pinChildSize(tree: DockNode, childId: string, px: number): DockNode {
    const walk = (node: DockNode): DockNode => {
        if (node.t !== "split") return node;
        const next: DockSplitNode = { ...node, a: walk(node.a), b: walk(node.b) };
        if (node.a.id === childId) next.fixed = { side: "a", px };
        else if (node.b.id === childId) next.fixed = { side: "b", px };
        return next;
    };
    return walk(tree);
}

/** 在目标标签组的指定一侧拆出新组。 */
export function splitTabsetWith(
    tree: DockNode,
    tabsetId: string,
    formId: string,
    side: "left" | "right" | "top" | "bottom",
    allocate: () => string = zoneIdAllocator(tree),
): DockNode {
    const target = findZone(tree, tabsetId);
    if (!target || target.t !== "tabset") return tree;

    const dir: DockSplitDir = side === "left" || side === "right" ? "row" : "col";
    const newTabset = makeTabset(allocate(), formId);
    const split: DockSplitNode = {
        t: "split",
        id: allocate(),
        dir,
        ratio: 0.5,
        fixed: null,
        a: side === "left" || side === "top" ? newTabset : target,
        b: side === "left" || side === "top" ? target : newTabset,
    };
    return replaceZone(tree, tabsetId, split);
}

/**
 * 在目标标签组的某一侧拆出新组，并让**新组**固定像素尺寸。
 *
 * 右侧停靠栏（文件浏览器 / 记事本）走这条路径：新组固定在右侧、宽度不随
 * 窗口缩放变化，主编辑区吸收全部变化 —— 与用户"我把它拖到 360px 就该是
 * 360px"的预期一致。
 */
export function splitTabsetWithFixedSize(
    tree: DockNode,
    tabsetId: string,
    formId: string,
    side: "left" | "right" | "top" | "bottom",
    sizePx: number,
    allocate: () => string = zoneIdAllocator(tree),
): DockNode {
    const split = splitTabsetWith(tree, tabsetId, formId, side, allocate);
    const created = findTabsetOfFormNew(split, tree, formId);
    if (!created) return split;
    const parent = findParentSplit(split, created.id);
    if (!parent) return split;
    return replaceZone(split, parent.id, {
        ...parent,
        fixed: { side: parent.a.id === created.id ? "a" : "b", px: sizePx },
    });
}

/** 找出 `next` 相对 `prev` 新增的、包含 `formId` 的标签组。 */
function findTabsetOfFormNew(
    next: DockNode,
    prev: DockNode,
    formId: string,
): DockTabsetNode | null {
    const before = new Set(collectTabsets(prev).map((tabset) => tabset.id));
    for (const tabset of collectTabsets(next)) {
        if (!before.has(tabset.id) && tabset.tabs.includes(formId)) return tabset;
    }
    return null;
}

/** 查找某个 Zone 的父分割节点。 */
export function findParentSplit(node: DockNode, zoneId: string): DockSplitNode | null {
    if (node.t !== "split") return null;
    if (node.a.id === zoneId || node.b.id === zoneId) return node;
    return findParentSplit(node.a, zoneId) ?? findParentSplit(node.b, zoneId);
}

/**
 * 把窗体放到目标位置。
 *
 * `target` 有三种形态：并入某个标签组（可指定插入下标）、在某个标签组的
 * 某一侧拆出新组、或在**整个工作区**的某一侧拆出贯通全高/全宽的新组
 * （根级落点，`{kind:"root"}` —— 拖到停靠区外缘感应带时用，见
 * `buildRootEdgeZones`）。调用方负责先把窗体从旧位置摘除（见 `moveForm`）。
 */
export type DockInsertTarget =
    | { kind: "tab"; rootId?: string; tabsetId: string; index?: number }
    | {
          kind: "split";
          rootId?: string;
          tabsetId: string;
          side: "left" | "right" | "top" | "bottom";
      }
    | { kind: "root"; rootId?: string; side: "left" | "right" | "top" | "bottom" };

export function insertForm(
    tree: DockNode,
    formId: string,
    target: DockInsertTarget,
    allocate: () => string = zoneIdAllocator(tree),
): DockNode {
    if (target.kind === "tab") {
        return addFormToTabset(tree, target.tabsetId, formId, target.index);
    }
    if (target.kind === "root") {
        return splitRootWith(tree, formId, target.side, allocate);
    }
    return splitTabsetWith(tree, target.tabsetId, formId, target.side, allocate);
}

/**
 * 移动窗体：先摘除，再插入。
 *
 * 【为什么必须一次性完成】分两步做会在中间态触发规范化 —— 若窗体是源标签组
 * 的最后一个标签，源组会被剪掉，此时若目标组恰好就是被剪掉的那个（同组内
 * 拖拽重排），插入就会落空。这里在同一次调用里算完，只把最终结果交给规范化。
 *
 * 【源不在树上时必须照常插入】浮动窗体不占布局树，因此它"没有源"——早期实现在
 * 这里直接 `return tree`，而调用方（`dockFormTo` 等）已经把 `floating` 清成 false
 * 并把它移出 `floatOrder`，于是窗体既不在树上也不再浮动，`isFormVisible` 为假，
 * **窗口凭空消失**（用户报告："停靠以后窗口没有被正确展示"，需手动重开）。
 * 把浮窗拖到停靠区、点浮窗标题栏的"重新停靠"，走的都是这条路径。
 *
 * 返回的树保证包含该窗体（除非树本身为空，那是不可渲染状态，由上层兜底）。
 */
export function moveForm(
    tree: DockNode,
    formId: string,
    target: DockInsertTarget,
    allocate: () => string = zoneIdAllocator(tree),
): DockNode {
    const source = collectTabsets(tree).find((tabset) => tabset.tabs.includes(formId));

    // 无源（浮动态）：没有"摘除"这一步，直接插入。
    if (!source) {
        // 根级落点不以任何标签组为参照，摘除与否都只对根做拆分。
        if (target.kind === "root") return insertForm(tree, formId, target, allocate);
        if (findZone(tree, target.tabsetId)) return insertForm(tree, formId, target, allocate);
        // 目标组已不存在（浮窗被拖到刚被剪掉的区域）：退化为并入第一个标签组。
        const fallback = collectTabsets(tree)[0];
        return fallback ? addFormToTabset(tree, fallback.id, formId) : tree;
    }

    // 同组内重排：只改顺序，不摘不插，避免组被剪掉的中间态。
    if (target.kind === "tab" && target.tabsetId === source.id) {
        return addFormToTabset(tree, source.id, formId, target.index);
    }

    const pruned = removeForm(tree, formId);
    if (pruned === null) return tree;

    // 根级落点：以剪枝后的根为参照拆分（它就是用户此刻看到的全部停靠区）。
    if (target.kind === "root") return insertForm(pruned, formId, target, allocate);

    // 目标组可能因摘除而被剪掉（源组就是目标组的情况上面已排除）。
    if (!findZone(pruned, target.tabsetId)) {
        // 目标消失：退化为并入第一个标签组，保证窗体不丢。
        const fallback = collectTabsets(pruned)[0];
        if (!fallback) return tree;
        return addFormToTabset(pruned, fallback.id, formId);
    }

    return insertForm(pruned, formId, target, allocate);
}

/**
 * 把窗体停靠到目标位置，并保证结果**一定可见**。
 *
 * 【为什么要有这个包装，而不是让各处直接调 `moveForm`】"停靠"这件事的语义是
 * "这个窗体现在住在布局树里"，而 `moveForm` 只负责搬运。搬运可能因为各种原因
 * 落空（源是浮动态、目标组已消失、树被剪空），而调用方紧接着就会清掉 `floating`
 * —— 一旦落空，窗体就既不在树上也不浮动，直接消失。把"搬运 + 兜底 + 展开"收在
 * 一个函数里，这条不变式就只有一处实现，将来新增停靠入口也不会漏。
 *
 * 另外顺带展开目标组：往一个折叠的标签组里放窗口，用户的意图显然是"我要看它"，
 * 让它停在折叠态等于什么都没发生。
 */
export function dockForm(
    tree: DockNode,
    formId: string,
    target: DockInsertTarget,
    allocate: () => string = zoneIdAllocator(tree),
): DockNode {
    let next = moveForm(tree, formId, target, allocate);

    // 兜底：搬运没落地（源不在树上且目标也失效等）→ 并入第一个标签组。
    if (!findTabsetOfForm(next, formId)) {
        const fallback = collectTabsets(next)[0];
        if (!fallback) return next;
        next = addFormToTabset(next, fallback.id, formId);
    }

    // 目标组若处于折叠态，展开它 —— 否则窗口"停靠成功"却仍然看不见。
    const host = findTabsetOfForm(next, formId);
    if (host?.collapsed) next = setTabsetCollapsed(next, host.id, false);

    return next;
}

/** 分割线两侧的最小尺寸：防止用户把某一侧拖成不可用的窄条。 */
export const MIN_PANE_PX = 90;

/**
 * 分割节点某一侧的 flex 样式 —— **React 渲染与拖拽直写的唯一来源**。
 *
 * 【为什么必须唯一】拖拽期间为了让指针跟手，样式是**直接写 DOM** 的；而松手后由
 * React 按节点重渲染。两者只要有一个属性不同，就会出现"松手后布局跳一下"或
 * "拖了没生效"。曾经的做法是拖拽期间写 `flex` 简写、松手时 `style.flex = ""`
 * 清空：React 的样式差异更新**只写变化过的属性**，被清掉的 `flex-basis` 落回
 * `auto`，而 React 只重写 `flexGrow`，最终得到 `flex: <ratio> 1 auto` —— 不是按
 * 比例分配，分界线因此"拖了却没正确生效"。现在两边都调用本函数，值必然一致。
 */
export function paneStyle(node: DockSplitNode, side: "a" | "b"): CSSProperties {
    const isA = side === "a";
    const horizontal = node.dir === "row";
    // 自由侧的最小尺寸：保证它**永远不会被固定侧挤成 0**。
    //
    // 【为什么必须给】固定侧若用 `flex: 0 0 <px>`（不可收缩），窗口比它窄时它
    // 照样占满 `px`，自由侧就被压到 0 —— 表现为"停靠一个侧栏之后，时间轴整个
    // 不见了"。固定尺寸来自用户拖拽或默认落点，而窗口可以被缩到任意小，两者
    // 必须有一个能让步：让固定侧让步（它只是侧栏），并给自由侧兜一个下限。
    const freeMin = horizontal ? { minWidth: MIN_PANE_PX } : { minHeight: MIN_PANE_PX };

    if (node.fixed) {
        // 固定侧锁像素，但允许在空间不足时收缩（`flex-shrink: 1`）；自由侧
        // `basis: 0` 不参与收缩，因此全部收缩量都落在固定侧。
        return node.fixed.side === side
            ? { flex: `0 1 ${node.fixed.px}px`, minWidth: 0, minHeight: 0 }
            : { flex: "1 1 0", ...freeMin };
    }
    return {
        flexGrow: isA ? node.ratio : 1 - node.ratio,
        flexShrink: 1,
        flexBasis: 0,
        minWidth: 0,
        minHeight: 0,
    };
}

/**
 * 拖拽期间把两侧写成"目标尺寸"（只改 DOM，不进 Redux）。
 *
 * 写入的值与 `paneStyle` 针对**同一节点**的结果完全相同 —— 因此松手后 React
 * 的差异更新要么无事可做、要么写入同样的值，DOM 始终正确。
 */
export function applyLivePaneStyles(
    paneA: { style: CSSStyleDeclaration } | null,
    paneB: { style: CSSStyleDeclaration } | null,
    node: DockSplitNode,
): void {
    if (paneA) Object.assign(paneA.style, paneStyle(node, "a"));
    if (paneB) Object.assign(paneB.style, paneStyle(node, "b"));
}

/**
 * 一次分隔条拖拽的目标尺寸 —— 也是提交给 Redux 的载荷。
 *
 * 【为什么必须是纯函数并单独测试】这个换算有两个容易写错、且错了只表现为
 * "拖了没正确生效"的点：
 *
 * 1. **固定侧必须保持固定**。无论哪一侧固定，早期实现都写成"侧 A 固定" ——
 *    右侧停靠栏于是从"固定 360px"悄悄变成"自由伸缩"，窗口一缩放行为就变。
 * 2. **钳制必须同时受两侧最小尺寸约束**，且固定侧与自由侧的像素值都要取整
 *    （与提交值一致，否则 React 会因为差 0.5px 再写一次样式）。
 *
 * @param args.dir 分割方向。
 * @param args.fixed 当前固定的是哪一侧（`null` = 按比例）。
 * @param args.minA / minB 两侧最小尺寸（像素）。
 * @param args.available 可分配的总尺寸（已扣掉分隔条）。
 * @param args.pointerOffset 指针相对容器起点的偏移（像素）。
 * @returns 目标 `{ratio, fixed}`；`available <= 0` 时退化为均分且不固定。
 */
export function resolveSplitDragTarget(args: {
    fixed: DockSplitNode["fixed"];
    minA: number;
    minB: number;
    available: number;
    pointerOffset: number;
}): { ratio: number; fixed: DockSplitNode["fixed"] } {
    const { fixed, minA, minB, available, pointerOffset } = args;
    if (!Number.isFinite(available) || available <= 0) {
        return { ratio: 0.5, fixed: null };
    }
    const aSize = Math.min(Math.max(minA, available - minB), Math.max(minA, pointerOffset));
    const ratio = clampRatio(aSize / available);
    if (!fixed) return { ratio, fixed: null };
    const roundedA = Math.round(aSize);
    return fixed.side === "a"
        ? { ratio, fixed: { side: "a", px: roundedA } }
        : { ratio, fixed: { side: "b", px: Math.round(available - roundedA) } };
}

/** 设置分割比例（`fixed` 非空时表示某一侧固定像素）。 */
export function setSplitRatio(
    tree: DockNode,
    splitId: string,
    ratio: number,
    fixed: { side: "a" | "b"; px: number } | null,
): DockNode {
    const node = findZone(tree, splitId);
    if (!node || node.t !== "split") return tree;
    return replaceZone(tree, splitId, { ...node, ratio: clampRatio(ratio), fixed });
}

/** 切换活动标签。 */
export function setActiveTab(tree: DockNode, tabsetId: string, formId: string): DockNode {
    const node = findZone(tree, tabsetId);
    if (!node || node.t !== "tabset" || !node.tabs.includes(formId)) return tree;
    return replaceZone(tree, tabsetId, { ...node, active: formId });
}

/** 折叠/展开标签组。 */
export function setTabsetCollapsed(
    tree: DockNode,
    tabsetId: string,
    collapsed: boolean,
    collapsedPx?: number,
): DockNode {
    const node = findZone(tree, tabsetId);
    if (!node || node.t !== "tabset") return tree;
    const next: DockTabsetNode = { ...node, collapsed };
    if (collapsedPx !== undefined) next.collapsedPx = collapsedPx;
    return replaceZone(tree, tabsetId, next);
}

/** 重命名标签组内某窗体的显示标题（标题存在 forms 上，这里只做顺序无关的占位）。 */
export function moveTabWithin(
    tree: DockNode,
    tabsetId: string,
    formId: string,
    index: number,
): DockNode {
    return addFormToTabset(tree, tabsetId, formId, index);
}

/**
 * 计算 Zone 的矩形分割结果。
 *
 * 纯几何，供渲染与落点判定共用 —— 渲染层不该自己再算一遍，否则"看到的落点"
 * 与"实际落点"会漂移。
 */
export function splitRect(
    rect: DockRect,
    node: Pick<DockSplitNode, "dir" | "ratio" | "fixed">,
    splitterPx: number,
): [DockRect, DockRect] {
    const horizontal = node.dir === "row";
    const available = Math.max(0, (horizontal ? rect.w : rect.h) - splitterPx);

    let aSize: number;
    if (node.fixed === null) {
        aSize = available * clampRatio(node.ratio);
    } else {
        const px = Math.min(available, Math.max(0, node.fixed.px));
        aSize = node.fixed.side === "a" ? px : available - px;
    }
    const bSize = Math.max(0, available - aSize);

    if (horizontal) {
        return [
            { x: rect.x, y: rect.y, w: aSize, h: rect.h },
            { x: rect.x + aSize + splitterPx, y: rect.y, w: bSize, h: rect.h },
        ];
    }
    return [
        { x: rect.x, y: rect.y, w: rect.w, h: aSize },
        { x: rect.x, y: rect.y + aSize + splitterPx, w: rect.w, h: bSize },
    ];
}

/**
 * 某个窗体在它那棵根里的矩形（纯几何，**不读 DOM**）。
 *
 * 【为什么需要它】"打开 MIDI 编辑器时面板有多高"必须在**dispatch 之后、React
 * 重渲染之前**回答 —— 而那一刻 DOM 还是旧的。用 `getBoundingClientRect` 量到的
 * 是上一次布局的高度，于是"矮面板自动最大化"会在第二次打开时才生效。
 *
 * 树 + 根矩形是布局的**唯一事实**：根矩形由停靠宿主给出（`[data-dock-root]`，
 * 打开一个标签**不会**改变它），树由 `splitRect` 逐层切分 —— 与渲染侧 flex
 * 分配等价（见 `DockNodeView` 的注释）。因此这个函数与画面上量到的是同一个数。
 *
 * 折叠的标签组只占 `collapsedPx`：它的内容不可见，把整段高度算给窗体是错的。
 */
export function formRectInRoot(
    node: DockNode,
    rootRect: DockRect,
    formId: string,
    splitterPx: number,
): DockRect | null {
    if (node.t === "tabset") {
        if (!node.tabs.includes(formId)) return null;
        if (!node.collapsed) return rootRect;
        const height = Math.max(0, Math.min(rootRect.h, node.collapsedPx ?? 0));
        return { x: rootRect.x, y: rootRect.y, w: rootRect.w, h: height };
    }
    const [a, b] = splitRect(rootRect, node, splitterPx);
    return (
        formRectInRoot(node.a, a, formId, splitterPx) ??
        formRectInRoot(node.b, b, formId, splitterPx)
    );
}
