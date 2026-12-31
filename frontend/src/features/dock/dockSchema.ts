/*
 * 布局的默认值、归一化与迁移。
 *
 * 【为什么后端只存原始 JSON、校验全放这里】布局 schema 会在功能演进中反复
 * 增删字段。若后端用强类型 struct 承接，每次演进都要改 Rust、加 serde default、
 * 处理旧文件迁移 —— 而这份数据的使用者自始至终只有前端。与 `paramAxisUnits`
 * 的既有决策一致（后端只做透传存储，取值合法性由前端收口）。
 *
 * 【归一化为什么不"整体回退默认"】用户可能花了十分钟排出满意的布局，任何
 * 一个字段坏掉都不该让它全丢。这里逐项修补：剔除未注册面板、修 active、
 * 剪空组、钳制越界尺寸，只有在**树彻底不可用**时才回退默认。配置文件损坏
 * 时保留 `.bak` 兜底是同一套思路（见 `config.rs` 的 `save_config`）。
 *
 * 【为什么默认布局只含两个主窗体】面板注册发生在模块加载期，而 Redux 的
 * 初始状态在更早的模块求值期就算好了 —— 这里若去读注册表，很可能读到空表，
 * 得到一个没有时间轴的界面。因此默认布局只写死两个主窗体的常量 id，其余
 * 面板由 `ensureRegisteredPanels()` 在注册完成后补齐为"已关闭"的窗体记录。
 */

import {
    clampRatio,
    collectDockedForms,
    collectTabsets,
    findTabsetOfForm,
    insertForm,
    isFormActiveVisible,
    isFormVisible,
    isPanelForm,
    makeTabset,
    nextZoneIdInLayout,
    pinChildSize,
    pruneTree,
    removeForm,
    resolveFormRelation,
    rootOfForm,
    type DockFormRelation,
    splitRootWith,
    type DockInsertTarget,
} from "./dockTree";
import { panelDepth } from "./dockPanel";
import { getPanel, isPanelRegistered, listPanels, type PanelDefinition } from "./panelRegistry";
import { frontendLog } from "../../services/frontendLog";
import {
    DOCK_LAYOUT_SCHEMA,
    DOCK_MAX_PANEL_DEPTH_HARD,
    DOCK_PANEL_FORM,
    MAIN_ROOT_ID,
    type DockFloatGeometry,
    type DockForm,
    type DockPlacement,
    type DockGutterSizes,
    type DockLayout,
    type DockNode,
    type DockPreset,
    type DockRect,
    type DockSplitNode,
    type DockTabPosition,
    type DockTabsetNode,
    type DockFloatMode,
} from "./dockTypes";

/** 沟槽尺寸的合法区间（与面板定义里的最小值保持一致）。 */
export const GUTTER_LIMITS = {
    timelineTrackHeaderPx: { min: 120, max: 560, fallback: 256 },
} as const;

export const DEFAULT_GUTTER_SIZES: DockGutterSizes = {
    timelineTrackHeaderPx: 256,
};

/**
 * ARA 插件形态**首次使用**时的轨道头宽度。
 *
 * 【为什么单独一个值】插件窗口下限是 640×400，而默认的 256px 会吃掉 **40%** 的宽度，
 * 时间轴几乎看不见 —— 不是"挤一点"，是一开始就不能用。用户第一件事必然是把它拖小。
 * 只在"插件还没有自己的布局"那一次生效；用户调过之后就跟随用户的值。
 */
export const PLUGIN_DEFAULT_TRACK_HEADER_PX = 140;

/** 主编辑区面板的窗体 id（与 `registerBuiltinPanels` 的命名约定一致）。 */
export const MAIN_FORM_TIMELINE = "timeline";
export const MAIN_FORM_PARAM_EDITOR = "paramEditor";

export type { DockPlacement };

/** 出厂布局：与重构前的默认视觉一致（上时间轴 / 下参数编辑器，侧栏默认关闭）。 */
/** 归一化浮动形态（未知值回退到进程内浮层）。 */
export function normalizeFloatMode(value: unknown): DockFloatMode {
    return value === "osWindow" ? "osWindow" : "inApp";
}

/** 归一化独立窗口的屏幕坐标；非法值返回 null（下次打开时按默认位置摆放）。 */
/** 归一化标签行位置（未知值回退到默认 `"bottom"`）。 */
export function normalizeTabPosition(value: unknown): DockTabPosition {
    return value === "top" ? "top" : "bottom";
}

/**
 * 出厂布局。
 *
 * 【为什么按形态分叉】插件窗口由宿主决定、下限 640x400，而**参数编辑器才是插件里的
 * 主要工作面** —— 宿主自己的时间轴轨道已经承担了 HiFiShifter 时间轴的大部分职责。
 * 因此插件里把两者做成**同一位置的标签页**，活动标签默认落在参数编辑器上；
 * 独立 App 仍是"上时间轴 / 下参数编辑器"的上下堆叠。
 *
 * 标签顺序两个形态一致（时间轴在前），只有"当前显示谁"不同 —— 这样用户在插件里
 * 切到时间轴时，看到的位置与独立 App 的上下关系对得上。
 */
export function createDefaultDockLayout(mode: DockMode = "standalone"): DockLayout {
    if (mode === "plugin") return createPluginDefaultDockLayout();
    if (mode === "mobile") return createMobileDefaultDockLayout();
    return createStandaloneDefaultDockLayout();
}

/**
 * 布局所属的运行形态（决定出厂排布）。
 *
 * 【为什么是三值而不是"桌面 / 插件"两值】移动端不是"更小的桌面"：390×844 上
 * 打开文件浏览器后时间轴只剩 134px，而时间轴的最小可用宽度实测是 684px（标尺 +
 * 轨道头 256 + 一屏可见的波形）。用户因此必然把面板全关掉、只留一个标签组。
 * 那份布局放到桌面上是"只剩一个面板"，放到插件里是"六个面板全关"—— 三个形态
 * 各留一份，谁也不覆盖谁。
 */
export type DockMode = "standalone" | "plugin" | "mobile";

/**
 * 应用形态 → 停靠剖面。
 *
 * 【为什么单独一个函数】`dockSlice` 的初始 state 在**模块求值期**就算好了，而它
 * 必须与 `dockThunks` 之后读到的剖面一致。两处各写一次三元式，改一处就会分叉
 * （症状：初始布局是移动版，hydrate 之后却按桌面槽位读写）。收敛成一个函数，
 * 分叉在类型层面就不可能发生。
 */
export function dockModeForForm(form: "desktop" | "plugin" | "mobile"): DockMode {
    if (form === "plugin") return "plugin";
    if (form === "mobile") return "mobile";
    return "standalone";
}

/** MIDI 编辑器面板 id（与 `registerBuiltinPanels.PANEL_MIDI_EDITOR` 同一个值）。 */
const MIDI_EDITOR_FORM_ID = "midiEditor";

/** 独立 App 的出厂布局：上时间轴 / 下参数编辑器（与重构前的默认视觉一致）。 */
function createStandaloneDefaultDockLayout(): DockLayout {
    const tree: DockSplitNode = {
        t: "split",
        id: "z1",
        dir: "col",
        ratio: 0.6,
        fixed: null,
        a: { t: "tabset", id: "z2", tabs: [MAIN_FORM_TIMELINE], active: MAIN_FORM_TIMELINE },
        b: {
            t: "tabset",
            id: "z3",
            tabs: [MAIN_FORM_PARAM_EDITOR],
            active: MAIN_FORM_PARAM_EDITOR,
        },
    };

    return {
        schema: DOCK_LAYOUT_SCHEMA,
        roots: { [MAIN_ROOT_ID]: tree },
        forms: {
            [MAIN_FORM_TIMELINE]: {
                id: MAIN_FORM_TIMELINE,
                panelId: MAIN_FORM_TIMELINE,
                float: null,
            },
            [MAIN_FORM_PARAM_EDITOR]: {
                id: MAIN_FORM_PARAM_EDITOR,
                panelId: MAIN_FORM_PARAM_EDITOR,
                float: null,
            },
        },
        order: [MAIN_FORM_TIMELINE, MAIN_FORM_PARAM_EDITOR],
        floatOrder: [],
        gutters: { ...DEFAULT_GUTTER_SIZES },
        tabPosition: "bottom",
        presets: {},
        activePreset: null,
    };
}

/**
 * 插件形态的出厂布局：时间轴与参数编辑器**并列成标签页**，活动标签是参数编辑器。
 *
 * 【为什么不是上下堆叠】插件窗口的宽度与高度都由宿主给（下限 640x400）。上下堆叠在
 * 那个尺寸下会把两边都压到最小尺寸 —— 而用户绝大多数时间是在参数编辑器里工作，
 * 时间轴只是偶尔切过去看一眼。同一位置的标签页把"两个面板都要占高度"变成
 * "一个位置两个视图"，参数编辑器因此拿到全部高度。
 *
 * 【为什么活动标签是参数编辑器】见上。标签顺序仍是"时间轴、参数编辑器"，
 * 与独立 App 的上下顺序一致。
 */
function createPluginDefaultDockLayout(): DockLayout {
    /*
     * 【MIDI 编辑器必须在出厂标签组里】插件布局是**用户第一次打开插件**看到的唯一
     * 东西。它此前只有"时间轴、参数编辑器"两个标签，MIDI 编辑器只能由"双击 MIDI
     * 片段"打开 —— 而现场那份配置里 `dockPlugin` 的 tabs 正是只有这两项，用户
     * 因此完全看不到 MIDI 编辑器（旧窗体还绑着上一次 ARA 会话的 GUID）。
     */
    const tree: DockTabsetNode = {
        t: "tabset",
        id: "z1",
        tabs: [MAIN_FORM_TIMELINE, MAIN_FORM_PARAM_EDITOR, MIDI_EDITOR_FORM_ID],
        active: MAIN_FORM_PARAM_EDITOR,
    };
    return {
        schema: DOCK_LAYOUT_SCHEMA,
        roots: { [MAIN_ROOT_ID]: tree },
        forms: {
            [MAIN_FORM_TIMELINE]: {
                id: MAIN_FORM_TIMELINE,
                panelId: MAIN_FORM_TIMELINE,
                float: null,
            },
            [MAIN_FORM_PARAM_EDITOR]: {
                id: MAIN_FORM_PARAM_EDITOR,
                panelId: MAIN_FORM_PARAM_EDITOR,
                float: null,
            },
            [MIDI_EDITOR_FORM_ID]: {
                id: MIDI_EDITOR_FORM_ID,
                panelId: MIDI_EDITOR_FORM_ID,
                float: null,
            },
        },
        order: [MAIN_FORM_TIMELINE, MAIN_FORM_PARAM_EDITOR, MIDI_EDITOR_FORM_ID],
        floatOrder: [],
        // 轨道头宽度直接并进来 —— 此前由 `hydrateDock` 的 `pluginFirstRun` 补丁单独
        // 覆盖，那是"两处表达同一件事"，必然有一处会漏。
        gutters: { ...DEFAULT_GUTTER_SIZES, timelineTrackHeaderPx: PLUGIN_DEFAULT_TRACK_HEADER_PX },
        tabPosition: "bottom",
        presets: {},
        activePreset: null,
    };
}

/**
 * 移动形态的轨道头宽度。
 *
 * 【为什么是下限而不是某个"好看的值"】移动端时间轴的可视宽度只有 390px；默认的
 * 256px 会吃掉 66%，波形区几乎不存在。取 `GUTTER_LIMITS` 的下限（120px）：它同时
 * 是"轨道头里还能放下静音/独奏两枚 44px 按钮"的下限。用户仍可拖动加宽。
 */
export const MOBILE_DEFAULT_TRACK_HEADER_PX = 120;

/**
 * 移动形态的出厂布局：**单个标签组**，活动标签是时间轴。
 *
 * 【为什么与插件形态同构、但活动标签不同】两者的结构约束相同（视口窄，两个面板
 * 不能上下堆叠），因此都是"一个位置、两个视图"。但插件里活动标签是参数编辑器 ——
 * 因为宿主自己的轨道区已经承担了"看得见素材"的职责；而移动端**没有宿主**，时间轴
 * 是唯一的素材入口（导入落在这里、片段在这里、选中片段才谈得上编辑）。把空白的
 * 参数编辑器摆在首屏，用户看到的是一片什么都没有的画布。
 *
 * 【为什么没有独立的"文件浏览器"标签】移动端的文件浏览器是**工作区浏览器**
 * （见 `platform/paths.rs` 的存储模型），它由顶栏的抽屉打开、以全屏 sheet 呈现，
 * 不占标签位 —— 在 390px 上给它一个标签位等于永远少一个主工作区。
 */
function createMobileDefaultDockLayout(): DockLayout {
    const tree: DockTabsetNode = {
        t: "tabset",
        id: "z1",
        tabs: [MAIN_FORM_TIMELINE, MAIN_FORM_PARAM_EDITOR],
        active: MAIN_FORM_TIMELINE,
    };
    return {
        schema: DOCK_LAYOUT_SCHEMA,
        roots: { [MAIN_ROOT_ID]: tree },
        forms: {
            [MAIN_FORM_TIMELINE]: {
                id: MAIN_FORM_TIMELINE,
                panelId: MAIN_FORM_TIMELINE,
                float: null,
            },
            [MAIN_FORM_PARAM_EDITOR]: {
                id: MAIN_FORM_PARAM_EDITOR,
                panelId: MAIN_FORM_PARAM_EDITOR,
                float: null,
            },
        },
        order: [MAIN_FORM_TIMELINE, MAIN_FORM_PARAM_EDITOR],
        floatOrder: [],
        gutters: { ...DEFAULT_GUTTER_SIZES, timelineTrackHeaderPx: MOBILE_DEFAULT_TRACK_HEADER_PX },
        tabPosition: "bottom",
        presets: {},
        activePreset: null,
    };
}

/**
 * 把已注册但布局里没有的面板补成"已关闭"的窗体记录。
 *
 * 两个调用时机：面板注册完成之后（内置面板在 App 模块加载期注册），以及
 * 从磁盘恢复布局之后（用户可能卸载过某个面板，或该面板是新版本才有的）。
 * 补成"已关闭"而不是直接打开，是为了让升级不改变用户已经摆好的界面。
 */
export function ensureRegisteredPanels(layout: DockLayout): DockLayout {
    const forms = { ...layout.forms };
    const order = [...layout.order];
    let changed = false;
    for (const panel of listPanels()) {
        if (forms[panel.id]) continue;
        // 新面板一律是"已关闭"：启动时不该有任何面板自己冒出来。`openAsFloating`
        // 只影响用户**打开**它时的形态（见 `openPanelInLayout`）。
        forms[panel.id] = { id: panel.id, panelId: panel.id, float: null, floating: false };
        order.push(panel.id);
        changed = true;
    }
    return changed ? { ...layout, forms, order } : layout;
}

/**
 * 把"落在某个角上"的声明解析成具体几何。
 *
 * 位置依赖主窗口尺寸，而布局对象可能在非浏览器环境（测试）里构造 —— 因此这里
 * 对 `window` 缺失做降级，而不是让调用方各自判断。
 */
function resolveOpenFloat(spec: NonNullable<PanelDefinition["openAsFloating"]>): DockFloatGeometry {
    // 位置交给**锚点**在渲染时解析（见 `DockFloatAnchor`）：打开那一刻量到的窗口
    // 尺寸未必是最终值，写死坐标会让浮窗停在偏高的位置。x/y 只是占位值。
    return {
        x: 0,
        y: 0,
        w: spec.width,
        h: spec.height,
        anchor: spec.anchor,
        anchorMarginPx: spec.marginPx ?? 24,
        // 偏移与锚点同生共死：它在渲染时叠加在锚点落点上，用于与同角的其它面板错开。
        anchorOffsetX: spec.offsetX ?? 0,
        anchorOffsetY: spec.offsetY ?? 0,
    };
}

function clampNumber(value: unknown, min: number, max: number, fallback: number): number {
    if (typeof value !== "number" || !Number.isFinite(value)) return fallback;
    return Math.min(max, Math.max(min, Math.round(value)));
}

function normalizeGutters(raw: unknown): DockGutterSizes {
    const input = (raw ?? {}) as Partial<DockGutterSizes>;
    return {
        timelineTrackHeaderPx: clampNumber(
            input.timelineTrackHeaderPx,
            GUTTER_LIMITS.timelineTrackHeaderPx.min,
            GUTTER_LIMITS.timelineTrackHeaderPx.max,
            GUTTER_LIMITS.timelineTrackHeaderPx.fallback,
        ),
    };
}

/**
 * 归一化期间分配一个未占用的 Zone id。
 *
 * 与 `dockTree.zoneIdAllocator` 的命名约定一致（`z<递增整数>`），但归一化是
 * 边解析边建树，没有完整的树可扫描 —— 已见过的 id 都记在 `seenZoneIds` 里，
 * 据此取最大序号 +1，并逐个递增直到真正未占用（树上还可能有不符合
 * `z<数字>` 形状的合法 id）。
 */
function mintZoneId(seenZoneIds: ReadonlySet<string>): string {
    let max = 0;
    for (const id of seenZoneIds) {
        const matched = /^z(\d+)$/.exec(id);
        if (matched) max = Math.max(max, Number(matched[1]));
    }
    let candidate = `z${max + 1}`;
    while (seenZoneIds.has(candidate)) {
        max += 1;
        candidate = `z${max + 1}`;
    }
    return candidate;
}

/** 解析节点的 Zone id：重复的现场重编，保证**归一化产出的树上 id 唯一**。 */
function resolveZoneId(node: Record<string, unknown>, seenZoneIds: Set<string>): string {
    const raw = typeof node.id === "string" && node.id ? node.id : "z0";
    if (!seenZoneIds.has(raw)) {
        seenZoneIds.add(raw);
        return raw;
    }
    // 重复的 Zone id（损坏的配置、手工拼装的 JSON）必须重编：findZone/replaceZone
    // 只认第一个，而 addFormToTabset 会把窗体插进**每一个**同 id 的组 —— 一个
    // "拖入标签组"的动作就会同时改掉两个组。现场发一个新 id，两个组都保持可用。
    const minted = mintZoneId(seenZoneIds);
    seenZoneIds.add(minted);
    return minted;
}

/** 校验并修补一棵布局树；返回 null 表示这棵子树不可用（调用方剪掉它）。 */
function normalizeTree(
    raw: unknown,
    knownForms: Set<string>,
    seen: Set<string>,
    seenZoneIds: Set<string>,
): DockNode | null {
    if (!raw || typeof raw !== "object") return null;
    // 输入来自磁盘/API，形状完全不可信：按 `Record<string, unknown>` 逐字段取值，
    // 而不是断言成联合类型 —— 后者会让 `node.t` 窄化成 `never`，后续取值全部报错。
    const node = raw as Record<string, unknown>;

    if (node.t === "tabset") {
        const tabs = Array.isArray(node.tabs) ? node.tabs : [];
        const kept: string[] = [];
        for (const tab of tabs) {
            // 三重过滤：必须是字符串、面板仍注册着、且没在别处出现过。
            if (typeof tab !== "string") continue;
            if (!knownForms.has(tab) || seen.has(tab)) continue;
            seen.add(tab);
            kept.push(tab);
        }
        if (kept.length === 0) return null;
        const active =
            typeof node.active === "string" && kept.includes(node.active) ? node.active : kept[0];
        const tabset: DockTabsetNode = {
            t: "tabset",
            id: resolveZoneId(node, seenZoneIds),
            tabs: kept,
            active,
        };
        if (node.collapsed === true) {
            tabset.collapsed = true;
            if (typeof node.collapsedPx === "number" && Number.isFinite(node.collapsedPx)) {
                tabset.collapsedPx = clampNumber(node.collapsedPx, 20, 400, 26);
            }
        }
        return tabset;
    }

    if (node.t === "split") {
        const a = normalizeTree(node.a, knownForms, seen, seenZoneIds);
        const b = normalizeTree(node.b, knownForms, seen, seenZoneIds);
        if (a === null) return b;
        if (b === null) return a;
        const fixedRaw = node.fixed as DockSplitNode["fixed"] | null | undefined;
        const fixed =
            fixedRaw && (fixedRaw.side === "a" || fixedRaw.side === "b")
                ? { side: fixedRaw.side, px: clampNumber(fixedRaw.px, 80, 4000, 320) }
                : null;
        return {
            t: "split",
            id: resolveZoneId(node, seenZoneIds),
            dir: node.dir === "col" ? "col" : "row",
            // ratio 必须在入口就钳制：`pruneTree` 只在子树变化时才顺手钳一次，
            // 损坏的 `ratio: 999` 会原样存活到渲染，`paneStyle` 算出负的
            // flexGrow，整侧被挤成不可用。缺失/非法值由 `clampRatio` 回退 0.5。
            ratio: typeof node.ratio === "number" ? clampRatio(node.ratio) : 0.5,
            fixed,
            a,
            b,
        };
    }

    return null;
}

/**
 * 浮窗几何的上限（像素）。
 *
 * 与下方锚点偏移的钳制（±4000）同源：比所有常见屏幕都大，正常拖放永远碰不到；
 * 但没有上限时，损坏的落盘数据（例如 `w: 100000`）会渲染出一个撑爆视口的浮窗。
 * x/y 不设上限：它们由拖拽时的 `clampFloatRect` 与视口绑定，落盘值偏大只影响
 * 下一次打开的位置，不像失控的尺寸那样直接破坏布局。
 */
const FLOAT_GEOMETRY_MAX_PX = 4000;

function normalizeFloat(raw: unknown): DockForm["float"] {
    if (!raw || typeof raw !== "object") return null;
    const value = raw as Record<string, unknown>;
    const num = (key: string, min: number, fallback: number, max = Number.POSITIVE_INFINITY) => {
        const candidate = value[key];
        if (typeof candidate !== "number" || !Number.isFinite(candidate)) return fallback;
        const clamped = Math.max(min, Math.round(candidate));
        return Math.min(max, clamped);
    };
    const float: NonNullable<DockForm["float"]> = {
        x: num("x", -4000, 120),
        y: num("y", -4000, 120),
        w: num("w", 160, 420, FLOAT_GEOMETRY_MAX_PX),
        h: num("h", 120, 320, FLOAT_GEOMETRY_MAX_PX),
    };
    if (value.maximized === true) float.maximized = true;
    if (value.minimized === true) float.minimized = true;
    // 锚点必须原样保留：丢了它，一次落盘就退化成写死的坐标，窗口尺寸变化后
    // 浮窗不再跟随（见 `DockFloatAnchor`）。
    if (value.anchor === "bottom-right" || value.anchor === "center") {
        float.anchor = value.anchor;
        float.anchorMarginPx = clampNumber(value.anchorMarginPx, 0, 400, 24);
        // 偏移同锚点一起保留：丢了它，两个默认浮出的面板会落回同一处完全重叠。
        float.anchorOffsetX = clampNumber(value.anchorOffsetX, -4000, 4000, 0);
        float.anchorOffsetY = clampNumber(value.anchorOffsetY, -4000, 4000, 0);
    } else {
        float.anchor = null;
    }
    const restore = value.restore as DockRect | null | undefined;
    if (restore && typeof restore === "object") {
        const rx = Number(restore.x);
        const ry = Number(restore.y);
        const rw = Number(restore.w);
        const rh = Number(restore.h);
        if ([rx, ry, rw, rh].every((n) => Number.isFinite(n))) {
            float.restore = { x: rx, y: ry, w: rw, h: rh };
        }
    }
    return float;
}

/**
 * 归一化一份布局（来自磁盘、预设或 API）。
 *
 * @param raw 磁盘 / 预设 / API 给来的原始值。
 * @param mode 运行形态：决定"整体回退"时套哪一份**出厂布局**。插件的出厂布局是
 *   并列标签页，独立 App 是上下堆叠 —— 两者不可互相顶替（见 createDefaultDockLayout）。
 */
export function normalizeDockLayout(raw: unknown, mode: DockMode = "standalone"): DockLayout {
    // 迁移入口先行（见 migrateDockLayout）：来自更新版本的布局当前构建读不懂，
    // 逐项修补只会得到一份被曲解的布局 —— 整体回退默认。布局的全部导入/恢复
    // 路径（hydrateDock / setDockLayout / applyDockPreset）都汇聚到这里，版本
    // 判断因此只需这一处。
    const migrated = migrateDockLayout(raw);
    if (migrated === null || typeof migrated !== "object") return createDefaultDockLayout(mode);
    const input = migrated as Partial<DockLayout>;

    // ── 窗体：剔除面板已不存在的记录（插件被卸载等）────────────────
    const rawForms = (input.forms ?? {}) as Record<string, Partial<DockForm>>;
    const forms: Record<string, DockForm> = {};
    for (const [formId, form] of Object.entries(rawForms)) {
        if (!form || typeof form !== "object") continue;
        const panelId = typeof form.panelId === "string" ? form.panelId : formId;
        const isPanel = panelId === DOCK_PANEL_FORM;
        if (isPanel) {
            // 面板不在注册表里，靠 `childRootId` 放行：根 id 缺失/非法的面板无法
            // 渲染也无法播种，属于"坏字段修复"，整条丢弃（其余成员退化为已关闭）。
            if (typeof form.childRootId !== "string" || !form.childRootId) continue;
        } else if (!isPanelRegistered(panelId)) {
            continue;
        }
        const next: DockForm = { id: formId, panelId, float: normalizeFloat(form.float) };
        // 兼容早期落盘数据：那时 `float != null` 就是"正在浮动"，没有独立标志。
        next.floating =
            form.floating === true || (form.floating === undefined && next.float !== null);
        next.floatMode = normalizeFloatMode(form.floatMode);
        if (typeof form.title === "string" && form.title.trim()) next.title = form.title;
        // 派生标题与用户标题同待遇：trim、上限 200（与 renameForm 的输入上限一致）。
        if (typeof form.autoTitle === "string" && form.autoTitle.trim()) {
            next.autoTitle = form.autoTitle.trim().slice(0, 200);
        }
        if (form.props && typeof form.props === "object") {
            next.props = form.props as Record<string, unknown>;
        }
        if (isPanel) next.childRootId = form.childRootId;
        forms[formId] = next;
    }

    // 主编辑区面板缺失时补齐 —— 否则用户会得到一个没有时间轴的界面。
    for (const panelId of [MAIN_FORM_TIMELINE, MAIN_FORM_PARAM_EDITOR]) {
        if (forms[panelId] || !isPanelRegistered(panelId)) continue;
        forms[panelId] = { id: panelId, panelId, float: null, floating: false };
    }

    const knownForms = new Set(Object.keys(forms));

    // ── 根表：主根必在；其余只保留被面板引用的（孤儿根丢弃）────────
    const rawRoots = (input.roots ?? {}) as Record<string, unknown>;
    const seen = new Set<string>();
    // Zone id 的唯一性必须**跨根**成立，而不是每棵树各自成立：`rootIdOfZone`
    // 与 DOM 全局的标签查找只认第一个同 id 的节点。主根与某个面板根共用一个
    // id 时（手工编辑/导入的 JSON），按 id 改树会命中错误的工作区。与 `seen`
    // （窗体去重）同源，一份共享给下面每一次 normalizeTree。
    const seenZoneIds = new Set<string>();
    const roots: Record<string, DockNode> = {};
    const defaultTree = createDefaultDockLayout(mode).roots[MAIN_ROOT_ID] as DockNode;
    // 主根缺失或不可用 → 出厂布局。主是不可渲染的空缺，属于可以整体回退的一类。
    const mainNorm = normalizeTree(
        rawRoots[MAIN_ROOT_ID] ?? defaultTree,
        knownForms,
        seen,
        seenZoneIds,
    );
    roots[MAIN_ROOT_ID] = pruneTree(mainNorm ?? defaultTree) ?? defaultTree;
    for (const [rootId, rawTree] of Object.entries(rawRoots)) {
        if (rootId === MAIN_ROOT_ID) continue;
        const owned = Object.values(forms).some((form) => form.childRootId === rootId);
        if (!owned) continue;
        const norm = normalizeTree(rawTree, knownForms, seen, seenZoneIds);
        const pruned = norm ? pruneTree(norm) : null;
        // pruned === null = 面板的所有成员都不可用 → 空面板（根条目缺席即空）。
        if (pruned) roots[rootId] = pruned;
    }
    // 兼容直接传入的 v1 形状（未经迁移入口的调用方）：单棵 tree 视作主根。
    const legacyTree = (input as { tree?: unknown }).tree;
    if (!rawRoots[MAIN_ROOT_ID] && legacyTree && typeof legacyTree === "object") {
        const norm = normalizeTree(legacyTree, knownForms, seen, seenZoneIds);
        roots[MAIN_ROOT_ID] = pruneTree(norm ?? roots[MAIN_ROOT_ID]) ?? roots[MAIN_ROOT_ID];
    }

    breakPanelCycles(forms, roots);
    enforcePanelDepthCap(forms, roots);

    // ── 顺序：磁盘上的顺序优先，缺的按窗体表补全 ─────────────────
    const order: string[] = [];
    const rawOrder = Array.isArray(input.order) ? input.order : [];
    for (const formId of rawOrder) {
        if (typeof formId === "string" && forms[formId] && !order.includes(formId))
            order.push(formId);
    }
    for (const formId of Object.keys(forms)) {
        if (!order.includes(formId)) order.push(formId);
    }

    // 可见性互斥：出现在**任何**根里的窗体必然处于停靠态（浮窗不占布局树）。
    // 注意只清 `floating`，**保留** `float` 几何 —— 那是"下次拆下来时用多大"。
    for (const form of Object.values(forms)) {
        if (!form.floating) continue;
        const docked = Object.values(roots).some((tree) => findTabsetOfForm(tree, form.id));
        if (docked) form.floating = false;
    }

    const floatOrder: string[] = [];
    const rawFloatOrder = Array.isArray(input.floatOrder) ? input.floatOrder : [];
    for (const formId of rawFloatOrder) {
        if (forms[formId]?.floating && !floatOrder.includes(formId)) floatOrder.push(formId);
    }
    for (const form of Object.values(forms)) {
        if (form.floating && !floatOrder.includes(form.id)) floatOrder.push(form.id);
    }

    return {
        schema: DOCK_LAYOUT_SCHEMA,
        roots,
        forms,
        order,
        floatOrder,
        gutters: normalizeGutters(input.gutters),
        tabPosition: normalizeTabPosition(input.tabPosition),
        presets: normalizePresets(input.presets, knownForms),
        activePreset: typeof input.activePreset === "string" ? input.activePreset : null,
    };
}

/**
 * 面板环形引用的归一化防护。
 *
 * 交互路径有自引用防护（拖拽时排除自己子树里的落点），但布局是持久化 JSON，
 * 手工编辑或外部工具可能拼出 A 含 B、B 又含 A 的环 —— 渲染是递归的，环就是
 * 栈溢出。这里沿"面板 → 它的树里直接引用的面板"建图做 DFS，环上成员从它们
 * 被引用的每一棵根里摘除（摘成空根的删除条目 = 面板退化为空面板）。
 */
function breakPanelCycles(forms: Record<string, DockForm>, roots: Record<string, DockNode>): void {
    const edges = new Map<string, string[]>();
    for (const form of Object.values(forms)) {
        if (!isPanelForm(form) || !form.childRootId) continue;
        const tree = roots[form.childRootId];
        edges.set(
            form.id,
            tree
                ? collectDockedForms(tree).filter((id) => {
                      const member = forms[id];
                      return member ? isPanelForm(member) : false;
                  })
                : [],
        );
    }
    const mark = new Map<string, 0 | 1 | 2>();
    const cyclic = new Set<string>();
    const visit = (id: string): void => {
        const state = mark.get(id) ?? 0;
        if (state === 1) {
            cyclic.add(id);
            return;
        }
        if (state === 2) return;
        mark.set(id, 1);
        for (const child of edges.get(id) ?? []) visit(child);
        mark.set(id, 2);
    };
    for (const id of edges.keys()) visit(id);
    if (cyclic.size === 0) return;
    for (const panelId of cyclic) {
        for (const [rootId, tree] of Object.entries(roots)) {
            const next = removeForm(tree, panelId);
            if (next === null) delete roots[rootId];
            else if (next !== tree) roots[rootId] = next;
        }
    }
}

/**
 * 面板嵌套的硬上限（`DOCK_MAX_PANEL_DEPTH_HARD`）。
 *
 * 交互上限是用户设置（`maxPanelDepth`），归一化读不到设置 —— 但递归渲染必须
 * 有最后一道与设置无关的防线：超限面板从它的父容器里摘除（窗体记录保留，
 * 退化为已关闭）。摘除后它的整棵子树不可达，无需递归处理。
 */
function enforcePanelDepthCap(
    forms: Record<string, DockForm>,
    roots: Record<string, DockNode>,
): void {
    const layout: DockLayout = {
        schema: DOCK_LAYOUT_SCHEMA,
        roots,
        forms,
        order: Object.keys(forms),
        floatOrder: [],
        gutters: DEFAULT_GUTTER_SIZES,
        tabPosition: "bottom",
    };
    const offenders = Object.values(forms)
        .filter((form) => isPanelForm(form) && form.childRootId)
        .filter((form) => panelDepth(layout, form.id) > DOCK_MAX_PANEL_DEPTH_HARD);
    for (const form of offenders) {
        for (const [rootId, tree] of Object.entries(roots)) {
            const next = removeForm(tree, form.id);
            if (next === null) delete roots[rootId];
            else if (next !== tree) roots[rootId] = next;
        }
    }
}

function normalizePresets(raw: unknown, knownForms: Set<string>): Record<string, DockPreset> {
    if (!raw || typeof raw !== "object") return {};
    const out: Record<string, DockPreset> = {};
    for (const [name, value] of Object.entries(raw as Record<string, Partial<DockPreset>>)) {
        if (!value || typeof value !== "object") continue;
        // 窗体记录沿用外层布局的 knownForms 过滤：预设引用的面板必须当前存在
        // （面板被解散后再套旧预设，引用会被剔除而不是凭空复活）。
        const forms: Record<string, DockForm> = {};
        for (const [formId, form] of Object.entries(value.forms ?? {})) {
            if (!form || typeof form !== "object") continue;
            const panelId = typeof form.panelId === "string" ? form.panelId : formId;
            const isPanel = panelId === DOCK_PANEL_FORM;
            if (isPanel) {
                if (typeof form.childRootId !== "string" || !form.childRootId) continue;
            } else if (!knownForms.has(formId) || !isPanelRegistered(panelId)) {
                continue;
            }
            const next: DockForm = { id: formId, panelId, float: normalizeFloat(form.float) };
            next.floating =
                form.floating === true || (form.floating === undefined && next.float !== null);
            next.floatMode = normalizeFloatMode(form.floatMode);
            if (typeof form.title === "string" && form.title.trim()) next.title = form.title;
            if (typeof form.autoTitle === "string" && form.autoTitle.trim()) {
                next.autoTitle = form.autoTitle.trim().slice(0, 200);
            }
            if (isPanel) next.childRootId = form.childRootId;
            forms[formId] = next;
        }
        const presetKnownForms = new Set(Object.keys(forms));

        // 根表：v2 形状的 `roots`，或 v1 遗留的单棵 `tree`（就地升级为主根，
        // 下次落盘自动写成 v2 形状 —— 与顶层布局的迁移同一待遇）。
        const legacy = value as Record<string, unknown>;
        const rawRoots = (legacy.roots ??
            (legacy.tree ? { [MAIN_ROOT_ID]: legacy.tree } : {})) as Record<string, unknown>;
        const seen = new Set<string>();
        // 同 normalizeDockLayout：预设内的 Zone id 也必须在它的**所有根之间**
        // 唯一，否则套用该预设后会复现"按 id 改树命中错误根"的问题。
        const seenZoneIds = new Set<string>();
        const roots: Record<string, DockNode> = {};
        const mainNorm = normalizeTree(rawRoots[MAIN_ROOT_ID], presetKnownForms, seen, seenZoneIds);
        // 预设的主根不可用 = 整个预设作废（与今日"树不可用 → 丢弃预设"一致）：
        // 预设的语义是"换一套工作区"，没有主工作区的预设无从谈起。
        const mainPruned = mainNorm ? pruneTree(mainNorm) : null;
        if (mainPruned === null) continue;
        roots[MAIN_ROOT_ID] = mainPruned;
        for (const [rootId, rawTree] of Object.entries(rawRoots)) {
            if (rootId === MAIN_ROOT_ID) continue;
            const owned = Object.values(forms).some((form) => form.childRootId === rootId);
            if (!owned) continue;
            const norm = normalizeTree(rawTree, presetKnownForms, seen, seenZoneIds);
            const pruned = norm ? pruneTree(norm) : null;
            if (pruned) roots[rootId] = pruned;
        }
        out[name] = {
            name,
            roots,
            forms,
            order: Array.isArray(value.order)
                ? value.order.filter((id): id is string => typeof id === "string")
                : [],
            floatOrder: Array.isArray(value.floatOrder)
                ? value.floatOrder.filter((id): id is string => typeof id === "string")
                : [],
            gutters: normalizeGutters(value.gutters),
            tabPosition: normalizeTabPosition((value as Record<string, unknown>).tabPosition),
            createdAtMs:
                typeof value.createdAtMs === "number" && Number.isFinite(value.createdAtMs)
                    ? value.createdAtMs
                    : Date.now(),
        };
    }
    return out;
}

/**
 * 迁移旧版本布局 —— `normalizeDockLayout` 的第一道工序。
 *
 * 布局的全部导入/恢复路径（`hydrateDock`、`setDockLayout`、`applyDockPreset`）
 * 都经过 `normalizeDockLayout`，因此版本判断只需在这一处生效。
 *
 * v1 → v2 是本入口的第一个真实用例：单棵 `tree` 变成根表（面板的到来让"容器"
 * 成为一等公民，主界面成为 `roots.main`）。搬移是机械的 —— `forms`、`order`、
 * `floatOrder`、浮窗几何一概不动。
 */
export function migrateDockLayout(raw: unknown): unknown {
    if (!raw || typeof raw !== "object") return raw;
    let current: object = raw;
    let version = (current as { schema?: unknown }).schema;
    if (typeof version !== "number") return raw;
    if (version > DOCK_LAYOUT_SCHEMA) {
        // 来自更新版本（用户降级了应用）：不认识就不猜，交给归一化重建。
        return null;
    }
    // 【链式迁移】每一步只认识"自己那一版"，因此必须逐级升：v1 → v2 → v3。
    // 旧实现把 `schema` 直接写成当前版本号，于是 v1 的布局会跳过 v2→v3 的清理。
    if (version === 1) {
        current = migrateV1ToV2(current) as object;
        version = 2;
    }
    if (version === 2) {
        current = migrateV2ToV3(current) as object;
    }
    return current;
}

function migrateV1ToV2(raw: object): unknown {
    const source = raw as Record<string, unknown>;
    // 预设的迁移交给 `normalizePresets`（它同时接受 v2 的 `roots` 与 v1 遗留的
    // `tree`，一次读取就地升级，下次落盘自动写成 v2 形状）。
    let roots: Record<string, unknown> = {};
    if (source.tree && typeof source.tree === "object") {
        roots = { ...roots, [MAIN_ROOT_ID]: source.tree };
    } else if (source.roots && typeof source.roots === "object") {
        // 已经带根表的输入（半迁移的手工数据）：原样保留，交给归一化修补。
        roots = source.roots as Record<string, unknown>;
    }
    return { ...source, schema: 2, roots, tree: undefined };
}

/**
 * v2 → v3：把"每个片段一个 MIDI 窗体"折叠成**一个**，并清掉写进布局的内容痕迹。
 *
 * 【为什么必须迁移，而不是让新代码忽略旧字段】
 *
 * `displayTitleOf` 的优先级是 `title > autoTitle > 注册表`。旧版本把**派生标题**
 * 写进了 `form.title`（用户改名位），现场那份配置里就是 `"函数 · 函数"`。只要
 * 这个字符串还在，任何"改派生逻辑"都不会让它从屏幕上消失 —— 用户看到的就是
 * 一个名字错了的窗口。
 *
 * 同理，`props.clipId/takeId` 是**上个工程的**片段身份：它跨工程、跨崩溃存活，
 * 双击新片段只会再追加一个窗体（现场已经积了 5 个）。
 *
 * 【为什么"用户自定义的 MIDI 标签名"也会被清掉】
 *
 * 旧版无法区分"派生标题"与"用户改名"——两者写进同一个字段。保留一个 `函数 · 函数`
 * 的代价远大于丢失一次自定义标签名，因此这里**一律清空**，并在迁移日志里写明。
 *
 * 【算法】
 * 1. 找出所有 `panelId === "midiEditor"` 的窗体，按 `layout.order` 排序；
 * 2. 保留者：`activeFormId` → 否则第一个 → 否则不迁移（没有 MIDI 窗体）；
 * 3. 清掉保留者的 `title / autoTitle / props`；
 * 4. 其余 MIDI 窗体从 `forms / order / floatOrder` 与**所有**根树里摘除；
 * 5. `schema = 3`。
 *
 * 【幂等】对已经是 v3 的布局再跑一次会原样返回（schema 已不等于 2）。
 */
function migrateV2ToV3(raw: object): unknown {
    const source = raw as Record<string, unknown>;
    const forms = (source.forms ?? {}) as Record<string, Record<string, unknown>>;
    const order = Array.isArray(source.order)
        ? source.order.filter((id): id is string => typeof id === "string")
        : [];
    const midiIds = Object.keys(forms)
        .filter((id) => forms[id]?.panelId === "midiEditor")
        .sort((a, b) => {
            const ia = order.indexOf(a);
            const ib = order.indexOf(b);
            return (
                (ia < 0 ? Number.MAX_SAFE_INTEGER : ia) - (ib < 0 ? Number.MAX_SAFE_INTEGER : ib)
            );
        });
    if (midiIds.length === 0) return { ...source, schema: 3 };

    const activeFormId =
        typeof source.activeFormId === "string" ? (source.activeFormId as string) : null;
    const keep =
        activeFormId && midiIds.includes(activeFormId) ? activeFormId : (midiIds[0] as string);

    const nextForms: Record<string, Record<string, unknown>> = { ...forms };
    const keeper = { ...(nextForms[keep] ?? {}) };
    delete keeper.title;
    delete keeper.autoTitle;
    delete keeper.props;
    nextForms[keep] = keeper;

    const dropped: string[] = [];
    for (const id of midiIds) {
        if (id === keep) continue;
        delete nextForms[id];
        dropped.push(id);
    }

    let roots = source.roots as Record<string, unknown> | undefined;
    if (roots && typeof roots === "object") {
        const nextRoots: Record<string, unknown> = {};
        for (const [rootId, tree] of Object.entries(roots)) {
            let next = tree as DockNode | undefined;
            for (const id of dropped) {
                if (!next) break;
                next = removeForm(next, id) ?? undefined;
            }
            if (next) nextRoots[rootId] = next;
        }
        roots = nextRoots;
    }

    if (dropped.length > 0) {
        // 【为什么要留一行】"我的 MIDI 标签名被改了"是用户能看见的数据变化，必须可归因。
        frontendLog(
            "info",
            `[dock] migrated layout v2→v3: collapsed ${dropped.length} midi editor form(s)`,
            { kept: keep, dropped },
        );
    }
    return {
        ...source,
        schema: 3,
        forms: nextForms,
        order: order.filter((id) => !dropped.includes(id)),
        floatOrder: Array.isArray(source.floatOrder)
            ? (source.floatOrder as unknown[]).filter(
                  (id): id is string => typeof id === "string" && !dropped.includes(id),
              )
            : [],
        ...(roots ? { roots } : {}),
    };
}

/**
 * 某棵布局根里的"主编辑区"标签组：优先含 `preferMain` 面板者，否则取第一个。
 *
 * 【为什么按根而不是全布局】面板出现后，每个面板的树都是一个小工作区，往面板
 * 里打开窗体（`DockPlacement.rootId`）也要有"它的主组"可依。缺省主根 —— 原
 * `findMainTabset` 的全部调用方（重新停靠、启动收回）语义不变。
 */
export function findMainTabset(
    layout: DockLayout,
    rootId: string = MAIN_ROOT_ID,
): DockTabsetNode | null {
    const tree = layout.roots[rootId];
    if (!tree) return null;
    const tabsets = collectTabsets(tree);
    for (const tabset of tabsets) {
        const isMain = tabset.tabs.some((formId) => {
            const form = layout.forms[formId];
            return form ? getPanel(form.panelId)?.preferMain === true : false;
        });
        if (isMain) return tabset;
    }
    return tabsets[0] ?? null;
}

/** 找出该面板当前可见的窗体 id（多实例时取第一个）。 */
export function findVisibleFormForPanel(layout: DockLayout, panelId: string): string | null {
    for (const formId of layout.order) {
        if (layout.forms[formId]?.panelId !== panelId) continue;
        if (isFormVisible(layout, formId)) return formId;
    }
    return null;
}

/**
 * 解析"同步时间轴视图"所需的两个窗体。
 *
 * 判据放宽成两种成立情形：
 * 1. **两者都活动可见**（上下堆叠 / 并排 / 一浮一嵌）—— 偏移按屏幕左缘之差算；
 * 2. **两者同处一个标签组**（插件默认视图）—— 同一时刻只有一个在屏幕上，但两个宿主
 *    占的是同一个槽位，偏移退化成"内容内边距之差"（见 `measureTabbedViewportOffsetPx`）。
 *
 * 【为什么必须包含第 2 种】此前判据只认"都可见"，而并列标签页下必然只有一个可见，
 * 于是返回 null ⇒ 偏移固定 0 ⇒ 用户在时间轴与参数编辑器之间切换时，同一屏幕位置
 * 对应的时间整整差一个轨道头宽度（140px vs 56px）。用户报障正是"切回去视线位置变了"。
 *
 * 【为什么仍要拒绝"同一个窗体"】调用方曾把"时间轴窗体 id"写成了参数编辑器自己的 id，
 * 两个参数是同一个窗体 ⇒ 判定必然为假且偏移恒为 0，整个像素对齐静默失效。
 *
 * @returns 两个窗体 id + 是否同处一个标签组；任一不可用时返回 null。
 */
export function resolveSyncOffsetForms(
    layout: DockLayout,
    timelinePanelId: string,
    paramPanelId: string,
    /** 本参数编辑器窗体的 id（多实例时由面板注入）；不属于该面板时忽略。 */
    paramFormId?: string,
): {
    timelineFormId: string;
    paramFormId: string;
    /** 兼容字段：等价于 relation === "tabbed"。 */
    sameTabset: boolean;
    relation: DockFormRelation;
} | null {
    const timelineFormId = findVisibleFormForPanel(layout, timelinePanelId);
    if (!timelineFormId) return null;

    const injected =
        paramFormId && layout.forms[paramFormId]?.panelId === paramPanelId ? paramFormId : null;
    const resolvedParamFormId = injected ?? findVisibleFormForPanel(layout, paramPanelId);
    if (!resolvedParamFormId) return null;
    // 同一个窗体（参数写反的典型后果）：偏移没有意义，且必然算错。
    if (resolvedParamFormId === timelineFormId) return null;

    // 【必须按各自 root 查】此前只查 MAIN_ROOT_ID；两个面板作为标签页身处面板子根时
    // 会被误判成"不同标签组"，进而走屏幕坐标测量并在停泊区拿到 null，同步静默失效。
    const timelineRoot = rootOfForm(layout, timelineFormId);
    const paramRoot = rootOfForm(layout, resolvedParamFormId);
    const timelineTabset =
        timelineRoot === null
            ? null
            : findTabsetOfForm(layout.roots[timelineRoot]!, timelineFormId);
    const paramTabset =
        paramRoot === null ? null : findTabsetOfForm(layout.roots[paramRoot]!, resolvedParamFormId);
    const sameTabset =
        timelineRoot !== null &&
        timelineRoot === paramRoot &&
        timelineTabset !== null &&
        paramTabset !== null &&
        timelineTabset.id === paramTabset.id;
    const relation = resolveFormRelation(layout, timelineFormId, resolvedParamFormId);

    if (!sameTabset) {
        // 不同标签组时必须两者都真的在屏幕上，否则测不到绝对坐标。
        if (!isFormActiveVisible(layout, timelineFormId)) return null;
        if (!isFormActiveVisible(layout, resolvedParamFormId)) return null;
    }

    return { timelineFormId, paramFormId: resolvedParamFormId, sameTabset, relation };
}

/** 找出该面板已关闭的窗体 id（用于重开时复用记录，保住标题与 props）。 */
export function findClosedFormForPanel(layout: DockLayout, panelId: string): string | null {
    for (const formId of layout.order) {
        if (layout.forms[formId]?.panelId !== panelId) continue;
        if (!isFormVisible(layout, formId)) return formId;
    }
    return null;
}

/**
 * 把一个窗体放到指定落点，返回**目标根的新树**。
 *
 * 【返回树而不是布局】调用方知道落点属于哪个根（`placement.rootId`），写回去
 * 是它的事；本函数只负责"在给定的现有结构上算出新结构"。
 *
 * 【空根的播种】目标根条目缺失 = 空面板：任何落点都等价于"播种它的第一个
 * 标签组"—— 用户把窗体拖进空面板、或命令式地把窗体开进空面板，走的都是这里。
 */
export function placeForm(layout: DockLayout, formId: string, placement: DockPlacement): DockNode {
    const rootId = placement.rootId ?? MAIN_ROOT_ID;
    const base = layout.roots[rootId];
    if (!base) return makeTabset(nextZoneIdInLayout(layout), formId);

    if (placement.side === "center" || placement.tabWith) {
        // 先尝试并入同伴组；没有同伴（或它就是 center）则并入该根的主编辑组。
        if (placement.tabWith) {
            const companion = findVisibleFormForPanel(layout, placement.tabWith);
            // 同伴必须在**同一棵根**里：跨根引用会把窗体放错工作区。
            const companionRoot = companion ? rootOfForm(layout, companion) : null;
            const target =
                companion && companionRoot === rootId ? findTabsetOfForm(base, companion) : null;
            if (target) return insertForm(base, formId, { kind: "tab", tabsetId: target.id });
        }
        const main = findMainTabset(layout, rootId);
        if (!main) return base;
        return insertForm(base, formId, { kind: "tab", tabsetId: main.id });
    }

    // 边缘落点：拆该根的整个工作区，让新组贯通全高/全宽（默认落点的正确语义）。
    const before = new Set(collectTabsets(base).map((tabset) => tabset.id));
    const next = splitRootWith(base, formId, placement.side);
    if (!placement.sizePx) return next;

    const created = collectTabsets(next).find(
        (tabset) => !before.has(tabset.id) && tabset.tabs.includes(formId),
    );
    if (!created) return next;
    return pinChildSize(next, created.id, placement.sizePx);
}

/**
 * 打开一个面板：复用已关闭的窗体记录，或新建窗体，然后按默认落点放置。
 *
 * 单例面板已可见时原样返回（调用方负责聚焦/切标签），避免重复打开产生第二个
 * 时间轴 —— 那会让用户彻底困惑。
 *
 * @param floatGeometry 本次打开的**指定浮窗几何**（由命令层按触发控件算出，见
 *   `resolveFloatNearRect`）。给了它就按它浮出，否则用面板声明的锚点。视口尺寸的
 *   读取因此留在命令层，reducer 保持纯函数。
 */
export function openPanelInLayout(
    layout: DockLayout,
    panelId: string,
    placement?: DockPlacement,
    floatGeometry?: DockFloatGeometry | null,
): DockLayout {
    return openPanelInLayoutWithForm(layout, panelId, placement, floatGeometry).layout;
}

/**
 * 与 `openPanelInLayout` 相同，但**同时返回这次落到的窗体 id**。
 *
 * 【为什么需要】多实例面板（MIDI 音符编辑器）每打开一个新片段就会新建一个窗体，
 * 而 reducer 必须把 `activeFormId` 指向**新开的那一个**。旧实现是先取
 * `findVisibleFormForPanel`（它返回**第一个**可见实例）再打开 —— 第二个实例打开后，
 * 活动标签仍停在第一个上，用户看到的界面不会切换。
 *
 * 【为什么保留 `openPanelInLayout`】它有一批只关心布局的调用方（测试、菜单）。
 * 两个名字、一份实现：新的走 WithForm，旧的一行转发。
 */
export function openPanelInLayoutWithForm(
    layout: DockLayout,
    panelId: string,
    placement?: DockPlacement,
    floatGeometry?: DockFloatGeometry | null,
): { layout: DockLayout; formId: string | null } {
    const definition = getPanel(panelId);
    if (!definition) return { layout, formId: null };

    const visible = findVisibleFormForPanel(layout, panelId);
    if (visible && definition.singleton !== false) return { layout, formId: visible };

    const existing = findClosedFormForPanel(layout, panelId);
    const formId = existing ?? `${panelId}:${nextFormSuffix(layout, panelId)}`;

    const forms = { ...layout.forms };
    const previous = forms[formId];
    const order = layout.order.includes(formId) ? layout.order : [...layout.order, formId];

    // 【打开时的形态】声明了 `openAsFloating` 的面板（如记事本）以浮窗出现在指定
    // 角上，而不是并入某个标签组 —— "随手记"面板应当浮在手边，不该挤进布局里占一格。
    // 已经有浮窗几何（上次的尺寸/位置）就复用，只有从未浮动过才用声明的默认值。
    if (definition.openAsFloating) {
        // 【指定几何优先】命令层按"从哪个控件打开"算出的几何最贴近用户意图（例如
        // 从撤销按钮打开操作记录 → 落在按钮下方）；其次复用上次的浮窗几何。
        const float =
            floatGeometry ?? previous?.float ?? resolveOpenFloat(definition.openAsFloating);
        forms[formId] = { ...(previous ?? { id: formId, panelId }), float, floating: true };
        return {
            layout: {
                ...layout,
                forms,
                order,
                floatOrder: [...layout.floatOrder.filter((id) => id !== formId), formId],
            },
            formId,
        };
    }

    forms[formId] = previous
        ? { ...previous, floating: false }
        : { id: formId, panelId, float: null, floating: false };
    const base: DockLayout = { ...layout, forms, order };
    const resolved = placement ?? definition.defaultPlacement ?? { side: "center" };
    const targetRootId = resolved.rootId ?? MAIN_ROOT_ID;
    const tree = placeForm(base, formId, resolved);
    const pruned = pruneTree(tree);
    return {
        layout: {
            ...base,
            roots: {
                ...base.roots,
                [targetRootId]:
                    pruned ??
                    base.roots[targetRootId] ??
                    makeTabset(nextZoneIdInLayout(base), formId),
            },
        },
        formId,
    };
}

/** 多实例窗体的后缀：`paramEditor:2`、`paramEditor:3`… */
function nextFormSuffix(layout: DockLayout, panelId: string): number {
    let max = 1;
    const pattern = new RegExp(`^${panelId}:(\\d+)$`);
    for (const formId of Object.keys(layout.forms)) {
        const matched = pattern.exec(formId);
        if (matched) max = Math.max(max, Number(matched[1]));
    }
    return max + 1;
}

/**
 * 关掉一个窗体（从所在的树上摘除 / 清掉浮动几何），保留窗体记录。
 *
 * 拒绝关掉最后一个可见窗体：空布局无法渲染，也不该是可持久化的状态。
 *
 * 【面板被关闭 = 整棵子树休眠】面板从所在树摘除后，它子树里的窗体不可达
 * （见 `collectReachableRootIds`），自然表现为"全部消失"；但根条目**保留**
 * —— 重开面板即恢复全部内容，与"关闭窗体保留标题与 props"同一承诺。
 */
export function closeFormInLayout(layout: DockLayout, formId: string): DockLayout {
    const form = layout.forms[formId];
    if (!form) return layout;

    const visibleCount = layout.order.filter((id) => isFormVisible(layout, id)).length;
    if (visibleCount <= 1 && isFormVisible(layout, formId)) return layout;

    const roots = { ...layout.roots };
    const sourceRootId = rootOfForm(layout, formId);
    if (sourceRootId) {
        const pruned = removeForm(roots[sourceRootId], formId);
        if (pruned === null) {
            // 主根不允许被清空（守卫在上面）；面板根被清空 = 空面板，删条目。
            if (sourceRootId !== MAIN_ROOT_ID) delete roots[sourceRootId];
        } else {
            roots[sourceRootId] = pruned;
        }
    }
    const forms = { ...layout.forms, [formId]: { ...form, floating: false } };
    return { ...layout, roots, forms, floatOrder: layout.floatOrder.filter((id) => id !== formId) };
}

/** 供外部构造落点用。 */
export type { DockInsertTarget };
