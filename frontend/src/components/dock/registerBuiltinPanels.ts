/*
 * 内置面板的注册。
 *
 * 【为什么内置面板也走注册表】如果停靠内核里硬编码"时间轴、参数编辑器、文件
 * 浏览器、记事本"，那么将来开放自定义面板 API 就必然要重写内核。让内置面板
 * 与第三方面板走完全相同的注册路径，抽象就不会被架空。
 *
 * 这里只登记**元信息**（标题、尺寸约束、默认落点）；面板组件本身由 `App.tsx`
 * 通过 `setPanelRenderer` 提供，因为它需要大量只有 App 才持有的 props。
 */

import { listPanels, registerPanel, type PanelDefinition } from "../../features/dock/panelRegistry";
import { appForm } from "../../services/hostDetect";
import { MAIN_FORM_PARAM_EDITOR, MAIN_FORM_TIMELINE } from "../../features/dock/dockSchema";
import { NOTEBOOK_PANEL_MIN_WIDTH } from "../layout/notebook/notebookSettings";
import { RULER_BASE_HEIGHT_PX } from "../layout/timeline/rulerHeight";
import { MIN_ROW_HEIGHT } from "../layout/timeline/constants";

/**
 * 时间轴面板的最小高度（px）。
 *
 * 见 `PANEL_TIMELINE` 注册处的长注释：标尺 + 一条最矮的轨道行。
 */
const TIMELINE_PANEL_MIN_HEIGHT_PX = RULER_BASE_HEIGHT_PX + MIN_ROW_HEIGHT;

/** 面板 id 常量（同时是持久化 JSON 里的键，一旦发布不可更改）。 */
export const PANEL_TIMELINE = MAIN_FORM_TIMELINE;
export const PANEL_PARAM_EDITOR = MAIN_FORM_PARAM_EDITOR;
export const PANEL_MIDI_EDITOR = "midiEditor";
export const PANEL_FILE_BROWSER = "fileBrowser";
export const PANEL_NOTEBOOK = "notebook";
export const PANEL_UNDO_HISTORY = "undoHistory";
export const PANEL_APPEARANCE = "appearance";
export const PANEL_HOST_LINK = "hostLink";

/**
 * 记事本默认浮窗尺寸。
 *
 * 撤销历史的默认落点由它推导（落在记事本左侧），因此抽成常量：改尺寸不会让两个
 * 默认浮窗失配重叠。
 */
const NOTEBOOK_FLOAT_WIDTH = 460;
const NOTEBOOK_FLOAT_HEIGHT = 420;

/** 默认浮窗距视口边缘的边距（与 `openAsFloating.marginPx` 的默认值一致）。 */
const DEFAULT_FLOAT_MARGIN_PX = 24;

/**
 * 注册全部内置面板。
 *
 * 【为什么没有"只注册一次"的私有标志】此前有一个模块级 `registered` 布尔量做早退，
 * 而 `resetPanelRegistryForTests()` 只清注册表、清不掉那个布尔量 —— 于是"先 reset
 * 再注册"的测试会静默地什么都没注册（表现为断言拿到空列表）。那是个陷阱。
 *
 * 现在靠 `registerPanel` 自身的幂等（同 id 覆盖）实现重放：生产路径上本函数在
 * `App.tsx` / `detachedMain.tsx` 的模块作用域各调用一次，重放代价为零。
 */
export function registerBuiltinPanels(): void {
    registerPanel({
        id: PANEL_TIMELINE,
        titleKey: "panel_timeline",
        /*
         * 最小高度 = **时间标尺 + 一条最矮的轨道行**。
         *
         * 【为什么不是沿用来的 200】200 是个魔法值（重构前的偶然产物），而它带来一个
         * 真实的可用性问题：默认布局是"上时间轴 / 下参数编辑器"，而 `DockNodeView`
         * 对子树取**所有面板最小值的最大值** —— 于是时间轴那一侧永远至少 200px，
         * 用户想把时间轴压小、把高度让给参数编辑器时会被硬顶住。
         *
         * 时间轴真正不能小于的是"标尺还看得见、至少一行轨道还在"：
         * `RULER_BASE_HEIGHT_PX`(48) + `MIN_ROW_HEIGHT`(80) = 128。
         * 行高由用户另调（80–192），但**纵向是可以滚动的**，所以按最矮行算就够 ——
         * 拉得比一行还矮才是真的不可用。
         */
        preferMain: true,
        singleton: true,
        defaultWidth: 1000,
        defaultHeight: 420,
        minHeight: TIMELINE_PANEL_MIN_HEIGHT_PX,
        minWidth: 320,
        order: 10,
    });

    registerPanel({
        id: PANEL_PARAM_EDITOR,
        titleKey: "panel_editor",
        preferMain: true,
        // 参数编辑器天然支持多实例：同时看不同片段的音高/音量曲线是常见需求。
        singleton: false,
        // 高级 opt-in：参数编辑器基本自包含，允许拆到原生独立窗口；默认仍是进程内浮窗。
        detachable: true,
        defaultWidth: 1000,
        defaultHeight: 320,
        minHeight: 150,
        minWidth: 320,
        order: 20,
    });

    registerPanel({
        id: PANEL_MIDI_EDITOR,
        titleKey: "panel_midi_editor",
        /*
         * 【单例】MIDI 编辑器是一个**窗口**，不是每个片段一个容器。
         *
         * 旧实现声明 `singleton: false` 并给每个 `(clipId, takeId)` 建一个窗体，
         * 结果是"双击不同 MIDI 越开越多"——现场布局里已经积了 5 个。内容绑定改由
         * `session.midiEditorBinding` 承担（见 features/midiEditor/openMidiEditor），
         * 窗口只负责"在哪、多大"。
         */
        singleton: true,
        detachable: true,
        defaultWidth: 1000,
        defaultHeight: 420,
        minHeight: 220,
        minWidth: 400,
        order: 25,
        /*
         * 【为什么必须声明 tabWith】没有它时 `openPanelInLayout` 取
         * `{ side: "center" }`，`placeForm` 于是并入**主标签组**（独立 App 里
         * 就是时间轴那一组）—— 用户双击 MIDI 片段后，编辑器出现在"时间轴"旁边。
         * MIDI 编辑与参数编辑是同一类工作，应该在同一位置切换标签。
         */
        defaultPlacement: { side: "center", tabWith: PANEL_PARAM_EDITOR },
    });

    registerPanel({
        id: PANEL_FILE_BROWSER,
        // `fb_title` 是文件浏览器自己的标题键（`panel_io` 是工具栏分组名"I/O"，
        // 用它会让标签条显示成"输入输出"，与面板实际内容不符）。
        titleKey: "fb_title",
        singleton: true,
        defaultWidth: 320,
        defaultHeight: 480,
        minWidth: 220,
        // 默认贴工作区右边缘、固定 360px：与重构前"右侧栏"的视觉位置一致，
        // 但宽度由用户拖定，且不再与记事本并排挤占空间。
        defaultPlacement: { side: "right", sizePx: 360 },
        // 纯 DOM + Redux 面板：重挂载代价低，允许拆到独立窗口（见 detachable 说明）。
        detachable: true,
        order: 30,
    });

    registerPanel({
        id: PANEL_NOTEBOOK,
        titleKey: "common_notebook",
        singleton: true,
        defaultWidth: 420,
        defaultHeight: 480,
        minWidth: NOTEBOOK_PANEL_MIN_WIDTH,
        // 记事本是"随手记"性质的辅助面板：**默认保持关闭**（启动时不该自己冒出来），
        // 用户打开它时希望它浮在手边、而不是挤进布局占一格 —— 因此落在右下角。
        // 声明了 `openAsFloating` 之后 `defaultPlacement` 不会再被用到，故不再声明。
        openAsFloating: {
            width: NOTEBOOK_FLOAT_WIDTH,
            height: NOTEBOOK_FLOAT_HEIGHT,
            anchor: "bottom-right",
        },
        detachable: true,
        order: 40,
    });

    registerPanel({
        id: PANEL_UNDO_HISTORY,
        // 复用既有键：撤销历史面板的标题早就有 i18n 词条，另起一个 `undo_history`
        // 会得到一个查不到的键（表现为菜单里显示 "undefined"）。
        titleKey: "undo_history_title",
        singleton: true,
        defaultWidth: 420,
        defaultHeight: 420,
        minWidth: 260,
        // 与记事本同样的处理：辅助面板，**默认保持关闭**，打开时浮在手边而不是挤进
        // 布局占一格（此前它与文件浏览器并排停靠在右侧栏）。
        // 落点与记事本错开：贴它的**左侧**、底边对齐、间隔一个默认边距 —— 两个默认
        // 浮出的面板同时打开时不会叠在一起。偏移量由记事本的宽度推导（自身已距边缘
        // 一个边距，因此只需再让出"记事本宽 + 一个边距"），改尺寸不会失配。
        openAsFloating: {
            width: 420,
            height: 420,
            anchor: "bottom-right",
            offsetX: -(NOTEBOOK_FLOAT_WIDTH + DEFAULT_FLOAT_MARGIN_PX),
        },
        detachable: true,
        order: 50,
    });

    registerPanel({
        id: PANEL_APPEARANCE,
        // 复用既有键 `appearance_title`（旧独立窗口的标题，无省略号）。**不能**
        // 用菜单词条 `menu_appearance_settings`：命令尾的省略号是"点开还有下文"
        // 的约定，放进窗口标题就成了「外观设置...」这种残缺句（实测泄漏过）。
        // 另起新键也没必要 —— 键已存在且五语言齐全（`notebook` 就栽在另起键上）。
        titleKey: "appearance_title",
        singleton: true,
        defaultWidth: 560,
        defaultHeight: 640,
        minWidth: 460,
        minHeight: 420,
        /*
         * 560×640，居中浮出，而不是落在某个角。
         *
         * 【为什么是 560 宽】它是颜色行（色块 + 标签 + 92px hex 输入）与字体行
         * （150px 名列 + 预览片段）都不换行的最小舒适宽度。曾经给到 900 ——
         * 单列表单的每一行都被拉成"跑道"，标签与值之间隔着半屏空白。
         *
         * 右下角锚点是给"随手记"性质的辅助面板用的（记事本、撤销历史）—— 它们
         * 出现在手边即可。外观设置不是那种面板：用户打开它是要**专心改一轮**，
         * 接下来一段时间它都是主焦点，正中最合适，也不会盖住时间轴的轨道头。
         */
        openAsFloating: { width: 560, height: 640, anchor: "center" },
        /*
         * 不进「视图 → 窗口」：那个菜单列的是日常切换的工作面板，低频设置入口
         * 混进去只会稀释常用项。入口留在「视图 → 外观设置」（`openPanel`）。
         */
        excludeFromWindowMenu: true,
        /*
         * 不可停靠：拖得动，但停不进去。把设置界面编入工作布局占一格既没有意义
         * （改完就走），也会污染用户精心排好的布局。
         */
        dockable: false,
        // 已经不需要"拆到独立窗口"：它本来就是主窗口里的浮窗，而独立窗口是另一个
        // JS 上下文、必须重新挂载面板 —— 对一个设置界面没有收益。
        detachable: false,
        // 排在最后：它是低频入口，顺序上也不该插进工作面板之间。
        order: 90,
    });

    registerPanel({
        id: PANEL_HOST_LINK,
        titleKey: "host_link_panel_title",
        singleton: true,
        defaultWidth: 460,
        defaultHeight: 320,
        minWidth: 380,
        /*
         * 与「外观设置」同属"低频、打开、办完一轮、离开"的表面，因此同样居中浮出。
         *
         * 【为什么默认关闭】连接宿主工作区是可选的高级工作流：独立 App 的多数用户
         * 从不连宿主。它此前是一整条常驻横条，一直占着工作区高度 —— 面板化之后
         * 需要时才从「视图 → 宿主链接」打开。
         */
        openAsFloating: { width: 460, height: 320, anchor: "center" },
        /*
         * 不进「视图 → 窗口」：那个菜单列的是日常切换的工作面板，低频会话入口
         * 混进去只会稀释常用项。入口留在「视图 → 宿主链接」。
         */
        excludeFromWindowMenu: true,
        // 不可停靠：把会话面板编入工作布局既没有意义（办完就走），也会污染用户的排布。
        dockable: false,
        // 已经是主窗口里的浮窗，再拆独立窗口对一个会话面板没有收益。
        detachable: false,
        // 排在「外观设置」之后：同为低频入口。
        order: 95,
    });

    applyMobilePanelShape();
}

/**
 * 移动形态下把所有面板的落点与形态收成"单一标签组"。
 *
 * 【为什么要改写面板定义而不是改布局】面板的 `defaultPlacement` / `detachable` /
 * `openAsFloating` 是**用户每次打开它**时用的规则，不是一次性的出厂布局。只改布局
 * 的话，用户在移动端点"文件浏览器"仍然会按 `side: "right"` 拆出一个 360px 的侧栏 ——
 * 390px 屏上那就是整屏，而时间轴被挤到 0。
 *
 * 三条改写：
 * - `defaultPlacement` → `center`：一律并进当前标签组，不拆分隔条；
 * - `detachable: false`：移动端没有第二块屏幕，拆独立窗口没有落点；
 * - `openAsFloating` 去掉：浮窗在移动端由 `DockFloatingLayer` 渲染成全屏 sheet，
 *   但"默认浮出"这个行为本身是桌面语义（用户还要拖它、缩放它），移动端改为并进
 *   标签组，由用户自己切。
 *
 * 【为什么用"重新注册"而不是给 registerPanel 加参数】注册表本来就是"同 id 覆盖"的
 * 幂等语义（见上面的注释），重放一次即可；给注册函数加一个"形态"参数会把形态判断
 * 塞进注册表 —— 那是数据层，不该知道窗口有多大。
 */
function applyMobilePanelShape(): void {
    if (appForm() !== "mobile") return;
    // 先取快照：registerPanel 会改动同一个注册表，边遍历边写会漏掉后半部分。
    const panels: PanelDefinition[] = listPanels();
    for (const panel of panels) {
        registerPanel({
            ...panel,
            defaultPlacement: { side: "center" },
            detachable: false,
            openAsFloating: undefined,
        });
    }
}
