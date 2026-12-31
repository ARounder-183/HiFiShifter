import { useEffect, useRef } from "react";
import { useAppSelector } from "../../app/hooks";
import { firstBinding, selectMergedKeybindings } from "./keybindingsSlice";
import { ACTION_META } from "./defaultKeybindings";
import type { ActionId } from "./types";
import {
    classifyUnboundHostKey,
    hostKeyRelayEnv,
    relayHostKey,
    type HostKeyStroke,
} from "../../services/hostKeyRelay";
import type { RootState } from "../../app/store";
import {
    resolveActionByFocus,
    ACTION_TO_EDIT_OP,
    type KeybindingFocusDomain,
} from "./focusRouting";
import { getActiveSurface, resolveSurfaceFromTarget } from "../uiFocus/focusSurface";
import { resolveToolScope } from "../session/toolMode";
import { consumeHoldRepeatKeyDown } from "./holdRepeat";
import { isShortcutSuppressed } from "../../ui/shortcutScope";
import { exitMenuKeyboardMode, isMenuKeyboardMode } from "../../ui/menuKeyboardMode";
import { midiEditorOwnsEscape } from "../../components/layout/midiEditor/midiEditorActiveRoot";
import { isNativeRangeTarget, isTextEntryTarget } from "../../utils/keyboardTargets";
import {
    matchesKeybinding,
    matchesAnyKeybinding,
    matchesKeybindingAllowingFineModifier,
    matchKeybindingAllowingFineModifier,
    normalizeEventKey,
} from "./keybindingMatch";
const REPEATABLE_ACTIONS = new Set<ActionId>([
    "playback.seekLeft",
    "playback.seekRight",
    "timeline.zoomIn",
    "timeline.zoomOut",
    "track.selectUp",
    "track.selectDown",
]);
const VIBRATO_DRAG_KEYBOARD_ACTIONS: ActionId[] = [
    "pianoRoll.vibratoDragAmplitudeIncrease",
    "pianoRoll.vibratoDragAmplitudeDecrease",
    "pianoRoll.vibratoDragFrequencyIncrease",
    "pianoRoll.vibratoDragFrequencyDecrease",
    // 预设切换同样只在拖拽期间有意义：全局派发器放行，交由参数编辑器本地监听。
    "pianoRoll.vibratoPresetPrev",
    "pianoRoll.vibratoPresetNext",
];
/**
 * 判断当前焦点是否在文本录入控件上（输入框 / 多行文本 / 下拉 / 内容可编辑）。
 *
 * 【为什么不再把所有 input 都算可编辑】原生 range 滑块不消费 Space / Enter，
 * 只拥有方向键；此前聚焦平滑度滑块后按空格无法播放，正是这条过宽的判据所致。
 * 语义统一放在 utils/keyboardTargets.ts，与菜单的 Enter/Space 守卫同源。
 */
function isEditableTarget(target: EventTarget | null): boolean {
    return isTextEntryTarget(target);
}

/**
 * 弹出式复合表面：只有**打开**时才拥有方向键。
 *
 * 【为什么必须排除 `data-state="closed"`】Radix 的菜单内容关闭后**仍留在 DOM 里**
 * （实测：关掉「选项」菜单后仍能查到 1 个 `role="menu"`，且焦点还停在它内部）。
 * 若把"存在"当作"打开"，方向键的全局绑定会被永久屏蔽 —— 时间轴的 ←/→ seek
 * 直接失效。本仓库手写的菜单不写 `data-state` 且只在打开期间挂载，因此
 * "存在即打开"仍然成立。
 */
const POPUP_SURFACE_SELECTOR = [
    '[role="menu"]:not([data-state="closed"])',
    '[role="menubar"]:not([data-state="closed"])',
    '[role="listbox"]:not([data-state="closed"])',
].join(",");

/** 常驻的复合表面：挂在 DOM 里就说明它在用，存在即拥有方向键。 */
const PERSISTENT_WIDGET_SELECTOR = [
    '[role="tablist"]',
    '[role="radiogroup"]',
    '[role="slider"]',
    '[role="spinbutton"]',
    '[role="grid"]',
    '[role="tree"]',
    '[role="treegrid"]',
].join(",");

/**
 * 拥有方向键的容器。两类合起来用：焦点落在其中时由控件自己处理按键。
 *
 * 覆盖的角色是标准里明确拥有方向键的那些。本仓库自己的停靠标签条与手写菜单
 * 都在其中；Radix 的 Select / Slider / Menu 也各自渲染这些角色，因此一并受益。
 */
const ARROW_OWNING_SELECTOR = `${POPUP_SURFACE_SELECTOR},${PERSISTENT_WIDGET_SELECTOR}`;

/**
 * 无障碍语义投影层（`data-hs-a11y`）。
 *
 * 【它不是控件】语义层只是画布的屏幕阅读器 / UIA 投影：没有自己的键盘模型。
 * 焦点落在语义树 / 语义列表里时，方向键、Space、Enter 都必须照常走全局快捷键
 * （定位播放头、选择轨道、MIDI 微移、播放 / 暂停、停止）—— 所以 `ownsArrowKeys`
 * 与 `hasOpenPopupSurface` 都要把它排除在外。`role="tree"` / `role="listbox"`
 * 只描述结构，不表示它接管这些键。
 */
const A11Y_PROJECTION_SELECTOR = "[data-hs-a11y]";

/** 会被复合控件接管的按键（方向键 + 标准里同组的首尾/翻页键）。 */
const COMPOSITE_WIDGET_KEYS = new Set([
    "arrowup",
    "arrowdown",
    "arrowleft",
    "arrowright",
    "home",
    "end",
    "pageup",
    "pagedown",
]);

function ownsArrowKeys(target: EventTarget | null): boolean {
    const el = target as HTMLElement | null;
    if (!el?.closest) return false;
    // 语义投影层不是复合控件：它不拥有方向键。
    if (el.closest(A11Y_PROJECTION_SELECTOR)) return false;
    // 原生 range 滑块的方向键归它自己（空格不归它，由全局播放绑定接管）。
    if (isNativeRangeTarget(el)) return true;
    return el.closest(ARROW_OWNING_SELECTOR) !== null;
}

/**
 * 「本表面自己实现输入式快速跳转」的标记属性。
 *
 * 【为什么需要】全局绑定里有**无修饰的单键**（`d` 切参数拖拽方向、`s` 分割片段、
 * `k` 节拍器、`enter` 停止播放、`space` 播放/暂停…共 15 个）。全局分发器挂在
 * window 的**捕获**阶段，匹配成功后会 `stopPropagation()` —— 于是焦点在文件列表里
 * 打字母时，按键被全局绑定先吃掉，列表根本收不到，"输入字母快速跳转"永远进不来；
 * 按 Enter 也不会打开文件夹，而是停了播放。
 *
 * 这与 `ownsArrowKeys` 是同一个思路（**谁实现谁拥有**），只是覆盖的键不同：
 * 方向键属于复合控件，而**可打印字符与激活键**属于实现了输入式跳转的列表。
 * 用显式标记属性而不是 `role="listbox"`：Radix 的 Select 弹层也是 listbox，
 * 把"拥有可打印字符"扩大过去会连带改动那些表面，超出本次要修的范围。
 */
const TYPEAHEAD_OWNER_SELECTOR = "[data-hs-typeahead]";

/** 该元素是否位于一个"自己实现输入式跳转"的表面内。 */
function ownsTypeAhead(target: EventTarget | null): boolean {
    const el = target as HTMLElement | null;
    if (!el?.closest) return false;
    return el.closest(TYPEAHEAD_OWNER_SELECTOR) !== null;
}

/** 焦点是否在 type-ahead 列表/行本身（而不是面板工具条按钮等外围控件）。 */
function isTypeAheadListTarget(target: EventTarget | null): boolean {
    const el = target as HTMLElement | null;
    return !!el?.closest?.('[role="listbox"], [role="option"]');
}

/**
 * 「输入式快速跳转」表面自己拥有的**非打印**按键。
 *
 * 【与 `FileBrowserPanel` 的键盘模型一一对应】面板实现了哪些键，这里就要列哪些：
 * 分发器在捕获阶段命中后会 `stopPropagation()`，没列进来的键面板**永远收不到**
 * （`Enter` 被 `playback.stop` 截走、`Backspace` 被 `edit.initialize` 截走、
 * `Delete` 被 `clip.delete` 截走，都是这一条造成的）。新增面板快捷键时**两处一起改**；
 * `useKeybindings.compositeKeys.test.tsx` 钉住了每一条。
 *
 * 只列"面板自己实现了语义"的键。没列到的（Ctrl+S 保存、Ctrl+Z 撤销…）继续走全局 ——
 * 面板没有对应动作，让它们失效反而是新问题。
 *
 * 可打印字符不在此表：由 `e.key.length === 1` 统一覆盖。空格 / Enter 仅在
 * 列表/行获得焦点时才归面板（见 `isOwnedByTypeAhead`）。
 */
const TYPEAHEAD_OWNED_KEYS = new Set([
    "enter", // 打开 / 进入目录
    "backspace", // 上级目录
    "delete", // 删除所选
    "escape", // 取消选择
]);

/**
 * 该按键是否归"输入式快速跳转"表面所有。
 *
 * 未修饰时：可打印字符（打字跳转）+ 上表；Space / Enter 只有焦点在
 * `role="listbox"` / `role="option"` 上时才归面板（工具条按钮不算）。
 * 带修饰时：**只让出面板实现了的那三个组合**（全选 / 复制路径 / 新建文件夹），
 * 其余组合（Ctrl+S、Ctrl+Z、Ctrl+Shift+S、Shift+T、Shift+V…）照常走全局。
 */
function isOwnedByTypeAhead(e: KeyboardEvent, key: string): boolean {
    // macOS Finder 的「移到废纸篓」是 ⌘+⌫：文件列表自己实现删除，必须在全局
    // 分发器之前认领。若按下面的通用规则把 meta 一律让给全局，track.delete
    // （ctrl 字段在 macOS 映射到 meta）会把它截走并误删轨道。
    if (e.metaKey && !e.ctrlKey && !e.altKey && key === "backspace") return true;
    if (e.altKey || e.metaKey) return false;
    // 只有**真正未修饰**的按键才是"打字跳转"。Shift+字母会产出可打印字符
    // （Shift+T → "T"），但它属于"带修饰"的一类：全局绑定里的 Shift+T/Shift+V
    // 不能被面板截走。若面板没有对应绑定，事件仍会照常流到面板（这里只决定
    // 全局分发器是否提前让路），因此大小写不敏感的 type-ahead 不受影响。
    if (!e.ctrlKey && !e.shiftKey && !e.altKey) {
        // Space / Enter 只有在列表/行本身获得焦点时才归文件浏览器（试听/打开）；
        // 焦点在工具条按钮等外围控件上时，它们必须回落到全局播放/暂停，
        // 否则浏览器会把空格当成按钮激活。
        if ((key === "space" || key === "enter") && !isTypeAheadListTarget(e.target)) {
            return false;
        }
        return e.key.length === 1 || TYPEAHEAD_OWNED_KEYS.has(key);
    }
    const letter = e.key.toLowerCase();
    if (letter === "a" || letter === "c") return !e.shiftKey;
    return letter === "n" && e.shiftKey;
}

/**
 * 弹出式复合表面（菜单 / 下拉列表）当前是否**打开**。
 *
 * 【为什么不能只看焦点】右键菜单打开时**焦点并不在菜单里** —— 它还在被右键
 * 的那个元素上（浏览器原生右键菜单也是这个行为）。只检查焦点归属会漏掉这一整
 * 类：菜单开着，方向键却去 seek 了，菜单里一项都动不了（实测确认过）。
 */
function hasOpenPopupSurface(): boolean {
    /*
     * 【为什么排除 type-ahead 列表】文件浏览器是常驻面板：列表容器声明了
     *  `role="listbox"`，但它是**持久控件**而不是打开着的弹出层。只按 selector
     * 判断存在性会让这个列表永久占用 Enter / Space —— 默认的播放/停止快捷键整条
     * 失效，点过按钮后空格还会退化成浏览器原生按钮激活。文件列表自己的键盘归属
     * 由 `ownsTypeAhead` 处理，这里必须放行。
     */
    return Array.from(document.querySelectorAll(POPUP_SURFACE_SELECTOR)).some(
        (surface) =>
            // 无障碍语义层不是弹出表面：它常驻挂载，不能因此全局禁用 Enter / Space / Escape。
            surface.closest(A11Y_PROJECTION_SELECTOR) === null &&
            !(
                surface.getAttribute("role") === "listbox" &&
                surface.closest(TYPEAHEAD_OWNER_SELECTOR) !== null
            ),
    );
}

/**
 * 计算当前焦点域：即「活动编辑表面」（focusSurface 单一事实源，由最后
 * 一次 pointerdown / focusin 落点驱动）。不读 document.activeElement ——
 * 时间轴/轨道列刻意 preventDefault 自管焦点，DOM 焦点会滞留在上一个
 * 可聚焦元素上，曾导致复制/剪切/粘贴被路由到错误的编辑器。
 */
function computeFocusDomain(): KeybindingFocusDomain {
    const surface = getActiveSurface();
    /*
     * `fileBrowser` 登记在活动表面里，只为回答"用户此刻在哪个表面工作"（见下面
     * 输入式跳转的归属判断）。它没有编辑动作，因此对**编辑 op 的焦点域路由**而言
     * 等同"无域" —— 否则这里会把一个路由不认识的域交给 `resolveActionByFocus`。
     */
    return surface === "fileBrowser" ? null : surface;
}

/**
 * 命中一条绑定时交给应用层。
 *
 * 【为什么把 `stroke` 一起交出去】有些动作在插件形态下**插件自己用不上**（典型的
 * 是 `playback.toggle`：没有 ARA 播放请求就无从执行），而用户的本意往往是让**宿主**
 * 去做。要"让"就必须知道用户到底按了哪个键，而这一层正是唯一知道的人。
 *
 * 判定不在这一层做：它是"按键 → 动作"的纯派发器，不该知道能力矩阵。谁决定、怎么让，
 * 见 `services/hostKeyRelay.ts`。
 */
export type KeybindingActionHandler = (actionId: ActionId, stroke: HostKeyStroke) => void;

/**
 * 全局快捷键监听 Hook（window 上唯一的 keydown 监听器）
 *
 * 从 Redux store 读取合并后的快捷键映射，统一监听 keydown 事件，
 * 匹配到操作后回调 handler。
 *
 * 冲突解决（焦点路由）：同键值的多个绑定按「激活作用域 > 全局 >
 * 其它作用域 > 硬排除」排序取首位（见 focusRouting.ts），因此例如
 * 「添加轨道（Ctrl+T）」与「音高设置到（Ctrl+T）」可以在不同焦点域
 * 下共存。
 *
 * 复制/剪切/粘贴等编辑操作（clip.* 与 pianoRoll.* 共绑 Ctrl+C/X/V）是
 * 「同键异义」：归一为同一编辑 op 后由 handler 按活动编辑表面定向派发
 * （见 focusRouting.resolveEditOpRoute），冲突在结构上消解。
 */
export function useKeybindings(handler: KeybindingActionHandler): void {
    const keybindings = useAppSelector(selectMergedKeybindings);
    const toolMode = useAppSelector((state: RootState) => state.session.toolMode);
    const selectToolMode = useAppSelector((state: RootState) => state.session.selectToolMode);
    // 快捷键路由只认派生 scope：block 是“选择族 + 块子模式”，不是 ToolMode。
    const toolScope = resolveToolScope(toolMode, selectToolMode);
    const keybindingsRef = useRef(keybindings);
    const handlerRef = useRef(handler);
    const toolScopeRef = useRef(toolScope);

    useEffect(() => {
        keybindingsRef.current = keybindings;
    }, [keybindings]);

    useEffect(() => {
        handlerRef.current = handler;
    }, [handler]);

    useEffect(() => {
        toolScopeRef.current = toolScope;
    }, [toolScope]);

    useEffect(() => {
        function onKeyDown(e: KeyboardEvent) {
            // 长按重复（添加轨道/克隆轨道/粘贴等，见 holdRepeat.ts）：同键自动
            // 重复被吞掉（节奏由计时器控制），其它按键终止长按。放在最前，
            // 与粘贴的长按终止语义一致（新按键 = 意图变化）。
            if (consumeHoldRepeatKeyDown(e)) return;

            if (isEditableTarget(document.activeElement) || isEditableTarget(e.target)) return;

            /*
             * 任一模态表面打开时阻塞所有全局快捷键。
             *
             * 走统一的引用计数作用域（`src/ui/shortcutScope.ts`），
             * 而不是此前三个各自为政的 body 属性：那时 42 个对话框里只有 3 个
             * 接入了抑制，其余 39 个按空格会触发播放、按字母会触发时间轴动作。
             * `AppDialog` 现在自动接入，新对话框默认正确。
             */
            if (isShortcutSuppressed()) return;

            const key = normalizeEventKey(e);
            // ── 菜单键盘模式 ─────────────────────────────────────────────
            // 普通模式里裸 Space/Enter 永远归传输/编辑。自动恢复焦点若碰巧落在
            // 菜单触发器上，也不能把下一发射击变成「打开文件菜单」——只有用户
            // 明确进入菜单模式（Windows 标准 Alt 点按；见 menuKeyboardMode.ts）
            // 才允许菜单接管这些键和方向键。
            if (isMenuKeyboardMode()) {
                if (key === "escape" && !hasOpenPopupSurface()) {
                    e.preventDefault();
                    e.stopPropagation();
                    exitMenuKeyboardMode();
                    return;
                }
                if (
                    key === "arrowup" ||
                    key === "arrowdown" ||
                    key === "arrowleft" ||
                    key === "arrowright" ||
                    key === "home" ||
                    key === "end" ||
                    key === "enter" ||
                    key === "space" ||
                    key === "tab"
                ) {
                    return;
                }
                if (key === "alt") return;
                // 其它键说明用户已经离开菜单意图：退出模式后照常派发全局动作。
                exitMenuKeyboardMode({ restoreFocus: false });
            }
            // 让路判定需要的全部按键事实，在这一层就地收齐。
            //
            // 【为什么带 `code` 而不是归一化后的 `key`】`code` 是**与键盘布局无关的
            // 物理键名**（AZERTY 上按同一个物理键，`code` 仍是 `KeyQ`），而投递到宿主
            // 必须按物理键来 —— 一个被布局改写的键恰好违背"让路"的全部意义。
            const stroke: HostKeyStroke = {
                code: e.code,
                ctrl: e.ctrlKey,
                shift: e.shiftKey,
                alt: e.altKey,
                meta: e.metaKey,
            };

            /*
             * 复合控件（标签条 / 菜单 / 下拉 / 滑杆…）自己处理方向键，全局绑定让路。
             * 必须在下面的 `resolveActionByFocus` 之前返回 —— 那条路径会
             * `stopPropagation()`，让控件再也收不到这个按键。
             */
            if (COMPOSITE_WIDGET_KEYS.has(key)) {
                const owned =
                    ownsArrowKeys(e.target) ||
                    ownsArrowKeys(document.activeElement) ||
                    // 右键菜单打开时焦点仍在触发元素上，只能靠"表面是否打开"判断。
                    hasOpenPopupSurface();
                if (owned) return;
            }

            /*
             * 弹出表面打开时，**激活键**（Enter / Space）也归那一层。
             *
             * 【为什么单列一条，不并进 `COMPOSITE_WIDGET_KEYS`】那一组键对**所有**
             * 复合控件让路（标签条 / 单选组 / 滑杆…），语义是"控件自己处理方向键"；
             * 而 Enter/Space 对常驻控件是浏览器原生的按钮激活，全局绑定不该替它让路。
             * 只有**弹出表面**才需要独占激活键 —— 它是模态的：用户此刻只能在它里面选。
             *
             * 【少了这条会怎样】裸 Enter 全局绑的是 `playback.stop`。菜单开着按回车，
             * 全局绑定先命中并 `preventDefault`，`AppContextMenu` 的激活处理器见到
             * `defaultPrevented` 就让路 —— 表现是**菜单项纹丝不动，播放却停了**。
             * 键盘用户因此根本无法用回车选中任何菜单项（含子菜单的触发项）。
             * 手写菜单（`ClipContextMenu` 等）同理：它们的项靠原生按钮激活，而原生
             * 激活正是 keydown 的默认行为，会被同一个 `preventDefault` 一并挡掉。
             *
             * 【为什么不会误伤】`POPUP_SURFACE_SELECTOR` 只认 `role="menu"` /
             * `menubar` / `listbox`：Radix 的 Select 与 DropdownMenu 自己处理 Enter；
             * 文件列表用的是 `data-hs-typeahead`（不在其中）；快速搜索有自己的
             * keydown 分支 —— 三者都不受影响。
             *
             * 【Esc 也在这一条里】它是弹出表面的**关闭键**。裸 Esc 绑着
             * `midiEditor.deselect`（以及 `quickSearch.close`），而分发器在捕获阶段
             * 命中后会 `preventDefault()` + `stopPropagation()`：菜单/下拉的
             * dismiss 监听挂在 `document` 冒泡层，**永远收不到那一次按键** ——
             * 用户看到的是"Esc 关不掉菜单，却把选区清空了"。弹出表面打开时
             * 它才是唯一在场的模态表面，关闭键必须归它。
             */
            if (hasOpenPopupSurface() && (key === "enter" || key === "space" || key === "escape")) {
                return;
            }

            /*
             * 输入式快速跳转：标记了 `data-hs-typeahead` 的列表拥有**它自己实现了的**
             * 那些键（见 `TYPEAHEAD_OWNER_SELECTOR` / `isOwnedByTypeAhead`）。
             *
             * 必须在 `resolveActionByFocus` 之前返回：那条路径会 `stopPropagation()`，
             * 列表就再也收不到这个按键了 —— 打字跳转、Enter 进入、Delete 删除全部失效。
             *
             * 【为什么还要比对"活动表面"】时间轴与参数编辑器刻意在 pointerdown 里
             * `preventDefault()` 自管焦点，点击它们之后 **DOM 焦点会滞留在上一次聚焦的
             * 元素上**（例如文件列表里刚点过的行）。此时 keydown 的 target 仍是那一行，
             * 只看 target/activeElement 会把时间轴的 `s`（分割）、`d`、Enter 抢到文件
             * 列表里。`getActiveSurface()` 记录的是"用户最后一次交互落在哪个表面"，
             * 两者一致才说明用户此刻确实在这个列表里工作。
             */
            if (ownsTypeAhead(e.target) || ownsTypeAhead(document.activeElement)) {
                const targetSurface = resolveSurfaceFromTarget(e.target);
                if (
                    targetSurface !== null &&
                    targetSurface === getActiveSurface() &&
                    isOwnedByTypeAhead(e, key)
                ) {
                    return;
                }
            }

            // 颤音拖拽期间（直线工具同路），命中振幅/频率方向键时，交给参数编辑器
            // 本地监听处理。
            if (document.body.hasAttribute("data-piano-roll-vibrato-drag-active")) {
                const fineAdjustKb = firstBinding(
                    keybindingsRef.current["modifier.paramFineAdjust"],
                );
                for (const actionId of VIBRATO_DRAG_KEYBOARD_ACTIONS) {
                    const bindings = keybindingsRef.current[actionId];
                    if (!bindings || firstBinding(bindings).modifierOnly) continue;
                    if (matchKeybindingAllowingFineModifier(e, bindings, fineAdjustKb)) {
                        return;
                    }
                }
            }

            // 参数线拖拽期间，「切换拖动方向」键交由参数编辑器本地监听统一
            // 处理（与拖拽中右键同义）。这里必须放行且不消费：
            // - 避免同一按键既走全局派发（重复步进设置）、又在本地再切一次；
            // - 避免叠按「精细调整」修饰键时命中其它全局兜底（如 Ctrl+D 克隆轨道）。
            if (document.body.hasAttribute("data-piano-roll-param-drag-active")) {
                const cycleBindings = keybindingsRef.current["pianoRoll.cycleDragDirection"];
                const fineAdjustKb = firstBinding(
                    keybindingsRef.current["modifier.paramFineAdjust"],
                );
                if (
                    cycleBindings &&
                    !firstBinding(cycleBindings).modifierOnly &&
                    matchKeybindingAllowingFineModifier(e, cycleBindings, fineAdjustKb)
                ) {
                    return;
                }
            }

            /*
             * 框选模式切换期间：这个键由框选自己的监听器消费，全局只放行、
             * 不派发（与 `data-piano-roll-param-drag-active` 同一条）。
             */
            /*
             * 约束循环器（框选模式 / 音符拖动方向）生效期间：那把键由它自己的监听器
             * 消费，全局只放行、不派发。两个消费者共用一个标记（见 constraintCycler）。
             */
            if (document.body.hasAttribute("data-hs-constraint-cycler-active")) {
                const cycleBindings = keybindingsRef.current["selection.cycleMarqueeMode"];
                const fineAdjustKb = firstBinding(
                    keybindingsRef.current["modifier.paramFineAdjust"],
                );
                if (
                    cycleBindings &&
                    !firstBinding(cycleBindings).modifierOnly &&
                    matchKeybindingAllowingFineModifier(e, cycleBindings, fineAdjustKb)
                ) {
                    return;
                }
            }

            const domain = computeFocusDomain();
            /*
             * `S` 在参数块选择子模式里由块层自己切分“块”。全局 `clip.split`
             * 是时间轴 Clip 切分，必须让路，否则一次按键会同时切上方音频块。
             * 块层只有在真正选中块并成功处理时才 preventDefault（焦点仍可
             * 留在编辑区）；这里按焦点域 + 派生 scope 直接排除时间轴动作。
             */
            /*
             * 方向键的 preventDefault 不在这里预先做：只有真正派发/消费动作的
             * 分支才阻止默认行为（下方各派发分支与 repeat 吞掉分支都已各自
             * `preventDefault()`；edit.* 交由卷帘 scroller 本地处理，那里对方向
             * 键同样自管）。此前"域内方向键一律 preventDefault"会把**未命中任何
             * 绑定**的按键的浏览器默认行为（容器滚动）也一并吞掉。
             */

            // ── 焦点感知路由：按「激活作用域 > 全局 > 其它作用域」取最佳匹配 ──
            const matched = resolveActionByFocus(
                e,
                keybindingsRef.current,
                domain,
                toolScopeRef.current,
            );
            /*
             * Esc 归 MIDI 面板所有时让路（见 `midiEditorActiveRoot.claimMidiEscape`）。
             *
             * 面板的 Esc 有一条优先级链（手势 → 层栈 → 选区），它必须独占这一次
             * 按键。这里**不** preventDefault、**不** stopPropagation：面板自己的
             * window 捕获监听随后就能收到它。
             */
            if (matched === "midiEditor.deselect" && midiEditorOwnsEscape()) return;
            if (!matched) {
                /*
                 * 一条绑定都没命中 ⇒ 这个键可能是**宿主的**。
                 *
                 * 【为什么排到微任务】事件派发是同步的：微任务检查点在整条派发链
                 * （捕获 → 目标 → 冒泡，含 React 的合成事件）跑完之后才执行。此时
                 * `defaultPrevented` 已经是"有没有人认领这个键"的最终答案 —— 比维护
                 * 一份"哪些组件自己处理了哪些键"的名单可靠得多（那份名单一定漂移）。
                 *
                 * 【为什么不理会自动重复】按住不放是**一次**意图。逐拍投递既会灌满宿主
                 * 的消息队列，也会撞上让路的限流（那道闸是为"宿主把键弹回来"准备的），
                 * 结果是按住没用、单按才灵。一次物理按下 = 一次投递。
                 */
                if (!e.repeat) {
                    queueMicrotask(() => {
                        if (e.defaultPrevented) return;
                        const request = classifyUnboundHostKey(stroke, hostKeyRelayEnv());
                        if (request) void relayHostKey(request);
                    });
                }
                return;
            }

            // OS 自动重复：仅 REPEATABLE_ACTIONS（快进/缩放/轨道导航）走系统
            // 重复，其余一律吞掉 —— 复制/剪切等编辑操作若放行重复，会以键率
            // 向后端发送重复请求；粘贴的连续重复由 holdRepeat 计时器管理。
            if (e.repeat && !REPEATABLE_ACTIONS.has(matched)) {
                e.preventDefault();
                return;
            }

            // ── 编辑操作统一路由（复制/剪切/粘贴、全选、clip 专有操作等）──
            // clip.* 与 pianoRoll.* 的同义绑定归一为同一编辑 op，由 handler
            // 按活动编辑表面定向派发到唯一执行者（事件名即契约，消费者不再
            // 自行判断焦点）。表面未知时 handler 按 no-op 处理。剪贴板组
            // （pianoRoll.copy/cut/paste）虽属 paramEditorSelect 作用域，但
            // 必须先于下方的"作用域放行"检查路由，否则会被错误交回卷帘本地。
            if (ACTION_TO_EDIT_OP[matched]) {
                e.preventDefault();
                e.stopPropagation();
                handlerRef.current(matched, stroke);
                return;
            }

            // 参数编辑器作用域的其余快捷键（edit.* 对话框类：移调/量化/平均
            // 化…）由卷帘 scroller 本地 onKeyDown 处理 —— 需要打开
            // openEditDialog 弹窗，不经过全局路由（与既有行为一致）。
            const matchedScope = ACTION_META[matched]?.scopedContext;
            if (matchedScope === "paramEditorSelect" || matchedScope === "pianoRollVibratoDrag") {
                return;
            }

            e.preventDefault();
            e.stopPropagation();
            handlerRef.current(matched, stroke);
        }

        window.addEventListener("keydown", onKeyDown, true);
        return () => window.removeEventListener("keydown", onKeyDown, true);
    }, []);
}

export {
    isEditableTarget,
    matchesKeybinding,
    matchesAnyKeybinding,
    normalizeEventKey,
    matchesKeybindingAllowingFineModifier,
    matchKeybindingAllowingFineModifier,
};
