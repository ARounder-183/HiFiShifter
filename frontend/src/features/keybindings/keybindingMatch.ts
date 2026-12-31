import type { Keybinding } from "./types";
import { IS_MAC } from "../../utils/platform";

/**
 * 匹配管线实际消费的键盘事件形状（结构类型）。
 *
 * 【为什么不用 KeyboardEvent】`clearFineModifierState` 需要"剥掉精细调整
 * 修饰键后再匹配"，只能构造一个**部分事件对象**；此前用 `as KeyboardEvent`
 * 冒充完整事件，是类型谎言（对象上没有 target / type 等成员，运行时碰上
 * 读这些字段的代码就会暴露）。匹配逻辑只读这几个字段，把它们声明成结构化
 * 参数后，部分对象可以诚实地通过类型检查 —— 真实 KeyboardEvent 天然满足
 * 该形状，所有既有调用点不受影响。
 */
export type MinimalKeyboardEvent = {
    key: string;
    code?: string;
    ctrlKey: boolean;
    shiftKey: boolean;
    altKey: boolean;
    metaKey: boolean;
};

/**
 * 将 KeyboardEvent 的按键信息规范化为小写 key 字符串
 */
export function normalizeEventKey(e: MinimalKeyboardEvent): string {
    // 对 Space 按键特殊处理
    if (e.key === " " || e.code === "Space") return "space";
    return e.key.toLowerCase();
}

/**
 * 物理键位 → 主键字符（覆盖 Shift / macOS Option 会改写字符、且默认绑定用到
 * 的标点键与数字键）。`e.code` 是与布局无关的物理键名，按键改写 `e.key`
 * 字符时按 `e.code` 才能还原出
 * 与默认绑定一致的主键。
 */
const PHYSICAL_KEY_BY_CODE: Record<string, string> = {
    backquote: "`",
    digit1: "1",
    digit2: "2",
    digit3: "3",
    digit4: "4",
    digit5: "5",
    digit6: "6",
    equal: "=",
    minus: "-",
    bracketleft: "[",
    bracketright: "]",
};

/**
 * 从键盘事件解析「物理主键字符」：Shift / macOS Option 改写字符（如 US 布局 Shift+=
 * → "+"）时回退到 `e.code` 对应的基础字符；其它键位（字母等）
 * 返回 null，调用方沿用 `normalizeEventKey` 即可。
 */
export function physicalKeyFromEvent(e: { key: string; code?: string }): string | null {
    const code = (e.code ?? "").toLowerCase();
    const base = PHYSICAL_KEY_BY_CODE[code];
    if (!base) return null;
    return e.key.toLowerCase() === base ? null : base;
}

/**
 * 录入用规范化：Shift 上档字符（"+"、"_"、"{"、"}" 等）回退到物理键位
 * 的基础字符，保证录入值与默认绑定（key: "=" + shift: true）可比、可
 * 冲突检测、可匹配。
 */
export function canonicalKeyFromEvent(e: MinimalKeyboardEvent): string {
    return physicalKeyFromEvent(e) ?? normalizeEventKey(e);
}

/**
 * 判断按下的按键是否匹配某个 Keybinding 定义
 */
export function matchesKeybinding(e: MinimalKeyboardEvent, kb: Keybinding): boolean {
    // 主键匹配同时接受「事件字符」与「物理键位字符」：Shift+标点在 US
    // 布局下 e.key 是上档字符（Shift+= → "+"），按 e.code 还原后才能
    // 命中 key: "=" 的默认绑定；非上档场景两值相同，行为不变。
    const key = normalizeEventKey(e);
    const physical = physicalKeyFromEvent(e);
    const backquoteAlias = kb.key === "~" && physical === "`";
    // macOS 的主 Delete（⌫）在 WebKit 中报 key=backspace / code=backspace；
    // 语义上它是用户按下的 Delete，必须能命中 delete 绑定。只做单向等价：
    // Fn+Delete 报 key=delete，不能反过来命中只绑 Backspace 的动作。
    const macDeleteAlias = IS_MAC && key === "backspace" && kb.key === "delete";
    if (key !== kb.key && physical !== kb.key && !backquoteAlias && !macDeleteAlias) {
        return false;
    }

    const modKey = IS_MAC ? e.metaKey : e.ctrlKey;
    const wantCtrl = Boolean(kb.ctrl);
    const wantShift = Boolean(kb.shift);
    const wantAlt = Boolean(kb.alt);

    if (modKey !== wantCtrl) return false;
    if (e.shiftKey !== wantShift) return false;
    if (e.altKey !== wantAlt) return false;
    return true;
}

/**
 * 事件是否命中该动作绑定列表中的**任一**绑定；返回命中的那一个。
 *
 * 一个动作可以绑多个键（见 types.ts 的 `KeybindingMap`）。需要"命中与否"
 * 的调用方用 `matchesAnyKeybinding`；需要知道"命中的是哪一种写法"的调用方
 * （如把命中项交给长按重复管理器）用本函数。
 */
export function matchKeybinding(
    e: MinimalKeyboardEvent,
    bindings: readonly Keybinding[] | undefined,
): Keybinding | null {
    if (!bindings) return null;
    for (const binding of bindings) {
        if (matchesKeybinding(e, binding)) return binding;
    }
    return null;
}

/** 事件是否命中该动作绑定列表中的任一绑定。 */
export function matchesAnyKeybinding(
    e: MinimalKeyboardEvent,
    bindings: readonly Keybinding[] | undefined,
): boolean {
    return matchKeybinding(e, bindings) !== null;
}

/** 修饰键状态快照（isModifierActive 等也接受该形状） */
export type ModifierEventLike = {
    ctrlKey: boolean;
    shiftKey: boolean;
    altKey: boolean;
    metaKey?: boolean;
};

function clearFineModifierState(
    e: MinimalKeyboardEvent,
    fineAdjustKb: Keybinding,
): MinimalKeyboardEvent {
    return {
        key: e.key,
        code: e.code,
        ctrlKey: fineAdjustKb.ctrl ? false : e.ctrlKey,
        metaKey: fineAdjustKb.ctrl ? false : e.metaKey,
        shiftKey: fineAdjustKb.shift ? false : e.shiftKey,
        altKey: fineAdjustKb.alt ? false : e.altKey,
    };
}

export function matchesKeybindingAllowingFineModifier(
    e: MinimalKeyboardEvent,
    kb: Keybinding,
    fineAdjustKb?: Keybinding,
): boolean {
    if (matchesKeybinding(e, kb)) {
        return true;
    }
    if (!fineAdjustKb) {
        return false;
    }
    // 与 keybindingsSlice.isModifierActive 语义一致：绑定中要求按下的
    // 修饰键必须按下，未要求的修饰键允许同时按下（子集匹配）。
    const required = {
        ctrl: Boolean(fineAdjustKb.ctrl),
        shift: Boolean(fineAdjustKb.shift),
        alt: Boolean(fineAdjustKb.alt),
    };
    const pressedCtrl = IS_MAC ? e.metaKey : e.ctrlKey;
    if (
        (required.ctrl && !pressedCtrl) ||
        (required.shift && !e.shiftKey) ||
        (required.alt && !e.altKey)
    ) {
        return false;
    }
    return matchesKeybinding(clearFineModifierState(e, fineAdjustKb), kb);
}

/**
 * `matchesKeybindingAllowingFineModifier` 的列表版本：返回命中的绑定。
 *
 * 供"动作可绑多个键"的调用点使用（颤音拖拽期间的振幅/频率键；直线工具
 * 走同一条拖拽路径，因此同样可用）。
 */
export function matchKeybindingAllowingFineModifier(
    e: MinimalKeyboardEvent,
    bindings: readonly Keybinding[] | undefined,
    fineAdjustKb?: Keybinding,
): Keybinding | null {
    if (!bindings) return null;
    for (const binding of bindings) {
        if (matchesKeybindingAllowingFineModifier(e, binding, fineAdjustKb)) return binding;
    }
    return null;
}
