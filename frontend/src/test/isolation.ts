/**
 * Vitest 非隔离模式（`isolate: false`）的「每文件重置」。
 *
 * 【为什么需要这个文件】vitest 的默认行为是**每个测试文件一个全新 worker**：
 * 新进程、新 globalThis、新 jsdom、新模块图。这套隔离是测试可重复性的前提，
 * 但代价极高 —— 815 个文件就要创建 815 次 jsdom 环境，实测占全套约 35% 的
 * 时间（约 50 s）。`isolate: false` 让一个 worker 依次跑多个文件、环境只建
 * 一次，于是上面每一条「新」都不再成立：
 *
 * 1. 模块图共享 —— 模块级可变状态（单例、缓存、计数器、模块加载期读到的
 *    平台常量）会从上一个文件漏到下一个文件；
 * 2. mock 注册表共享 —— 上一个文件 `vi.mock()` 的工厂会继续作用于下一个
 *    文件里所有 import 该模块的代码（vitest 只在 `isolate: true` 时调用
 *    `mocker.reset()`，见 dist/chunks/base.*.js 的 run()）；
 * 3. globalThis 共享 —— 裸赋值出来的全局、`Object.defineProperty(window, …)`
 *    就地改写的全局（requestAnimationFrame、devicePixelRatio、matchMedia…）
 *    都会留存；
 * 4. DOM 共享 —— `document.body` 里上一个文件没清掉的节点、以及挂在
 *    document/window 上没摘的事件监听器都还在；
 * 5. 定时器/桩共享 —— `vi.useFakeTimers()`、`vi.stubGlobal()` 忘记还原就串味。
 *
 * 【怎么修】不逐个模块去审计（2600 个模块无法证明），而是在**每个测试文件
 * 开始前**把上面五件事一次性恢复到「刚开 worker」的状态，即把隔离语义显式
 * 重建出来。setupFiles 里的模块会被 vitest 以 `{ invalidate: true }` 重新
 * 求值（见 TestRunner.importFile），而且**在测试文件被 import 之前**执行，
 * 所以这个函数总能赶在文件自己的 import 之前跑完。
 *
 * 【为什么用 globalThis 上的 symbol 存基线】本模块自己也会被 `vi.resetModules()`
 * 标记为未求值并在下个文件重新求值，模块作用域存不住东西；symbol 键不会被
 * `Object.getOwnPropertyNames` 扫到，因此不会被自己的清理逻辑误删。
 */

import { vi } from "vitest";

/** 基线键：跨 `vi.resetModules()` 存活，且不参与全局属性清扫。 */
const BASELINE_KEY = Symbol.for("hfs.vitest.isolation.baseline");

interface Baseline {
    /** worker 刚起来时 globalThis 上每个自有属性的完整描述符。 */
    readonly descriptors: ReadonlyMap<string, PropertyDescriptor>;
    /**
     * jsdom 的 `window` 对象自身的描述符。
     *
     * 【为什么 globalThis 不够】vitest 的 jsdom 环境把 window 的成员**拷贝**一份
     * 到 globalThis 上，两者从此是两个对象：`window !== globalThis`。测试里
     * 最常见的写法 `window.devicePixelRatio = 2` / `Object.defineProperty(window,
     * "requestAnimationFrame", …)` 改的是 **window**，不是 globalThis —— 只还原
     * globalThis 会漏掉这一整类污染（表现为像素对齐、rAF 合并之类的用例在别的
     * 文件之后开始算出完全不同的几何）。node 环境下没有 window，为 null。
     */
    readonly windowDescriptors: ReadonlyMap<string, PropertyDescriptor> | null;
    /** 环境初始 URL，用于还原被 history.pushState 改过的地址。 */
    readonly href: string;
}

type GlobalHost = typeof globalThis & { [key: symbol]: unknown };

/**
 * 取（并在首次调用时建立）本 worker 的环境基线。
 *
 * 首次调用发生在**第一个测试文件被 import 之前**，此刻 globalThis 上只有
 * Node + jsdom + vitest 自己的东西，正是「干净」的定义。
 *
 * 存**描述符**而不是名字：测试最常见的污染方式是就地改写既有全局
 * （`Object.defineProperty(window, "devicePixelRatio", { value: 2 })`、
 * 把 `requestAnimationFrame` 换成同步执行版），这类污染不会新增属性名，
 * 只按名字做增删是抓不到的 —— 必须能逐项还原。
 */
function snapshot(target: object): Map<string, PropertyDescriptor> {
    const descriptors = new Map<string, PropertyDescriptor>();
    for (const name of Object.getOwnPropertyNames(target)) {
        const descriptor = Object.getOwnPropertyDescriptor(target, name);
        if (descriptor) descriptors.set(name, descriptor);
    }
    return descriptors;
}

function readBaseline(): Baseline {
    const host = globalThis as GlobalHost;
    const existing = host[BASELINE_KEY] as Baseline | undefined;
    if (existing) return existing;
    const windowObject = (globalThis as { window?: object }).window;
    const baseline: Baseline = {
        descriptors: snapshot(globalThis),
        windowDescriptors:
            windowObject && windowObject !== globalThis ? snapshot(windowObject) : null,
        href: typeof location === "undefined" ? "" : location.href,
    };
    host[BASELINE_KEY] = baseline;
    return baseline;
}

function sameDescriptor(a: PropertyDescriptor, b: PropertyDescriptor): boolean {
    return (
        a.value === b.value &&
        a.get === b.get &&
        a.set === b.set &&
        a.writable === b.writable &&
        a.enumerable === b.enumerable &&
        a.configurable === b.configurable
    );
}

/**
 * 把 globalThis 还原成基线状态：删掉测试新挂的属性，把被就地改写的属性
 * 换回原描述符。
 *
 * 只动「基线里有的」和「基线里没有的新名字」，Node/jsdom/vitest 自身的东西
 * 只要没人碰过就一个字节都不变。
 */
function restoreTarget(
    target: object,
    expectedDescriptors: ReadonlyMap<string, PropertyDescriptor>,
): void {
    for (const name of Object.getOwnPropertyNames(target)) {
        if (name.startsWith("__vitest")) continue;
        const expected = expectedDescriptors.get(name);
        if (!expected) {
            Reflect.deleteProperty(target, name);
            continue;
        }
        const current = Object.getOwnPropertyDescriptor(target, name);
        if (!current || sameDescriptor(current, expected)) continue;
        try {
            Object.defineProperty(target, name, expected);
        } catch {
            // 不可配置属性改不回去（极少见），保持原样总比抛错中断整轮好。
        }
    }
}

function restoreGlobals(baseline: Baseline): void {
    restoreTarget(globalThis, baseline.descriptors);
    const windowObject = (globalThis as { window?: object }).window;
    if (baseline.windowDescriptors && windowObject) {
        restoreTarget(windowObject, baseline.windowDescriptors);
    }
}

/**
 * 「上一个文件注册过、还没注销」的 DOM 事件监听器记录。
 *
 * 【为什么必须处理】`document`/`window` 上的监听器是**跨文件最毒的一类残留**：
 * 一个菜单表面在 `document` 上挂 keydown 做 Esc 关闭，文件结束时若没卸载，它的
 * 处理函数会继续活着 —— 而且闭包里握着**旧模块实例**的栈，于是下一个文件的
 * Escape 会被它先吃掉（`preventDefault`），表现为"按键没反应"这种极难定位的
 * 顺序依赖失败。DOM 节点可以清空，监听器清不掉，只能自己记账。
 *
 * 【只记 DOM 目标】Node 的 `MessagePort`/`Worker` 也是 EventTarget，vitest 的
 * RPC 正跑在上面；把那些监听器一起摘掉会直接掐断 worker 通信。因此只对
 * 「有 nodeType 的节点」和 window/globalThis 记账。
 */
const LISTENERS_KEY = Symbol.for("hfs.vitest.isolation.listeners");

interface ListenerRecord {
    readonly target: EventTarget;
    readonly type: string;
    readonly listener: EventListenerOrEventListenerObject;
    readonly capture: boolean;
}

type ListenerHost = { [LISTENERS_KEY]?: ListenerRecord[] };

function isDomTarget(target: EventTarget): boolean {
    if (typeof (target as { nodeType?: number }).nodeType === "number") return true;
    const host = globalThis as { window?: EventTarget };
    return target === (host as unknown as EventTarget) || target === host.window;
}

function captureFlag(options: boolean | AddEventListenerOptions | undefined): boolean {
    return typeof options === "boolean" ? options : Boolean(options?.capture);
}

/**
 * 这个监听器是**库**（node_modules）注册的吗？
 *
 * 【为什么必须区分】React 的合成事件系统会把 focus/blur、selectionchange 等
 * 委托监听器直接挂在 ownerDocument 上（react-dom-client.development.js 的
 * listenToNativeEvent），而 react-dom 是**优化依赖、整个 worker 只求值一次**，
 * `vi.resetModules()` 动不了它。这类监听器一旦被我们摘掉，后续文件里所有
 * click/keydown 都会静默失灵（React 再也收不到原生事件）。
 *
 * 而真正要清理的泄漏 —— 组件 useEffect 里挂在 document 上、卸载时忘了摘的
 * keydown —— 一定来自本仓 src/ 或测试文件本身，栈里没有 node_modules。
 * 所以判据就是「**直接调用方**那一帧在不在 node_modules 里」。
 */
function isFromLibrary(): boolean {
    const stack = new Error().stack ?? "";
    // 栈：[0]="Error" [1]=isFromLibrary [2]=trackedAdd [3]=真正的调用方。
    // 只看调用方这一帧：整串匹配会把"调用方是 src/、再上一层是 react-dom"的
    // 应用监听器误判成库监听器（那样记账会静默空转，什么都清不掉）。
    return /[\\/]node_modules[\\/]/.test(stack.split("\n")[3] ?? "");
}

/**
 * 装上监听器记账钩子。每个 worker 只装一次：记录数组挂在 globalThis 的 symbol
 * 上，后续文件的 `ensureListenerTracking` 直接复用它。
 */
function ensureListenerTracking(): void {
    const host = globalThis as unknown as ListenerHost;
    if (host[LISTENERS_KEY]) return;
    const records: ListenerRecord[] = [];
    host[LISTENERS_KEY] = records;

    const proto = EventTarget.prototype;
    const originalAdd = proto.addEventListener;
    const originalRemove = proto.removeEventListener;

    const trackedAdd = function (
        this: EventTarget,
        type: string,
        listener: EventListenerOrEventListenerObject | null,
        options?: boolean | AddEventListenerOptions,
    ): void {
        if (listener && isDomTarget(this) && !isFromLibrary()) {
            records.push({ target: this, type, listener, capture: captureFlag(options) });
        }
        return originalAdd.call(this, type, listener, options);
    };

    const trackedRemove = function (
        this: EventTarget,
        type: string,
        listener: EventListenerOrEventListenerObject | null,
        options?: boolean | EventListenerOptions,
    ): void {
        if (listener) {
            const capture = captureFlag(options);
            const at = records.findIndex(
                (record) =>
                    record.target === this &&
                    record.type === type &&
                    record.listener === listener &&
                    record.capture === capture,
            );
            if (at >= 0) records.splice(at, 1);
        }
        return originalRemove.call(this, type, listener, options);
    };

    proto.addEventListener = trackedAdd as typeof proto.addEventListener;
    proto.removeEventListener = trackedRemove as typeof proto.removeEventListener;
}

/** 摘掉上一个文件遗留的全部 DOM 监听器。 */
function drainListeners(): void {
    const host = globalThis as unknown as ListenerHost;
    const records = host[LISTENERS_KEY];
    if (!records?.length) return;
    // 此刻 EventTarget.prototype.removeEventListener 已经是记账版本，它查不到
    // 记录时会直接转发给真正的原始实现，因此这里不必额外保存一份。
    const remove = EventTarget.prototype.removeEventListener;
    for (const record of records.splice(0)) {
        try {
            remove.call(record.target, record.type, record.listener, record.capture);
        } catch {
            // 目标已随 DOM 清空而失效时忽略。
        }
    }
}

/**
 * 「上一个文件排过、还没触发」的定时器。
 *
 * 【为什么必须处理】DOM 可以清空、监听器可以摘，但 `setTimeout` 排下的回调
 * 依然会在**下一个文件**的某个时刻执行 —— 它闭包里握着旧模块实例，于是会去
 * 写已经翻篇的 store、往已经清空的 DOM 上追加节点、或者把一次旧请求的回执
 * 塞进新会话。这类残留只在"前一个文件恰好排了定时器、后一个文件恰好读同一
 * 份状态"时发作，正是 shuffle 一换种子就换一个文件红的那类失败。
 *
 * 【只清自己排的】记账挂在 symbol 上跨模块重置存活；每个文件开始前清空，
 * 因此绝不会误杀本文件或 vitest 自己的定时器（测试超时用的是 `node:timers`
 * 直连，不经过这里的包装）。
 */
const TIMERS_KEY = Symbol.for("hfs.vitest.isolation.timers");

interface TimerRecord {
    readonly clear: (id: never) => void;
    readonly id: unknown;
}

type TimerHost = { [TIMERS_KEY]?: TimerRecord[] };

function ensureTimerTracking(): void {
    const host = globalThis as unknown as TimerHost;
    if (host[TIMERS_KEY]) return;
    const records: TimerRecord[] = [];
    host[TIMERS_KEY] = records;

    const targets: Array<Record<string, unknown>> = [
        globalThis as unknown as Record<string, unknown>,
    ];
    const windowObject = (globalThis as unknown as { window?: Record<string, unknown> }).window;
    if (windowObject && windowObject !== (globalThis as unknown as Record<string, unknown>)) {
        targets.push(windowObject);
    }

    for (const target of targets) {
        const originalSetTimeout = target.setTimeout as typeof setTimeout;
        const originalSetInterval = target.setInterval as typeof setInterval;
        const originalClearTimeout = target.clearTimeout as typeof clearTimeout;
        const originalClearInterval = target.clearInterval as typeof clearInterval;

        const remember = (record: TimerRecord): unknown => {
            records.push(record);
            return record.id;
        };
        const forget = (id: unknown): void => {
            const at = records.findIndex((record) => record.id === id);
            if (at >= 0) records.splice(at, 1);
        };

        target.setTimeout = ((handler: never, timeout?: number, ...args: never[]) =>
            remember({
                clear: originalClearTimeout as unknown as (id: never) => void,
                id: originalSetTimeout(handler, timeout, ...args),
            })) as unknown;
        target.setInterval = ((handler: never, timeout?: number, ...args: never[]) =>
            remember({
                clear: originalClearInterval as unknown as (id: never) => void,
                id: originalSetInterval(handler, timeout, ...args),
            })) as unknown;
        target.clearTimeout = ((id: unknown) => {
            forget(id);
            return originalClearTimeout(id as never);
        }) as unknown;
        target.clearInterval = ((id: unknown) => {
            forget(id);
            return originalClearInterval(id as never);
        }) as unknown;
    }
}

/** 清掉上一个文件排下的全部定时器。 */
function drainTimers(): void {
    const host = globalThis as unknown as TimerHost;
    const records = host[TIMERS_KEY];
    if (!records?.length) return;
    for (const record of records.splice(0)) {
        try {
            record.clear(record.id as never);
        } catch {
            // 已经触发过或已被清掉的定时器再清一次是无害的。
        }
    }
}

/** 把 document 恢复成「空页面」：无残留节点、无残留属性、无残留存储。 */
function resetDom(baseline: Baseline): void {
    const doc = (globalThis as { document?: Document }).document;
    const root = doc?.documentElement;
    if (!doc || !root) return;

    for (const attribute of Array.from(root.attributes)) root.removeAttribute(attribute.name);

    // 上一个文件可能把 head/body 整个删了（直接改 innerHTML 的测试会这样），
    // 先补回来，再清空；顺带清掉挂在 documentElement 下的其它游离节点。
    const head = doc.head ?? root.appendChild(doc.createElement("head"));
    const body = doc.body ?? root.appendChild(doc.createElement("body"));
    for (const child of Array.from(root.children)) {
        if (child !== head && child !== body) child.remove();
    }
    head.replaceChildren();
    body.replaceChildren();
    for (const attribute of Array.from(body.attributes)) body.removeAttribute(attribute.name);
    doc.title = "";

    for (const key of ["localStorage", "sessionStorage"] as const) {
        try {
            (globalThis as unknown as Record<string, Storage | undefined>)[key]?.clear();
        } catch {
            // 存储被禁用（隐私模式/权限）时没有东西可清，忽略。
        }
    }

    // 地址栏：isolate 模式下每个文件都是全新的初始 URL，这里同样还原。
    if (baseline.href && typeof location !== "undefined" && location.href !== baseline.href) {
        try {
            history.replaceState(null, "", baseline.href);
        } catch {
            // 跨源跳转后 replaceState 会抛，保持原样即可。
        }
    }
}

/**
 * 重置模块图与 mock 注册表 —— 与 vitest 在 `isolate: true` 下每个文件之间
 * 做的两件事完全一致（`mocker.reset()` + `resetModules()`）。
 *
 * 【为什么必须清 mock 注册表】mock 是「按模块 id 注册」而不是「按文件注册」的。
 * 不清的话，A 文件 `vi.mock("x", () => ({ a: 1 }))` 之后，B 文件里任何 import
 * "x" 的代码都会拿到那个只有 a 的假模块 —— 表现为 `No "b" export is defined
 * on the "x" mock` 之类的莫名错误。`__vitest_mocker__` 是 vitest 注入到
 * globalThis 的实例（非 vm 池），reset() 会清空 registry/mockedIds/queue。
 */
function resetModulesAndMocks(): void {
    const mocker = (globalThis as { __vitest_mocker__?: { reset?: () => void } }).__vitest_mocker__;
    mocker?.reset?.();
    vi.resetModules();
}

/**
 * 把一个测试文件跑完之后可能残留的状态全部复原。由 `setup.ts` 在每个测试
 * 文件开始前调用（此时测试文件尚未被 import），六步依次是：
 *
 *   1. fake timers / stubGlobal / stubEnv / spy 的还原；
 *   2. 上一个文件挂在 document/window 上没摘的事件监听器；
 *   3. 上一个文件排下还没触发的定时器；
 *   4. globalThis 与 jsdom window 上被新增或被就地改写的属性；
 *   5. document 树与 web storage；
 *   6. 模块图与 mock 注册表（最后做，因为前面几步都依赖已加载的模块）。
 *
 * 【幂等】在 `isolate: true` 下调用它是无操作：模块图本来就是空的、mock 表
 * 本来就是空的、DOM 本来就是刚建的、全局描述符本来就没人动过。因此不需要
 * 按配置分支，也就不存在「配置和开关不同步」的隐患。
 */
export function resetIsolationState(): void {
    const baseline = readBaseline();

    // 1) 定时器与桩：忘记还原的 fake timers / stubGlobal / stubEnv 一律回收。
    vi.useRealTimers();
    vi.unstubAllGlobals();
    vi.unstubAllEnvs();
    vi.restoreAllMocks();

    // 2) 上一个文件遗留在 document/window 上的事件监听器与定时器。
    drainListeners();
    drainTimers();

    // 3) globalThis：删新增 + 还原被就地改写的描述符。
    restoreGlobals(baseline);

    // 4) DOM 与 web storage。
    resetDom(baseline);

    // 5) 模块图与 mock 注册表（必须最后做：前面几步都要用到当前已加载的模块）。
    resetModulesAndMocks();

    // 6) 装好本文件的监听器与定时器记账钩子（幂等；放在最后，装完即开始记本文件的账）。
    ensureListenerTracking();
    ensureTimerTracking();
}
