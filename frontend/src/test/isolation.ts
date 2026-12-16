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
    /**
     * DOM 原型的自有属性描述符。
     *
     * 【为什么原型也要管】测试给画布喂尺寸的标准写法是
     * `HTMLCanvasElement.prototype.getBoundingClientRect = () => ({ width: 400, height: 300 })`。
     * 这类文件几乎都会还原 `getContext`，却几乎都不还原**几何测量** —— 于是
     * 之后每个文件里的画布都还是 400×300。症状是像素对齐类断言突然差出几十个
     * 像素（`MidiNotePreviewCanvas` 的块心一度差 85.75px），而且只在特定文件
     * 顺序下出现。`Element.prototype.scrollIntoView` 之类同理。
     */
    readonly prototypes: ReadonlyArray<readonly [object, ReadonlyMap<string, PropertyDescriptor>]>;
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

/**
 * 会被测试就地改写的 DOM 原型。
 *
 * 【怎么挑的】从几个代表性对象出发沿原型链上溯：document、根元素、body、
 * 以及画布 / 普通 div / 输入框。这几条链覆盖了 Element、HTMLElement、
 * HTMLCanvasElement、HTMLInputElement、Document、Node、Window —— 也就是
 * `getBoundingClientRect` / `getContext` / `scrollIntoView` / `focus` 这些
 * 被 stub 的成员所在的那几层。
 *
 * 【为什么把 EventTarget.prototype 排除在外】那上面挂着**两个**由环境装的钩子：
 * vitest 自己的 AbortSignal 兼容层，和本模块的监听器记账。把这一层还原成基线
 * 会把它们一起抹掉，而记账钩子一旦被抹掉，`ensureListenerTracking` 又因为
 * symbol 已存在而不再重装 —— 记账从此静默空转，比不清理更糟。
 */
const PROTOTYPE_ELEMENT_TAGS = ["canvas", "div", "input"] as const;

function snapshotPrototypes(): Array<readonly [object, ReadonlyMap<string, PropertyDescriptor>]> {
    const doc = (globalThis as { document?: Document }).document;
    if (!doc) return [];
    const roots: Array<object | null | undefined> = [doc, doc.documentElement, doc.body];
    for (const tag of PROTOTYPE_ELEMENT_TAGS) {
        try {
            roots.push(doc.createElement(tag));
        } catch {
            // 该标签在当前环境里不可创建时跳过。
        }
    }
    const seen = new Set<object>();
    const out: Array<readonly [object, ReadonlyMap<string, PropertyDescriptor>]> = [];
    for (const root of roots) {
        let proto = root ? Object.getPrototypeOf(root) : null;
        while (proto && proto !== Object.prototype) {
            if (!seen.has(proto) && proto !== EventTarget.prototype) {
                seen.add(proto);
                out.push([proto, snapshot(proto)]);
            }
            proto = Object.getPrototypeOf(proto);
        }
    }
    return out;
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
        prototypes: snapshotPrototypes(),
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
    for (const [prototype, descriptors] of baseline.prototypes) {
        restoreTarget(prototype, descriptors);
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
 * React 合成事件「这个节点已经装过委托」的标记名。
 *
 * 【为什么必须和监听器一起重置】React 把**非委托事件**（`selectionchange`）挂在
 * `ownerDocument` 上，并在 document 与每个 root 容器上打一个
 * `_reactListening<随机后缀>` 的 expando 防止重复安装
 * （react-dom-client.development.js 的 listenToAllSupportedEvents）。
 *
 * 因此「把上一个文件的监听器全摘掉」必须配一个反向动作：**把标记也删掉**。
 * 否则下一个文件里的第一次 render 认为"已经装过了"，不会重新挂 —— React 再也
 * 收不到这些原生事件，而症状只在"前面恰好有文件渲染过"时出现。
 *
 * 容器元素每次都是新的（测试自己 `document.createElement`），跨文件是同一个
 * 对象的只有 document / documentElement / body 这三个，所以只清它们。
 */
const REACT_LISTENING_MARKER = /^_reactListening/;

function forgetReactListeningMarkers(): void {
    const doc = (globalThis as { document?: Document }).document;
    if (!doc) return;
    for (const node of [doc, doc.documentElement, doc.body]) {
        if (!node) continue;
        for (const name of Object.getOwnPropertyNames(node)) {
            if (REACT_LISTENING_MARKER.test(name)) Reflect.deleteProperty(node, name);
        }
    }
}

/**
 * `window` 上的 `error` 通道**不记账**。
 *
 * 【为什么单独放过它】vitest 的 jsdom 环境在 window 上装了自己的 error 处理器，
 * 并把 `window.addEventListener` 换成一个会数"用户有没有自己挂 error"的包装
 * （dist/chunks/index.k8s…js 的 catchWindowErrors）。我们从原型上摘监听器不会
 * 经过那个包装，计数就会与事实脱节 —— 一旦计数停在非零，之后真正的未捕获异常
 * 就不再上报，那比监听器泄漏更难查。而 error 通道不属于"吃掉按键/指针"那一类
 * 残留，不摘没有代价。
 */
function isWindowErrorChannel(target: EventTarget, type: string): boolean {
    if (type !== "error") return false;
    const host = globalThis as { window?: EventTarget };
    return target === (host as unknown as EventTarget) || target === host.window;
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
        if (listener && isDomTarget(this) && !isWindowErrorChannel(this, type)) {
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

/**
 * 摘掉上一个文件遗留的全部 DOM 监听器。
 *
 * 【为什么不再区分"库注册的"】最初一版按调用栈判断来源，只摘 src/ 与测试文件
 * 自己挂的那些 —— 理由是 React 的委托监听器由优化依赖（整个 worker 只求值一次）
 * 挂出，`vi.resetModules()` 动不了它，摘了会让后续文件的 click 静默失灵。
 *
 * 那个判据留下了一个真实漏洞：**Radix 的 DismissableLayer 也是从 node_modules
 * 挂 document keydown 的**。任何一个测试文件只要把菜单 / 对话框留在挂载状态，
 * 它的 Esc 处理器就永远活着 —— 从此这个 worker 里**所有**文件的 Escape 都会
 * 被 `preventDefault()`。实测一路毒到 `midiEscapeOrder`（"什么都没有时不吃
 * 按键"）与 `AppContextMenu`（"Esc 关闭"）这类用例，且换一次 worker 分配就换
 * 一个文件红 —— 正是最难复现的那种失败。
 *
 * 正确的做法不是猜来源，而是**全摘 + 把 React 的已安装标记一并清掉**
 * （见 `forgetReactListeningMarkers`）：监听器与标记是一对，一起重置之后下一个
 * 文件的第一次 render 会重新装一遍，React 的委托能力原样恢复。
 */
function drainListeners(): void {
    const host = globalThis as unknown as ListenerHost;
    const records = host[LISTENERS_KEY];
    if (records?.length) {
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
    forgetReactListeningMarkers();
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

    /*
     * 【document 上的影子属性】`hidden` / `visibilityState` / `readyState` 是
     * jsdom 原型上的 getter，但用例经常直接改写它们（"模拟窗口被遮挡"）。
     * 改写会在 document 上留下一个**自有属性**，盖住 getter 且此后一直有效 ——
     * 后面所有文件都以为页面不可见。清掉影子，getter 自然回来。
     */
    for (const name of ["hidden", "visibilityState", "readyState"] as const) {
        if (Object.getOwnPropertyDescriptor(doc, name)) Reflect.deleteProperty(doc, name);
    }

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
 * 一个**用例**的边界：把本用例新挂的监听器与定时器在它结束时摘掉。
 *
 * 【为什么文件级清理不够】文件级复位只保证"上一个文件"不漏到"下一个文件"。
 * 同一个文件里，用例之间同样会漏：一条用例在 window 上开了拖拽（三个捕获监听），
 * 收尾函数却没被调用，下一条用例派发的 mousemove 就会被**上一条**的拖动一起
 * 处理 —— 它闭包里读的是同一个模块级数组，于是"凭空多出一次写入"。默认顺序下
 * 每条用例恰好先 start 再断言，把它掩盖了；shuffle 换一次种子就变成随机失败。
 *
 * 【为什么用"水位线"而不是全清】`beforeAll` 里注册的监听器必须活过整组用例。
 * 记下进入用例时的记录条数，结束时只摘掉之后新增的那些 —— beforeAll 的部分天然
 * 在水位线之前，不受影响。
 *
 * 【为什么不会误伤】此时文件自己的 `afterEach` 已经跑完（vitest 的 afterEach
 * 按注册逆序执行，setupFiles 的最先注册、最后执行），组件都已卸载、它们自己的
 * 监听器都已自行摘掉；这里收的是"忘了摘"的那部分。
 */
let listenerMark = 0;

/** 由 `setup.ts` 的 `beforeEach` 调用。 */
export function beginIsolationCase(): void {
    listenerMark = (globalThis as unknown as ListenerHost)[LISTENERS_KEY]?.length ?? 0;
}

/** 由 `setup.ts` 的 `afterEach` 调用。 */
export function endIsolationCase(): void {
    const listeners = (globalThis as unknown as ListenerHost)[LISTENERS_KEY];
    let removed = 0;
    if (listeners && listeners.length > listenerMark) {
        const remove = EventTarget.prototype.removeEventListener;
        for (const record of listeners.splice(listenerMark)) {
            removed += 1;
            try {
                remove.call(record.target, record.type, record.listener, record.capture);
            } catch {
                // 目标已失效时忽略。
            }
        }
    }
    /*
     * 摘了监听器就必须把 React 的"这个节点已经装过委托"标记一起清掉，否则
     * 下一条用例渲染到**同一个容器**（很多文件直接 createRoot(document.body)）
     * 时 React 认为委托还在，click 会静默失灵 —— 与文件级清理同一个道理。
     * 只在真的摘过东西时才清，避免给"没摘任何东西"的用例凭空制造重复安装。
     */
    if (removed > 0) forgetReactListeningMarkers();
    /*
     * 【定时器**不**在用例边界清理】有些用例的契约本身就是"下一帧才交还"
     * （`releaseContentExtension` 之类）：回调是这条用例**故意**留下的，
     * 它跑在下一条用例开始之后，清掉就等于把功能删掉。定时器仍然在**文件**
     * 边界清理（见 drainTimers）—— 跨文件泄漏才是要治的病。
     */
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
