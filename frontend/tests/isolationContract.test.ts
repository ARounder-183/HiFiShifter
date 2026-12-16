/*
 * 隔离契约：**`isolate: false` 只有在 `src/test/isolation.ts` 完整时才成立**。
 *
 * 【为什么需要这道门禁】`isolate: false` 是本仓最大的一笔性能交易：一个 worker
 * 依次跑多个测试文件，省掉 815 次 jsdom 环境创建（约 50 s / 全套 35%）。
 * 代价是模块图、mock 注册表、globalThis、DOM、定时器全部跨文件共享。
 * 这笔交易**只在** `src/test/isolation.ts` 把隔离语义逐项重建起来时才成立。
 *
 * 危险之处在于它的失效方式是**静默的**：
 *   - 删掉 `mocker.reset()` → 某些文件开始拿到别的文件注册的假模块，
 *     报错信息是 `No "x" export is defined on the "y" mock`，看起来像业务 bug；
 *   - 删掉 `vi.resetModules()` → 模块级单例带着上一个文件的残留值；
 *   - 删掉 `restoreGlobals` → 被 `Object.defineProperty(window, …)` 改过的
 *     devicePixelRatio / requestAnimationFrame 一直生效；
 *   - 删掉 `drainListeners` → 上一个文件忘摘的 document keydown 继续吃按键；
 *   - 删掉 `resetDom` → `document.body` 里堆着上一个文件的节点。
 * 这些都不会让"删掉的那一刻"变红，而是在之后的某次 CI 里以随机失败出现，
 * 且换个 worker 分配就换一个文件红。所以必须把契约本身钉成断言。
 *
 * 【为什么是静态检查而不是行为测试】行为测试要"制造一次跨文件污染再看它是否
 * 被清掉"，而它自己就会成为新的跨文件污染源；而且一旦某天真漏了，失败信息
 * 会指向测试而不是被删掉的那行代码。静态断言直接指向 `isolation.ts` 的六步，
 * 删除任何一步都会立刻红，且报错文本能直接说出缺的是哪一步。
 *
 * 【为什么放在 tests/】与 `buildGates.test.ts` 同理：它读的是仓库文件而不是
 * 应用代码，且需要 node 的类型面（`node:fs` / `process.cwd()`）。
 */
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, test } from "vitest";

const projectRoot = process.cwd();

function read(relativePath: string): string {
    return readFileSync(join(projectRoot, relativePath), "utf8");
}

/** 去掉注释，避免"注释里提到了某个调用"被当成"代码里有这个调用"。 */
function stripComments(source: string): string {
    return source.replace(/\/\*[\s\S]*?\*\//g, "").replace(/(^|[^:])\/\/.*$/gm, "$1");
}

const config = stripComments(read("vitest.config.ts"));
const setup = stripComments(read("src/test/setup.ts"));
const isolation = stripComments(read("src/test/isolation.ts"));

/** `src/test/isolation.ts` 必须逐项重建的隔离语义。 */
const REQUIRED_RESETS: ReadonlyArray<readonly [string, string]> = [
    ["fake timers", "vi.useRealTimers()"],
    ["stubGlobal", "vi.unstubAllGlobals()"],
    ["stubEnv", "vi.unstubAllEnvs()"],
    ["DOM 监听器", "drainListeners()"],
    ["遗留定时器", "drainTimers()"],
    ["globalThis 描述符", "restoreGlobals(baseline)"],
    ["DOM 与 storage", "resetDom(baseline)"],
    ["mock 注册表", "mocker?.reset?.()"],
    ["模块图", "vi.resetModules()"],
];

describe("隔离契约：isolate: false 的每一分提速都有对应的复位", () => {
    test("vitest 配置确实是「一个 worker 跑多个文件」", () => {
        expect(config).toMatch(/\bisolate:\s*false\b/);
    });

    test("setupFiles 仍然指向那份会做复位的 setup", () => {
        expect(config).toMatch(/setupFiles:\s*\[\s*"\.\/src\/test\/setup\.ts"\s*\]/);
    });

    test("setup.ts 在打任何补丁之前先复位", () => {
        const resetAt = setup.indexOf("resetIsolationState();");
        expect(resetAt).toBeGreaterThanOrEqual(0);
        // act 标志必须在复位之后设置：基线是在 reset 里建立的，先设标志会让它
        // 进入基线、然后在下一个文件被当成"测试漏出来的全局"清掉。
        const actFlagAt = setup.indexOf("IS_REACT_ACT_ENVIRONMENT = true");
        expect(actFlagAt).toBeGreaterThan(resetAt);
    });

    test.each(REQUIRED_RESETS)("%s 的复位没有被删掉", (_label, token) => {
        expect(isolation).toContain(token);
    });

    test("复位顺序：先摘监听器/定时器、还原全局，再清 DOM，最后重置模块图", () => {
        const listenersAt = isolation.indexOf("drainListeners();");
        const timersAt = isolation.indexOf("drainTimers();");
        const restoreAt = isolation.indexOf("restoreGlobals(baseline);");
        const domAt = isolation.indexOf("resetDom(baseline);");
        const modulesAt = isolation.indexOf("resetModulesAndMocks();");
        expect(listenersAt).toBeGreaterThan(-1);
        expect(timersAt).toBeGreaterThan(listenersAt);
        expect(restoreAt).toBeGreaterThan(timersAt);
        expect(domAt).toBeGreaterThan(restoreAt);
        expect(modulesAt).toBeGreaterThan(domAt);
    });

    /*
     * 监听器记账与 React 的「已安装」标记必须成对重置。
     *
     * 【守的是什么】drainListeners 会把**所有** DOM 监听器摘掉（含 Radix 从
     * node_modules 挂的 document keydown —— 那是"一个文件留下菜单，整个 worker
     * 的 Escape 从此失灵"的唯一来源）。而 React 用 `_reactListening<随机后缀>`
     * 这个 expando 判断"这个 document 已经装过委托"，只摘监听器不删标记，下一个
     * 文件的第一次 render 就不会重装，click / focus 会静默失灵。
     *
     * 两件事分开都能通过大部分用例，合在一起才是对的 —— 所以钉在一起。
     */
    test("摘监听器时必须同时清掉 React 的 _reactListening 标记", () => {
        expect(isolation).toContain("_reactListening");
        expect(isolation).toContain("forgetReactListeningMarkers();");
        // 必须在 drainListeners 里调用，而不是别处顺手调一次。
        const drainAt = isolation.indexOf("function drainListeners");
        const callAt = isolation.indexOf("forgetReactListeningMarkers();", drainAt);
        expect(callAt).toBeGreaterThan(drainAt);
    });

    test("用例边界也复位一次监听器（文件级复位管不到同文件内的用例之间）", () => {
        // 一条用例在 window 上开了拖拽却忘了调用收尾函数，它的监听器会活到
        // 下一条用例，把那条用例的 mousemove 也处理一遍 —— 症状是"凭空多出
        // 一次写入"。水位线式清理（beforeAll 里注册的在水位线之前）由
        // setup.ts 的这两个钩子接上。
        expect(setup).toContain("beforeEach(beginIsolationCase)");
        expect(setup).toContain("afterEach(endIsolationCase)");
        expect(isolation).toContain("export function beginIsolationCase");
        expect(isolation).toContain("export function endIsolationCase");
    });

    test("window 的 error 通道不参与记账（vitest 自己数着它）", () => {
        // 从原型上摘监听器不经过 vitest 的 window.addEventListener 包装，
        // 计数会停在非零，之后真正的未捕获异常就不再上报。
        expect(isolation).toContain("isWindowErrorChannel");
    });
});
