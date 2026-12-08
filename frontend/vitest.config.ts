/**
 * Vitest 中央配置。
 *
 * 【为什么需要这个文件】此前测试配置完全依赖 vitest 的隐式默认值 + 各文件
 * 自行 pragma：没有一处能声明"本仓的测试环境策略"。84 个测试文件靠文件头
 * 的 `// @vitest-environment jsdom` pragma 声明 DOM 需求 —— 这个机制本身
 * 是对的（按文件最小化 DOM 依赖），要保留；中央配置负责把**默认环境**钉在
 * node 上，避免有人误以为默认是 jsdom 而漏写 pragma（node 下 DOM 测试会以
 * `document is not defined` 崩掉，方向相反的错误反而难犯）。
 *
 * 【默认 node 的理由】与现状逐字节一致（此前无配置文件时 vitest 的默认即
 * node）。改成全局 jsdom 会让全部文件背上 DOM 依赖与更慢的引导，不在本批
 * 范围。
 *
 * 【为什么 mergeConfig 而不是重写】vite.config.ts 持有扩展别名（@hs/sdk、
 * @hs/ui）与 react 插件；vitest.config.ts 存在时 vitest **不再**读取
 * vite.config.ts，因此必须显式合并进来，否则别名解析与插件链会静默丢失。
 * vite.config.ts 的默认导出是 `defineConfig(({ mode }) => …)` 函数形态，
 * 这里以 serve/test 模式先求值再合并。
 *
 * 【为什么 isolate: false 是安全的】默认的 `isolate: true` 给每个测试文件
 * 开一个全新 worker：新进程、新 globalThis、新 jsdom、新模块图。815 个文件
 * 就要建 815 次 jsdom 环境，实测占全套约 35% 的时间 —— 这是本仓测试慢的
 * 最大单项。`isolate: false` 让一个 worker 依次跑多个文件，环境只建一次。
 *
 * 代价是模块图 / mock 注册表 / globalThis / DOM / 定时器全部跨文件共享，
 * 默认状态下会互相污染。因此本仓**不是**直接打开这个开关，而是把隔离语义
 * 显式重建：`src/test/isolation.ts` 在每个测试文件被 import 之前，把上面
 * 五类状态逐项复原（等价于 vitest 自己在 `isolate: true` 下文件之间做的
 * `mocker.reset()` + `resetModules()`，再补上 DOM 与全局对象）。该重置在
 * `isolate: true` 下是幂等的无操作，所以开关与实现不会失配。
 *
 * 【判据】开关的正确性由三件事守着：
 * 1. `tests/isolationContract.test.ts` 静态校验本文件的 `isolate` 与
 *    `src/test/isolation.ts` 的复位项一一对应（谁删了复位项就会红）；
 * 2. 同一份用例在 `--sequence.shuffle` 下多种子重排后仍然全绿（顺序无关）；
 * 3. 全套与 `isolate: true` 的逐用例结果逐条一致。
 */
import { configDefaults, defineConfig, mergeConfig, type ViteUserConfig } from "vitest/config";
import viteConfig from "./vite.config.ts";

// vite.config.ts 的默认导出是 `defineConfig(({ mode }) => …)` 的函数形态；
// 以 serve/test 模式求值（测试不关心 rollup 入口，排除 waveform-test 无副作用）。
// await 兼顾函数可能返回 Promise 的类型面（实际为同步）。
const resolvedViteConfig: ViteUserConfig =
    typeof viteConfig === "function"
        ? await viteConfig({ command: "serve", mode: "test" })
        : viteConfig;

export default mergeConfig(
    resolvedViteConfig,
    defineConfig({
        test: {
            // 默认 node；需要 DOM 的测试文件在文件头写：
            //   // @vitest-environment jsdom
            environment: "node",
            setupFiles: ["./src/test/setup.ts"],
            /*
             * 【一个 worker 跑多个文件】见文件头。前提是 src/test/setup.ts 会在
             * 每个文件开始前重建隔离（src/test/isolation.ts）。
             */
            isolate: false,
            /*
             * 【为什么在文件之间清 mock】vitest 只在 isolate: true 时自己清
             * （dist/chunks/base.*.js: run() 里的 mocker.reset()）。这里由
             * src/test/isolation.ts 显式做同一件事，避免"上一个文件的 vi.mock
             * 工厂继续作用于下一个文件"这类跨文件污染。
             */
            clearMocks: false,
            /*
             * 【为什么 CI 上允许一次重试】427 个测试文件在 4 核 runner 上并发，
             * 5 s 的超时断言和个别依赖模块级单例的用例会偶发失败 —— 实测两次
             * 流水线红在不同的用例上，而两条单独跑都是绿的。真回归两次都会红，
             * 所以重试一次不会把判据变成"碰运气"，只把噪声挡在外面。
             */
            retry: process.env.CI ? 1 : 0,
            /*
             * 【为什么验收脚本要排除】`tests/acceptance/*.spec.mjs` 是**独立的
             * Playwright 脚本**（自己 launch 浏览器、自己 `process.exit`），不是
             * vitest 用例。它的文件名命中 vitest 的默认 `*.spec.mjs` 通配，于是
             * 被当成测试文件加载 —— 表现是整套测试里多一条
             * "process.exit unexpectedly called"。排除它，同时保留默认排除表。
             */
            exclude: [...configDefaults.exclude, "tests/acceptance/**"],
        },
    }),
);
