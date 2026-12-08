/**
 * Vitest 全局环境补丁。
 *
 * 【为什么集中在这里】此前只有部分 jsdom 测试文件各自设置 IS_REACT_ACT_ENVIRONMENT；
 * 漏掉的文件会打印上千条 act(...) 告警，真实错误被淹没。jsdom 的 canvas getContext
 * 未实现也是同一类噪声：当前行为本来就是返回 null，只是每次调用都往 stderr 打一行
 * Not implemented。
 *
 * 这里只补齐测试环境缺口，不改变生产行为：
 * - act 标志是 React 官方要求的测试环境声明；
 * - canvas 返回 null 与 jsdom 现状一致，只是不再打印噪声。
 *
 * 【为什么第一件事是 resetIsolationState()】本仓用 `isolate: false` 跑 vitest
 * （一个 worker 依次跑多个测试文件，省掉每个文件重建 jsdom 的开销）。代价是
 * 模块图、mock 注册表、globalThis、DOM、定时器全部跨文件共享 —— 由
 * `./isolation` 在每个文件开始前统一复原，把隔离语义显式重建出来。
 * 该调用在 `isolate: true` 下是幂等的无操作。
 */
import { resetIsolationState } from "./isolation";

// 先立基线再打补丁：这样 IS_REACT_ACT_ENVIRONMENT 会进入全局基线，不会在
// 下一个文件的清扫里被当成"测试漏出来的全局"删掉。
resetIsolationState();

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

if (typeof HTMLCanvasElement !== "undefined") {
    HTMLCanvasElement.prototype.getContext = (() =>
        null) as typeof HTMLCanvasElement.prototype.getContext;
}
