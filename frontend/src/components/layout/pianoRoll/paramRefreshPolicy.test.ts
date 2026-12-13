// 刷新策略定向合同：同scope不清掉刚画的线，切参数/轨道不能显示错作用域数据；
// 连续手势不得逐帧强制取数（现场 3~5 fps 的直接原因）。
import { expect, test } from "vitest";
import {
    FORCED_PARAM_REFRESH_MIN_INTERVAL_MS,
    PARAM_REFETCH_SETTLE_MS,
    shouldAcceptParamPayload,
    shouldClearParamRefresh,
    shouldIssueParamRequest,
    shouldStartForcedParamRefresh,
} from "./paramRefreshPolicy";

test("同scope刷新保留可见曲线", () => {
    expect(shouldClearParamRefresh(false)).toBe(false);
});
test("切参数或轨道必须清掉旧scope曲线", () => {
    expect(shouldClearParamRefresh(true)).toBe(true);
});

test("同窗口空回包保留旧曲线", () => {
    expect(
        shouldAcceptParamPayload({
            hasValues: false,
            requestedKey: "v2|root|pitch|0|100|1",
            previousKey: "v2|root|pitch|0|100|1",
            previousHasValues: true,
        }),
    ).toBe(false);
});

test("不同窗口空回包必须接受，避免旧窗口曲线留在新坐标上", () => {
    expect(
        shouldAcceptParamPayload({
            hasValues: false,
            requestedKey: "v2|root|pitch|200|100|1",
            previousKey: "v2|root|pitch|0|100|1",
            previousHasValues: true,
        }),
    ).toBe(true);
});

/*
 * ── 强制刷新节流 ─────────────────────────────────────────────────────────
 *
 * 【要钉死什么】`paramsEpoch` 逐帧前进时，强制刷新必须被合并成 ≈8 Hz，而
 * **一次离散编辑**必须仍然是立即刷新。两条一起才是"既不卡也不迟钝"。
 */
test("从未刷新过时立刻刷新（首次取数不能被节流吃掉）", () => {
    expect(shouldStartForcedParamRefresh({ nowMs: 1_000, lastStartedAtMs: 0 })).toBe(true);
    expect(shouldStartForcedParamRefresh({ nowMs: 1_000, lastStartedAtMs: Number.NaN })).toBe(true);
});

test("间隔内的连续触发被合并（逐帧 paramsEpoch 不再逐帧取数）", () => {
    const first = 1_000;
    expect(shouldStartForcedParamRefresh({ nowMs: first + 1, lastStartedAtMs: first })).toBe(false);
    expect(
        shouldStartForcedParamRefresh({
            nowMs: first + FORCED_PARAM_REFRESH_MIN_INTERVAL_MS - 1,
            lastStartedAtMs: first,
        }),
    ).toBe(false);
    expect(
        shouldStartForcedParamRefresh({
            nowMs: first + FORCED_PARAM_REFRESH_MIN_INTERVAL_MS,
            lastStartedAtMs: first,
        }),
    ).toBe(true);
});

test("离散编辑（间隔远大于窗口）仍然是立即刷新", () => {
    expect(shouldStartForcedParamRefresh({ nowMs: 10_000, lastStartedAtMs: 1_000 })).toBe(true);
});

test("间隔下限可以显式覆盖，非法值回退常量", () => {
    expect(
        shouldStartForcedParamRefresh({
            nowMs: 1_010,
            lastStartedAtMs: 1_000,
            minIntervalMs: 10,
        }),
    ).toBe(true);
    expect(
        shouldStartForcedParamRefresh({
            nowMs: 1_001,
            lastStartedAtMs: 1_000,
            minIntervalMs: Number.NaN,
        }),
    ).toBe(false);
});

/*
 * ── 在飞单飞（同一作用域）────────────────────────────────────────────────
 *
 * 【要钉死什么】同一个作用域只允许一个在途请求：手势里每一步都换窗口，若每步
 * 都发一次，新请求会作废在飞的那一份（`fetchReqIdRef` 仲裁）—— 结果是**没有任何
 * 一份能落地**，曲线停在旧窗口上不动，后端被一串互相作废的请求打满。
 * 换作用域是另一件事：那一段旧回包已经无意义，必须立刻发。
 */
test("没有在飞时立刻发", () => {
    expect(shouldIssueParamRequest({ requestedScope: "root|pitch", inFlightScope: null })).toBe(
        true,
    );
});

test("同作用域在飞时不再发 —— 哪怕窗口已经换了（换窗口不是新事实）", () => {
    expect(
        shouldIssueParamRequest({ requestedScope: "root|pitch", inFlightScope: "root|pitch" }),
    ).toBe(false);
});

test("换作用域必须立刻发，不被别的作用域在飞的那一份挡住", () => {
    expect(
        shouldIssueParamRequest({ requestedScope: "root|dyn", inFlightScope: "root|pitch" }),
    ).toBe(true);
});

test("尾随补取的静默期比一帧长、比可察觉的延迟短", () => {
    expect(PARAM_REFETCH_SETTLE_MS).toBeGreaterThan(16);
    expect(PARAM_REFETCH_SETTLE_MS).toBeLessThan(100);
});

test("首次加载与已有值回包都接受", () => {
    expect(
        shouldAcceptParamPayload({
            hasValues: false,
            requestedKey: "v2|root|pitch|0|100|1",
            previousKey: null,
            previousHasValues: false,
        }),
    ).toBe(true);
    expect(
        shouldAcceptParamPayload({
            hasValues: true,
            requestedKey: "v2|root|pitch|0|100|1",
            previousKey: "v2|root|pitch|0|100|1",
            previousHasValues: true,
        }),
    ).toBe(true);
});
