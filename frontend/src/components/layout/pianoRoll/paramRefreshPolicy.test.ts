// 刷新策略定向合同：同scope不清掉刚画的线，切参数/轨道不能显示错作用域数据；
// 连续手势不得逐帧强制取数（现场 3~5 fps 的直接原因）。
import { expect, test } from "vitest";
import {
    FORCED_PARAM_REFRESH_MIN_INTERVAL_MS,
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
 * ── 在飞去重 ────────────────────────────────────────────────────────────
 *
 * 【要钉死什么】同一窗口在飞时不得再发；**换窗口必须立刻发** —— 后者是
 * "滚动到别处却还看着上一段曲线"那个缺陷的防线。
 */
test("没有在飞时任何窗口都发", () => {
    expect(shouldIssueParamRequest({ requestedKey: "k1", inFlightKey: null })).toBe(true);
});

test("同一窗口在飞时不再发（回包只认最后一个，前面的全是白烧）", () => {
    expect(shouldIssueParamRequest({ requestedKey: "k1", inFlightKey: "k1" })).toBe(false);
});

test("换窗口必须立刻发，不被在飞的那一个挡住", () => {
    expect(shouldIssueParamRequest({ requestedKey: "k2", inFlightKey: "k1" })).toBe(true);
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
