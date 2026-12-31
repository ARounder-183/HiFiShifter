/**
 * 来源 A/B 旁通的状态机（M-18）。
 *
 * 三条契约：设置会通知订阅者、重复设置不重复通知、复位清空订阅者。
 */
import { afterEach, describe, expect, it, vi } from "vitest";

import {
    isSourceBypassed,
    resetSourceBypassForTests,
    setSourceBypassed,
    subscribeSourceBypass,
} from "./sourceBypass";

afterEach(() => resetSourceBypassForTests());

describe("sourceBypass", () => {
    it("默认不旁通", () => {
        expect(isSourceBypassed()).toBe(false);
    });

    it("设置会通知订阅者，重复设置不重复通知", () => {
        const listener = vi.fn();
        subscribeSourceBypass(listener);
        setSourceBypassed(true);
        expect(isSourceBypassed()).toBe(true);
        expect(listener).toHaveBeenCalledTimes(1);
        setSourceBypassed(true);
        expect(listener).toHaveBeenCalledTimes(1);
        setSourceBypassed(false);
        expect(listener).toHaveBeenCalledTimes(2);
    });

    it("取消订阅后不再收到通知", () => {
        const listener = vi.fn();
        const unsubscribe = subscribeSourceBypass(listener);
        unsubscribe();
        setSourceBypassed(true);
        expect(listener).not.toHaveBeenCalled();
    });
});
