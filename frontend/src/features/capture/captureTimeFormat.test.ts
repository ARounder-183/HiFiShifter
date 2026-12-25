import { expect, test } from "vitest";

import { formatCaptureElapsed } from "./captureTimeFormat";

test("formatCaptureElapsed renders a fixed mm:ss.t readout", () => {
    expect(formatCaptureElapsed(0)).toBe("00:00.0");
    expect(formatCaptureElapsed(2)).toBe("00:02.0");
    expect(formatCaptureElapsed(59.9)).toBe("00:59.9");
    expect(formatCaptureElapsed(60)).toBe("01:00.0");
    expect(formatCaptureElapsed(1800)).toBe("30:00.0");
    expect(formatCaptureElapsed(3600)).toBe("60:00.0");
    expect(formatCaptureElapsed(6000)).toBe("100:00.0");
});

test("formatCaptureElapsed truncates at tenths instead of carrying 59.999 into 60.0", () => {
    expect(formatCaptureElapsed(59.999)).toBe("00:59.9");
    expect(formatCaptureElapsed(9.999)).toBe("00:09.9");
    expect(formatCaptureElapsed(59.95)).toBe("00:59.9");
});

test("formatCaptureElapsed keeps invalid or negative input at zero", () => {
    expect(formatCaptureElapsed(-1)).toBe("00:00.0");
    expect(formatCaptureElapsed(Number.NaN)).toBe("00:00.0");
    expect(formatCaptureElapsed(Number.POSITIVE_INFINITY)).toBe("00:00.0");
});
