/**
 * 网格绘制偏移：**React 数据重绘也必须取总线快照**（= live.scrollLeftPx）。
 *
 * 【这条钉的是什么】旧实现把 React 的量化锚点当绘制偏移传给 `BackgroundGrid`。
 * 缩放时数据依赖（ticks / contentWidth）变化触发重绘，网格于是画在滞后的偏移上，
 * 而帧提交器按投影去重后不会再纠正 —— 用户看到网格"先跳到错误偏移再被纠偏"。
 */
import { describe, expect, it } from "vitest";

import { resolveGridDrawViewport } from "../timeline/gridDrawViewport";

describe("MIDI 网格偏移", () => {
    it("有总线时忽略量化 props，取 live 偏移", () => {
        const live = { scrollLeftPx: 1234.5, scrollTopPx: 12 };
        const resolved = resolveGridDrawViewport({
            busAxis: live,
            // 量化锚点（256px 步长）与 live 差 100+ px —— 它绝不能被用来绘制。
            propScrollLeftPx: 1024,
            propViewportTopPx: 0,
        });
        expect(resolved.scrollLeftPx).toBe(live.scrollLeftPx);
        expect(resolved.scrollTopPx).toBe(live.scrollTopPx);
    });
});
