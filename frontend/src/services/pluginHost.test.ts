// 插件通信回归：覆盖真实bridge的实例隔离、错误、取消和超时，不模拟编辑成功。
import { afterEach, describe, expect, it, vi } from "vitest";
import {
    commandTimeoutMs,
    createPluginHost,
    DEFAULT_COMMAND_TIMEOUT_MS,
    PLUGIN_ACTIVE_REQUEST_LIMIT,
    PLUGIN_BACKGROUND_REQUEST_LIMIT,
    type WebViewMessagePort,
} from "./pluginHost";

/** 只替代原生WebView边界；Promise关联、事件与生命周期全部执行生产bridge。 */
function nativePort() {
    const listeners = new Set<(event: { data: unknown }) => void>();
    const sent: Record<string, unknown>[] = [];
    const port: WebViewMessagePort = {
        postMessage(message) {
            sent.push(message as Record<string, unknown>);
        },
        addEventListener(_name, listener) {
            listeners.add(listener);
        },
        removeEventListener(_name, listener) {
            listeners.delete(listener);
        },
    };
    return { port, sent, deliver: (data: unknown) => listeners.forEach((fn) => fn({ data })) };
}

afterEach(() => vi.useRealTimers());

describe("plugin host protocol", () => {
    it("existing invoke mapping reaches plugin without pretending to be Tauri", async () => {
        vi.resetModules();
        const native = nativePort();
        const lifecycle = new Set<() => void>();
        vi.stubGlobal("window", {
            __HFS_PLUGIN_BOOTSTRAP__: { version: 1, viewId: "mapped-view" },
            chrome: { webview: native.port },
            addEventListener: (_name: string, fn: () => void) => lifecycle.add(fn),
        });
        try {
            const { invoke } = await import("./invoke");
            const response = invoke("set_transport", 1.5, undefined);
            expect(native.sent[0]).toEqual({
                version: 1,
                viewId: "mapped-view",
                id: 1,
                command: "set_transport",
                args: { playheadSec: 1.5 },
            });
            native.deliver({
                version: 1,
                viewId: "mapped-view",
                id: 1,
                ok: true,
                value: { ok: true },
            });
            await expect(response).resolves.toEqual({ ok: true });
        } finally {
            lifecycle.forEach((close) => close());
            vi.unstubAllGlobals();
        }
    });
    it("resolves only the matching view and request", async () => {
        const native = nativePort();
        const host = createPluginHost(native.port, { version: 1, viewId: "view-a" });
        const response = host.invoke("set_transport", { playheadSec: 1.25 });
        expect(native.sent[0]).toEqual({
            version: 1,
            viewId: "view-a",
            id: 1,
            command: "set_transport",
            args: { playheadSec: 1.25 },
        });
        let settled = false;
        void response.then(() => {
            settled = true;
        });
        native.deliver({ version: 1, viewId: "view-b", id: 1, ok: true, value: "wrong" });
        native.deliver({ version: 2, viewId: "view-a", id: 1, ok: true, value: "wrong" });
        await Promise.resolve();
        expect(settled).toBe(false);
        native.deliver({ version: 1, viewId: "view-a", id: 1, ok: true, value: { ok: true } });
        await expect(response).resolves.toEqual({ ok: true });
        host.dispose();
    });

    it("rejects native failure and timeout, freeing request slots", async () => {
        vi.useFakeTimers();
        const native = nativePort();
        const host = createPluginHost(native.port, { version: 1, viewId: "a" });
        const failed = expect(host.invoke("write_curve")).rejects.toThrow("host model changed");
        native.deliver({ version: 1, viewId: "a", id: 1, ok: false, error: "host model changed" });
        await failed;
        const timed = expect(host.invoke("slow")).rejects.toThrow("timed out");
        await vi.advanceTimersByTimeAsync(30_000);
        await timed;
        const next = host.invoke("ping");
        native.deliver({ version: 1, viewId: "a", id: 3, ok: true, value: 42 });
        await expect(next).resolves.toBe(42);
        host.dispose();
    });

    it("close cancels pending calls and never sends further commands", async () => {
        const native = nativePort();
        const host = createPluginHost(native.port, { version: 1, viewId: "a" });
        const pending = expect(host.invoke("pending")).rejects.toThrow("closed");
        host.dispose();
        host.dispose();
        await pending;
        await expect(host.invoke("after_close")).rejects.toThrow("closed");
        expect(native.sent).toHaveLength(1);
    });

    it("events are view-local and unlisten removes the handler", async () => {
        const native = nativePort();
        const host = createPluginHost(native.port, { version: 1, viewId: "a" });
        const received: unknown[] = [];
        const off = await host.listen("pitch", (event) => received.push(event.payload));
        native.deliver({ version: 1, viewId: "b", event: "pitch", payload: [99] });
        native.deliver({ version: 1, viewId: "a", event: "pitch", payload: [60] });
        off();
        native.deliver({ version: 1, viewId: "a", event: "pitch", payload: [70] });
        expect(received).toEqual([[60]]);
        host.dispose();
    });

    it("bounds unfinished requests and propagates native send errors", async () => {
        const native = nativePort();
        const host = createPluginHost(native.port, { version: 1, viewId: "a" });
        const pending = Array.from({ length: 512 }, () => host.invoke("slow").catch(String));
        await expect(host.invoke("overflow")).rejects.toThrow("Too many");
        expect(native.sent).toHaveLength(PLUGIN_ACTIVE_REQUEST_LIMIT);
        host.dispose();
        await Promise.all(pending);
        native.port.postMessage = () => {
            throw new Error("native gone");
        };
        const broken = createPluginHost(native.port, { version: 1, viewId: "b" });
        await expect(broken.invoke("ping")).rejects.toThrow("native gone");
        broken.dispose();
    });

    it("keeps a waveform burst below native capacity and prioritizes the timeline", async () => {
        const native = nativePort();
        const host = createPluginHost(native.port, { version: 1, viewId: "burst" });
        const waves = Array.from({ length: 100 }, (_, clip) =>
            host.invoke("get_waveform_mipmap_binary", { clip }).catch(String),
        );
        expect(native.sent).toHaveLength(PLUGIN_BACKGROUND_REQUEST_LIMIT);
        const timeline = host.invoke("get_timeline_state");
        expect(native.sent.at(-1)?.command).toBe("get_timeline_state");
        native.deliver({
            version: 1,
            viewId: "burst",
            id: native.sent.at(-1)!.id,
            ok: true,
            value: { clips: [] },
        });
        await expect(timeline).resolves.toEqual({ clips: [] });
        host.dispose();
        await Promise.all(waves);
    });

    it("starts request timeouts only when queued work reaches the native port", async () => {
        vi.useFakeTimers();
        const native = nativePort();
        const host = createPluginHost(native.port, { version: 1, viewId: "queued" });
        const slow = Array.from({ length: PLUGIN_ACTIVE_REQUEST_LIMIT }, () =>
            host.invoke("analyze_clip_syllables").catch(String),
        );
        const next = host.invoke("get_timeline_state");
        await vi.advanceTimersByTimeAsync(DEFAULT_COMMAND_TIMEOUT_MS + 1);
        expect(native.sent).toHaveLength(PLUGIN_ACTIVE_REQUEST_LIMIT);
        native.deliver({ version: 1, viewId: "queued", id: native.sent[0].id, ok: true, value: 1 });
        const posted = native.sent.at(-1)!;
        expect(posted.command).toBe("get_timeline_state");
        native.deliver({ version: 1, viewId: "queued", id: posted.id, ok: true, value: 2 });
        await expect(next).resolves.toBe(2);
        host.dispose();
        await Promise.all(slow);
    });
});

/**
 * 长命令必须拿到比默认值更宽的等待预算。
 *
 * 【为什么钉住】`run_vocoder_benchmark` 实测跑 134 秒，而桥接层曾对**所有**命令
 * 写死 30 秒：前端在第 30 秒 reject，后端继续跑完并把回执丢在地上 —— 用户看到
 * "Backend invoke failed: plugin:run_vocoder_benchmark"，日志里却只有一份正常结果。
 */
describe("command timeouts", () => {
    it("gives the vocoder benchmark room to finish", () => {
        expect(commandTimeoutMs("run_vocoder_benchmark")).toBeGreaterThanOrEqual(10 * 60_000);
        // 134 s 的实测值必须落在预算内，且留出足够的余量给更慢的机器。
        expect(commandTimeoutMs("run_vocoder_benchmark")).toBeGreaterThan(134_000 * 2);
        // 诊断包要读最多两份 32 MB 日志并 deflate，远超默认 30 s。
        expect(commandTimeoutMs("export_diagnostics")).toBeGreaterThanOrEqual(5 * 60_000);
    });

    it("keeps the default budget for ordinary commands", () => {
        expect(commandTimeoutMs("set_clip_state")).toBe(DEFAULT_COMMAND_TIMEOUT_MS);
        expect(commandTimeoutMs("get_timeline_state")).toBe(DEFAULT_COMMAND_TIMEOUT_MS);
    });

    it("allows a single progress-reporting GAME job to finish without timing out the batch", () => {
        expect(commandTimeoutMs("analyze_clip_syllables")).toBe(15 * 60_000);
        expect(commandTimeoutMs("export_pitch_to_midi")).toBe(15 * 60_000);
        expect(commandTimeoutMs("get_syllable_analysis_progress")).toBe(DEFAULT_COMMAND_TIMEOUT_MS);
    });

    it("gives the plugin-reachable export family room to render offline", () => {
        // canExportAudio 在插件里放行的三条导出命令共用播放的渲染数学，
        // 大工程整段渲染远超默认 30 s（回归：此前 30 s 就 reject，回执被丢弃）。
        expect(commandTimeoutMs("export_audio_advanced")).toBe(15 * 60_000);
        expect(commandTimeoutMs("quick_export_selected_clips")).toBe(15 * 60_000);
        expect(commandTimeoutMs("save_synthesized")).toBe(15 * 60_000);
    });

    it("gives the silence detection lane room to scan whole clips", () => {
        expect(commandTimeoutMs("analyze_clip_silence")).toBe(5 * 60_000);
        expect(commandTimeoutMs("remove_clip_silence")).toBe(5 * 60_000);
    });
});
