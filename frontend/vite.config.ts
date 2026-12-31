/**
 * Vite 构建配置
 *
 * 支持多入口（多窗口 Tauri 应用）：
 * - index.html → 主窗口
 */

import { resolve } from "node:path";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

/** 本配置文件所在目录；Node 20.11+ 的 ESM 原生写法，避免 __dirname 在 native loader 下告警。 */
const projectRoot = import.meta.dirname;

/**
 * 各构建入口（多窗口 Tauri 应用）。
 *
 * `waveform-test.html` 是开发期波形调试页，**默认不进构建**：多一个 rollup
 * 入口就多一份 dist 产物（并随安装包分发）。仅在以下情况加入：
 * - `vite build --mode development`（开发模式构建，调试用）；
 * - 显式设 `VITE_INCLUDE_TEST_PAGES=1`（例如打包环境里做波形回归验证）。
 *
 * dev server 不受影响：Vite 开发服务器按需服务根目录下的任意 HTML，
 * 不依赖 rollupOptions.input。
 */
/**
 * 扩展入口别名：vite 与 tsconfig.app.json 的唯一事实来源。
 * buildGates 直接导入本常量做一致性比对，避免再解析源码文本。
 */
export const EXTENSION_ALIASES = {
    "@hs/sdk": resolve(projectRoot, "src/sdk/index.ts"),
    "@hs/ui": resolve(projectRoot, "src/ui/index.ts"),
} as const;

function buildInputs(mode: string): Record<string, string> {
    const inputs: Record<string, string> = {
        main: resolve(projectRoot, "index.html"),
        // REAPER原生WebView入口；同一个App，独立app入口不变。
        plugin: resolve(projectRoot, "plugin.html"),
        // 独立窗口（把一个窗体拆到主窗口之外）：见 features/dock/detachedWindow.ts
        detached: resolve(projectRoot, "detached.html"),
    };
    if (mode === "development" || process.env.VITE_INCLUDE_TEST_PAGES === "1") {
        inputs.waveformTest = resolve(projectRoot, "waveform-test.html");
    }
    return inputs;
}

// https://vite.dev/config/
export default defineConfig(({ mode }) => ({
    base: "./",
    // Keep Vite's generated dependency cache with the repository's other local build artifacts.
    cacheDir: resolve(projectRoot, "../temp/frontend-vite-cache"),
    plugins: [react()],
    /*
     * 扩展作者用的入口别名。
     *
     * 应用内部仍用相对路径（既有代码不做大扫除）；这两个别名是给**扩展**用的：
     * 第三方不该写 `../../../features/dock/panelRegistry` 这种路径。
     * 同步在 tsconfig.app.json 的 `paths` 里声明，两处必须一致。
     */
    resolve: {
        alias: EXTENSION_ALIASES,
    },
    build: {
        rollupOptions: {
            input: buildInputs(mode),
            output: {
                // 按库分组 vendor chunk：稳定缓存 + 避免超大主 chunk
                manualChunks(id: string) {
                    if (!id.includes("node_modules")) {
                        return undefined;
                    }
                    if (id.includes("@radix-ui/react-icons")) {
                        return "icons";
                    }
                    if (id.includes("@radix-ui")) {
                        return "radix-ui";
                    }
                    if (id.includes("@tauri-apps")) {
                        return "tauri";
                    }
                    if (
                        id.includes("node_modules/react/") ||
                        id.includes("node_modules/react-dom/") ||
                        id.includes("node_modules/scheduler/")
                    ) {
                        return "react";
                    }
                    if (
                        id.includes("@reduxjs") ||
                        id.includes("react-redux") ||
                        id.includes("/redux/") ||
                        id.includes("/immer/") ||
                        id.includes("use-sync-external-store")
                    ) {
                        return "redux";
                    }
                    return "vendor";
                },
            },
        },
        // Tauri 桌面应用：资源从本地磁盘加载，主窗口 chunk 体积对首屏无网络成本。
        // vendor 已按库拆分（react/redux/radix-ui/icons/tauri）；主 chunk 为应用代码本身。
        chunkSizeWarningLimit: 1000,
        // 不产出 .map：Vite 默认已关闭，这里显式钉住，避免构建机绝对路径
        // 通过 source map 的 sources / sourcesContent 泄漏到发行产物。
        sourcemap: false,
    },
    server: {
        port: 5173,
        strictPort: true,
        watch: {
            // 避免监听过多文件
            ignored: ["**/node_modules/**", "**/dist/**"],
        },
    },
    // `clearScreen` 只控制 Vite 是否在启动时清掉终端屏。Tauri 的 dev 控制台
    // 混排 Rust 侧日志与 Vite 输出，清屏会把已打出的日志一起抹掉。
    clearScreen: false,
}));
