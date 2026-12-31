/*
 * 设计系统完整性门禁。
 *
 * 【为什么需要这一组】前几轮反复出现同一个失败模式：**建了原语，没接消费者**。
 * 曾经 20 个值导出零真实消费者，而它们要消除的重复一处未动 —— 于是每件事都有
 * 两套看起来都"官方"的写法，一致性净下降。
 *
 * 【为什么第一版门禁没拦住】它断言的是**文本事实**（名字在文件里出现过、旧写法
 * 没出现过），而不是**结构事实**（真的 import 并渲染了、真的没有别的写法）。
 * 文本事实能被注释、字符串、变体拼写绕过 —— 实测第一版把注释里的提及也算作
 * 消费者，并且只检查 barrel 导出，约 12 个导出对它是隐形的。
 *
 * 因此本文件：
 *   1. 消费者检查只看 **import 语句**（结构化），不再看整文件文本；
 *   2. 匹配前先**剥离注释与字符串**，再做跨行匹配；
 *   3. 断言"抽象层不能空转"（采用率下限 + 棘轮）。
 */
import { existsSync, readFileSync, readdirSync, statSync } from "node:fs";
import { join } from "node:path";
import * as ts from "typescript";
import { describe, expect, test } from "vitest";

const UI_DIR = join("src", "ui");
const SDK_BARREL = join("src", "sdk", "index.ts");

/**
 * 允许"暂时没有内部消费者"的导出。每条都必须写明理由。
 * 这份清单是**已审计的记录**，不是静音开关。
 */
const NO_CONSUMER_ALLOWED: Record<string, string> = {
    AppButton:
        "由 AppDialog 的页脚使用 —— 42 个对话框都经由它渲染按钮，属于壳内部件。" +
        "门禁只在 src/ui 之外找消费者，因此看不到这一层。",
};

/**
 * 允许使用 Tailwind 固定调色板的文件。每条都必须写明理由。
 * 与 `NO_CONSUMER_ALLOWED` 同一约定：这是**已审计的记录**，不是静音开关。
 *
 * 允许的都是"色相即语义"的域内表面 —— 颜色在这里表达类别（文件类型、电平档位），
 * 而不是主题角色，因此**必须**固定，不能跟随用户的强调色。
 */
/**
 * 允许直接使用 Radix 内部调色板变量的文件（见"不得使用 Radix 内部调色板变量"）。
 * 与 `PALETTE_ALLOWED` 同一约定：每条都要写明理由，且是**已审计的记录**。
 */
const RADIX_VAR_ALLOWED: Record<string, string> = {
    [join("src", "components", "layout", "pianoRoll", "panel", "ParamToolbar.tsx")]:
        "设备像素分隔线：`--gray-8` 是唯一与画布 1 设备像素对齐的灰阶，改用语义令牌会与" +
        "画布内容脱节（该行有就地注释说明）。",
};

const PALETTE_ALLOWED: Record<string, string> = {
    [join("src", "components", "layout", "FileBrowserPanel.tsx")]:
        "文件类型图标：色相即类型标识（文件夹 / 视频 / 音频 / 工程），不随主题变化。",
    [join("src", "components", "layout", "timeline", "TrackList.tsx")]:
        "电平表：色相即电平档位（削顶 / 过载 / 偏高 / 正常），必须固定，否则读数失去意义。",
    // 下面两条与 `FileBrowserPanel.tsx` 同一理由：它们就是那套"色相即文件类型"
    // 的图标与行样式的实现处（图标组件与行组件从面板里拆出来后各占一个文件）。
    // 这两条是**修好本规则后才被发现的既有违规** —— 规则此前因剥掉字符串而永远
    // 匹配不到类名，所以它们从未被登记过（见规则内的说明）。
    [join("src", "components", "layout", "fileBrowser", "fileIcons.tsx")]:
        "文件类型图标：色相即类型标识（文件夹 / 视频 / 音频 / 工程），与 FileBrowserPanel 同源。",
    [join("src", "components", "layout", "fileBrowser", "FileEntryRow.tsx")]:
        "工程文件名高亮：色相即类型标识（工程文件用暖色），与同目录的文件类型图标同源。",
};

function walk(dir: string, out: string[] = []): string[] {
    for (const entry of readdirSync(dir)) {
        const full = join(dir, entry);
        if (statSync(full).isDirectory()) {
            if (entry !== "node_modules") walk(full, out);
        } else if (/\.tsx?$/.test(entry)) {
            out.push(full);
        }
    }
    return out;
}

/*
 * ── 进程内缓存 ────────────────────────────────────────────────────────────
 *
 * 【为什么本文件必须缓存】这里是 48 条"门禁"，几乎每一条都要扫一遍 `src/`
 * （约 800 个文件）并**逐字符**剥注释与字符串。不缓存时一次运行要做几万次
 * `readFileSync`、几十兆字符的字符级扫描 —— 单跑本文件 7 秒，满载时 20 秒以上，
 * 占全套的十分之一。而它读的东西在一次运行里一个字节都不会变：源码不会在测试
 * 运行期间被改写。
 *
 * 三张表分别缓存「文件内容」「目录遍历结果」「剥过注释的文本」。键都是路径或
 * 原文，所以不会因为调用顺序不同而给出不同答案。
 */
const sourceTextCache = new Map<string, string>();
const walkCache = new Map<string, string[]>();
const stripCache = new Map<string, string>();

/** 读一个源文件（同一路径只真正读一次）。 */
function readSource(path: string, encoding: "utf8"): string {
    const hit = sourceTextCache.get(path);
    if (hit !== undefined) return hit;
    const text = readFileSync(path, encoding);
    sourceTextCache.set(path, text);
    return text;
}

/** 目录遍历结果（同一目录只真正遍历一次）。 */
function walkCached(dir: string): string[] {
    const hit = walkCache.get(dir);
    if (hit) return hit;
    const files = walk(dir);
    walkCache.set(dir, files);
    return files;
}

/** 剥注释 / 字符串（同一份原文只真正扫一次）。 */
function stripCached(source: string, keepStrings = false): string {
    const key = (keepStrings ? "1" : "0") + source;
    const hit = stripCache.get(key);
    if (hit !== undefined) return hit;
    const stripped = stripCommentsAndStringsUncached(source, keepStrings);
    stripCache.set(key, stripped);
    return stripped;
}

/** 非测试、非设计系统自身、非纯转发 barrel 的源文件。 */
function consumerFiles(): string[] {
    return walkCached("src").filter(
        (file) =>
            !file.startsWith(UI_DIR) &&
            file !== SDK_BARREL &&
            !/\.test\.tsx?$/.test(file) &&
            !/\.bench\.ts$/.test(file),
    );
}

/**
 * 采用率门禁的扫描范围：`src/ui` 之外、非测试的全部源文件，可按扩展名筛选。
 *
 * 与 `consumerFiles()` 的区别只在扩展名可控 —— 采用率要连 `.css` 一起看，
 * 因为"横条多高"这类取值在样式表里同样能被绕开。
 */
function sourceFiles(re: RegExp): string[] {
    const files: string[] = [];
    const visit = (dir: string): void => {
        for (const entry of readdirSync(dir)) {
            const full = join(dir, entry);
            if (statSync(full).isDirectory()) {
                if (entry !== "node_modules") visit(full);
                continue;
            }
            if (full.startsWith(UI_DIR)) continue;
            if (/\.(test|bench)\.tsx?$/.test(entry)) continue;
            if (re.test(entry)) files.push(full);
        }
    };
    visit("src");
    return files;
}

/**
 * 剥离注释与字符串字面量。
 *
 * 这一步是门禁可信的前提：`// 旧写法用 window.alert(...)` 这类说明性文字
 * 不应被当成真实调用，而 `"<input type=\"checkbox\">"` 这类字符串同理。
 */
function stripCommentsAndStringsUncached(source: string, keepStrings = false): string {
    let out = "";
    let i = 0;
    let state: "code" | "line" | "block" | "single" | "double" | "template" = "code";
    while (i < source.length) {
        const ch = source[i];
        const next = source[i + 1];
        if (state === "code") {
            if (ch === "/" && next === "/") {
                state = "line";
                i += 2;
                continue;
            }
            if (ch === "/" && next === "*") {
                state = "block";
                i += 2;
                continue;
            }
            if (ch === '"') {
                state = "double";
                if (keepStrings) out += ch;
                i += 1;
                continue;
            }
            if (ch === "'") {
                state = "single";
                if (keepStrings) out += ch;
                i += 1;
                continue;
            }
            if (ch === "`") {
                state = "template";
                if (keepStrings) out += ch;
                i += 1;
                continue;
            }
            out += ch;
            i += 1;
            continue;
        }
        if (state === "line") {
            if (ch === "\n") {
                state = "code";
                out += ch;
            }
            i += 1;
            continue;
        }
        if (state === "block") {
            if (ch === "*" && next === "/") {
                state = "code";
                i += 2;
                continue;
            }
            if (ch === "\n") out += ch; // 保留行号
            i += 1;
            continue;
        }
        // 字符串内：保留换行以维持行号；`keepStrings` 时原样保留（类名等字面量在字符串里）
        if (keepStrings) {
            out += ch;
            i += 1;
            if (ch === "\\") {
                if (i < source.length) out += source[i];
                i += 1;
                continue;
            }
            if (
                (state === "double" && ch === '"') ||
                (state === "single" && ch === "'") ||
                (state === "template" && ch === "`")
            ) {
                state = "code";
            }
            continue;
        }
        if (ch === "\\") {
            i += 2;
            continue;
        }
        if ((state === "double" && ch === '"') || (state === "single" && ch === "'")) {
            state = "code";
            i += 1;
            continue;
        }
        if (state === "template" && ch === "`") {
            state = "code";
            i += 1;
            continue;
        }
        if (ch === "\n") out += ch;
        i += 1;
    }
    return out;
}

/** 样式表路径（颜色令牌与主题作用域的唯一真值源）。 */
const TOKEN_CSS = join("src", "index.css");

/** 样式表里的一个规则块（`选择器 { 体 }`；`context` 为祖先选择器链，便于报错定位）。 */
interface CssBlock {
    readonly selector: string;
    readonly context: string;
    readonly body: string;
}

/**
 * 把样式表切成规则块（已剔除注释）。
 *
 * 【为什么需要】颜色令牌的**求值作用域**是结构事实，只有解析出"某条声明写在哪个
 * 选择器里"才能断言它 —— 正则扫全文做不到这件事。
 *
 * 特殊说明：`index.css` 里没有 `@media` / `@supports`（本函数仍按栈处理嵌套，
 * 因此将来加了也能正确给出祖先链）。
 */
function cssBlocks(source: string): CssBlock[] {
    const css = source.replace(/\/\*[\s\S]*?\*\//g, "");
    const blocks: CssBlock[] = [];
    const open: { selector: string; bodyStart: number; chain: string }[] = [];
    let selectorStart = 0;
    for (let i = 0; i < css.length; i += 1) {
        const ch = css[i];
        if (ch === "{") {
            const raw = css.slice(selectorStart, i);
            // 只取"上一个块/语句之后"的文本：`@tailwind …;` 这类语句与空行不属于选择器。
            const tail = raw.slice(Math.max(raw.lastIndexOf("}"), raw.lastIndexOf(";")) + 1);
            const selector = tail.trim();
            const parent = open.length > 0 ? open[open.length - 1] : null;
            const chain = parent ? `${parent.chain} > ${selector}` : selector;
            open.push({ selector, bodyStart: i + 1, chain });
            selectorStart = i + 1;
        } else if (ch === "}") {
            const frame = open.pop();
            if (frame) {
                blocks.push({
                    selector: frame.selector,
                    context: frame.chain,
                    body: css.slice(frame.bodyStart, i),
                });
            }
            selectorStart = i + 1;
        }
    }
    return blocks;
}

/** 取从 `open`（指向 `var(` 的左括号）起与之配对的右括号之间的文本。 */
function varArgsAt(value: string, open: number): string {
    let depth = 0;
    for (let i = open; i < value.length; i += 1) {
        const ch = value[i];
        if (ch === "(") depth += 1;
        else if (ch === ")") {
            depth -= 1;
            if (depth === 0) return value.slice(open + 1, i);
        }
    }
    return "";
}

/** 值里**任意**一个 `var()` 是否提供了 fallback（形参顶层出现逗号）。 */
function hasVarFallback(value: string): boolean {
    let index = value.indexOf("var(");
    while (index >= 0) {
        const args = varArgsAt(value, index + 3);
        let depth = 0;
        for (const ch of args) {
            if (ch === "(") depth += 1;
            else if (ch === ")") depth -= 1;
            else if (ch === "," && depth === 0) return true;
        }
        index = value.indexOf("var(", index + 1);
    }
    return false;
}

/** 从 barrel 解析值导出名（跳过 `type`）。 */
function barrelValueExports(): string[] {
    const source = readSource(join(UI_DIR, "index.ts"), "utf8");
    const names = new Set<string>();
    for (const match of source.matchAll(/export\s*\{([\s\S]*?)\}\s*from/g)) {
        for (const raw of match[1].split(",")) {
            const name = raw.trim();
            if (!name || name.startsWith("type ") || name.startsWith("//")) continue;
            names.add(name);
        }
    }
    for (const match of source.matchAll(/export\s+(?:const|function|class)\s+(\w+)/g)) {
        names.add(match[1]);
    }
    return [...names].sort();
}

/** 某个文件从 ui 路径 import 了哪些名字（含 `import * as ns` 的命名空间）。 */
function uiImportsOf(source: string): { names: Set<string>; namespaces: Set<string> } {
    const names = new Set<string>();
    const namespaces = new Set<string>();
    /*
     * 子句用 `[^;"']*?` 而不是 `[\s\S]*?`：后者会**跨过语句边界**，把
     * `import { a } from "react";\nimport { b }` 整段当成一个子句，于是路径
     * 匹配到后面的 ui 导入、名字却取成了前一条 import 的 —— 门禁会因此
     * 把已被正常 import 的原语误报为"无人使用"。
     */
    /*
     * 路径要同时接受 barrel（`../../ui`）与深层模块（`../../ui/Dialog`）——
     * 后者是仓库里的常见写法，只匹配 barrel 会把它们全部误报为"无人使用"。
     * `/ui` 作为**路径段**足够特异，不会误伤 `utils` 之类。
     */
    const re = /import\s+([^;"']*?)\s+from\s+["']([^"']*\/ui(?:\/[^"']*)?)["']/g;
    let match;
    while ((match = re.exec(source)) !== null) {
        const clause = match[1];
        const ns = clause.match(/\*\s+as\s+(\w+)/);
        if (ns) namespaces.add(ns[1]);
        const braced = clause.match(/\{([\s\S]*)\}/);
        if (braced) {
            for (const raw of braced[1].split(",")) {
                const name = raw
                    .replace(/^\s*type\s+/, "")
                    .trim()
                    .split(/\s+as\s+/)[0];
                if (name) names.add(name);
            }
        }
        const def = clause.match(/^\s*(\w+)\s*(?:,|$)/);
        if (def && !clause.includes("{")) names.add(def[1]);
    }
    return { names, namespaces };
}

describe("原语必须有消费者（结构性检查）", () => {
    test("每个 barrel 值导出都被真实 import 使用", () => {
        const consumed = new Set<string>();
        for (const file of consumerFiles()) {
            /*
             * 注意：import 解析必须用**原始源码**，不能用剥离后的 ——
             * 剥离会连模块路径字符串一起删掉，`from "../../ui"` 会变成 `from ;`，
             * 于是所有原语都被误报为"无人使用"。
             * 注释掉的 import 属于极少数情况，不值得为它牺牲正确性。
             */
            const source = readSource(file, "utf8");
            const { names, namespaces } = uiImportsOf(source);
            const stripped = stripCached(source);
            for (const name of names) consumed.add(name);
            // `import * as ui` → 认 `ui.Name` 这种成员访问
            for (const ns of namespaces) {
                for (const name of barrelValueExports()) {
                    if (new RegExp(`\\b${ns}\\.${name}\\b`).test(stripped)) consumed.add(name);
                }
            }
        }

        const unadopted = barrelValueExports().filter(
            (name) => !(name in NO_CONSUMER_ALLOWED) && !consumed.has(name),
        );
        expect(
            unadopted.length === 0
                ? []
                : [
                      "以下原语没有任何 import 消费者 —— 要么接上，要么删除：",
                      ...unadopted.map((name) => `  ${name}`),
                  ].join("\n"),
        ).toEqual([]);
    });

    test("注释与字符串里的提及**不算**消费者", () => {
        // 防止门禁退化成"文本匹配"：一个只在注释里出现的名字不应通过
        const fake = `// AppText is great\nconst s = "AppText";\n`;
        const stripped = stripCached(fake);
        expect(stripped).not.toContain("AppText");
    });

    test("豁免清单里每条都写了理由", () => {
        for (const [name, reason] of Object.entries(NO_CONSUMER_ALLOWED)) {
            expect(reason.length, `${name} 的豁免理由过短`).toBeGreaterThan(20);
        }
    });
});

/*
 * 采用率门禁（G2）。
 *
 * 【为什么必须有】前几轮的失败不是"没建抽象层"，而是"建了抽象层，没人用"：
 * `--qt-bar-main` 只在一个组件的映射表里躺着，改它在 5 条横条上没有任何效果；
 * 排版角色全应用只有个位数消费者。抽象层空转比没有抽象层更糟 —— 它让读者
 * 以为自己改一处就能改全局，实际改不动。
 *
 * 【为什么用棘轮而不是一步到位的下限】`<Text size="N">` 那 130 处迁移要逐处
 * 判断语义（标签 / 说明 / 正文）并做视觉验证，不是机械替换能完成的。因此本轮
 * 先把**能确定的事实**钉死（字号不许再有裸值、横条令牌必须有消费者、类型旁路
 * 归零），再给排版角色留一个只增不减的棘轮：数字写死在下面，涨上去以后就不许
 * 跌回来。
 */
describe("抽象层不能空转（采用率）", () => {
    test("每个 --qt-bar-* 档位都至少有一个真实消费者", () => {
        const tiers = ["main", "title", "compact", "status"];
        const files = sourceFiles(/\.(tsx?|css)$/);
        const missing: string[] = [];
        for (const tier of tiers) {
            // 只认"用掉"的写法：Tailwind 高度类，或 CSS 里读该变量。
            // `--qt-bar-x: 32px` 这种定义本身不算消费者，因此不匹配。
            const re = new RegExp(`(?:h-qt-bar-${tier}\\b|var\\(--qt-bar-${tier}\\))`);
            if (!files.some((file) => re.test(readSource(file, "utf8")))) {
                missing.push(`--qt-bar-${tier}`);
            }
        }
        expect(
            missing.length === 0
                ? []
                : [
                      "以下横条令牌没有任何消费者 —— 令牌层在空转，删掉或接上：",
                      ...missing.map((name) => `  ${name}`),
                  ].join("\n"),
        ).toEqual([]);
    });

    test("字号只从阶梯取，没有裸 px 字面量", () => {
        const offenders: string[] = [];
        for (const file of sourceFiles(/\.(tsx?|css)$/)) {
            const source = readSource(file, "utf8");
            if (file.endsWith(".css")) {
                /*
                 * 只查绝对 px。`font-size: 1.5em` 是记事本文档自己的比例尺
                 * （相对用户的笔记字号设置），不是"各写各的绝对量"那类问题。
                 */
                const hits = source.match(/font-size:\s*[\d.]+px/g) ?? [];
                if (hits.length > 0) offenders.push(`${file}: ${hits.length} 处`);
                continue;
            }
            const stripped = stripCached(source);
            const hits = [
                ...(stripped.match(/text-\[\d+px\]/g) ?? []),
                ...(stripped.match(/fontSize:\s*\d+(?![\d.])/g) ?? []),
            ];
            if (hits.length > 0) offenders.push(`${file}: ${hits.length} 处`);
        }
        expect(
            offenders,
            "字号请取 `text-qt-*` 工具类或 `var(--qt-fs-*)`（见 src/index.css 的字号阶梯）——" +
                "各写各的 px 会让阶梯失效，也会让 9px 与 10px 这种差异无人记录",
        ).toEqual([]);
    });

    test("圆角只从语义令牌取，没有裸 px 字面量", () => {
        /*
         * 【为什么禁止】圆角是**外观设置的一部分**（视图 → 外观设置 → 圆角风格，
         * 五档）。写死 px 的圆角不跟随它 —— 用户报告的"参数编辑器工具栏的参数胶囊
         * 没有适配圆角风格"就是这么来的：那条规则写的是 `border-radius: 6px`。
         * 采集时全仓 30 余处写死值（对话框 10px、菜单项 7px、提示 6px、参数胶囊 6px、
         * 停靠浮窗 4px…），全都替换成了 `var(--qt-radius-*)`。
         *
         * 【豁免】圆形与个别"形状"必须是字面量，逐条列在下面：
         *   - `50%` / `9999px`：圆点、滑块拇指、开关轨道是**形状**而不是风格；
         *   - 停靠浮窗最大化时的 `0`：贴边展开，任何圆角都会露出背景；
         *   - 不对称角（如 `2px 0 2px 0`）：那是装饰性缺口，不是圆角档位；
         *   - 记事本导出文档里的内联样式：它是一份**独立 HTML**，与运行中的应用
         *     不共享令牌（导出后拿到别处打开也要正常）。
         */
        const ALLOWED_FILES = new Set([
            // 导出的独立 HTML 模板（自带一套固定样式）。
            join("src", "components", "layout", "notebook", "NotebookDialogs.tsx"),
            // 圆角档位的**示意**磁贴：它画的正是"每个选项长什么样"，因此不能取当前值。
            join("src", "components", "layout", "AppearanceSettingsPanel.tsx"),
        ]);
        const offenders: string[] = [];
        for (const file of sourceFiles(/\.(tsx?|css)$/)) {
            if (ALLOWED_FILES.has(file)) continue;
            const source = readSource(file, "utf8");
            const literals: string[] = [];
            if (file.endsWith(".css")) {
                for (const match of source.matchAll(/border-radius:\s*([^;]+);/g)) {
                    literals.push(match[1].trim());
                }
            } else {
                const stripped = stripCached(source);
                for (const match of stripped.matchAll(/borderRadius:\s*(?:"([^"]*)"|'([^']*)')/g)) {
                    literals.push((match[1] ?? match[2] ?? "").trim());
                }
            }
            // 只保留"纯 px 数值"：`var(--qt-radius-*)`、`50%`、`0`、`9999px` 都不算。
            const numeric = literals.filter((value) => /^[\d.]+px(\s+[\d.]+px)*$/i.test(value));
            if (numeric.length > 0) offenders.push(`${file}: ${numeric.join(" / ")}`);
        }
        expect(
            offenders,
            "圆角请取 `var(--qt-radius-sm|md|lg|pill)`（或 `rounded-qt-*`）——" +
                "写死 px 的圆角不会跟随「圆角风格」设置；确属形状/独立文档的加进本测试的豁免清单",
        ).toEqual([]);
    });

    test("tf 有真实消费者（无类型翻译器不能是摆设）", () => {
        const count = sourceFiles(/\.tsx?$/).reduce((total, file) => {
            const stripped = stripCached(readSource(file, "utf8"));
            return total + (stripped.match(/\btf\(/g)?.length ?? 0);
        }, 0);
        expect(count).toBeGreaterThan(0);
    });

    test("不得再出现 `as (key: string) => string` 类型旁路（棘轮：基线 0）", () => {
        /*
         * 这个 cast 是在告诉编译器"别管键名"，于是一个拼错的键名会一路走到
         * 运行时才变成界面上的原始英文键。`tf` 用键名字面量联合类型消除了它，
         * 这里禁止它回来。
         */
        const offenders: string[] = [];
        for (const file of sourceFiles(/\.tsx?$/)) {
            const stripped = stripCached(readSource(file, "utf8"));
            const hits = stripped.match(/as\s*\(\s*key:\s*string\s*\)\s*=>\s*string/g) ?? [];
            if (hits.length > 0) offenders.push(`${file}: ${hits.length} 处`);
        }
        expect(offenders, "请改用 `tf`（键名有类型，拼错会在编译期报错）").toEqual([]);
        // 扫描类用例：并发跑时给足预算（理由见"有界滚动盒"那条）。
    }, 30_000);

    test("颜色只从语义令牌取（域内固定色相有豁免清单）", () => {
        /*
         * 【为什么禁止 Tailwind 固定调色板】`bg-gray-700` / `text-blue-600` 这类
         * 取值不跟随主题：浅色主题下它们要么对比度不足、要么和周围 chrome 脱节，
         * 用户在外观设置里换主题也影响不到它们。本仓库为此有整套
         * `--qt-*` 语义色（含 danger / warning / success / info 四组）。
         *
         * 【豁免的是什么】有两处色相**必须**固定，因为它们承载的是"类别"而不是
         * "主题语义"：文件类型图标（按类型分色）与电平表（按电平分色）。电平表
         * 若跟随用户的强调色，就再也读不出"这一段是不是要削顶了"。
         */
        const PALETTE =
            /\b(?:text|bg|border|from|to|via|ring|outline|fill|stroke|divide|placeholder|decoration|caret|shadow)-(?:gray|slate|zinc|neutral|stone|red|orange|amber|yellow|lime|green|emerald|teal|cyan|sky|blue|indigo|violet|purple|fuchsia|pink|rose)-\d{2,3}\b/g;

        const offenders: string[] = [];
        let scanned = 0;
        for (const file of sourceFiles(/\.tsx?$/)) {
            if (file in PALETTE_ALLOWED) continue;
            scanned += 1;
            // 【为什么必须 `keepStrings = true`】Tailwind 类名**永远在字符串字面量
            // 里**（`className="text-yellow-500"`）。默认的 `stripCommentsAndStrings`
            // 会把字符串内容整段剥掉，于是这条正则**结构上不可能匹配** —— 规则曾经
            // 就是这样一条"永远不会失败的门禁"：`fileIcons.tsx` 里有四处固定色阶、
            // 且不在白名单里，规则照样通过。本文件另一条规则（`:845` 一带）的注释
            // 早就写明"它会把字符串内容一并剥掉"，只是这条踩了同一个坑。
            const source = stripCached(readSource(file, "utf8"), true);
            const hits = source.match(PALETTE) ?? [];
            if (hits.length > 0) offenders.push(`${file}: ${[...new Set(hits)].join(", ")}`);
        }
        // 扫描量下界：正则或扫描路径一旦失效，本规则会静默变绿（正是上面那次的
        // 病因）。下界断言让"扫了个空"变成一次明确失败。
        expect(scanned, "调色板门禁没有扫到任何文件，扫描路径已失效").toBeGreaterThan(500);
        expect(
            offenders,
            "请改用 `qt-*` 语义色（danger/warning/success/info/text/text-muted/border…）。" +
                "确实需要固定色相时，把文件加进本测试的 ALLOWED 并写明理由",
        ).toEqual([]);
        // 扫描类用例：并发跑时给足预算（理由见"有界滚动盒"那条）。
    }, 30_000);

    test("不得使用 Radix 内部调色板变量（改用 --qt-* 语义令牌）", () => {
        /*
         * 【为什么禁止】`var(--accent-3)` / `var(--red-3)` / `var(--gray-6)` 这类
         * 变量由 Radix Themes 定义在 `.radix-themes` 作用域上，值是**固定档位**，
         * 不表达"这是危险底色 / 这是强调文字"这样的语义。本仓库为此有整套
         * `--qt-*` 语义令牌（danger / success / info / subtle / accent…），主题
         * 切换与外观设置只能通过它们生效。
         *
         * 【为什么必须保留字符串】这些变量就写在字符串字面量里
         * （`style={{ background: "var(--accent-3)" }}`），剥掉字符串会让规则
         * 永远匹配不到 —— 正是旁边那条调色板规则曾经踩过的坑。
         *
         * 【豁免】确实需要"与画布对齐的物理档位"的地方（例如设备像素分隔线）在
         * `RADIX_VAR_ALLOWED` 里逐条登记。
         */
        const RADIX_VAR = /var\(--(?!qt-)(?:[a-z0-9]+-\d{1,2}|color-panel[a-z-]*|gray-a\d{1,2})\)/g;

        const offenders: string[] = [];
        let scanned = 0;
        for (const file of sourceFiles(/\.tsx?$/)) {
            if (file in RADIX_VAR_ALLOWED) continue;
            scanned += 1;
            const source = stripCached(readSource(file, "utf8"), true);
            const hits = source.match(RADIX_VAR) ?? [];
            if (hits.length > 0) offenders.push(`${file}: ${[...new Set(hits)].join(", ")}`);
        }
        expect(scanned, "Radix 变量门禁没有扫到任何文件，扫描路径已失效").toBeGreaterThan(500);
        expect(
            offenders,
            "请改用 `--qt-*` 语义令牌（danger-bg / danger-text / success-text / subtle-* / accent…）。" +
                "确实需要固定物理档位时，把文件加进本测试的 RADIX_VAR_ALLOWED 并写明理由",
        ).toEqual([]);
    });

    test("调色板豁免清单里每条都写了理由，且指向真实文件", () => {
        for (const [name, reason] of Object.entries(PALETTE_ALLOWED)) {
            expect(reason.length, `${name} 的豁免理由过短`).toBeGreaterThan(20);
            expect(existsSync(name), `豁免清单指向了不存在的文件：${name}`).toBe(true);
        }
    });

    test("派生令牌在 portal 安全的作用域声明，或自带 fallback", () => {
        /*
         * 【为什么需要这条】`--qt-accent: var(--accent-9)` 这类"值引用其它自定义属性"
         * 的令牌，其解析发生在**声明它的元素**上：声明在 `:root` 时，`<html>` 上并没有
         * `--accent-9`（Radix 只把它定义在 `.radix-themes` 上），于是该令牌计算为
         * **无效值**并被后代按无效值继承。应用外壳恰好还有一个更近的声明（外壳元素同时
         * 带 `.qt-theme` 与 `.radix-themes`）所以看不出问题 —— 而 Dialog / Select /
         * Tooltip 等 Radix portal 的内容挂在 `<body>` 下、只有 `radix-themes`，拿到的
         * 就是无效值：`bg-qt-accent` 解析成 `transparent`。
         *
         * 【实测症状】导出进度条的填充条一直不可见（它是全仓唯一使用 `bg-qt-accent`
         * 的进度组件，且唯一使用点就在对话框里）；`AboutDialog` 的链接色、
         * `SegmentedControl` 的激活底色在对话框内同样失效。
         *
         * 【判据】要么声明在与来源变量相同的作用域（选择器含 `.radix-themes` —— 每个
         * Radix portal 包裹层都有这个类），要么给 `var()` 提供 fallback。
         */
        const blocks = cssBlocks(readSource(TOKEN_CSS, "utf8"));
        /*
         * `:root` 里声明的自定义属性在**任何**后代元素上都解析得到（它们沿 DOM 继承），
         * 因此引用它们是安全的。Radix 的 `--accent-9` 之类只声明在 `.radix-themes`
         * 上，那才是这条门禁要挡的东西 —— 判据必须是"这个变量在声明处解析得到吗"，
         * 而不是"这个值里有没有 `var(`"。
         */
        const rootTokens = new Set<string>();
        for (const block of blocks) {
            if (!/(^|[\s,])html([\s,:.]|$)/.test(block.selector) && block.selector !== ":root")
                continue;
            for (const name of block.body.matchAll(/(--[a-z0-9-]+)\s*:/g)) rootTokens.add(name[1]);
        }
        expect(rootTokens.size, ":root 令牌集为空，正则已失效").toBeGreaterThan(20);

        const offenders: string[] = [];
        for (const block of blocks) {
            const local = new Set<string>();
            for (const name of block.body.matchAll(/(--[a-z0-9-]+)\s*:/g)) local.add(name[1]);
            const declaration = /--qt-[a-z0-9-]+:\s*([^;]+);/g;
            let match: RegExpExecArray | null;
            while ((match = declaration.exec(block.body)) !== null) {
                const value = match[1];
                // 字面色（不引用其它自定义属性）在任何作用域都有效。
                if (!value.includes("var(")) continue;
                if (hasVarFallback(value)) continue;
                if (/(^|[\s,])\.radix-themes([\s,:.]|$)/.test(block.selector)) continue;
                // 引用的每个变量都能在声明处解析（本块或 :root）→ 安全。
                const refs = [...value.matchAll(/var\((--[a-z0-9-]+)/g)].map((m) => m[1]);
                if (refs.every((name) => local.has(name) || rootTokens.has(name))) continue;
                offenders.push(`${block.context} → ${match[0].trim()}`);
            }
        }
        expect(
            offenders,
            "派生令牌必须在 `.radix-themes` 作用域声明（该类的元素上才有 --accent-9），" +
                "或给 var() 写 fallback；否则 portal 内容里会解析成 transparent",
        ).toEqual([]);
    });

    test("没有「有界滚动盒」造成的嵌套滚动条", () => {
        /*
         * 【为什么禁止】`max-h-[240px] overflow-y-auto` 这种写法等于在页面/对话框里
         * 再嵌一个滚动区。用户已经报过两次同一个现象：**两层竖直滚动条，而里面那条
         * 滚下去什么也看不到**（内层内容其实没有溢出，只是它的 `max-h` 比可用高度小）。
         *
         * 正确做法是让这一层参与外层的 flex 布局（`min-h-0 flex-1`），使外层永不溢出，
         * 只留一条滚动条 —— 对话框的滚动契约见 `src/index.css` 的 `.app-dialog` 注释。
         *
         * 允许清单里的是**例外且有意**的一处：设置页里的字体列表。外层是页面滚动、
         * 内层是有界的列表滚动，两条都各自有用（见该处注释）。
         */
        const ALLOWED = new Set([
            join("src", "components", "layout", "AppearanceSettingsPanel.tsx"),
        ]);
        /*
         * 【正则为什么不再限定 `px`】上一版只匹配 `max-h-[<数字>px]`，于是
         * `max-h-[60vh]` 正好掉进门禁的缝里 —— MIDI 音符检查器就是这样在矮面板里
         * 溢出到面板之外，而门禁全绿。任何单位都算"有界"。
         */
        const BOUNDED_SCROLL =
            /["'`](?=[^"'`]*max-h-\[[^\]]+\])(?=[^"'`]*overflow-(?:x|y)?-auto)[^"'`]*["'`]/g;

        const offenders: string[] = [];
        for (const file of sourceFiles(/\.tsx?$/)) {
            if (ALLOWED.has(file)) continue;
            // 保留字符串（类名在字符串里）、剥掉注释（否则解释性文字会被误判）。
            const source = stripCached(readSource(file, "utf8"), true);
            const hits = source.match(BOUNDED_SCROLL) ?? [];
            if (hits.length > 0) offenders.push(`${file}: ${hits.length} 处`);
        }
        expect(
            offenders,
            "有界滚动盒会和外层滚动条叠成两层。请改为 `min-h-0 flex-1` 参与外层 flex 布局，" +
                "让外层不溢出（确需保留两层时加进本测试的 ALLOWED 并写明理由）",
        ).toEqual([]);
        /*
         * 【为什么给显式超时】这条要扫全部源码。整套 670+ 个测试文件并发时，单条
         * 用例的耗时会被拉长到默认 5s 之外（实测单独跑 0.5s、并发跑偶发 >5s），
         * 表现是"每次红在不同的扫描类用例上"。判据本身与耗时无关，给足预算即可。
         */
    }, 30_000);

    test("裁切盒不许留绘制余量（`overflow-clip-margin` 必须为 0）", () => {
        /*
         * 【为什么】`overflow-clip-margin` 划定的不是"容差"，而是**仍然会绘制**的
         * 区域；绘制出来的溢出会被祖先滚动容器算成可滚内容。滑块原语正是靠
         * `overflow: clip` 把装饰性溢出（超大的透明命中区）收在盒内 ——
         * 一旦留出哪怕 3px 余量，每个含滑块的对话框都会挂上一条滚不动的竖直滚动条
         * （实测：正文 `clientHeight 18 / scrollHeight 20`，唯一的子元素是 16px 的盒）。
         *
         * 该盒高本就等于可见装饰（滑块头 + 半个轨道，size 2 为 16px），所以纵向
         * 不需要余量。**横向需要**，但那条余量由 `padding-inline` 提供（内边距在
         * 裁切边之内），不能用 clip-margin：见下一条门禁。
         */
        const offenders: string[] = [];
        for (const file of sourceFiles(/\.css$/)) {
            const source = stripCached(readSource(file, "utf8"), true);
            for (const m of source.matchAll(/overflow-clip-margin:\s*([^;}]+)/g)) {
                const value = m[1].trim();
                if (!/^0(px)?$/.test(value)) {
                    offenders.push(`${file}: overflow-clip-margin: ${value}`);
                }
            }
        }
        expect(
            offenders.length === 0
                ? []
                : [
                      "以下位置给裁切盒留了绘制余量 —— 它会以「滚不动的滚动条」泄漏到祖先滚动容器：",
                      ...offenders.map((line) => `  ${line}`),
                  ].join("\n"),
        ).toEqual([]);
    });

    test("滑块盒必须给可见装饰留出横向余量，且焦点环内嵌", () => {
        /*
         * 【为什么钉这两条】Radix 的可见滑块头（`::after`）比滑块头本体每边大
         * 0.25 × 轨道（size 2 = 2px），所以在 0% / 100% 时越过轨道两端 ——
         * 裁切线贴齐盒边就会把那 2px 削平，表现是「滑块头滑到最右时右边像被切了
         * 一刀」（实测 dpr 2 下 16px 的圆只画出 14px，中间位置正常）。
         * 横向余量只能来自 `padding-inline`（裁切边 = padding box，内边距在它之内）。
         *
         * 焦点环同理：Radix 的环是 `::after` 向外 3px + 5px 的 box-shadow，需要
         * 26px 高，而盒高只有 16px（= 行高，不能涨）—— 外扩的环会被整条裁掉，
         * 只剩左右两段竖边，看上去像给滑块头套了个方框。因此环必须画成 `inset`。
         */
        const css = stripCached(readSource(join("src", "index.css"), "utf8"), true);
        const box = css.match(/\.hs-slider-box\s*\{([^}]*)\}/)?.[1] ?? "";
        const padInline = box.match(/padding-inline:\s*([\d.]+)px/);
        expect(
            padInline ? Number(padInline[1]) : 0,
            "`.hs-slider-box` 缺少横向内边距 —— 可见滑块头在 0% / 100% 时会被裁平",
        ).toBeGreaterThanOrEqual(2);

        const ring =
            css.match(
                /\.hs-slider-box\s+\.rt-SliderThumb:focus-visible::after\s*\{([^}]*)\}/,
            )?.[1] ?? "";
        expect(
            ring,
            "滑块的焦点环必须改写成 `inset`（Radix 默认的外扩环在 16px 盒高里会被裁成方框）",
        ).toContain("inset");
    });

    test("滚动容器必须带让位类（或显式豁免）", () => {
        /*
         * 【为什么】本引擎的滚动条占 10px 布局宽（实测：`offsetWidth - clientWidth`）。
         * 而全仓滚动容器此前普遍没有右侧留白 —— 内容右缘直接贴着滑块，用户报告的
         * "右侧看上去很挤"即此。
         *
         * 让位由三条类承担：
         *   - `.hs-scroll-gutter`：槽位 + 8px 呼吸（容器自己没有右侧留白时用）；
         *   - `.hs-scroll-gutter-flush`：只留槽位（容器本来就有留白）；
         *   - `.hs-scroll-area`：Radix `ScrollArea` 自绘滑块，需要 root 留出那条带子。
         * 前两条是前缀关系（`-flush` 含 `hs-scroll-gutter`），因此文本检查只需匹配前缀。
         *
         * 【豁免】这两处**故意隐藏滚动条**（`hide-v-scrollbar`），没有滑块要让位。
         * 清单必须写明理由，且下面的自检要求它们确实还在滚动。
         */
        const ALLOWED = new Set([
            // 轨道头：hide-v-scrollbar（内核模式下滚动位置由渲染内核持有）
            join("src", "components", "layout", "timeline", "TrackList.tsx"),
            // 快捷键导航轨：hide-v-scrollbar（自带拖拽滚动，原生条只是噪音）
            join("src", "components", "layout", "keybindings", "KeybindingsNavRail.tsx"),
        ]);
        /*
         * 只认**纵向**可滚的容器：`overflow-y-auto` 与两轴的 `overflow-auto`。
         * `overflow-x-auto`（菜单栏那种只横向滚动的条）不需要纵向让位 —— 早期把
         * 它也纳入，直接误报了两处工具条。
         */
        const SCROLL_CLASS = /["'`](?=[^"'`]*overflow-(?:y-)?auto)(?=[^"'`]*)[^"'`]*["'`]/g;

        const offenders: string[] = [];
        let nativeScanned = 0;
        let areaScanned = 0;
        for (const file of sourceFiles(/\.tsx?$/)) {
            if (ALLOWED.has(file)) continue;
            const source = stripCached(readSource(file, "utf8"), true);
            for (const hit of source.match(SCROLL_CLASS) ?? []) {
                nativeScanned += 1;
                if (!hit.includes("hs-scroll-gutter")) {
                    offenders.push(`${file}: ${hit.slice(0, 60)}…`);
                }
            }
            for (const m of source.matchAll(/<ScrollArea\b/g)) {
                areaScanned += 1;
                const window = source.slice(m.index, m.index + 260);
                if (!window.includes("hs-scroll-area")) {
                    offenders.push(`${file}: <ScrollArea> 缺少 hs-scroll-area`);
                }
            }
        }

        // 自检：扫描本身必须真的扫到东西，否则"0 处违规"毫无意义。
        expect(nativeScanned, "没有扫到任何滚动容器，正则已失效").toBeGreaterThan(5);
        /*
         * 阈值随"文件浏览器改用原生滚动容器"下调 1（5 → 4）。
         *
         * 那个面板要做窗口化，需要自己读写 `scrollTop` / `clientHeight`，而 Radix
         * ScrollArea 的滚动元素是它内部自绘的（只能靠 `[data-radix-scroll-area-viewport]`
         * 这种内部属性去找）。它换成了 `overflow-y-auto` + `hs-scroll-gutter` ——
         * 仍然受本门禁的第一条（原生容器的让位类）约束，只是不再计入 ScrollArea 计数。
         */
        expect(areaScanned, "没有扫到 ScrollArea，选择器已失效").toBeGreaterThanOrEqual(4);
        expect(
            offenders.length === 0
                ? []
                : [
                      "以下滚动容器没有让位类 —— 内容会被滚动条压住：",
                      ...offenders.map((line) => `  ${line}`),
                  ].join("\n"),
        ).toEqual([]);
    });

    test("豁免的滚动容器确实还在滚动（豁免前提自检）", () => {
        // 豁免的前提是"它隐藏了滚动条但仍在滚动"。若哪天它不再滚动，豁免就该删掉。
        for (const file of [
            join("src", "components", "layout", "timeline", "TrackList.tsx"),
            join("src", "components", "layout", "keybindings", "KeybindingsNavRail.tsx"),
        ]) {
            const source = readSource(file, "utf8");
            expect(source, `${file} 已不再隐藏滚动条，请从让位门禁的豁免清单移除`).toContain(
                "hide-v-scrollbar",
            );
        }
    });

    test("排版角色在 src/ui 之外的采用率只增不减（棘轮）", () => {
        /*
         * 【目标与现状】目标是 ≥ 50（把 130 处 `<Text size="N">` 收敛到角色层）。
         * 实测基线从 **4** 涨到 **12**：对话框标题复用 `.hs-type-display`、
         * 主消息复用 `.hs-type-body`、外观设置的区块标签改用 `.hs-type-label`，
         * 并且这三处原本都在"自己写一份声明"。
         *
         * 【2026-09-28 回落到 9】重排外观设置面板时，7 处节标签**迁入了
         * `AppFormSection`**（`src/ui`，本统计按设计不计原语内部）。消费者没有
         * 消失 —— 而是变成了原语内部的一份，被 `AppFormSection` 的每一位使用者
         * 共享。这是把"调用点各写一份"换成"原语集中一份"的正常落点，因此下限
         * 如实钉在回落后的 **9**。原语的内部采用由 `Field.tsx` 自身的声明承担，
         * 不需要这条统计来守。
         *
         * 【为什么本轮没做那个迁移】`<Text size>` 不能一对一替换成角色类：
         * Radix 的 `size="2"` 是 14px/24px，而设计系统的正文字号是 13px/20px；
         * `size="1"` 是 12px/16px，而 `hs-type-label` 是 12px/18px 且**强制**
         * `--qt-text` 颜色（Radix 默认继承 currentColor）。也就是说这 130 处
         * 每一处都要判断"这是标签、说明还是正文"，并接受行高与颜色的变化 ——
         * 属于一次全应用排版调整，必须逐屏截图核对。
         *
         * 【为什么不做一半】部分迁移会留下两套看起来都"官方"的写法，一致性净下降
         * —— 那正是本文件开头记下的失败模式。所以这里只钉住水位：涨了不管，
         * 跌回来就红（例如有人把角色层唯一的消费者删掉）。
         */
        const floor = 9;
        const count = sourceFiles(/\.tsx?$/).reduce((total, file) => {
            /*
             * 这里必须**保留字符串**：`hs-type-*` 是写在 `className="..."` 里的
             * 类名，剥掉字符串就等于把全部消费者删掉（实测会得到 0）。
             * 注释仍然剥掉，否则文档里提一句就算采用。
             */
            const source = stripCached(readSource(file, "utf8"), true);
            return total + (source.match(/hs-type-[a-z]+/g)?.length ?? 0);
        }, 0);
        expect(count, "排版角色的采用率跌回了本轮基线以下").toBeGreaterThanOrEqual(floor);
    });
});

describe("禁止浏览器原生 affordance", () => {
    test("没有 window.alert / confirm（跨行、忽略注释与字符串）", () => {
        const offenders: string[] = [];
        for (const file of consumerFiles()) {
            if (!/\.tsx?$/.test(file)) continue;
            const source = stripCached(readSource(file, "utf8"));
            if (/(?<![\w.])(?:window\s*\.\s*)?\b(?:alert|confirm)\s*\(/.test(source)) {
                offenders.push(file);
            }
        }
        expect(
            offenders,
            "桌面应用不该弹浏览器原生弹窗，请用 AppNoticeDialog / AppConfirmDialog",
        ).toEqual([]);
    });

    test('没有裸 <input type="checkbox">（跨行、覆盖 .ts 与 .tsx）', () => {
        /*
         * 【为什么这里必须 `keepStrings = true`】`type="checkbox"` 是**字符串字面量**，
         * 默认的 `stripCommentsAndStrings` 会把字符串内容整段剥掉 —— 于是这条正则
         * **结构上不可能匹配**。规则从落地那天起就从未失败过，而它本该挡住的四处
         * 裸复选框（MIDI 编辑器面板与音符检查器）一直活在那里。
         *
         * 这与"调色板"那条规则踩的是同一个坑（见那里的说明）：检查"字符串里的东西"
         * 时剥掉字符串，等于把断言变成恒真。注释仍然剥掉，否则文档里提一句就算违规。
         */
        const offenders: string[] = [];
        for (const file of consumerFiles()) {
            const source = stripCached(readSource(file, "utf8"), true);
            const matches =
                source.match(/<input\b[^>]*?type\s*=\s*\{?\s*["'`]checkbox["'`]/g) ?? [];
            if (matches.length > 0) offenders.push(`${file}: ${matches.length} 处`);
        }
        expect(
            offenders,
            '请用 AppSwitchRow（control="checkbox"）—— 系统默认复选框与 Radix 控件高度不一致',
        ).toEqual([]);
    });
});

describe("列表行键盘光标环", () => {
    /*
     * 【要钉死什么】上一版把光标环写成行原语上的一组 Tailwind 工具类，同时用
     * `focus:outline-hidden` 关掉浏览器默认描边。后者编译成
     * `outline: 2px solid transparent` 这个**简写**，而它带 `:focus`、优先级高于
     * 那四个单类 —— 光标行的环被整体改写成透明，键盘移动**完全看不到高亮**。
     *
     * 这两条断言分别检查"环真的存在"与"没有东西能把它抹成透明"。它们必须成对，
     * 只查前者会漏掉这次的回归（环写了，但被覆盖）。
     *
     * 【为什么不用本文件的 `stripCommentsAndStrings`】它会把字符串内容一并剥掉，
     * 而这里要找的类名就写在字符串里 —— 用它做检查会得到一条**永远通过**的断言
     * （实测：把 `focus:outline-hidden` 加回去，断言仍然是绿的）。这里只去注释。
     */
    function stripCommentsOnly(source: string): string {
        return source.replace(/\/\*[\s\S]*?\*\//g, "").replace(/^[ \t]*\/\/.*$/gm, "");
    }

    test("光标环由 index.css 的 [data-active] 规则提供", () => {
        const css = stripCommentsOnly(readSource(join("src", "index.css"), "utf8"));
        const blocks = css.match(/\[data-active\][^{}]*\{[^}]*\}/g) ?? [];
        const ring = blocks.find((block) => block.includes("outline"));
        expect(ring, "index.css 里没有给 [data-active] 画描边的规则").toBeTruthy();
        expect(ring, "光标环必须取语义令牌，不能写死颜色").toContain("--qt-focus-ring");
    });

    test("行原语不得用 outline-hidden 抹掉自己画的环", () => {
        const listRow = stripCommentsOnly(readSource(join(UI_DIR, "ListRow.tsx"), "utf8"));
        expect(
            listRow.includes("outline-hidden"),
            "outline-hidden 会以更高优先级把 [data-active] 的环改成透明（本回归的成因）",
        ).toBe(false);
        // 环挂在 data-active 上；行必须继续暴露这个状态，否则规则无从命中。
        expect(listRow).toContain("data-active");
    });

    /*
     * MIDI 琴键列是**画布**：Canvas2D 读不到 `var(--qt-focus-ring)`，所以它自己
     * 画不了焦点环；而它又是可 Tab 进来、用 ↑/↓ 试听的表面。这里钉住两件事：
     * 环由 CSS 规则给出（取同一份令牌），组件不得把它关掉。
     */
    test("琴键列（画布）的焦点环由 index.css 提供", () => {
        const css = stripCommentsOnly(readSource(join("src", "index.css"), "utf8"));
        const rule = css.match(/\[data-hs-midi-keys\]:focus-visible[^{}]*\{[^}]*\}/);
        expect(rule, "index.css 里没有给琴键列画焦点环的规则").toBeTruthy();
        expect(rule![0], "琴键列的焦点环必须取语义令牌").toContain("--qt-focus-ring");
        expect(rule![0], "琴键列在面板左缘，外扩的环会被裁掉").toContain("outline-offset");
    });

    test("琴键列不得用 outline-none 抹掉焦点环", () => {
        const keys = stripCommentsOnly(
            readSource(
                join("src", "components", "layout", "midiEditor", "MidiEditorKeys.tsx"),
                "utf8",
            ),
        );
        expect(keys, "outline-none 会把 :focus-visible 的环改成透明").not.toContain("outline-none");
        expect(keys).toContain("data-hs-midi-keys");
        expect(keys).toContain("tabIndex={0}");
    });
});

describe("Radix 字段的焦点环", () => {
    /*
     * 【要钉死什么】Radix 把文本字段 / 多行文本的焦点环画在**外层容器**上
     * （`.rt-TextFieldRoot:focus-within`，内嵌 2px）。而本文件的通用焦点环规则里有
     * `input` / `textarea` 两个选择器，同样命中它的**内层** `.rt-TextFieldInput` ——
     * 于是带插槽的搜索框会同时出现两个环：一个套住整块，另一个只套住中间那段输入，
     * 看上去就是"输入框那一段的高亮明显更粗"。环应当只由外层容器表达。
     */
    const readCss = (): string =>
        readSource(join("src", "index.css"), "utf8")
            .replace(/\/\*[\s\S]*?\*\//g, "")
            .replace(/^[ \t]*\/\/.*$/gm, "");

    test("通用焦点环规则不再命中 Radix 字段的内层元素", () => {
        // 这条规则是**多选择器共用一条声明块**，所以匹配到第一个 `{` 为止，
        // 而不是要求 `):focus-visible` 后面紧跟 `{`。
        const rule = readCss().match(/:where\([\s\S]*?\):focus-visible[\s\S]*?\{[^}]*\}/);
        expect(rule, "找不到通用焦点环规则").toBeTruthy();
        for (const inner of [".rt-TextFieldInput", ".rt-TextAreaInput", ".rt-TextArea"]) {
            expect(rule![0], `${inner} 不该出现在通用焦点环规则里`).not.toContain(inner);
        }
    });

    test("Radix 字段的内层显式不画自己的环", () => {
        const rule = readCss().match(
            /\.rt-TextFieldInput:focus-visible[^{}]*\{[^}]*outline:\s*none[^}]*\}/,
        );
        expect(rule, "缺少「内层输入不画环」的规则").toBeTruthy();
    });

    test("字段容器的环取本应用的焦点令牌（不是 Radix 自己的色阶）", () => {
        const rule = readCss().match(
            /\.rt-TextFieldRoot:where\(:focus-within\)[^{}]*\{[^}]*outline-color:[^}]*\}/,
        );
        expect(rule, "缺少字段容器焦点环的对齐规则").toBeTruthy();
        expect(rule![0]).toContain("--qt-focus-ring");
    });
});

/*
 * 上下文菜单样式模型的门禁（G3）。
 *
 * 【它防的是什么】菜单的视觉一致性此前靠"每个作者照着旁边的菜单抄"维持，结果
 * 实测出 5 档最小宽度、3 档层级、2 套悬停令牌、2 种禁用态、3 种分组标题写法。
 * 上一轮的排版角色层证明了同一件事：**靠自觉的一致性一定会散**，必须由机制
 * 兜住。本组规则把"壳与项只有一个来源"从约定变成可判定的事实。
 *
 * 【为什么用结构事实而不是文本事实】与文件头同一条原则：判据取自"这个文件声明了
 * 一个菜单表面"（`role="menu"` / `data-hs-context-menu="1"`）这样的结构标记，
 * 而不是"某个类名在文件里出现过"—— 后者会被注释与字符串绕过。
 */
describe("上下文菜单共用同一个样式模型", () => {
    const SHELL = "hs-menu";

    /**
     * 字符串字面量（**保留内容**）。
     *
     * 【为什么必须保留字符串】类名就写在字符串里。用剥字符串的版本做检查会得到
     * 一条永远通过的断言 —— 本文件末尾「Radix 字段的焦点环」一节记录过同一个坑。
     */
    function classLiterals(source: string): string[] {
        const kept = stripCached(source, true);
        return [...kept.matchAll(/"([^"\n]*)"|'([^'\n]*)'|`([^`]*)`/g)].map(
            (m) => m[1] ?? m[2] ?? m[3] ?? "",
        );
    }

    test("每个菜单表面都挂共享壳", () => {
        /*
         * 判据分两条，各自独立成立：
         *   - 声明了 `role="menu"`（菜单的 ARIA 契约，`useKeybindings` 也依赖它）；
         *   - 或带 `data-hs-context-menu="1"`（**已打开**的菜单表面的标记）。
         * 命中任一条就必须挂 `hs-menu` —— 走 `AppContextMenu` 的文件不含这两个
         * 标记（原语在内部加），因此不会被误报。
         */
        const offenders: string[] = [];
        for (const file of sourceFiles(/\.tsx$/)) {
            const source = readSource(file, "utf8");
            const stripped = stripCached(source);
            const declaresSurface =
                /role="menu"/.test(stripped) || /data-hs-context-menu="1"/.test(stripped);
            if (!declaresSurface) continue;
            if (!source.includes(SHELL)) offenders.push(file);
        }
        expect(
            offenders,
            "以下文件声明了菜单表面，却没有挂 `hs-menu` —— 它的外观会与其它菜单分叉。" +
                "请改挂 `hs-menu`（手写菜单）或改用 `AppContextMenu`（扁平项列表）",
        ).toEqual([]);
    });

    test("菜单壳的外观不得被调用方重新声明", () => {
        /*
         * 挂着 `hs-menu` 的同时再写 `rounded` / `bg-qt-window` / `shadow-*`，等于
         * 把壳的取值又复制了一份到调用点 —— 改 CSS 那份时这里不会跟着变，正是本次
         * 要消除的漂移。允许并存的只有布局类（`flex` / `w-[248px]` 这类）与
         * `hs-menu--*` 变体。
         */
        const offenders: string[] = [];
        for (const file of sourceFiles(/\.tsx$/)) {
            const source = readSource(file, "utf8");
            for (const literal of classLiterals(source)) {
                if (!literal.includes(SHELL)) continue;
                const redeclared = literal.match(/\b(bg-qt-window|rounded|shadow-\w+)\b/);
                if (redeclared)
                    offenders.push(`${file}: 「${literal.trim()}」重写了 ${redeclared[1]}`);
            }
        }
        expect(
            offenders,
            "壳的底色 / 圆角 / 阴影由 `.hs-menu` 提供。调用方只写布局类与 `hs-menu--*` 变体",
        ).toEqual([]);
    });

    test("手写菜单项的那套 class 不得回来", () => {
        /*
         * 统一前，每个手写菜单都自己写一遍这一行：
         *   `w-full flex items-center justify-between gap-3 px-3 py-1.5 text-left text-qt-sm …`
         * 三个特征同时出现即认定是它（单独任一个都可能是别的控件：参数编辑器的
         * 吸附提示浮标也带 `px-3 py-1.5`，但它没有 `justify-between`）。
         */
        const offenders: string[] = [];
        for (const file of sourceFiles(/\.tsx$/)) {
            const source = readSource(file, "utf8");
            if (!source.includes(SHELL)) continue;
            for (const literal of classLiterals(source)) {
                if (
                    literal.includes("justify-between") &&
                    literal.includes("px-3 py-1.5") &&
                    literal.includes("text-left")
                ) {
                    offenders.push(`${file}: 「${literal.trim().slice(0, 60)}…」`);
                }
            }
        }
        expect(
            offenders,
            "菜单项请挂 `hs-menu__item`（行高 / 内边距 / 悬停 / 禁用态由它提供），" +
                "内部的文字与尾部区用 `hs-menu__label-text` / `hs-menu__trail`",
        ).toEqual([]);
    });

    test("每个 --qt-menu-* 令牌都有真实消费者", () => {
        // 与 `--qt-bar-*` 那条同一判据：只认 `var(--qt-menu-x)` 形式的**使用**，
        // 定义本身（`--qt-menu-x:`）不算消费者，否则令牌层空转也查不出来。
        const defined = [
            ...new Set(readSource(TOKEN_CSS, "utf8").match(/--qt-menu-[a-z0-9-]+(?=\s*:)/g) ?? []),
        ];
        expect(defined.length, "没有找到任何 --qt-menu-* 令牌，正则已失效").toBeGreaterThan(5);

        /*
         * 【为什么先读进内存再比对】原先按"每个令牌 × 每个文件"各读一次 —— 令牌有
         * 二十来个，一次门禁就要几千次同步 I/O。单跑 1.5s 尚可，整仓并行跑满时它会
         * 撞上 5s 的默认超时，表现为一条与改动无关的随机失败。读一遍再比对是同一判据，
         * 但只走一次磁盘。
         */
        const sources = sourceFiles(/\.(tsx?|css)$/).map((file) => readSource(file, "utf8"));
        const missing = defined.filter(
            (token) => !sources.some((source) => source.includes(`var(${token}`)),
        );
        expect(missing, "以下菜单令牌没有任何消费者 —— 令牌层在空转，删掉或接上：").toEqual([]);
    });

    test("触摸形态的最小命中面积是 44px（WCAG 2.5.5）", () => {
        // 【为什么是一条令牌门禁】移动端工具栏此前**根本不存在**（外壳只渲染菜单
        // sheet 与动作抽屉），所以"按钮太小"从来没有人报 —— 报的是"功能用不了"。
        // 把 44px 收进令牌之后，"这个可点区域够不够大"只在一处决定；这条测试钉住
        // 两件事：令牌存在，且触摸形态真的覆写成 44（桌面仍是紧凑值）。
        const css = readSource(TOKEN_CSS, "utf8");
        // fallback 是**必须**的：派生令牌在 `:root` 声明，而 portal 里的内容
        // 不一定继承得到 `--qt-ctl-sm`（见上面"派生令牌在 portal 安全的作用域声明"
        // 那条门禁）；没有 fallback 时它会静默解析成 0。
        expect(css, "令牌必须存在（桌面取紧凑控件高度）").toMatch(
            /--qt-hit-min:\s*var\(--qt-ctl-sm,\s*20px\)/,
        );
        const touch = css.slice(css.indexOf('html[data-input="touch"]'));
        expect(touch, "触摸形态必须覆写成 44px").toMatch(/--qt-hit-min:\s*44px/);
        // 工具栏 sheet 的控件取的是这个令牌，而不是各自写 44 —— 否则下一个控件
        // 又会漏掉，而漏掉的症状是"点不中"。
        expect(css).toContain("min-height: var(--qt-hit-min)");
    });

    test(".hs-menu* 的取值只来自令牌层", () => {
        /*
         * 字号与圆角有各自的门禁，但**颜色**没有一条是专门看菜单的：`#484848`
         * 这类字面量在样式表里不会被"调色板门禁"（那条只看 Tailwind 类）拦下。
         * 这里补上菜单这一块：壳与项的色值、字号、圆角必须取 `var(--qt-*)`，
         * 否则用户在外观设置里换主题/圆角时菜单不跟随。
         *
         * 【`background-image` 也算】滚动提示行的渐变是 `linear-gradient(` 里写
         * `var(--qt-window)` 画出来的。它一旦被写成字面色，深色主题下提示行会变成
         * 一条浅色条 —— 而那正是"内容溶进边缘"这个语法的全部内容。
         */
        const offenders: string[] = [];
        for (const block of cssBlocks(readSource(TOKEN_CSS, "utf8"))) {
            if (!/(^|[\s,])\.hs-menu/.test(block.selector)) continue;
            for (const declaration of block.body.split(";")) {
                const text = declaration.trim();
                if (!text) continue;
                const property = text.slice(0, text.indexOf(":")).trim();
                if (
                    !/^(font-size|border-radius|color|background|background-color|background-image|box-shadow|border|border-color)$/.test(
                        property,
                    )
                ) {
                    continue;
                }
                // `border-radius: 0` 是形状不是风格；`inherit` / `none` / `transparent`
                // 这类关键字由 CSS 自身定义，不携带主题取值；其余必须走令牌。
                const value = text.slice(text.indexOf(":") + 1).trim();
                const KEYWORD =
                    /^(0|inherit|initial|unset|revert|none|transparent|currentcolor|auto|normal)$/i;
                if (KEYWORD.test(value)) continue;
                if (value.includes("var(--qt-")) continue;
                offenders.push(`${block.selector} → ${text}`);
            }
        }
        expect(
            offenders,
            "菜单壳与菜单项的取值必须来自 `var(--qt-*)` —— 写死值不会跟随主题与圆角风格",
        ).toEqual([]);
    });
});

/*
 * 菜单表面必须挂在文档流之外（G4）。
 *
 * 【它防的是什么】参数编辑器工具栏的三个下拉曾经完全打不开：菜单被排布在
 * y 483–541，而它所在的布局盒只到 y 484 —— **可视高度 0px**。原因是菜单用了
 * 相对触发元素的 `position: absolute`，于是被沿途 9 层 `overflow: hidden`
 * （面板工具栏 → 停靠 slot/tabset/pane/split/root → 应用外壳 → body）逐层裁掉。
 * 这类 bug 在代码里看不出任何异常：DOM 在、坐标对、`getBoundingClientRect`
 * 返回真值，只是**一个像素都画不出来**。
 *
 * 【判据】菜单壳要么挂到 `document.body`（portal），要么是 `position: fixed`
 * 且没有任何祖先给它建立包含块 —— 后者不可静态判定，且离被裁只差一个
 * `transform`。因此本门禁要求**拥有菜单壳的文件必须 portal 它**：这是唯一
 * 与祖先样式无关、可以一眼判定的形态。
 */
describe("菜单表面必须挂在文档流之外", () => {
    /** 菜单壳类名：`hs-menu` 后面不接 `__`（元素）或 `--`（变体）。 */
    const SHELL_LITERAL = /hs-menu(?!__|--)/;

    test("拥有菜单壳的文件必须把它 portal 到 body", () => {
        const offenders: string[] = [];
        for (const file of sourceFiles(/\.tsx$/)) {
            const source = readSource(file, "utf8");
            const kept = stripCached(source, true);
            const literals = [...kept.matchAll(/"([^"\n]*)"|`([^`]*)`/g)].map(
                (m) => m[1] ?? m[2] ?? "",
            );
            if (!literals.some((literal) => SHELL_LITERAL.test(literal))) continue;
            if (!/createPortal\s*\(/.test(source)) offenders.push(file);
        }
        expect(
            offenders,
            "以下文件自己渲染了菜单壳（`hs-menu`），却没有 `createPortal` —— " +
                "菜单留在布局盒里会被沿途任何一层 `overflow: hidden` 裁掉（实测可视高度 0px）。" +
                "请 portal 到 `document.body`，或改用 `AppContextMenu` / `AppAnchoredMenu`（它们自带 portal）",
        ).toEqual([]);
    });

    test("菜单壳不得使用文档流内的定位", () => {
        /*
         * 两条独立的走法，各自都能把菜单钉回布局盒里：
         *   - 在类名里写 `absolute` / `top-[calc(`（直接回到 in-flow）；
         *   - 用 `hs-menu--submenu` —— 那个变体是**父菜单内部的子面板**专用的
         *     （它必须相对触发项做百分比定位，因此留在父壳里），拿它做工具栏
         *     下拉就是这次 bug 的原样复现。
         */
        const offenders: string[] = [];
        for (const file of sourceFiles(/\.tsx$/)) {
            const source = readSource(file, "utf8");
            const kept = stripCached(source, true);
            for (const literal of kept.matchAll(/"([^"\n]*)"|`([^`]*)`/g)) {
                const value = literal[1] ?? literal[2] ?? "";
                if (!SHELL_LITERAL.test(value)) continue;
                if (/\babsolute\b|top-\[calc\(/.test(value)) {
                    offenders.push(`${file}: 「${value.trim()}」`);
                }
            }
            // 子面板变体只允许出现在原语内部（src/ui 不在扫描范围里）。
            // 用剥离注释后的源码：说明性注释里提到这个类名不算使用。
            if (stripCached(source).includes("hs-menu--submenu")) {
                offenders.push(`${file}: 使用了 hs-menu--submenu`);
            }
        }
        expect(
            offenders,
            "菜单壳必须相对视口定位（`position: fixed`，坐标由调用方算好下发）。" +
                "`hs-menu--submenu` 是父菜单内部的子面板专用变体，不要在工具栏下拉上使用",
        ).toEqual([]);
    });
});

/*
 * portal 与旧滑块的最后防线。
 *
 * Radix Themes 的 --accent-9 只定义在 .radix-themes 上。任何含 Radix 控件的
 * 弹出面必须挂 menuPortalContainer()；旧 .qt-range 若仍被 body portal 使用，
 * thumb 背景必须带 fallback，否则会再次出现"看得见轨道、看不见滑块头"。
 */
describe("菜单 portal 与 .qt-range fallback", () => {
    test("FadeContextMenu 使用 menuPortalContainer()，不再直接 portal 到 body", () => {
        const source = readSource(
            join("src", "components", "layout", "timeline", "FadeContextMenu.tsx"),
            "utf8",
        );
        expect(source).toContain("menuPortalContainer()");
        expect(source).not.toContain("document.body");
        expect(source).not.toContain('type="range"');
    });

    test(".qt-range 的 thumb 背景引用 Radix 变量时必须自带 fallback", () => {
        const css = readSource(TOKEN_CSS, "utf8");
        const offenders: string[] = [];
        for (const block of cssBlocks(css)) {
            if (!block.selector.includes(".qt-range")) continue;
            if (!block.selector.includes("thumb")) continue;
            for (const match of block.body.matchAll(/background(?:-color)?:\s*([^;]+);/g)) {
                const value = match[1].trim();
                if (!value.includes("var(--accent-")) continue;
                if (!hasVarFallback(value)) offenders.push(`${block.selector} → ${value}`);
            }
        }
        expect(
            offenders,
            "旧 range 的 thumb 若不慎挂在 body portal 下，无 fallback 的 var(--accent-9) 会整条失效",
        ).toEqual([]);
    });
});

/*
 * 菜单滚动模型与"只剩一套菜单表面"的门禁（G-1 … G-6）。
 *
 * 【为什么这些必须由机制兜住】它们全是"删掉不会有任何报错、只会让手感悄悄变回去"
 * 的东西：删掉 scrollbar-width: none，滚动条回来；给提示行加个 padding，它就占位；
 * 重新引入一个 Radix 菜单，两套键盘模型重新分叉。没有门禁时，下一个人的合理改动
 * 就是下一次回归。
 *
 * G-7（条目树基线）不在本文件：它要真浏览器，见 scripts/menu-tree-baseline.mjs。
 */
describe("菜单滚动模型的门禁", () => {
    /** 取某个选择器**完全相等**的规则块。 */
    function blockOf(selector: string) {
        return cssBlocks(readSource(TOKEN_CSS, "utf8")).find(
            (block) => block.selector === selector,
        );
    }

    /** 规则块里某条声明的取值。 */
    function valueOf(selector: string, property: string): string | null {
        const block = blockOf(selector);
        if (!block) return null;
        const match = block.body.match(new RegExp("(?:^|;)\\s*" + property + "\\s*:\\s*([^;]+)"));
        return match ? match[1].trim() : null;
    }

    test("G-1 菜单壳没有原生竖直滚动条", () => {
        // I1 的唯一实现点。删掉这一行不会有任何报错 —— 滚动条只是回来。
        expect(valueOf(".hs-menu", "scrollbar-width"), "壳必须声明 scrollbar-width: none").toBe(
            "none",
        );
        // 自绘滚动条同样不允许：本仓实测分数 DPR 下拖拽映射会放大 dpr² 倍。
        expect(
            /*
             * 三条限制缺一不可：
             *   ① 先剥注释 —— `.hs-menu` 的说明里就写着"不用 ::-webkit-scrollbar"；
             *   ② `[^{}]*` 不许跨规则块，否则全局的
             *      `html[data-input="touch"] ::-webkit-scrollbar` 会被算进来；
             *   ③ `.hs-menu` 后面不许接 `__`/`--`，否则 `.hs-menu__scroll-hint`
             *      会被当成壳。
             */
            /(^|[\s,])\.hs-menu(?!__|--)[^{}]*::-webkit-scrollbar/.test(
                readSource(TOKEN_CSS, "utf8").replace(/\/\*[\s\S]*?\*\//g, ""),
            ),
            "不得用 ::-webkit-scrollbar 自绘菜单滚动条",
        ).toBe(false);
    });

    test("G-2 提示行零占位（sticky + height: 0）", () => {
        // I3：提示行出现 / 消失时，菜单高度、内容位置、scrollHeight 都不能变。
        expect(valueOf(".hs-menu__scroll-hint", "position")).toBe("sticky");
        expect(valueOf(".hs-menu__scroll-hint", "height")).toBe("0");
        // 命中区在 ::after 上：宿主盒高是 0，0 高的元素永远打不中。
        expect(blockOf(".hs-menu__scroll-hint::after"), "提示行必须有 ::after 命中区").toBeTruthy();
        expect(valueOf(".hs-menu__scroll-hint::after", "height")).toBe(
            "var(--qt-menu-scroll-hint-h)",
        );
    });

    test("G-3 菜单壳不再自己留内边距", () => {
        /*
         * sticky 的约束盒是父元素的**内容盒**：壳留 4px 内边距，提示行就跟着内缩
         * 4px，边缘露出一条没被渐变的空白（实测 165 vs 期望 161）。
         */
        expect(valueOf(".hs-menu", "padding"), "壳的 padding 必须搬到 .hs-menu__content").toBe("0");
        expect(valueOf(".hs-menu__content", "padding"), "内容层必须持有内边距").not.toBeNull();
    });

    test("G-4 移动端 sheet 只命中**已打开**的菜单", () => {
        /*
         * data-hs-context-menu 有**两种**写法：带 =1 的是已打开的菜单表面，无值的是
         * 常驻的锚点容器。写成不带值的属性选择器会把 8 个锚点容器一起套上 sheet 装饰
         * （实测：radius 16px + shadow 0 -12px + bottom: 0）。
         */
        const css = readSource(TOKEN_CSS, "utf8");
        expect(css).toContain('html[data-form="mobile"] [data-hs-context-menu="1"]');
        expect(css).not.toMatch(/\[data-form="mobile"\] \[data-hs-context-menu\]\s*\{/);
        // 住在 sheet 里的菜单与子面板不做 sheet 变换。
        expect(css).toContain(':not([data-hs-menu-inline="1"])');
    });

    test("G-5 不得再出现 Radix 菜单（I10）", () => {
        /*
         * 全仓只剩**一套**菜单表面。两套的时候：键盘两套、滚动两套、定位两套、
         * CSS 两套、门禁两套 —— 而"哪一套生效"取决于用户点的是菜单栏还是右键。
         * Select 不在此列：role="listbox" 的表单控件不是命令菜单。
         */
        const offenders: string[] = [];
        for (const file of sourceFiles(/\.tsx$/)) {
            const source = stripCached(readSource(file, "utf8"));
            if (source.includes("<DropdownMenu.")) offenders.push(file);
        }
        expect(
            offenders,
            "以下文件仍在用 Radix 的 DropdownMenu —— 请改用 AppContextMenu / " +
                "AppAnchoredMenu / AppSubMenu（条目数据用 AppMenuItemSpec）",
        ).toEqual([]);
    });

    test("G-6 提示行只有一处实现", () => {
        // 第二份"滚动提示"出现时，两套的可见性判据一定会分叉。
        const offenders: string[] = [];
        for (const file of sourceFiles(/\.tsx?$/)) {
            if (file === join(UI_DIR, "MenuScrollScope.tsx")) continue;
            const source = stripCached(readSource(file, "utf8"), true);
            if (source.includes("hs-menu__scroll-hint")) offenders.push(file);
        }
        expect(offenders, "hs-menu__scroll-hint 只允许出现在 ui/MenuScrollScope.tsx").toEqual([]);
    });

    test("每个自渲染的菜单表面都包了 MenuScrollScope（I11）", () => {
        /*
         * 判据取自结构事实：挂了 hs-menu 壳的文件，要么通过三个原语（它们在内部
         * 渲染 MenuScrollScope），要么自己写一层。漏掉一处的症状是"这张菜单有滚动
         * 条/滚不动却没提示"，用户不知道还能往下翻。
         */
        const PRIMITIVES = /AppContextMenu|AppAnchoredMenu|AppSubMenu/;
        const offenders: string[] = [];
        for (const file of sourceFiles(/\.tsx$/)) {
            if (file.startsWith(UI_DIR)) continue;
            const source = readSource(file, "utf8");
            // 保留字符串（类名就在里面），只剥注释。hs-menu 后面必须是引号或空白 ——
            // 这样 hs-menu__item / hs-menu--submenu 不算"拥有壳"。
            const kept = stripCached(source, true);
            if (!/(^|["'\s])hs-menu(?=["'\s])/.test(kept)) continue;
            if (PRIMITIVES.test(source)) continue;
            if (source.includes("MenuScrollScope")) continue;
            offenders.push(file);
        }
        expect(
            offenders,
            "自己渲染菜单壳的文件必须包一层 MenuScrollScope（内边距与提示行都在它里面）",
        ).toEqual([]);
    });
});

/*
 * ── 菜单项的禁用态只能用 aria-disabled ──────────────────────────────────────
 *
 * 【为什么是结构门禁而不是一条注释约定】禁用项必须仍能被指针点亮，而原生
 * `<button disabled>` 在 Chromium 上**根本不派发** mouseenter / mousemove ——
 * 也就是说"写了 disabled"这件事会**静默地**抹掉悬停带，让禁用命令退化成
 * 分组标题。这个退化不报错、不崩，只会在某一张菜单里悄悄发生（本轮报告 4
 * 就是它，六处手写菜单里只有两处踩到）。所以判据必须是"渲染处没有这个属性"。
 *
 * 【为什么用 TypeScript 语法树而不是正则】`disabled={` 也会出现在 props 传递里
 * （`<MenuItem disabled={entry.disabled} />`），而那**不是** DOM 属性。正则分不清
 * "传给组件的 prop"与"落在 .hs-menu__item 上的属性"，只能靠 JSX 结构区分。
 */
test("菜单项的禁用态只用 aria-disabled", () => {
    const offenders: string[] = [];
    const files = walkCached("src").filter(
        (file) => /\.tsx$/.test(file) && !/\.test\.tsx$/.test(file),
    );
    for (const file of files) {
        const source = readSource(file, "utf8");
        if (!source.includes("hs-menu__item")) continue;
        const sf = ts.createSourceFile(
            file,
            source,
            ts.ScriptTarget.Latest,
            true,
            ts.ScriptKind.TSX,
        );
        const lineOf = (node: ts.Node): number =>
            sf.getLineAndCharacterOfPosition(node.getStart(sf)).line + 1;
        const visit = (node: ts.Node): void => {
            if (ts.isJsxOpeningElement(node) || ts.isJsxSelfClosingElement(node)) {
                const attrs = node.attributes.properties.filter(ts.isJsxAttribute);
                const classAttr = attrs.find((attr) => attr.name.getText(sf) === "className");
                const classText = classAttr?.initializer?.getText(sf) ?? "";
                if (classText.includes("hs-menu__item")) {
                    const native = attrs.find((attr) => attr.name.getText(sf) === "disabled");
                    if (native !== undefined) offenders.push(`${file}:${lineOf(native)}`);
                }
            }
            ts.forEachChild(node, visit);
        };
        visit(sf);
    }
    expect(
        offenders,
        "菜单项请用 aria-disabled + data-disabled：原生 disabled 不派发 mouseenter，" +
            "禁用项会静默失去悬停带，与分组标题再也分不开",
    ).toEqual([]);
});

/*
 * ── 参数编辑器工具条的图标按钮也一律 accent ────────────────────────────────
 *
 * 【为什么同一判据要覆盖两处】报告 5 是 MIDI 工具条上的回归，但"这一排里
 * neutral 与禁用态同属灰档"是**这一族按钮**的性质，不是某一个面板的性质。
 * 参数编辑器工具条目前全部正确 —— 这条门禁是把它钉住，而不是修它。
 *
 * 【判据为什么是"必须声明 emphasis"而不是"必须等于 accent"】声明了才谈得上
 * 取值。原语在缺省时回落到 neutral，于是"忘了写"与"故意写 neutral"在 DOM 上
 * 无法区分 —— 前者才是真实风险。若某处确实需要 neutral，正确做法是在这里
 * 登记一行豁免并写明理由（豁免表本身也是文档），而不是让它悄悄通过。
 */
test("参数编辑器工具条的图标按钮一律声明 emphasis", () => {
    const offenders: string[] = [];
    const files = walkCached(join("src", "components", "layout", "pianoRoll")).filter(
        (file) => /\.tsx$/.test(file) && !/\.test\.tsx$/.test(file),
    );
    for (const file of files) {
        const sf = ts.createSourceFile(
            file,
            readSource(file, "utf8"),
            ts.ScriptTarget.Latest,
            true,
            ts.ScriptKind.TSX,
        );
        const visit = (node: ts.Node): void => {
            if (ts.isJsxOpeningElement(node) || ts.isJsxSelfClosingElement(node)) {
                if (node.tagName.getText(sf) === "AppIconButton") {
                    const attrs = node.attributes.properties.filter(ts.isJsxAttribute);
                    if (!attrs.some((attr) => attr.name.getText(sf) === "emphasis")) {
                        const line = sf.getLineAndCharacterOfPosition(node.getStart(sf)).line + 1;
                        offenders.push(`${file}:${line}`);
                    }
                }
            }
            ts.forEachChild(node, visit);
        };
        visit(sf);
    }
    expect(
        offenders,
        "参数编辑器工具条的图标按钮必须显式声明 emphasis（通常 accent）：同一排里 " +
            'neutral 与禁用态同属灰档，掉回 neutral 的那一枚会被读成"不能用"。' +
            "若确有例外，请在本用例里登记豁免并写明理由",
    ).toEqual([]);
});

/*
 * ── 测试文件名必须指向它测的那个模块 ────────────────────────────────────────
 *
 * 【为什么】`strokeCommit.test.tsx` 测的是 `useLiveParamEditing` —— 文件名里没有
 * 任何被测对象的名字，于是没人能从文件名判断"改这个模块要跑哪一份测试"。而它恰恰
 * 是预览与提交之间唯一的那道门：读它的人可能只有一次机会，而名字什么都没说。
 *
 * 【判据】`<模块名>[.<场景>].test.tsx` 的 `<模块名>` 必须在同目录存在同名源文件。
 * 只看 `pianoRoll` 子树：那里是这条债的发生地，也是测试与实现一对一最严格的地方；
 * 全仓推行需要先给"一个测试测多个模块"的合法情形定一条规则，那是另一件事。
 */
test("测试文件名必须指向同目录里真实存在的模块", () => {
    const root = join("src", "components", "layout", "pianoRoll");
    const missing: string[] = [];
    const visit = (dir: string): void => {
        for (const entry of readdirSync(dir)) {
            const full = join(dir, entry);
            if (statSync(full).isDirectory()) {
                visit(full);
                continue;
            }
            if (!/\.test\.tsx$/.test(entry)) continue;
            const moduleName = entry.slice(0, -".test.tsx".length).split(".")[0]!;
            const candidates = [`${moduleName}.ts`, `${moduleName}.tsx`];
            if (!candidates.some((name) => existsSync(join(dir, name)))) {
                missing.push(`${full} → 找不到 ${moduleName}.ts(x)`);
            }
        }
    };
    visit(root);
    expect(
        missing,
        "测试文件名必须包含被测模块名（例如 useLiveParamEditing.commit.test.tsx），" +
            "并在文件头写明它测的是谁",
    ).toEqual([]);
});

/*
 * ── 已删除的死导出不得回来 ──────────────────────────────────────────────────
 *
 * 【为什么是墓碑表，而不是"全仓扫死导出"】一次全仓扫描会把几百条**合法**的
 * 导出报成死代码：SDK 的公开面、只为单测而导出的常量、同一文件内自用的辅助。
 * 逐条判断那几百条是一次独立的重构，不是一条门禁能替代的判断 —— 而"门禁报出
 * 三百条、于是被加进静音清单"是比没有门禁更坏的结果。
 *
 * 这里登记的是**本轮真的删掉**的导出，以及它们为什么必须保持删除。每条都是
 * 一次已完成的判断，不是静音开关。
 */
const DELETED_EXPORTS: Record<string, string> = {
    clearCommittedLiveEditOverride:
        "无条件撤下已提交的覆盖层：快照还没追上就把占位拿掉，波形会先退回旧值再跳到新值。" +
        "唯一的合法撤下判据是内容（clearCommittedLiveEditOverrideIfCaughtUp）。" +
        "留着一个没人用的导出，会让下一个人以为「撤下」有两种语义。",
    isPitchSourceClip:
        "「是不是音高来源」的第二个判据。它有两个调用点、各自绕过身份判据，" +
        "正是四个表面各说一套的起点。判据只能有一处：resolveMidiPreviewIdentity。",
};

test("已删除的死导出不得回来", () => {
    const offenders: string[] = [];
    for (const file of walkCached("src").filter((file) => /\.tsx?$/.test(file))) {
        const code = stripCached(readSource(file, "utf8"));
        for (const name of Object.keys(DELETED_EXPORTS)) {
            if (new RegExp(`\\b${name}\\b`).test(code)) offenders.push(`${file}: ${name}`);
        }
    }
    expect(
        offenders,
        Object.entries(DELETED_EXPORTS)
            .map(([name, reason]) => `${name} —— ${reason}`)
            .join("\n"),
    ).toEqual([]);
});

/*
 * ── 窄窗口对话框布局门禁 ──────────────────────────────────────────────────────
 *
 * 【为什么是门禁而不是逐窗跑一遍截图】52 个 AppDialog 的壳层缺陷（没有视口宽度
 * 钳制、页脚不换行、内容被 overflow:hidden 裁掉）修一次就该对全部窗口成立。下面
 * 把三条最容易在下次重构里被改回去的结构事实钉住：壳的宽度钳制、容器查询基座、
 * 以及对话框里"并排控件行必须允许换行"。
 */
describe("窄窗口对话框布局门禁", () => {
    /** 使用了 AppDialog 的源文件（= 全部对话框）。 */
    const dialogFiles = (): string[] =>
        walkCached("src").filter(
            (file) =>
                /\.tsx?$/.test(file) &&
                !/\.test\.tsx?$/.test(file) &&
                readSource(file, "utf8").includes("<AppDialog"),
        );

    test("AppDialog 的宽度钳到视口，页脚可换行，且允许收缩", () => {
        const source = readSource(join("src", "ui", "Dialog.tsx"), "utf8");
        expect(source, "宽度必须钳到 100vw（否则窄窗口被 overflow:hidden 裁掉）").toContain(
            "calc(100vw - 24px)",
        );
        expect(source, "页脚必须可换行（9 个动作的窗口不再顶到右缘）").toContain(
            "app-dialog__footer mt-4 flex shrink-0 flex-wrap",
        );
        expect(source).toContain("minWidth: 0");
    });

    test(".app-dialog 是容器查询容器，并声明窄档规则与分栏原语", () => {
        const css = readSource(join("src", "index.css"), "utf8");
        expect(
            css,
            "容器查询基座缺失：没有 container-type 就没有任何东西能随对话框宽度响应",
        ).toContain("container: app-dialog / inline-size");
        expect(css).toContain("@container app-dialog (max-width: 560px)");
        expect(css).toContain(".hs-dialog-split");
    });

    test("对话框里不得有 ≥200px 的 minWidth 字面量（窄档会把右栏压成一条缝）", () => {
        const offenders: string[] = [];
        for (const file of dialogFiles()) {
            const source = stripCached(readSource(file, "utf8"), true);
            for (const match of source.matchAll(/minWidth\s*[:=]\s*\{?\s*(\d+)/g)) {
                if (Number(match[1]) >= 200) offenders.push(`${file}: minWidth ${match[1]}`);
            }
        }
        expect(
            offenders,
            "对话框里的 ≥200px minWidth 会随窗口变窄把邻栏压成一条缝。改用 flex / wrap / 容器查询",
        ).toEqual([]);
    });

    test("≤420 窄档：AppField 标签列改为上下排，快捷键行可换行", () => {
        const css = readSource(join("src", "index.css"), "utf8");
        // 360 宽的对话框里定宽标签列会把控件列压到 ~120px：导出格式三段控
        // （144px min-content）实测溢出 7px。窄档必须把标签列让出来。
        expect(css).toContain("@container app-dialog (max-width: 420px)");
        expect(css).toContain(".app-field__row.items-center");
        expect(css).toContain(".app-field__label");
        // 快捷键行 3 个 132px chip + 追加钮 = 296px > 260px 行宽（实测溢出 26px）。
        expect(css).toContain("[data-hs-kb-slots]");
        const field = readSource(join("src", "ui", "Field.tsx"), "utf8");
        expect(field).toContain("app-field__row");
        expect(field).toContain("app-field__label");
        const row = readSource(
            join("src", "components", "layout", "keybindings", "KeybindingsActionRow.tsx"),
            "utf8",
        );
        expect(row).toContain("data-hs-kb-slots");
    });

    test("560 容器查询不再把页脚按钮撑满（常态 sm/md 不是窄档）", () => {
        const css = readSource(join("src", "index.css"), "utf8");
        const blocks = [
            ...css.matchAll(/@container app-dialog \(max-width: 560px\)\s*\{([\s\S]*?)\n\}/g),
        ]
            .map((match) => match[1])
            .join("\n");
        expect(blocks, "560 容器查询必须仍在（DialogSplit 上下堆叠靠它）").not.toBe("");
        expect(
            blocks,
            "页脚按钮不得再被绝对宽度查询撑满：sm 内容盒 352 / md 472 永远命中 560 档",
        ).not.toContain(".app-dialog__footer");
        expect(blocks).not.toMatch(/\.app-button[\s\S]{0,80}flex:\s*1/);
        // 触摸形态的等宽 footer 是另一套已定设计，必须保留。
        expect(css).toContain('html[data-form="mobile"] .app-dialog__footer .app-button');
    });

    test("被压缩的信号是 data-dialog-compressed；420 的 AppField 规则受它门控", () => {
        const css = readSource(join("src", "index.css"), "utf8");
        const block =
            css.match(/@container app-dialog \(max-width: 420px\)\s*\{([\s\S]*?)\n\}/)?.[1] ?? "";
        expect(block).not.toBe("");
        const fieldLines = block
            .split("\n")
            .filter((line) => line.includes(".app-field__row.items-center"));
        expect(fieldLines.length).toBeGreaterThan(0);
        expect(
            fieldLines.every((line) => line.includes("data-dialog-compressed")),
            "AppField 的上下排规则必须只对『真的被压窄』的对话框生效（常态 sm 不再命中）",
        ).toBe(true);
        const kbLines = block.split("\n").filter((line) => line.includes("[data-hs-kb-row]"));
        expect(kbLines.every((line) => line.includes("data-dialog-compressed"))).toBe(true);

        const dialog = readSource(join("src", "ui", "Dialog.tsx"), "utf8");
        expect(dialog).toContain("useDialogCompressed");
        expect(dialog).toContain("data-dialog-compressed");
        const hook = readSource(join("src", "ui", "useDialogWidthTier.ts"), "utf8");
        expect(hook).toContain("export function useDialogCompressed");
        expect(hook).toContain("element.offsetWidth");
    });

    test("矮窗口：壳层压缩 + 480px 高度兜底 + 预览走低档", () => {
        const css = readSource(join("src", "index.css"), "utf8");
        expect(css).toContain("@media (max-height: 560px)");
        expect(css).toContain("--dialog-content-padding: 16px");
        const dialog = readSource(join("src", "ui", "Dialog.tsx"), "utf8");
        expect(dialog).toContain("max(86vh, 480px)");
        const pane = readSource(
            join("src", "components", "layout", "vibrato", "VibratoPreviewPane.tsx"),
            "utf8",
        );
        expect(pane).toContain("previewCanvasHeight(viewportHeight, previewHeightCap)");
        expect(pane, "旧的 72 下限（400×0.18=72 锁死）不得回来").not.toContain("Math.max(72");
        const logic = readSource(
            join("src", "components", "layout", "vibrato", "vibratoDialogLogic.ts"),
            "utf8",
        );
        expect(logic).toContain("viewportHeight < 560");
        expect(logic).toContain("short ? 44 : 72");
        const vibrato = readSource(
            join("src", "components", "layout", "VibratoDialog.tsx"),
            "utf8",
        );
        expect(vibrato).toContain("data-hs-vibrato-editor");
    });

    test("对话框里 align=center + gap=2 的 Flex 行必须允许换行", () => {
        const offenders: string[] = [];
        for (const file of dialogFiles()) {
            const source = stripCached(readSource(file, "utf8"), true);
            for (const match of source.matchAll(/<Flex\b[^>]*>/g)) {
                const tag = match[0];
                if (
                    tag.includes('align="center"') &&
                    tag.includes('gap="2"') &&
                    !tag.includes("wrap=")
                ) {
                    offenders.push(`${file}: ${tag.replace(/\s+/g, " ").slice(0, 90)}`);
                }
            }
        }
        expect(offenders, "并排控件行不可换行 → 窄窗口只能横向溢出被裁").toEqual([]);
    });
});

describe("颤音预览纵轴的拟合时机", () => {
    const source = readSource(
        join("src", "components", "layout", "vibratoDialog", "useVibratoDialogModel.tsx"),
        "utf8",
    );

    test("handleSave 不写预览标尺", () => {
        const body = source.match(/function handleSave\(\) \{[\s\S]*?\n {4}\}/)?.[0] ?? "";
        expect(body, "handleSave 应能找到").not.toBe("");
        expect(body, "保存不得调用 fitPreviewAxis").not.toContain("fitPreviewAxis");
        expect(body, "保存不得直接写 previewHalfCents").not.toContain("setPreviewHalfCents");
    });

    test("appliedHalfCents 不用 draft?.id 当「换预设」的代理", () => {
        expect(source).not.toContain("[original, draft?.id, appliedRefitToken]");
        expect(source).toContain("[original, previewAxisEpoch, appliedRefitToken]");
        expect(source).toContain("const [previewAxisEpoch, setPreviewAxisEpoch] = useState(0);");
    });

    test("换预设的四个入口都走 reseedPreviewAxis", () => {
        const count = source.match(/reseedPreviewAxis\(/g)?.length ?? 0;
        expect(count).toBeGreaterThanOrEqual(4);
    });
});
