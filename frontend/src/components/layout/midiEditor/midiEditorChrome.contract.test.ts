/**
 * 契约门禁（从 `midiEditorChrome.test.ts` 拆出，见 I639）。
 *
 * 拆分只按表面分组，不改断言：失败时文件名直接说明是哪一块表面。
 */
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import {
    ROOT,
    MIDI_DIR,
    MIDI_MODEL_FILES,
    midiProductFiles,
    walkSources,
    sourceCorpus,
    countMatches,
    strippedSource,
    source,
    midiSource,
    midiProductTree,
} from "../../../test/midiEditorChromeHarness";
describe("门禁：面板模型的每一份都读得完", () => {
    it("G-FILE-BUDGET：生产文件 ≤190，单文件 ≤40KB（测试 ≤60KB）", () => {
        /*
         * 【为什么是文件数】拆分与合并本身没有对错；失控的拆分才会让"读哪一份"变成
         * 猜谜。上限按"一个人一天能读完"估算，低于它时每个文件都还有一个主题。
         */
        const production = midiProductTree();
        expect(production.length).toBeLessThanOrEqual(190);
        for (const name of production) {
            expect(
                readFileSync(join(MIDI_DIR, name), "utf8").length,
                name + " 超过 40KB",
            ).toBeLessThanOrEqual(40 * 1024);
        }
        const tests = readdirSync(MIDI_DIR).filter((name) => /\.test\.(ts|tsx)$/.test(name));
        for (const name of tests) {
            expect(
                readFileSync(join(MIDI_DIR, name), "utf8").length,
                name + " 超过 60KB",
            ).toBeLessThanOrEqual(60 * 1024);
        }
    });

    it("G-TYPOGRAPHY-ROLES：面板不自己拼字号 + 颜色", () => {
        /*
         * 旧面板用 `text-qt-xs text-qt-text-muted` 手拼出"说明文字"：字号一档、颜色一档，
         * 两处各写一次。于是同一句话在检查器里是 12px、在对话框里是 11px，而"说明文字"
         * 这个角色在代码里根本不存在。`hs-type-caption` 是共享的角色类（见 index.css）。
         */
        const files = midiProductTree().map((name) => midiSource(name));
        expect(files.length).toBeGreaterThan(150);
        const offenders = files.filter((code) => /text-qt-xs text-qt-text-muted/.test(code));
        expect(offenders.length, "又手拼了字号 + 颜色").toBeLessThanOrEqual(0);
        /*
         * 命令带的分组标题 / 等宽必须走共享角色（它是命令索引的替代品）。
         *
         * 【为什么标题是 hs-menu__label 而不是 hs-type-section】它是一张**菜单形态**
         * 的浮层，分组标题就该与菜单里的分组标题同一个规格（11px / 600 / 弱化）。
         * hs-type-section 是面板分节标题（12px / 600），比菜单标题大一档 ——
         * 浮层里用面板标题会让"这一组"看起来比"这一项"重。
         */
        const palette = midiSource("MidiCommandPalette.tsx");
        expect(palette).toContain("hs-menu__label");
        expect(palette).toContain("hs-type-mono");
        // 行标签与"禁用 / 位置"列也必须走角色类，不得回到 hs-type-xs（不存在）。
        expect(palette).not.toContain("hs-type-xs");
    });

    it("G-CONTROL-TIER：文字按钮与图标按钮同一档", () => {
        /*
         * 图标按钮是 24px（`--qt-ctl-sm`）；文字按钮此前用同一个档位，于是"图标 + 文字"
         * 并排时文字那枚矮一截。两者现在都读 `--qt-ctl-md`（同一套控件档位）。
         */
        const toolbar = source(join("components", "layout", "shared", "PanelToolbar.tsx"));
        expect(toolbar).toContain("var(--qt-ctl-md)");
        // 真禁用：不是"看起来灰"。
        expect(toolbar).toContain("disabled={disabled}");
        expect(toolbar).toContain("aria-disabled");
    });

    it("G-MODEL-SIZE：两个 MIDI 目录的每个源文件都不超过 700 行", () => {
        /*
         * 【为什么从"四份装配文件"扩到"两个目录"】上一版只钉了模型的那四份，于是
         * 注册表、命令实现、手势处理器可以各自长到一千多行而门禁仍然绿 —— 而它们
         * 正是"改一个禁用条件要翻两千行"的那几份。判据必须是**目录级**的：不点名，
         * 才不会在拆分 / 改名之后静默失效。
         */
        const features = join(ROOT, "features", "midiEditor");
        const files = [
            ...midiProductTree().map((name) => join(MIDI_DIR, name)),
            ...readdirSync(features)
                .filter((name) => /\.(ts|tsx)$/.test(name) && !/\.test\./.test(name))
                .map((name) => join(features, name)),
        ];
        // 扫描下界：两个目录加起来必须真的读到一百多份文件。
        expect(files.length, "扫描的文件数不对：判据可能退化了").toBeGreaterThan(150);
        const offenders = files
            .map((file) => ({ file, lines: readFileSync(file, "utf8").split("\n").length }))
            .filter((entry) => entry.lines > 700);
        expect(offenders, "单文件超过 700 行（项目规范的 2 倍阈值）").toEqual([]);

        // 模型的四份装配文件仍在清单里（否则改名会让上面那条少扫四份）。
        for (const name of MIDI_MODEL_FILES) {
            expect(files, name + " 不在扫描范围里").toContain(join(MIDI_DIR, name));
        }
    });
});

describe("★ 门禁：一个时间律（I200–I203）", () => {
    /** 时间模型要扫描的源文件：两个 MIDI 目录 + 时间轴的 Loop 渲染。 */
    function timeModelFiles(): string[] {
        const files = midiProductFiles().map((name) => join(MIDI_DIR, name));
        const features = join(ROOT, "features", "midiEditor");
        for (const name of readdirSync(features)) {
            if (/\.(ts|tsx)$/.test(name) && !/\.test\./.test(name))
                files.push(join(features, name));
        }
        files.push(join(ROOT, "utils", "loopRender.ts"));
        return files;
    }

    it("G-CLIP-WINDOW-ONE-TRUTH：窗口算术只有一份（I200）", () => {
        const files = timeModelFiles();
        /*
         * 【扫描下界】正则失效时 `offenders` 会恒为空数组 —— 那就是一条永远绿的
         * 门禁。下界让"扫描本身没跑起来"也变成红。
         */
        expect(files.length).toBeGreaterThan(150);
        /*
         * 【唯一的例外】`midiCurveDomain` 里的 `srcTotalLen` 是**音高镜像的轴长**
         * （倒放时 `srcTotalLen − rel`），不是回绕周期。它与后端
         * `trim_and_resample_midi` 的镜像轴逐字对齐，换成"放置长度 × 速率"会
         * 在"调用方传进来的是存储窗口而不是派生窗口"时悄悄改行为。
         */
        const allowed = new Set([join(ROOT, "features", "midiEditor", "midiCurveDomain.ts")]);
        const offenders: string[] = [];
        for (const file of files) {
            if (allowed.has(file)) continue;
            const code = strippedSource(file);
            /*
             * 自己减出"源窗口跨度"就是第二份周期。唯一允许的地方是
             * `features/timeline/clipConsumption` —— 它不在扫描集里，因为它就是那份实现。
             */
            if (/source(?:Start|End)Sec\s*-\s*[\w.?!]*source(?:Start|End)Sec/.test(code)) {
                offenders.push(file);
            }
        }
        expect(offenders, "有人在自己减窗口跨度（那是第二份周期）").toEqual([]);

        /*
         * 退役的符号一个都不许留。留一个就是一个"以前这里有过东西"的钩子，
         * 而它会被挂回去。
         */
        const corpus = sourceCorpus();
        expect(corpus.length).toBeGreaterThan(100_000);
        for (const symbol of [
            "MidiItemWindow",
            "midiLoopCycleSec",
            "takeSecToProjectSec",
            "sourceToProjectClamped",
        ]) {
            expect(countMatches(corpus, symbol), symbol + " 应该已经退役").toBe(0);
        }
        // 而且唯一实现必须在它该在的地方。
        expect(strippedSource(join(ROOT, "features", "timeline", "clipConsumption.ts"))).toContain(
            "export function resolveClipConsumption(",
        );
    });

    it("G-TAKE-CYCLE：卷帘的周期来自 take 的内容长度（I201）", () => {
        const target = strippedSource(join(MIDI_DIR, "midiItemTarget.ts"));
        expect(target).toContain("resolveClipConsumption(");
        /*
         * 这一行就是那条缺陷的全部修复。少了它，周期只能退回"存储的源窗口跨度"
         * —— 改过内容长度之后它就是旧值，而界面上没有任何东西会说这件事。
         */
        expect(target).toContain("contentLengthSec: boundary.midiTakeLengthSec");
        // 目标里带的必须是消费描述（不是某个"窗口"）。
        expect(target).toContain("readonly consumption: ClipConsumption;");
    });

    it("G-WORLD-IS-TAKE：画布的世界只由这条 take 决定（I203）", () => {
        const derived = strippedSource(join(MIDI_DIR, "useMidiEditorDerived.ts"));
        expect(derived).toContain("canvasLengthSec");
        /*
         * 【为什么连能力层也查】算出来就一定会有人用。工程末端留在能力层里，
         * 下一个需要"一个比 take 大的数"的人会直接拿到它 —— 而那就是 320 秒的
         * 世界重新长出来的方式。
         */
        expect(derived, "画布又读工程末端了").not.toContain("projectLengthSec");
        expect(
            strippedSource(join(MIDI_DIR, "useMidiEditorCapabilities.ts")),
            "工程末端还在能力层里",
        ).not.toContain("projectLengthSec");
        // 画布长度的两条输入都必须在（下界：不是空实现）。
        expect(derived).toContain("MIDI_DRAFT_ITEM_BARS");
        expect(derived).toContain("takeExtent.endSec");
    });
});

describe("★ 门禁：一个量一个夹取（I209）", () => {
    const CLAMPS = join(ROOT, "features", "midiEditor", "clamps.ts");

    /** 这些符号只允许在 `clamps.ts` 里被**定义**。 */
    const CANONICAL = [
        "clampNoteVelocity",
        "clampPitchValue",
        "clampChannelMask",
        "clampMidiChannel",
        "clampControllerValue",
    ];

    /** 这些旧名字不许再有第二份定义（保留的只是委托别名）。 */
    const RETIRED = ["clampVelocity", "clampPitch", "clampMask", "clampPitchSourceMask"];

    function midiFiles(): string[] {
        const files = midiProductFiles().map((name) => join(MIDI_DIR, name));
        const features = join(ROOT, "features", "midiEditor");
        for (const name of readdirSync(features)) {
            if (/\.(ts|tsx)$/.test(name) && !/\.test\./.test(name))
                files.push(join(features, name));
        }
        return files;
    }

    it("G-ONE-CLAMP：夹取函数只有一份定义（I209）", () => {
        const files = midiFiles();
        expect(files.length).toBeGreaterThan(150);
        const offenders: string[] = [];
        for (const file of files) {
            if (file === CLAMPS) continue;
            const code = strippedSource(file);
            for (const symbol of CANONICAL) {
                if (new RegExp("export function " + symbol + "\\(").test(code)) {
                    offenders.push(file + " 又定义了 " + symbol);
                }
            }
        }
        expect(offenders, "同一个量出现了第二份夹取").toEqual([]);

        /*
         * 退役的四个名字：允许"委托别名"（一行 return），不允许**函数体里有算术**。
         * 判据是"花括号里有没有 Math."，而不是"名字出现过没有" —— 名字出现过恰恰
         * 是我们要的（调用点都改成了它们）。
         */
        const withArithmetic: string[] = [];
        for (const file of files) {
            const code = strippedSource(file);
            for (const symbol of RETIRED) {
                const pattern = new RegExp(
                    "function " + symbol + "\\s*\\([^)]*\\)\\s*:?[^{]*\\{([\\s\\S]{0,400}?)\\}",
                );
                const body = pattern.exec(code)?.[1];
                if (body != null && /Math\./.test(body)) withArithmetic.push(file + " → " + symbol);
            }
        }
        expect(withArithmetic, "旧名字下面还藏着第二份算术").toEqual([]);

        // 而且那份唯一的实现必须真的在（扫描下界：不是空文件）。
        const clamps = strippedSource(CLAMPS);
        for (const symbol of CANONICAL) {
            expect(clamps, "clamps.ts 缺 " + symbol).toContain("export function " + symbol + "(");
        }
    });

    /*
     * ★ 2026-12-09：**字面量**也是第二份夹取（G-ONE-CLAMP-LITERAL）。
     *
     * 上一轮的门禁只查"有没有第二个同名函数"。于是 `Math.max(0, Math.min(127, …))`
     * 在两个 MIDI 目录里又写了 **34 处** —— 它们各自决定坏值怎么办（有的给 0、
     * 有的给 NaN、有的不取整），而门禁一直是绿的。
     *
     * 判据：除了 `clamps.ts`，产品代码里不许出现这三个模式中的任何一个。
     */
    it("G-ONE-CLAMP-LITERAL：物理域没有字面量夹取（I308）", () => {
        const files = midiFiles();
        const patterns = [
            /Math\.max\(\s*0\s*,\s*Math\.min\(\s*127/,
            /Math\.min\(\s*127\s*,\s*Math\.max\(\s*0/,
            /Math\.min\(\s*15\s*,\s*Math\.max\(\s*0/,
            /Math\.max\(\s*0\s*,\s*Math\.min\(\s*15/,
        ];
        const offenders: string[] = [];
        for (const file of files) {
            if (file === CLAMPS) continue;
            const code = strippedSource(file);
            for (const pattern of patterns) {
                const hit = pattern.exec(code);
                if (hit) offenders.push(file + " → " + hit[0]);
            }
        }
        expect(offenders, "又出现了字面量夹取（应当走 clamps.ts）").toEqual([]);
        // 扫描下界：两个目录加起来有上百个产品文件，正则失效时不许静默变绿。
        expect(files.length).toBeGreaterThan(150);
    });

    it("G-ONE-GRID-VOCABULARY：UI 能选出的网格 = 归一化接受的网格（I209）", () => {
        const settings = strippedSource(join(ROOT, "features", "midiEditor", "settings.ts"));
        /*
         * session 的词表有 21 档，MIDI 的控件只摆 13 档。用宽词表做归一化，手改过的
         * 配置可以写进一个**UI 选不出来**的值 —— 下拉框当场显示空白。
         */
        expect(settings).toContain("export function isMidiGridChoice(");
        expect(settings).toContain("grid: isMidiGridChoice(input.grid)");
        expect(settings).toContain("noteLength: isMidiGridChoice(input.noteLength)");
        // 两个设置字段都不许再用宽词表。
        expect(settings).not.toContain("grid: isGridSize(");
        expect(settings).not.toContain("noteLength: isGridSize(");
    });
});

describe("★ 门禁：位置真实性 / 播放窗口 / 表面收敛（I300–I313）", () => {
    it("G-REACHABLE-SEEK：可达层存在且被单独测过（I300）", () => {
        const consumption = strippedSource(
            join(ROOT, "features", "timeline", "clipConsumption.ts"),
        );
        for (const symbol of [
            "projectToSourceInClip",
            "sourceToProjectInClip",
            "nearestReachableLap",
            "seekTargetForSource",
        ]) {
            expect(consumption, "缺 " + symbol).toContain("export function " + symbol + "(");
        }
        // 落点是 number | null —— "没有位置"必须能表达。
        expect(consumption).toContain("): number | null {");
        // 而且必须有专门的用例文件（扫描下界：判据不是"读了一段源码"）。
        expect(
            existsSync(join(ROOT, "features", "timeline", "clipConsumption.reachability.test.ts")),
            "可达层没有用例",
        ).toBe(true);
    });

    it("G-PLAYHEAD-EXISTS：播放头只在窗口之内存在（I301）", () => {
        const wiring = strippedSource(join(MIDI_DIR, "useMidiEditorViewportWiring.ts"));
        // 读取器必须走可达层，不许再全域换算。
        expect(wiring).toContain("projectToSourceInClip(");
        expect(wiring).not.toContain("projectToSource(clip");
        // 四个元素 + 徽标共用同一个 placement（见驱动）。
        const driver = strippedSource(join(MIDI_DIR, "MidiPlayheadDriver.tsx"));
        expect(driver).toContain("readPlayheadPlacement");
        expect(driver).toContain("applyLapBadgeDom(");
        // 用例存在（四个元素 display:none 的判据在那一份里）。
        expect(existsSync(join(MIDI_DIR, "MidiPlayheadDriver.test.tsx"))).toBe(true);
    });

    it("G-LAP-ONE-TRUTH：圈号只有一处来源（I302）", () => {
        /*
         * 七个调用点：标尺拖动 / 空白单击 / 网格步进 / 分割 / 粘贴锚点 /
         * 内容长度对齐 / 菜单与模型的 playheadInClip。任何一处退回全域换算，
         * 就会出现"同一句话两个入口两个答案"。
         */
        const callSites: Array<[string, string]> = [
            ["midiRulerSeek.ts", "resolveMidiSourceSeek"],
            ["midiSeekTarget.ts", "seekTargetForSource"],
            ["midiCommandActions/view.ts", "projectToSourceInClip"],
            ["midiCommandActions/notes.ts", "projectToSourceInClip"],
            ["midiCommandActions/context.ts", "projectToSourceInClip"],
            ["useMidiEditorModel.ts", "projectToSourceInClip"],
            ["useMidiEditorMenu.ts", "projectToSourceInClip"],
        ];
        for (const [name, symbol] of callSites) {
            const path = name.startsWith("midiCommandActions/")
                ? join(MIDI_DIR, "midiCommandActions", name.slice("midiCommandActions/".length))
                : join(MIDI_DIR, name);
            const code = strippedSource(path);
            expect(code, name + " 没有走可达层").toContain(symbol + "(");
            // 全域读取（`projectToSource(` 而不是 `projectToSourceInClip(`）不许回来。
            expect(code, name + " 又读回全域换算").not.toMatch(/[^n]projectToSource\(/);
        }
        /*
         * 【唯一的例外】鬼影层要读**邻居片段**的音符，它们可能落在本片段窗口之外，
         * 因此它必须用总层 —— 这一条把例外写下来，而不是让下一个人去猜。
         */
        const ghosts = strippedSource(join(MIDI_DIR, "midiGhostItems.ts"));
        expect(ghosts).toContain("projectToSource(");
    });

    it("G-WINDOW-BAND-ONLY：窗口只有一个表面（I312）", () => {
        for (const name of ["MidiWindowMarks.tsx", "midiWindowMarkPlan.ts"]) {
            expect(existsSync(join(MIDI_DIR, name)), name + " 仍然存在").toBe(false);
        }
        // 范围带是唯一实现，且由纯规划器驱动。
        const band = strippedSource(join(MIDI_DIR, "MidiPlayWindowBand.tsx"));
        expect(band).toContain("planMidiPlayWindow(");
        expect(band).toContain("data-hs-midi-play-window");
        // 而且它必须真的**挂在标尺里** —— 一个存在但不挂载的组件不是表面。
        expect(strippedSource(join(MIDI_DIR, "MidiEditorArea.tsx"))).toContain(
            "<MidiPlayWindowBand",
        );
        // 画布洗色读同一个规划器（不是第二份判据）。
        const data = strippedSource(join(MIDI_DIR, "useMidiNotesCanvasData.ts"));
        expect(data).toContain("planMidiPlayWindow(");
    });

    it("G-NO-LAYOUT-TAKEOVER：打开编辑器不改写布局（2026-12-10）", () => {
        /*
         * 2026-12-09 的版本在这里派发过 `toggleMaximizeActive`：目标窗体低于 420px
         * 就把整棵布局树换成编辑器自己 —— 时间轴因此从工作区里消失。用户报的现象是
         * 「一导入 MIDI 就关掉时间轴、把编辑器放大」，而根因不是导入：是"打开即给足"。
         *
         * 本产品是人声编辑工具：时间轴是主表面，MIDI 编辑器是副表面。**打开任何面板
         * 都不许改写工作台** —— 布局是用户排的，只有他能动（标题栏按钮 / 快捷键）。
         */
        const opener = strippedSource(join(ROOT, "features", "midiEditor", "openMidiEditor.ts"));
        for (const banned of ["toggleMaximizeActive", "maximizeActive", "maximized"]) {
            expect(opener, "openMidiEditor 又去动最大化了：" + banned).not.toContain(banned);
        }
        // 三步仍在：写绑定 → 开面板 → 聚焦。
        for (const step of ["setMidiEditorBinding(", "openPanel(", "focusForm("]) {
            expect(opener, "缺 " + step).toContain(step);
        }
        // 整片 MIDI 表面（面板产品文件 + features 层）都不许碰停靠系统的最大化。
        const surfaces = [
            ...midiProductFiles().map((name) => join(MIDI_DIR, name)),
            ...walkSources(join(ROOT, "features", "midiEditor")),
        ];
        for (const file of surfaces) {
            const text = strippedSource(file);
            expect(
                text.includes("toggleMaximizeActive") || text.includes("maximizeActive("),
                file + " 动了停靠系统的最大化 —— 打开面板不是改写布局的理由",
            ).toBe(false);
        }
        // 量高度的模块已经删掉：它唯一的用途就是上面那个判断。
        expect(
            existsSync(join(ROOT, "features", "dock", "formGeometry.ts")),
            "formGeometry 又回来了 —— 它是为「打开时量面板高度」而生的",
        ).toBe(false);
    });

    it("G-NO-DUPLICATE-TRANSPORT：工具条不重复全局传输（I306）", () => {
        const toolbar = strippedSource(join(MIDI_DIR, "MidiEditorToolbar.tsx"));
        for (const dead of ["playback.toggle", "playback.stop", "PlayIcon", "StopIcon"]) {
            expect(toolbar, "工具条又出现了 " + dead).not.toContain(dead);
        }
        // 定位留下（它是这个面板自己的动作），并且草稿态禁用。
        expect(toolbar).toContain("midi_transport_locate");
        expect(toolbar).toContain("disabled={shell.clip == null}");
        /*
         * 【没有面板名控件】窗口身份由 dock 标签回答；工具条里再写一次是纯重复，
         * 而且它是横向不足时第一个让位的东西 —— 一个永远先消失的标题不值得存在。
         */
        expect(toolbar, "工具条又出现了面板名控件").not.toContain("panel_midi_editor");
    });

    it("G-ONE-AUDITION-SURFACE：试听只有一个表面（I307）", () => {
        expect(existsSync(join(MIDI_DIR, "MidiPreviewSettingsDialog.tsx"))).toBe(false);
        const settings = strippedSource(join(MIDI_DIR, "MidiSettingsDialog.tsx"));
        // 六节里有一节叫"试听"，而且通道矩阵只出现在"通道"那一节。
        expect(settings).toContain('data-hs-midi-settings-section="sound"');
        /*
         * 【为什么是**一枚**】通道一节现在是一张**三列表**（听 / 看 / 写，I305）：
         * 两枚 4×4 是旧形状（可见一枚、试听一枚），它让"第 13 个是哪一位"
         * 在两枚矩阵之间可以不一致。
         */
        expect(settings.match(/<MidiChannelMatrix/g)?.length ?? 0).toBe(1);
        // 试听参数（增益 / 音色 / 复音）住在这里，不再是第二个对话框。
        for (const key of ["midi_monitor_gain", "midi_monitor_timbre", "midi_monitor_polyphony"]) {
            expect(settings).toContain(key);
        }
        // 联合里没有 preview 这一支。
        const dialogs = strippedSource(join(MIDI_DIR, "midiDialogs.ts"));
        expect(dialogs).not.toContain('kind: "preview"');
        expect(dialogs).toContain("MidiSettingsSection");
    });

    it("G-DRAFT-WINDOW：草稿是未来的片段（I305）", () => {
        const model = strippedSource(join(MIDI_DIR, "useMidiEditorModel.ts"));
        // 物化长度 = max(草稿长度, 内容末端) —— 不是草稿长度本身。
        expect(model).toContain(
            "clampMidiItemLength(Math.max(draftLengthSec, derived.takeLengthSec))",
        );
        // 草稿消费描述带自己的工程域起点（定位与物化同一个窗口）。
        const target = strippedSource(join(MIDI_DIR, "midiItemTarget.ts"));
        expect(target).toContain("resolveDraftConsumption(draftLength, draftStart)");
        expect(target).toContain("readonly startSec: number;");
    });
});
