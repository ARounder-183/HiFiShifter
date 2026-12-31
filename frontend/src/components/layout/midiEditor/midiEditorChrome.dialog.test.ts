/**
 * 第八轮表面 / 对话框（从 `midiEditorChrome.test.ts` 拆出，见 I639）。
 *
 * 拆分只按表面分组，不改断言：失败时文件名直接说明是哪一块表面。
 */
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import {
    ZH,
    ROOT,
    MIDI_DIR,
    midiProductFiles,
    source,
    midiSource,
    laneHandlerSource,
    midiGestureSource,
    commandActionsSource,
    commandRegistrySource,
    stripSourceComments,
} from "../../../test/midiEditorChromeHarness";
describe("第八轮：Take 表面 / 文本工具条 / 三向框选 / 三面板手势", () => {
    it("G-TOOLBAR-SELECT-LABELS：选择器必须有可见名词，图标按钮仍然只有 tooltip", () => {
        /*
         * 上一轮把"图标按钮不要文字"错误地推广到了 ComboBox：网格与默认长度只剩
         * 一个值（`1/16`），没有任何名词，用户只能靠悬停猜它是什么。
         *
         * 现在两类控件两条规则：
         * - 选择器 / 字段：`hs-type-muted` 名词 + 值并排；
         * - 图标按钮：只有图标与 tooltip。
         */
        const toolbar = stripSourceComments(midiSource("MidiEditorToolbar.tsx"));
        expect(toolbar).toContain("<AppSelect");
        expect(toolbar).toContain("<AppIconButton");
        expect(toolbar).toContain('emphasis="accent"');
        expect(toolbar).not.toContain("<ToolbarField");
        expect(toolbar).not.toContain("<ToolbarOptionButton");
        expect(toolbar).not.toContain("MidiSelectionReadout");
        /*
         * 【内容长度不再是工具条字段】它搬进对话框之后（D4），工具条上只剩两个
         * 名词 + 值的控件：网格与音符长度。断言随之收窄 —— 数量变了，规则没变。
         */
        expect(toolbar.match(/hs-type-muted/g)?.length ?? 0).toBeGreaterThanOrEqual(2);
        expect(toolbar).toContain('data-toolbar-control="midiGrid"');
        expect(toolbar).toContain('data-toolbar-control="midiNoteLength"');
        expect(toolbar).not.toContain('data-toolbar-control="midiTakeLength"');
        // 图标按钮仍然不带可见文字：`AppIconButton` 的 label 只在 tooltip / aria。
        for (const control of ["midiLane", "midiPreview", "midiChannelFilter", "midiSettings"]) {
            expect(toolbar, control + " 缺了标准图标按钮").toContain(control);
        }
        // 吸附 / 音高来源是自带菜单的图标按钮组件（同样只有 tooltip）。
        expect(toolbar).toContain("<MidiSnapMenu");
        expect(toolbar).not.toContain("<MidiPitchSourceButton");
    });

    it("G-LANE-NO-MIN-ROLL：行高预算不再保留卷帘最小高", () => {
        /*
         * 旧实现扣掉 160px 留给卷帘，于是 220px 的面板只剩约 60px 给整栈控制器行：
         * 用户想把力度行拖高，手柄却在中途停住，而屏幕上明明还有空间。
         *
         * 现在唯一的限制是面板的物理高度（否则左右两列会错位）；单行上限 320 仍在。
         */
        const lanes = stripSourceComments(source(join("features", "midiEditor", "lanes.ts")));
        expect(lanes).not.toContain("minRollPx");
        expect(lanes).toContain(
            "export function midiLaneHeightBudget(panelHeightPx: number, chromePx: number)",
        );
        const label = stripSourceComments(midiSource("MidiLaneStack.tsx"));
        // 拖动上限仍是**单行物理上限**：面板矮时也不该拒绝这一次拖动。
        expect(label).toContain("max={MIDI_LANE_HEIGHT.max}");
        /*
         * 但**提交**要夹到当前预算：否则存进去的是 320，渲染时又被压回预算 ——
         * 用户松手看到行高回弹，而设置里留下一个屏幕从未显示过的数（I85）。
         * 提交归行带管（它同时知道"这一行"与"整份行栈"）。
         */
        const row = stripSourceComments(midiSource("MidiLaneStack.tsx"));
        // 提交时的预算夹取走**唯一**算法（`fittedLaneHeight`），不再自己写一遍
        // `fitMidiLaneHeights(...).find(...)`。
        expect(row).toContain("fittedLaneHeight(");
        expect(row).toContain("maxStackPx");
    });

    it("G-TAKE-LENGTH-ONE-NAME：一个量只有一个界面名字", () => {
        /*
         * 同一个量曾经有两个名字：工具条叫「原长」，信息对话框叫「内容长度」。
         * 用户看到两个词、以为是两件事 —— 而它们是同一个字段
         * （`MidiTakeData.lengthSec`）。
         */
        expect(ZH.midi_take_length).toBeTruthy();
        // 旧名字已从词典删除：一个量只保留一个键。
        expect("midi_info_content_length" in ZH).toBe(false);
        // 旧名字不得再出现在任何 MIDI 源文件里（注释也算：注释会变成下一轮的术语）。
        const offenders: string[] = [];
        for (const name of midiProductFiles()) {
            if (midiSource(name).includes("原长")) offenders.push(name);
        }
        for (const name of readdirSync(join(ROOT, "features", "midiEditor"))) {
            if (!/\.(ts|tsx)$/.test(name) || /\.test\./.test(name)) continue;
            if (readFileSync(join(ROOT, "features", "midiEditor", name), "utf8").includes("原长")) {
                offenders.push(name);
            }
        }
        expect(offenders, "「原长」这个旧名字又回来了").toEqual([]);
        // 三条旧文案已删除（它们要么解释语义、要么描述一个不再存在的状态）。
        for (const key of [
            "midi_take_length_hint",
            "midi_take_length_needs_clip",
            "midi_take_length_readout",
        ]) {
            expect(ZH[key], key + " 应该已被删除").toBeUndefined();
        }
    });

    it("G-NO-PROSE-TOOLTIP：tooltip 不写解释", () => {
        /*
         * 工具条的 tooltip 只回答"这个控件是什么 / 这一下会发生什么"。曾经有一条
         * 36 字的解释（"原长是这条 take 的内容长度与循环周期；它不改变片段在时间轴
         * 上的长度"）—— 那是说明书，不是提示。
         *
         * 判据：MIDI 编辑器消费的每一个 tooltip 文案，中文里不得出现分号或句号。
         * 一句话读完就该结束；需要第二句，说明它不该在 tooltip 里。
         */
        const keys = new Set<string>();
        for (const name of midiProductFiles()) {
            const text = midiSource(name);
            for (const hit of text.matchAll(/tooltip/gi)) {
                // tooltip 的表达式可能跨行：取它后面一小段窗口里的所有 t("…")。
                const window = text.slice(hit.index, hit.index + 260);
                for (const key of window.matchAll(/t\("([a-zA-Z0-9_]+)"\)/g)) {
                    keys.add(key[1]!);
                }
            }
        }
        expect(keys.size).toBeGreaterThan(10);
        const offenders = [...keys].filter((key) => /[；。]/.test(ZH[key] ?? ""));
        expect(offenders, "tooltip 里出现了整句解释").toEqual([]);
        /*
         * 第二刀：**手势说明**也不属于 tooltip。
         *
         * 「拖动调整控制器行高度（双击复位）」把两件事说了两遍：拖动是抓手唯一能做的
         * 事（不需要说），双击复位由 `DockGutter` 的 onReset 承担（写进 tooltip 只是
         * 把同一个动作再说一遍）。现在它只写「调整行高」。
         */
        const gestureProse = [...keys].filter((key) => /拖动|双击|按住|点击/.test(ZH[key] ?? ""));
        expect(gestureProse, "tooltip 里出现了手势说明").toEqual([]);
    });

    it("G-TAKE-LENGTH-UNIT：字段读数必须带单位", () => {
        /*
         * 裸数字不是"简洁"，是没有本地化：`0.050` 分不清是秒、小节还是毫秒。
         * 读数只允许经 `takeLengthField` 产出（它决定什么时候补后缀）。
         */
        const field = stripSourceComments(
            source(join("features", "midiEditor", "takeLengthField.ts")),
        );
        expect(field).toContain("export function takeLengthFieldLabel(");
        const derived = stripSourceComments(midiSource("useMidiEditorDerived.ts"));
        expect(derived).toContain("takeLengthFieldLabel(");
        /*
         * 【字段换成数值输入之后单位从哪来】它是 `AppNumberField`，单位由 `suffix`
         * 显式给出（`midi_take_length_unit_suffix`）—— 比"读数函数顺手补后缀"更强：
         * 一个没有后缀的数字字段在类型上就不成立。
         */
        /*
         * 【字段换成对话框之后单位从哪来】它仍然是 `AppNumberField`，单位由
         * `suffix` 显式给出（`midi_take_length_unit_suffix`）—— 比"读数函数顺手
         * 补后缀"更强：一个没有后缀的数字字段在类型上就不成立。
         */
        const dialog = stripSourceComments(midiSource("MidiTakeLengthDialog.tsx"));
        expect(dialog).toContain("<AppNumberField");
        expect(dialog).toContain('suffix={t("midi_take_length_unit_suffix")}');
        // 对话框自己不得退回"裸时长"读数。
        expect(dialog).not.toContain("readoutDuration(");
    });

    it("G-TAKE-LENGTH-REACHABLE：任何宽度下内容长度都可达", () => {
        /*
         * 它曾经是工具条上的一个字段：窄面板下随档位让位，靠「⋯」里的三条落点
         * 兜底。现在它是检查器「片段」页的字段 —— 检查器是覆盖层，与宽度无关，
         * 因此"窄了就改不动"这个缺陷从形状上消失了。
         */
        const toolbar = stripSourceComments(midiSource("MidiEditorToolbar.tsx"));
        expect(toolbar).not.toContain("midiTakeLength");
        const overflow = stripSourceComments(midiSource("midiOverflowMenu.ts"));
        // 「⋯」只收"在工具条上有一个控件、但让位了"的东西 —— 内容长度不再是其一。
        expect(overflow).not.toContain('key: "take-length"');
        /*
         * 【三条入口，没有一条是常驻字段（D4）】
         * 1. 手柄：直接操作（拖动）；
         * 2. 手柄右键 →「长度...」：精确输入（对话框）；
         * 3. 工具条「⋯」：三条一键对齐。
         * 常驻字段（`MidiTakeLengthField`）随检查器一起删除，因此"窄了就改不动"
         * 这个缺陷从形状上消失了 —— 对话框与宽度无关。
         */
        expect(existsSync(join(MIDI_DIR, "MidiTakeLengthField.tsx"))).toBe(false);
        // 唯一写路径仍然是 `commitTakeLength`。
        const dialog = stripSourceComments(midiSource("MidiTakeLengthDialog.tsx"));
        expect(dialog).toContain("commitTakeLength");
        expect(dialog).toContain("disabled={!ctx.writable}");
        // 菜单里必须有精确输入那一条（它此前被删掉，理由是"已经有常驻字段"）。
        const menu = stripSourceComments(midiSource("takeLengthMenu.ts"));
        expect(menu).toContain('"midi_take_length_to_playhead"');
        expect(menu).toContain('runCommand("takeLengthEdit")');
        expect(menu).not.toContain("onEdit");
    });

    it("G-TAKE-LENGTH-MENU-ONE：内容长度的菜单只有一份（I104）", () => {
        /*
         * 手柄右键 2 条、工具条 4 条：同一个量两个不同构的菜单。用户看不出哪个才是
         * 完整的，而"两处各写一遍"这件事在测试里看不出来 —— 它们都"能打开一个菜单"。
         */
        const menu = stripSourceComments(midiSource("takeLengthMenu.ts"));
        expect(menu).toContain("export function buildTakeLengthMenu(");
        /* 允许的非菜单消费者：只有 `takeLengthMenu.ts` 自己。 */
        for (const name of midiProductFiles()) {
            if (name === "takeLengthMenu.ts") continue;
            const code = stripSourceComments(midiSource(name));
            expect(code, name + " 自己写了内容长度菜单条目").not.toContain(
                'label: t("midi_take_length_to_content")',
            );
        }
        // 两处都必须调它：标尺手柄与工具条「⋯」。
        expect(stripSourceComments(midiSource("MidiTakeLengthHandle.tsx"))).toContain(
            "buildTakeLengthMenu(",
        );
        /*
         * 【为什么只剩一个消费者】工具条「⋯」里的那一份随控件一起搬走了（内容长度
         * 现在是检查器的字段）。剩下的唯一消费者是标尺手柄的右键 —— 那是这个数的
         * **直接操作**。
         */
        expect(stripSourceComments(midiSource("midiOverflowMenu.ts"))).not.toContain(
            "buildTakeLengthMenu(",
        );
    });

    it("G-INFO-READONLY：片段信息与事件列表两张只读表都不存在", () => {
        /*
         * 整张表 13 行全是"这条 take 是什么"的事实，只有"内容长度"一行曾经是
         * 输入框，旁边还并排着同一个数的第二份读数。信息 = 只读；写入口只有两个
         * （工具条字段、标尺手柄）。
         *
         * 【为什么它现在叫「片段信息」而不是「信息对话框」】它已经搬进右轨的
         * 「片段」页（I304）：只读内容不该用模态挡住它描述的东西。
         */
        /*
         * 【2026-12-12：只读事实表整个删除了（D5）】它列的 13 行里，"名字 / 起点 /
         * 长度 / 速率"时间轴已经显示，"音符数"由参考横幅与工具条读数回答。剩下的
         * 只是"这条 take 是什么"的调试视图 —— 而调试视图不属于用户。
         *
         * 因此判据从"这张表只读"变成"这张表不存在"：文件不在，且没有第二个只读
         * 面板接手它。
         */
        expect(existsSync(join(MIDI_DIR, "MidiClipInfoPanel.tsx"))).toBe(false);
        expect(existsSync(join(MIDI_DIR, "MidiEventListPanel.tsx"))).toBe(false);
        expect(existsSync(join(MIDI_DIR, "MidiInfoDialog.tsx"))).toBe(false);
        expect(existsSync(join(MIDI_DIR, "MidiEventListDialog.tsx"))).toBe(false);
    });

    it("G-NO-READONLY-MODAL：面板里没有只读模态（I304）", () => {
        /*
         * 【它防的是什么】「片段信息」与「事件列表」曾经各是一个**只有一个关闭按钮**
         * 的 `AppDialog`：整张表全是只读事实，却要用一个模态挡住它描述的画布。
         * 用户在模态里读到"播放窗口只到 8 秒"，抬头却看不见标尺。
         *
         * 【判据】面板目录里不存在 `actions` 恰好只有一项、且那一项是 `close` 的
         * 对话框。判据看的是**形状**，不是文件名：下一个"只读对话框"换个名字也拦得住。
         *
         * 【为什么要再问"里面有没有可编辑控件"】设置对话框也是"只有一个关闭按钮"
         * —— 它的每个字段**就地生效**（改完即写、没有确定 / 取消），因此那个关闭
         * 按钮不是"唯一能做的事"，而是"离开"。只读模态的形状是"只有一个关闭按钮
         * **且**没有任何可编辑控件"，两者缺一不可。
         */
        const offenders: string[] = [];
        let scanned = 0;
        for (const name of midiProductFiles()) {
            const code = stripSourceComments(midiSource(name));
            let from = 0;
            for (;;) {
                const at = code.indexOf("actions={[", from);
                if (at < 0) break;
                from = at + 1;
                const end = code.indexOf("]}", at);
                if (end < 0) continue;
                scanned += 1;
                const body = code.slice(at, end);
                const ids = body.match(/id:\s*"[^"]+"/g) ?? [];
                if (ids.length !== 1 || !ids[0]!.includes('"close"')) continue;
                // 有可编辑控件 ⇒ 它是"就地生效"的编辑对话框，不是只读模态。
                const EDITABLE = [
                    "AppNumberField",
                    "AppTextField",
                    "AppSelect",
                    "AppSwitchRow",
                    "AppSegmentedControl",
                    "AppSlider",
                ];
                if (EDITABLE.some((primitive) => code.includes(primitive))) continue;
                offenders.push(name + ":" + String(code.slice(0, at).split("\n").length));
            }
        }
        expect(scanned, "一个对话框动作表都没扫到：判据失效了").toBeGreaterThan(5);
        expect(offenders, "这些对话框只有一个关闭按钮 —— 只读内容应当进右轨").toEqual([]);
    });

    it("G-KEYS-NO-KEYBOARD-MODEL：琴键列不拥有按键", () => {
        /*
         * 琴键列曾用 \`data-hs-owns-activation\` 把 Enter / Space 从全局分发器手里
         * 抢走（"Enter = 试听"），又用 \`data-hs-midi-keys\` 接管方向键。DAW 的
         * Space / Enter 是播放 / 停止，方向键是微移 —— 这个例外整条删除。
         */
        const keys = stripSourceComments(midiSource("MidiEditorKeys.tsx"));
        expect(keys).not.toContain("data-hs-owns-activation");
        expect(keys).not.toContain('addEventListener("keydown"');
        expect(keys).not.toContain("keyboardFocusRef");
        // 画布仍然可 Tab 聚焦（:focus-visible 焦点环是它的视觉凭据）。
        expect(keys).toContain("data-hs-midi-keys");
        expect(keys).toContain("tabIndex={0}");
    });

    it("G-LANE-NO-SELECTION-BAND：选择不铺背景", () => {
        /*
         * 控制器行曾经按选中音符的时间区间铺**整行高**的半透明矩形。力度柱本身
         * 已经按选中上色 —— 同一件事画了两遍，其中一遍盖住网格、也答不出"是哪
         * 一根柱"。控制器行（CC / 弯音）更不该有：一个 CC 点可以跨越十枚音符，
         * "哪些点属于选中音符"不是一个可定义的问题。
         */
        for (const name of midiProductFiles()) {
            const code = stripSourceComments(midiSource(name));
            expect(code, name + " 又画了选择带").not.toContain("drawLaneSelectionBands");
            expect(code, name + " 又声明了选择带颜色").not.toContain("laneSelectionBand");
        }
        // 力度行的选择只剩"柱子上色"这一种表达。
        expect(stripSourceComments(midiSource("MidiVelocityLane.tsx"))).toContain(
            "velocityBarSelected",
        );
        /*
         * 控制器行仍然不接收**音符**选择：一个 CC 点可以跨越十枚音符，"哪些点属于
         * 选中音符"不是一个可定义的问题。
         *
         * 它有自己的**点选择**（readSelectedPointIndex）：那是一个点、一个环，
         * 不是一条铺满行高的带子 —— 两者不是同一件事，这里分开断言。
         */
        const expression = stripSourceComments(midiSource("MidiExpressionLane.tsx"));
        expect(expression).not.toContain("readSelected(");
        expect(expression).not.toContain("readSelectedNotes");
        expect(expression).not.toContain("readNotes");
        expect(expression).toContain("readSelectedPointIndex");
        expect(expression).toContain("MIDI_EXPRESSION_POINT_HALO_PX");
    });

    it("G-VELOCITY-FLOOR-ZERO：力度增减只有一个实现，下限 0", () => {
        /*
         * 两份实现、两个下限：卷帘的 0 与力度行的 1。用户在力度行里把力度调到 0 是
         * 不可能的（「设为力度 0」静默变成 1），而在卷帘里可以 —— 同一个量两条规则。
         */
        const commands = stripSourceComments(commandActionsSource());
        // 力度路径上不得再出现"下限 1"。
        expect(commands, "力度又被夹到 1 了").not.toMatch(/Math\.max\(1,\s*Math\.min\(127/);
        expect(commands, "第二份 ±力度 实现又回来了").not.toContain(
            "export function laneChangeVelocity(",
        );
        // 唯一的实现收作用域做参数。
        expect(commands).toContain("export async function changeVelocity(");
        expect(commands).toContain("indices?: readonly number[]");
        // 两条菜单命令都只是"作用域 = 命中的柱"的转发。
        const specs = stripSourceComments(commandRegistrySource());
        expect(specs).toContain("laneMenuBarIndices(ctx)");
        expect(specs).not.toContain("laneChangeVelocity");
    });

    it("G-VELOCITY-HIT-IS-RECT：力度柱的命中是矩形，涂抹是唯一看列的地方", () => {
        /*
         * 旧命中只看 x（注释写着「纵向不参与」），于是指针停在柱子**上方**的空白里也
         * 抓着那根柱：光标是 ns-resize、气泡写着「力度 100」，按下就改值。
         *
         * 而 lane 的纵轴是力度值 —— **柱子的高度就是它的值**，柱子上方那块空白没有值。
         * 现在按下 / 悬停 / 双击 / 右键一律走按点命中；只有"涂抹"可以只看列
         * （它的语义是"我按在空白里，横着扫过去"）。
         */
        const layout = stripSourceComments(midiSource("midiVelocityLayout.ts"));
        expect(layout).toContain("VELOCITY_BAR_HIT_SLOP_PX");
        expect(layout).toContain("VELOCITY_BAR_MIN_HIT_PX");
        expect(layout, "旧的两层命中又回来了").not.toContain("export function hitVelocityBar(");

        // 按列命中只允许出现在一次调用点上：涂抹。
        const offenders: string[] = [];
        for (const name of midiProductFiles()) {
            // 定义文件不算调用点（它当然要写一次自己的名字）。
            if (name === "midiVelocityLayout.ts") continue;
            const code = stripSourceComments(midiSource(name));
            const uses = (code.match(/velocityBarAtColumnX\(/g) ?? []).length;
            if (uses === 0) continue;
            const allowed = name === "midiLaneMenu.ts" ? 1 : 0;
            if (uses > allowed) offenders.push(name + " × " + String(uses));
        }
        expect(offenders, "按列命中只允许涂抹用").toEqual([]);

        // 手势层四处（按下 / 悬停 / 双击 / 右键）都走按点命中。
        const gestures = stripSourceComments(laneHandlerSource());
        expect((gestures.match(/velocityBarAtPoint\(/g) ?? []).length).toBeGreaterThanOrEqual(3);
        expect(gestures).not.toContain("velocityBarAtColumnX(");
        // 柱子高度、命中、双击预填三处共用同一个"柱子的值"。
        expect(stripSourceComments(midiSource("MidiVelocityLane.tsx"))).toContain(
            "velocityBarValue(",
        );
        expect(layout).toContain("export function velocityBarValue(");
    });

    it("G-LANE-ONE-NODE：一条行带只有一个 DOM 节点", () => {
        /*
         * 旧实现把同一条行拆成**两个**兄弟子树（左列标签 + 右列画布），靠"两边写同一个
         * heightPx"逐像素对齐。于是一个布局事实要靠"记得写两遍"来成立；只要一边多出
         * 1px，第 N 行的刻度就与第 N 行的柱子错开。
         */
        const offenders: string[] = [];
        for (const name of midiProductFiles()) {
            const code = stripSourceComments(midiSource(name));
            if (!/data-hs-midi-lane-row={/.test(code)) continue;
            if (name !== "MidiLaneStack.tsx") offenders.push(name);
        }
        expect(offenders, "data-hs-midi-lane-row 只允许出现在行带里").toEqual([]);
        for (const name of midiProductFiles()) {
            expect(stripSourceComments(midiSource(name)), name + " 还有两列结构").not.toContain(
                "data-hs-midi-lane-surface",
            );
        }
        // 拖着写 DOM 的那一侧也只写一个节点。
        const height = stripSourceComments(midiSource("useMidiLaneStackHeight.ts"));
        expect(height).toContain("querySelector<HTMLElement>(`[data-hs-midi-lane-row=");
        expect(height, "又遍历两棵树了").not.toContain("querySelectorAll<HTMLElement>");
    });

    it("G-NO-EDIT-BOUNDS：编辑器没有编辑域上界（I99）", () => {
        /*
         * 编辑域曾经是 [0, canvasLengthSec]，而画布长度 = max(内容, 工程, 4 小节) +
         * 1 小节。用户从没设过它；它还会跟着工程里**别的片段**变长。四处生效：
         * planDrawNote / planMoveNotes / planResizeNotes / newNoteHere。
         *
         * 唯一的边界现在是 MIDI_TIME_MAX_SEC（24 小时，物理）。
         */
        for (const name of midiProductFiles()) {
            const code = stripSourceComments(midiSource(name));
            expect(code, name + " 又造了一个编辑域").not.toContain("editBounds");
            expect(code, name + " 又造了一个编辑域").not.toContain("MidiItemBounds");
            expect(code, name + " 又有了越界提示").not.toContain("ignored-beyond-item");
            expect(code, name + " 又有了越界提示").not.toContain("midi_notice_beyond_item");
        }
        // 上界只有一个数，且它与内容长度的物理上限是同一个。
        const takeLength = stripSourceComments(
            source(join("features", "midiEditor", "takeLength.ts")),
        );
        expect(takeLength).toContain("export const MIDI_TIME_MAX_SEC = MIDI_TAKE_LENGTH.max");
        for (const name of midiProductFiles()) {
            const code = stripSourceComments(midiSource(name));
            expect(code, name + " 自己发明了时间上界").not.toContain("86_400");
        }
    });

    it("G-TAKE-LENGTH-DISPLAY：手柄的显示值有三层（I97）", () => {
        /*
         * 只有 `drag ?? committed` 时，松手那一帧读回的是**旧的已提交值**：线先闪回
         * 原位，等 React 把乐观层渲染出来再跳到新位。第三层（pending）就是那段时间里
         * 屏幕上的值。
         */
        const handle = stripSourceComments(midiSource("MidiTakeLengthHandle.tsx"));
        expect(handle).toContain("takeLengthDisplayValue");
        expect(handle).toContain("beginTakeLengthDrag");
        expect(handle).toContain("endTakeLengthDrag");
        expect(handle).toContain("settleTakeLengthDisplay");
        expect(handle).toContain("abandonTakeLengthDisplay");
        // 两层读取必须绝迹。
        expect(handle, "两层显示值回来了").not.toContain("draftRef.current ??");
        // 纯函数那一侧：状态机只有那两个字段。
        const display = stripSourceComments(
            source(join("features", "midiEditor", "takeLengthDisplay.ts")),
        );
        expect(display).toContain("readonly drag: number | null");
        expect(display).toContain("readonly pending: number | null");
    });

    it("G-LANE-GRIP-FULL-WIDTH：抓手是行带顶边的**整宽** 6px 带", () => {
        /*
         * 行栈里曾经有两个"看起来能拖"的东西：真正起作用的 DockGutter，和旁边
         * 一条 24×3 的圆角短杠（pointer-events-none）。实测短杠的下半截落在命中区
         * 之外 —— 抓住它等于抓空。用户看到"一条短杠 + 一条分隔线"，于是"有时候
         * 能拖、有时候不能"。
         */
        for (const name of midiProductFiles()) {
            const code = stripSourceComments(midiSource(name));
            expect(code, name + " 又画了一条装饰短杠").not.toContain("MIDI_LANE_GRIP_BAR");
            expect(code, name + " 又算了一份抓手矩形").not.toContain("laneGripRect");
        }
        const label = stripSourceComments(midiSource("MidiLaneStack.tsx"));
        // 抓手带里只有 DockGutter 一个子元素 —— 没有任何 pointer-events-none 的装饰。
        expect(label).not.toContain("pointer-events-none absolute left-1/2");
        // 命中区上下各 3px 居中在行的顶边上（视觉的线在哪，命中区就在哪）。
        expect(label).toContain("top: -MIDI_LANE_GRIP_PX / 2");
        /*
         * 【为什么"整宽"要单独钉】`left-0 right-0` 的宽度来自**包含块**。它挂在
         * 56px 的标签列里时就是"左上角一个很短的抓手"（用户报的原始现象）。
         */
        expect(label).toContain("absolute left-0 right-0");
        const row = stripSourceComments(midiSource("MidiLaneStack.tsx"));
        expect(row).toContain("<LaneGrip");
        // 行带不得裁剪：抓手上下各 3px 越界，裁了第一条行就只剩一半。
        const rowBand = row.slice(
            row.indexOf("data-hs-midi-lane-row"),
            row.indexOf("<MidiLaneHeader"),
        );
        expect(rowBand, "行带把抓手裁掉了").not.toContain("overflow-hidden");
    });

    it("G-LANE-NO-HEIGHT-MENU：行高只有抓手一个入口（I96）", () => {
        /*
         * 抓手能拖到 [min, max] 的任意高度，而三档菜单只能表达三个值 —— 用户拖到
         * 73px 之后打开菜单，三个 radio 一个都不亮：菜单在说"这条行的高度不属于这
         * 三档里的任何一个"，而它同时又不给第四档。
         */
        const menu = stripSourceComments(midiSource("midiLaneMenu.ts"));
        expect(menu).not.toContain("lane-height");
        expect(menu).not.toContain("setLaneHeight");
        const actions = stripSourceComments(midiSource("MidiLaneStack.tsx"));
        expect(actions).not.toContain("setLaneHeight:");
        // i18n 那三条文案也不该还活着。
        for (const key of [
            "midi_lane_height",
            "midi_lane_height_compact",
            "midi_lane_height_standard",
            "midi_lane_height_tall",
        ]) {
            expect(ZH[key], key + " 应该已被删除").toBeUndefined();
        }
    });

    it("G-PARAM-ALL-MIDI：参数编辑器映射全部 MIDI 片段", () => {
        const canvas = stripSourceComments(
            source(join("components", "layout", "pianoRoll", "MidiNotePreviewCanvas.tsx")),
        );
        expect(canvas).not.toContain("rootTrackId");
        expect(canvas).not.toContain("previewScope");
        expect(canvas).toContain("MAX_PARAM_MIDI_CLIPS");
        const settings = stripSourceComments(source(join("features", "midiEditor", "settings.ts")));
        expect(settings).not.toContain("previewScope");
        // 焦点仍然被传进来（它只决定浓度与绘制顺序）。
        expect(canvas).toContain("focusedClipId");
    });

    it("G-SELECTION-ONE-TRUTH：Clip 描边只读选中集合", () => {
        /*
         * 旧实现是 `selectedClipId === id || multiSelectedClipIds.includes(id)` ——
         * 两个真值加一个"或"。Ctrl 框选把 multi 清空之后，最后点击的那条 clip
         * 仍然靠 `selectedClipId` 留着描边：用户看到的是"框选全取消了，还剩一个"。
         */
        const host = stripSourceComments(
            source(
                join("components", "layout", "timeline", "kernel", "host", "timelineKernelHost.ts"),
            ),
        );
        expect(host).toContain("selected: d.selectedClipIds.includes(clip.id)");
        expect(host, "描边又用两个真值做或了").not.toContain("d.selectedClipId === clip.id ||");
        // 选择只有一份快照；两个旧字段是投影。
        const types = stripSourceComments(
            source(join("features", "session", "sessionSlice", "types.ts")),
        );
        expect(types).toContain("clipSelection: ClipSelectionSnapshot");
        const slice = stripSourceComments(source(join("features", "session", "sessionSlice.ts")));
        expect(slice).toContain("function writeClipSelection(");
        expect(slice).toContain("state.multiSelectedClipIds = [...snapshot.ids]");
        expect(slice).toContain("state.selectedClipId = snapshot.primaryId");
    });

    it("G-MARQUEE-EFFECTIVE：框选预览就是最终选择", () => {
        /*
         * 旧实现画的是原始命中集。Ctrl 框选的最终结果是"旧集合与命中集的对称差"，
         * 于是框选期间**已选中的音符反而变暗、未选中的变亮**，松手后又翻回来。
         */
        const selection = stripSourceComments(midiSource("useMidiEditorSelection.ts"));
        expect(selection).toContain("effective");
        expect(selection).toContain("mergeMarqueeIndices(");
        expect(selection).toContain("marqueeRef.current?.effective ?? selectedIndexSetRef.current");
        const canvas = stripSourceComments(midiSource("MidiEditorNotesCanvas.tsx"));
        expect(canvas, "画布又拿命中集覆盖有效选择了").not.toContain("preview ?? d.readSelected()");
        expect(canvas).toContain("d.readSelected()");
        /*
         * 力度行的**选中柱**读同一份有效选择（框选期间实时更新）。
         *
         * 控制器行没有这一条：它不表达"选中"（见 G-LANE-NO-SELECTION-BAND）。
         */
        const velocity = stripSourceComments(midiSource("MidiVelocityLane.tsx"));
        expect(velocity).toContain("readSelected");
        expect(velocity).toContain("velocityBarSelected");
        expect(stripSourceComments(midiSource("MidiLaneStack.tsx"))).toContain(
            "readSelected={lanes.readSelected}",
        );
    });

    it("G-SHIFT-RANGE：Shift 点击 / 框选都是范围替换", () => {
        const table = stripSourceComments(midiGestureSource());
        expect(table).toContain("function releaseAsRangeSelection(");
        // 两条收尾都必须调它：空白与音符。
        const blank = table.slice(table.indexOf("function releaseAsBlankClick("));
        expect(blank.slice(0, 400)).toContain("releaseAsRangeSelection(");
        const note = table.slice(table.indexOf("function releaseAsNoteClick("));
        expect(note.slice(0, 400)).toContain("releaseAsRangeSelection(");
        // 框选提交没有 "add" 分支。
        expect(stripSourceComments(midiSource("midiSelection.ts"))).not.toContain('"add"');
        expect(stripSourceComments(midiSource("useMidiEditorSelection.ts"))).not.toContain('"add"');
    });

    it("G-DRAW-NO-VERTICAL-SCROLL：绘制手势只有水平轴", () => {
        const policy = stripSourceComments(
            source(join("features", "midiEditor", "drawAxisPolicy.ts")),
        );
        expect(policy).toContain('case "draw":');
        expect(policy).toContain('case "empty":');
        const edge = stripSourceComments(midiSource("midiGestureRelease.ts"));
        expect(edge).toContain("resolveAxes");
    });

    it("G-MARQUEE-ONE-VISUAL：时间轴与 MIDI 共用 hs-marquee-box", () => {
        expect(midiSource("MidiMarqueeOverlay.tsx")).toContain("hs-marquee-box");
        const host = stripSourceComments(
            source(
                join("components", "layout", "timeline", "kernel", "host", "timelineKernelHost.ts"),
            ),
        );
        expect(host).toContain("hs-marquee-box");
        const canvas = stripSourceComments(midiSource("MidiEditorNotesCanvas.tsx"));
        expect(canvas).not.toContain("selectionBand");
        expect(canvas).not.toContain("readMarquee");
    });

    it("G-MARQUEE-CURSOR：右键框选用 crosshair，手势移动不写 grabbing", () => {
        const handlers = stripSourceComments(midiSource("useMidiEditorCanvasHandlers.ts"));
        expect(handlers).not.toContain('applyCursor("grabbing"');
        expect(midiSource("midiGestureTable.ts")).toContain('applyCursor("crosshair"');
    });

    it("G-MARQUEE-GLYPH：两个表面用同一套符号提示，没有文本", () => {
        const host = stripSourceComments(
            source(
                join("components", "layout", "timeline", "kernel", "host", "timelineKernelHost.ts"),
            ),
        );
        const overlay = stripSourceComments(midiSource("MidiMarqueeOverlay.tsx"));
        expect(host).toContain("marqueeModeGlyph(");
        expect(overlay).toContain("marqueeModeGlyph(");
        expect(host).not.toContain("marquee_mode_");
        expect(overlay).not.toContain("marquee_mode_");
        expect(overlay).not.toContain("useI18n");
        // 普通框选不留空胶囊：样式层用 :empty 收掉 badge。
        expect(source("index.css")).toContain(".hs-marquee-box__badge:empty");
    });

    it("G-MARQUEE-LIVE-POINTER：模式切换按当前指针重算", () => {
        // 框选与音符拖动共用**一台**约束循环器（见 `constraintCycler`）。
        const cycler = stripSourceComments(
            source(join("features", "selection", "constraintCycler.ts")),
        );
        // 左键在右键拖拽中只以 pointermove 的 buttons 跃迁到达。
        expect(cycler).toContain('addEventListener("pointermove"');
        expect(cycler).toContain("PRIMARY_BUTTON_BIT");
        // 装了 pointermove 的手势必须有失焦收尾（见 gestureFocusGuard 门禁）。
        expect(cycler).toContain("registerDragAbort(");
        const host = stripSourceComments(
            source(
                join("components", "layout", "timeline", "kernel", "host", "timelineKernelHost.ts"),
            ),
        );
        expect(host).toContain("dragAutoScrollEvent ?? event");
        expect(host).toContain("onChanged: (pointer)");
        const gestures = stripSourceComments(midiSource("midiGestureTable.ts"));
        expect(gestures).toContain("onChanged: (pointer)");
    });

    it("G-NO-EMPTY-LANE-CREATE：双击空白不再创建 MIDI 片段", () => {
        expect(existsSync(join("features", "midiEditor", "emptyLaneClip.ts"))).toBe(false);
        for (const name of [
            join("components", "layout", "TimelinePanel.tsx"),
            join("components", "layout", "timeline", "kernel", "TimelineKernelView.tsx"),
            join("components", "layout", "timeline", "kernel", "host", "timelineKernelHost.ts"),
            join("components", "layout", "timeline", "hooks", "useTimelineMidiActions.ts"),
        ]) {
            const code = stripSourceComments(source(name));
            expect(code, name + " 仍保留空白双击建片段").not.toContain("onEmptyLaneDoubleClick");
            expect(code, name + " 仍保留空白双击建片段").not.toContain("handleCreateEmptyMidiClip");
            expect(code, name + " 仍保留空白双击建片段").not.toContain("planEmptyLaneMidiClip");
        }
    });

    it("G-MARQUEE-MODES：三模式与两个切换入口都存在", () => {
        expect(
            stripSourceComments(source(join("features", "selection", "marqueeMode.ts"))),
        ).toContain("export function nextMarqueeMode");
        expect(
            stripSourceComments(source(join("features", "selection", "constraintCycler.ts"))),
        ).toContain("installConstraintCycler");
        expect(midiSource("midiGestureState.ts")).toContain("marqueeMode: MarqueeMode");
    });

    it("G-PARAM-MIDI-SURFACE-FRAME：预览只消费主画布的 surfaceFrame", () => {
        const canvas = stripSourceComments(
            source(join("components", "layout", "pianoRoll", "MidiNotePreviewCanvas.tsx")),
        );
        expect(canvas).toContain("surfaceFrame");
        expect(canvas).not.toContain("resolvePitchLattice");
        // canvas 是 replaced element：没有 h-full w-full 时布局尺寸会随
        // canvas.width 反向放大，整层音符分形消失。
        expect(canvas).toContain("h-full w-full");
        expect(
            stripSourceComments(
                source(join("features", "midiEditor", "projection", "surfaceFrame.ts")),
            ),
        ).toContain("resolvePianoRollSurfaceFrame");
    });

    it("G-MIDDLE-PAN-ONE-CURSOR：没有 body 光标，属性只在原语里写", () => {
        for (const name of midiProductFiles()) {
            const code = stripSourceComments(midiSource(name));
            expect(code, name + " 又写 body 光标").not.toContain(
                'document.body.style.cursor = "grabbing"',
            );
        }
        const pan = stripSourceComments(
            source(join("components", "layout", "shared", "middlePan.ts")),
        );
        expect(pan).toContain('MIDDLE_PAN_ATTR = "data-hs-middle-pan"');
        expect(pan).toContain("beginMiddlePan");
    });

    it("G-CLIP-FACTS-RANGE-ONLY：时间轴头部不再拼音符数", () => {
        const facts = stripSourceComments(source(join("features", "midiEditor", "clipFacts.ts")));
        expect(facts).not.toContain("formatCount");
        expect(facts).not.toContain("MIDI_FACTS_COUNT_MIN_WIDTH_PX");
        expect(facts).toContain("formatMidiClipFactsLabel");
    });

    it("G-READOUT-NO-STALE：收尾用 pointerup 事件坐标", () => {
        expect(midiSource("useMidiEditorGestures.ts")).toContain("resolveHoverAfterGesture");
    });

    /*
     * ★ 用户报障：**按住鼠标的那一刻读数消失**，拖起来才回来。
     *
     * 悬停读数与手势读数共用同一个节点，而手势读数要到第一次移动才产生。按下时
     * 若先把悬停读数藏掉，屏幕上就出现一个空洞。正确的形状是**移交**：
     * 收口先 `setGestureActive(true)`（原地接管，不藏），再 `clearHover()`（那一次
     * hideHover 被持有者表忽略）；没有读数的手势由 `midiGestureShowsReadout` 显式
     * 藏掉。画布自己再清一次悬停，就绕过了这条顺序。
     */
    it("G-READOUT-HANDOFF：按下移交悬停读数，不在画布上先藏", () => {
        const canvas = stripSourceComments(midiSource("useMidiEditorCanvasHandlers.ts"));
        // 只切"按下"那一段：离开画布仍然要清悬停（指针已经不在任何音符上了）。
        const pointerDown = canvas.slice(
            canvas.indexOf("const onCanvasPointerDown"),
            canvas.indexOf("const onCanvasPointerMove"),
        );
        expect(pointerDown.length).toBeGreaterThan(0);
        expect(pointerDown).not.toContain("clearHover();");
        const scope = stripSourceComments(midiSource("midiInteractionScope.ts"));
        // 顺序承重：先移交（不藏），再清悬停。
        const handover = scope.indexOf("readout.setGestureActive(true)");
        expect(handover).toBeGreaterThanOrEqual(0);
        expect(handover).toBeLessThan(scope.indexOf("clearHover();"));
        // 没有读数的手势必须显式藏掉（否则屏上会留下一枚已经被删掉的东西）。
        expect(scope).toContain("midiGestureShowsReadout(gesture.kind)");
        // 读数层：手势开始只切持有者，不再把悬停气泡藏掉。
        const readout = stripSourceComments(midiSource("useMidiReadout.ts"));
        const from = readout.indexOf("const setGestureActive");
        const to = readout.indexOf("React.useEffect(", from);
        const setGestureActive = readout.slice(from, to);
        expect(setGestureActive).not.toContain("hideNode");
        expect(setGestureActive).toContain('kind: "gesture"');
    });

    it("G-BOX-SELECT-AUTOSCROLL：时间轴框选进入自动滚屏表", () => {
        const drag = stripSourceComments(
            source(
                join("components", "layout", "timeline", "kernel", "input", "dragAutoScroll.ts"),
            ),
        );
        expect(drag).toContain('kind === "box-select"');
        expect(drag).toContain("marqueeMode");
    });
});

describe("MIDI 编辑器与参数编辑器的 chrome 同源 · 四", () => {
    it("G-SELECTION-CHANNELS-LIVE：通道派生只依赖选中的那几枚音符", () => {
        const model = stripSourceComments(midiSource("useMidiEditorWiring.ts"));
        const start = model.indexOf("const selectionChannels =");
        expect(start, "接线层里没有 selectionChannels").toBeGreaterThan(-1);
        const rest = model.slice(start);
        const stop = rest.indexOf("\n\n");
        const memo = (stop === -1 ? rest : rest.slice(0, stop)).replace(/\s+/g, " ");
        expect(memo).toContain("selectionChannelsOf(selectedNotes)");
        expect(memo).toContain("[selectedNotes]");
        // 三个"身份恒定"的读取器都不许再当依赖。
        for (const forbidden of ["selectedIndices", "baseNotes", "contentHash"]) {
            expect(memo, forbidden + " 又回到了依赖里").not.toContain(forbidden);
        }
        // 派生只有一份实现，住在纯函数里。
        expect(source(join("features", "midiEditor", "channels.ts"))).toContain(
            "export function selectionChannelsOf(",
        );
    });

    it("G-PITCH-SOURCE-ENTRY：冷启动不是一片灰，掩码与准入同源", () => {
        const specs = stripSourceComments(commandRegistrySource());
        /*
         * 开关 / 设置**没有** disabled：来源关着时也要能打开设置并重新开启。
         * 断言看的是条目自身的文本块 —— 整份注册表里其它条目当然有 disabled。
         */
        for (const command of ["pitchSourceEnabled", "pitchSourceRules"]) {
            const start = specs.indexOf("    " + command + ": {");
            expect(start, command + " 不在注册表里").toBeGreaterThan(-1);
            const end = specs.indexOf("\n    },", start);
            const body = specs.slice(start, end);
            expect(body, command + " 仍然被 !pitchSource 挡住").not.toContain("disabled");
            expect(body, command + " 没有看能力位").toContain("state.caps.canChangePitchSource");
        }
        // 以命中音符的通道为参考：看的是指针命中的通道，不要求选区，也不改静音。
        const noteChannel = specs.indexOf("    pitchSourceFromNoteChannel: {");
        expect(noteChannel, "pitchSourceFromNoteChannel 不在注册表里").toBeGreaterThan(-1);
        const noteChannelBody = specs.slice(noteChannel, specs.indexOf("\n    },", noteChannel));
        expect(noteChannelBody).toContain("state.pointerNoteChannel != null");
        expect(noteChannelBody, "按通道取参考不能要求 canMuteOthers").not.toContain(
            "canMuteOthers",
        );
        // "仅以选中音符为来源"会改音符 ⇒ 插件里整项消失（能力不可用 ⇒ 整项消失）。
        expect(specs).toContain("state.caps.canMuteOthers");
        // 命令层不再自己扫下标：掩码只来自注入的那个数组。
        const actions = stripSourceComments(commandActionsSource());
        expect(actions).toContain("pitchSourceChannelMask(ctx.selectionChannels)");
        expect(actions, "命令层又自己扫了一遍下标算掩码").not.toContain("notes[index]?.channel");
        // 注入的是**值**，不是读取器。
        expect(stripSourceComments(midiSource("midiEditorFlatModel.ts"))).toContain(
            "        selectionChannels,",
        );
    });

    /*
     * ★ 2026-12-10 的第五组：**工具条上的音高来源按钮只有一个盒子**（D-09）。
     *
     * 按钮最容易写成的样子是"自己列一遍规则"：左键翻一个布尔、右键列三条硬编码项。
     * 那样一来注册表改一次（比如新增"烘焙"），工具条就悄悄落后一格，而没有任何东西
     * 会报错。门禁钉的是形状：左键走注册表命令，右键渲染 `midiSubmenuEntries`。
     */
    it("G-PITCH-SOURCE-ONE-HOME：来源规则只有一个家（规则对话框）", () => {
        /*
         * 音高来源曾经有三个入口：工具条按钮、按钮右键的规则菜单、空白右键的
         * 来源盒子。三处各自列一遍规则 → 注册表改一次就落后两格。
         *
         * 现在它只有一个**编辑**表面：检查器「来源」页（`MidiPitchSourceForm`），
         * 对话框是同一个表单的草稿外壳。工具条上不再有按钮 —— 换目标之外的一切
         * 都是"我在编辑什么"，属于检查器。
         */
        const toolbar = stripSourceComments(midiSource("MidiEditorToolbar.tsx"));
        expect(toolbar).not.toContain("<MidiPitchSourceButton");
        expect(toolbar).not.toContain("pitchSourceMenuEntries");

        const form = stripSourceComments(midiSource("MidiPitchSourceForm.tsx"));
        for (const command of [
            "pitchSourceHighest",
            "pitchSourceLowest",
            "pitchSourceFromChannels",
            "pitchSourceEnabled",
        ]) {
            expect(form, "表单里出现了命令名 " + command).not.toContain(command);
        }
        /*
         * 【2026-12-12：唯一的编辑表面从"检查器那一页"变成"规则对话框"】检查器删除
         * 之后，「来源」页没有了；规则仍然只有**一个**编辑表面 —— `MidiPitchSourceDialog`
         * 里的 `MidiPitchSourceForm`。开关与"谁驱动谁"在画布顶部的参考横幅上。
         */
        // 共享窗口是唯一编辑表面：编辑器与时间轴都经它渲染同一个表单。
        expect(stripSourceComments(midiSource("MidiPitchReferenceDialog.tsx"))).toContain(
            "<MidiPitchSourceForm",
        );
        expect(stripSourceComments(midiSource("MidiPitchSourceDialog.tsx"))).toContain(
            "<MidiPitchReferenceDialog",
        );
        expect(existsSync(join(MIDI_DIR, "MidiPitchSourcePanel.tsx"))).toBe(false);
        // 表单本身仍然不写命令名：它只摆控件、把改动交给调用方。
        expect(stripSourceComments(midiSource("MidiReferenceBanner.tsx"))).toContain(
            "MidiReferenceBanner",
        );
        // 音符长度（M-01）与网格同档：同一类控件不再分居两处。
        expect(toolbar).toContain('control="midiNoteLength"');
    });

    it("G-SEEK-NEVER-SNAPS：导航函数不读网格，也不读吸附开关", () => {
        for (const name of ["midiSeekTarget.ts", "midiRulerSeek.ts"]) {
            const code = stripSourceComments(midiSource(name));
            expect(code, name + " 读吸附开关").not.toMatch(/snapEnabled/);
            expect(code, name + " 读音乐网格").not.toMatch(/MidiMusicalGrid/);
            expect(code, name + " 调网格吸附").not.toMatch(/\.snapSec\(/);
            expect(code, name + " 读免吸附修饰键").not.toMatch(/noSnap/);
        }
        // 没有第二个消费者 ⇒ 整个函数删除，而不是留着"以后可能有人用"。
        const seek = stripSourceComments(midiSource("midiSeekTarget.ts"));
        expect(seek).not.toContain("snapMidiSourceSec");
    });

    it("G-SNAP-GESTURE-EDIT-ONLY：只有编辑手势能登记吸附", () => {
        /*
         * 白名单是**穷举**的：登记吸附 = 声明"这个手势是编辑"，而编辑手势必须
         * 在松手时提交一次（一个撤销单元）。新加一项就要回答"它提交什么"。
         *
         * | 文件 | 手势 | 提交 |
         * |---|---|---|
         * | `midiInteractionScope` | 卷帘内的全部音符手势 | `commitNotes` / `commitOps` |
         * | `MidiItemEndBand` | 拖片段末端（改长度 = 圈数） | `set_clip_state.lengthSec` |
         * | `useMidiEditorLaneGestures` | 力度柱 / 控制器点 | `set_midi_take` 的 expression |
         */
        const allowed = new Set([
            "midiInteractionScope.ts",
            "MidiItemEndBand.tsx",
            "useMidiEditorLaneGestures.ts",
        ]);
        for (const name of midiProductFiles()) {
            const code = stripSourceComments(midiSource(name));
            if (!code.includes("beginSnapGesture")) continue;
            expect(allowed.has(name), name + " 登记了吸附手势，但它不是编辑手势").toBe(true);
        }
    });

    it("G-NOTE-CLICK-NO-SEEK：seekToSource 只被空白单击调用", () => {
        const code = stripSourceComments(midiGestureSource());
        // 唯一的**调用**在 releaseAsBlankClick 里（类型声明不算调用）。
        const calls = code.match(/ctx\.seekToSource\(/g) ?? [];
        expect(calls).toHaveLength(1);
        const blank = code.slice(code.indexOf("function releaseAsBlankClick"));
        const blankBody = blank.slice(0, blank.indexOf("\n}\n"));
        expect(blankBody).toContain("ctx.seekToSource(");
        const note = code.slice(code.indexOf("function releaseAsNoteClick"));
        const noteBody = note.slice(0, note.indexOf("\n}\n"));
        expect(noteBody).not.toContain("seekToSource");
    });

    it("G-RANGE-ANCHOR-PRESERVED：范围选择的锚点不被按下点覆盖", () => {
        const code = stripSourceComments(midiSource("useMidiEditorCanvasHandlers.ts"));
        const writes = code.match(/selectionAnchorRef\.current =/g) ?? [];
        expect(writes.length).toBeGreaterThan(0);
        // 每一处写锚点都必须在"不是范围选择"的分支里。
        for (const match of code.matchAll(/if \((!)?mods\.rangeSelectActive\) \{/g)) {
            expect(match[1], "锚点写在了范围选择分支里").toBe("!");
        }
        expect(code).toContain("if (!mods.rangeSelectActive)");
    });

    it("G-ESC-SINGLE：Esc 归面板所有时全局分发器让路", () => {
        const dispatcher = stripSourceComments(
            source(join("features", "keybindings", "useKeybindings.ts")),
        );
        expect(dispatcher).toContain("midiEditorOwnsEscape()");
        expect(dispatcher).toContain("midiEditor.deselect");
        const root = stripSourceComments(midiSource("midiEditorActiveRoot.ts"));
        expect(root).toContain("export function claimMidiEscape");
        expect(root).toContain("export function midiEditorOwnsEscape");
        // 面板必须真的认领，否则声明永远为假。
        expect(stripSourceComments(midiSource("useMidiEditorWiring.ts"))).toContain(
            "claimMidiEscape()",
        );
    });

    it("G-SNAP-VIA-TARGETS：吸附落点经过目标集合，而不是只认识网格", () => {
        /*
         * 【装饰器住在哪里】`withMidiSnapTargets` 的唯一调用点是 `midiGestureSnap.ts`
         * 的 `snapGridFor` —— 手势表与时间伸缩两处都从那里取网格。判据因此分两半：
         * 装饰器只有一份；**没有任何 planner 直接拿裸网格**。
         */
        const snap = stripSourceComments(midiSource("midiGestureState.ts"));
        expect(snap).toContain("withMidiSnapTargets(");
        expect(snap).toContain("export function snapGridFor(");
        const gesture = stripSourceComments(midiSource("midiGestureTable.ts"));
        expect(gesture).toContain("snapGridFor(gesture, ctx)");
        expect(gesture.match(/grid: ctx\.grid/g) ?? []).toHaveLength(0);
        // 四个 planner 调用点（移动 / 左拉伸 / 右拉伸 / 复制移动）+ 时间伸缩。
        const consumers =
            (gesture.match(/grid: snapGridFor\(gesture, ctx\)/g) ?? []).length +
            (
                stripSourceComments(midiSource("midiGestureState.ts")).match(
                    /snapGridFor\(gesture, ctx\)/g,
                ) ?? []
            ).length;
        expect(consumers).toBeGreaterThanOrEqual(5);
        // 目标集合只在 `snapTargets` 里构造。
        const targets = stripSourceComments(
            source(join("features", "midiEditor", "snapTargets.ts")),
        );
        expect(targets).toContain("export function collectMidiSnapCandidates");
        expect(targets).toContain("export function nearestMidiSnap");
        expect(targets).toContain("export function withMidiSnapTargets");
    });

    it("G-UNITS-DECLARED：三个对话框里的每个数值字段都声明了单位", () => {
        for (const name of [
            "MidiTransformDialogs.tsx",
            "MidiVelocityDialog.tsx",
            "MidiTimeStretchDialog.tsx",
        ]) {
            const code = stripSourceComments(midiSource(name));
            /*
             * 每个 `<AppNumberField` 都必须带 `unit`。这条检查很笨，但"某个字段忘了
             * 写单位"正是 I32 要防的那件事 —— 而漏写不会报错，只会让用户看到一个
             * 没有量纲的数字。
             */
            const fields = code.split("<AppNumberField").slice(1);
            expect(fields.length, name + " 里没有数值字段？").toBeGreaterThan(0);
            for (const field of fields) {
                const head = field.slice(0, field.indexOf("/>") + 2);
                expect(head, name + " 里有一个没写单位的数值字段").toContain("unit=");
            }
            // 毫秒只允许作为**辅助读数**（`formatSecondsHint` 的输出），不是提交值。
            expect(code, name + " 里还有以毫秒提交的字段").not.toContain('unit="milliseconds"');
        }
        // 音乐单位的取值与网格下拉同一份（13 档），不是第二份字面量。
        const transform = stripSourceComments(midiSource("MidiTransformDialogs.tsx"));
        expect(transform).toContain("MIDI_GRID_SIZE_CHOICES");
        expect(transform).toContain("formatSecondsHint(");
        expect(transform).toContain("percentOfStepToSec(");
    });

    it("G-SELECTION-SCOPE：六条选择命令都经过作用域判据", () => {
        const specs = stripSourceComments(commandRegistrySource());
        const actions = stripSourceComments(midiSource("midiCommandActions.ts"));
        // 全选 / 反选 / 按音高 / 按通道 / 按力度 / 按长度。
        for (const fn of ["selectableIndices(", "scopedSelection(", "invertScopedSelection("]) {
            expect(specs + actions, "六条选择命令里缺了 " + fn).toContain(fn);
        }
        // 旧的"整表反选"已删除：它会选中隐藏通道。
        expect(specs).not.toContain("invertIndices(");
        expect(actions).not.toContain("invertIndices(");
    });
});
