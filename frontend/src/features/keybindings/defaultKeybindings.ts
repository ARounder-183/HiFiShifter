import type { ActionId, ActionMeta, KeybindingMap } from "./types";

/**
 * 默认快捷键映射表
 * 收录了项目中所有硬编码快捷键的默认值
 * key 为 "__none__" 表示无绑定
 */
export const DEFAULT_KEYBINDINGS: KeybindingMap = {
    // 模式切换
    "selection.cycleMarqueeMode": [{ key: "m" }],
    /*
     * 模式与工具切换：**统一 Alt+1..Alt+6 一排数字键**。
     *
     * 六项功能共用同一个修饰键与同一排主键，顺序即工具栏槽位；不占 F10 / F11
     *（菜单与宿主保留）、不占 Tab（焦点导航键 —— 浏览器靠它走遍每一个可聚焦
     * 表面，绑在 Tab 上会让全局分发器在捕获阶段 preventDefault，键盘用户因此进不去
     * MIDI 编辑器的力度行，那正是 `G-VELOCITY-LANE-TAB` 量的东西）。
     *
     * F6 / Shift+F6 由此专属于 layout.focusNext / layout.focusPrev，不再与
     * 模式切换抢键。macOS 上 Option+数字会产生特殊字符，由 keybindingMatch 的
     * 物理键归位统一处理。
     */
    "mode.toggle": [{ key: "1", alt: true }],
    "mode.selectTool": [{ key: "2", alt: true }],
    "mode.toggleBlockSelection": [{ key: "3", alt: true }],
    "mode.drawTool": [{ key: "4", alt: true }],
    "mode.lineTool": [{ key: "5", alt: true }],
    "mode.vibratoTool": [{ key: "6", alt: true }],

    // 播放 / 暂停：播放中暂停（光标留在当前位置），空闲时起播。
    "playback.toggle": [{ key: "space" }],
    // 播放 / 停止：播放中停止并回到本次起播点；空闲时起播（与 toggle 同为起播，
    "playback.stop": [{ key: "enter" }],
    // 节拍器开关：默认 `K`（对齐 Logic Pro 的节拍器键位惯例），不占用 `M`、`R`。
    "playback.metronome": [{ key: "k" }],
    "recording.toggle": [{ key: "r", ctrl: true }],
    "playback.focusCursor": [{ key: "'" }], // 聚焦播放光标
    "playback.seekLeft": [{ key: "arrowleft" }],
    "playback.seekRight": [{ key: "arrowright" }],
    // 自动滚屏开关：全局唯一入口（工具栏按钮与它同一条 action）。
    // F 此前被 MIDI 编辑器本地的「跟随播放头」占用，那个概念已删除（改用全局自动滚屏）。
    "view.toggleAutoScroll": [{ key: "f" }],
    "timeline.zoomIn": [{ key: "__none__" }],
    "timeline.zoomOut": [{ key: "__none__" }],

    // 编辑
    "edit.undo": [{ key: "z", ctrl: true }],
    // 重做：两个绑定都默认生效 —— `Ctrl+Shift+Z` 与 `Ctrl+Y` 是两套通行的
    // 重做惯例，用户往往两套都按。主绑定（下标 0）放 `Ctrl+Shift+Z`：它更
    // 通用，也是菜单显示与长按重复的基准。macOS 上 `ctrl` 自动渲染为 ⌘
    //（见 formatKeybinding），因此 Mac 侧显示为 ⌘⇧Z / ⌘Y。
    "edit.redo": [
        { key: "z", ctrl: true, shift: true },
        { key: "y", ctrl: true },
    ],
    "edit.selectAll": [{ key: "a", ctrl: true }],
    "edit.deselect": [{ key: "__none__" }],
    "edit.initialize": [{ key: "backspace" }],
    "edit.transposeCents": [{ key: "f", ctrl: true }],
    "edit.transposeDegrees": [{ key: "i", ctrl: true }],
    "edit.setPitch": [{ key: "0", ctrl: true }],
    "edit.average": [{ key: "e", ctrl: true }],
    "edit.smooth": [{ key: "m", ctrl: true }],
    "edit.addVibrato": [{ key: "b", ctrl: true }],
    "edit.quantize": [{ key: "p", ctrl: true }],
    "edit.meanQuantize": [{ key: "q", ctrl: true }],
    "edit.pasteVocalShifter": [{ key: "v", shift: true }],
    "edit.pasteTracks": [{ key: "v", ctrl: true, alt: true }],
    // 音频块范围 → 参数编辑器选区（批量入口；手势见 modifier.clipRangeToParamSelection）。
    // Ctrl+Shift+A 与 Ctrl+A（全选音频块）成对，语义即「把选中的音频块范围也纳入
    // 参数编辑器选区」；只作用于当前参数编辑器所属根轨道组内的音频块。
    "edit.addClipsToParamSelection": [{ key: "a", ctrl: true, shift: true }],
    // 反向操作默认不占键位（手势已覆盖单个音频块的取消场景）
    "edit.removeClipsFromParamSelection": [{ key: "__none__" }],

    // 布局（停靠窗体）
    // Ctrl/Cmd+Shift+F 与"浮起来"语义相称，且不与编辑快捷键冲突。
    "layout.toggleFloat": [{ key: "f", ctrl: true, shift: true }],
    "layout.focusNext": [{ key: "f6" }],
    "layout.focusPrev": [{ key: "f6", shift: true }],
    "layout.maximize": [{ key: "m", ctrl: true, shift: true }],
    // 面板：新建/解散不设默认键 —— 低频操作，菜单入口即可；可在此绑定。
    "layout.newPanel": [{ key: "__none__" }],
    "layout.dissolvePanel": [{ key: "__none__" }],

    // 宿主（插件形态）
    // 把键盘焦点交还宿主：一次性、低频、破坏性（焦点走了要再点回来），因此用
    // Ctrl+Shift+* 这一档，与 layout.toggleFloat / maximize 同级；`h` 在整张
    // 默认表里此前一次都没出现过（裸键、Ctrl、Shift、Alt 四个维度都空）。
    // 菜单项已删除：点两下菜单还不如直接用鼠标点宿主窗口，而快捷键只要一下。
    "host.handKeyboardToHost": [{ key: "h", ctrl: true, shift: true }],

    // 工程
    "project.new": [{ key: "n", ctrl: true }],
    "project.open": [{ key: "o", ctrl: true, shift: true }],
    "project.save": [{ key: "s", ctrl: true }],
    "project.saveAs": [{ key: "s", ctrl: true, shift: true }],
    // 三种格式的直存动作与「导入特定文件」同一范式：**默认不占键位**（格式选择
    // 本身是低频决定，绑死默认键只会挤掉用户真正想要的组合），但可在此绑定。
    "project.saveAsHshp": [{ key: "__none__" }],
    "project.saveAsJson": [{ key: "__none__" }],
    "project.saveAsZip": [{ key: "__none__" }],
    "project.export": [{ key: "e", ctrl: true }],
    "project.importMedia": [{ key: "o", ctrl: true }],
    "project.importMidi": [{ key: "__none__" }],
    "project.importHifishifter": [{ key: "__none__" }],
    "project.importReaper": [{ key: "__none__" }],
    "project.importVocalShifter": [{ key: "__none__" }],

    // 轨道
    "track.add": [{ key: "t", ctrl: true }],
    "track.clone": [{ key: "d", ctrl: true }],
    "track.delete": [{ key: "delete", ctrl: true }],
    "track.selectUp": [{ key: "arrowup" }],
    "track.selectDown": [{ key: "arrowdown" }],
    // 静音/独奏默认不占键位，用户可在快捷键设置中自行绑定。
    "track.toggleMute": [{ key: "__none__" }],
    "track.toggleSolo": [{ key: "__none__" }],

    // Clip 操作
    "clip.delete": [{ key: "delete" }],
    "clip.copy": [{ key: "c", ctrl: true }],
    "clip.cut": [{ key: "x", ctrl: true }],
    "clip.paste": [{ key: "v", ctrl: true }],
    "clip.split": [{ key: "s" }],
    "clip.normalize": [{ key: "n", ctrl: true, shift: true }],
    "clip.group": [{ key: "g" }],
    "clip.ungroup": [{ key: "u" }],
    "clip.cycleTake": [{ key: "t" }],
    "clip.cycleTakePrev": [{ key: "t", shift: true }],

    // PianoRoll 操作
    "pianoRoll.copy": [{ key: "c", ctrl: true }],
    "pianoRoll.cut": [{ key: "x", ctrl: true }],
    "pianoRoll.paste": [{ key: "v", ctrl: true }],
    // 参数线平移三档变化幅度：
    // - 默认（无修饰键）：每参数的常规步长（音高 ±1 半音等）；
    // - Shift：大幅步长（音高 ±1200 音分 = 一个八度等）；
    // - Ctrl：微调步长（音高 ±1 音分等）。
    // 注意：Shift 按下时 e.key 是上档字符（US 布局 Shift+= 产出 "+"），
    // 匹配时按 e.code 物理键位归位（见 keybindingMatch.ts）。
    "pianoRoll.shiftParamUp": [{ key: "=" }],
    "pianoRoll.shiftParamDown": [{ key: "-" }],
    "pianoRoll.shiftParamUpSelection": [{ key: "]" }],
    "pianoRoll.shiftParamDownSelection": [{ key: "[" }],
    "pianoRoll.shiftParamUpLarge": [{ key: "=", shift: true }],
    "pianoRoll.shiftParamDownLarge": [{ key: "-", shift: true }],
    "pianoRoll.shiftParamUpSelectionLarge": [{ key: "]", shift: true }],
    "pianoRoll.shiftParamDownSelectionLarge": [{ key: "[", shift: true }],
    "pianoRoll.shiftParamUpSmall": [{ key: "=", ctrl: true }],
    "pianoRoll.shiftParamDownSmall": [{ key: "-", ctrl: true }],
    "pianoRoll.shiftParamUpSelectionSmall": [{ key: "]", ctrl: true }],
    "pianoRoll.shiftParamDownSelectionSmall": [{ key: "[", ctrl: true }],
    "pianoRoll.vibratoDragAmplitudeIncrease": [{ key: "arrowup" }],
    "pianoRoll.vibratoDragAmplitudeDecrease": [{ key: "arrowdown" }],
    "pianoRoll.vibratoDragFrequencyIncrease": [{ key: "arrowleft" }],
    "pianoRoll.vibratoDragFrequencyDecrease": [{ key: "arrowright" }],
    // 拖拽颤音时切换预设：`,` / `.` 是绘图软件里最常见的"上/下一个"位置，
    // 落在右手小指与无名指的静止位上，按住左键拖拽时也能顺手按到。
    // 只在拖拽期间生效（`scopedContext: "pianoRollVibratoDrag"`），因此不会
    // 与任何全局动作抢键。
    "pianoRoll.vibratoPresetPrev": [{ key: "," }],
    "pianoRoll.vibratoPresetNext": [{ key: "." }],
    // 拖动方向循环切换：默认 `D`（Direction）。除切换设置外，左键拖拽参数线
    // 期间按下同一键可即时切换本次拖拽的方向 —— 触控板用户无法在按住左键
    // 的同时按下右键，这条键位是「右键拖拽中切换方向」的等价替代。
    "pianoRoll.cycleDragDirection": [{ key: "d" }],

    // 参数块操作（仅在参数编辑器 + 参数块选择模式下激活）
    "paramBlock.split": [{ key: "s" }],
    // Backspace 归 edit.initialize（参数线初始化），块删除只占 Delete，避免同键冲突。
    "paramBlock.delete": [{ key: "delete" }],
    "paramBlock.group": [{ key: "g" }],
    "paramBlock.ungroup": [{ key: "u" }],
    "paramBlock.selectAll": [{ key: "a", ctrl: true }],
    "paramBlock.deselect": [{ key: "__none__" }],
    "paramBlock.restoreGame": [{ key: "__none__" }],
    "paramBlock.restoreDeleted": [{ key: "__none__" }],
    "paramBlock.normalizePitch": [{ key: "__none__" }],

    // MIDI 音符编辑器
    // 【为什么每条都带 scopedContext】这些键与时间轴/参数编辑器**同键异义**
    // （S 分割音符 vs 分割片段、Delete 删音符 vs 删片段）。作用域让焦点裁决，
    // 而不是让两组绑定互相抢占 —— 见 focusRouting.scopePriority 的 midiEditorSelect。
    "midiEditor.copy": [{ key: "c", ctrl: true }],
    "midiEditor.cut": [{ key: "x", ctrl: true }],
    "midiEditor.paste": [{ key: "v", ctrl: true }],
    "midiEditor.duplicate": [
        { key: "d", ctrl: true },
        // Shift = 按选区跨度重复（同一个动作，载荷不同，见 App 的分发）。
        { key: "d", ctrl: true, shift: true },
    ],
    "midiEditor.delete": [{ key: "delete" }, { key: "backspace" }],
    "midiEditor.selectAll": [{ key: "a", ctrl: true }],
    "midiEditor.deselect": [{ key: "escape" }],
    // 【为什么不进 Tab】Tab 是焦点导航键；[ / ] 只选不移动，也不抢焦点。
    "midiEditor.selectPreviousNote": [{ key: "[" }],
    "midiEditor.selectNextNote": [{ key: "]" }],
    "midiEditor.quantize": [{ key: "q" }],
    "midiEditor.transpose": [{ key: "t" }],
    "midiEditor.legato": [{ key: "l" }],
    "midiEditor.split": [{ key: "s" }],
    "midiEditor.join": [{ key: "j" }],
    "midiEditor.nudgeLeft": [{ key: "arrowleft" }],
    "midiEditor.nudgeRight": [{ key: "arrowright" }],
    "midiEditor.nudgeUp": [{ key: "arrowup" }],
    "midiEditor.nudgeDown": [{ key: "arrowdown" }],
    "midiEditor.nudgeOctaveUp": [{ key: "arrowup", shift: true }],
    "midiEditor.nudgeOctaveDown": [{ key: "arrowdown", shift: true }],
    /*
     * 播放头按网格步进（M-07 / D-44）。
     *
     * 【为什么需要】方向键在 MIDI 表面永远命中 `nudge`，全局的
     * `playback.seekLeft/Right` 因此**不可达** —— 用户想"往前走一格"只能点标尺。
     * 这两条是**导航**（I30）：它们按格走，不再吸附。
     */
    "midiEditor.seekByGridLeft": [{ key: "arrowleft", ctrl: true }],
    "midiEditor.seekByGridRight": [{ key: "arrowright", ctrl: true }],
    /*
     * 命令带：`Ctrl+K`。
     *
     * 【为什么是它】`Ctrl+K` 在这个应用里此前**没有绑定**（唯一带 k 的是裸 `k`
     * = 节拍器），而它是"命令 / 搜索"这个动作在桌面软件里最通用的键位。
     * macOS 由平台层把 Ctrl 换成 ⌘（与其余绑定同一条路径）。
     */
    "midiEditor.mute": [{ key: "m" }],
    /*
     * 音符属性：`F2`（REAPER 的 Note properties）。
     *
     * 【为什么必须有一个单键入口】双击是**删除**，右键是菜单 —— 打开属性面板
     * 此前只有"先选中、再右键、再点第三层"。F2 是 DAW 里这件事的通用键位，
     * 而且它不与任何既有绑定冲突（`F*` 在这一层此前一个都没绑）。
     */
    "midiEditor.noteProperties": [{ key: "f2" }],
    /*
     * 按**跨度**重复：`Ctrl+Shift+D`。
     *
     * 【为什么不是默认】默认的「重复」按**网格**走（见 `duplicate`）：连按 Ctrl+D
     * 建出一串等距的音符，而"等距"应当是**网格**而不是"我第一次选多宽"。
     * 按跨度那一条仍然保留 —— 复刻一段节奏型时它才是对的那个。
     */
    "midiEditor.velocityUp": [{ key: "arrowup", alt: true }],
    "midiEditor.velocityDown": [{ key: "arrowdown", alt: true }],
    "midiEditor.zoomIn": [{ key: "=" }],
    "midiEditor.zoomOut": [{ key: "-" }],
    "midiEditor.zoomToFit": [{ key: "z", shift: true }],
    /*
     * 适配音域：`Shift+Z` 已经是「适配宽度」，所以纵向那一半取同一组键的 Alt 变体。
     * 两者成对但不互相抢占：适配宽度是"看全这条片段"，适配音域是"看全这个音域"。
     */
    "midiEditor.fitPitchRange": [{ key: "z", shift: true, alt: true }],
    // 【为什么不绑 Tab】Tab 是焦点导航键，抢占它会破坏键盘可达性。
    "midiEditor.openHostEditor": [{ key: "__none__" }],

    // 修饰键行为
    // 多选切换默认为主修饰键（Windows: Ctrl / macOS: ⌘），对齐文件管理器
    // 与 DAW 的"按住主修饰键点击追加选择"惯例；ctrl 字段在 macOS 上自动
    // 映射为 ⌘（isModifierActive 走 isPrimaryModifierDown）。
    "modifier.clipMultiSelectToggle": [
        {
            key: "control",
            modifierOnly: true,
            ctrl: true,
        },
    ],
    // 范围选择默认 Shift（按住并点击 = 从上次锚点到点击处范围选择）。
    "modifier.clipRangeSelect": [{ key: "shift", modifierOnly: true, shift: true }],
    // 音高调整默认 Alt+Shift：避免与 Slip/拉伸（Alt）、临时关吸附（Shift）
    // 的单修饰键语义重叠，同时保留 Shift+点击范围选择/⌘+点击多选等点击行为。
    "modifier.clipPitchDrag": [
        {
            key: "alt",
            modifierOnly: true,
            alt: true,
            shift: true,
        },
    ],
    "modifier.clipSlipEdit": [{ key: "alt", modifierOnly: true, alt: true }],
    // 轨道视图：clip 边缘拖动时从 trim 变为 stretch（改播放速率、内容不被裁掉）。
    "modifier.clipStretch": [{ key: "alt", modifierOnly: true, alt: true }],
    // 参数编辑器：拖动参数选区边缘时拉伸选区。与上面**分离**——两个表面各自的
    // 拉伸语义独立可改绑（此前共用一个 action，改一处会同时改另一处）。
    "modifier.paramStretch": [{ key: "alt", modifierOnly: true, alt: true }],
    "modifier.clipNoSnap": [{ key: "shift", modifierOnly: true, shift: true }],
    // macOS 上 ctrl 字段会自动映射为 Command（⌘），因此默认复制拖动为 ⌘+拖动；
    // 避免占用 Option，Option 保留给拉伸/滑动编辑等交替操作。
    "modifier.clipCopyDrag": [{ key: "control", modifierOnly: true, ctrl: true }],
    "modifier.clipCrossfadeGrip": [
        {
            key: "control",
            modifierOnly: true,
            ctrl: true,
        },
    ],
    // 按住并右键单击音频块：把该块范围并入参数编辑器选区（再右键一次取消）。
    // 默认 Alt —— 时间轴的选择类修饰键已被占用（Ctrl=多选切换/复制拖动、
    // Shift=范围选择/临时关吸附），而 Alt 在时间轴上只有拖拽语义
    // （slip/拉伸/淡化曲率），点击层是空的（见 clipSelectionModifiers：
    // 物理 Alt 按下时会绕过两个选择修饰键，点击退回普通选择预备）。
    "modifier.clipRangeToParamSelection": [{ key: "alt", modifierOnly: true, alt: true }],
    // 淡化包络曲率：对齐 REAPER “Alt 拖动调整张力”惯例；Alt 在
    // 包络线/交叉点目标上无其他绑定，语义干净。
    "modifier.fadeCurvatureDrag": [{ key: "alt", modifierOnly: true, alt: true }],
    // 参数线点击循环切换曲线类型：默认 Ctrl。macOS 上 ctrl 字段自动映射
    // 为 ⌘（与 copyDrag/crossfadeGrip 同一约定）；operationType 用独立
    // "click"，与既有 Ctrl+drag 系键位不构成同类型冲突。
    "modifier.fadeShapeCycleClick": [
        {
            key: "control",
            modifierOnly: true,
            ctrl: true,
        },
    ],
    "modifier.horizontalZoom": [{ key: "__none__", modifierOnly: true }],
    "modifier.pianoRollVerticalZoom": [
        {
            key: "control",
            modifierOnly: true,
            ctrl: true,
        },
    ],
    "modifier.scrollHorizontal": [
        {
            key: "shift",
            modifierOnly: true,
            shift: true,
        },
    ],
    "modifier.scrollVertical": [{ key: "alt", modifierOnly: true, alt: true }],
    // 悬停在原生滚动条上滚轮时的"缩放"修饰键（无修饰键时滚轮 = 该轴滚动）。
    // 默认 Alt：与 REAPER 等对齐；仅在滚动条悬停语境生效，不与全局
    // scrollVertical（同为 Alt）冲突 —— 悬停滚动条时本键位优先。
    "modifier.scrollbarZoom": [{ key: "alt", modifierOnly: true, alt: true }],
    "modifier.pianoKeysVerticalScroll": [{ key: "__none__", modifierOnly: true }],
    "modifier.pianoKeysVerticalZoom": [{ key: "alt", modifierOnly: true, alt: true }],
    // 琴键列上的横向缩放。参数编辑器左轴没有这个入口（它的横向就是时间轴，
    // 由主画布承担）；MIDI 卷帘的琴键列独立于横向滚动容器，需要一个前向入口，
    // 否则 Ctrl 在琴键上“什么都不发生”。
    "modifier.pianoKeysHorizontalZoom": [
        {
            key: "control",
            modifierOnly: true,
            ctrl: true,
        },
    ],
    "modifier.paramMorph": [{ key: "alt", modifierOnly: true, alt: true }],
    // 参数编辑器多选区：按住 + 拖动 = 追加一段选区，按住 + 点击已有段 = 取消该段
    // （与时间轴 ⌘/Ctrl + 点击的多选切换同源语义）。默认主修饰键，macOS 上
    // 由 ctrl 字段自动映射为 ⌘（见 platform.ts）。
    "modifier.paramMultiSelect": [{ key: "control", modifierOnly: true, ctrl: true }],
    // 参数块范围选择：与 Clip 的 Shift 点击同义，从上次点击的锚点扩展到目标块。
    "modifier.paramRangeSelect": [{ key: "shift", modifierOnly: true, shift: true }],
    // 参数块选择模式：点击与拖拽是两种可区分手势，因此 Alt 可以同时承担
    // 「块上点击分割」与「空白拖拽新建」；Ctrl+Alt 在空白处额外表示拉平新建。
    "modifier.paramBlockSplitAtClick": [{ key: "alt", modifierOnly: true, alt: true }],
    "modifier.paramBlockCreate": [{ key: "alt", modifierOnly: true, alt: true }],
    "modifier.paramBlockCreateFlat": [{ key: "alt", modifierOnly: true, ctrl: true, alt: true }],
    "modifier.paramFineAdjust": [{ key: "control", modifierOnly: true, ctrl: true }],
    "modifier.vibratoAmplitudeAdjust": [{ key: "__none__", modifierOnly: true }],
    "modifier.vibratoFrequencyAdjust": [{ key: "alt", modifierOnly: true, alt: true }],
    // 记事本编辑区字号：按住主修饰键 + 面板内滚轮 = 缩放。默认主修饰键，
    // macOS 上由 ctrl 字段自动映射为 ⌘（见 platform.ts）—— 与浏览器/设计工具的
    // ⌘+滚轮缩放同源，而不是 macOS 上留给系统辅助功能的 Ctrl+滚轮。
    "modifier.notebookFontZoom": [{ key: "control", modifierOnly: true, ctrl: true }],
    // MIDI 音符编辑器：**完全镜像 Clip 的选择语言**。
    //
    // 旧默认把 noteMultiSelect 与 noteRangeSelect 都绑到 Shift：两个布尔同时为真、
    // 互相覆盖，于是“Shift 点击”到底是切换还是范围取决于判断顺序 —— 用户看到的
    // 就是“选择逻辑很奇怪”。现在与时间轴逐条对齐：
    //   Ctrl/⌘ 点击 = 切换多选（modifier.clipMultiSelectToggle 同义）
    //   Shift  点击 = 从锚点范围选择（modifier.clipRangeSelect 同义）
    //   互斥（同时按 = 普通单选）、Alt 旁路（用于擦除）
    // 拖拽语义独立：Ctrl 拖 = 复制（与 clipCopyDrag 同义）、Shift 拖 = 免吸附
    // （与 clipNoSnap 同义）。点击与拖拽是两种手势，同一个键因此可以承担两义。
    "modifier.noteMultiSelect": [
        {
            key: "control",
            modifierOnly: true,
            ctrl: true,
        },
    ],
    "modifier.noteRangeSelect": [{ key: "shift", modifierOnly: true, shift: true }],
    "modifier.noteCopyDrag": [
        {
            key: "control",
            modifierOnly: true,
            ctrl: true,
        },
    ],
    "modifier.noteNoSnap": [{ key: "shift", modifierOnly: true, shift: true }],
    /*
     * 音高来源的 A/B 旁通：默认 Shift。
     *
     * 与 noteRangeSelect / noteNoSnap 共用 Shift 是**刻意**的：那两条只在"点击 /
     * 拖动"时生效，而这一条只在"按住不放"时改变**绘制**。三者不争同一次手势。
     */
    "modifier.sourceBypass": [{ key: "shift", modifierOnly: true, shift: true }],
    "modifier.noteFineAdjust": [{ key: "control", modifierOnly: true, ctrl: true }],
    // 控制器点拖动时"只改值"：锁住时间轴、只改纵向。与"免吸附"是两个维度，
    // 因此可以同时按住（免吸附 + 锁时间）。
    "modifier.noteValueOnly": [{ key: "control", modifierOnly: true, ctrl: true }],
    // 滚动容器里的 Home/End：默认滚到内容首尾；按住主修饰键改为移动播放头。
    "modifier.transportSeek": [{ key: "control", modifierOnly: true, ctrl: true }],
    // 擦除（旁路一切选择修饰键）：点击音符 = 删掉它，点击控制器点 = 删掉那个点。
    "modifier.noteErase": [{ key: "alt", modifierOnly: true, alt: true }],
    // 力度柱拖动：按住 = 在起点与终点之间画一条斜坡，而不是逐柱设置。
    "modifier.noteVelocityRamp": [{ key: "alt", modifierOnly: true, alt: true }],

    // 命令带（命令带自己的局部键盘模型读取这些绑定；全局层硬排除）
    "commandPalette.open": [{ key: "k", ctrl: true }],
    "commandPalette.next": [{ key: "arrowdown" }],
    "commandPalette.previous": [{ key: "arrowup" }],
    "commandPalette.pageNext": [{ key: "pagedown" }],
    "commandPalette.pagePrevious": [{ key: "pageup" }],
    "commandPalette.accept": [{ key: "enter" }],
    "commandPalette.close": [{ key: "escape" }],

    // 快速搜索
    "quickSearch.open": [{ key: "f", ctrl: true }],
    "quickSearch.navigate.up": [{ key: "arrowup" }, { key: "k", ctrl: true }],
    "quickSearch.navigate.down": [{ key: "arrowdown" }, { key: "j", ctrl: true }],
    "quickSearch.preview": [{ key: "space" }],
    "quickSearch.confirm": [{ key: "enter" }],
    "quickSearch.confirmContinue": [{ key: "enter", shift: true }],
    "quickSearch.close": [{ key: "escape" }],
};

/**
 * 操作元信息（用于 UI 分组 & 显示）
 */
export const ACTION_META: Record<ActionId, ActionMeta> = {
    "selection.cycleMarqueeMode": {
        labelKey: "kb_selection_cycle_marquee_mode",
        group: "edit",
    },
    "mode.toggle": { labelKey: "kb_mode_toggle", group: "mode" },
    "mode.selectTool": { labelKey: "kb_mode_select_tool", group: "mode" },
    "mode.toggleBlockSelection": {
        labelKey: "kb_mode_toggle_block_selection",
        group: "mode",
    },
    "mode.drawTool": { labelKey: "kb_mode_draw_tool", group: "mode" },
    "mode.lineTool": { labelKey: "kb_mode_line_tool", group: "mode" },
    "mode.vibratoTool": { labelKey: "kb_mode_vibrato_tool", group: "mode" },

    "playback.toggle": { labelKey: "kb_playback_toggle", group: "playback" },
    "playback.stop": { labelKey: "kb_playback_stop", group: "playback" },
    "playback.metronome": { labelKey: "kb_playback_metronome", group: "playback" },
    "recording.toggle": { labelKey: "kb_recording_toggle", group: "playback" },
    "playback.focusCursor": {
        labelKey: "kb_playback_focus_cursor",
        group: "playback",
    },
    "view.toggleAutoScroll": {
        labelKey: "kb_view_toggle_auto_scroll",
        group: "playback",
    },
    "playback.seekLeft": {
        labelKey: "kb_playback_seek_left",
        group: "playback",
    },
    "playback.seekRight": {
        labelKey: "kb_playback_seek_right",
        group: "playback",
    },
    "timeline.zoomIn": {
        labelKey: "kb_timeline_zoom_in",
        group: "playback",
        scopedContext: "timelineFocus",
    },
    "timeline.zoomOut": {
        labelKey: "kb_timeline_zoom_out",
        group: "playback",
        scopedContext: "timelineFocus",
    },
    "edit.undo": { labelKey: "kb_edit_undo", group: "edit" },
    "edit.redo": { labelKey: "kb_edit_redo", group: "edit" },
    "edit.selectAll": { labelKey: "kb_edit_select_all", group: "edit" },
    "edit.deselect": { labelKey: "kb_edit_deselect", group: "edit" },
    "edit.initialize": {
        labelKey: "kb_edit_initialize",
        group: "paramEditor",
        scopedContext: "paramEditorSelect",
    },
    "edit.transposeCents": {
        labelKey: "kb_edit_transpose_cents",
        group: "paramEditor",
        scopedContext: "paramEditorSelect",
    },
    "edit.transposeDegrees": {
        labelKey: "kb_edit_transpose_degrees",
        group: "paramEditor",
        scopedContext: "paramEditorSelect",
    },
    "edit.setPitch": {
        labelKey: "kb_edit_set_pitch",
        group: "paramEditor",
        scopedContext: "paramEditorSelect",
    },
    "edit.average": {
        labelKey: "kb_edit_average",
        group: "paramEditor",
        scopedContext: "paramEditorSelect",
    },
    "edit.smooth": {
        labelKey: "kb_edit_smooth",
        group: "paramEditor",
        scopedContext: "paramEditorSelect",
    },
    "edit.addVibrato": {
        labelKey: "kb_edit_add_vibrato",
        group: "paramEditor",
        scopedContext: "paramEditorSelect",
    },
    "edit.quantize": {
        labelKey: "kb_edit_quantize",
        group: "paramEditor",
        scopedContext: "paramEditorSelect",
    },
    "edit.meanQuantize": {
        labelKey: "kb_edit_mean_quantize",
        group: "paramEditor",
        scopedContext: "paramEditorSelect",
    },
    "edit.pasteVocalShifter": {
        labelKey: "kb_edit_paste_vocalshifter",
        group: "edit",
    },
    "edit.pasteTracks": {
        labelKey: "kb_edit_paste_tracks",
        group: "edit",
    },
    "edit.addClipsToParamSelection": {
        labelKey: "kb_edit_add_clips_to_param_selection",
        group: "edit",
    },
    "edit.removeClipsFromParamSelection": {
        labelKey: "kb_edit_remove_clips_from_param_selection",
        group: "edit",
    },

    "project.new": { labelKey: "kb_project_new", group: "project" },
    "project.open": { labelKey: "kb_project_open", group: "project" },
    "project.save": { labelKey: "kb_project_save", group: "project" },
    "project.saveAs": { labelKey: "kb_project_save_as", group: "project" },
    "project.saveAsHshp": { labelKey: "kb_project_save_as_hshp", group: "project" },
    "project.saveAsJson": { labelKey: "kb_project_save_as_json", group: "project" },
    "project.saveAsZip": { labelKey: "kb_project_save_as_zip", group: "project" },
    "project.export": { labelKey: "kb_project_export", group: "project" },
    "project.importMedia": { labelKey: "kb_project_import_media", group: "project" },
    "project.importMidi": { labelKey: "kb_project_import_midi", group: "project" },
    "project.importHifishifter": {
        labelKey: "kb_project_import_hifishifter",
        group: "project",
    },
    "project.importReaper": {
        labelKey: "kb_project_import_reaper",
        group: "project",
    },
    "project.importVocalShifter": {
        labelKey: "kb_project_import_vocalshifter",
        group: "project",
    },

    "track.add": { labelKey: "kb_track_add", group: "project" },
    // 克隆/删除选中轨道是轨道面板操作：与全局操作（如 clip.delete 的裸
    // Delete）共用按键时由焦点裁决 —— 焦点在轨道头优先轨道操作，否则落
    // 回全局操作（拷贝/粘贴同构的焦点路由，见 focusRouting.ts）。
    "track.clone": {
        labelKey: "kb_track_clone",
        group: "project",
        scopedContext: "trackHeaderFocus",
    },
    "track.delete": {
        labelKey: "kb_track_delete",
        group: "project",
        scopedContext: "trackHeaderFocus",
    },
    "track.selectUp": { labelKey: "kb_track_select_up", group: "project" },
    "track.selectDown": { labelKey: "kb_track_select_down", group: "project" },
    "track.toggleMute": { labelKey: "kb_track_toggle_mute", group: "project" },
    "track.toggleSolo": { labelKey: "kb_track_toggle_solo", group: "project" },

    "clip.delete": { labelKey: "kb_clip_delete", group: "clip" },
    "clip.copy": { labelKey: "kb_clip_copy", group: "clip" },
    "clip.cut": { labelKey: "kb_clip_cut", group: "clip" },
    "clip.paste": { labelKey: "kb_clip_paste", group: "clip" },
    "clip.split": { labelKey: "kb_clip_split", group: "clip" },
    "clip.normalize": { labelKey: "kb_clip_normalize", group: "clip" },
    "clip.group": { labelKey: "kb_clip_group", group: "clip" },
    "clip.ungroup": { labelKey: "kb_clip_ungroup", group: "clip" },
    "clip.cycleTake": { labelKey: "kb_clip_cycle_take", group: "clip" },
    "clip.cycleTakePrev": { labelKey: "kb_clip_cycle_take_prev", group: "clip" },

    "pianoRoll.copy": {
        labelKey: "kb_pianoroll_copy",
        group: "pianoRoll",
        scopedContext: "paramEditorSelect",
    },
    "pianoRoll.cut": {
        labelKey: "kb_pianoroll_cut",
        group: "pianoRoll",
        scopedContext: "paramEditorSelect",
    },
    "pianoRoll.paste": {
        labelKey: "kb_pianoroll_paste",
        group: "pianoRoll",
        scopedContext: "paramEditorSelect",
    },
    "pianoRoll.shiftParamUp": {
        labelKey: "kb_pianoroll_shift_param_up",
        group: "pianoRoll",
    },
    "pianoRoll.shiftParamDown": {
        labelKey: "kb_pianoroll_shift_param_down",
        group: "pianoRoll",
    },
    "pianoRoll.shiftParamUpSelection": {
        labelKey: "kb_pianoroll_shift_param_up_selection",
        group: "pianoRoll",
    },
    "pianoRoll.shiftParamDownSelection": {
        labelKey: "kb_pianoroll_shift_param_down_selection",
        group: "pianoRoll",
    },
    "pianoRoll.shiftParamUpLarge": {
        labelKey: "kb_pianoroll_shift_param_up_large",
        group: "pianoRoll",
    },
    "pianoRoll.shiftParamDownLarge": {
        labelKey: "kb_pianoroll_shift_param_down_large",
        group: "pianoRoll",
    },
    "pianoRoll.shiftParamUpSmall": {
        labelKey: "kb_pianoroll_shift_param_up_small",
        group: "pianoRoll",
    },
    "pianoRoll.shiftParamDownSmall": {
        labelKey: "kb_pianoroll_shift_param_down_small",
        group: "pianoRoll",
    },
    "pianoRoll.shiftParamUpSelectionLarge": {
        labelKey: "kb_pianoroll_shift_param_up_selection_large",
        group: "pianoRoll",
    },
    "pianoRoll.shiftParamDownSelectionLarge": {
        labelKey: "kb_pianoroll_shift_param_down_selection_large",
        group: "pianoRoll",
    },
    "pianoRoll.shiftParamUpSelectionSmall": {
        labelKey: "kb_pianoroll_shift_param_up_selection_small",
        group: "pianoRoll",
    },
    "pianoRoll.shiftParamDownSelectionSmall": {
        labelKey: "kb_pianoroll_shift_param_down_selection_small",
        group: "pianoRoll",
    },
    "pianoRoll.vibratoDragAmplitudeIncrease": {
        labelKey: "kb_pianoroll_vibrato_drag_amp_increase",
        group: "pianoRoll",
        scopedContext: "pianoRollVibratoDrag",
    },
    "pianoRoll.vibratoDragAmplitudeDecrease": {
        labelKey: "kb_pianoroll_vibrato_drag_amp_decrease",
        group: "pianoRoll",
        scopedContext: "pianoRollVibratoDrag",
    },
    "pianoRoll.vibratoDragFrequencyIncrease": {
        labelKey: "kb_pianoroll_vibrato_drag_freq_increase",
        group: "pianoRoll",
        scopedContext: "pianoRollVibratoDrag",
    },
    "pianoRoll.vibratoDragFrequencyDecrease": {
        labelKey: "kb_pianoroll_vibrato_drag_freq_decrease",
        group: "pianoRoll",
        scopedContext: "pianoRollVibratoDrag",
    },
    "pianoRoll.vibratoPresetPrev": {
        labelKey: "kb_pianoroll_vibrato_preset_prev",
        group: "pianoRoll",
        scopedContext: "pianoRollVibratoDrag",
    },
    "pianoRoll.vibratoPresetNext": {
        labelKey: "kb_pianoroll_vibrato_preset_next",
        group: "pianoRoll",
        scopedContext: "pianoRollVibratoDrag",
    },
    "pianoRoll.cycleDragDirection": {
        labelKey: "kb_pianoroll_cycle_drag_direction",
        group: "pianoRoll",
    },

    // ── 参数块操作 ─────────────────────────────────────────────
    "paramBlock.split": {
        labelKey: "kb_param_block_split",
        group: "paramBlock",
        scopedContext: "paramEditorBlock",
    },
    "paramBlock.delete": {
        labelKey: "kb_param_block_delete",
        group: "paramBlock",
        scopedContext: "paramEditorBlock",
    },
    "paramBlock.group": {
        labelKey: "kb_param_block_group",
        group: "paramBlock",
        scopedContext: "paramEditorBlock",
    },
    "paramBlock.ungroup": {
        labelKey: "kb_param_block_ungroup",
        group: "paramBlock",
        scopedContext: "paramEditorBlock",
    },
    "paramBlock.selectAll": {
        labelKey: "kb_param_block_select_all",
        group: "paramBlock",
        scopedContext: "paramEditorBlock",
    },
    "paramBlock.deselect": {
        labelKey: "kb_param_block_deselect",
        group: "paramBlock",
        scopedContext: "paramEditorBlock",
    },
    "paramBlock.restoreGame": {
        labelKey: "kb_param_block_restore_game",
        group: "paramBlock",
        scopedContext: "paramEditorBlock",
    },
    "paramBlock.restoreDeleted": {
        labelKey: "kb_param_block_restore_deleted",
        group: "paramBlock",
        scopedContext: "paramEditorBlock",
    },
    "paramBlock.normalizePitch": {
        labelKey: "kb_param_block_normalize_pitch",
        group: "paramBlock",
        scopedContext: "paramEditorBlock",
    },

    // ── MIDI 音符编辑器 ───────────────────────────────────────────
    // 作用域统一为 `midiEditorSelect`：焦点不在 MIDI 编辑器时**硬排除**
    // （scopePriority 返回 Infinity），因此 S / Delete / Ctrl+C 这些与时间轴
    // 同键的动作不会互相抢占。
    "midiEditor.copy": {
        labelKey: "kb_midi_editor_copy",
        group: "midiEditor",
        scopedContext: "midiEditorSelect",
    },
    "midiEditor.cut": {
        labelKey: "kb_midi_editor_cut",
        group: "midiEditor",
        scopedContext: "midiEditorSelect",
    },
    "midiEditor.paste": {
        labelKey: "kb_midi_editor_paste",
        group: "midiEditor",
        scopedContext: "midiEditorSelect",
    },
    "midiEditor.duplicate": {
        labelKey: "kb_midi_editor_duplicate",
        group: "midiEditor",
        scopedContext: "midiEditorSelect",
    },
    "midiEditor.delete": {
        labelKey: "kb_midi_editor_delete",
        group: "midiEditor",
        scopedContext: "midiEditorSelect",
    },
    "midiEditor.selectAll": {
        labelKey: "kb_midi_editor_select_all",
        group: "midiEditor",
        scopedContext: "midiEditorSelect",
    },
    "midiEditor.deselect": {
        labelKey: "kb_midi_editor_deselect",
        group: "midiEditor",
        scopedContext: "midiEditorSelect",
    },
    "midiEditor.selectPreviousNote": {
        labelKey: "kb_midi_editor_select_previous_note",
        group: "midiEditor",
        scopedContext: "midiEditorSelect",
    },
    "midiEditor.selectNextNote": {
        labelKey: "kb_midi_editor_select_next_note",
        group: "midiEditor",
        scopedContext: "midiEditorSelect",
    },
    "midiEditor.quantize": {
        labelKey: "kb_midi_editor_quantize",
        group: "midiEditor",
        scopedContext: "midiEditorSelect",
    },
    "midiEditor.transpose": {
        labelKey: "kb_midi_editor_transpose",
        group: "midiEditor",
        scopedContext: "midiEditorSelect",
    },
    "midiEditor.legato": {
        labelKey: "kb_midi_editor_legato",
        group: "midiEditor",
        scopedContext: "midiEditorSelect",
    },
    "midiEditor.split": {
        labelKey: "kb_midi_editor_split",
        group: "midiEditor",
        scopedContext: "midiEditorSelect",
    },
    "midiEditor.join": {
        labelKey: "kb_midi_editor_join",
        group: "midiEditor",
        scopedContext: "midiEditorSelect",
    },
    "midiEditor.nudgeLeft": {
        labelKey: "kb_midi_editor_nudge_left",
        group: "midiEditor",
        scopedContext: "midiEditorSelect",
    },
    "midiEditor.seekByGridLeft": {
        labelKey: "kb_midi_editor_seek_by_grid_left",
        group: "midiEditor",
        scopedContext: "midiEditorSelect",
    },
    "midiEditor.seekByGridRight": {
        labelKey: "kb_midi_editor_seek_by_grid_right",
        group: "midiEditor",
        scopedContext: "midiEditorSelect",
    },
    "midiEditor.noteProperties": {
        labelKey: "kb_midi_editor_note_properties",
        group: "midiEditor",
        scopedContext: "midiEditorSelect",
    },
    "midiEditor.nudgeRight": {
        labelKey: "kb_midi_editor_nudge_right",
        group: "midiEditor",
        scopedContext: "midiEditorSelect",
    },
    "midiEditor.nudgeUp": {
        labelKey: "kb_midi_editor_nudge_up",
        group: "midiEditor",
        scopedContext: "midiEditorSelect",
    },
    "midiEditor.nudgeDown": {
        labelKey: "kb_midi_editor_nudge_down",
        group: "midiEditor",
        scopedContext: "midiEditorSelect",
    },
    "midiEditor.nudgeOctaveUp": {
        labelKey: "kb_midi_editor_nudge_octave_up",
        group: "midiEditor",
        scopedContext: "midiEditorSelect",
    },
    "midiEditor.nudgeOctaveDown": {
        labelKey: "kb_midi_editor_nudge_octave_down",
        group: "midiEditor",
        scopedContext: "midiEditorSelect",
    },
    "midiEditor.mute": {
        labelKey: "kb_midi_editor_toggle_mute",
        group: "midiEditor",
        scopedContext: "midiEditorSelect",
    },
    "midiEditor.velocityUp": {
        labelKey: "kb_midi_editor_velocity_up",
        group: "midiEditor",
        scopedContext: "midiEditorSelect",
    },
    "midiEditor.velocityDown": {
        labelKey: "kb_midi_editor_velocity_down",
        group: "midiEditor",
        scopedContext: "midiEditorSelect",
    },
    "midiEditor.zoomIn": {
        labelKey: "kb_midi_editor_zoom_in",
        group: "midiEditor",
        scopedContext: "midiEditorSelect",
    },
    "midiEditor.zoomOut": {
        labelKey: "kb_midi_editor_zoom_out",
        group: "midiEditor",
        scopedContext: "midiEditorSelect",
    },
    "midiEditor.zoomToFit": {
        labelKey: "kb_midi_editor_zoom_to_fit",
        group: "midiEditor",
        scopedContext: "midiEditorSelect",
    },
    "midiEditor.fitPitchRange": {
        labelKey: "kb_midi_editor_fit_pitch_range",
        group: "midiEditor",
        scopedContext: "midiEditorSelect",
    },
    "midiEditor.openHostEditor": {
        labelKey: "kb_midi_editor_open_host",
        group: "midiEditor",
        scopedContext: "midiEditorSelect",
    },

    // ── 修饰键 · MIDI 音符编辑 ─────────────────────────────────────
    "modifier.noteMultiSelect": {
        labelKey: "kb_modifier_note_multi_select",
        group: "modEdit",
        modifierOperationType: "click",
        // 与 Clip 的 clipMultiSelectToggle 同一个场景名：两者是**同一套选择语言**
        // 在两个表面上的实例，键位设置里的冲突提示只在该表面内部比较。
        conflictScenes: ["note.select"],
    },
    "modifier.noteRangeSelect": {
        labelKey: "kb_modifier_note_range_select",
        group: "modEdit",
        // 点击语义（从锚点扩展范围）；拖拽的“免吸附”是另一个 action。
        modifierOperationType: "click",
        conflictScenes: ["note.select"],
    },
    "modifier.noteCopyDrag": {
        labelKey: "kb_modifier_note_copy_drag",
        group: "modEdit",
        modifierOperationType: "drag",
        conflictScenes: ["note.move"],
    },
    "modifier.noteNoSnap": {
        labelKey: "kb_modifier_note_no_snap",
        group: "modEdit",
        modifierOperationType: "drag",
        conflictScenes: ["note.move", "note.edge"],
    },
    /*
     * 来源 A/B 旁通：**不是**手势修饰键，而是"按住观察"的显示修饰键。
     * `modifierOperationType` 用 `"hold"`：它不与任何点击 / 拖动场景争同一次手势，
     * 因此 `conflictScenes` 为空。
     */
    "modifier.sourceBypass": {
        labelKey: "kb_modifier_source_bypass",
        group: "modEdit",
        modifierOperationType: "hold",
        conflictScenes: [],
    },
    "modifier.noteValueOnly": {
        labelKey: "kb_modifier_note_value_only",
        group: "modEdit",
        modifierOperationType: "drag",
        conflictScenes: ["note.velocity"],
    },
    "modifier.transportSeek": {
        labelKey: "kb_modifier_transport_seek",
        group: "modEdit",
        // 按住 + 按键（Home/End）：与其余修饰键动作同属"状态"，不是可执行命令，
        // 因此不进移动端抽屉（那条门禁按 modifierOperationType 区分）。
        modifierOperationType: "click",
    },
    "modifier.noteErase": {
        labelKey: "kb_modifier_note_erase",
        group: "modEdit",
        modifierOperationType: "click",
        conflictScenes: ["note.select"],
    },
    "modifier.noteVelocityRamp": {
        labelKey: "kb_modifier_note_velocity_ramp",
        group: "modEdit",
        modifierOperationType: "drag",
        conflictScenes: ["note.velocity"],
    },
    "modifier.noteFineAdjust": {
        labelKey: "kb_modifier_note_fine_adjust",
        group: "modEdit",
        modifierOperationType: "drag",
        conflictScenes: ["note.velocity"],
    },

    // ── 修饰键 · 音频块选择与拖拽（时间轴） ────────────────────
    "modifier.clipMultiSelectToggle": {
        labelKey: "kb_modifier_clip_multi_select_toggle",
        group: "modClip",
        modifierOperationType: "click",
        conflictScenes: ["clip.select"],
    },
    "modifier.clipRangeSelect": {
        labelKey: "kb_modifier_clip_range_select",
        group: "modClip",
        modifierOperationType: "click",
        conflictScenes: ["clip.select"],
    },
    "modifier.clipPitchDrag": {
        labelKey: "kb_modifier_clip_pitch_drag",
        group: "modClip",
        modifierOperationType: "drag",
        conflictScenes: ["clip.move"],
    },
    "modifier.clipSlipEdit": {
        labelKey: "kb_modifier_slip_edit",
        group: "modClip",
        modifierOperationType: "drag",
        conflictScenes: ["clip.move"],
    },
    "modifier.clipStretch": {
        labelKey: "kb_modifier_stretch",
        group: "modClip",
        modifierOperationType: "drag",
        // 只作用于**时间轴轨道视图**的 clip 边缘 trim/stretch。参数编辑器的
        // 选区边缘拉伸已分离为 `modifier.paramStretch`（场景 roll.paramEdge）：
        // 两个表面各自独立改绑，互不牵连。
        conflictScenes: ["clip.edge"],
    },
    "modifier.clipNoSnap": {
        labelKey: "kb_modifier_no_snap",
        group: "modClip",
        modifierOperationType: "drag",
        conflictScenes: ["clip.move", "clip.edge", "tempo.ruler", "roll.paramDrag"],
    },
    "modifier.clipCopyDrag": {
        labelKey: "kb_modifier_copy_drag",
        group: "modClip",
        modifierOperationType: "drag",
        conflictScenes: ["clip.move"],
    },
    // ── 修饰键 · 淡化与交叉淡化（时间轴） ──────────────────────
    "modifier.clipCrossfadeGrip": {
        labelKey: "kb_modifier_crossfade_grip",
        group: "modFade",
        modifierOperationType: "drag",
        conflictScenes: ["clip.crossfade"],
    },
    "modifier.fadeCurvatureDrag": {
        labelKey: "kb_modifier_fade_curvature",
        group: "modFade",
        modifierOperationType: "drag",
        conflictScenes: ["clip.crossfade", "clip.fade"],
    },
    "modifier.fadeShapeCycleClick": {
        labelKey: "kb_modifier_fade_shape_cycle",
        group: "modFade",
        modifierOperationType: "click",
        conflictScenes: ["clip.fade"],
    },
    // ── 修饰键 · 参数编辑与颤音（钢琴卷帘） ────────────────────
    "modifier.paramMorph": {
        labelKey: "kb_modifier_param_morph",
        group: "modParam",
        modifierOperationType: "drag",
        conflictScenes: ["roll.morph"],
    },
    "modifier.paramMultiSelect": {
        labelKey: "kb_modifier_param_multi_select",
        group: "modParam",
        modifierOperationType: "drag",
        // 场景声明与运行时优先级一致：
        // - roll.select 本手势自身；
        // - roll.paramDrag 会被本手势抢占（按住修饰键拖动不再移动曲线），
        //   与 modifier.clipNoSnap 共用按键时互相干扰；
        // - roll.paramEdge 会抢在本手势之前（Alt 边缘拉伸优先），两者共用
        //   按键时多选会完全失效。
        // 与之不同目标的场景（时间轴 clip.select、滚轮场景）不列入，避免误报。
        conflictScenes: ["roll.select", "roll.paramDrag", "roll.paramEdge"],
    },
    "modifier.paramRangeSelect": {
        labelKey: "kb_modifier_param_range_select",
        group: "modParam",
        modifierOperationType: "click",
        // 块选择与参数选区框选是同一场景；与 clipNoSnap 的 drag 语义不冲突。
        conflictScenes: ["roll.select"],
    },
    "modifier.paramBlockSplitAtClick": {
        labelKey: "kb_modifier_param_block_split_at_click",
        group: "modParam",
        modifierOperationType: "click",
        // 与 Shift 范围选择、Ctrl 多选同处块选择场景；同一修饰键的
        // click 与 drag 绑定不互相冲突（Alt 同时用于新建就是靠这一点）。
        conflictScenes: ["roll.select"],
    },
    "modifier.paramBlockCreate": {
        labelKey: "kb_modifier_param_block_create",
        group: "modParam",
        modifierOperationType: "drag",
        // 创建只发生在空白处；与 Ctrl 多选的空白拖拽共享同一场景。
        conflictScenes: ["roll.select"],
    },
    "modifier.paramBlockCreateFlat": {
        labelKey: "kb_modifier_param_block_create_flat",
        group: "modParam",
        modifierOperationType: "drag",
        conflictScenes: ["roll.select"],
    },
    // 参数编辑器：拖动参数选区边缘 = 拉伸选区。与时间轴的 `modifier.clipStretch`
    // **分离**（此前共用同一个 action，改一处会同时改另一处）。默认同为 Alt，
    // 但两个表面可各自改绑（例如 VEGAS Pro 预设下两者都是 Ctrl，用户仍可只改其中一个）。
    "modifier.paramStretch": {
        labelKey: "kb_modifier_param_stretch",
        group: "modParam",
        modifierOperationType: "drag",
        // 只作用于参数编辑器选区边缘：与 roll.select / roll.paramDrag 的手势
        // 目标不同（边缘 vs 内部/新建）不列入；roll.paramEdge 上
        // `modifier.paramMultiSelect` 与之互斥（边缘拉伸优先，多选会失效），
        // 因此共用按键时必须提示冲突。
        conflictScenes: ["roll.paramEdge"],
    },
    "modifier.clipRangeToParamSelection": {
        labelKey: "kb_modifier_clip_range_to_param_selection",
        // 分组按**交互场景**划分（修饰键作用于音频块上的右键单击），效果落在参数
        // 编辑器选区上 —— 与「参数编辑器内的多选修饰键」是一对概念，二者在
        // 设置面板中各自处于自己表面的分组下。
        group: "modClip",
        modifierOperationType: "click",
        // 只在「音频块右键单击」这一场景生效：与 clip.select（Ctrl/Shift 点击多选）
        // 目标同名不同手势，故不列入；与时间轴 Alt 拖拽系（slip/拉伸/曲率）
        // 手势类型不同，也不构成冲突。
        conflictScenes: ["clip.rangeToParamSelect"],
    },
    "modifier.vibratoAmplitudeAdjust": {
        labelKey: "kb_modifier_vibrato_amplitude_adjust",
        group: "modParam",
        modifierOperationType: "wheel",
        conflictScenes: ["roll.vibratoWheel"],
    },
    "modifier.vibratoFrequencyAdjust": {
        labelKey: "kb_modifier_vibrato_frequency_adjust",
        group: "modParam",
        modifierOperationType: "wheel",
        conflictScenes: ["roll.vibratoWheel"],
    },
    // ── 修饰键 · 滚轮导航 ─────────────────────────────────────
    "modifier.notebookFontZoom": {
        labelKey: "kb_modifier_notebook_font_zoom",
        group: "modWheel",
        modifierOperationType: "wheel",
        conflictScenes: ["wheel.notebook"],
    },
    "modifier.horizontalZoom": {
        labelKey: "kb_modifier_horizontal_zoom",
        group: "modWheel",
        modifierOperationType: "wheel",
        conflictScenes: ["wheel.timeline", "wheel.pianoRoll", "wheel.pianoKeys"],
    },
    "modifier.pianoRollVerticalZoom": {
        labelKey: "kb_modifier_pr_vzoom",
        group: "modWheel",
        modifierOperationType: "wheel",
        conflictScenes: ["wheel.timeline", "wheel.pianoRoll"],
    },
    "modifier.scrollHorizontal": {
        labelKey: "kb_modifier_scroll_h",
        group: "modWheel",
        modifierOperationType: "wheel",
        conflictScenes: ["wheel.timeline", "wheel.pianoRoll", "wheel.pianoKeys"],
    },
    "modifier.scrollVertical": {
        labelKey: "kb_modifier_scroll_v",
        group: "modWheel",
        modifierOperationType: "wheel",
        conflictScenes: ["wheel.timeline", "wheel.pianoRoll"],
    },
    "modifier.scrollbarZoom": {
        labelKey: "kb_modifier_scrollbar_zoom",
        group: "modWheel",
        modifierOperationType: "wheel",
        conflictScenes: ["wheel.scrollbar"],
    },
    "modifier.pianoKeysVerticalScroll": {
        labelKey: "kb_modifier_piano_keys_scroll_v",
        group: "modWheel",
        modifierOperationType: "wheel",
        conflictScenes: ["wheel.pianoKeys"],
    },
    "modifier.pianoKeysVerticalZoom": {
        labelKey: "kb_modifier_piano_keys_zoom_v",
        group: "modWheel",
        modifierOperationType: "wheel",
        conflictScenes: ["wheel.pianoKeys"],
    },
    "modifier.pianoKeysHorizontalZoom": {
        labelKey: "kb_modifier_piano_keys_zoom_h",
        group: "modWheel",
        modifierOperationType: "wheel",
        conflictScenes: ["wheel.pianoKeys"],
    },
    // ── 修饰键 · 全局微调 ─────────────────────────────────────
    "modifier.paramFineAdjust": {
        labelKey: "kb_modifier_param_fine_adjust",
        group: "modFine",
        modifierOperationType: "hold",
        conflictScenes: ["global.fine", "clip.gain", "roll.vibratoWheel"],
    },

    // 命令带
    "commandPalette.open": {
        labelKey: "kb_command_palette_open",
        group: "commandPalette",
    },
    "commandPalette.next": {
        labelKey: "kb_command_palette_next",
        group: "commandPalette",
        scopedContext: "commandPalette",
    },
    "commandPalette.previous": {
        labelKey: "kb_command_palette_previous",
        group: "commandPalette",
        scopedContext: "commandPalette",
    },
    "commandPalette.pageNext": {
        labelKey: "kb_command_palette_page_next",
        group: "commandPalette",
        scopedContext: "commandPalette",
    },
    "commandPalette.pagePrevious": {
        labelKey: "kb_command_palette_page_previous",
        group: "commandPalette",
        scopedContext: "commandPalette",
    },
    "commandPalette.accept": {
        labelKey: "kb_command_palette_accept",
        group: "commandPalette",
        scopedContext: "commandPalette",
    },
    "commandPalette.close": {
        labelKey: "kb_command_palette_close",
        group: "commandPalette",
        scopedContext: "commandPalette",
    },

    // 快速搜索
    "quickSearch.open": {
        labelKey: "kb_quick_search_open",
        group: "quickSearch",
    },
    "quickSearch.navigate.up": {
        labelKey: "kb_quick_search_nav_up",
        group: "quickSearch",
        scopedContext: "quickSearch",
    },
    "quickSearch.navigate.down": {
        labelKey: "kb_quick_search_nav_down",
        group: "quickSearch",
        scopedContext: "quickSearch",
    },
    "quickSearch.preview": {
        labelKey: "kb_quick_search_preview",
        group: "quickSearch",
        scopedContext: "quickSearch",
    },
    "quickSearch.confirm": {
        labelKey: "kb_quick_search_confirm",
        group: "quickSearch",
        scopedContext: "quickSearch",
    },
    "quickSearch.confirmContinue": {
        labelKey: "kb_quick_search_continue",
        group: "quickSearch",
        scopedContext: "quickSearch",
    },
    "quickSearch.close": {
        labelKey: "kb_quick_search_close",
        group: "quickSearch",
        scopedContext: "quickSearch",
    },

    // ── 布局（停靠窗体系统）────────────────────────────────────────
    // 这四个动作作用在"当前焦点窗体"上，不依赖活动编辑表面（时间轴/参数编辑器），
    // 因此按全局作用域绑定：在哪儿按都生效。
    "layout.toggleFloat": {
        labelKey: "kb_layout_toggle_float",
        group: "layout",
    },
    "layout.focusNext": {
        labelKey: "kb_layout_next_panel",
        group: "layout",
    },
    "layout.focusPrev": {
        labelKey: "kb_layout_prev_panel",
        group: "layout",
    },
    "layout.maximize": {
        labelKey: "kb_layout_maximize",
        group: "layout",
    },
    "layout.newPanel": {
        labelKey: "kb_layout_new_panel",
        group: "layout",
    },
    "layout.dissolvePanel": {
        labelKey: "kb_layout_dissolve_panel",
        group: "layout",
    },
    "host.handKeyboardToHost": {
        labelKey: "kb_host_hand_keyboard",
        group: "host",
    },
};

/**
 * 所有 ActionId 列表（保持顺序一致，方便遍历）
 */
export const ALL_ACTION_IDS: ActionId[] = Object.keys(DEFAULT_KEYBINDINGS) as ActionId[];

/**
 * 分组标题 i18n key
 */
export const GROUP_LABEL_KEYS: Record<ActionMeta["group"], string> = {
    playback: "kb_group_playback",
    mode: "kb_group_mode",
    edit: "kb_group_edit",
    project: "kb_group_project",
    clip: "kb_group_clip",
    pianoRoll: "kb_group_pianoroll",
    midiEditor: "kb_group_midi_editor",
    paramEditor: "kb_group_param_editor",
    paramBlock: "kb_group_param_block",
    quickSearch: "kb_group_quick_search",
    commandPalette: "kb_group_command_palette",
    layout: "kb_group_layout",
    host: "kb_group_host",
    modClip: "kb_group_mod_clip",
    modEdit: "kb_group_mod_edit",
    modFade: "kb_group_mod_fade",
    modParam: "kb_group_mod_param",
    modWheel: "kb_group_mod_wheel",
    modFine: "kb_group_mod_fine",
};

/**
 * 分组的**短**标签 i18n key（导航栏与搜索结果路标专用）。
 *
 * 【为什么需要两套标签】`GROUP_LABEL_KEYS` 里那些是**完整描述句**
 * （英文 `Piano Roll · Param Edit Commands`、日文 `ピアノロール · パラメータ編集コマンド`），
 * 写的时候是给**内容区里的分组标题**用的 —— 那里有整栏宽度（实测 562px）。
 * 同一份文本放进窄导航栏（实测需要 205–214px，而栏内只有 155px）必然被截断：
 * 中文恰好够（142px），英日韩全部溢出。
 *
 * 【为什么是"可选"表而不是必填】只有真正冗长的组才需要短版；`编辑` / `布局` /
 * `钢琴卷帘` 这类本来就短的，短版会和长版重复 —— 而 `catalogIntegrity.test.ts`
 * 明确禁止同一命名族内出现相同文案。缺哪一组就自动回落长版（见
 * `resolveGroupNavLabel`），因此这张表**不需要覆盖全部 14 组**。
 */
export const GROUP_NAV_LABEL_KEYS: Partial<Record<ActionMeta["group"], string>> = {
    playback: "kb_group_playback_nav",
    project: "kb_group_project_nav",
    clip: "kb_group_clip_nav",
    paramEditor: "kb_group_param_editor_nav",
    paramBlock: "kb_group_param_block_nav",
    modClip: "kb_group_mod_clip_nav",
    modFade: "kb_group_mod_fade_nav",
    modParam: "kb_group_mod_param_nav",
    modWheel: "kb_group_mod_wheel_nav",
    modFine: "kb_group_mod_fine_nav",
};

/**
 * 设置面板中的分组展示顺序：
 * 先键盘快捷键（按全局 → 时间轴 → 钢琴卷帘 → MIDI 音符编辑器 → 快速搜索的
 * 场景排列），再修饰键（按音频块 → 音符 → 淡化 → 参数编辑 → 滚轮 → 全局微调
 * 的场景排列）。
 */
export const ACTION_GROUP_ORDER: ActionMeta["group"][] = [
    "playback",
    "mode",
    "edit",
    "project",
    "clip",
    "pianoRoll",
    "midiEditor",
    "paramEditor",
    "paramBlock",
    "quickSearch",
    "commandPalette",
    "layout",
    "host",
    "modClip",
    "modEdit",
    "modFade",
    "modParam",
    "modWheel",
    "modFine",
];
