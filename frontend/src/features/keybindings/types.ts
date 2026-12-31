import type { MessageKey } from "../../i18n/messages";

/**
 * 快捷键管理系统 — 类型定义
 */

/** 所有可绑定操作的 ID */
export type ActionId =
    // 播放控制
    | "playback.toggle" // 播放/暂停
    | "playback.stop" // 停止播放
    | "playback.metronome" // 节拍器开关
    | "recording.toggle" // 开始/停止录音
    | "playback.focusCursor" // 聚焦播放光标
    | "playback.seekLeft" // 播放光标左移
    | "playback.seekRight" // 播放光标右移
    | "view.toggleAutoScroll" // 自动滚屏开关（全局）
    | "timeline.zoomIn" // 焦点时间轴横向放大
    | "timeline.zoomOut" // 焦点时间轴横向缩小
    // 编辑
    | "edit.undo" // 撤销
    | "edit.redo" // 重做
    | "edit.selectAll" // 全选
    | "edit.deselect" // 取消选择
    | "edit.initialize" // 初始化
    | "edit.transposeCents" // 按指定音分移调
    | "edit.transposeDegrees" // 按指定度数移调
    | "edit.setPitch" // 音高设置
    | "edit.average" // 平均化
    | "edit.smooth" // 平滑化
    | "edit.addVibrato" // 添加颤音
    | "edit.quantize" // 量化
    | "edit.meanQuantize" // 均值量化
    | "edit.pasteVocalShifter" // 粘贴 VocalShifter 剪贴板
    | "edit.pasteTracks" // 作为新轨道组粘贴
    | "edit.addClipsToParamSelection" // 把选中音频块的范围加入参数编辑器选区
    | "edit.removeClipsFromParamSelection" // 从参数编辑器选区中移除选中音频块的范围
    // 工程
    | "project.new" // 新建工程
    | "project.open" // 打开工程
    | "project.save" // 保存
    | "project.saveAs" // 另存为（重新选择路径与格式）
    | "project.saveAsHshp" // 另存为 HiFiShifter 工程（默认无绑定）
    | "project.saveAsJson" // 另存为 JSON 工程（默认无绑定）
    | "project.saveAsZip" // 另存为归档压缩包（默认无绑定）
    | "project.export" // 导出音频
    | "project.importMedia" // 导入媒体文件
    | "project.importMidi" // 导入 MIDI
    | "project.importHifishifter" // 导入 HiFiShifter 工程
    | "project.importReaper" // 导入 Reaper 工程
    | "project.importVocalShifter" // 导入 VocalShifter 工程
    // 轨道
    | "track.add" // 新建轨道
    | "track.clone" // 克隆选中轨道
    | "track.delete" // 删除选中轨道
    | "track.selectUp" // 选择上一条轨道
    | "track.selectDown" // 选择下一条轨道
    | "track.toggleMute" // 静音/取消静音选中轨道
    | "track.toggleSolo" // 独奏/取消独奏选中轨道
    // Clip 操作
    | "clip.delete" // 删除选中 clip
    | "clip.copy" // 复制 clip
    | "clip.cut" // 剪切 clip
    | "clip.paste" // 粘贴 clip
    | "clip.split" // 分割 clip
    | "clip.normalize" // 规格化选中 clip
    | "clip.group" // 编组选中 clip
    | "clip.ungroup" // 解组选中 clip
    | "clip.cycleTake" // 循环切换选中 clip 的活跃 take
    | "clip.cycleTakePrev" // 反向循环切换选中 clip 的活跃 take
    // PianoRoll 操作
    | "pianoRoll.copy" // PianoRoll 内复制参数帧
    | "pianoRoll.cut" // PianoRoll 内剪切参数帧
    | "pianoRoll.paste" // PianoRoll 内粘贴参数帧
    | "pianoRoll.shiftParamUp" // 选中 clip 参数线整体上移
    | "pianoRoll.shiftParamDown" // 选中 clip 参数线整体下移
    | "pianoRoll.shiftParamUpLarge" // 选中 clip 参数线大幅上移（Shift+=）
    | "pianoRoll.shiftParamDownLarge" // 选中 clip 参数线大幅下移（Shift+-）
    | "pianoRoll.shiftParamUpSmall" // 选中 clip 参数线微调上移（Ctrl+=）
    | "pianoRoll.shiftParamDownSmall" // 选中 clip 参数线微调下移（Ctrl+-）
    | "pianoRoll.shiftParamUpSelection" // 参数编辑器选择范围内参数线上移
    | "pianoRoll.shiftParamDownSelection" // 参数编辑器选择范围内参数线下移
    | "pianoRoll.shiftParamUpSelectionLarge" // 选择范围内参数线大幅上移（Shift+]）
    | "pianoRoll.shiftParamDownSelectionLarge" // 选择范围内参数线大幅下移（Shift+[）
    | "pianoRoll.shiftParamUpSelectionSmall" // 选择范围内参数线微调上移（Ctrl+]）
    | "pianoRoll.shiftParamDownSelectionSmall" // 选择范围内参数线微调下移（Ctrl+[）
    | "pianoRoll.vibratoDragAmplitudeIncrease" // 颤音拖拽时增大振幅（直线工具同样可用）
    | "pianoRoll.vibratoDragAmplitudeDecrease" // 颤音拖拽时减小振幅（直线工具同样可用）
    | "pianoRoll.vibratoDragFrequencyIncrease" // 颤音拖拽时增大频率（直线工具同样可用）
    | "pianoRoll.vibratoDragFrequencyDecrease" // 颤音拖拽时减小频率（直线工具同样可用）
    | "pianoRoll.vibratoPresetPrev" // 拖拽颤音时切换到上一个预设
    | "pianoRoll.vibratoPresetNext" // 拖拽颤音时切换到下一个预设
    | "pianoRoll.cycleDragDirection" // 循环切换当前工具的拖动方向（拖拽中同样生效）
    // 参数块操作
    | "paramBlock.split" // 分割参数块
    | "paramBlock.delete" // 删除参数块
    | "paramBlock.group" // 编组参数块
    | "paramBlock.ungroup" // 取消编组参数块
    | "paramBlock.selectAll" // 全选参数块
    | "paramBlock.deselect" // 取消选择参数块
    | "paramBlock.restoreGame" // 还原参数块
    | "paramBlock.restoreDeleted" // 恢复删除的参数块
    | "paramBlock.normalizePitch" // 参数块音高归一化
    // MIDI 音符编辑器（面板级：焦点在 MIDI 编辑器时才响应）
    | "midiEditor.copy" // 复制选中音符
    | "midiEditor.cut" // 剪切选中音符
    | "midiEditor.paste" // 在播放头处粘贴音符
    | "midiEditor.duplicate" // 重复选中音符
    | "midiEditor.delete" // 删除选中音符
    | "midiEditor.selectAll" // 全选音符
    | "midiEditor.deselect" // 取消选择音符
    | "midiEditor.selectPreviousNote" // 选中上一枚音符
    | "midiEditor.selectNextNote" // 选中下一枚音符
    | "midiEditor.quantize" // 量化对话框
    | "midiEditor.transpose" // 移调对话框
    | "midiEditor.legato" // 连奏对话框
    | "midiEditor.split" // 在播放头处分割
    | "midiEditor.join" // 合并同音高音符
    | "midiEditor.nudgeLeft" // 左移一个网格
    | "midiEditor.nudgeRight" // 右移一个网格
    | "midiEditor.nudgeUp" // 升半音
    | "midiEditor.nudgeDown" // 降半音
    | "midiEditor.nudgeOctaveUp" // 升八度
    | "midiEditor.nudgeOctaveDown" // 降八度
    | "midiEditor.mute" // 静音选中音符
    | "midiEditor.velocityUp" // 力度 +10
    | "midiEditor.velocityDown" // 力度 −10
    | "midiEditor.zoomIn" // 横向放大
    | "midiEditor.zoomOut" // 横向缩小
    | "midiEditor.zoomToFit" // 缩放至片段
    | "midiEditor.fitPitchRange" // 适配音域（只调纵向标尺）
    | "midiEditor.openHostEditor" // 在宿主 MIDI 编辑器中打开
    | "midiEditor.seekByGridLeft" // 播放头按网格左移（导航，不吸附）
    | "midiEditor.seekByGridRight" // 播放头按网格右移（导航，不吸附）
    | "midiEditor.noteProperties" // 音符属性（打开检查器的「音符」页）
    // 选择
    | "selection.cycleMarqueeMode" // 框选：普通 / 水平 / 竖直循环
    // 模式切换
    | "mode.toggle" // 模式切换（正向）
    | "mode.selectTool" // 切换到选择工具
    | "mode.toggleBlockSelection" // 在当前参数的选择族内切换参数线 / 参数块
    | "mode.drawTool" // 切换到绘制工具
    | "mode.lineTool" // 切换到直线工具
    | "mode.vibratoTool" // 切换到颤音工具
    // 修饰键行为
    | "modifier.clipMultiSelectToggle" // 按住并点击音频块：切换多选（macOS 为 ⌘）
    | "modifier.clipRangeSelect" // 按住并点击音频块：从锚点范围选择
    | "modifier.clipSlipEdit" // 拖动 clip 时进入 slip edit
    | "modifier.clipStretch" // clip 边缘拖动时从 trim 变为 stretch（时间轴轨道视图）
    | "modifier.paramStretch" // 参数选区边缘拖动时拉伸选区（参数编辑器；与 clip 边缘分离）
    | "modifier.clipNoSnap" // clip 移动/trim/stretch 时切换吸附
    | "modifier.clipCopyDrag" // 拖动 clip 时进入复制模式
    | "modifier.clipPitchDrag" // 按住并垂直拖拽 clip 波形：调整 Clip 范围内音高
    | "modifier.clipCrossfadeGrip" // 交叉点手柄拖拽时切换“反向缩放”模式
    | "modifier.fadeCurvatureDrag" // 按住并拖动淡入淡出包络线/交叉点时调整曲率
    | "modifier.fadeShapeCycleClick" // 按住左键点击包络线循环切换曲线类型
    | "modifier.horizontalZoom" // 按住+滚轮水平缩放
    | "modifier.pianoRollVerticalZoom" // PianoRoll Ctrl+滚轮垂直缩放
    | "modifier.scrollHorizontal" // 按住+滚轮水平滚动
    | "modifier.scrollVertical" // 按住+滚轮竖直滚动
    | "modifier.scrollbarZoom" // 悬停滚动条+滚轮 = 该轴缩放（按住）
    | "modifier.pianoKeysVerticalScroll" // 钢琴键垂直滚动（按住+滚轮）
    | "modifier.pianoKeysVerticalZoom" // 钢琴键垂直缩放（按住+滚轮）
    | "modifier.pianoKeysHorizontalZoom" // 钢琴键横向缩放（按住+滚轮；MIDI 琴键列的前向入口）
    | "modifier.paramMorph" // 参数编辑器形变模式（按住）
    | "modifier.paramMultiSelect" // 参数编辑器多选区（按住拖动追加一段；按住点击已有段取消该段）
    | "modifier.paramRangeSelect" // 参数块范围选择（按住并点击，从锚点扩展）
    | "modifier.paramBlockSplitAtClick" // 参数块选择模式：按住并左键点击参数块 = 在点击位置分割
    | "modifier.paramBlockCreate" // 参数块选择模式：按住并在空白处拖拽 = 新建参数块
    | "modifier.paramBlockCreateFlat" // 参数块选择模式：按住 Ctrl+Alt 在空白处拖拽 = 新建并拉平当前参数线
    | "modifier.clipRangeToParamSelection" // 按住并右键单击音频块：把该块范围追加/移出参数编辑器选区
    | "modifier.paramFineAdjust" // 精细调整（按住）
    | "modifier.vibratoAmplitudeAdjust" // 颤音绘制时滚轮调振幅
    | "modifier.vibratoFrequencyAdjust" // 颤音绘制时滚轮调频率
    | "modifier.notebookFontZoom" // 记事本编辑区字号缩放（按住 + 面板内滚轮）
    | "modifier.noteMultiSelect" // MIDI 音符：按住点击 = 切换多选
    | "modifier.noteRangeSelect" // MIDI 音符：按住框选 = 追加到选区
    | "modifier.noteCopyDrag" // MIDI 音符：按住拖动 = 复制拖动
    | "modifier.noteNoSnap" // MIDI 音符：按住拖动 = 不吸附网格
    | "modifier.noteFineAdjust" // MIDI 力度 lane：按住拖动 = 精细调整
    | "modifier.noteValueOnly" // MIDI 控制器点：按住拖动 = 只改值，锁住时间
    | "modifier.sourceBypass" // MIDI 音高来源：按住 = 临时按"没有来源"观察（不改状态）
    | "modifier.transportSeek" // 滚动容器里按住 + Home/End = 移动播放头（否则滚到首尾）
    | "modifier.noteErase" // MIDI 音符 / 控制器点：按住点击 = 擦除
    | "modifier.noteVelocityRamp" // MIDI 力度 lane：按住拖动 = 画斜坡
    // 命令带（应用级；键盘动作只在命令带自己的局部键盘模型中使用）
    | "commandPalette.open" // 打开 / 关闭命令带
    | "commandPalette.next" // 命令带：下一项
    | "commandPalette.previous" // 命令带：上一项
    | "commandPalette.pageNext" // 命令带：下一页
    | "commandPalette.pagePrevious" // 命令带：上一页
    | "commandPalette.accept" // 命令带：执行当前命令
    | "commandPalette.close" // 命令带：关闭
    // 快速搜索
    | "quickSearch.open" // 打开快速搜索弹窗
    | "quickSearch.navigate.up" // 快速搜索：向上切换候选项
    | "quickSearch.navigate.down" // 快速搜索：向下切换候选项
    // 布局（停靠窗体系统）
    | "layout.toggleFloat" // 浮动 / 停靠当前窗体
    | "layout.focusNext" // 聚焦下一个窗体
    | "layout.focusPrev" // 聚焦上一个窗体
    | "layout.maximize" // 最大化 / 还原当前窗体
    | "layout.newPanel" // 新建一个空面板
    | "layout.dissolvePanel" // 解散包含当前窗体的面板
    // 宿主（插件形态）
    | "host.handKeyboardToHost" // 把键盘焦点交还宿主
    | "quickSearch.preview" // 快速搜索：预览/试听
    | "quickSearch.confirm" // 快速搜索：确认放置
    | "quickSearch.confirmContinue"
    | "quickSearch.close"; // 快速搜索：关闭弹窗

/** 单个快捷键绑定 */
export interface Keybinding {
    /** 主键名称（小写），如 "space", "s", "delete", "backspace" */
    key: string;
    /** 是否需要 Ctrl (Windows) / Cmd (Mac) */
    ctrl?: boolean;
    /** 是否需要 Shift */
    shift?: boolean;
    /** 是否需要 Alt */
    alt?: boolean;
    /** 仅作为修饰键使用（无主键），用于 modifier 类绑定 */
    modifierOnly?: boolean;
}

/**
 * 修饰键冲突检测场景 ID。
 *
 * 场景 = 实际会同时消费这些修饰键的一次交互（拖拽目标 / 滚轮区域 / 点击目标）。
 * 两个修饰键绑定只有当「修饰键组合相同 + 手势类型相同 + 场景有交集」时才会
 * 互相干扰；同一修饰键出现在不同场景（如 Alt 同时用于音频块主体 Slip 与
 * 淡化包络曲率）不构成冲突，与 DAW（REAPER 等）惯例一致。
 */
export type ModifierConflictScene =
    // 时间轴：音频块主体拖拽（移动 / Slip / 复制拖动）
    | "clip.move"
    // 时间轴：音频块点击选择（多选切换 / 范围选择）
    | "clip.select"
    // 时间轴：音频块右键手势（按住修饰键）→ 参数编辑器选区（替换 / 追加 / 取消该块范围）
    | "clip.rangeToParamSelect"
    // 时间轴：音频块边缘 trim/stretch
    | "clip.edge"
    // 时间轴：音频块增益旋钮拖拽（微调）
    | "clip.gain"
    // 时间轴：交叉淡化手柄拖拽
    | "clip.crossfade"
    // 时间轴：淡入淡出包络拖拽 / 点击
    | "clip.fade"
    // 时间轴：速度标尺拖拽
    | "tempo.ruler"
    // 钢琴卷帘：参数线拖拽（绘制/整体移动）
    | "roll.paramDrag"
    // 钢琴卷帘：参数选区构建（框选 / 追加段 / 取消段）
    | "roll.select"
    // 钢琴卷帘：参数形变锚点拖拽
    | "roll.morph"
    // 钢琴卷帘：参数选区边缘拉伸
    | "roll.paramEdge"
    // 钢琴卷帘：颤音拖拽期间的滚轮（直线工具同样可用）
    | "roll.vibratoWheel"
    // 时间轴画布滚轮
    | "wheel.timeline"
    // 钢琴卷帘画布滚轮
    | "wheel.pianoRoll"
    // 琴键区滚轮
    | "wheel.pianoKeys"
    // 悬停在原生滚动条上的滚轮（时间轴 / 参数编辑器等所有自定义滚轮面）
    | "wheel.scrollbar"
    // 记事本面板滚轮（Ctrl/⌘ + 滚轮 = 编辑区字号缩放）
    | "wheel.notebook"
    // 全局微调：滑杆 / 数值输入框 / 轨道头等部件
    | "global.fine"
    // MIDI 音符编辑器：音符点击选择（多选切换 / 范围追加）
    | "note.select"
    // MIDI 音符编辑器：音符主体拖拽（移动 / 复制拖动 / 不吸附）
    | "note.move"
    // MIDI 音符编辑器：音符边缘拖拽（拉伸 / 不吸附）
    | "note.edge"
    // MIDI 音符编辑器：力度 lane 拖拽（精细调整）
    | "note.velocity"
    // MIDI 音符编辑器画布滚轮（横向 / 纵向缩放）
    | "wheel.midiEditor";

/** 操作元信息（用于 UI 显示） */
export interface ActionMeta {
    /**
     * 国际化文本的 key（用于操作名称显示）。
     *
     * 类型是 `MessageKey` 而不是 `string`：键名写错/被改名时必须在编译期报错。
     * 与 `PanelDefinition.titleKey` 同一条约定 —— 见那里的长注释。
     */
    labelKey: MessageKey;
    /**
     * 分组（用于设置面板分组展示）。
     * 键盘快捷键按「全局 / 时间轴 / 钢琴卷帘」等使用场景划分；
     * 修饰键（mod* 组）按其作用的交互场景划分。
     */
    group:
        | "playback"
        | "mode"
        | "edit"
        | "project"
        | "clip"
        | "pianoRoll"
        | "midiEditor"
        | "paramEditor"
        | "paramBlock"
        | "quickSearch"
        | "commandPalette"
        | "layout"
        | "host"
        | "modClip"
        | "modEdit"
        | "modFade"
        | "modParam"
        | "modWheel"
        | "modFine";
    /**
     * 修饰键手势类型（存在即表示这是一个修饰键绑定）。
     * 同一交互目标上「点击」与「拖拽」是可区分的手势，
     * 因此类型不同的修饰键绑定不构成冲突。
     */
    modifierOperationType?: "drag" | "click" | "wheel" | "hold";
    /**
     * 修饰键生效场景（见 ModifierConflictScene）。
     * 仅用于冲突检测：与其它修饰键绑定的场景有交集时才可能冲突。
     */
    conflictScenes?: readonly ModifierConflictScene[];
    /**
     * 作用域上下文（仅用于键盘快捷键的冲突检测与事件路由）。
     * 具有不同 scopedContext 的绑定不会视为冲突，
     * 因为它们在不同的 UI 上下文中激活（如 quickSearch 弹窗中）。
     *
     * 支持的值：
     * - `"paramEditorSelect"` — 参数编辑器（钢琴卷帘）内、选择工具下的操作
     *   （移调/设置音高/平均/平滑/量化等）。焦点不在参数编辑器时该组操作
     *   不响应（硬排除）。
     * - `"timelineFocus"`     — 当前焦点窗口为时间轴时优先（时间轴缩放等）。
     * - `"trackHeaderFocus"`  — 当前焦点位于轨道头时优先（轨道面板操作）。
     *   与全局操作（如 clip.*）共用按键时按焦点自动路由：
     *   焦点在轨道头 → 轨道操作；焦点在时间轴 → 音频块操作。
     * - `"quickSearch"`       — 快速搜索弹窗内的导航/确认键。
     * - `"pianoRollVibratoDrag"` — 颤音拖拽期间的振幅/频率调节键（直线工具同样可用）。
     */
    scopedContext?: string;
}

/**
 * 一个操作可以拥有的绑定数量上限。
 *
 * 有界即可枚举、UI 不失控。DAW 惯例是 1~2 个（主键 + 备用键），4 已足够宽松。
 */
export const MAX_BINDINGS_PER_ACTION = 4;

/**
 * 完整的快捷键映射：actionId → 绑定**列表**。
 *
 * 【为什么是数组而不是「主绑定 + 附加绑定」】后者会让同一个动作有两套读取
 * 路径（`kb` 与 `[kb, ...extra]`），每处调用都要记得合并 —— bug 的温床，
 * 且"哪一个是默认"变得模糊。统一成数组后只有一套形状：**下标 0 即主绑定**
 * （菜单显示、长按重复的判定基准），其余是等价替补。顺序即语义。
 *
 * 数组内容的不变式（由 `normalizeBindings` 强制）：
 * - 非空；
 * - 无重复绑定；
 * - `__none__` 至多一个，且仅当它是唯一元素时存在（"无绑定"的表达）。
 */
export type KeybindingMap = Record<ActionId, readonly Keybinding[]>;

/** 用户覆盖项（只存储与默认不同的部分） */
export type KeybindingOverrides = Partial<Record<ActionId, readonly Keybinding[]>>;
