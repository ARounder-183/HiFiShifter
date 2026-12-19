# Computer Use 与无障碍

当你必须操作 HiFiShifter 界面时（例如该操作没有对应的 MCP 工具，或需要确认可见的 UI 状态），请使用语义无障碍树，不要猜截图坐标。

## 操作前

1. 优先使用 MCP 工具：`hfs_editor_view` 用于选择轨道/片段/参数并聚焦时间范围；`hfs_transport` 用于播放、停止和定位。只有没有 MCP 等价操作时才使用 UI 自动化。
2. 读取无障碍树，按可访问名称或 automationId 找到控件，执行操作后再次读取状态。不要按像素位置点击：窗口可能被缩放、滚动或被其他窗口遮挡。
3. 每次读取只做一个操作。名称中带有轨道、时间范围和选择状态，因此同一行在状态变化后仍可核对。
4. 优先使用 UIA 模式：树项用 `SelectionItem.Select`，按钮用 `Invoke.Invoke`，开关用 `Toggle.Toggle`，输入用 value 模式。如果 computer-use provider 同时提供窗口消息输入和 OS 级/系统输入，优先使用窗口消息输入；桌面繁忙时系统输入可能阻塞。系统输入点击超时后不要重试。

## 语义界面

- 时间线：一个 `tree`，其 `treeitem` 节点是轨道、片段和 Take。每个名称都带轨道、时间范围和选择状态。大工程会窗口化返回，并用 `aria-setsize` / `aria-posinset` 表示位置。
- MIDI 音符：一个 `listbox`，每个音符一个 `option`（时间和音高）。
- 参数曲线：一个 `listbox`，每个参数一个 `option`，外加播放头处的精确值字段。列表不会展开每个 5 ms 帧；要精确数值请编辑该字段。
- 画布元素只负责视觉且带 `aria-hidden`。画布上方的语义层才是无障碍接口。
- 语义节点是屏幕阅读器投影，按设计可以是 1×1 边界。绝不要按报告的边界拖动 treeitem；请使用下面的精确编辑字段。

## 不用拖拽的精确编辑

隐藏的 **所选内容编辑**（`Selected item editing`）组用普通输入框镜像当前选择。按 automationId 定位字段；可见标签是本地化的。

| automationId | 用途 |
| --- | --- |
| `hs-a11y-playhead-sec` | 以秒设置播放头。按 Enter 或离开字段即应用。 |
| `hs-a11y-clip-start` | 将选中片段移动到精确的开始时间（秒）。 |
| `hs-a11y-clip-length` | 将选中片段裁剪到精确长度（秒）。 |
| `hs-a11y-track-name` | 重命名选中轨道。 |
| `hs-a11y-track-gain-db` | 设置选中轨道的增益（dB）。 |
| `hs-a11y-split-selection` | 在当前播放头处分割选中的片段。 |
| `hs-a11y-delete-selection` | 删除选中的片段。 |

典型片段编辑：在时间线树中选择片段，设置 `hs-a11y-playhead-sec`，必要时设置 `hs-a11y-clip-start` / `hs-a11y-clip-length`，然后调用 `hs-a11y-split-selection`。对选中的轨道，`hs-a11y-track-name` 和 `hs-a11y-track-gain-db` 可替代双击和拖拽手势。轨道的 Mute/Solo/Compose 按钮现在带有轨道名和明确的按下状态。

该组在有字段获得焦点前为 `sr-only`，但它的控件仍是真实的 UIA 按钮和输入框：按 automationId 调用（`Invoke.Invoke`、`Value.SetValue`），不要按报告的边界点击。

## 键盘模型

| 按键 | 时间线树 | MIDI 列表框 |
| --- | --- | --- |
| Tab | 进入树一次（roving tabindex） | 进入列表框一次 |
| 方向键 | 移动焦点，不改变选择 | 移动焦点，不改变选择 |
| Enter | 选择聚焦项 | 打开音符属性 |
| Space | 切换多选 | 切换音符选择 |
| Shift+Space | 扩展范围 | 扩展范围 |
| Home / End | 第一项 / 最后一项 | 第一个 / 最后一个音符 |
| F2 | 内联重命名（片段或轨道） | 音符属性 |
| Delete | 删除聚焦项 | 删除音符 |
| Ctrl/⌘+C, X, V | 与菜单相同的剪贴板 | 与菜单相同的剪贴板 |
| Shift+F10 / Menu 键 | 与右键相同的上下文菜单 | 与 MIDI 右键相同的上下文菜单 |

方向键只移动焦点，从不改变选择。选择状态与指针操作使用同一状态。

## 播报

保存、撤销、重做和 Agent 编辑通过同一个 live region 播报。播放头时间可按需读取，不会持续播报。错误使用 assertive 播报。

## 预期状态语义

- **Lock Param Lines** 和 **Snap** 是持久的视图/编辑偏好，不是文档编辑。它们有意不进入撤销栈；如果任务需要恢复原状态，请显式设回。Lock Param Lines 只控制曲线是否随片段移动，不阻止编辑数值。
- 撤销会恢复已编辑的文档状态，但不会清除 dirty 标记（标题中的 `*`）或 redo 栈。撤销到基线后请核对数据，不要把 `*` 当作未保存编辑的证据。
- 精确编辑参数：用 `hs-a11y-playhead-sec` 移动播放头，聚焦参数值字段（`hs-a11y-param-value`），输入数字并按 Enter。这对音高有效，无需解锁任何东西。撤销或重做后，字段会自动重新加载当前播放头处的值。一次提交的值是一个撤销步；焦点移动造成的重复 blur 会合并。

## 限制

- 只有 Windows 11 + WebView2 用 UI Automation 实测过。macOS（WKWebView）和 Linux（WebKitGTK）尚未验证；不要声称它们可用。
- 在 DAW 插件中，Tab 仍可能离开编辑器进入宿主 FX 窗口，因为焦点属于宿主；语义层无法捕获它。
- 优先用 `hfs_editor_view` / `hfs_transport`，不要像素点击；截图永远不是状态证据。

## 建议循环

读取树 → 用 `SelectionItem.Select` 或键盘选择目标 → 使用精确编辑字段或聚焦项的键盘操作 → 再次读取状态 → 核对可见结果。如果预期节点缺失，报告你看到的内容，不要猜测。
