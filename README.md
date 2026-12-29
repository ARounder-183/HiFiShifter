# HiFiShifter

[简体中文](README.md) | [繁體中文](docs/i18n/README_zh-TW.md) | [English](docs/i18n/README_en.md) | [日本語](docs/i18n/README_ja.md) | [한국어](docs/i18n/README_ko.md)

HiFiShifter 是一个图形化人声编辑与合成工具。它支持多轨道音频切片处理，并以轨道组为单位，使用多种声码器完成人声修音、人力调参功能，实现人力VOCALOID制作的拼调一体化。

**当前项目仍在开发迭代中，未对全链路进行测试，可能存在诸多 BUG 或不稳定问题。**

![预览图](docs/preview.png)

HiFiShifter 提供四种使用形态，共用同一套 Rust 离线内核与前端界面：

- **独立 App**：多轨时间轴、参数编辑器、内置文件浏览器、录音与 MIDI 编辑，可离线完成拼贴与调音。
- **VST3 / ARA2 插件**：在 REAPER 等 DAW 中以 ARA2 读取宿主音频，编辑结果直接同步回宿主工程，也可导入 / 导出 REAPER Take 音高包络。
- **CLAP 插件**：同一套编辑器的插入效果器形态；宿主不提供 ARA 时可用工具栏的「捕获」按钮录制宿主播放内容。
- **无头命令行 `hifs`**：对工程文件做脚本化编辑、批处理与渲染，也可作为本机 MCP 服务运行。

## 安装

从 [Releases](https://github.com/ARounder-183/HiFiShifter/releases) 页面下载对应操作系统与架构的安装包。

- **Windows**：NSIS 安装包（`installer`）或便携版压缩包（`portable`），提供 x86_64 与 arm64 架构。安装包可一次装上独立 App、VST3/CLAP 插件与全机共享模型库。
- **macOS**：一个 `macos-universal` 三合一 `.pkg`（Intel 与 Apple Silicon 通用）装上 `/Applications/HiFiShifter.app`、VST3/CLAP 插件与共享模型库；安装向导里可以只勾选需要的插件格式，App 与模型库必装。装完后 `/Applications/Uninstall HiFiShifter.app` 可一键移除 App、插件、模型库与缓存（同版本的 `-uninstaller.zip` 也会一起发布），不碰工程、音频文件与你的设置。安装包未签名，首次安装需要手动放行；若提示「文件已损坏」，请按[使用手册](docs/i18n/USERMANUAL.md#一安装)中的步骤处理。
- **Linux**：按发行版提供原生安装包（x86*64 / arm64）。Debian/Ubuntu 用 `.deb`：`sudo apt install ./hifishifter*.deb`，或在文件管理器里双击用软件中心打开；Fedora/RHEL 用 `.rpm`：`sudo dnf install ./hifishifter*.rpm`。下载目录里是五个包 —— `hifishifter`（本体与桌面项）、`hifishifter-models`（共享模型库）、`hifishifter-vst3`、`hifishifter-clap`、`hifs`（可选的 Headless CLI，命令名 `hifs`）；一次装齐即可，插件装进 `/usr/lib/vst3`与`/usr/lib/clap`，装完在 DAW 里重新扫描插件。卸载用 `sudo apt remove hifishifter hifishifter-vst3 hifishifter-clap`（模型库随后由 `apt autoremove`清掉）或对应的`dnf remove`；设置、工程与你自备的模型（`~/.local/share/HiFiShifter/models-user`）不会被删除。发行版没有对应的包时，用便携包 `HiFiShifter*...\_linux-<架构>-portable.tar.xz`：解压后 `./install-user.sh` 全部装进当前用户（`~/.local`、`~/.vst3`、`~/.clap`，`--yes` 无人值守），`~/.local/bin/hifishifter-uninstall`卸载；包里的 AppImage 也可以直接运行。原生包会声明依赖；AppImage 与便携包需要宿主自备`webkit2gtk-4.1`（Arch/CachyOS、Ubuntu 24.04+、Fedora 39+、Debian 13+ 等均已提供；Ubuntu 22.04 只有 `webkit2gtk-4.0`，不受支持）。

**VST3 / ARA2 与 CLAP 插件**：三个平台的安装包都包含 VST3 与 CLAP 插件。在 REAPER 中请以 VST3 作为 ARA2 嵌入界面使用（目前主要针对 REAPER 验证）；CLAP 插件是同一套编辑器的插入效果器形态，在 REAPER 中通过捕获模式工作。安装方式、运行依赖与已知限制见[使用手册](docs/i18n/USERMANUAL.md#九为-daw-宿主提供的-vst3clap-插件)的插件章节。

GPU 加速：Windows 使用 DirectML（DirectX 12），macOS（Apple Silicon）使用 CoreML + WebGPU，Linux x86_64 使用 WebGPU（Dawn/Vulkan），其余平台回退 CPU。可在应用内 `选项 → 推理设备` 中切换设备并运行基准测试。

## 基本原理

HiFiShifter 使用类似 UTAU 的离线渲染方式，对时间线中的每个音频切片进行处理、渲染、缓存，最后再输入到播放系统中，因此其对短切片有着更快的处理效率。

HiFiShifter 提供了一个统一的渲染接口，以便未来增添更多的算法支持。

## 推荐工作流

我们推荐的工作流是：

1. 通过其他 DAW 或切片软件准备好人力所需的短切片音源
2. 在 HiFiShifter 中完成音频的拼贴和调音

如果你已经在 REAPER 里工作，也可以直接用 [VST3 / ARA2 插件](docs/i18n/USERMANUAL.md#九为-daw-宿主提供的-vst3clap-插件)在 REAPER 工程内完成拼贴与调音，不必再把音频导入独立 App。

当然，HiFiShifter 也支持以下操作方便从其他软件的工程迁移：

1. 直接打开 VocalShifter 工程。
2. 直接打开 Reaper 工程。
3. 解析 VocalShifter 剪贴板内容，支持将 VocalShifter 中的参数粘贴到 HiFiShifter 参数区中。
4. 解析 Reaper 剪贴板内容，支持直接将 Reaper 的 Items 粘贴到 HiFiShifter 中。

## 功能介绍

### 布局介绍

HiFiShifter 可以大致分为两个功能区，分别是上部的轨道面板和下部的参数面板。轨道面板主要负责对音频切片的处理，参数面板则负责对音频进行调参处理。各面板可停靠、浮动与重排（`视图 → 窗口 / 布局`）。

### 轨道面板

HiFiShifter 提供了一个基本完备的轨道面板与音频切片功能。该功能与大多数现代 DAW 类似。

#### 音频导入

HiFiShifter 支持三种方式导入音频：

1. 直接从系统文件管理器中拖拽音频到轨道上
2. 点击工具栏的文件夹图标，打开内置文件管理器并拖拽音频到轨道上
3. 按下 `Ctrl + F` 打开快捷搜索，选择音频导入到轨道上（快捷搜索的文件路径与内置文件管理器的当前路径一致）

#### 音频编辑

- **吸附网格**：剪辑移动 / 裁剪默认吸附网格；按住 `Shift` 可临时关闭吸附。
- **裁剪 / 伸缩范围**：拖动剪辑左右边界进行裁剪或延长。
- **伸缩（Time Stretch）**：按住 `Alt` + 鼠标左键拖动剪辑左右边界，可伸缩音频。
- **内部偏移（Slip-Edit）**：按住 `Alt` + 鼠标左键拖动剪辑主体，可左右滑移剪辑的内部内容。
- **淡入淡出**：拖动剪辑左上角 / 右上角调整淡入 / 淡出时长，也支持交叉淡化与淡化曲率编辑。
- **增益（dB）**：拖动剪辑左上角的旋钮（上下拖动）调整增益，剪辑右上角会显示当前 dB。
- **剪辑静音（M）**：剪辑左上角 `M` 按钮可对该剪辑静音，静音后剪辑整体变灰。
- **框选多选**：在时间线空白处按住鼠标右键拖拽可框选多个剪辑。
- **复制拖动**：按住 `Ctrl` 后拖拽剪辑，会在目标位置创建副本并保持原剪辑不动（复制完成在松手时生效）。
- **胶合**：右键剪辑打开菜单，选择「胶合」（要求同一轨道且至少 2 个剪辑）。
- **切分**：选中剪辑后按 `S` 可在播放头位置切分。
- **复制粘贴**：选中剪辑后按 `Ctrl + C` 将选中剪辑复制到应用内剪贴板。`Ctrl + V` 会把「所选剪辑中最靠左的起点」对齐到播放头位置，其余剪辑保持相对间距。
- **其他**：Take 管理、编组、静音检测、波纹编辑、速度映射（BPM / 拍号 / 音阶）、节拍器与录音。

需要特别注意的，轨道支持嵌套，可以将轨道拖动到另一个轨道下成为该轨道的子轨道，形成一个轨道组。在接下来的调参过程中，轨道组将十分有用。

### 参数面板

HiFiShifter 的参数面板提供了类似 VocalShifter 的操作支持以方便用户调整参数。

需要注意的是，HiFiShifter 的轨道上有一个特殊的 `C` 按钮，只有按下这个按钮，该轨道上的音频才能被后续调参处理。

在调参中，HiFiShifter 以轨道组为单位，通过根轨道开启 `C` 来决定，一个轨道组共用一个算法和一套参数线。参数线会按位置作用到每一个音频切片上。

HiFiShifter 中的每个算法都有不同的参数可供调整，其中通用参数为音高。

在首次打开时，HiFiShifter 需要一些时间对切片的音高进行分析。分析完成后，面板中的实线表示该轨道组的整体当前音高，虚线表示整体原始音高，彩线表示每个切片自己的原始音高。

其他面板与音高面板类似，只是不会显示切片自己的原始音高。

面板旁边的小眼睛可以开启该面板在未选中下的可见性。

参数编辑器支持绘制 / 直线 / 颤音工具、多选区编辑与颤音预设管理，子轨道可叠加 `音分差` / `度数差` / `共振峰差` 制作和声。MIDI 可导入为音高参考块 / MIDI 片段 / 音高参数 / 速度映射，MIDI 片段可在内置的 MIDI 音符编辑器里直接编辑，也可把音高线导出为 MIDI。

### 算法

目前 HiFiShifter 支持三种算法进行处理。

#### World 算法

老牌声码器。支持 `音高`、`音量`、`动态`、`声像` 参数的编辑。

#### PC-NSF-HiFiGAN

OpenVPI 开源的为歌声特化的 HiFi-GAN 声码器（界面算法列表中显示为 `nsf-hifigan`），也是默认算法。支持 `音高`、`共振峰偏移`、`气声音量`、`张力`、`怒音`、`音量`、`动态`、`声像` 参数的编辑。

需要注意的是，`气声音量`、`张力` 与 `怒音` 的编辑需要额外开启 `气声分离` 开关，将会使用 hnsep 模型对音频切片进行谐波 / 噪声分离，**会增加额外的渲染成本**（首次每个切片都要做一次分离，可能较慢）；关闭时这两个参数会被置灰、曲线保持可见但不可编辑，也不参与合成。

#### Vslib

VocalShifter 提供的算法库（界面算法列表中显示为 `vslib`）。支持 `音高`、`共振峰偏移`、`气声强度`、`音量`、`动态`、`声像` 与 `合成模式` 参数的编辑。

**仅 Windows x86_64 版本可用**；由于官方库提供的 dll 仅支持文件 IO，因此相对 VocalShifter 本体需要先把内存 PCM 写成临时 WAV 并让 vslib 重新分析，处理时间更长，仍是离线 / 预渲染模式，不适合实时流式处理。

轨道面板与参数面板的详细操作（淡化编辑、吸附设置、颤音预设、导出与录音等）请阅读[使用手册](docs/i18n/USERMANUAL.md)。

### 互操作、导出与其他

HiFiShifter 可导入 REAPER（`.rpp`）与 VocalShifter（`.vshp` / `.vsp`）工程，双向读写 REAPER 与 VocalShifter 剪贴板；常见音频 / 视频格式导入（视频自动提取音轨），工程与分轨导出为 `wav` / `mp3` / `flac`（支持采样率、位深、VBR / CBR、ID3 标签、抖动与占位符路径）。

此外还提供内置文件浏览器与快速搜索、记事本与操作记录、自动备份、多语言界面（简体中文 / 繁體中文 / English / 日本語 / 한국어）、深浅色主题、推理设备选择与基准测试，以及日志导出诊断信息（见[日志与故障排查](#日志与故障排查)）。

## 常用快捷键速查

> 快捷键均可在应用内 `选项 → 快捷键设置` 中自定义，下表为默认值；macOS 上 `Ctrl` 对应 `⌘`、`Alt` 对应 `⌥`。macOS 的 Delete 键是 `⌫`，默认 Delete / Backspace 快捷键按 `⌫` 使用（`Fn+Delete` 为前向删除）。

| 操作                            | 快捷键 / 鼠标                                                                                                  |
| :------------------------------ | :------------------------------------------------------------------------------------------------------------- |
| 播放 / 暂停（不返回起播点）     | `Space`                                                                                                        |
| 播放 / 停止（返回起播点）       | `Enter`                                                                                                        |
| 开关节拍器                      | `K`                                                                                                            |
| 平移视图（时间轴）              | 鼠标中键拖动                                                                                                   |
| 滚动时间轴                      | 鼠标滚轮（双轴自由滚动）                                                                                       |
| 横向 / 纵向滚动                 | `Shift` / `Alt` + 鼠标滚轮                                                                                     |
| 纵向缩放（轨道高度 / 参数轴）   | `Ctrl` + 鼠标滚轮                                                                                              |
| 撤销 / 重做                     | `Ctrl + Z` / `Ctrl + Shift + Z`（或 `Ctrl + Y`）                                                               |
| 剪切 / 复制 / 粘贴              | `Ctrl + X` / `Ctrl + C` / `Ctrl + V`                                                                           |
| 删除选中剪辑                    | `Delete`                                                                                                       |
| 分割剪辑（播放头位置）          | `S`                                                                                                            |
| 编组 / 解组                     | `G` / `U`                                                                                                      |
| 循环切换 Take                   | `T`（`Shift + T` 切换上一个）                                                                                  |
| 框选多选                        | 在时间线空白处按住鼠标右键拖动                                                                                 |
| 复制拖动                        | 按住 `Ctrl` 拖动剪辑                                                                                           |
| 伸缩 / Slip 编辑                | 按住 `Alt` 拖动剪辑边缘 / 主体                                                                                 |
| 临时切换吸附                    | 按住 `Shift` 拖动                                                                                              |
| 新建工程 / 打开工程             | `Ctrl + N` / `Ctrl + Shift + O`                                                                                |
| 导入媒体文件 / 导出音频         | `Ctrl + O` / `Ctrl + E`                                                                                        |
| 保存 / 另存为                   | `Ctrl + S` / `Ctrl + Shift + S`                                                                                |
| 新建轨道 / 录音                 | `Ctrl + T` / `Ctrl + R`                                                                                        |
| 模式切换（选择 / 绘制）         | `Alt + 1`                                                                                                      |
| 快速搜索                        | `Ctrl + F`                                                                                                     |
| 参数线整体上移 / 下移           | `=` / `-`（选中范围用 `[` / `]`），`Shift` 大幅、`Ctrl` 微调                                                   |
| 参数编辑器多选区                | 按住 `Ctrl` 拖动追加选区、点击已有选区取消                                                                     |
| 打开 MIDI 音符编辑器            | 双击 MIDI 片段（或右键菜单选「编辑 MIDI」）                                                                    |
| MIDI 音符：画 / 删 / 选         | 左拖空白 = 画；双击音符或 `Alt` + 左拖 = 删；点击 = 选，`Ctrl` 点击 = 切换，`Shift` 点击 = 范围，右键拖 = 框选 |
| MIDI 音符：移动 / 复制 / 免吸附 | 左拖音符 = 移动；`Ctrl` 拖 = 复制；`Shift` 拖 = 免吸附                                                         |
| MIDI 吸附开关                   | 工具条磁铁按钮（左键开关，右键选划分）；与时间轴吸附**互不影响**                                               |
| 自动滚屏开关                    | `F`（与主工具栏的自动滚屏按钮同一个状态）                                                                      |

完整快捷键与修饰键列表见[使用手册](docs/i18n/USERMANUAL.md#三轨道界面)或应用内快捷键设置。

## Agent MCP 与无头命令行

### Agent MCP（本机 Agent 连接）

HiFiShifter 独立 App 可以作为本机 MCP 服务，让支持 MCP 的 Agent 查看工程、编辑轨道与 MIDI、离线试听并导出。默认只读，连接和写入权限都由你显式开启；访问令牌默认关闭，可在设置中开启。插件也提供进程级 MCP Hub，针对当前 ARA 文档或 Capture 会话做受控编辑，权限按 target 单独授予，与 App 不共享 token 或权限。

1. 打开 **选项 → Agent MCP**，打开「允许 Agent 连接」。服务只监听本机回环地址。首选端口（默认 39393，设为 0 表示自动选择）、访问令牌（默认关闭）与「启动 HiFiShifter 时自动启用 MCP」都在展开后的「高级设置」里。
2. 在「连接 Agent」区按 Agent 的可视化 MCP 表单填写：名称、启动命令、参数（本地命令）或 URL、认证（URL）；点字段旁的「复制」可直接粘贴。也可点「复制连接配置」复制完整 JSON（开启访问令牌时包含 `Authorization: Bearer ...` 请求头，未开启时只有 `url`）。只支持 stdio 的客户端可在高级设置里点击「复制本地命令配置」（App 使用 `HiFiShifter --mcp-stdio`；插件使用随包携带的 `hfs-mcp-bridge --mcp-plugin`，开启令牌时自动带上 token）。
3. 默认只读。打开「允许 Agent 修改工程」授权编辑；「更多权限…」里可再开启「允许 Agent 控制播放和选择」「允许 Agent 覆盖已有文件」，并用「允许访问的文件夹」授权预览、导出和 `.mid` 文件的读写目录。
4. 在高级设置里点击「测试本机服务」。主界面状态条会显示 Agent 已连接、正在编辑或渲染；每次 Agent 修改都会出现在撤销历史并标为「Agent：…」，可以用「撤销」撤回。关闭「允许 Agent 连接」或退出 App 后连接立即失效；开启访问令牌时，每次重新启用会换新 token，请重新复制配置。
5. 需要了解完整工具、权限与安全边界时，让 Agent 调用 `hfs_get_guide(topic="start")`，或阅读 [MCP 使用说明](docs/mcp.md) 与 [API 参考](docs/mcp-api-reference.md)。安装包同样携带本地副本与 `skills/hfs-use` 脚本，安装后可在 **选项 → Agent MCP** 中点击「打开 MCP 文档」。

### 无头命令行（`hifs`）

安装包可选安装 `hifs`，把同一套离线内核、MCP 工具契约与编辑规划器搬进无窗口进程，用于脚本化编辑、批处理与渲染：

- `hifs flow` / `hifs batch`：对一个或多个音频文件运行内置或自定义参数化流程，或按清单批量执行工具步骤。
- `hifs project new` / `hifs query` / `hifs edit`：新建工程、查询时间线、应用工程编辑操作。
- `hifs render` / `hifs preview`：导出混音音频或渲染试听片段。
- `hifs mcp`：以 stdio 或本机 HTTP 提供共享 MCP 服务（`surface: "headless"`）。
- `hifs describe` / `hifs guide` / `hifs capabilities` / `hifs completions`：查看机器可读能力清单与内嵌指南、生成 shell 补全脚本。

常用流程与机器可读 JSON 信封见 [无头命令行手册](docs/headless-cli.md) 与 [脚本指南](docs/headless-scripting.md)；面向 Agent 的通用操作协议见 [Headless Agent 协议](docs/headless-agent-protocol.md)。

## 开发

该部分内容为开发者提供，普通用户可以跳过。

### 1. 克隆仓库

```bash
git clone https://github.com/ARounder-183/HiFiShifter.git
cd HiFiShifter
```

### 2. 安装依赖

#### Windows

请确保已安装以下工具：

- **Node.js**（建议 20+，CI 使用 24）及 npm
- **Rust 工具链**（参见 `rust-toolchain.toml`）
- **Tauri 2 CLI**：`cargo install tauri-cli --version "^2"`
- **CMake**（用于编译 SoundTouch 库）

ONNX Runtime (DirectML) 由 ort crate 在编译时自动下载，无需额外配置。

也可以运行 `scripts/setup/install_deps_windows.ps1`，通过 Chocolatey 安装 NSIS / CMake / LLVM 并安装 tauri-cli（需要已安装 Chocolatey）。

安装前端依赖：

```bash
npm --prefix frontend install
```

#### macOS

```bash
chmod +x ./scripts/setup/install_deps_macos.sh
SKIP_FRONTEND=0 bash ./scripts/setup/install_deps_macos.sh
```

#### Linux

请确保已安装以下工具：

- **Node.js**（建议 20+，CI 使用 24）及 npm
- **Rust 工具链**（参见 `rust-toolchain.toml`，项目会使用 rust-toolchain.toml 钉死的工具链版本）
- **Tauri 2 CLI**：`cargo install tauri-cli --version "^2"`
- **CMake**、**pkg-config** 及系统构建工具
- **GTK3、WebKit2GTK、ALSA** 等 Tauri 运行时开发库（详见安装脚本）

运行一键安装脚本：

```bash
chmod +x ./scripts/setup/install_deps_linux.sh
bash ./scripts/setup/install_deps_linux.sh
```

脚本会自动安装系统依赖、Node.js（如未安装）、appimagetool 及前端 npm 依赖。

安装前端依赖（如未使用脚本）：

```bash
npm --prefix frontend ci
```

### 3. 第三方源码

第三方源码分两类：

- **随仓库分发（vendored）**：WORLD 声码器、Signalsmith Stretch（含 signalsmith-linear）、vslib 导入库都在 `backend/src-tauri/third_party/` 里，克隆仓库即得，构建不联网。
- **构建期获取**：SoundTouch（codeberg）在首次构建时自动浅克隆；ARA / VST3 两份 SDK（GitHub，许可与本仓库的 MIT 不同，**不随仓库分发**）由 `scripts/env/plugin-sdks.json` 钉死 revision、下载到 `third_party/sdk/`（该目录被 gitignore）。首次构建 VST3 插件前先执行一次：

```powershell
.\scripts\setup\prepare-plugin-sdks.ps1
```

脚本按 revision 浅克隆并做仓库 + commit + tree 三重校验，重复执行是幂等的。缓存与镜像路径的唯一事实来源是 `scripts/env/sdk-env.ps1`（它同时定义构建需要的 `ARA_SDK_DIR` / `ARA_VST3_SDK_DIR` 两个环境变量），构建脚本与 CI 都从它取，不再各自硬编码。

#### 无网络 / 连不上 GitHub 时构建

取源不要求实时访问 GitHub：只要源已在本地（缓存或镜像），取源步骤全程不触网。为此提供**本地 SDK 镜像**——一份可整体拷贝的源缓存（含 `ARA_SDK`、`vst3sdk` 与 `soundtouch`）：

```powershell
# 1) 在一台能联网的机器上导出镜像（默认 third_party/sdk-mirror，被 gitignore）
.\scripts\setup\export-sdk-mirror.ps1
#    也可直接写到 U 盘 / 局域网共享：-MirrorDirectory E:\hfs-sdk-mirror

# 2) 在离网机器上指向该镜像并构建（HIFISHIFTER_OFFLINE=1 禁止一切取源联网）
$env:HIFISHIFTER_SDK_MIRROR = 'E:\hfs-sdk-mirror'
$env:HIFISHIFTER_OFFLINE = '1'
.\build.bat
```

`HIFISHIFTER_OFFLINE=1` 同时作用于 SDK 取源、SoundTouch 自动克隆与 `cargo`（走本地 registry 缓存）。因此离网构建还需具备：一次联网构建留下的 Cargo 依赖缓存，以及已安装的 `frontend/node_modules`。缓存或镜像与 pin 不一致时，取源会快速失败并指出该跑哪条命令，而不是让 git 去联网。

#### 模型权重（按需获取）

仓库里只提交清单 `backend/src-tauri/resources/models/models.json`；权重本身作为 release 资产 `models-<清单版本>.zip` 分发（体积以清单里的 `bytes` 为准；版本号是内容哈希，取错版本会在逐文件校验里立刻失败）。构建脚本会自动调用取权重脚本 —— 它是幂等的，已完整时只做一次目录扫描：

```bash
python scripts/setup/fetch-models.py                # 缺就取
python scripts/setup/fetch-models.py --check        # 只检查
python scripts/setup/fetch-models.py --source DIR   # 离网：从已有模型目录拷贝
python scripts/setup/fetch-models.py --fetch-game    # GAME 音符分块权重（可选）
```

`HIFISHIFTER_MODELS_BASE_URL` 可以指向一个镜像站点。用户也可以把自定义权重放进本地数据目录下的 `models-user` 覆盖对应文件，无需改清单或重新打包。

### 4. 开发与构建

```bash
# 开发模式（热更新）
cd backend
cargo tauri dev

# 构建 Release
# Windows / macOS（默认 features：onnx + vslib）
cargo tauri build

# Linux AppImage（vslib 仅限 Windows，需排除默认 feature）
cargo tauri build --bundles appimage --config tauri.linux.x86_64.conf.json -- --no-default-features --features onnx  # x86_64
cargo tauri build --bundles appimage -- --no-default-features --features onnx  # arm64 (no dawn resource)
# 或使用辅助脚本：bash scripts/build/build-linux-appimage.sh

# Linux 原生包（deb + rpm）+ 便携包：
# HIFISHIFTER_EXTERNAL_MODELS=1 bash scripts/build/linux-appimage.sh package backend/target/release
# bash scripts/build/unix/package.sh --reuse-frontend \
#   --appimage backend/target/release/bundle/appimage/HiFiShifter_*.AppImage
# 产物是 dist/HiFiShifter_v<版本>_<平台>-packages/：四个 deb、四个 rpm、AppImage、便携 tar.xz 与 SHA256SUMS；
# 包定义在 scripts/release/linux-packages/，便携安装器在 scripts/release/linux-portable/。

# macOS 三合一（.app + VST3/CLAP + 共享模型库）：
# cargo tauri build --bundles app -- --locked --no-default-features --features onnx
# bash scripts/build/unix/package.sh --reuse-frontend \
#   --app-bundle backend/target/release/bundle/macos/HiFiShifter.app
# 产物两份：-unified.pkg（带组件选择的安装向导）与 -uninstaller.zip（Uninstall HiFiShifter.app）；
# 安装向导的文案与 .lproj 页面由 scripts/release/build-macos-pkg.mjs 从 frontend/src/i18n 生成。

# Windows：合并安装器（App + VST3 + 模型库）+ 便携 ZIP，产物全在 dist\
.\build.bat

# 只出 VST3 / 只出 App / 只重打安装器
.\build.bat -Target Plugin
.\build.bat -Target App
.\build.bat -Target Installer
```

AppImage 的打包内容由 `scripts/build/linux-appimage.sh` 统一决定，本地与构建流水线共用同一份逻辑：先把 WebKitGTK / GStreamer / GL / Wayland 这些**必须由宿主提供**的库从包里剪掉，再用 `ldd` 断言可执行文件确实解析到宿主的副本，然后重新打包。本地默认还会做一次无头命令行启动冒烟；CI 只构建，通过 `HIFISHIFTER_SKIP_SMOKE=1` 跳过冒烟。需要单独复用某一步时：`bash scripts/build/linux-appimage.sh package <Tauri 产物目录>`（或 `verify <AppDir>` 只做断言）。

双击 `build.bat` 就是一次完整构建（合并安装器 + 便携包）；参数见 `scripts/build/build.ps1`。

前端启动模式可通过环境变量 `TAURI_UI_MODE` 切换：

- `dev`：开发模式（默认，使用 Vite dev server，支持热更新）
- `build`：构建模式（先构建前端静态资源，再启动）

Linux/macOS（bash/zsh）：

```bash
cd backend
TAURI_UI_MODE=build cargo tauri dev
```

Windows PowerShell：

```powershell
cd backend
$env:TAURI_UI_MODE='build'; cargo tauri dev
```

**注意：** 首次编译需要很长的时间，请耐心等待。

**代码风格与格式化**：前端由 Prettier 管辖（`frontend/` 内 `npm run format` 与 `npm run format:check`；仓库级 `scripts/` 由根 `.prettierrc.json` 与 `format:scripts` 门禁管辖），Rust 由 `cargo fmt` 管辖（workspace 与 `backend/hfs-gui` 两个口径）。**CI workflow 的 yml 有意不纳入 Prettier 范围**：它对 YAML 的重排与 GitHub Actions 表达式（`${{ }}`）及多行 run 脚本相处不佳，决策记录见根 `.prettierignore` 的头注释。

### 5. GPU 加速

HiFiShifter 在支持的平台上自动启用 GPU 推理加速。你可以在菜单栏中的 **推理设备（Inference Device）** 里选择 Auto / CPU / GPU，并通过 **运行基准测试（Run Benchmark）** 比较各设备的推理延迟。

| 平台                        | GPU 技术                     | 说明                                                      |
| --------------------------- | ---------------------------- | --------------------------------------------------------- |
| Windows x86_64 / ARM64      | DirectML (DirectX 12)        | 成熟稳定的 GPU 路径，支持 NVIDIA / AMD / Intel Arc        |
| macOS ARM64 (Apple Silicon) | CoreML + WebGPU (Dawn/Metal) | CoreML 利用 Apple Neural Engine；WebGPU 作为补充 GPU 后端 |
| macOS x86_64 (Intel)        | —                            | CPU only（使用 ort-tract 替代后端）                       |
| Linux x86_64                | WebGPU (Dawn/Vulkan)         | Dawn 通过 Vulkan API 使用 GPU；无 GPU 时自动回退到 CPU    |
| Linux ARM64                 | —                            | CPU only（暂无预编译 WebGPU ONNX Runtime 二进制文件）     |

> **注意**：Windows 平台暂不启用 WebGPU。其 Dawn/D3D12 后端在部分 GPU/驱动组合上存在原生崩溃风险。DirectML 是 Windows 上成熟稳定的 GPU 路径。

ONNX Runtime 二进制文件由 ort crate 在编译时通过 `download-binaries` 特性自动下载，无需手动安装。GPU 提供程序（DirectML / WebGPU / CoreML）的代码在编译时根据目标平台自动启用，无需额外的 `--features` 标志。

**WSL2 用户**：

- WSL2 不向 Linux 子环境暴露硬件 Vulkan。WebGPU/Dawn 只能使用 Lavapipe（CPU 软件渲染），性能极差。如需 GPU 加速，请使用 Windows 原生版本（DirectML）。
- 因缺少 FUSE 支持，Tauri bundler 的 linuxdeploy 步骤可能失败（错误：`failed to run linuxdeploy`）。这是 WSL2 已知限制，不影响实际 AppImage 产出——AppDir 已正确组装在 `target/release/bundle/appimage/` 中。可设置 `APPIMAGE_EXTRACT_AND_RUN=1` 后手动运行 `appimagetool` 打包。在真实 Linux 机器和 CI 中不存在此问题。

### 6. 本地验证

GitHub Actions 只构建并打包产物，**不跑单元测试与静态门禁**。提交前请在本地执行：

```bash
python scripts/checks/run-fast-gates.py      # 19 项跨平台快速静态门禁
python scripts/checks/verify-changed.py --run # 按改动范围运行单元测试与类型检查
```

在 Windows 上把 `python` 换成 `py -3` 或直接运行 `python`；详细测试入口见 [docs/testing.md](docs/testing.md) 与 [docs/ci.md](docs/ci.md)。

## 日志与故障排查

应用会在**帮助 → 日志详细程度**子菜单里提供四档单选项（无 / 低 / 中 / 高，出厂默认「低」）；一级菜单只显示一行带当前档位，展开后仅有这四项，改动立即生效，不需要重启 App 或重开 DAW。独立 App 与插件共用同一份设置和同一个日志目录，但各自使用不同文件名。

| 档位       | 内容                                                                         |
| ---------- | ---------------------------------------------------------------------------- |
| 无         | 严格零产出：不创建日志文件/目录、不接管 stderr、不回显控制台、前端不上报错误 |
| 低（默认） | 故障信号：panic、命令失败、宿主拒绝、资源缺失、前端异常                      |
| 中         | 低 + 会话边界、用户操作、关键生命周期、设置变更、诊断导出                    |
| 高         | 中 + 逐回调/逐块跟踪、ORT/渲染缓存明细、前端开发诊断（仍限流）               |

选择「无」后，帮助菜单仍可读取设置并改回来。若档位由启动参数或环境变量覆盖，子菜单里的四个单选项会禁用。

日志文件写入系统标准日志目录：

| 系统    | 日志目录                           |
| ------- | ---------------------------------- |
| Windows | `%LOCALAPPDATA%\HiFiShifter\logs`  |
| macOS   | `~/Library/Logs/HiFiShifter`       |
| Linux   | `$XDG_STATE_HOME/HiFiShifter/logs` |

- 在应用内通过 **帮助 → 打开日志文件夹** 可以直接定位日志；**帮助 → 导出诊断信息** 可以一键生成诊断包（系统信息 + 全部日志 + 推理设备基准测试结果），提交 issue 时附上即可。
- 日志按大小自动轮转：单个文件上限 8 MiB，「低/中」保留 3 份历史，「高」保留 5 份；每行有长度上限，缓冲写降低 I/O 放大。
    - 高频重复的错误 / 警告会自动限流：同一位置的日志默认每 10 秒最多输出一条，被抑制的条数会在下一条输出前以 `[throttled]` 汇总行补记。
- 前端与后端的错误都会统一记录在同一份日志文件里，方便按时间轴对照排查。

高级选项：

- 启动参数 `--log-file=<path>`：把日志写到指定路径；`--log-file=-` 显式关闭文件日志。
- 启动参数 `--log-verbosity=off|low|medium|high`，或环境变量 `HIFISHIFTER_LOG_VERBOSITY`：排障时覆盖 UI 设置（优先级最高）。
- 兼容旧环境变量 `HIFISHIFTER_LOG=off|error|warn|info|debug|trace`：依次映射为 无 / 低 / 低 / 中 / 高 / 高。
- 环境变量 `HIFISHIFTER_LOG_DIR`：覆盖默认日志目录。
- 环境变量 `HIFISHIFTER_GDK_BACKEND=x11|wayland`：覆盖 AppImage 里默认强制的 `x11`。Wayland 桌面若遇到缩放模糊 / 输入法问题，可以试试 `wayland`。
- 环境变量 `HIFISHIFTER_SAFE_GL=1`：GPU 驱动有问题、界面起不来时用，关掉 WebKit 合成器并强制软件渲染（能出界面，绘制会变慢）。
- 启动日志里固定有两行图形诊断：`[linux] session:`（GTK 后端 / `DISPLAY` / `WAYLAND_DISPLAY` / 是否 AppImage）与 `[linux] egl:`（EGL vendor 与版本）。提交图形相关的 issue 时请附上这两行。
- 终端运行 `HiFiShifter --benchmark`：直接执行推理设备基准测试并输出 JSON 结果。

### 数据目录

除日志之外，其余用户数据的位置如下（独立 App 与插件共用同一套目录）：

| 用途                       | Windows                                     | macOS                                                      | Linux                                                                                      |
| -------------------------- | ------------------------------------------- | ---------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| 设置                       | `%APPDATA%\HiFiShifter`                     | `~/Library/Application Support/HiFiShifter`                | `$XDG_CONFIG_HOME/HiFiShifter`（缺省 `~/.config/HiFiShifter`）                             |
| 缓存（波形 / 整段渲染）    | `%LOCALAPPDATA%\HiFiShifter\cache`          | `~/Library/Caches/HiFiShifter`                             | `$XDG_CACHE_HOME/HiFiShifter`（缺省 `~/.cache/HiFiShifter`）                               |
| 未保存会话的导入素材       | `%LOCALAPPDATA%\HiFiShifter\unsaved\<会话>` | `~/Library/Application Support/HiFiShifter/unsaved/<会话>` | `$XDG_DATA_HOME/HiFiShifter/unsaved/<会话>`                                                |
| 共享模型库（由安装器写入） | `%PROGRAMDATA%\HiFiShifter\models\<版本>`   | `/Library/Application Support/HiFiShifter/models/<版本>`   | `$XDG_DATA_HOME/HiFiShifter/models/<版本>` 或 `/usr/local/share/HiFiShifter/models/<版本>` |

- 已保存工程的导入素材放在工程文件旁边的 `<工程名>_media` 目录里，随工程一起拷走即可。
- 从旧版本升级时，首次启动会自动把原来的 `com.arounder.hifishifter` 目录搬到新位置；若新旧目录同时存在则**不合并**（两边原样保留），并在日志里记一条说明。

## 文档

- 使用手册：[简体中文](docs/i18n/USERMANUAL.md) · [繁體中文](docs/i18n/USERMANUAL_zh-TW.md) · [English](docs/i18n/USERMANUAL_en.md) · [日本語](docs/i18n/USERMANUAL_ja.md) · [한국어](docs/i18n/USERMANUAL_ko.md)

面向脚本与自动化：

- 无头命令行（Headless CLI，`hifs`）：[docs/headless-cli.md](docs/headless-cli.md)
- 无头命令行脚本指南：[docs/headless-scripting.md](docs/headless-scripting.md)
- Headless Agent 协议：[docs/headless-agent-protocol.md](docs/headless-agent-protocol.md)

面向开发者：

- 扩展（Extension）API：[docs/extension-api.md](docs/extension-api.md)
- 界面文案风格指南（i18n Style Guide）：[docs/i18n/style-guide.md](docs/i18n/style-guide.md)
- MCP / Agent 文档治理与语言策略：[docs/documentation-governance.md](docs/documentation-governance.md)
- 模型权重（获取与发布）：[docs/models.md](docs/models.md)

## 致谢

本项目使用了以下开源库的代码或模型结构：

- [WORLD](https://github.com/mmorise/World) - 高质量语音分析与合成系统
- [SoundTouch](https://www.surina.net/soundtouch/) - 音频时间拉伸与变调库（LGPL）
- [Signalsmith Stretch](https://github.com/Signalsmith-Audio/signalsmith-stretch) - 高质量音频时间拉伸库（MIT）
- [VocalShifter Library (vslib)](https://ackiesound.ifdef.jp/) - 音声解析与合成库
- [SingingVocoders](https://github.com/openvpi/SingingVocoders) - 歌声合成声码器（OpenVPI）
- [HiFi-GAN](https://github.com/jik876/hifi-gan) - 高保真生成对抗网络声码器
- [vocal-remover (hnsep)](https://github.com/stakira/vocal-remover) - 谐波 / 噪声分离模型（用于气声分离）

## License

本项目的原创代码基于 [MIT License](LICENSE) 发布。发行物随附第三方组件的许可全文与声明，
见 [`licenses/`](licenses/README.md)：SoundTouch（LGPL-2.1，动态链接、未修改的上游版本）、
ARA SDK 等（Apache-2.0）、DiffSinger 声码器权重（CC BY-NC-SA 4.0，仅限非商业使用）。
[LICENSE](LICENSE) 里的 Third-Party Notices 是完整的组件清单。
