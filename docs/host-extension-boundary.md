# 宿主扩展边界：哪些功能只能靠原生扩展

> 面向插件维护者与集成方。本文回答一个问题：**同一个功能，为什么在 REAPER 里能用、
> 在 Studio One / Cubase 里不能用？**
>
> 结论先行：不是"还没实现"，而是 **ARA 2.0 契约不允许插件做**。把这些能力标成"缺失"
> 会误导产品与用户；正确的说法是"宿主扩展专属"。

---

## 1. 两种后端

插件在启动时按"宿主有没有给出原生扩展接口"二选一（`host/adapter.rs` 的
`HostBackend`，`host/ara_only.rs` 的 `AraOnlyHost`）：

| 后端 | 触发条件 | 能力来源 |
|---|---|---|
| `HostBackend::Native` | 宿主加载了插件导出的原生扩展入口（当前实现是 REAPER 的 `reaper_vst3_interfaces`） | 原生扩展 API + ARA + VST3 |
| `HostBackend::AraOnly` | 没有原生扩展 | ARA 2.0 + VST3 |

身份与能力是**两套**词汇，都在 `kernel::editor::host`：

- `HostKind`（`Reaper` / `AraOnly`）—— "我是哪个后端"；
- `HostCapabilities` —— "我能做什么"，每个字段对应一条用户可见操作族。

`HostKind::clip_write_allowed()` 把"ARA-only ⇒ 只读"写成**身份蕴含**的结论：ARA 2.0
不允许插件改写 region 几何，所以这不是"某台宿主碰巧缺了某个 API"，而是契约。

**绝不按宿主名分支。** `EditorHost::app_name()` 只用于诊断（"你是哪个宿主"），任何能力
判断都走 `capabilities()`。宿主名是任意字符串，不可枚举。

---

## 1.5 同一份 API，两种**放置位置**

REAPER 的 ARA 支持两种插入位置，而它们对上面那张能力表给出的答案**并不一样**：

| 放置位置 | 插件挂在哪 | ARA 内容覆盖 | 首次绑定拿到的角色 |
|---|---|---|---|
| 轨道 FX | `MediaTrack` 的 FX 链 | 这条轨（及其 folder 后代）的 item | `[editor, view]` |
| 媒体项 take FX | `MediaItem_Take` 的 FX 链 | **这一条 take** | `[playback, view]` |

插件把这件事收成一个显式的值（`host::reaper::HostPlacement`：`track-fx` / `take-fx` /
`unbound`），并在**每次绑定后重新求值**（宿主复用同一个处理器实例重开工程、或用户把 FX
拖到某条 take 上，位置都会变）。四条判据从它派生：

| 判据 | 轨道 FX | take FX |
|---|---|---|
| 读哪条 FX 链（旁通 / 离线） | `TrackFX_*` + `I_FXEN` | 只有 `TakeFX_*`（take 侧**没有**整链总开关，见下） |
| 清单枚举哪一段 | 本轨 + folder 后代 + 自己建的轨 | **只有** `parent(2)` 那条 take 的 item |
| 写回用哪个 take | item 的 active take | `parent(2)` 那条 take（按 GUID 定位，多 take 也成立） |
| 导入 / 建轨 / item 剪贴板 | 可用 | **不可用**（目标对象不成立，见下） |

**为什么 take FX 下关掉那三项**：导入的 item 不属于本实例的 ARA 内容（实例只绑定它原本
那条 take 的源）；新建轨道更不属于；复制 item 会把 `<TAKEFX>` 块整块带出去，宿主会在目标
item 上新建**第二个实例**。露出一个注定失败的入口，比藏起来更坏。

**take 音高互转在两种位置下同一条语义**：真机实测证明 take 音高在源级生效、早于 take FX，不会再对 take FX 的输出移调。因此
"转换成 take 包络"是**复制**，不需要按位置做反向补偿。

**绝不跨链回退**：take 链上查不到本插件的 FX 就是 `Unknown`（照常渲染），不得转头去读
同一条轨的轨道链 —— 那正是"读到另一个实例的旁通开关"的那条路。

**两条链并不对称，别把它抹平**：轨道有 `I_FXEN`（"fx enabled, 0=bypassed"），take 侧
**没有**对应物 —— `GetMediaItemTakeInfo_Value` 的字段表里没有整链开关（`TAKEFX_NCH` 只是
内部通道数），`TakeFX_*` 也没有 `GetChainEnabled`。按轨道的形状去读一个不存在的
`B_TAKEFX` 会得到宿主对未知参数的标准答复 **0.0**，于是"整链被关掉"成立 ⇒ 判旁通 ⇒
`prepare()` 直接返回 ⇒ **take FX 下一点声音都没有**。读不到就是读不到：`ChainGate::Unknown`
是一位不投票的读数，不是"关"。

**"读成功了"不等于"读完了"**：`GetItemStateChunk` 能写多少由调用方给的缓冲区决定，
宿主对放不下有两种表现（返回 `false`，或把前缀写满后照常返回 `true`）。读取端因此以
**结构**为准：能不能解析成一整份 `<ITEM>` 块才算读完，否则扩容重试。旧实现按"读到 NUL
为止"当读完，于是长片段（上千个 `PITCHENV` 点）或 take FX 里带着插件状态的 item 永远
读不全 —— 每一次"转换为 take 包络"都在解析阶段失败，用户看到的只是"点了没反应"。

**"写成功了"也有它的反面：带在线 ARA FX 的 item，chunk 一律写不进去。** 真机实测
（REAPER 7.85）：`SetItemStateChunk` 对"挂着在线 ARA FX 的 item"连**原样写回**都返回
`false`（`isundo`、undo 块、改一个字节，三种写法全 false）；同一份 chunk 在没有本插件
take FX 的 item 上成功，把本插件设成 offline 之后也成功。宿主显然不允许扩展在 ARA 实例
在线时重建它的 FX 链 —— 而 take FX 放置下，"要改的那个 item"恰好就是挂着本插件的那个。
于是**所有靠重写 item chunk 的结构写回**（take 音高、倒放）都必须另找入口：

| 结构 | 没有 setter，只能… | 真机可用的入口 |
|---|---|---|
| take 音高包络 | 建一条 `<PITCHENV>` | 已有包络 ⇒ `SetEnvelopeStateChunk`；没有 ⇒ 宿主动作 `Take: Toggle take pitch envelope` 建一条再写 |
| take 播放方向 | 写 `<SOURCE SECTION MODE 3>` 包装 | 宿主动作 `Item properties: Toggle take reverse`（写出的结构与我们的编码逐字节一致） |

**宿主动作表是一条正式通道，但它有两条硬约束**：动作作用于**选中项**与**active take**。
所以调用前快照**原来选中的那几条**、清空选区、只选中目标，必要时用 `I_CURTAKE` 把目标
take 切成 active，跑完原样回填 —— 否则"转换一次"就等于给用户整条选区都动了手。按名字
解析命令号（`SectionFromUniqueID(0)` + `kbd_enumerateActions`，签名是
`KbdSectionInfo*,int,const char**`：出参是**指针的指针**），本地化宿主上还要吃掉
`本地化 |||||| English` 这层前缀。

诊断：位置变化时输出一行 `[ara] placement: …`（含两条链的 `总数/匹配数`），
诊断包的 `renderer_diagnostics()` 里也有 `host_placement` 一格。

---

## 2. 只能靠宿主扩展的部分

以下能力 ARA 2.0 **没有**对应接口，只有原生扩展能给。ARA-only 后端上它们是**诚实的
"没有"**，前端据此禁用对应控件，而不是让用户点了之后撞一个字符串错误。

| 能力 | 为什么 ARA 2.0 给不了 | 原生扩展的入口（REAPER） |
|---|---|---|
| 写回片段几何（位置 / 长度 / 源窗 / 倍率） | ARA 的 region 几何是宿主的**输入**，插件只能读 | `GetSetMediaItemTakeInfo_Value` 的 `D_POSITION` / `D_LENGTH` / `D_STARTOFFS` / `D_PLAYRATE` |
| 分割片段 | ARA 没有"在播放时间轴某点切开 region"的原语 | `SplitMediaItem` |
| 建轨 / 导入音频 | ARA 不建 item、不建轨 | `InsertTrackAtIndex` / `InsertMedia` |
| 含宿主 item 状态的剪贴板 | ARA 不暴露 item 的 RPP chunk | `GetItemStateChunk` / `SetItemStateChunk` |
| 宿主撤销栈集成 | ARA 有自己的编辑会话撤销，但不是宿主工程栈 | `Undo_BeginBlock2` / `Undo_EndBlock2` |
| take / lane 枚举 | ARA 只认 region，不认"一个 item 有多个 take" | `GetMediaItemNumTakes` / `GetMediaItemTake` |
| 轨道层级（folder / Track Stack） | ARA 没有 folder 概念 | `I_FOLDERDEPTH` + `GetTrack` 遍历 |
| 倒放 / 循环源 / 拉伸标记 / 源文件指纹 / item 增益 | 这些是 **item / take 级**属性，ARA 表达不到 | `PCM_Source_GetSectionInfo`（revOut）/ `B_LOOPSRC` / `I_CHANMODE` / `D_VOL` |
| 宿主 MIDI item 的音符读写 | ARA 2.0 没有 MIDI item 对象（也没有 `ARAMidiSourceRef`）；`kARAContentTypeNotes` 是**音频源上的音符内容**，不是宿主的 MIDI item | `TakeIsMidi` / `MIDI_GetAllEvts` / `MIDI_SetAllEvts` / `MIDI_GetHash` / `CreateNewMIDIItemInProj` |

> `ara::mapping::LOST_FIELDS` 是上表在代码里的登记处。**注意**：那里的注释曾写成
> "都补回来了"——对 ARA-only 是**假的**。正确措辞是"**在存在原生扩展时**补回"。

MIDI 那一行是 2026-11 新增的：**MIDI 的归属永远是宿主**。插件在轨道 FX 下能读写宿主的
MIDI item，靠的是宿主把 `MIDI_*` 一族开给扩展（2026-12 起，**没有 ARA 文档的普通插入**也走
同一条原生扩展，见 §2.2）；ARA 2.0 本身既没有 MIDI item 对象，也没有
"给某个 region 挂一段 MIDI"的概念，所以 ARA-only 宿主上 MIDI 编辑入口是**诚实的不存在**，
而不是"功能坏了"。take FX 放置下能读不能写 —— 写回要重写 item state chunk，而挂着在线 ARA
FX 的 item 会拒绝 `SetItemStateChunk`。

### 2.1 MIDI 编辑器的只读形态

MIDI 编辑器不自己猜"能不能写"：它读宿主能力表，并把结论**长在界面上**。

| 放置位置 | 读音符 | 写音符 | 界面形态 |
|---|---|---|---|
| 独立版 / 本地工程 | 本地 `midi_take` | 可写 | 全功能 |
| 轨道 FX（REAPER 原生扩展可用） | `MIDI_GetAllEvts` | `MIDI_SetAllEvts` | 全功能 |
| take FX | `MIDI_GetAllEvts` | **不可写**：写回要重写 item state chunk，而挂着在线 ARA FX 的 item 会拒绝 `SetItemStateChunk` | 目标面包屑（工具条最左）末尾多一枚**锁图标**（`midi_readonly_badge_hint` 是它的 tooltip），全部写入项禁用；看 / 选 / 缩放 / 试听照常 |
| 任何只读形态 | — | — | 光标恒为默认箭头（不给做不到的动作承诺光标），琴键 / 音符试听仍可用（读操作） |
| 普通 VST3 / CLAP 插入（非 ARA，有原生扩展） | 宿主 UI 清单 + `MIDI_GetAllEvts` | `MIDI_SetAllEvts` / `CreateNewMIDIItemInProj` | 全功能，与轨道 FX 相同；target 身份是 `host-item-{GUID}`，不依赖 ARA 文档（§2.2） |
| 纯 ARA 宿主 | 无 | 无 | 空态直接说明"此宿主不提供 MIDI item"，不摆一个点了就报错的按钮 |

宿主侧的能力探针是 `MidiApi::has_read` / `has_create` / `has_write`（`can_read_midi` /
`can_create_midi` / `can_write_midi`）。三条约束：

- **只读是能力位，不是 try/catch 的结果。** `services/hostCapabilities.ts` 的
  `pluginAllowsEditChannel` 只放行 `hifi:midiEditOp` 与既有的参数编辑通道；通道不通时前端
  **根本不发**这条 IPC，而不是发出去再处理一个 `denied`。
- **冲突整体拒绝，不部分应用。** 每次提交携带 `expected_hash`（上次快照的 `content_hash`），
  内核 `midi_edit::apply_patch` 在校验阶段比对；不符直接返回 `midi_take_conflict` 并**丢弃全部
  op**，前端提示"内容已被别处修改，已重新载入"后重读快照。用户在宿主自己的 MIDI 编辑器里改过
  之后，我们不会用陈旧下标把改动覆盖掉。
- **写回失败不静默。** `write_midi_take` 失败时返回可操作错误（哪一步、哪个 item），前端显示在
  工具条右簇的红色状态片上，并按快照回滚乐观上屏的结果。
- **只读形态不写提示。** 能力不可用的命令**直接不渲染**（菜单里根本没有这一项），情境暂时不成立的
  命令只**变灰**、不再多一行"为什么灰"的说明。只读是宿主能力表给出的结论，界面用"有没有这一项"
  表达它，而不是用一句解释——解释会被读成"这里本来能做，只是现在不行"，而真相是"这个宿主做不到"。
  同理，`S`（在播放头处分割）在播放头离开片段时、`J`（连接音符）在选区音高不一致时都是**静默不动**：
  菜单里它们已经灰着，快捷键路径不再补一句状态栏文案。

### 2.2 非 ARA（Capture）的宿主 MIDI

普通插入没有 `DocumentSession`：宿主不会告诉我们"哪些 item 属于这个实例"。旧实现因此把
整个 MIDI 面判成不可用 —— 用户在 REAPER 里插一个普通 VST3，MIDI 编辑器是空的。

现在这条路走**同一份原生扩展**，只是身份来源换了：

| 层 | ARA 形态 | 非 ARA（Capture）形态 |
|---|---|---|
| target 从哪来 | `DocumentSession` 的 region → item 认领表 | `NativeHost::ui_scope` 的 UI 清单（本轨 + folder 后代 + 自己建的轨） |
| clip 身份 | `ara-item-{GUID}` | `host-item-{GUID}` |
| 读 / 写 | `HostClipTarget::{read,write}_midi_take` | 同一个 `HostClipTarget`，同一对方法 |
| 撤销 | `host_undo`（宿主工程栈） | 有 project history → 宿主工程栈；没有 → 本地历史 |

三条约束：

- **不猜身份。** target 的唯一身份是宿主 GUID（`host/midi_target_registry.rs` 是唯一的换算处）；
  名字、位置、"第几条 item"都不参与匹配 —— 同名两条 item 在真实工程里很常见。
- **空是值，不是失败。** 空 take 的读取是 `Ok(Some(空内容))`；把它压成 `None` 会让"清空音符"
  变成"这条 take 不存在"，用户再也画不进第二个音符（`HostMidiService::read` 的三态）。
- **能力位诚实。** `midiRead` / `midiWrite` / `midiCreate` 在非 ARA 与 ARA 同一条判据；
  `midiBake`（把音高来源烘焙成独立 item）与 `midiSplitTracks`（按源文件轨道拆分）是**两个独立位**，
  宿主没给就不出现对应菜单项 —— 而不是出现了再报一句"宿主不支持"。

宿主侧没有 MIDI API 时（`MidiApi` 缺席），`ui_scope` 里的 take 一律不是 MIDI，工作区是**空表**：
界面显示"这里没有 MIDI"，不是"读取失败"。

---

## 3. ARA-only 上仍然完整的功能

这些不依赖原生扩展，在任意 ARA 2.0 宿主上都工作：

| 功能 | 来源 |
|---|---|
| 时间线枚举与片段几何（只读） | `ARAPlaybackRegion` 的播放时间轴字段 |
| 音频读取 / 渲染 | `read_source_pcm` + VST3 `ProcessBlock` |
| 播放位置与状态 | VST3 `ProcessContext` |
| 音高 / 参数编辑 | 插件自己的参数模型（kernel） |
| 内容淡化 / 时间拉伸标志 | `ARAPlaybackRegion::hasContentBasedFade*` / `isTimestretchEnabled` |
| 参数随编辑保留（移动 / 裁剪 / 分割 / 拉伸 / 取消裁剪） | 插件自己的参数权威表（源域曲线 + 稳定宿主身份） |
| 宿主保存工程时携带插件状态（含**部分**存档） | `storeObjectsToArchive` / `restoreObjectsFromArchive`（含筛选与 persistentID 重映射） |
| 告诉宿主"这些对象的持久状态变了" | `ARAModelUpdateControllerInterface`（经 `notifyModelUpdates` 投递） |
| 导出处理结果到音频文件 | 授权 PCM（`ARAAudioAccessControllerInterface`）+ 内核编码器；不需要任何宿主写接口 |
| 快速导出选中片段 / 合成结果另存 / 导出布局·主题·颤音预设 | 同上（音频）或纯前端数据写文件；不需要任何宿主 API |
| 宿主编辑器视图的选择同步（宿主里选中 ⇒ 插件跟着选） | `ARAEditorViewInterface::notifySelection`（需 `kARAEditorViewRole`） |
| 轨道名与**轨道颜色**取宿主真值 | `ARARegionSequenceProperties::name` / `color` |
| 音高参考 / 链接参数 / 参数剪贴板 | 插件自己的参数模型，只改曲线不碰宿主几何 |
| 淡变形状轴（有 / 无、legacy / continuous） | 原生扩展**报告**版本；ARA-only 恒为"无" |

**参数随宿主编辑保留**（第五轮加入主轴，第六轮修完）。参数权威按**稳定宿主身份**索引
（有原生扩展时用 item GUID，否则用 modification persistentID），曲线以**源域**存储，
因此移动 / 裁剪 / 分割 / 拉伸都不再让曲线消失。

> **第六轮修掉的那个洞**：权威键是 modification 级（**多条 region 共享**），而曲线当时
> 按"捕获时那条 region 的**工程帧**"索引（每条**独占**）。Cubase 一次分割产生的所有半段
> 共享同一个 modification ⇒ 它们写同一个键、后写的覆盖先写的 ⇒ 前几条半段投影时落到界外、
> 退回基线（用户看到"参数全部归零"）。现在曲线改按**源帧**索引：每条 region 只是同一条
> 共享曲线上的一个**投影窗口**，各写自己的源区间，互不覆盖。
> 权威里的曲线与既有部分**取并集**，不再是整份替换。

分割时父段参数通过 `cloneAudioModification` 回执、`end_editing` 的结构 diff
（判据已放宽为"任意 N 段、源窗首尾相接"）或原生 `SplitMediaItem` 回执播种。
**共享一个 modification 的半段（Cubase 的常态）不需要任何播种** —— 它们本来就读同一条
曲线的不同子段（ARA 的别名语义，`ARAInterface.h:950-952`）。
取消裁剪能完整恢复曲线（裁剪不缩短权威里的源曲线）。
「锁定参数线」决定参数跟着**素材**走（源域锚定，默认）还是留在**工程位置**（工程域锚定）。
它只在**几何事务**（`param_geometry`）一处生效，判据是宿主给的三个事实：

| 宿主做了什么 | 判据 | 锁开 | 锁关 |
|---|---|---|---|
| 移动 item | 源窗口不变、工程起点变 | 该 item 范围内的曲线整段平移 | 不动 |
| 拉伸 item | **播放倍率**变、工程时长也变 | 按新旧时长比缩放（值不变） | 不动 |
| 裁剪 / **分割** / 滑源 / 倒放 / Loop 开关 | 以上都不成立 | **不动** | 不动 |

> **倍率必须是宿主读数，不能由窗口除出来**（2026-11-09 修）。`源窗口跨度 / 工程时长`
> 这个商只在"源窗口 == 消费窗口"时等于倍率；**循环源**（REAPER 新建 item 的默认
> `B_LOOPSRC=1`）的源窗口是 `[锚点, 媒体末)`，比消费窗口长得多。于是分割一个
> 10 s 的循环 item，左半段长度减半而窗口不变 ⇒ 商从 1.0 变 2.0 ⇒ 被分类成一次
> **拉伸** ⇒ 整条参数线被压进左半段。现场日志的指纹正是
> `[geom] clips=N ... deltas=[item:{GUID}:stretch]` 紧跟
> `[param] mutate cause=geometry ...`。分割只改变"露出素材的哪一段"，素材本身一个
> 采样都没有被拉长压短，所以它必须落在"以上都不成立"那一行。

> **一格一值：run 覆盖的是格，不是样本点**（2026-11-09 修）。权威里的 run 存的是帧：
> 第 i 个 value 拥有 `[start + i·spf, start + (i+1)·spf)` 这一格。旧实现把覆盖区间当成
> "末样本那一刻"，于是**拉伸之后新时长比 `(n−1)·spf` 正好长出一格**：那一帧没有归属，
> 回落到基线 —— 用户看到"开着锁定参数线拉伸一下，音高/动态参数线的边缘帧变回原始值"。
> 反方向同样错：把窗口当闭区间，移动会把终点那一格（属于下一段素材）也搬走，后一条
> clip 的第一帧因此消失。判据统一在 `param_authority::window_covers` 一处，
> `value_at_project_sec`、几何切分（`contains_old`）、窗口切片（`slice_by_project_sec`）
> 与视图长度（`span_end_sec`）全部走它 —— 点与格两套口径并存正是这条报障的根因。

> **没有 clip 覆盖的帧，动态参数线的原始值是 0（静音），不是 1.0**（2026-11-09 改）。
> `dyn_orig` 是「当前布局下这一帧的原声电平」：空白区没有声音，电平就是 0。旧实现把
> "这一帧没有基线"当成"回到描述符默认值"，于是空白区在动态面板上被画成一条 **0 dBFS
> 的满电平包络** —— 与同一段波形（那里是一条静音直线）自相矛盾。取值规则只有一处：
> `common_params::dyn_orig_level_at`，App 的 `get_param_frames` 与插件/ARA 的
> `read_authority_frames` 共用它（两条显示出口分叉会让同一份工程在两种宿主里画出不同
> 的动态基线）。它**只决定显示**：渲染层的未画帧仍然走 `DYN_FOLLOW_ORIG` 哨兵（增益 1），
> 不会因为这里显示 0 而被静音。

> **它什么时候生效**：放置策略（`Placement`）决定"用哪条映射"，而**几何代次**
> （`ui_geometry_revision`）决定"映射到哪"。两者都必须在**投影**时读同一份几何，
> 开关才是一个真正的开关。此前的实现只在模型收口（`remap_and_log`）那一刻重投影，
> 而"在宿主里拖动一个 item"既不改 edit 也不改 model —— 于是曲线停住，只有分割
> （它推进了 edit/scope、走整份重载）才让曲线跟上。现在清单刷新
> （`refresh_ui_geometry`）也会把重投影结果落到 GUI 读的那份数组上
> （`adopt_view_into_timeline`），并且**只换曲线**：`pitch_orig_key` /
> `dyn_orig_key` / `pending_pitch_offset` 是会话自己的记账，换掉它们会让每次拖动
> 都触发一轮重分析。

**persistentID 的生命周期必须跟着搬权威**：宿主改名（`updateAudioModificationProperties`）、
整份 / 部分存档恢复时的 ID 重映射，都要同步把权威表搬过去，否则曲线被孤儿化。
宿主动销毁 modification 时权威**不立即删**（撤销会把同一个 ID 带回来），
按"连续 64 轮不在文档图里"回收（避免存档无界增长到 64MiB 上限而写不出去）。

**宿主编辑器视图的选择会被采纳**（`notifySelection` → 插件选区）。采纳是**有条件的**：
只有与上次采纳的不同才覆盖，空选择与已销毁片段都不清空插件自己的选择 ——
该回调是"通知"不是"设定"（`ARAInterface.h:3646-3655`），宿主重开一次窗口就会重发。

设 `HIFISHIFTER_ARA_LEGACY_ATLAS=1` 可退回旧的几何认领路径做真机对照（保留一个发布周期）。

**Cubase（ARA 2.0 Draft）不会调用部分存档。** `storeObjectsToArchive` 属于 2.0 Final
的接口尾部（`ARAInterface.h:2992`），Draft 宿主拿到的是被按代次截短的 vtable ——
因此它在 Cubase 上的存档保证来自**整份存档**（`storeDocumentToArchive`）。
（第六轮复核了第五轮"启用 2.0 Final 专属能力会让 Cubase 的控制器创建失败"这一结论：
它**不成立**。调用点 `ara2-bridge-plugin/src/controller.rs` 会按协商到的代次把能力降级为
全 false，`ffi/vtable.rs` 那道硬闸门因此永远不会被 Draft 宿主触发。）

**渲染失效通路必须对两种后端都成立。** `RenderFacts`（`host/geometry.rs`）把"会改变
渲染结果"的宿主事实收成一张逐 item 的表，任何一项变化都推进 `DocumentSession::render_epoch`。
其中 `reversed` / `loop_enabled` / `channel_mode` 只可能来自原生扩展，而
`timestretch` / `content_fade_head` / `content_fade_tail` 来自 ARA region —— 因此
**ARA-only 后端也必须采到后三项并推进 epoch**（`refresh_ara_render_facts`），否则宿主在
ARA 侧改了时间拉伸 / 内容淡化，插件会继续用旧配置渲染。

---

## 3.1 CLAP（ARA + Capture 双形态）

> **现状勘误（2026-11-08，第二次修订）**：本节先写作「Capture-only 外壳」，随后一度
> 改为「REAPER 7.85 已跑通 CLAP ARA」。**后一结论是错的**：那次验证只覆盖了空工程，
> 一旦时间线上有音频 item，REAPER 7.85 就会崩在自己的代码里
> （`reaper.exe+0x5a677`，`0xC0000005`，读地址 `0x8`）。
>
> 根因是 **REAPER 的 2022 私有草案实现不完整**，不是插件侧可修补的：该崩溃函数在
> `test rbx,rbx` 之后仍解引用 `rbx`（空的是它自己的 playback 渲染器槽位）；强制本
> 实例同时承担 `playback|editor|view`（日志确认三个接口指针全非空）、补齐 ARA 1 遗留
> 字段、关闭 `samples_access` 的同步 PCM 读取，三种改法都照崩。
> 关键在于**实例数量**：`ARACLAP.h` 规定 `bind_to_document_controller` 在一个
> `clap_plugin` 实例上只能调一次、只承担一组角色，多角色必须多实例；实测 REAPER 全程
> 只调用**一次** `create_plugin`，从不补建 playback 实例，也从不向 entry 级
> `get_factory` 索要 ARA 工厂（其二进制里只有那一个私有的实例级 ID）。
> 同一台机器同一份音频下 **VST3 形态稳定**（REAPER 为 VST3 建两个实例并分配
> `playback`；CLAP 只建一个，`assigned=editor|view`）。
>
> 因此本仓只应答 ARACLAP.h 定稿的两个 ID，**明确拒绝**
> `com.celemony.ara.plugin_extension.draft/1`：REAPER 里的 CLAP 插件以 Capture
> 形态稳定运行，需要 ARA 时用 **VST3 形态**。下表「ARA 工厂 / 实例扩展」两行已按此
> 更新；「三个格式共用 `onnx + soundtouch` 内核」仍成立。

当前 `hifishifter-clap` 是可被 CLAP 1.1.9 宿主扫描与加载的插入效果器；宿主把实例
绑到 ARA 文档后进入 ARA 形态，未绑定时走 Capture 形态：

| 能力 | 状态 | 契约原因 |
| --- | --- | --- |
| 实例化 / 激活 / process / 保存 state / 销毁 | 有 | `clap.plugin-factory` + `clap.state` + `clap.audio-ports`；生命周期按 CLAP 状态机严格校验 |
| 延迟 / 尾音 | 如实为 0 | `clap.latency` + `clap.tail`；输出是整段渲染结果的**逐帧拷贝**，没有额外缓冲，0 是唯一正确答案 |
| 宿主日志 | 有 | `clap.log`：`plugin.init` 后查询 `clap_host_log` 并装上 logger，诊断不再静默丢弃 |
| transport 读数 | 按事件如实给 | 只从 `clap_event_transport_t` 读播放/录音/循环/拍号；`steady_time` 不推断播放。编辑器轮询的 `get_playback_state`（光标与捕获带右缘的唯一来源）由实例把位置抄进原子量后回答 |
| 离线 bounce | 按扩展如实给 | 只从 `clap.render` 的 `CLAP_RENDER_OFFLINE` 置位 |
| ARA 工厂 / 实例扩展 | **有，仅限 ARACLAP.h 定稿 ID** | entry 发布 `ClapAraEntry`（stable + `draft/2` compat）；实例返回 `clap_ara_plugin_extension_t`。REAPER 的 `com.celemony.ara.plugin_extension.draft/1` 被**显式拒绝**（应答会让 REAPER 崩在 `+0x5a677`）。绑定走与 VST3 同一份 `AraBinder` |
| `ara:supported` / `ara:required` | 声明 supported，不声明 required | 定稿宿主据此发现 ARA。REAPER 的私有草案既不读它也不查 entry 级工厂，那条路径在本插件里不被支持。没有 ARA 的宿主里插件仍可作普通效果器 |
| 内嵌 WebView | **与 VST3 同一份视图栈** | `clap.gui` 只做父窗口 / 尺寸 / 焦点的 ABI 翻译；视图本身是 `hifishifter_plugin::editor::gui` 的 `EditorView`（VST3 的 `IPlugView` 建的是同一个）。WebView2 创建、页面重建（渲染进程崩溃）、原生文件对话框、键盘让路、20 ms 泵、模块钉住、Tab 焦点都只有一份实现 |
| 编辑器命令 | **与 VST3 同一套** | 页面消息经同一个 `EditorClient`（校验、在途预算、回执泵、宿主写回重投），命令经同一个 `commands::dispatch` 进同一个 `EditorSession`（Capture 形态 = `EditorSession::new_capture`，ARA 形态 = 文档 actor）。`get_ui_settings` / `save_ui_settings` / `ui_kv_*` 读写同一份 `settings_store` 配置文件（含 `lockParamLines`） |
| 音频输出 | **有（渲染结果）** | 捕获的素材 + 用户曲线由 `mixdown::render_mixdown_with_pcm`（与 App 导出同一份）在后台线程渲染成 PCM，`process` 只覆盖"属于素材"的帧；素材之外按 `outside_passthrough` 直通或静音。VST3 / CLAP / App 现共用同一套 `onnx + soundtouch` 推理内核 |
| 捕获（录音） | **有** | `capture_status` / `start` / `stop` / `cancel` / `clear` / `delete_take` / `set_options` 与 VST3 同名同载荷；音频从 `process` 的输入总线按工程位置写进插件自己的时间线，实现与 VST3 是**同一个 crate**（`hifishifter-capture`） |
| 写回 / 分割 / 建轨 / 宿主撤销 / take / folder | 不可用 | 与 ARA-only 相同：REAPER 原生扩展是 VST3 COM 专属，CLAP 没有对应接口 |

**这张表是当前实现的契约，不是缺陷清单**：共享 ARA 运行时、`ClapAraEntry` /
`clap_ara_plugin_extension_t` 两级入口与 `AraBinder` 绑定均已接线，按 ARACLAP.h
定稿协议发现的宿主可完整使用。**REAPER 的 CLAP ARA 不可用**，原因在宿主侧（见上）；
REAPER 用户应使用 VST3 形态获得完整 ARA。其余宿主（Bitwig / Studio One /
MultitrackStudio）的 CLAP ARA 仍需逐个真机验收。

### 产物侧的工程证据（非真机宿主结论）

以下各条由产物自检与 cargo 用例覆盖，**不等价于**"已在 Bitwig / REAPER 里加载过"：

- **ABI 布局**：`backend/hifishifter-clap/tests/clap_layout.c` 用 `plugin-sdks.json`
  钉住的 CLAP 1.1.9 头文件编译原生 oracle，`clap_layout.rs` 逐项比对全部
  `#[repr(C)]` 结构的 size / align / 字段偏移（含 `clap_process_t` 的
  `transport` 指针、`clap_event_transport_t`、GUI/state/ports/render/timer 扩展表）。
  手写声明与黑盒探针不再互相印证同一份可能出错的假设。
- **宿主流**：`clap/stream.h` 允许宿主限制单次读/写字节数；`state.rs` 循环推进，
  短读不当成 EOF、短写不丢尾部、零进度与负数判失败，并有 64 MiB 上限防止挂死。
  `scripts/clap/probe.c` 用每次 7 字节的假宿主实际复现这条路径。
- **每实例状态**：采样率、`clap.render` 模式与 transport 观察值从进程级 static 移到
  `Instance::audio`。同一宿主进程里两个实例（不同采样率 / 一个实时一个离线）不再
  互相覆盖；`process` 在未 `activate` / 未 `start_processing` / 并发进入时明确拒绝。
- **窗口与资源**：`clap.gui` 把宿主给的父窗口交给共享视图栈（`editor::gui::create_view`），
  子 HWND 与 WebView2 由 `gui/windows.rs` 创建 —— 与 VST3 的 `attached` 走同一个函数；
  Windows **安装器版**把 `frontend/` 与 `models.json` 装到
  `%ProgramData%\HiFiShifter\plugin-resources`：公共 CLAP 目录
  （`C:\Program Files\Common Files\CLAP`）是全机共享的插件目录，规范里只该出现
  `.clap` 文件本身，多一个通用名的兄弟目录既不符合布局约定，也和别人的插件混在一起。
  手动拷贝 / 便携包仍是模块同级的 `HiFiShifter-resources`（`ResourceLayout::Sibling`，
  自包含），运行时按「同级 → 全机共享」解析；安装器与自检都断言 `plugin.html` 落地。
  候选资格按完整资源根判定（`<root>/frontend/plugin.html`、`<root>/models/models.json`），
  不是把资源根误交给只接受前端目录的 `has_frontend_entry`；失败时错误列出每个候选及
  原因。NSIS 在 `SetShellVarContext all` 内把路径存进 `$HfsClapResDir` 一次，
  `SetOutPath`、`File` 与 `ClapResDir` 注册值共用这个变量（此前切回 current 后重新
  展开宏，注册成了不存在的 Roaming 路径）。此前只装 `.clap` 单文件，宿主扫描得到插件
  却只会给空白窗口。
  模块入口还会把解析到的 `frontend: <root>` 与 `models: <origin>` 写入日志。安装门禁在
  真实 NSIS 测试安装后用独立进程里的无窗口入口探针（`scripts/clap/windows/probe-entry.ps1`）
  调用 `clap_entry.init` 并断言日志没有 `models unavailable` / `plugin frontend assets missing`；
  `HFS_TEST_MODE` 写不了 ProgramData，门禁用 `HIFISHIFTER_PLUGIN_SHARED_RESOURCES`（仅接受
  绝对路径）把共享候选指向自己的资源目录，同时保持 `HIFISHIFTER_PLUGIN_EDITOR_ASSETS` 未设置。
- **日志落盘只有一套**：VST3 与 CLAP 共用 `hifishifter-plugin::diagnostics`
  （目录、行格式、会话头、8 MiB 轮转、级别、panic hook 全部来自
  `kernel::logfile`）。文件名是 `plugin-<format>-<host>.log`，例如
  `plugin-vst3-reaper.log` / `plugin-clap-reaper.log`：格式来自唯一的
  `set_log_tag` 登记点，新增格式自动适配。外壳只把日志额外转发给宿主的
  `clap.log`，不再自己装 logger、开文件或定级别。
- **editorRoute 是 `bound`，来源是直连**：前端的 `captureStore` 在路由为 `unbound` 时
  **完全跳过** `capture_status` 轮询（那本是"视图连不上处理器"的降频判据）。CLAP 的实例在
  `create_plugin` 时就已知归属，链路因此由 `EditorLink::for_owner` 直连
  （`RouteOrigin::Direct`）—— 不是 VST3 那种"等宿主握手 / 猜唯一实例"的兜底。
  能力位来自共享的 `bootstrap_capabilities`，与 VST3 逐字段同源。
- **音频输出接在共享渲染通路上**：`process` 只把 `clap_process_t` 翻译成 `AudioBlock` +
  `BlockContext`，其余（捕获观察、相位判定、门控、快照输出、离线降级）全部在
  `ExtensionOwner::process_audio` 里，与 VST3 同一个函数；渲染失败会写
  `[clap][render] render failed`，不会变成静默的"没声音"。端到端判据是**频率**而不是
  "有样本"：把捕获的 220 Hz 正弦整体抬高 12 个半音，渲染结果的主频必须变成 440 Hz。
- **WORLD 的 F0 估计器**：本仓库静态链接的 WORLD 里 `Harvest` 对任何输入都返回全 0，
  而"全 0 的 f0"会让声码器判定"没有有声音高"并**原样返回输入** —— 表现就是"曲线画满、
  声音没变"，且没有任何报错。因此默认改用 DIO + StoneMask，并在首选估计器产不出任何
  有声音高时自动换另一个再试一次（`vocode_one`）。`the_vocoder_actually_shifts_the_pitch`
  用 220→440 Hz 钉住这条。
- **SoundTouch 是运行期依赖**：模块用 `libloading` 按**本模块地址**反查装载路径加载
  `SoundTouchDLL.dll`，找不到就降级到静态链接的 Signalsmith。因此"宿主里放不放那份 DLL"
  只影响质量，不影响能否加载；`link /dump /dependents dist\HiFiShifter.clap` 里也不该出现
  `SoundTouchDLL`（它不再是链接期依赖）。CLAP 与 VST3/App 取**同一组默认 features**，
  编出同一份内核。
- **参数编辑器有一条真实的音高线**：`get_processor_params` 按算法给出参数描述符；
  `get_param_frames` / `set_param_frames` 读写时间线上的曲线（与 VST3 同一份
  `hifishifter_kernel::editor::params`）；音高**原线**来自共享的 FCPE/ONNX 分析
  （`editor::resources::initialize_models` 在模块入口登记模型，两个格式同一步）。
- **宿主调整窗口大小**：`clap.gui` 的 `adjust_size` 只把请求夹到合法区间后**原样放行**；
  `set_size` 直接调用共享视图的 `resize`。此前它无条件写回 960×640，于是窗口永远拖不动、
  WebView 也收不到尺寸变化。
- **传输由共享视图推送**：`EditorClient::push_transport` 每拍把宿主时钟读数作为事件推给
  页面（光标与捕获带右缘）；时间线的重取由 `plugin_get_apply_state.host_version` 的**前进**
  触发（CLAP 里它等于捕获存储的修订号）。缺了前一条，页面上的光标永远停在 0、带子右缘
  跟着冻住（"捕获在计时，界面什么都不动"）；缺了后一条，take 已经落盘、时间线却永远不重取
  （"捕获结束没有片段"）。
- **波形峰值只有一份实现**：源是 `capture://blake3:<hash>`，磁盘上没有文件；
  `get_waveform_mipmap_binary` / `batch_get_waveform_mipmap` 由共享会话按 `WFPK` v2 协议
  从捕获 PCM 编码（分块 min/max，三级除数 16/512/4096）并按源缓存 —— 与 VST3 同一个函数。
- **捕获运行时是共享的**：`recorder` / `sidecar` / `store` / `timeline` / `transport`
  从（当时的）VST3 crate 搬进 `backend/hifishifter-capture/`（纯机械搬迁 + 中性类型转换），VST3 与
  CLAP 两个外壳都只是它的适配层：VST3 把 `ProcessContext` 变成 `InputBlock`，CLAP 把
  `clap_event_transport_t` 变成同一个形状。因此 "CLAP 能录" 与 "VST3 能录" 是同一条
  代码路径 —— 不是一份为 CLAP 重写的简化版。
- **WebView2 用户数据目录**：profile 固定在
  `%LOCALAPPDATA%\HiFiShifter\webview\view-<pid>`（与 VST3 共用同一个共享视图栈；
  `hifishifter_kernel::config_location` 与 `app_paths` 由跨 crate 测试逐字比对）。它
  **绝不能**落在模块旁边：模块装在 `Program Files`，浏览器进程在那里无权建 `EBWebView`，
  宿主会弹出「Microsoft Edge 无法读取和写入其数据目录」而窗口一片空白（用户实测）。
  资源目录一旦混进 `webview/`，构建与自检脚本都会硬失败（运行期状态不进安装包）。
- **能力诚实性**：黑盒探针把 `clap.state` / `clap.render` / `clap.audio-ports` /
  `clap.timer-support` / `clap.gui` 必须存在、descriptor 声明 `ara:supported` 且
  不含 `ara:required`、entry ARA 工厂表与实例 ARA 扩展必须返回同一张可用接口都写成
  硬失败；REAPER 的私有草案 ID 则断成**必须缺席**（应答即崩宿主）；
  `verify.sh` 逐项断言探针输出。
  探针自身实现 `clap.log` 假宿主并断言收到日志、`clap.latency` / `clap.tail`
  必须返回 0。打印 "absent" 后照常返回成功的老判据不再成立。

REAPER 7.85 / Windows x64 的 CLAP 扫描、实例化与 Capture 形态已由隔离真机复测覆盖
（含音频 item 场景，退出码 0）；**CLAP ARA 在该宿主不可用**（上文勘误即取证与结论）。其余宿主
（Bitwig / Studio One / MultitrackStudio）与保存重开、WebView 编辑仍保持「未测」。

### CLAP ↔ VST3 覆盖对照（2026-11 全量审查 + 第二轮收敛）

同一份产品有两个外壳。下表把"每件事由谁实现"写成可核对的事实：**"共用"列写着同一份
类型/函数名的行，两个格式走的就是同一条代码路径**，而不是两份长得像的实现。

| 能力 | VST3 入口 | CLAP 入口 | 共用实现 |
| --- | --- | --- | --- |
| 模块加载 / 生命周期 | `InitDll` / `GetPluginFactory` / `ExitDll` | `clap_entry.init/deinit` + 工厂 | `ExtensionOwner` 的 `component_activated` / `processing_started` / `processing_stopped` / `processing_reset` / `component_terminated` |
| 模块卸载 | `ExitDll` → `shutdown_module` | `entry.deinit` → **同一个** `shutdown_module` | `editor::shutdown` + `slow_lane::wait_until_idle`（含窗口类注销与后台任务等待） |
| 每块音频：形状判定之前 | `IAudioProcessor::process` | `clap_plugin.process` | `ExtensionOwner::begin_process_block`（T23 收口 + 样本精度记账） |
| 每块音频：观察 | 同上 | 同上 | `ExtensionOwner::observe_input_block`（离线 pass 本地起点 → 捕获观察 → 宿主时钟采样） |
| 每块音频：输出仲裁 | 同上 | 同上 | `ExtensionOwner::render_block`（含 `HIFISHIFTER_BUFFER_AUDIT` 写满审计） |
| 每块音频：完整序列 | 同上 | 同上 | `ExtensionOwner::process_audio`（CLAP 调它；VST3 因输出形状有四种结局而逐步调用同一批方法） |
| 采样率接受域 | `setupProcessing` | `activate` | `render::extension::SUPPORTED_SAMPLE_RATE`（8 kHz..=384 kHz，同一个常量） |
| 离线意图 / 离线准备 | `setupProcessing(mode=2)` | `activate` + `clap.render.set` | `ExtensionOwner::setup_processing`（采样率 + 进程模式 + 离线准备） |
| 状态存档 | `getState` / `setState` | `clap.state` | `encode_state` / `restore_state` + `note_restore_failed`（失败在界面与诊断包里可见） |
| ARA 工厂 / 绑定 | `ARAVST3.h` 入口点 | `ARACLAP.h` 工厂 + 实例扩展 | `AraBinder`（角色校验、文档查找、幂等复位） |
| 编辑器视图 | `IPlugView` | `clap.gui` | `editor::gui::EditorView`（同一个 `create_view`） |
| 页面协议 / 命令分发 | `IPlugView` → `EditorClient` | `clap.gui` → **同一个** `EditorClient` | `EditorClient` + `commands::dispatch` + `EditorSession` |
| 设置 / 前端偏好 | `EditorClient` → `settings_store` | 同上 | `settings_store`（与独立 App 同一份配置文件） |
| 宿主主线程节拍 | REAPER `plugin_register("timer")` + `IPlugView` 回调 | `clap.timer-support` + `on_main_thread` + `clap.gui` 回调 | `editor::host_main_thread_tick` / `editor::pump_host_thread` |
| 叫醒宿主主线程 | 无对应能力（靠宿主 timer / `IPlugView` 回调） | `clap_host.request_callback` | `timer::request_main_thread`：没有 `clap.timer-support` 时由 `on_main_thread` 自挂节拍（先要一次、每次回调再要下一次） |
| 用户目录布局迁移 | 模块入口（日志之前） | 模块入口（**同一个顺序**） | `initialize_process_state`（同一个钩子函数指针） |
| 推理模型登记 / ARA 运行时 | 模块入口 | 模块入口 | `initialize_resources` + `runtime::runtime` |
| 诊断 / 日志 / 诊断包 | `diagnostics` + 命令 | 同一个 + `clap.log` 转发 | `diagnostics` + `plugin_diagnostics` + `audio_stats`（panic / 慢块 / 写满审计 / 精度） |
| 宿主原生编辑（写回 / 分割 / 剪贴板 / 撤销块 / folder） | REAPER 扩展 | **无** | 仅 VST3（CLAP 没有对应的宿主 API，能力位如实为 false） |
| 总线声道协商 | `setBusArrangements` 接受任意布局 | 固定立体声端口，由宿主适配 | **差异**：CLAP 的端口表是静态的（`clap.audio-ports`），宿主把单声道轨升混到立体声 |
| 每块音频：进程流 | `process_mode` | `clap.render` 模式 | `AudioBlock::mode` + `ProcessStream::from_mode`（外壳不再各传一份） |
| 每块音频：没有时间事实 | `process_context == nullptr` | `transport == nullptr` | `process_audio(block, None, precision)`：实时静音、离线 `NotReady` |
| 多输出总线 / 64-bit 宽度 | `audio_abi::validate` + `silence_unsupported_sample_size` | `output_layout_supported` + `silence_outputs` | 同一个结局：清零**全部**总线后报失败 |
| 编辑器链路心跳 | `EditController::new` → `register_heartbeat` | `EditorLink::for_owner` → 同一个 `register_heartbeat` | `live_links()` → `host_tick`（私有状态通知 / 宿主 Undo 收口） |
| 总线 / 端口名 | `BusInfo::name` | `clap_audio_port_info_t::name` | `hifishifter_plugin_core::MAIN_BUS_NAME` |
| 模块加载诊断 | `GetPluginFactory` / `InitDll` | `clap_entry.init` | `hifishifter_plugin::log_module_loaded` |
| 模块入口与导出表 | `hifishifter-vst3` 壳（恰好 3 个符号） | `hifishifter-clap` 壳（恰好 1 个符号） | 各壳自持入口；`clap_exports` 钉死 VST3 符号缺席、`vst3_exports` 钉死入口齐全 |

### 第二轮审查（2026-11 上旬）：又收敛掉的九处

第一轮把编辑器栈收成一份之后，逐行比对两个外壳的音频与生命周期路径，又找到九处
"VST3 有、CLAP 没有"的分叉。它们的共同形状是**共享层已经有一份正确实现，CLAP 只是
没有调用它**，所以症状都是"CLAP 上某个读数恒为 0 / 某个准备从来没发生"：

1. **离线 pass 从未开始**：`note_offline_block` 只由 VST3 调用，CLAP 传 `None`。
   后果是 `offline_pass_active()` 恒假 ⇒ 离线准备不要求用户曲线 ⇒ bounce 产物里是
   没处理的声音。现在它是 `observe_input_block` 的第一步，两个格式都走。
2. **进程模式恒为 0**：`setup_process_mode` 只由 VST3 的 `setupProcessing` 写。
   现在由 `setup_processing` 一处落定（CLAP 的 `activate` 与 `clap.render.set` 都调它）。
3. **样本精度从未记账**：CLAP 的 64-bit 分支只静音，不记 `note_precision` ⇒ 界面
   无法说清"为什么是静音"。现在在 `begin_process_block` 里，两个格式同一处。
4. **诊断读数永远报 0**：`audioPanicCount` / `audioSlowBlockCount` / 写满审计此前
   全部长在 `vst3.rs` 的私有 static 上，而诊断包直接读 `crate::vst3::…`。现在它们在
   `audio_stats` 里，两个外壳写同一组原子量，诊断包读共享层。
5. **`clap_host.request_callback` 从未被调用**：`on_main_thread` 因此永远不会被宿主
   调用。现在没有 `clap.timer-support` 的宿主走"自挂节拍"：`plugin.init` 先要一次，
   每次 `on_main_thread` 结束再要下一次（`timer::request_main_thread`）。
6. **模块入口顺序**：CLAP 此前先 `diagnostics::init()` 再 `initialize_process_state()`，
   而布局迁移的判据是"新旧根同时存在就绝不合并" —— 日志目录先建出来，旧目录就再也
   搬不过去。现在与 VST3 同序（资源根 → 进程状态 → 日志 → 模型）。
7. **编辑器尺寸策略**：VST3 的 `IPlugView::constrain` 用 640..=16384、CLAP 的
   `clap.gui.adjust_size` 用 720..=4096 × 480..=2400 —— 同一个用户拖同一个窗口，在
   两种外壳里得到不同的边界。现在只有一份 `editor::gui` 常量。
8. **离线 `NotReady` 的结果码**：VST3 回 `kResultFalse`（宿主据此知道这一帧不可用），
   CLAP 回 `CLAP_PROCESS_CONTINUE`（宿主把静音**当成产物**）。现在两个格式都报失败。
9. **节拍挂点与诊断探针**：CLAP 的 `clap.timer-support` 从 `activate` 挪到 `init`
   （编辑器可以在未激活实例上打开）；`HIFISHIFTER_NO_VIEW` / `HIFISHIFTER_NO_ARA` /
   `HIFISHIFTER_FIXED_SIZE` 三个现场探针在两个外壳上同名同义 —— 否则"CLAP 不冻结、
   VST3 冻结"这类结论无法排除"根本没建视图"。

两条**刻意保留**的差异：

1. **宿主原生编辑只有 VST3 有**。它不是"少写了一段"：REAPER 的原生扩展通过 VST3 的
   `IPlugFrame`/`plugin_register` 暴露，CLAP 侧没有等价接口。CLAP 的能力位
   （`clipWrite` / `split` / `itemClipboard` / `undoStack`）因此如实为 false，界面
   显示只读，而不是让用户点了再撞错误。
2. **CLAP 的端口表是静态立体声**。VST3 的 `setBusArrangements` 接受任意扬声器布局
   （拒绝会把插件踢出插槽）；CLAP 没有"协商"这一步，宿主看到的就是 2 声道端口并按自己
   的规则升混/降混。渲染面本来就只处理前两个声道（其余清零），所以两条路的**音频结果
   相同**，差别只在宿主侧的总线组织。

### 第三轮审查（2026-11-09）：再收敛掉的十二处

第二轮之后，两个外壳的"调用点"已经对齐，剩下的分叉在**数据形状**与**宿主能力映射**上：
同一个事实有两份类型、同一次失败只有一条通道看得见、同一个宿主动作在一种格式里没有
对应分支。逐项如下（前三条是结构性的，其余是"VST3 有、CLAP 没有"的具体缺口）：

1. **两个中性时间类型**。`hifishifter-plugin-core::format::TransportFrame` 与
   `hifishifter-plugin::block_context::BlockContext` 描述的是同一件事（一个块的时间
   事实），而前者只有 CLAP 一个消费者 —— CLAP 先造 `TransportFrame`，再在 `process`
   里转一次 `BlockContext`。于是"这一块在哪、在不在播"这条判断在两种格式里走的是两段
   代码（`playing: Option<bool>` 与 `bool` 的差别还让"宿主没给"无法表达）。现在
   `TransportFrame` / `frame_is_trustworthy` 已删除，CLAP 直接构造 `BlockContext`：
   渲染与捕获只认这一个类型。
2. **`process_audio` 的进程流有两个来源**。外壳传一个 `stream`，块里又带一个 `mode`；
   两者一旦不一致（未知模式、离线标记与块不同步），"这一块属于哪条流"就有两个答案。
   现在只读 `AudioBlock::mode`，未知模式按"不可观察"处理 —— 与 VST3 的
   `ProcessStream::from_mode(mode)?` 是同一条判据。
3. **"没有时间事实"被写成了"工程第 0 帧"**。CLAP 的 `transport` 允许为空，此前它被
   翻译成 `project_time_samples = 0` 的上下文 ⇒ 离线块会从快照开头取音频（数据正确性
   失败）。现在 `process_audio` 收 `Option<BlockContext>`：空 transport 与 VST3 的
   `process_context == nullptr` 走同一条路径（实时静音、离线 `NotReady`），也不再点亮
   `sawContext`。
4. **多输出总线会漏出宿主残留**。端口表只声明一条输出，但 CLAP 外壳只写第一条总线、
   其余原样留着宿主缓冲里的旧样本；VST3 对同一形状回 `UnsupportedFormat`。现在
   `output_layout_supported` 先判形状、`silence_outputs` 清零**全部**总线（两种宽度都
   清），再报 `CLAP_PROCESS_ERROR` —— 两个格式对同一个形状给出同一个结论。
5. **编辑器链路没进心跳表**。`EditorLink::for_owner`（CLAP 的直连链路）漏了
   `register_heartbeat`，于是 `live_links()` 里没有 CLAP 的视图：`host_tick`（私有状态
   通知、宿主 Undo 收口、`setDirty` 冲刷）与诊断包的 `editorRoutes` 都少一条。现在它与
   VST3 的 `EditController::new` 同一步登记。
6. **Wayland 上 CLAP 完全没有编辑器**。VST3 的 `isPlatformTypeSupported` 接受
   `WaylandSurfaceID` 并开一个自己的顶层窗口（`GuiFidelity::FloatingWindow`）；CLAP 的
   `clap.gui` 只认 `x11`，`wayland` 直接拒绝 ⇒ 同一个用户在 Wayland 桌面上用 CLAP 得到
   "这个插件没有界面"，用 VST3 却能用。现在 `window_api` 回答"接不接受 + 能不能嵌入"，
   `wayland` 走浮窗（`create_view(..., embedded = false, ...)`）。
7. **`set_size` 不打宿主节拍**。VST3 的 `IPlugView::onSize` / `onFocus` / `setFrame` 都会
   调 `host_tick`；CLAP 只 resize。浮窗形态下宿主不再回到视图定时器，这条回调就是唯一
   "宿主还活着"的证据 —— 少它等于让收尾工作只在 VST3 上发生。现在 `set_size` 补上
   `EditorView::host_tick()`。
8. **控制器通道的恢复失败不可见**。`IEditController::setState` 读不出来时只写一行日志，
   不记 `note_restore_failed` ⇒ 只走控制器通道的宿主永远看不到 `restore_unresolved`。
   现在两条通道（组件 / 控制器）都记同一个读数。
9. **模块加载没有记录**。CLAP 的 `entry.init` 一条日志都不打，"宿主只是扫描了我"与
   "宿主真的在用我"在日志里无法区分。现在两种格式共用 `log_module_loaded()`（WARN 级，
   默认级别可见）。
10. **总线名 / 端口名不一致**。VST3 写死单字符 `M`，CLAP 是空串 —— 宿主路由界面里是
    两个不同的名字。现在共用 `hifishifter_plugin_core::MAIN_BUS_NAME`。
11. **延迟 / 尾音的 panic 兜底值**。CLAP 回 `u32::MAX`（≈24 小时的补偿量，足以让宿主把
    整条轨道推到几乎无限远），VST3 回 `0`。现在两边都是 `0`。
12. **销毁之后仍可能收到 `on_main_thread`**。`clap_host.request_callback` 不可撤销：宿主
    排队的那一次回调可能在 `plugin.destroy` 之后才投递，而它带的是 `clap_plugin_t*`。
    此前头部随实例一起释放 ⇒ use-after-free（崩溃点在宿主里）。现在销毁只释放实例、
    把 `plugin_data` 置空并把头部留在 `RETIRED`（墓碑），迟到的回调读到空实例直接返回；
    墓碑在 `entry.deinit` 统一释放。

这一轮同样**没有**把两处刻意差异改成"看起来一致"：宿主原生编辑仍然只有 VST3（CLAP
没有等价接口），端口表仍然是静态立体声（宿主自己升混/降混）。
### ARA 发现表的工程证据

`backend/hifishifter-clap/tests/ara_discovery.rs` 用 `ara2-bridge-companion` 的
**真实** CLAP 类型钉住四件改错就要等到宿主里才暴露的事：

- `ARACLAP.h` 的四个扩展 ID（entry 工厂稳定/兼容、实例扩展稳定/兼容）与
  `ara:supported` 常量逐字一致，另单独钉死 REAPER 的私有草案 ID —— 且断言它
  **永远拿不到扩展表**（`the_reaper_legacy_id_is_never_answered`）；
- `ClapAraEntry::new` 能由 descriptor ID 构造出恰好一条工厂关联，
  `get_factory_count` / `get_ara_factory` / `get_plugin_id` 三个回调可用；
- 宿主侧 `ClapAraHostFactory::discover` 读回的 `plugin_id` 与 descriptor
  `com.hifishifter.clap` 逐字相同（ARA-over-CLAP 的配对键）；
- 未接绑定器的实例对全部 ARA ID 如实返回 null。

companion 的 `clap` feature 只挂在 `[dev-dependencies]`：它是纯 checked-in 声明，
不需要 ARA/VST3/AudioUnit SDK，也不进产品依赖图。共享 ARA 运行时与
`AraBinder` 绑定已在产品代码中，REAPER 7.85 真机握手与授权 PCM 已通过；
其余宿主的读 region / 渲染 / 存读编辑仍待逐个验收。


### 契约层的依赖边界

`hifishifter-plugin-core` 只持有纯数据契约（组件 state、资源根、日志文件名、FFI panic
守卫），产品依赖只有 `log`。**中性块类型不在这里**：`BlockContext`（时间事实）与
`AudioBlock`（样本面）的消费方是渲染与捕获，两者都在 `hifishifter-plugin` —— 放进 core
只会让"一个块"出现第二份描述（那正是本轮删掉的 `TransportFrame`）。两条容易回退的
归属规则：

- `fade`（校验 `hifishifter_kernel::fade_curves` 的形状接受域）与
  `host_identity`（Windows ToolHelp 进程探测 / 宿主名证据链）住在 `hifishifter-plugin`
  （共享实现层）——它们被两种格式的路径共同消费；core 曾把它们连同 WebView2 /
  Windows API / ONNX / SoundTouch 一起机械复制进来，结果一个只做字节转发的 CLAP
  外壳也要链接整个推理内核。**VST3 专属的东西只有两处**：ABI 词汇（`vst3_abi`，
  被 REAPER 原生扩展等共享代码消费而被迫留在共享层，见其模块文档）与壳体本身
  （`backend/hifishifter-vst3/`）。
- 格式 crate 不得因为「core 有了」就继承宿主专属依赖。新增格式时先问"这个模块是否
  被至少一个非 VST3 格式消费"，答不出就归 `hifishifter-vst3` 壳。
  `no_tauri_in_dependency_tree.rs`（含 `hifishifter-vst3`）与
  `format_feature_boundary.rs` 是这条边界的判据。

---

## 4. 可选的跨宿主增强

**剪贴板**可以换成 ARA 原生的实现（源 id + modification + region 属性 + 私有参数块），
比 RPP chunk 更可移植，能在 REAPER ↔ Cubase 之间工作。列为可选增强，未实现。

---

## 5. 各宿主可达性预期（验收用，不是承诺）

| 宿主 | ARA2 | 可达 |
|---|---|---|
| Studio One / Cubase / Nuendo / Samplitude / Sequoia / Pyramix / Sonar | 是 | 读 + 渲染 + 调音；**不可写**、无 take、无 folder、无宿主撤销栈 |
| Logic Pro（10.8+，ARA 面较薄） | 是 | 读 + 渲染 |
| WaveLab / Acoustica | 是 | 读 + 渲染；transport 可能缺席 |
| **ACID Pro（11.0.2.21 实测）** | **否（§5.1）** | 普通插入 FX：捕获工作流完整可用 |
| Sound Forge / 其它 VEGAS 家族壳宿主 | 预期否（同族桥） | 普通插入 FX |

原表中 Sound Forge 的 ARA2「是」从未验收过；它与 ACID Pro 共用同一 VST 桥
（`sfvstwrap`），按 §5.1 的同一条拒绝路径预期一致，故移出 ARA2 行。

**没有任何一家暴露 `GetMediaItemInfo_Value`。** 所以产品必须在原生扩展调用全部为 0 时
依然完整。

### 5.1 ACID Pro 11：宿主桥在加载前拒绝 ARA 插件（2026-11 实测）

**症状**：扫描、列表、供应商页一切正常；把 "HiFiShifter (VST3)" 添加到轨道 FX 弹
「添加轨道插件时发生错误。错误 0x8004e204（消息缺失）——插件加载失败。
未成功加载任何插件」。

**证据链**（对应 `hide_ara_entry_points` 的注释，这里只列现场可复核的事实）：

1. 错误码 `0x8004E204` 的立即数只出现在家族桥 `sfvstwrap.dll` / `sfvstserver.exe`
   （各 3 处）；「消息缺失」是错误表查无此码时的兜底格式串，不是错误语义。
2. 添加失败时**插件模块从未被加载**：引擎日志零会话、shim 的 OutputDebugString
   零输出、也没有 `sfvstserver.exe` / `audio_plugin_server_x64.exe` 被拉起 ——
   拒绝发生在 `sfvstwrap`（宿主进程内）读自家运行时缓存时。
3. 该路径先打开 boost::interprocess 共享内存 `plugin_finder_shared_memory`，该映射
   在 ACID Pro 11 里不存在（添加尝试前后与期间共 1.8 秒 ~4878 万次
   `OpenFileMappingW` 竞速捕获 0 次）。
4. 与插件内容无关：改缓存记录里的版本字段（0→1）错误原样复现；把缓存记录改成
   `isAra="0"` 后同一插件立即正常加载。
5. ACID Pro 11 自带的 ARA 插件（Melodyne、acidFX MorphPad）由主程序的定制集成类
   承载（RTTI：`MelodynePluginView` / `FXPadPluginView`），不走这条通用桥路径；
   官方口径中 ACID 的 ARA2 即 Melodyne 集成。

**对策**：`hifishifter_plugin::host_identity::hide_ara_entry_points()` 对 VEGAS
家族（`is_vegas_family`）让组件的 queryInterface 不应答 ARA 入口点 → 扫描器记
`isAra="0"` → 插件以普通插入 FX 加载（捕获工作流完整）。`HIFISHIFTER_FORCE_ARA=1`
是逃生门；`HIFISHIFTER_NO_ARA=1` 仍是全局探针。

---

## 6. 代码索引

| 面 | 文件 |
|---|---|
| 后端选择器 | `backend/hifishifter-plugin/src/host/adapter.rs` |
| ARA-only 后端 | `backend/hifishifter-plugin/src/host/ara_only.rs` |
| 原生适配器（当前 = REAPER） | `backend/hifishifter-plugin/src/host/reaper/` |
| 身份 / 能力词汇表 | `backend/hifishifter-kernel/src/editor/host.rs` |
| 丢失字段登记 | `backend/hifishifter-plugin/src/ara/mapping.rs`（`LOST_FIELDS`） |
| 渲染事实 | `backend/hifishifter-plugin/src/host/geometry.rs` |
| CLAP 外壳 | `backend/hifishifter-clap/` |
| VST3 外壳 | `backend/hifishifter-vst3/`（模块入口、工厂/组件/处理器、IPlugView、IConnectionPoint、ARA COM 入口） |
| VST3 ABI 词汇 | `backend/hifishifter-plugin/src/vst3_abi.rs` |

---

## 10. 宿主线程边界：能力可以缺，锁不能等

前九节回答"哪个宿主能做哪件事"。这一节回答另一个方向的问题：**插件在宿主的线程上
被调用时，允许做什么。**

四条入口都在宿主 UI 线程上（WebView2 消息回调、`IPlugView` 回调、
`plugin_register("timer")` 的节拍、ARA 模型回调）。宿主在这些调用返回之前**不泵
消息**，而 WebView2 的同步投递正靠它泵 —— 所以一次"等锁"可以变成一次互相等待。
不变量与落地规则见 [`docs/thread-model.md`](thread-model.md) 第 9 节，这里只列三条
与本文件直接相关的推论：

1. **能力位与线程无关。** "这个宿主没有 clip 剪贴板 API" 是能力问题，用
   `HostCapabilities` 表达；"这条命令不能在宿主线程上等锁"是线程问题，用
   `host::thread_mark` 表达。把两者混成一个"不支持"会让用户以为换个宿主就能用。
2. **回执必须能在宿主不泵的情况下送达。** 一条丢掉的回执 = 前端那个 `invoke` 挂到
   30 s 超时，并一直占着在途预算（32 条用满之后本视图拒绝一切后续命令）。所以出站
   分类里 `Reply` 永不合并、永不丢弃（见 `editor/gui/outbound.rs`）。
3. **ARA 心跳有预算。** `notifyModelUpdates` 是宿主空闲时唯一保证到达的入口，而它
   顺手做的三件事（全量重映射 / 经宿主读整段音源 / 逐条回推）代价都不可控。
   `HFS_NOTIFY_BUDGET_MS` 是"这一次调用最多占住宿主多久"的上界；超了就把剩下的留给
   下一次心跳。
4. **读宿主音源这件事搬不到别的线程。** `retry_failed_source_read` 的第二个参数是
   `HostContentScope<'_, '_>` —— 那个 scope 由宿主在**它自己的回调里**给出，离开回调即失效
   （见 `ara/model.rs`）。所以"把重试交给 worker"不是一个省事的实现选择，而是一句对宿主
   API 的误解：没有 scope 就取不到 `IAudioSourceContentReader`。这条重试因此留在
   `notifyModelUpdates` 里，用 `HFS_SOURCE_RETRY_MS`（默认 1 s）限流、用心跳预算封顶。
