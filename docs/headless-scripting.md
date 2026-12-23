# hifs 脚本指南：模板、单文件处理与安全变量

本指南写给写脚本的人：怎样用内置模板直接处理一个音频文件，怎样把模板展开成自己的 `hifs-process/1` 配方，以及怎样用 `vars` 让配方随输入时长变化。字段真值仍以 `hifs describe`、`hifs describe --operation <KIND>` 与 `hifs tool schema <NAME>` 为准；本指南只讲入口选择与编排。装了 `hifs` 的机器可以直接运行 `hifs guide scripting` 阅读同一份正文。

## 1. 一分钟：不写 JSON 也能处理

先看有哪些模板：

```text execute
hifs recipe list
```

查看一个模板的参数和它渲染出的完整配方：

```text execute
hifs recipe show flatten-to-note --set target_midi=62
```

直接处理一个音频文件。`--template` 选择一个内置模板，`--set` 只覆盖模板声明的输入；不传 `--set` 时使用默认值：

```text model-required
hifs process D:/in/voice.wav --output D:/work/flatten-out/voice-c4.wav --template flatten-to-note --set target_midi=62 --check
hifs process D:/in/voice.wav --output D:/work/flatten-out/voice-c4.wav --template flatten-to-note --set target_midi=62
```

`--check` 的语义、退出码、外层 `hifs-headless/1` 信封与 `--recipe` 完全一致：只读预演，不创建工程、临时文件或输出。成功时 `result.template` 记录模板 ID 和全部生效输入，`result.vars` 记录求值后的变量。先看 `result.preflight.verdict` 与 `result.preflight.action`，再决定是否执行。

## 2. 内置配方

| ID | 作用 |
| --- | --- |
| `flatten-to-note` | 把整段音高拉平到目标 MIDI 音高，默认 C4 |
| `vibrato` | 在现有音高曲线上叠加正弦颤音 |
| `flatten-to-note-vibrato` | 先拉平，再加颤音；完整单文件工作流 |
| `pitch-shift` | 整段移调，保留旋律形状 |
| `parallel-harmony` | 主轨 + 一条固定音程的平行和声，混成一个输出 |

模板只是 `hifs-process/1` 的数据外壳：渲染后仍是一份普通配方，再走现有 `ProcessRecipe` 解析、预检与编译，没有第二套执行路径，也没有模板 DSL。模板的标题、摘要与输入说明随 `--lang` 切换；模板 ID、输入名与 JSON 字段名不翻译。

模板源文件是 `hifs-recipe-template/1` JSON：`id`（稳定的小写 kebab-case）、`title_key` / `summary_key`（`cli_i18n` 消息键）、可选 `requires`、`inputs[]`（`name` / `type` / `default` / 可选 `min` / `max` / `unit` / `description_key`）与完整的 `recipe`（`hifs-process/1`）。未知字段一律拒绝；模板输入名不得与 `recipe.vars` 冲突。

常用输入：`target_midi`（0..127）、`rate_hz`（0.1..30）、`depth`（0..12 半音）、`fade_sec`（0..10 秒）、`semitones`（-24..24）、`harmony_volume`（0..1）。所有内置模板默认 `output.peak_guard_dbfs: -1.0`，输出格式由 `--output` 的扩展名推断。

## 3. 从模板生成自己的配方

把模板渲染成普通 JSON 文件，之后可以任意编辑 `operations`、`vars`、`output`，再走回 `--recipe` 高级入口：

```text execute
hifs recipe new flatten-to-note flatten-to-note.hifs.json --set target_midi=62
```

```text model-required
hifs process D:/in/voice.wav --output D:/work/flatten-out/voice-c4.wav --recipe flatten-to-note.hifs.json --check
```

`hifs recipe new` 默认写当前目录的 `<ID>.hifs.json`，也可以给 `[PATH]`；它生成的是输入文件，所以相对路径按当前目录解析，不按 `--workspace`。已存在文件默认拒绝，需全局 `--overwrite`。`hifs recipe list/show/new` 都不加载模型、不触碰音频、不创建临时工程。

`hifs-process/1` 的字段：

| 字段 | 必填 | 语义 |
| --- | :---: | --- |
| `schema` | 是 | 固定 `hifs-process/1` |
| `name` | 否 | scratch 工程名；默认取输入文件 stem |
| `track` | 否 | 自动创建的主轨：`name`（默认 `Main`）、`compose_enabled`（默认 true）、`volume`（默认 1.0） |
| `vars` | 否 | 与 `hifs batch` 相同的表达式变量数组（见下文） |
| `operations` | 是 | 与 `hfs_edit.operations` 同构；`track_id: "main"` 指自动创建的主轨 |
| `output` | 否 | 导出设置，字段同 `hfs_export_audio`；`start_sec` 默认 0，`end_sec` 默认输入时长 |

`main` 只是该配方内自动创建主轨的请求内 `client_id` 别名，不改变 `hfs_edit` 的跨请求 id 规则。配方还可以用 `create_track` 创建更多轨，但不要与 `main` 冲突。未知字段、错误类型、未解析占位符都是 `INVALID_ARGUMENT`，`details.field` 给 JSON Pointer。

最小可执行配方（不依赖模型；`compose_enabled: false`）：

```json fixture
{
  "schema": "hifs-process/1",
  "name": "simple-process",
  "track": { "name": "Main", "compose_enabled": false },
  "operations": [],
  "output": { "format": "wav" }
}
```

```text execute
hifs process D:/in/voice.wav --output D:/work/flatten-out/simple-process.wav --recipe process-recipe.json
hifs probe D:/work/flatten-out/simple-process.wav
```

## 4. `vars`：只写必要的变量

第一次写 `vars` 时，先判断你属于下面哪一种情况：

| 情况 | 写法 | 例子 |
| --- | --- | --- |
| 固定值 | `value` | `{ "name": "fade", "value": 0.045 }` |
| 模板输入 | 模板已经把它变成 `vars` 字面量，配方里用 `{{vars.<name>}}` | `{{vars.target_midi}}` |
| 随输入变化 | `expr`，只读 `input.*`、`job.*`、`workspace` 和前序 `vars.*` | `min(vars.fade, input.duration_sec * 0.20)` |

```json illustrative
{
  "vars": [
    { "name": "fade", "value": 0.045 },
    { "name": "vib_fade", "expr": "min(vars.fade, input.duration_sec * 0.20)" },
    { "name": "vib_start", "expr": "min(vars.vib_fade, input.duration_sec * 0.20)" },
    { "name": "vib_end", "expr": "max(vars.vib_start, input.duration_sec * 0.80)" }
  ]
}
```

- `vars` 是有序数组；每个元素必须且只能有 `value` 或 `expr` 之一。
- 在 `input_audio` 的头信息读出之后、第一步骤开始之前求值一次；同一 job 内所有步骤共享结果。
- 后续表达式用 `vars.<name>` 引用前面已定义的变量；不允许前向引用。
- 步骤参数用 `{{vars.<name>}}` 引用；整串占位符保留 JSON 类型，嵌入字符串时转成文本。
- 名字只允许 `[A-Za-z_][A-Za-z0-9_]*`，同一 job 内必须唯一。
- `hifs process --check` 会在 `result.vars` 与 `result.resolved_vars` 中给出求值结果；`result.template.inputs` 是模板输入的生效值。

## 5. 常用公式

| 目的 | 可直接复制的表达式 | 说明 |
| --- | --- | --- |
| 按输入时长缩放 | `input.duration_sec * 0.12` | 把秒数按比例换算成参数 |
| 限制上下界 | `clamp(input.duration_sec * 0.12, 0.08, 0.45)` | 短素材和长素材都落在合理范围 |
| 取 20%–80% 区间 | `min(vars.fade, input.duration_sec * 0.20)` / `max(vars.start, input.duration_sec * 0.80)` | 颤音避开开头和结尾 |
| 按淡入淡出生成 start/end | `start = min(vars.fade_sec, input.duration_sec * 0.20)`；`end = max(vars.start, input.duration_sec * 0.80)` | 先定义 `fade_sec`，再定义 `start` 和 `end` |
| 保护短素材 | `min(vars.fade_sec, input.duration_sec * 0.20)` | 素材短于淡入淡出时自动缩短 |

## 6. 包装脚本

需要自定义时才写 `--recipe`；常见处理直接用 `--template`：

Windows `.bat`（`%~dp0` 是脚本目录）：

```bat illustrative
@echo off
setlocal
if "%~1"=="" exit /b 2
if "%~2"=="" (set "OUT=%~dpn1_C4.wav") else (set "OUT=%~2")
hifs process "%~1" --output "%OUT%" --template flatten-to-note --set target_midi=62
exit /b %errorlevel%
```

PowerShell：

```powershell illustrative
param([Parameter(Mandatory = $true)][string]$InputFile, [string]$OutputFile)
if (-not $OutputFile) { $OutputFile = [IO.Path]::ChangeExtension($InputFile, '.c4.wav') }
hifs process $InputFile --output $OutputFile --template flatten-to-note --set target_midi=62
```

bash：

```bash illustrative
#!/usr/bin/env bash
set -euo pipefail
input="${1:?usage: flatten-to-note.sh INPUT [OUTPUT]}"
output="${2:-${input%.*}_C4.wav}"
hifs process "$input" --output "$output" --template flatten-to-note --set target_midi=62
```

## 7. 批量导出

批量导出不属于 `hifs process`：不要给单文件入口加目录模式，也不要在脚本里逐文件循环调用 `hifs process`（每次进程都会重新加载模型）。目录模式属于 `hifs batch`，所有 job 在同一个进程内共享模型会话与渲染缓存：

```text synopsis
hifs batch --from-dir <DIR> --output-dir <DIR> --template <ID> [--set NAME=VALUE]... [--recursive] [--format wav] [--jobs N] [--fail-fast] [--report FILE] [--check]
```

```text model-required
hifs batch --from-dir D:/in --output-dir D:/work/flatten-out --template flatten-to-note --set target_midi=62 --check
```

- 默认只扫描 `--from-dir` 第一层的支持音频文件；`--recursive` 递归并保留相对目录结构。目录为空时返回 `INVALID_ARGUMENT` / `details.reason: "batch_input_empty"`。
- 输出目录下按相对路径生成 `<stem>.<ext>`，默认 `--format wav`；已有输出默认拒绝，需全局 `--overwrite`。
- job id 是输入文件相对 `--from-dir` 的 POSIX 路径（含扩展名）；`--report` / `--jobs` / `--fail-fast` / `--check` 语义与清单模式相同。
- `hifs batch <MANIFEST>` 仍保留；`<MANIFEST>` 与 `--from-dir` 二选一。

## 8. 常见故障

| 现象 | 处理 |
| --- | --- |
| 模板不存在 | `INVALID_ARGUMENT` / `details.reason: "template_unknown"`；`details.available` 列出全部模板 ID，或先跑 `hifs recipe list` |
| 输入名不存在 | `details.reason: "template_input_unknown"`；`details.available` 列出该模板的输入名，或跑 `hifs recipe show <ID>` |
| 输入越界或类型不对 | 看 `template_input_range` / `template_input_type` 的 `min` / `max` / `expected` / `actual` |
| `--check` 的 `incomplete` | 读 `result.preflight.action` 与 `unverified_steps`；这不是失败，按清单执行后核对 |
| 输出削波 | 读 `result.output.clipped` 与 `result.output.peak`；可设 `output.peak_guard_dbfs`（-60.0..=0.0），回执在 `result.output.peak_guard` |
| 表达式失败 | 看 `details.reason` 的 `batch_var_*` 与 `details.field` 的 JSON Pointer；`details.remedies` 给可执行修复 |
| 配方字段拼错 | 未知字段会以 `INVALID_ARGUMENT` / `recipe_invalid` 返回，`details.field` 是 JSON Pointer |
| PATH 没刷新 | 重开终端；脚本可用 `where hifs`（Windows）或 `command -v hifs`（bash）先检查 |

## 9. 语法与错误参考

`hifs-headless-batch/1` 的每个 job 可以带可选 `vars` 数组；`hifs-process/1` 在顶层使用同一形状：

```text illustrative
expr := literal | var | '(' expr ')' | ('-' | '!') expr
      | expr ('+' | '-' | '*' | '/' | '%') expr
      | expr ('==' | '!=' | '<' | '<=' | '>' | '>=') expr
      | expr ('&&' | '||') expr
      | fn '(' expr (',' expr)* ')'
var  := input.<field> | job.id | job.index | workspace | vars.<name>
fn   := min | max | clamp | abs | floor | ceil | round | if
```

- `input.*` 可取 `path`、`duration_sec`、`sample_rate`、`channels`、`stem`；`job.*` 可取 `id`、`index`。
- `min` / `max` 至少 1 个数字；`clamp(x, lo, hi)` 要求 `lo <= hi`；`if(cond, a, b)` 的 `cond` 必须是布尔。
- 所有算术用 f64，结果必须是有限值；除零、`NaN`、无穷、类型不匹配都是求值错误，不做隐式字符串转数字。
- `round(x)` 采用 Rust `f64::round` 语义（半值远离零），不接受第二参数。
- 不支持数组、对象、索引、成员访问、变量赋值、循环、函数定义或任何宿主访问。
- 上限：每个 job 最多 256 个变量、单表达式最多 4 KiB、AST 深度最多 32。

| `code` / `details.reason` | 触发 |
| --- | --- |
| `INVALID_ARGUMENT` / `batch_var_syntax` | 表达式语法错误；`details.offset` 给字节偏移 |
| `INVALID_ARGUMENT` / `batch_var_unknown` | 未知变量或函数 |
| `INVALID_ARGUMENT` / `batch_var_type` | 运算数类型不匹配 |
| `INVALID_ARGUMENT` / `batch_var_eval` | 除零、`NaN`、无穷、`clamp` 区间非法 |
| `INVALID_ARGUMENT` / `batch_var_duplicate` | 变量重名或非法名字 |
| `INVALID_ARGUMENT` / `batch_var_limit` | 超过变量数、表达式长度或 AST 深度上限 |

`details` 统一包含 `job_index`、`field`（JSON Pointer）、`expression`、`variable`（如有）、`offset`（语法错误时）与 `remedies`。运行时缺少步骤占位符仍用现有的 `BATCH_VARIABLE_UNRESOLVED`。

## 相关入口

- 完整 CLI 手册：`hifs guide cli`（`docs/headless-cli.md`）。
- 通用 Agent 协议：`hifs guide agent`。
- 单条命令的 schema 与示例：`hifs describe --operation <KIND>`、`hifs tool schema hfs_export_audio`。
