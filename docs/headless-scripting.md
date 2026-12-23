# hifs 脚本指南：单文件处理与安全变量

本指南写给写脚本的人：怎样用 `hifs process` 把任意一个音频文件做一次编辑并导出，怎样用 `vars` 让配方随输入时长变化。字段真值仍以 `hifs describe`、`hifs describe --operation <KIND>` 与 `hifs tool schema <NAME>` 为准；本指南只讲入口选择与编排。装了 `hifs` 的机器可以直接运行 `hifs guide scripting` 阅读同一份正文。

## 什么时候用哪个入口

| 场景 | 入口 | 说明 |
| --- | --- | --- |
| 已有 `.hshp` 工程，精确编辑 | `hifs edit` / `hifs render` | 现有行为，不动 |
| 多个独立音频/工程，批处理 | `hifs batch` | 多作业、报告、并行、`--check` 预演 |
| 单个音频 → 一次编辑 → 新音频 | `hifs process` | 一个 `hifs-process/1` 配方，内部编译成 one-job batch |
| 查字段、操作、工具 schema | `hifs describe` | 唯一 schema 真值 |

`hifs process` 不是第二套变换或渲染实现：它把配方编译成内存中的 one-job `hifs-headless-batch/1`，依次执行 `hfs_edit` → `hfs_wait_ready` → `hfs_export_audio`，与 `hifs batch` 共用同一个执行层。

## 从任意音频开始：checklist

1. `hifs probe <INPUT>` 读输入头：`duration_sec`、`sample_rate`、`channels`。
2. 写一份 `hifs-process/1` 配方（见下面的完整示例）。
3. `hifs process <INPUT> --output <OUTPUT> --recipe <FILE> --check` 预演：读 `result.resolved_vars`、`result.preflight.verdict` 与 `result.errors[]`。`hifs process` 编译出的 `hfs_wait_ready` 是显式假设、`hfs_export_audio` 由同一导出规划器检查，所以最小配方通常为 `passed` / `execute`。
4. 执行 `hifs process <INPUT> --output <OUTPUT> --recipe <FILE>`：成功看外层 `ok`。
5. 检查 `result.output.clipped` 与 `result.output.peak`（以及 `result.output.peak_guard`）。

```text synopsis
hifs process <INPUT> --output <OUTPUT> --recipe <FILE> [--check]
```

- `INPUT` 是音频路径；相对路径按 `--workspace` 解析（默认当前目录），进程内转成绝对路径。
- `--output` 必须与输入不同（拒绝原地覆盖）；格式可由扩展名推断。
- `--recipe` 是 `hifs-process/1` JSON 文件；`-` 从 stdin 读。
- `--check` 只读预演：不创建工程、临时文件或输出；仍校验输入头、配方、变量、可模拟的 `hfs_edit` 操作与 `hfs_export_audio` 导出规划（不写盘、不建目录）。
- `--overwrite` 是全局单门：输出已存在时默认拒绝（`MCP_OVERWRITE_DENIED`）。
- `--workspace` / `--allow-read` / `--allow-write` / `--isolated` / `--lang` / `--log-*` 照常生效。

## 完整示例：拉平到 C4 并加颤音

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

```json illustrative
{
  "schema": "hifs-process/1",
  "name": "flatten-c4-vibrato",
  "track": { "name": "Voice", "compose_enabled": true, "volume": 0.7 },
  "vars": [
    { "name": "vib_rate", "value": 5.5 },
    { "name": "vib_depth", "expr": "clamp(input.duration_sec * 0.12, 0.08, 0.45)" },
    { "name": "vib_fade", "expr": "min(0.045, input.duration_sec * 0.12)" },
    { "name": "vib_start", "expr": "min(vars.vib_fade, input.duration_sec * 0.20)" },
    { "name": "vib_end", "expr": "max(vars.vib_start, input.duration_sec * 0.80)" }
  ],
  "operations": [
    {
      "kind": "transform_curve", "track_id": "main", "param": "pitch",
      "start_sec": 0, "end_sec": "{{input.duration_sec}}",
      "transform": { "mode": "flatten_to_note", "target_midi": 60 },
      "include_unvoiced": true
    },
    {
      "kind": "transform_curve", "track_id": "main", "param": "pitch",
      "start_sec": "{{vars.vib_start}}", "end_sec": "{{vars.vib_end}}",
      "transform": {
        "mode": "vibrato", "rate_hz": "{{vars.vib_rate}}",
        "depth": "{{vars.vib_depth}}",
        "attack_sec": "{{vars.vib_fade}}", "release_sec": "{{vars.vib_fade}}",
        "phase_deg": 90
      },
      "include_unvoiced": true
    }
  ],
  "output": { "format": "wav" }
}
```

> `track.volume: 0.7` 来自会话样本的实测选择，不是默认值。要覆盖“任意音频”，用 `output.peak_guard_dbfs`（例如 `-1.0`）：它在混音完成后按实测峰值做一次线性衰减，只衰减不提升；回执在 `result.output.peak_guard`。没有使用护栏时，脚本必须检查 `result.output.clipped`。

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

## 包装脚本

Windows `.bat`（`%~dp0` 是脚本目录）：

```bat illustrative
@echo off
setlocal
if "%~1"=="" exit /b 2
set "RECIPE=%~dp0flatten-c4-vibrato.hifs.json"
if "%~2"=="" (set "OUT=%~dpn1_C4_vib.wav") else (set "OUT=%~2")
hifs process "%~1" --output "%OUT%" --recipe "%RECIPE%"
exit /b %errorlevel%
```

PowerShell：

```powershell illustrative
param([Parameter(Mandatory = $true)][string]$InputFile, [string]$OutputFile)
if (-not $OutputFile) { $OutputFile = [IO.Path]::ChangeExtension($InputFile, '.c4v.wav') }
hifs process $InputFile --output $OutputFile --recipe (Join-Path $PSScriptRoot 'flatten-c4-vibrato.hifs.json')
```

bash：

```bash illustrative
#!/usr/bin/env bash
set -euo pipefail
input="${1:?usage: flatten-c4-vibrato.sh INPUT [OUTPUT]}"
output="${2:-${input%.*}_C4_vib.wav}"
hifs process "$input" --output "$output" --recipe "$(dirname "$0")/flatten-c4-vibrato.hifs.json"
```

## vars：安全数值表达式

`hifs-headless-batch/1` 的每个 job 可以带可选 `vars` 数组；`hifs-process/1` 在顶层使用同一形状：

```json illustrative
{
  "schema": "hifs-headless-batch/1",
  "jobs": [{
    "id": "short",
    "input_audio": "D:/in/clip.wav",
    "vars": [
      { "name": "vib_depth", "expr": "clamp(input.duration_sec * 0.12, 0.08, 0.45)" }
    ],
    "steps": [{
      "tool": "hfs_edit",
      "arguments": {
        "operations": [{
          "kind": "transform_curve", "track_id": "voice", "param": "pitch",
          "start_sec": 0, "end_sec": "{{input.duration_sec}}",
          "transform": { "mode": "vibrato", "rate_hz": 5.5, "depth": "{{vars.vib_depth}}" }
        }]
      }
    }]
  }]
}
```

语法：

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
- `vars` 是有序数组；每个元素必须且只能有 `value` 或 `expr` 之一。`value` 是 JSON 标量（number / string / boolean）。
- 在 `input_audio` 的头信息读出之后、第一步骤开始之前求值一次；同一 job 内所有步骤共享结果。
- 后续表达式用 `vars.<name>` 引用前面已定义的变量；不允许前向引用。
- 步骤参数用 `{{vars.<name>}}` 引用；整串占位符保留 JSON 类型（与 `{{input.*}}` 一致），嵌入字符串时转成文本。
- 表达式只能读 `input.*`、`job.*`、`workspace`、`vars.*`；不能读 `save_as` 结果。
- 名字只允许 `[A-Za-z_][A-Za-z0-9_]*`，同一 job 内必须唯一。
- `min` / `max` 至少 1 个数字；`clamp(x, lo, hi)` 要求 `lo <= hi`；`if(cond, a, b)` 的 `cond` 必须是布尔。
- 所有算术用 f64，结果必须是有限值；除零、`NaN`、无穷、类型不匹配都是求值错误，不做隐式字符串转数字。
- `round(x)` 采用 Rust `f64::round` 语义（半值远离零），不接受第二参数。
- 不支持数组、对象、索引、成员访问、变量赋值、循环、函数定义或任何宿主访问。
- 上限：每个 job 最多 256 个变量、单表达式最多 4 KiB、AST 深度最多 32。

`hifs batch --check` 在读取 input 头后求值 `vars`；成功时结果在每个 job 的 `resolved_vars` 中（`hifs process --check` 同时把同一对象放在 `result.vars` 与 `result.resolved_vars`）。只依赖 `input.*` / `job.*` / `workspace` / 前序 `vars` 的表达式在 `--check` 中必须是确定值，不应报 `incomplete`。执行路径和 check 路径共用同一个求值函数。

| `code` / `details.reason` | 触发 |
| --- | --- |
| `INVALID_ARGUMENT` / `batch_var_syntax` | 表达式语法错误；`details.offset` 给字节偏移 |
| `INVALID_ARGUMENT` / `batch_var_unknown` | 未知变量或函数 |
| `INVALID_ARGUMENT` / `batch_var_type` | 运算数类型不匹配 |
| `INVALID_ARGUMENT` / `batch_var_eval` | 除零、`NaN`、无穷、`clamp` 区间非法 |
| `INVALID_ARGUMENT` / `batch_var_duplicate` | 变量重名或非法名字 |
| `INVALID_ARGUMENT` / `batch_var_limit` | 超过变量数、表达式长度或 AST 深度上限 |

`details` 统一包含 `job_index`、`field`（JSON Pointer）、`expression`、`variable`（如有）、`offset`（语法错误时）与 `remedies`。运行时缺少步骤占位符仍用现有的 `BATCH_VARIABLE_UNRESOLVED`。

## 常见故障

- **PATH 没刷新**：安装器已写入 Machine PATH，但安装前启动的终端看不到。重开终端；脚本可用 `where hifs`（Windows）或 `command -v hifs`（bash）先检查，再回退到绝对路径。
- **`MCP_OVERWRITE_DENIED` / `details.reason: target_exists`**：输出已存在。换一个输出路径，或加全局 `--overwrite`。
- **`--check` 的 `incomplete`**：`hifs process --check` 会规划 `hfs_export_audio` 并把 `hfs_wait_ready` 记为显式假设，所以最小配方通常返回 `passed` / `execute`。只有真正未规划的步骤（如 `hfs_render_preview`）才会得到 `PREFLIGHT_INCOMPLETE`、`result.preflight.verdict: "incomplete"`、`action: "execute_and_verify"`，退出码 4。这不是失败：读 `result.preflight`、`result.errors[]` 与 `result.preflight.unverified_steps[]`；执行后按清单逐项核对，不要把它当作 `passed`。`passed` 也只表示每一步都得到了同一规划器的计划（含 `assumed` 步骤），不代表运行时不会失败。
- **输出削波**：读 `result.output.clipped` 与 `result.output.peak`。`hifs process` 在 `output.clipped > 0` 时在信封 `warnings[]` 中给 `OUTPUT_CLIPPED`（不升级为失败）。可以在配方里设 `output.peak_guard_dbfs`（`-60.0..=0.0`）做一次线性衰减，并读 `result.output.peak_guard`（`target_dbfs` / `peak_before_dbfs` / `peak_after_dbfs` / `applied_gain_db` / `clipped_after`）。
- **表达式失败**：先看 `details.reason` 的 `batch_var_*`，再按 `details.field` 的 JSON Pointer 找配方字段；`details.remedies` 给出可执行修复。
- **配方字段拼错**：未知字段会以 `INVALID_ARGUMENT` / `recipe_invalid` 返回，`details.field` 是 JSON Pointer。

## 相关入口

- 完整 CLI 手册：`hifs guide cli`（`docs/headless-cli.md`）。
- 通用 Agent 协议：`hifs guide agent`。
- 单条命令的 schema 与示例：`hifs describe --operation <KIND>`、`hifs tool schema hfs_export_audio`。
