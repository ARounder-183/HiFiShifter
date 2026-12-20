# HiFiShifter 无头命令行（Headless CLI / `hfs`）

无头命令行把 HiFiShifter 的离线内核、MCP 工具契约与编辑规划器原样搬进一个无窗口进程：`hfs` 命令行、`hfs batch` 批处理、`hfs mcp` MCP 服务共享同一套 `hifishifter-editor-service` 执行层与 `hifishifter-mcp-contract` 词表。

## 安装位置

`hfs` 随安装包分发，不需要单独下载。各安装器都把「Headless CLI（hfs）」做成了**可选组件，默认勾选**：

- Windows x64：`<安装目录>\bin\hfs.exe`。安装器的 Headless CLI 组件会把 `hfs.exe` 和它需要的 `vslib_x64.dll`、`SoundTouchDLL.dll`、`DirectML.dll` 一起放进 `bin\`；便携 zip 也是 `HiFiShifter\bin\hfs.exe`。把 `<安装目录>\bin` 加入 PATH 即可在终端里用 `hfs`——这个目录里只有 CLI，不要把安装根目录加进 PATH。`bin\` 里另有 `hifishifter-hfs.cmd` 作为无歧义别名。
- Windows arm64：App-only 安装器同样提供可选的 Headless CLI（默认勾选；Tauri 模板没有组件页，改为安装前以默认 Yes 的确认框询问），安装到 `<安装目录>\bin\hfs.exe`。
- macOS：安装器的 Headless CLI 组件会在 `/usr/local/bin/hifishifter-hfs` 放一个启动脚本，调用 App 内的 `HiFiShifter.app/Contents/MacOS/hfs`。
- Linux：deb/rpm 的独立 `hifishifter-hfs` 包（`hifishifter` 的推荐依赖，默认会装）提供 `/usr/bin/hifishifter-hfs`；AppImage 内为 `usr/bin/hifishifter-hfs`；便携包安装到 `~/.local/bin/hifishifter-hfs`（安装时用 `--components` 可去掉 `hfs`）。

Linux 的命令名是 `hifishifter-hfs` 而不是 `hfs`：Debian/Ubuntu 的 `hfsutils` 包拥有 `/usr/bin/hfs`，同名会让包无法安装。Windows 的 `bin\hifishifter-hfs.cmd` 与 macOS 的 `hifishifter-hfs` 是与之一致的无歧义入口。

模型与 App 共用同一份（共享模型库或 App 自带的 `models/`）。`--models-dir` / `HIFISHIFTER_MODELS_DIR` 可显式覆盖；
`hfs describe --check` 会报告当前解析到的模型目录与来源。

从源码构建：`cargo build -p hifishifter-headless`（默认启用 `onnx`；Windows x64 安装包另带 `vslib`）。

## 入口

```text
hfs validate D:/work/song.hshp --check-media
hfs query    D:/work/song.hshp --kind timeline
hfs edit     D:/work/song.hshp --request edit.json --save-as D:/work/song-fixed.hshp
hfs render   D:/work/song-fixed.hshp --tracks all --output D:/out/song.wav
hfs batch    D:/work/flatten.json --jobs 2
hfs mcp      --stdio --project D:/work/song.hshp --allow-edit --workspace D:/work/out
```

- `hfs describe`：机器可读能力清单（工具、47 种 `hfs_edit` 操作、18 种 `hfs_query` 类型、错误码、限制与 Schema 哈希）。
- `hfs validate <PROJECT>`：只读结构/媒体校验，`findings[]` 稳定排序；有 error 时 exit 3。
- `hfs query <PROJECT>` / `hfs edit <PROJECT>` / `hfs render <PROJECT>`：`hfs_query` / `hfs_edit` / `hfs_export_audio` 的快捷入口。
- `hfs project new <PATH>`：新建空白 `.hshp`，可选 `--name`、`--bpm`、`--project-sec`、`--base-scale`、`--beats-per-bar`。
- `hfs batch <MANIFEST>`：多作业批处理（见下）。
- `hfs verify <REPORT>`：核对报告里每个输出文件的 `bytes` / `sha256`（`--deep` 再核对 WAV 头）。
- `hfs tool list | schema <NAME> | call <NAME>`：全量 26 个共享工具的逃生口。
- `hfs guide [TOPIC]`：打印内嵌指南（含 `headless` topic）。
- `hfs mcp --stdio`：与 App MCP 同名同参的 MCP 服务（`surface: "headless"`）。

`hfs edit` 三种输入：`--request <FILE>`（完整 `EditRequest`）、`--operations <FILE>`（只给 operations 数组，CLI 补 `idempotency_key`）或 `--request -` 从 stdin 读。`--expected-revision`、`--idempotency-key`、`--label` 只补请求中缺失的字段（请求里已有的值优先）。`--dry-run` 在草稿上预检不提交；`--save` / `--save-as` 保存；`--prepare auto|never` 控制分析前置。`hfs edit` 与 MCP 的 `hfs_edit` 一样要求 `expected_revision` 或 `expected_scope`（批处理作业里才自动补当前 revision）。

所有 CLI 命令的 stdout 只有一个 JSON 信封（`schema: "hfs-headless/1"`，`hfs guide` 与 `hfs mcp` 除外）。失败信封带 `code`（沿用 `McpErrorCode`）、`message`、`details`；退出码只是粗分类：0 成功、1 运行时失败、3 validate 有错、4 前置条件冲突、5 找不到对象/媒体、6 批处理部分失败、7 该 surface 不支持、8 内部错误。

## 修订号（revision）

无头命令行使用**内容派生**的修订号，跨进程稳定：

```text
hfs1:<16 位十六进制>
```

它由 `timeline_edit_fingerprint` 与会话设置摘要共同派生。`hfs query` 返回的 `revision` 可直接作为下一次 `hfs edit` 的 `expected_revision`。它与 App MCP 的 `instance:...` 修订号互不通用。

## 批处理 `hfs batch`

清单 schema 为 `hfs-headless-batch/1`：

```json
{
  "schema": "hfs-headless-batch/1",
  "workspace": "D:/work/flatten-out",
  "defaults": { "overwrite": false, "sample_rate": 44100 },
  "jobs": [
    {
      "id": "clip-01",
      "project": { "kind": "scratch", "name": "clip-01" },
      "input_audio": "D:/in/clip-01.wav",
      "steps": [
        {
          "tool": "hfs_edit",
          "save_as": "edit",
          "arguments": {
            "idempotency_key": "clip-01-edit",
            "operations": [
              { "kind": "create_track", "client_id": "voice", "name": "Voice" },
              { "kind": "patch_track", "track_id": "voice", "patch": { "compose_enabled": true, "algorithm": "nsf_hifigan_onnx" } },
              { "kind": "import_clip", "client_id": "clip", "track_id": "voice", "path": "{{input.path}}", "start_sec": 0 },
              { "kind": "transform_curve", "track_id": "voice", "param": "pitch", "start_sec": 0, "end_sec": "{{input.duration_sec}}", "transform": { "mode": "flatten_to_note", "target_midi": 60 } }
            ]
          }
        },
        { "tool": "hfs_export_audio", "arguments": { "track_ids": "{{edit.created_track_ids}}", "start_sec": 0, "end_sec": "{{input.duration_sec}}", "output_path": "clip-01-C4.wav", "format": "wav" } }
      ]
    }
  ]
}
```

- `jobs[].project`：`{"kind":"scratch","name":"..."}` 或 `{"kind":"open","path":"..."}`。
- `jobs[].input_audio`：读音频头后提供 `{{input.path}}`、`{{input.duration_sec}}`、`{{input.sample_rate}}`、`{{input.channels}}`、`{{input.stem}}`。
- `steps[].tool` 是共享的 `hfs_*` 工具名，`arguments` 与 MCP 参数对象同构；`save_as` 把结果绑定到变量供后续步骤使用（`{{变量名.字段}}`）。
- `hfs_edit` 里的 `client_id` 只在本次请求内是别名，提交后返回 `created_ids`（`client_id` → 实际 id）与 `created_track_ids` / `created_clip_ids`；跨步骤引用要用 `save_as` 绑定的值，例如 `track_ids: "{{edit.created_track_ids}}"`。
- `hfs_export_audio.output_path` 等路径字段可以相对 `workspace` 写，runner 会转成绝对路径。
- 整串占位符保留 JSON 类型；字符串内插为文本；无法解析 → `BATCH_VARIABLE_UNRESOLVED`。
- 批处理中的 `hfs_edit` 若省略 `expected_revision`，runner 用本步开始时的当前修订号补齐。
- 默认一个 job 失败不影响其他 job；`--fail-fast` 立即停止；部分失败 exit 6。
- 报告 `hfs-headless-report/1` 写到 stdout，`--report <PATH>` 另存；每个输出带 `path`/`bytes`/`sha256`。

## MCP：`hfs mcp --stdio`

`hfs mcp --stdio [--project PATH] [--allow-edit] [--allow-overwrite] [--workspace DIR] [--allow-read DIR] [--allow-write DIR]`

- 默认只读；`--allow-edit` 打开 `edit_project`，`--allow-overwrite` 打开 `allow_overwrite`。
- `hfs_get_context.surface == "headless"`，target 为 `headless:active`（`kind: "headless-project"`）。
- 工具名、参数 Schema、错误码与 App MCP 完全一致（含新增的 `hfs_validate`）。
- `hfs_transport` 与 `hfs_editor_view` 返回 `MCP_HOST_CAPABILITY_UNAVAILABLE`（`details.surface == "headless"`）。
- `hfs_wait_ready` 的 `pitch_analysis` 同步完成（`ensure_ready`），`gui_view` 目标不支持。
- `hfs_get_context.headless` 提供 `project_path` / `session_id` / `temp_dir` / `prepare: "sync"`。

## 安全与默认值

- CLI 单次命令是用户显式动作：输入工程目录与输出目录会加入本次会话的授权根。
- MCP 服务默认只读，写根来自 `--workspace` / `--allow-write`。
- 默认拒绝覆盖已有文件（`--overwrite` 或请求内 `overwrite: true` 才允许）；永不覆盖当前工程文件（除显式保存）与源媒体。
- 无头命令行不读写 App 的 `-UNDO` 伴生文件；撤销/重做仅在进程内（`hfs_history`）有效。
- `--isolated` 忽略用户 `UiSettings`，使用代码默认值（可复现 CI）。
- 模型路径是进程级配置（`--models-dir` / `HIFISHIFTER_MODELS_DIR`）；换模型请换进程。
