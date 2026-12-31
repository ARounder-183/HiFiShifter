# 测试流程与本地快速回路

本文记录**测试为什么慢**、哪些是结构性的、以及本地应该怎么跑。它不重复
`docs/ci.md` 的流水线说明：CI 只构建产物，测试的判据在
`scripts/checks/run-rust-gates.ps1` 与 `scripts/checks/run-frontend-gates.sh`。

## 1. 结论（2026-12 实测）

工具调用慢**不是**因为单个测试慢。一次改动的墙钟由三段组成：

| 段 | 典型值 | 占比 | 原因 |
| --- | --- | --- | --- |
| 编译（增量关） | 48–90 s | ~50% | `CARGO_INCREMENTAL=0` 让每个改动重编整个 crate 与全部下游 |
| 编译（增量开） | 11–14 s | ~15% | 只重编受影响的 crate |
| 测试执行（kernel） | 24 s | ~25% | 1 315 个用例，单核串行也只有 24 s |
| 测试执行（plugin） | 88 s | ~50% | 6 个 `editor::session` 用例占 59 s，它们各自跑真实的 WORLD/HiFiGAN |
| 测试执行（frontend） | ~145 s | — | 7 257 个用例；`isolate: false` 已经把环境启动压到最低 |

真正的浪费只有两处：

1. **增量编译被关掉**。本地辅助脚本里的 `set CARGO_INCREMENTAL=0` 是历史遗留；
   它让"改一行 → 跑测试"从 12 s 变成 50 s 以上。CI 是干净构建，不需要这个开关。
2. **单包串行跑整套插件测试**。`run-rust-gates.ps1` 的全量路径早就按进程分片，
   但 `-Package hifishifter-plugin` 仍走一条串行命令，等于把 59 s 的 6 个用例
   排在关键路径上。

**不是**问题的：

- 测试数量：kernel 1 315 个用例总共 24 s，平均 18 ms。
- `opt-level`：把自家 crate 提到 `-O2` 只让 kernel 套件从 24.5 s 降到 16.7 s，
  却让冷编译从 48 s 涨到 137 s（插件冷编译 55 s → 355 s）。在"编译占一半"的
  现实下这是净亏损；不要为了测试执行速度改 profile。
- 前端 `isolate`：仓库已经用 `src/test/isolation.ts` 显式重建隔离并关掉
  worker-per-file，继续加并发只会把 jsdom 启动成本换回来。

## 2. 本地快速回路

```powershell
# 只改内核：约 12 s 增量编译 + 24 s 测试
pwsh scripts/checks/run-rust-gates.ps1 -Only test -Package hifishifter-kernel

# 只改插件：进程分片，墙钟由最慢的一条决定（约 20–35 s），不是 88 s
pwsh scripts/checks/run-rust-gates.ps1 -Only test -Package hifishifter-plugin

# 只改剪贴板解析：秒级
pwsh scripts/checks/run-rust-gates.ps1 -Only test -Package hifishifter-clipboard

# 只改 App（src-tauri）
pwsh scripts/checks/run-rust-gates.ps1 -Only test -Package HiFiShifter

# 全量闸门（fmt + clippy + 全部测试）
pwsh scripts/checks/run-rust-gates.ps1
```

## 3. 为什么插件测试必须进程隔离

`--test-threads=4` 实测会红 8 个用例，`--test-threads=8` 会挂死。原因不是
断言写得松，而是这些用例共享进程级状态：

- 模型会话（ORT 的 DirectML/CPU 会话）与预热队列；
- 参数权威的全局缓存/代次；
- 日志限流器与前端偏好存储。

进程隔离是唯一稳定的并行单位。`run-rust-gates.ps1` 的 `Get-PluginShardFilters`
把 6 个重用例各自放进一个进程，其余用例共享一个 fallback 进程；这套划分同时
是本地与 CI 的判据。

**不要**为了"跑得快"把 `--test-threads` 调大：它会把"偶发红"变成"经常红"，
而红的都不是产品缺陷。

## 4. 插件测试的 6 个重用例

| 用例 | 串行耗时 | 在等什么 |
| --- | --- | --- |
| `task34_tail_and_shared_undo_save_restore_both_world_tracks_without_gui` | 18 s | 三次冷恢复，每次都要真实 WORLD + HiFiGAN 预热 |
| `two_long_tracks_update_atomically_with_old_ready_audio_inside_pcm_budget` | 16 s | 两条长轨的整段合成与 PCM 预算 |
| `automatic_world_pitch_changes_real_pcm_without_manual_submit` | 7 s | 自动写回后的真实渲染 |
| `cached_other_track_pitch_applies_after_selection_without_reload_or_parameter_polling` | 7 s | 缓存轨切换 + 参数轮询 |
| `early_pitch_waits_for_analysis_and_applies_without_ui_polling` | 6 s | 分析完成到自动应用的时序 |
| `same_host_source_identity_changed_pcm_invalidates_original_pitch_without_reload` | 6 s | 源内容换代后的缓存失效 |

它们慢是**因为真的在跑 DSP**，不是空转。把它们合并或 mock 掉等于删掉整条
"分析 → 写回 → 渲染"的回归；分片是唯一不削弱判据的加速方式。

## 5. 排障顺序

1. 先看是不是**编译**慢：`cargo test -p <crate> --no-run` 的墙钟。
   若是，检查 `CARGO_INCREMENTAL`、`CARGO_PROFILE_*_DEBUG`（应为 0）与
   `target/` 所在磁盘的剩余空间。
2. 再看是不是**某条用例**慢：用 `--test-threads=1 --format=pretty` 观察
   "test ... ok" 行的到达间隔（libtest 的 `--report-time` 在 stable 上不可用）。
3. 最后看是不是**进程被遗留**：`Get-CimInstance Win32_Process` 里找仍在跑的
   `hifishifter_*` 测试二进制；一次被 kill 的 cargo 可能留下子进程，后续运行
   会与它抢 CPU/模型文件。
