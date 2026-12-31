# Static gates: the set of cross-file conventions that compile nothing, touch no network,
# and finish in tens of seconds.
#
# Breaking any one of them raises no error; it only shows up for users as "FFI crashed the
# host", "the log is empty", "controls do not respond to clicks", or "the version displays
# wrong". They must run on every PR and must have exactly one entry point — these three
# used to live in three separate workflows, and one of them got missed before (see the
# history comments in vst3.yml).
#
#   .\scripts\checks\run-static-gates.ps1
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
Set-Location $root

function Invoke-Gate([string]$name, [scriptblock]$body) {
    Write-Host "== $name" -ForegroundColor Cyan
    & $body
    if ($LASTEXITCODE) { throw "$name failed (exit $LASTEXITCODE)" }
}

# Every extern "system" entry point the host calls must carry its own panic guard
# (a panic crossing the FFI boundary = abort = DAW crash). Discipline: docs/thread-model.md.
Invoke-Gate 'FFI panic-guard gate' { python scripts/checks/check-ffi-guards.py }

# Host enumeration must be total: the UI inventory walks a live host project, and any
# read can fail mid-walk (the host revokes sample access or reassigns regions while we
# look). A bare `takes[bound_index]` on the resulting empty table panicked 40 times in
# 136 s of the reference session, each panic truncating a whole enumeration half-way.
Invoke-Gate 'Host enumeration indexing gate' { python scripts/checks/check-host-enumeration-indexing.py }
# REAPER builds one ARA instance per playback region, so the reference session ran 53 of
# them. When every instance drove the 20 ms transport tick, each visit landed just past the
# 500 ms foreground-resume threshold: about 100 "the view timer resumed" events per second,
# each one clearing the document-wide inventory sample time and re-enumerating the project.
# Nothing about that is a compile error -- it just looks like "the host freezes when I paste".
Invoke-Gate 'Heartbeat single-leader gate' { python scripts/checks/check-heartbeat-single-leader.py }

# The parameter editor's clip pitch reference line has two ways to disappear for good, and
# both compile: a curve that could not be built yet (cold content cache) is still recorded as
# sent, or the incremental geometry path never pushes the curves it invalidated. The reference
# session had 54 clips stuck in the first state and four "reference line is stale" events.
Invoke-Gate 'Clip pitch emit gate' { python scripts/checks/check-clip-pitch-emit.py }

# A static track parameter (breath_enabled / synth_mode / the effect gates) is a track
# *setting*, not a curve: it does not live on the frame grid. The display composition used
# to rebuild the whole parameter state from the analysis baseline and finish with
# "..Default::default()" -- which erased the switch on every commit, so the breath / tension
# / growl curves were stripped by the separation gate and three parameters did nothing at
# all. Four places have to agree and none of them is a compile error.
Invoke-Gate 'Effect params survive compose gate' { python scripts/checks/check-effect-params-survive-compose.py }

# Rate-limited logging allows only Warn / Error. Info/Debug under a limiter becomes a silent
# black hole at the default log level: the code looks like it emits diagnostics but prints none.
Invoke-Gate 'Log level gate' { python scripts/checks/check-log-levels.py }

# A host undo block may only be closed through `HostUndo::close_block`, and that exit
# must flush `setDirty` first. The host decides at `Undo_EndBlock2` whether to record our
# component state, and the only thing it consults is that flag. Field session E4: 19
# minutes, zero setDirty calls -- every undo point was created without our state. Moving
# the flush back out of the close path raises no error; it just silently returns to
# "Ctrl+Z does nothing", which is why this is a gate and not a test.
Invoke-Gate 'Undo block close gate' { python scripts/checks/check-undo-block-close.py }

# The user-data digest must not see `revision` (we bump it ourselves on every merge, so
# the digest would never match and one Ctrl+Z would run 52 full merges instead of one).
Invoke-Gate 'User-data digest gate' { python scripts/checks/check-digest-fields.py }

# `model_settled` answers one question and has exactly three writers. A fourth ad-hoc
# `store(false)` -- the one that fires on a temporary PCM revocation -- turns a finished
# render into `Conflict: host model changed` (code 17) and the waveform and audio both
# disappear. Nothing about that is a compile error.
Invoke-Gate 'Model-settled writer gate' { python scripts/checks/check-ready-writers.py }

# The audio callback must not log: the logger takes a process-wide mutex and formats a
# string, and on the realtime thread an unpredictable block is a click. A rate limiter does
# not help -- the cost is the lock, not the volume. One documented exception (the two
# feed-transition lines) is pinned by count, so a third line there fails.
Invoke-Gate 'Audio-thread logging gate' { python scripts/checks/check-audio-thread-logging.py }
# The timeline assembly has two inputs (the ARA region table and the host item inventory)
# and decides whether to re-run by comparing the *pair of generation counters* it consumed
# last time. Writing one input without bumping its generation and marking the assembly dirty
# compiles fine and produces a self-locking loop: a region table rebuilt under an unchanged
# item inventory never reaches the clips, the placeholder counts as "waiting for host audio",
# and that count pushes the readout back to "waiting" -- which looks exactly like "the host
# has not delivered anything yet".
Invoke-Gate 'Assembly input writer gate' { python scripts/checks/check-assembly-input-writer.py }

# The parameter window key must carry the parameter revision: the original-pitch line is
# assembled from the current clip layout, so "same window" does not mean "same array".
Invoke-Gate 'Param fetch key gate' { python scripts/checks/check-param-fetch-key.py }

# Four-tier log verbosity: bans regressions of legacy env vars / production console.* / stale default-level comments.
Invoke-Gate 'Log verbosity gate' { python scripts/checks/check-log-verbosity.py }

# The frontend invoke.ts switch is the full set of method names the frontend can send. If any
# one of them is dispatched by neither backend, the symptom is "the control is clickable but
# nothing happens" — silent failure, with no compile error.
Invoke-Gate 'Command gating gate' { python scripts/checks/check-command-gating.py }

# A command name that exists is not enough: the named arguments must match too.
# The field logs had 92 + 21 `set_gain_preview` failures from an enum-level serde
# rename that did not rename struct-variant fields, and no gate could see it.
Invoke-Gate 'Command argument gate' { python scripts/checks/check-command-args.py }

# Every system Save As / Open dialog must carry the type filters from the word list. A missing
# one does not error: the type dropdown goes empty and the user can save a .zip diagnostic
# bundle as .txt (has happened in practice).
Invoke-Gate 'Dialog filter gate' { python scripts/checks/check-dialog-filters.py }

# Version number, installer text, model manifest, license manifest, installer form: all
# conventions where "one missing spot errors nothing".
Invoke-Gate 'Product consistency gate' { & (Join-Path $PSScriptRoot 'check-product-consistency.ps1') }

# Every model in resources/models/models.json must be listed in tauri.conf.json's
# bundle.resources. A manifest entry with no bundle entry ships in no artefact at all and
# the runtime only logs "model not found" -- which is how the NSF-HiFiGAN vocoder
# went missing from every build, leaving the default pitch algorithm unable to synthesise.
Invoke-Gate 'Model bundle gate' { python scripts/checks/check-model-bundle.py }

# Dot-sourced env scripts may only touch $env:*. Real incident: a `foreach ($root in ...)`
# in msvc-env.ps1 overwrote the build script's `$root` (repo root) with the Visual Studio
# install directory, and the build failed at "backend\src-tauri\resources\models\models.json
# not found".
Invoke-Gate 'Env script scope gate' { & (Join-Path $PSScriptRoot 'check-env-scripts.ps1') }

# Truncated UTF-8 bytes inside source comments trip no compiler, but they turn the (Chinese)
# comments into mojibake and then ride along in every diff. Third-party trees keep their
# upstream's original encoding and are out of scope for this gate.
Invoke-Gate 'Source UTF-8 gate' { python scripts/checks/check-utf8.py }

# SoundTouch build generator and cache self-healing.
Invoke-Gate 'SoundTouch generator gate' { python scripts/checks/check-soundtouch-generator.py }

# Tauri validates bundle.resources while the app crate's build script runs, so a resource that the
# target does not produce kills the compile with a message that names neither the file nor the
# platform ("ERROR: AppDir not found" is all CI shows). Architecture-scoped config files keep the
# declaration honest; this gate keeps them honest and referenced.
Invoke-Gate 'Bundle resource gate' { python scripts/checks/check-tauri-resources.py }

# The user-facing MCP docs bundle is a product resource, not a Tauri-only declaration: Windows
# x86_64 and Linux .deb/.rpm reassemble the App payload by hand, and every such path used to drop
# docs/skills/schemas silently. This gate keeps the manifest, Tauri config and every packager in
# lockstep and checks that artifact-level assertions still exist.
Invoke-Gate 'MCP docs bundle gate' { python scripts/checks/check-mcp-docs-bundle.py }

# The same discipline for every other CMake consumer in the build: one environment, one
# generator, and a cache recorded under another one is deleted instead of fatal. Without it,
# "the build works on my machine" depends on whether ninja happens to be on PATH.
Invoke-Gate 'Native toolchain gate' { & (Join-Path $PSScriptRoot 'check-native-toolchain.ps1') }

# Test names in the skip manifest must still resolve against the Rust sources.
Invoke-Gate 'Test skip gate' { python scripts/checks/check-test-skips.py }

# The mobile adaptation's central rule: cfg(target_os) is allowed in exactly one
# directory (backend/src-tauri/src/platform/). A stray one raises no error on the
# developer's machine; it only shows up as an unrelated failure when somebody
# builds for a target they are not on.
Invoke-Gate 'Platform boundary gate' { python scripts/checks/check-platform-boundary.py }

# And its frontend counterpart: the application form has one answer (appForm).
# A second answer (window width / user agent / pointer media query) is right on
# the developer's device and wrong on somebody else's.
#
# [Why there is no separate "mobile bundle size" gate] frontend/scripts/check-bundle-size.mjs
# already pins the first-paint chunk and the CSS total, and the mobile budget is
# the same budget -- a second file would be a second source of truth for one
# number. Run it with "npm run check:bundle" after a build.
Invoke-Gate 'Mobile form gate' { python scripts/checks/check-mobile-form-gate.py }

# Every timeline payload must come from AppState::timeline_payload so it carries a
# monotonic revision. A payload built with a bare tl.to_payload() compiles, runs, and
# silently drops the frontend back onto the legacy single-slot requestId arbitration --
# where two different actions invalidate each other ("I split it and it did not split").
# Only reproducible under latency, so it needs a machine to remember it.
Invoke-Gate 'Timeline payload gate' { python scripts/checks/check-timeline-payload-gate.py }

# A synchronous Tauri command runs inline on the thread that pumps the window message
# loop, so O(clips) or O(notes) work there *is* a frozen window -- and the log stops
# too, because the thread that writes it is the one that is busy. That is exactly what
# Alt+Slip on a 115 second MIDI take looked like: no crash, no panic, no last line.
# Nothing about it is a compile error, so it needs a machine to remember it.
Invoke-Gate 'Main thread work gate' { python scripts/checks/check-main-thread-work.py }

# And the layer that made the phone unusable: both canvases must be able to answer
# "is this input a finger?". Zero occurrences of "touch" in either canvas directory
# is what "scrolling is unusable on the phone" looked like in the source.
Invoke-Gate 'Touch coverage gate' { python scripts/checks/check-touch-coverage.py }

# 参数曲线的每一次逐帧写入都必须落在一次宿主撤销组里。漏掉组不会报错：写库成功、
# 画面也对，只是宿主的撤销栈里一次拖动变成几十步（Ctrl+Z 要按几十次），或者整批
# 写入根本不进栈（Ctrl+Z 撤掉的是上一次操作）。两个入口（setParamFrames /
# restoreParamFrames）散落在多个文件里，人眼很难一直看住。
Invoke-Gate 'Param undo group coverage gate' { python scripts/checks/check-undo-group-coverage.py }

# REAPER has two gain knobs per clip -- the item D_VOL and the active take D_VOL -- and
# they sit one word apart in every payload. A bare `gain` names neither: the kernel read
# it as the take layer while the UI wrote it as the item layer, so a +12 dB knob came
# back as -12 dB and both layers ended up wrong. Every one of those mistakes compiles.
# The gate also holds the command boundary (take_gain <-> takeGain) and refuses a
# ClipStatePatch literal that kept the old field name -- that one is a compile error
# only when the crate holding it is built, and src-tauri is not in the fast test loop.
Invoke-Gate 'Gain layer gate' { python scripts/checks/check-gain-layers.py }
Invoke-Gate 'Gain audition gate' { python scripts/checks/check-gain-audition.py }

# The cross-platform workflow builds six legs, and two of them failed for naming/wiring
# reasons that no compiler can see: the Linux arm64 leg was called `linux-arm64` while the
# packager names the tarball `linux-aarch64` (upload matched nothing), and the Windows arm64
# leg builds through tauri-action, which never imported the MSVC environment (no nmake).
Invoke-Gate 'CI artifact name gate' { python scripts/checks/check-ci-artifact-names.py }

# The macOS release leg builds both architectures and ships one package. Its failure modes are
# all "green but wrong": --target on the cargo side of the `--` boundary builds the host
# architecture, a missing HFS_PLATFORM_ARCH names the artifact after the host, and a missing arch
# assertion lets an arm64-only package through. Only the last one is visible on a Mac, and only
# if someone runs it there.
Invoke-Gate 'macOS universal gate' { python scripts/checks/check-macos-universal.py }

# The macOS download is a wizard now: a product archive with a choices page, four localized
# welcome / read-me / conclusion pages, and a second archive that removes everything. Every
# part of that fails as "green but wrong" -- a pkg-ref naming a file package.sh never writes,
# a .lproj folder spelled with the ISO tag Installer does not look for, an uninstaller that
# removes paths the app does not use and keeps the ones it does. Only a Mac can run the round
# trip (the workflow does); this gate proves the wiring and the generated layout.
Invoke-Gate 'macOS pkg wizard gate' { python scripts/checks/check-macos-pkg.py }

# The Linux download is four native packages plus a portable bundle now. Every failure here is
# "green but wrong" -- a package that writes outside the paths the app resolves, an rpm that
# inherited Debian library names, a portable installer that grew a dialog backend again, an
# upload glob that still looks for the retired .run. The workflow installs and purges the real
# .deb/.rpm on Ubuntu and Fedora; this gate proves the wiring on every platform.
Invoke-Gate 'Linux packages gate' { python scripts/checks/check-linux-packages.py }

# vslib is a **link-time** dependency (a #[link] directive, not a dlopen) and its import
# library is x64 machine code. Every cfg that decides "the backend exists" must therefore name
# target_arch = "x86_64"; lib.rs used to gate only on target_os = "windows" while the module
# importing it also required the architecture, so Windows ARM64 compiled everything and then
# died at the last link with "LNK1181: cannot open input file 'vslib_x64.lib'" (run 46016687058).
# The same run also showed why the app must forward its features instead of inheriting the
# kernel's defaults: --no-default-features --features onnx only silenced the app's vslib.
Invoke-Gate 'vslib architecture gate' { python scripts/checks/check-vslib-arch-gate.py }

# The host calls us synchronously on its own UI thread, and the WebView2 delivery we wait
# on only advances while that thread pumps. A handler that takes the session's timeline
# lock therefore waits for the actor, while the actor's post waits for the host to pump:
# the field symptom is "REAPER stopped responding" plus a red BackendInvokeError strip,
# and neither is a compile error. The gate also pins the ARA callbacks, which run on the
# host's model thread for the same reason.
# WP-6 / WP-12: host callbacks may only read atomics, enqueue work and touch small
# snapshots. A blocking document.transaction lock, a workspace projection or a whole
# EditState clone on the ARA callback thread is the "paste 54 items -> frozen host"
# shape; nothing about it is a compile error.
Invoke-Gate 'Host callback work gate' { python scripts/checks/check-host-thread-work.py }
Invoke-Gate 'Host thread lock gate' { python scripts/checks/check-host-thread-locks.py }
# 宿主事实只能经 `host::facts::HostFacts::project` 写进 clip。此前编辑器投影只写位置
# 与长度、渲染投影也只写位置与长度，而 `Clip::playback_rate` 是原线布局键与渲染 F0
# 映射的成员：REAPER 里拉伸一个 item，插件内部**什么都没变** —— 布局键逐字相同、
# 原线不重组装、虚线纹丝不动、声音按旧倍率合成。漏写一个字段在任何一层都不是编译错误。
Invoke-Gate 'Host projection gate' { python scripts/checks/check-host-projection.py }
# 原线的 `pitch_orig_key = None` 此前同时表达三件处置相反的事：从没有过 / 布局变了要
# 重组装 / 内容变了不能用。一次纯几何变化（移动、拉伸、分割）把内容键清掉之后，渲染
# 门禁会为一场根本没有排期的分析无限等待，虚线整条变灰。
Invoke-Gate 'Original pitch state gate' { python scripts/checks/check-original-pitch-state.py }
# 显示波形缓存此前用 `retain(本轮清单)` 淘汰：一次「这一轮没枚举到」（授权抖动 / folder
# 后代读失败 / region 尚未重发）就被当成「这个 item 没了」。而 clip 的 `source_path`
# 只有缓存一个恢复来源 —— 用户静音一个 item 再解除，波形就永久消失，直到重开工程。
Invoke-Gate 'Display cache eviction gate' { python scripts/checks/check-display-cache-eviction.py }
# REAPER 每个 playback region 一个实例。实例级几何变化此前直接推进**文档级**代次，
# 53 个实例各推一次 ⇒ 编辑器每秒数次整份重装（现场 6 分钟 2031 次 projection epoch、
# 下行 306 KB/s，而没有人操作工程）。文档级代次只能由文档级事实推进。
# 波形的恢复判据此前是「这条 clip 没有源」，而解除静音会把 `source_path` 写回来（授权还在）——
# 于是缓存已经被淘汰的那一条被跳过，界面永远停在「等待宿主提供音频」的占位上。同一段代码里，
# 淘汰判据把「这一轮清单里没枚举到」当成删除：一次静音就能清空 52 条（kept=0 evicted=52）。
Invoke-Gate 'Waveform restore gate' { python scripts/checks/check-waveform-restore.py }
Invoke-Gate 'Document scoped revisions gate' { python scripts/checks/check-document-scoped-revisions.py }
# 绑定求解此前对每个实例各发一次 ui_scope（枚举整棵轨道树）：REAPER 上 52 个 item、
# 53 个实例的一次结构变化就是约 2756 次宿主调用，全在宿主线程上。绑定一旦成立就只剩
# **验证**（item 还在清单里、还包含这条 region），而求解应当拿文档已发布的清单匹配。
# 调换这两步的先后不改变任何答案，只改变我们问宿主的次数 —— 所以只能是闸。
Invoke-Gate 'Binding verify-first gate' { python scripts/checks/check-binding-verify-first.py }
# 原线的三态（Absent / Ready / Stale）后端早就有了，但载荷此前只有 analysis_pending
# 一个布尔：前端于是又压回"有/没有"两种画法，Stale 被画成"线是新的"。三态必须一路到
# 绘制侧，且两条渲染路径必须共用同一份判据（否则它们会各自漂移）。
Invoke-Gate 'Orig-state payload gate' { python scripts/checks/check-orig-state-payload.py }

# ARA 回调（beginEditing / create|update|destroyPlaybackRegion / endEditing）跑在宿主
# 主线程上：宿主在这个线程上画窗口、泵消息、响应点击。回调里顺手做一次 O(n) 枚举 /
# 派生表重建 / 睡线程，在 1 个实例 2 个 item 的工程里毫无问题，在 53 个实例 104 个
# item 的工程里就是"粘贴一下，宿主卡十几秒"——没有异常、没有崩溃栈、日志也停在同一行。
Invoke-Gate 'Host callback O(1) gate' { python scripts/checks/check-host-callback-o1.py }

# 逐实体循环（`for clip in &timeline.clips` / `for owner in &owners`）的迭代次数由**工程
# 规模**决定，而工程规模是用户数据。循环里的一行 log::debug! 在 2 个 item 的测试工程里
# 毫无问题，在 104 个 item 的现场工程里就是每轮 104 行 —— 现场日志 57.3% 的行来自同一种
# 逐 clip 打点，而被它冲掉的正是事故现场本身。这类缺陷编译不出来、测试也过。
Invoke-Gate 'Per-entity log budget gate' { python scripts/checks/check-log-budget.py }

# 热路径文件（pitch_clip / mixdown / render::extension::ara / binding）里的 Warn / Error
# 必须走限流或边沿触发入口：那里逐 clip、逐 owner 地走，直接 log::warn! 会让 WARN 渠道
# 变成"全部输出"，于是"需要人看一眼"这件事不再有信号。
Invoke-Gate 'Hot-path log limiter gate' { python scripts/checks/check-log-limiter-usage.py }

# 撤销/重做此前有五个名字（undo_timeline / redo_timeline / set_history_position /
# undo_parameter_edit / redo_parameter_edit），而"这一下该撤什么"被交给**调用方**去猜：
# 钢琴卷帘的键盘发一条、工具栏按钮发另一条，于是同一个按钮位置做的事不一样，而按钮那条
# 根本撤不动参数线。现在只剩 history_step { delta } / history_seek { position }，
# 落点由"这一步是谁的"决定。加回第三个名字不是编译错误 —— 所以是闸。
Invoke-Gate 'History command gate' { python scripts/checks/check-history-commands.py }

# begin_undo_group 连着压两次检查点是"一次画线要按两下 Ctrl+Z，第二下什么都不动"的
# 全部原因：两次快照都是"写入前"的权威，而 position 走了两格。压零次同样错 ——
# 组内写入走 checkpoint:false，没有组首那一次就整组撤不动。两种形状都编译得过。
Invoke-Gate 'Double checkpoint gate' { python scripts/checks/check-double-checkpoint.py }

# WP-12: the invariants introduced by this round.
Invoke-Gate 'Document lock order gate' { python scripts/checks/check-document-lock-order.py }
Invoke-Gate 'Single parameter history gate' { python scripts/checks/check-single-history.py }
Invoke-Gate 'Authority writer gate' { python scripts/checks/check-authority-writer.py }
Invoke-Gate 'Parameter preview release gate' { python scripts/checks/check-param-preview-release.py }
Invoke-Gate 'Render outcome gate' { python scripts/checks/check-render-outcome.py }
Invoke-Gate 'Gesture settle gate' { python scripts/checks/check-gesture-settle.py }

# The host undo identity is the P_EXT anchor written inside a parameter gesture's undo
# block, not the cursor index. REAPER reuses indices after undo + new edit; a state
# field that is really the index makes ParamHistory resolve() resurrect an old snapshot.
Invoke-Gate 'Undo anchor identity gate' { python scripts/checks/check-undo-anchor-identity.py }

# pitch_edit is the user's target, not a derived copy of pitch_orig. A read-path
# compare-and-zero turned VocalShifter imports into empty curves on the first
# get_param_frames call; the load-boundary migration is the only place that may clear.
Invoke-Gate 'Pitch edit identity gate' { python scripts/checks/check-pitch-edit-identity.py }

Write-Host 'All static gates passed.' -ForegroundColor Green
