# The single entry point for the Rust gates: fmt / clippy / test, plus the one skip manifest.
#
# [Why this script exists] The same set of cargo commands used to be written out three
# times across workflows: build.yml, vst3.yml, vst3-unix.yml. Their arguments
# (--locked / --offline / --jobs / --skip / --test-threads) all differed, and nothing
# guaranteed their equivalence -- so a test could be green on one pipeline and red on
# another, with no one able to say which one was the criterion. Workflows now call only
# this script: **the criterion lives in exactly one place**, and -PrintCommand prints the
# command lines it resolves to.
#
#   .\scripts\checks\run-rust-gates.ps1                     # pr: fmt + clippy + test
#   .\scripts\checks\run-rust-gates.ps1 -Only fmt           # formatting only
#   .\scripts\checks\run-rust-gates.ps1 -Profile full        # adds no-default-features / concurrent tests
#   .\scripts\checks\run-rust-gates.ps1 -PrintCommand        # print command lines only (local vs CI diff)
#
# [Why the test tier is a set of concurrent shards] It used to be twelve cargo invocations
# run one after another. Measured on the 20-thread development machine: ~220 s of test
# execution with **one core busy**, out of ~90 s of work that is genuinely independent.
# Two things were pure waste:
#
#   1. --workspace included hifishifter-plugin, and the five per-module plugin runs then
#      re-ran the same 1039 cases. The plugin's whole lib suite executed twice (~88 s).
#      Excluding it also removes the second copy of the plugin's test binaries, which cargo
#      had been producing under a different feature unification.
#   2. The invocations are separate processes that share nothing -- that is exactly why the
#      suite is split by module at all -- so the only thing serializing them was this script.
#
# A "shard" is (label, cargo args, name filter). Filters partition the suite: a shard skips
# every filter that is *narrower* than its own and never one that is broader (see
# Get-ShardArguments), and the fallback shard -- empty filter -- skips them all. So each
# test still runs exactly once however the list changes, and a renamed test simply falls
# back into the fallback shard instead of disappearing.
[CmdletBinding()]
param(
    [ValidateSet('pr', 'full')][string]$Profile = 'pr',
    [ValidateSet('all', 'fmt', 'clippy', 'test')][string]$Only = 'all',
    # Empty = the whole workspace; a package name runs only that crate (for offline verification).
    [string]$Package = '',
    [ValidateSet('serial', 'parallel')][string]$TestMode = 'serial',
    # Explicit platform override (default is derived from the runner): the skip manifest has [unix]-only entries.
    [ValidateSet('', 'windows', 'unix')][string]$Platform = '',
    # 0 = derive from the core count. Lower it when the machine is otherwise busy; the tier is
    # still bounded below by its longest shard, so small values cost far less than they look.
    [ValidateRange(0, 64)][int]$Throttle = 0,
    [switch]$PrintCommand
)

$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
Set-Location $root

if (!$Platform) {
    if ($env:RUNNER_OS -eq 'Windows') { $Platform = 'windows' }
    elseif ($env:RUNNER_OS) { $Platform = 'unix' }
    elseif ([IO.Path]::DirectorySeparatorChar -eq '\') { $Platform = 'windows' }
    else { $Platform = 'unix' }
}

# -- Skip manifest -------------------------------------------------------------------
# The single source is scripts/checks/test-skips.txt: no --skip appears in workflows anymore.
function Get-Skips {
    $file = Join-Path $PSScriptRoot 'test-skips.txt'
    if (!(Test-Path $file)) { throw "Missing skip manifest: $file" }
    $names = New-Object System.Collections.Generic.List[string]
    foreach ($line in Get-Content -LiteralPath $file -Encoding UTF8) {
        $trimmed = $line.Trim()
        if (!$trimmed) { continue }
        if ($trimmed.StartsWith('#')) { continue }
        $entryPlatform = ''
        if ($trimmed.StartsWith('[unix]')) { $entryPlatform = 'unix'; $trimmed = $trimmed.Substring(6).Trim() }
        elseif ($trimmed.StartsWith('[windows]')) { $entryPlatform = 'windows'; $trimmed = $trimmed.Substring(9).Trim() }
        if ($entryPlatform -and $entryPlatform -ne $Platform) { continue }
        # Entries look like "<test name> — <tracking location> — <reason>": take the first field only.
        $name = ($trimmed -split ' — ')[0].Trim()
        if ($name) { $names.Add($name) }
    }
    return $names
}

$manifest = 'backend/Cargo.toml'
$skipArgs = @()
foreach ($name in Get-Skips) { $skipArgs += @('--skip', $name) }

# -- Environment ---------------------------------------------------------------------
# [Why it is imported once, here] Every cargo command used to carry its own
# ". msvc-env.ps1; Clear-StaleCmakeCaches ..." prefix. That is a vcvars import plus a
# directory sweep per command, and the test tier now starts ten processes at once --
# ten concurrent sweeps racing over the same CMake caches. Importing once in the parent
# process is enough: child processes inherit the environment block.
$onWindows = [IO.Path]::DirectorySeparatorChar -eq '\'

function Initialize-CargoEnvironment {
    # [Why every cargo command needs it] ara2-bridge's build.rs panics outright when
    # ARA_SDK_DIR / ARA_VST3_SDK_DIR are missing, and cc / cmake call cl.exe directly.
    # Without the import the failure happens "mid-compile, thrown by the build script" and
    # looks like broken source code -- that is how CI's plugin unit-test job first went red.
    $msvc = Join-Path $root 'scripts\env\msvc-env.ps1'
    $sdkEnv = Join-Path $root 'scripts/env/sdk-env.ps1'
    $sdkRoot = Join-Path $root 'third_party/sdk'
    $backendDir = Join-Path $root 'backend'
    # [Why the cache sweep rides along with the environment import] The native crates
    # (opusic-sys, soundtouch) configure CMake on the first run. A cache recorded under
    # another generator fails that build script with "generator ... does not match the
    # generator used previously" -- a message that names neither this script nor the
    # generator decision. See scripts/env/native-toolchain.ps1.
    if ($onWindows -and (Test-Path $msvc)) {
        . $msvc
        [void](Clear-StaleCmakeCaches -TargetDir (Get-NativeCargoTargetDir -BackendDir $backendDir))
    }
    # [Why the SDK directory is also checked] The fmt tier (Linux) installs no SDK and
    # compiles nothing; Set-SdkEnvironment would then push two empty paths into the env
    # vars, turning a pure formatting check into "Cannot bind argument to parameter Path".
    if ((Test-Path $sdkEnv) -and (Test-Path $sdkRoot)) { . $sdkEnv; Set-SdkEnvironment }
}

# -- Command lines -------------------------------------------------------------------
# [Why no environment prefix in the strings] See Initialize-CargoEnvironment: the parent
# imports once. -PrintCommand still shows the complete cargo line, which is what the
# workflows are compared on.
function Get-CargoCommand([string]$kind, [int]$Threads = 0) {
    switch ($kind) {
        'fmt' {
            # hfs-gui (the VST3 standalone render process) lives outside the backend workspace,
            # so --all does not cover it; it accumulated rustfmt drift that way, and "it
            # compiles" does not reveal that kind of decay.
            Write-Output "cargo fmt --manifest-path $manifest --all --check"
            Write-Output "cargo fmt --manifest-path backend/hfs-gui/Cargo.toml --all --check"
        }
        'clippy' {
            $target = if ($Package) { "-p $Package" } else { '--workspace' }
            Write-Output "cargo clippy --locked --manifest-path $manifest $target --all-targets -- -D warnings"
            if ($Profile -eq 'full' -and !$Package) {
                # The pure-Rust shape (no onnx / vslib) has never been compiled: when a lighter
                # shape or a cfg-gate reshuffle comes along, breakage would surface first at
                # users'. Minutes of cost, pinned separately.
                Write-Output "cargo clippy --locked --manifest-path $manifest -p hifishifter-kernel --no-default-features --all-targets -- -D warnings"
            }
        }
    }
}

# -- Test shards ---------------------------------------------------------------------
# [Why the plugin is not in the workspace run] Cargo unions features across the build
# graph, so "--workspace" compiled the plugin (and the kernel under it) with src-tauri's
# feature set while "-p hifishifter-plugin" compiled it with its own -- two copies of a
# 115 MB test binary, and the same 1039 cases executed twice. The per-module runs below are
# the criterion for the plugin; the workspace run is the criterion for everything else.
# [Why the shells stay one -p each] Cargo's feature union would pull src-tauri's vslib into
# CLAP's import table, and clap_exports asserts "a single-file plugin must not import
# non-system DLLs". Resolved with a lone -p, the dependency graph has no src-tauri and the
# artifact is the release shape. The criterion is unchanged; only the checked target
# becomes the one shaped like the artifact.
$workspaceExcludes = '--workspace --exclude hifishifter-vst3 --exclude hifishifter-clap --exclude hifishifter-plugin'

function Get-WorkspaceShardFilters {
    # [How this list was chosen] Measured per module on a warm tree: world_vocoder 14.3 s,
    # mixdown 4.2 s, hnsep_dsp 2.8 s, vocoder_ort_session 2.2 s, nsf_hifigan_onnx 1.2 s,
    # everything else ~22 s. Extracting the five heaviest leaves a fallback shard that is no
    # longer the longest thing in the tier.
    return @('world_vocoder::', 'mixdown::', 'hnsep_dsp::', 'vocoder_ort_session::', 'nsf_hifigan_onnx::')
}

function Get-PluginShardFilters {
    # [Why individual case names appear here] Seven editor::session cases spend 60 of the
    # suite's 88 seconds, and they are not slow because of their assertions: each drives a
    # real WORLD analysis / render and then polls until it converges. Run in one process they
    # queue behind each other's preparation mailbox (8.4 s, 7.7 s, 7.0 s, 2.8 s, 6.3 s,
    # 26.8 s ...); run in separate processes they overlap and each still does its own work.
    # [Why not just raise --test-threads] Measured: editor::session at --test-threads=4
    # produces four failures (long_host_source_loads_original_gui..., cached_other_track...,
    # two_long_tracks..., task34_tail...) and is no faster (63.6 s), and the whole suite at
    # --test-threads=8 hangs outright. These cases share process-global state; process
    # isolation is the only parallelism that holds.
    # [Why this cannot silently weaken the gate] A filter that matches nothing runs nothing,
    # but its cases then fall through to the fallback shard, which skips only the listed
    # filters -- so a renamed test keeps running, just slower. Nothing can disappear.
    return @(
        'editor::session::tests::task34_tail_and_shared_undo_save_restore_both_world_tracks_without_gui',
        'editor::session::tests::two_long_tracks_update_atomically_with_old_ready_audio_inside_pcm_budget',
        'editor::session::tests::automatic_world_pitch_changes_real_pcm_without_manual_submit',
        'editor::session::tests::cached_other_track_pitch_applies_after_selection_without_reload_or_parameter_polling',
        'editor::session::tests::early_pitch_waits_for_analysis_and_applies_without_ui_polling',
        'editor::session::tests::same_host_source_identity_changed_pcm_invalidates_original_pitch_without_reload',
        'editor::session::tests::long_host_source_loads_original_gui_through_shared_pcm_without_ipc_copy',
        # The remaining editor::session cases and the module shards that used to be the whole split.
        'editor::session',
        'render::',
        'host::'
    )
}

# [Why narrower filters are skipped and broader ones are not] A shard's filter is a substring
# match, so filters can overlap: "editor::session" matches every
# "editor::session::tests::<name>" case. A shard must skip exactly the filters that are
# *narrower* than its own -- never a broader one, because that would skip the shard itself.
# "$filter.Contains($other)" is that test, and it also makes the fallback shard (empty
# filter) skip every listed filter. Together they make the filters a partition.
function Get-ShardArguments([string]$filter, [string[]]$filters, [string[]]$extra) {
    $arguments = @()
    foreach ($other in $filters) {
        if ($other -eq $filter) { continue }
        if ($filter.Contains($other)) { continue }
        $arguments += @('--skip', $other)
    }
    return $arguments + $extra
}

function New-Shard([string]$label, [string]$base, [string]$filter, [string[]]$filters, [string[]]$extra) {
    $arguments = Get-ShardArguments $filter $filters (@($skipArgs) + $extra)
    $line = $base
    if ($filter) { $line += " $filter" }
    foreach ($argument in $arguments) { $line += " $argument" }
    return [pscustomobject]@{ Label = $label; Command = $line }
}

function Get-TestShards([int]$Threads = 1) {
    $threadArg = "--test-threads=$Threads"
    $workspaceBase = "cargo test --locked --manifest-path $manifest $workspaceExcludes --"
    $pluginBase = "cargo test --locked --manifest-path $manifest -p hifishifter-plugin --"
    $workspaceFilters = Get-WorkspaceShardFilters
    $pluginFilters = Get-PluginShardFilters
    $shards = @()

    foreach ($filter in $workspaceFilters) {
        $shards += New-Shard "workspace/$filter" $workspaceBase $filter $workspaceFilters @($threadArg)
    }
    $shards += New-Shard 'workspace/rest' $workspaceBase '' $workspaceFilters @($threadArg)
    $shards += New-Shard 'shells/vst3' "cargo test --locked --manifest-path $manifest -p hifishifter-vst3 --" '' @() @($threadArg)
    $shards += New-Shard 'shells/clap' "cargo test --locked --manifest-path $manifest -p hifishifter-clap --" '' @() @($threadArg)

    # [Why the plugin never joins the concurrent tier] Its session cases fail at
    # --test-threads=4 (measured); process isolation is its only safe parallelism, so the
    # per-shard serial run is the criterion in both profiles -- -TestMode parallel included.
    $pluginThreadArg = '--test-threads=1'
    $index = 0
    foreach ($filter in $pluginFilters) {
        $index += 1
        $shards += New-Shard ('plugin/{0:d2}' -f $index) $pluginBase $filter $pluginFilters @($pluginThreadArg)
    }
    $shards += New-Shard 'plugin/rest' $pluginBase '' $pluginFilters @($pluginThreadArg)
    return $shards
}

function Get-TestBuildCommands {
    # 单包模式也必须先构建：插件走进程分片时，多个 shard 会同时抢 cargo 的构建锁，
    # 结果只是把构建时间串起来、还多出几次 "Blocking waiting for file lock"。
    if ($Package) { return @("cargo test --locked --manifest-path $manifest -p $Package --lib --no-run") }
    # [Why the cdylibs are built first] tests/vst3_exports.rs and clap_exports.rs dlopen the
    # produced cdylib to assert the export table, while "cargo test --no-run" only builds the
    # test rlib -- on a clean checkout those tests cannot find the file.
    # [Why --no-run once per target group] It turns every later shard into "launch a
    # ready-made binary" instead of "re-evaluate build scripts and maybe link". With ten
    # shards starting at once, building up front also keeps them from racing the build lock.
    return @(
        "cargo build --locked --manifest-path $manifest -p hifishifter-vst3",
        "cargo build --locked --manifest-path $manifest -p hifishifter-clap",
        "cargo test --locked --manifest-path $manifest $workspaceExcludes --no-run",
        "cargo test --locked --manifest-path $manifest -p hifishifter-plugin --no-run",
        "cargo test --locked --manifest-path $manifest -p hifishifter-vst3 --no-run",
        "cargo test --locked --manifest-path $manifest -p hifishifter-clap --no-run"
    )
}

# -- Runner --------------------------------------------------------------------------
function Get-ShardThrottle([int]$count) {
    # [Why three, when the machine has twenty threads] Measured on the 20-thread development
    # box, three runs each way: throttle 10 finishes the tier in ~47 s but failed 3 of 5 runs,
    # throttle 3 finishes in ~77 s and passed 3 of 3. The failures are not load-independent
    # tests misbehaving -- they are this suite's timing assumptions, which its own comments
    # document (a fixture injects a parameter curve, a command reads it back, and a background
    # projection that rebuilds ui_tracks in between turns "wrote 4 frames" into "wrote 0").
    # A quiet machine is part of that contract, so the throttle respects it.
    # [Why it is still a large win] The tier is bounded below by its longest shard (~27 s), and
    # the duplicate plugin run is gone, so 3 concurrent shards already buys 3x. Raise it with
    # -Throttle when the suite stops depending on wall-clock quiet.
    if ($Throttle -gt 0) { return [Math]::Max(1, [Math]::Min($count, $Throttle)) }
    return [Math]::Max(1, [Math]::Min($count, 3))
}

# [Why a shard has a deadline] The plugin's lib suite has a documented rare hang: run as one
# process it once stopped right after host_edit::tests::a_poisoned_editor_timeline_refuses_host_edits
# and sat until the 60-minute cap. A shard that hangs must fail *and say which shard*, instead of
# consuming the whole CI timeout with no output at all. The cap is far above the longest shard
# (~30 s), so it can only fire on a real hang.
$ShardTimeoutSeconds = 300

function Invoke-Shards([object[]]$shards) {
    $throttle = Get-ShardThrottle $shards.Count
    # 【为什么要能重试一次】插件测试进程会偶发挂住（同一 shard 单独重跑 8 s 就过）。
    # 900 s 的旧上限把一次抖动变成 15 分钟的等待，而重试一次的成本是一个 shard 的
    # 正常时长。只重试**超时**的 shard，失败（非零退出）不重试 —— 那是真回归。
    $retried = @{}
    $commands = @{}
    foreach ($shard in $shards) { $commands[$shard.Label] = $shard.Command }
    $runner = {
        param([string]$Command, [string]$Root)
        # [Why the location is set here] A Start-Job child starts in the caller's home
        # directory, not in this script's working directory, so every relative
        # "--manifest-path backend/Cargo.toml" resolved to nothing and every shard died with
        # cargo's exit 101 before running a single test.
        Set-Location $Root
        # Native stderr becomes an ErrorRecord when it is merged into the output stream; with
        # 'Stop' the first cargo warning would abort the shard. The exit code is the criterion.
        $ErrorActionPreference = 'Continue'
        $output = @(Invoke-Expression $Command 2>&1)
        $code = $LASTEXITCODE
        if ($null -eq $code) { $code = 0 }
        [pscustomobject]@{ Code = $code; Output = ($output | Out-String) }
    }
    $pending = New-Object System.Collections.Generic.Queue[object]
    foreach ($shard in $shards) { $pending.Enqueue($shard) }
    $running = @()
    $started = @{}
    $failed = @()
    while ($pending.Count -gt 0 -or $running.Count -gt 0) {
        while ($pending.Count -gt 0 -and $running.Count -lt $throttle) {
            $shard = $pending.Dequeue()
            $job = Start-Job -Name $shard.Label -ScriptBlock $runner -ArgumentList $shard.Command, $root
            $started[$job.Id] = [Diagnostics.Stopwatch]::StartNew()
            $running += $job
        }
        if ($running.Count -eq 0) { break }
        $finished = @($running | Where-Object { $_.State -ne 'Running' })
        if ($finished.Count -eq 0) {
            $expired = @($running | Where-Object { $started[$_.Id].Elapsed.TotalSeconds -ge $ShardTimeoutSeconds })
            if ($expired.Count -eq 0) { [void](Wait-Job -Any -Timeout 5 $running); continue }
            $finished = $expired
        }
        foreach ($job in $finished) {
            $timedOut = $job.State -eq 'Running'
            $seconds = $started[$job.Id].Elapsed.TotalSeconds
            # Receive before Stop: whatever the shard printed before the hang is the only
            # evidence of which test it died in.
            $result = Receive-Job $job
            $running = @($running | Where-Object { $_.Id -ne $job.Id })
            if ($timedOut) { Stop-Job $job -ErrorAction SilentlyContinue }
            if ($timedOut -and !$retried.ContainsKey($job.Name)) {
                $retried[$job.Name] = $true
                Write-Host ('   retry {0} after {1:N0}s timeout' -f $job.Name, $seconds) -ForegroundColor Yellow
                $pending.Enqueue([pscustomobject]@{ Label = $job.Name; Command = $commands[$job.Name] })
                Remove-Job $job -Force
                continue
            }
            $code = if ($result -and $result.Code) { [int]$result.Code } else { 0 }
            if ($timedOut) { $code = 124 }
            elseif ($job.State -ne 'Completed') { $code = 1 }
            if ($code -ne 0) {
                $reason = if ($timedOut) { 'timed out after ' + $ShardTimeoutSeconds + 's' } else { 'exit ' + $code }
                Write-Host ('   FAIL {0} ({1:N1}s, {2})' -f $job.Name, $seconds, $reason) -ForegroundColor Red
                if ($result) { Write-Host $result.Output }
                $failed += $job.Name
            }
            else {
                Write-Host ('   ok   {0} ({1:N1}s)' -f $job.Name, $seconds) -ForegroundColor DarkGray
            }
            Remove-Job $job -Force
        }
    }
    return $failed
}

# -- Entry point ---------------------------------------------------------------------
$kinds = switch ($Only) {
    'all' { @('fmt', 'clippy', 'test') }
    default { @($Only) }
}

if ($PrintCommand) {
    foreach ($kind in $kinds) {
        foreach ($command in @(Get-CargoCommand $kind)) { Write-Output $command }
        if ($kind -eq 'test' -and $Package) {
            # Offline verification of a single crate: one command, exactly as before.
            $command = "cargo test --locked --manifest-path $manifest -p $Package -- --test-threads=$(if ($TestMode -eq 'parallel') { 4 } else { 1 })"
            if ($skipArgs.Count -gt 0) { $command += ' ' + ($skipArgs -join ' ') }
            Write-Output $command
        }
        elseif ($kind -eq 'test') {
            foreach ($command in @(Get-TestBuildCommands)) { Write-Output $command }
            $threads = if ($TestMode -eq 'parallel') { 4 } else { 1 }
            foreach ($shard in @(Get-TestShards $threads)) { Write-Output $shard.Command }
            if ($Profile -eq 'full') {
                # The full tier adds a concurrent rerun: --test-threads=1 masks races, and the
                # kernel's most fragile spots (recompute vs auto-apply version races, snapshot
                # publication vs reader reclamation) are all concurrency-sensitive.
                foreach ($shard in @(Get-TestShards 4 | Where-Object { $_.Label -like 'workspace/*' })) { Write-Output $shard.Command }
            }
        }
    }
    exit 0
}

Initialize-CargoEnvironment

foreach ($kind in $kinds) {
    if ($kind -eq 'test') { continue }
    foreach ($command in @(Get-CargoCommand $kind)) {
        Write-Host "== $kind" -ForegroundColor Cyan
        Write-Host "   $command" -ForegroundColor DarkGray
        Invoke-Expression $command
        if ($LASTEXITCODE) { throw "cargo $kind failed (exit $LASTEXITCODE)" }
    }
}

if ($kinds -contains 'test') {
    Write-Host '== test (build)' -ForegroundColor Cyan
    foreach ($command in @(Get-TestBuildCommands)) {
        Write-Host "   $command" -ForegroundColor DarkGray
        Invoke-Expression $command
        if ($LASTEXITCODE) { throw "cargo test build failed (exit $LASTEXITCODE)" }
    }

    $threads = if ($TestMode -eq 'parallel') { 4 } else { 1 }
    if ($Package) {
        if ($Package -eq 'hifishifter-plugin') {
            # 【为什么插件单包也走分片】它的 6 个 editor::session 用例占整套 88 s 里的
            # 59 s，而它们彼此独立、各自要跑一次真实的 WORLD/HiFiGAN。一个进程串行
            # 跑完等于把这 59 s 全压在关键路径上；分片后墙钟只取决于最慢的一条。
            # 分片列表与全量闸门共用同一张表，不会出现"本地快、CI 慢"的两套判据。
            Write-Host '== test (plugin shards)' -ForegroundColor Cyan
            $shards = @(Get-TestShards $threads | Where-Object { $_.Label -like 'plugin/*' })
            $failed = Invoke-Shards $shards
            if ($failed.Count -gt 0) {
                throw "cargo test failed in $($failed.Count) shard(s): $($failed -join ', ')"
            }
        }
        else {
            # Offline verification of a single crate: one command, exactly as before.
            $target = "-p $Package"
            $command = "cargo test --locked --manifest-path $manifest $target -- --test-threads=$threads"
            if ($skipArgs.Count -gt 0) { $command += ' ' + ($skipArgs -join ' ') }
            Write-Host '== test' -ForegroundColor Cyan
            Write-Host "   $command" -ForegroundColor DarkGray
            Invoke-Expression $command
            if ($LASTEXITCODE) { throw "cargo test failed (exit $LASTEXITCODE)" }
        }
    }
    else {
        Write-Host '== test (shards, concurrent)' -ForegroundColor Cyan
        $failed = Invoke-Shards @(Get-TestShards $threads)
        if ($failed.Count -gt 0) { throw "cargo test failed in $($failed.Count) shard(s): $($failed -join ', ')" }

        if ($Profile -eq 'full') {
            # [Why only the workspace shards] The concurrent tier exists to catch races in the
            # kernel (recompute vs auto-apply versions, snapshot publication vs reclamation).
            # The plugin's session cases are not thread-safe at all (four failures at
            # --test-threads=4), so they keep their process-per-shard serial treatment.
            Write-Host '== test (concurrent)' -ForegroundColor Cyan
            $concurrent = @(Get-TestShards 4 | Where-Object { $_.Label -like 'workspace/*' })
            # The App's measure_peak_alloc counter is process-level, so allocations by other
            # tests in the same process pollute the peak; the serial tier already runs it in full.
            $concurrent = $concurrent | ForEach-Object {
                [pscustomobject]@{ Label = $_.Label; Command = $_.Command + ' --skip mixing_a_faded_clip_on_the_audio_thread_does_not_allocate' }
            }
            $failed = Invoke-Shards @($concurrent)
            if ($failed.Count -gt 0) { throw "concurrent cargo test failed in $($failed.Count) shard(s): $($failed -join ', ')" }
        }
    }
}

Write-Host 'All Rust gates passed.' -ForegroundColor Green
