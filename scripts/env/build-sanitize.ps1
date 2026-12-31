# Dot-source this together with the env scripts (msvc-env.ps1 / android-env.ps1),
# or call Set-BuildPathSanitization from a CI step before cargo runs.
#
# [Why the paths are derived, never hardcoded] rustc embeds build-machine source
# roots and home-directory prefixes in panic messages, `file!()` constants,
# debuginfo and object-file path tables. A static list of developer / CI paths
# in the repository would leak the very user names it is meant to scrub, so this
# script derives the prefixes from the current environment on every machine.
# `--remap-path-scope=all` is required: the default scope covers only diagnostics
# and debuginfo, not `file!()` constants or object-file paths.
#
# [Why RUSTFLAGS instead of .cargo/config.toml] Cargo's config rustflags take
# precedence over RUSTFLAGS and cannot interpolate environment variables. The
# env script is the single place that can turn `$PWD` / `$env:USERPROFILE` into
# the exact rustc flags for this machine, and CI calls the same function.
#
# [Why build scripts are not enough] Build scripts can pass flags only to their
# own crate via cargo:rustc-cfg, which cannot express rustc flags like
# --remap-path-prefix. RUSTFLAGS is therefore the single mechanism that covers
# third-party dependencies and every shipped crate.
#
# [Why no target-specific config] [target.*] rustflags in .cargo/config.toml
# would change the fingerprint of every dependency crate; RUSTFLAGS is accepted
# here because CI builds are clean and local builds are expected to recompile
# once when the environment changes.

function Get-BuildPathSanitizeFlags {
    <#
    .SYNOPSIS
    Derives --remap-path-prefix / --remap-path-scope=all flags from this machine.
    .DESCRIPTION
    HFS_BUILD_ROOT / HFS_BUILD_HOME override the derived source root and home
    directory when a caller knows them more precisely; otherwise GITHUB_WORKSPACE,
    the repository root (parent of scripts/) and USERPROFILE / HOME are used.
    Both slash forms are emitted for Windows because rustc matches prefixes as
    literal strings.
    #>
    $buildSanitizeRoots = New-Object System.Collections.Generic.List[string]
    $buildSanitizeHomes = New-Object System.Collections.Generic.List[string]

    if ($env:HFS_BUILD_ROOT) { $buildSanitizeRoots.Add($env:HFS_BUILD_ROOT) }
    elseif ($env:GITHUB_WORKSPACE) { $buildSanitizeRoots.Add($env:GITHUB_WORKSPACE) }
    else { $buildSanitizeRoots.Add((Resolve-Path (Join-Path (Join-Path $PSScriptRoot "..") "..")).Path) }

    if ($env:HFS_BUILD_HOME) { $buildSanitizeHomes.Add($env:HFS_BUILD_HOME) }
    else {
        foreach ($buildSanitizeKey in "USERPROFILE", "HOME") {
            if (Get-Item -Path ("Env:" + $buildSanitizeKey) -ErrorAction SilentlyContinue) { $buildSanitizeHomes.Add((Get-Item -Path ("Env:" + $buildSanitizeKey)).Value) }
        }
    }

    $buildSanitizeFlags = New-Object System.Collections.Generic.List[string]
    $buildSanitizeFlags.Add("--remap-path-scope=all")
    foreach ($buildSanitizeRoot in ($buildSanitizeRoots | Select-Object -Unique)) {
        $forward = $buildSanitizeRoot.Replace("\", "/")
        $buildSanitizeFlags.Add("--remap-path-prefix=$forward=/src")
        if ($forward -ne $buildSanitizeRoot) { $buildSanitizeFlags.Add("--remap-path-prefix=$buildSanitizeRoot=/src") }
    }
    foreach ($buildSanitizeHome in ($buildSanitizeHomes | Select-Object -Unique)) {
        if (!$buildSanitizeHome -or $buildSanitizeHome -eq "/") { continue }
        $forward = $buildSanitizeHome.Replace("\", "/")
        $buildSanitizeFlags.Add("--remap-path-prefix=$forward=/home")
        if ($forward -ne $buildSanitizeHome) { $buildSanitizeFlags.Add("--remap-path-prefix=$buildSanitizeHome=/home") }
    }
    return $buildSanitizeFlags
}

function Set-BuildPathSanitization {
    <#
    .SYNOPSIS
    Sets RUSTFLAGS for the current process (and child cargo invocations).
    .DESCRIPTION
    Preserves any existing RUSTFLAGS; appends the derived sanitizer flags so
    callers never lose `-D warnings` or other flags they set themselves.
    #>
    $buildSanitizeFlags = @(Get-BuildPathSanitizeFlags)
    $env:RUSTFLAGS = (($env:RUSTFLAGS, ($buildSanitizeFlags -join " ")) | Where-Object { $_ } | Join-String -Separator " ")
    # GitHub Actions 的每一步都是独立进程：只写 $env:RUSTFLAGS 不会传给后续 cargo 步骤。
    if ($env:GITHUB_ENV) {
        Add-Content -LiteralPath $env:GITHUB_ENV -Value ("RUSTFLAGS=" + $env:RUSTFLAGS)
    }
}

Set-BuildPathSanitization
