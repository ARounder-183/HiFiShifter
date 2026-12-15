# Run the complete unit suite: the plugin lib tests serially and the frontend vitest suite.
#
# [Why serial] The plugin tests share process-wide fixtures (document ids, mock host
# registries) and a few of them intentionally hold the document locks; --test-threads=1
# is the supported mode for that crate. The frontend suite runs after it so a failure
# is attributable to one side.
[CmdletBinding()]
param(
    [switch]$SkipRust,
    [switch]$SkipFrontend,
    [switch]$SkipTypecheck
)

$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
Set-Location $root

if (!$SkipRust) {
    $onWindows = [IO.Path]::DirectorySeparatorChar -eq '\'
    if ($onWindows) {
        $msvc = Join-Path $root 'scripts\env\msvc-env.ps1'
        if (Test-Path $msvc) { . $msvc }
    }
    $sdkEnv = Join-Path $root 'scripts\env\sdk-env.ps1'
    if ((Test-Path $sdkEnv) -and (Test-Path (Join-Path $root 'third_party\sdk'))) {
        . $sdkEnv
        Set-SdkEnvironment
    }
    Push-Location (Join-Path $root 'backend')
    try {
        cargo test -p hifishifter-plugin --lib -- --test-threads=1
        if ($LASTEXITCODE) { throw "cargo test failed (exit $LASTEXITCODE)" }
    } finally {
        Pop-Location
    }
}

if (!$SkipFrontend) {
    Push-Location (Join-Path $root 'frontend')
    try {
        if (!$SkipTypecheck) {
            npm run typecheck
            if ($LASTEXITCODE) { throw "frontend typecheck failed (exit $LASTEXITCODE)" }
        }
        npm test -- --run
        if ($LASTEXITCODE) { throw "frontend vitest failed (exit $LASTEXITCODE)" }
    } finally {
        Pop-Location
    }
}

Write-Host 'All unit tests passed.' -ForegroundColor Green
