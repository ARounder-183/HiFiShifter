# CLAP Windows artifact self-check: exported symbols, black-box load, ARA capabilities.
param(
    [Parameter(Mandatory=$true)][string]$ModulePath,
    # Install layout: resources live in %ProgramData%\HiFiShifter\plugin-resources, not beside
    # the .clap. Pass the shared root explicitly (or let the default below find it).
    [string]$ResourcesDir = ''
)
$ErrorActionPreference = "Stop"
# [Why this script imports the MSVC environment itself] It ends with a cargo command (the ABI
# layout oracle), so it needs cl.exe AND a pinned CMake generator. It used to import only
# sdk-env.ps1, which meant the generator was whatever the caller's shell happened to have --
# and the oracle is exactly the command that failed with "generator : Ninja does not match the
# generator used previously: NMake Makefiles".
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\..\.."))
. (Join-Path $root "scripts\env\msvc-env.ps1")
. (Join-Path $root "scripts\env\build-sanitize.ps1")
if (!(Test-Path -LiteralPath $ModulePath)) { throw "CLAP module missing: $ModulePath" }
# .NET LoadLibrary needs an absolute path; a relative -ModulePath silently fails with ERROR_MOD_NOT_FOUND.
$ModulePath = [IO.Path]::GetFullPath($ModulePath)
# A single-file CLAP's resources directory must sit beside the module; a missing plugin.html
# shows up as the host scanning the plugin yet showing only a blank window (the frontend was
# never loaded).
$moduleDir = Split-Path -Parent $ModulePath
$resources = if ($ResourcesDir) { $ResourcesDir } else { Join-Path $moduleDir "HiFiShifter-resources" }
if (!$ResourcesDir -and !(Test-Path -LiteralPath $resources)) {
    # Windows installer layout: the public CLAP directory holds only the .clap; the shared
    # resource root is %ProgramData%\HiFiShifter\plugin-resources (same as the installer macro).
    $shared = Join-Path ([Environment]::GetFolderPath('CommonApplicationData')) "HiFiShifter\plugin-resources"
    if (Test-Path -LiteralPath $shared) { $resources = $shared }
}
$frontend = Join-Path $resources "frontend\plugin.html"
$manifest = Join-Path $resources "models\models.json"
if (!(Test-Path -LiteralPath $frontend)) { throw "CLAP frontend assets missing: $frontend (resource root: $resources)" }
if (!(Test-Path -LiteralPath $manifest)) { throw "CLAP model manifest missing: $manifest" }
$bridge = Join-Path $resources "bin\hfs-mcp-bridge.exe"
if (!(Test-Path -LiteralPath $bridge) -or (Get-Item -LiteralPath $bridge).Length -eq 0) {
    throw "CLAP stdio bridge missing: $bridge"
}
Write-Host "OK   resources: frontend + models.json in $resources"
# WebView2's user data directory must live under %LOCALAPPDATA%\HiFiShifter\webview: the
# module itself sits in Program Files, and once the profile appears in the resource tree the
# browser process loses write access to its data directory (hosts pop up "Microsoft Edge
# can't read and write to its data directory", and the window goes blank).
$strayProfile = Join-Path $resources "webview"
if (Test-Path -LiteralPath $strayProfile) {
    throw "WebView2 profile leaked into the resource tree: $strayProfile"
}
Write-Host "OK   resources: no WebView2 profile beside the module"
$dumpbin = Get-Command dumpbin -ErrorAction SilentlyContinue
if ($dumpbin) {
    $exports = & $dumpbin.Source /exports $ModulePath 2>&1
    if ($LASTEXITCODE -or -not ($exports -match "clap_entry")) { throw "clap_entry is not exported" }
    Write-Host "OK   exports: clap_entry"
} else { Write-Host "SKIP exports: dumpbin unavailable" }
$signature = @"
using System;
using System.Runtime.InteropServices;
public static class ClapProbe {
    [DllImport("kernel32.dll", CharSet = CharSet.Ansi, SetLastError = true)]
    public static extern IntPtr LoadLibrary(string path);
    [DllImport("kernel32.dll", CharSet = CharSet.Ansi)]
    public static extern IntPtr GetProcAddress(IntPtr module, string name);
    [DllImport("kernel32.dll")] public static extern bool FreeLibrary(IntPtr module);
}
"@
if (!("ClapProbe" -as [type])) { Add-Type -TypeDefinition $signature }
$handle = [ClapProbe]::LoadLibrary($ModulePath)
if ($handle -eq [IntPtr]::Zero) { throw "LoadLibrary failed for $ModulePath" }
try {
    $entry = [ClapProbe]::GetProcAddress($handle, "clap_entry")
    if ($entry -eq [IntPtr]::Zero) { throw "clap_entry not found by LoadLibrary" }
    Write-Host "OK   black-box load: clap_entry resolved"
} finally { [void][ClapProbe]::FreeLibrary($handle) }
# [Why Windows runs the ABI oracle too] LoadLibrary here only proves the symbols exist;
# the hand-written #[repr(C)] field offsets must be compared against the official headers
# once more, otherwise alignment differences under cl.exe / the MSVC ABI (e.g. clap_process_t's
# 8-byte padding) would go unnoticed.
. (Join-Path $root "scripts\env\sdk-env.ps1"); Set-SdkEnvironment
$backendDir = Join-Path $root "backend"
$null = Clear-StaleCmakeCaches -TargetDir (Get-NativeCargoTargetDir -BackendDir $backendDir)
Push-Location $backendDir
try { cargo test -p hifishifter-clap --test clap_layout --locked --offline --jobs 1 -- --nocapture }
finally { Pop-Location }
if ($LASTEXITCODE) { throw "CLAP ABI layout oracle failed" }
Write-Host "OK   abi: CLAP 1.1.9 layout matches the pinned SDK"

Write-Host "All Windows CLAP checks passed."
