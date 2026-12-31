#requires -Version 7.0
<#
.SYNOPSIS
Windows UI Automation smoke for the HiFiShifter accessibility contract.

.DESCRIPTION
Reads the live UI Automation tree of a running HiFiShifter window (or a window
handle, e.g. a DAW plug-in editor) and asserts the parts that only exist at
runtime: a Document is exposed, a timeline Tree with treeitem children exists,
no unnamed focusable controls (allow-list aware), and the window name is not
stuck on "initializing".

The script never edits the project. With -Exe it starts the app with an isolated
HIFISHIFTER_CONFIG_DIR / HIFISHIFTER_LOG_DIR, then stops it and removes those
temporary directories. It is opt-in because it needs an unlocked desktop.

.PARAMETER ProcessId
Attach to an already running process.

.PARAMETER Exe
Launch this executable with an isolated config directory and attach to it.

.PARAMETER ProjectPath
Optional project file passed to -Exe so the timeline has clips.

.PARAMETER WindowHandle
Inspect this specific top-level window handle instead of all windows of the process
(use this for a plug-in editor window inside a DAW).

.PARAMETER MaxUnnamedFocusable
Maximum allowed unnamed focusable controls (default 0).

.PARAMETER RequireTreeItem
Require at least one treeitem inside the timeline tree (needs a project with clips).

.PARAMETER Output
Write the JSON report to this path.

.PARAMETER WaitSeconds
How long to keep polling for the WebView page and its semantic Tree after the
window appears (default 30). A debug build backed by Vite needs a few seconds
to hydrate; a one-shot read right after window creation sees the pre-hydration
WebView2 error page and is not a valid accessibility result.

.PARAMETER AllowUnnamedClass
Control class names that are WebView2 internals (not product controls) and are
reported separately instead of counted as unnamed focusable failures. Defaults
to EmbeddedBrowserTabRootView, the WebView2 tab root that is always focusable.

.PARAMETER ReportOnly
Always exit 0, even when a check fails.
#>
param(
    [int]$ProcessId,
    [string]$Exe,
    [string]$ProjectPath,
    [long]$WindowHandle,
    [int]$MaxUnnamedFocusable = 0,
    [switch]$RequireTreeItem,
    [string]$Output,
    [int]$WaitSeconds = 30,
    [string[]]$AllowUnnamedClass = @('EmbeddedBrowserTabRootView'),
    [switch]$ReportOnly
)

$ErrorActionPreference = 'Stop'

if (-not $ProcessId -and -not $Exe -and -not $WindowHandle) {
    Write-Host 'usage: uia-smoke.ps1 [-ProcessId <pid>] [-Exe <HiFiShifter.exe> [-ProjectPath <file>]] [-WindowHandle <hwnd>] [-Output <json>] [-ReportOnly]'
    exit 2
}

Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes

$AE = [System.Windows.Automation.AutomationElement]
$TS = [System.Windows.Automation.TreeScope]
$walker = [System.Windows.Automation.TreeWalker]::ControlViewWalker
$TogglePattern = [System.Windows.Automation.TogglePattern]::Pattern
$SelectionItemPattern = [System.Windows.Automation.SelectionItemPattern]::Pattern

$script:nodes = New-Object System.Collections.Generic.List[object]

function Get-ControlTypeName($element) {
    try { return $element.Current.ControlType.ProgrammaticName } catch { return '' }
}

function Add-Node($element, $depth) {
    $record = [ordered]@{
        Depth = $depth
        ControlType = ''
        Name = ''
        ClassName = ''
        AutomationId = ''
        IsKeyboardFocusable = $false
        IsOffscreen = $true
        IsEnabled = $false
        ToggleState = $null
        IsSelected = $null
    }
    try {
        $current = $element.Current
        $record.ControlType = Get-ControlTypeName $element
        $record.Name = [string]$current.Name
        $record.ClassName = [string]$current.ClassName
        $record.AutomationId = [string]$current.AutomationId
        $record.IsKeyboardFocusable = [bool]$current.IsKeyboardFocusable
        $record.IsOffscreen = [bool]$current.IsOffscreen
        $record.IsEnabled = [bool]$current.IsEnabled
    } catch {
        # Element went away while walking (window closing); keep the partial record.
        $record.ClassName = '<unavailable>'
    }
    try {
        $pattern = $null
        if ($element.TryGetCurrentPattern($TogglePattern, [ref]$pattern)) {
            $record.ToggleState = [string]$pattern.Current.ToggleState
        }
    } catch { }
    try {
        $pattern = $null
        if ($element.TryGetCurrentPattern($SelectionItemPattern, [ref]$pattern)) {
            $record.IsSelected = [bool]$pattern.Current.IsSelected
        }
    } catch { }
    $script:nodes.Add([pscustomobject]$record)
}

function Walk-Tree($root) {
    $stack = New-Object System.Collections.Stack
    $stack.Push(@($root, 0))
    while ($stack.Count -gt 0) {
        $pair = $stack.Pop()
        $element = $pair[0]
        $depth = [int]$pair[1]
        Add-Node $element $depth
        try {
            $child = $walker.GetFirstChild($element)
            while ($null -ne $child) {
                $stack.Push(@($child, ($depth + 1)))
                $child = $walker.GetNextSibling($child)
            }
        } catch { }
    }
}

$tempRoot = $null
$launched = $null
$windowTitles = New-Object System.Collections.Generic.List[string]

try {
    if ($Exe) {
        if (-not (Test-Path -LiteralPath $Exe)) {
            throw "Executable not found: $Exe"
        }
        $tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("hfs-uia-smoke-" + [guid]::NewGuid().ToString('N'))
        New-Item -ItemType Directory -Path $tempRoot | Out-Null
        $configDir = Join-Path $tempRoot 'config'
        $logDir = Join-Path $tempRoot 'logs'
        New-Item -ItemType Directory -Path $configDir, $logDir | Out-Null

        $psi = New-Object System.Diagnostics.ProcessStartInfo
        $psi.FileName = $Exe
        $psi.UseShellExecute = $false
        if ($ProjectPath) { $psi.ArgumentList.Add($ProjectPath) }
        $psi.EnvironmentVariables['HIFISHIFTER_CONFIG_DIR'] = $configDir
        $psi.EnvironmentVariables['HIFISHIFTER_LOG_DIR'] = $logDir
        $launched = [System.Diagnostics.Process]::Start($psi)
        $ProcessId = $launched.Id

        $deadline = (Get-Date).AddSeconds(60)
        while ((Get-Date) -lt $deadline) {
            if ($launched.HasExited) { throw "Launched process exited early (code $($launched.ExitCode))" }
            $launched.Refresh()
            if ($launched.MainWindowHandle -ne [IntPtr]::Zero) { break }
            Start-Sleep -Milliseconds 500
        }
        $launched.Refresh()
        if ($launched.MainWindowHandle -eq [IntPtr]::Zero) { throw 'Timed out waiting for the app window' }
    }

    # Poll instead of one fixed sleep: in a debug build the Vite page hydrates
    # after the window already exists. Reading too early sees WebView2's
    # "connection refused" error page, which is not a product accessibility
    # result. Keep reading until the timeline semantic Tree appears.
    $deadline = (Get-Date).AddSeconds([Math]::Max($WaitSeconds, 1))
    do {
        $script:nodes.Clear()
        $windowTitles.Clear()
        if ($WindowHandle) {
            $rootElement = $AE::FromHandle([IntPtr]$WindowHandle)
            try { $windowTitles.Add([string]$rootElement.Current.Name) } catch { }
            Walk-Tree $rootElement
        } else {
            $root = $AE::RootElement
            $condition = New-Object System.Windows.Automation.PropertyCondition($AE::ProcessIdProperty, [int]$ProcessId)
            $windows = $root.FindAll($TS::Children, $condition)
            if ($windows.Count -eq 0) {
                if ((Get-Date) -lt $deadline) { Start-Sleep -Milliseconds 500; continue }
                throw "No top-level UIA windows found for process $ProcessId"
            }
            foreach ($window in $windows) {
                try { $windowTitles.Add([string]$window.Current.Name) } catch { }
                Walk-Tree $window
            }
        }
        $readyTrees = @($script:nodes | Where-Object { $_.ControlType -eq 'ControlType.Tree' }).Count
        if ($readyTrees -gt 0 -or (Get-Date) -ge $deadline) { break }
        Start-Sleep -Milliseconds 500
    } while ($true)

    $nodes = $script:nodes.ToArray()
    $documents = @($nodes | Where-Object { $_.ControlType -eq 'ControlType.Document' })
    $trees = @($nodes | Where-Object { $_.ControlType -eq 'ControlType.Tree' })
    $treeItems = @($nodes | Where-Object { $_.ControlType -eq 'ControlType.TreeItem' })
    $unnamedAll = @($nodes | Where-Object {
        $_.IsKeyboardFocusable -and -not $_.IsOffscreen -and [string]::IsNullOrWhiteSpace($_.Name)
    })
    $unnamed = @($unnamedAll | Where-Object { $AllowUnnamedClass -notcontains $_.ClassName })
    $unnamedAllowed = @($unnamedAll | Where-Object { $AllowUnnamedClass -contains $_.ClassName })
    $initializing = @($nodes | Where-Object { $_.Name -match 'initializing' })
    $initializingTitles = @($windowTitles | Where-Object { $_ -match 'initializing' })

    $failures = New-Object System.Collections.Generic.List[string]
    if ($documents.Count -eq 0) { $failures.Add('No UIA Document was exposed') }
    if ($trees.Count -eq 0) { $failures.Add('No UIA Tree (timeline semantic layer) was exposed') }
    if ($RequireTreeItem -and $treeItems.Count -eq 0) { $failures.Add('Timeline tree has no treeitem (clip) nodes') }
    if ($unnamed.Count -gt $MaxUnnamedFocusable) {
        $failures.Add("Unnamed focusable controls: $($unnamed.Count) > allowed $MaxUnnamedFocusable")
    }
    if ($initializing.Count -gt 0 -or $initializingTitles.Count -gt 0) {
        $failures.Add('Window or node name still contains "initializing"')
    }

    $report = [ordered]@{
        Timestamp = (Get-Date).ToString('o')
        ProcessId = $ProcessId
        WindowTitles = @($windowTitles)
        NodeCount = $nodes.Count
        DocumentCount = $documents.Count
        TreeCount = $trees.Count
        TreeItemCount = $treeItems.Count
        TreeNames = @($trees | ForEach-Object { $_.Name })
        UnnamedFocusableCount = $unnamed.Count
        UnnamedFocusable = @($unnamed | Select-Object -First 50 | ForEach-Object {
            [ordered]@{ ControlType = $_.ControlType; ClassName = $_.ClassName; AutomationId = $_.AutomationId }
        })
        UnnamedFocusableAllowedCount = $unnamedAllowed.Count
        UnnamedFocusableAllowed = @($unnamedAllowed | Select-Object -First 50 | ForEach-Object {
            [ordered]@{ ControlType = $_.ControlType; ClassName = $_.ClassName; AutomationId = $_.AutomationId }
        })
        HasInitializingName = ($initializing.Count -gt 0 -or $initializingTitles.Count -gt 0)
        Failures = @($failures)
        Passed = ($failures.Count -eq 0)
    }
    $json = $report | ConvertTo-Json -Depth 6
    if ($Output) {
        $dir = Split-Path -Parent $Output
        if ($dir) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
        Set-Content -LiteralPath $Output -Value $json -Encoding UTF8
    }
    Write-Output $json
    if ($failures.Count -gt 0 -and -not $ReportOnly) { exit 1 }
    exit 0
} finally {
    if ($launched) {
        try { if (-not $launched.HasExited) { $launched.Kill($true) } } catch { }
        try { $launched.WaitForExit(10000) | Out-Null } catch { }
    }
    if ($tempRoot -and (Test-Path -LiteralPath $tempRoot)) {
        $resolved = (Resolve-Path -LiteralPath $tempRoot).Path
        $tempBase = [System.IO.Path]::GetTempPath().TrimEnd('\', '/')
        if ($resolved.StartsWith($tempBase, [System.StringComparison]::OrdinalIgnoreCase) -and (Split-Path -Leaf $resolved) -like 'hfs-uia-smoke-*') {
            Remove-Item -LiteralPath $resolved -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}
