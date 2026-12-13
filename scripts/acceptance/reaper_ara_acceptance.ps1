<#
  reaper_ara_acceptance.ps1 —— 判读 reaper_ara_acceptance.lua 的采样与插件日志。

  【为什么要有它】方案 §8.3 的验收指标（粘贴时宿主线程的最长单次阻塞、全工程枚举
  次数、日志体积）在真机上都是**读数**，而读数只有被比对才有意义。脚本做两件事：
  把 JSON 里的宿主侧事实与阈值比一次，把插件日志里的故障信号数一遍。

  【用法】
    pwsh scripts/acceptance/reaper_ara_acceptance.ps1
    pwsh scripts/acceptance/reaper_ara_acceptance.ps1 -Report <json> -LogPath <log>

  两个参数都可以省略：省略时取 %TEMP% 里最新的 hifishifter-acceptance-*.json，
  以及插件日志目录里最新的 plugin-*.log（%LOCALAPPDATA%/HiFiShifter/logs）。

  【它断言什么、不断言什么】
  断言的都是**客观事实**：宿主有没有为这次操作建撤销点、粘贴期间插件有没有报
  marshal 超时、清单枚举有没有中途作废。
  不断言的是"end_editing 单次耗时 < 16 ms"：日志里没有这个读数，而用整个场景的
  墙钟时间冒充它会让这条指标看起来通过了却什么都没证明。场景耗时只打印，不判定。
#>
[CmdletBinding()]
param(
    [string]$Report,
    [string]$LogPath
)

$ErrorActionPreference = 'Stop'

function Get-LatestFile([string]$Directory, [string]$Pattern) {
    if (-not (Test-Path -LiteralPath $Directory)) { return $null }
    Get-ChildItem -LiteralPath $Directory -Filter $Pattern -File |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First 1
}

if (-not $Report) {
    $temp = if ($env:TEMP) { $env:TEMP } else { $env:TMP }
    $latest = Get-LatestFile $temp 'hifishifter-acceptance-*.json'
    if (-not $latest) {
        throw '找不到验收采样：先在 REAPER 里跑 scripts/acceptance/reaper_ara_acceptance.lua'
    }
    $Report = $latest.FullName
}
if (-not $LogPath) {
    $logDir = [IO.Path]::Combine($env:LOCALAPPDATA, 'HiFiShifter', 'logs')
    if ($env:HIFISHIFTER_LOG_DIR) { $logDir = $env:HIFISHIFTER_LOG_DIR }
    $latest = Get-LatestFile $logDir 'plugin-*.log'
    if (-not $latest) {
        throw "找不到插件日志（目录：$logDir），可用 -LogPath 指定"
    }
    $LogPath = $latest.FullName
}

Write-Host "report: $Report"
Write-Host "log:    $LogPath"

$sample = Get-Content -LiteralPath $Report -Raw | ConvertFrom-Json
$log = Get-Content -LiteralPath $LogPath -Raw

$failures = New-Object System.Collections.Generic.List[string]
function Assert-True([bool]$Condition, [string]$Message) {
    if ($Condition) {
        Write-Host "  [OK]   $Message" -ForegroundColor Green
    } else {
        Write-Host "  [FAIL] $Message" -ForegroundColor Red
        $script:failures.Add($Message)
    }
}

function Get-Scenario([string]$Name) {
    $sample.scenarios | Where-Object { $_.scenario -eq $Name } | Select-Object -First 1
}

Write-Host ''
Write-Host '== 宿主侧事实'

$paste = Get-Scenario 'paste'
if ($paste) {
    Assert-True ($paste.items_after -gt $paste.items_before) '粘贴之后 item 数必须增加'
    Assert-True ($paste.undo_entry_after -ne $paste.undo_entry_before) '粘贴必须在宿主撤销栈里留下一步'
    Assert-True ($paste.state_change_count_delta -gt 0) '粘贴必须推进工程状态计数'
    Write-Host ("  [info] 粘贴场景墙钟 {0} ms（不断言：它含宿主自身的绘制与磁盘）" -f $paste.elapsed_ms)
}

$delete = Get-Scenario 'delete'
if ($delete) {
    Assert-True ($delete.items_after -lt $delete.items_before) '删除之后 item 数必须减少'
    Assert-True ($delete.undo_entry_after -ne $delete.undo_entry_before) '删除必须在宿主撤销栈里留下一步'
}

$move = Get-Scenario 'move-stretch'
if ($move) {
    Assert-True ($move.state_change_count_delta -gt 0) '移动/拉伸必须推进工程状态计数'
    Assert-True ($sample.geometry_moves -ge 1) '至少真的动过一个 item（否则场景什么都没测）'
}

$undo = Get-Scenario 'undo'
if ($undo) {
    Assert-True ($undo.state_change_count_delta -gt 0) '撤销必须推进工程状态计数'
}

Write-Host ''
Write-Host '== 插件日志里的故障信号'

# 【为什么这三条是硬断言】它们在方案 §8.3 里的目标值都是 0，而且都只在"宿主线程被
# 我们占住"或"枚举中途作废"时出现 —— 也就是用户看到的"粘贴一下，宿主卡十几秒"。
Assert-True (-not $log.Contains('[host] marshal timeout')) '日志里不得出现 [host] marshal timeout'
Assert-True (-not $log.Contains('inventory.aborted')) '日志里不得出现 inventory.aborted（枚举中途作废）'
Assert-True (-not $log.Contains('native response budget exceeded')) '日志里不得出现 native response budget exceeded'

# 【为什么这条只打印不判定】WP-5 之后日志应当自己报体量。一条都没有说明会话不足
# 一分钟（或自检没接上）；有的话把它抄出来，人工对照方案 §6.4 的 1.5 MB 目标。
$volumeLines = @($log.Split([char]10) | Where-Object { $_.Contains('[log] volume:') })
if ($volumeLines.Count -eq 0) {
    Write-Host '  [info] 日志里没有 [log] volume 行（会话不足一分钟，或体量自检没接上）'
} else {
    Write-Host ("  [info] 体量自检 {0} 条，最后一条：" -f $volumeLines.Count)
    Write-Host ("         " + $volumeLines[$volumeLines.Count - 1].TrimEnd())
}

Write-Host ''
if ($failures.Count -gt 0) {
    Write-Host ("验收未通过：{0} 项" -f $failures.Count) -ForegroundColor Red
    exit 1
}
Write-Host '验收通过。' -ForegroundColor Green
exit 0
