<#
.SYNOPSIS
Register or render Windows Scheduled Tasks for Recallkeeper MCP.

.DESCRIPTION
Generates Windows Task Scheduler XML for:
  - Recallkeeper-MCP    (at logon)
  - Recallkeeper-Backup (daily at 03:15)
  - Recallkeeper-Ingest (daily at 02:30)
  - Recallkeeper-Audit  (weekly on Monday at 06:30)

With -RenderOnly <Dir>, writes the four XML files into <Dir> with zero side
effects outside <Dir>.
#>
[CmdletBinding()]
param(
    [string]$RenderOnly = "",
    [string]$RepoRoot = "",
    [string]$DataDir = "",
    [string]$TokenFile = "",
    [string]$HostAddress = "127.0.0.1",
    [int]$Port = 47840,
    [string]$PythonExe = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($RepoRoot)) {
    $RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
}
if ([string]::IsNullOrWhiteSpace($DataDir)) {
    if (-not [string]::IsNullOrWhiteSpace($env:RECALLKEEPER_DATA_DIR)) {
        $DataDir = $env:RECALLKEEPER_DATA_DIR
    } elseif (-not [string]::IsNullOrWhiteSpace($env:NEURALINK_DATA_DIR)) {
        $DataDir = $env:NEURALINK_DATA_DIR
    } elseif (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        $DataDir = Join-Path $env:LOCALAPPDATA "Recallkeeper"
    } elseif (-not [string]::IsNullOrWhiteSpace($env:APPDATA)) {
        $DataDir = Join-Path $env:APPDATA "Recallkeeper"
    } else {
        $DataDir = Join-Path $RepoRoot "data"
    }
}
if ([string]::IsNullOrWhiteSpace($TokenFile)) {
    if (-not [string]::IsNullOrWhiteSpace($env:RECALLKEEPER_TOKEN_FILE)) {
        $TokenFile = $env:RECALLKEEPER_TOKEN_FILE
    } else {
        $TokenFile = Join-Path $DataDir "token"
    }
}
if ([string]::IsNullOrWhiteSpace($PythonExe)) {
    $PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
}
if ($Port -lt 1 -or $Port -gt 65535) {
    throw "Port must be between 1 and 65535 (got $Port)."
}

function Escape-XmlText {
    param([string]$Value)
    return [System.Security.SecurityElement]::Escape($Value)
}

function New-TaskXml {
    param(
        [Parameter(Mandatory = $true)][string]$Description,
        [Parameter(Mandatory = $true)][string]$TriggerXml,
        [Parameter(Mandatory = $true)][string]$Command,
        [Parameter(Mandatory = $true)][string]$Arguments,
        [Parameter(Mandatory = $true)][string]$WorkingDirectory,
        [Parameter(Mandatory = $true)][string]$ExecutionTimeLimit,
        [string]$RestartXml = ""
    )
    $escDesc = Escape-XmlText $Description
    $escCmd = Escape-XmlText $Command
    $escArgs = Escape-XmlText $Arguments
    $escCwd = Escape-XmlText $WorkingDirectory
    return @"
<?xml version="1.0" encoding="UTF-8"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo>
    <Description>$escDesc</Description>
  </RegistrationInfo>
  <Triggers>
    $TriggerXml
  </Triggers>
  <Principals>
    <Principal id="Author">
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>LeastPrivilege</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <StartWhenAvailable>true</StartWhenAvailable>
    <ExecutionTimeLimit>$ExecutionTimeLimit</ExecutionTimeLimit>
    <Enabled>true</Enabled>
    <Hidden>true</Hidden>
    $RestartXml
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>$escCmd</Command>
      <Arguments>$escArgs</Arguments>
      <WorkingDirectory>$escCwd</WorkingDirectory>
    </Exec>
  </Actions>
</Task>
"@
}

$backupCode = 'import datetime, sqlite3; from recallkeeper_mcp.config import load_settings; s = load_settings(); d = s.data_dir / "backups"; d.mkdir(parents=True, exist_ok=True); stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ"); dest = d / ("recallkeeper-" + stamp + ".db"); src = sqlite3.connect(str(s.db_path)); dst = sqlite3.connect(str(dest)); src.backup(dst); dst.close(); src.close()'
$backupArgs = '-c "' + $backupCode.Replace('"', '\"') + '"'

$tasks = @(
    @{
        Name = "Recallkeeper-MCP"
        Xml = New-TaskXml `
            -Description "Recallkeeper MCP shared memory server" `
            -TriggerXml "<LogonTrigger><Enabled>true</Enabled></LogonTrigger>" `
            -Command $PythonExe `
            -Arguments "-m recallkeeper_mcp.entry serve" `
            -WorkingDirectory $RepoRoot `
            -ExecutionTimeLimit "PT0S" `
            -RestartXml "<RestartOnFailure><Interval>PT1M</Interval><Count>3</Count></RestartOnFailure>"
    },
    @{
        Name = "Recallkeeper-Backup"
        Xml = New-TaskXml `
            -Description "Recallkeeper MCP nightly SQLite backup" `
            -TriggerXml "<CalendarTrigger><StartBoundary>2026-01-01T03:15:00</StartBoundary><Enabled>true</Enabled><ScheduleByDay><DaysInterval>1</DaysInterval></ScheduleByDay></CalendarTrigger>" `
            -Command $PythonExe `
            -Arguments $backupArgs `
            -WorkingDirectory $RepoRoot `
            -ExecutionTimeLimit "PT1H"
    },
    @{
        Name = "Recallkeeper-Ingest"
        Xml = New-TaskXml `
            -Description "Recallkeeper MCP nightly inbox ingest and upkeep" `
            -TriggerXml "<CalendarTrigger><StartBoundary>2026-01-01T02:30:00</StartBoundary><Enabled>true</Enabled><ScheduleByDay><DaysInterval>1</DaysInterval></ScheduleByDay></CalendarTrigger>" `
            -Command $PythonExe `
            -Arguments "-m recallkeeper_mcp.entry ingest-inbox" `
            -WorkingDirectory $RepoRoot `
            -ExecutionTimeLimit "PT1H"
    },
    @{
        Name = "Recallkeeper-Audit"
        Xml = New-TaskXml `
            -Description "Recallkeeper MCP weekly contradiction and stale-memory audit" `
            -TriggerXml "<CalendarTrigger><StartBoundary>2026-01-05T06:30:00</StartBoundary><Enabled>true</Enabled><ScheduleByWeek><DaysOfWeek><Monday /></DaysOfWeek><WeeksInterval>1</WeeksInterval></ScheduleByWeek></CalendarTrigger>" `
            -Command $PythonExe `
            -Arguments "-m recallkeeper_mcp.entry audit --trigger timer" `
            -WorkingDirectory $RepoRoot `
            -ExecutionTimeLimit "PT1H"
    }
)

$utf8NoBom = [System.Text.UTF8Encoding]::new($false)

if (-not [string]::IsNullOrWhiteSpace($RenderOnly)) {
    New-Item -ItemType Directory -Path $RenderOnly -Force | Out-Null
    foreach ($task in $tasks) {
        $outPath = Join-Path $RenderOnly ($task.Name + ".xml")
        [System.IO.File]::WriteAllText($outPath, $task.Xml + "`n", $utf8NoBom)
    }
    Write-Output "Rendered $($tasks.Count) Windows Scheduled Task XML files into $RenderOnly"
    return
}

if ($env:OS -ne "Windows_NT") {
    throw "scripts/install-windows-tasks.ps1 requires Windows (use -RenderOnly <Dir> on other systems)."
}

[Environment]::SetEnvironmentVariable("RECALLKEEPER_DATA_DIR", $DataDir, "User")
[Environment]::SetEnvironmentVariable("RECALLKEEPER_TOKEN_FILE", $TokenFile, "User")
[Environment]::SetEnvironmentVariable("RECALLKEEPER_HOST", $HostAddress, "User")
[Environment]::SetEnvironmentVariable("RECALLKEEPER_PORT", [string]$Port, "User")

foreach ($task in $tasks) {
    Register-ScheduledTask -TaskName $task.Name -Xml $task.Xml -Force | Out-Null
}
Write-Output "Registered $($tasks.Count) Recallkeeper Windows Scheduled Tasks."
