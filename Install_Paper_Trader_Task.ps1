$ErrorActionPreference = 'Stop'
$appDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $appDir '.venv\Scripts\python.exe'
$worker = Join-Path $appDir 'paper_trader.py'
$envFile = Join-Path $appDir '.env'

if (-not (Test-Path -LiteralPath $python)) {
    throw 'AutoPulse .venv was not found. Create it and install requirements.txt first.'
}
if (-not (Test-Path -LiteralPath $envFile)) {
    throw 'AutoPulse .env was not found. Copy .env.example to .env and add your Upstox token locally.'
}
$tokenConfigured = Select-String -LiteralPath $envFile -Pattern '^\s*UPSTOX_ACCESS_TOKEN\s*=\s*[^\s#]+' -Quiet
if (-not $tokenConfigured) {
    throw 'UPSTOX_ACCESS_TOKEN is empty in .env. Add the token locally; do not put it in this script.'
}

$taskName = 'AutoPulse Paper Trader'
$action = New-ScheduledTaskAction -Execute $python -Argument ('"' + $worker + '"') -WorkingDirectory $appDir
$trigger = New-ScheduledTaskTrigger -AtLogOn -User ($env:USERDOMAIN + '\' + $env:USERNAME)
$principal = New-ScheduledTaskPrincipal -UserId ($env:USERDOMAIN + '\' + $env:USERNAME) -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Days 0) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 2)
Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger -Principal $principal -Settings $settings -Force | Out-Null
Start-ScheduledTask -TaskName $taskName
Write-Host 'AutoPulse Paper Trader is installed and started for this Windows login.'
Write-Host 'It runs in simulation-only mode. Logs: data\paper_trader.log. Stop it with Stop_Paper_Trader_Task.ps1.'
