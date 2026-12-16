$ErrorActionPreference = 'Stop'
$taskName = 'AutoPulse Paper Trader'
Stop-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
Unregister-ScheduledTask -TaskName $taskName -Confirm:$false -ErrorAction SilentlyContinue
Write-Host 'AutoPulse Paper Trader has been stopped and removed from Windows Task Scheduler.'
