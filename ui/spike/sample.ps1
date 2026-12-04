# The CPU every process took while a spike window played: Windows' process counters, read every
# 5 s for -Seconds, averaged, in cores (a process's % Processor Time is per core, so 100 is one
# core). Unlike Get-Process this needs no elevation and sees the compositor (dwm) and services.
param([int]$Seconds, [string]$Out)
$n = [math]::Max(1, [int][math]::Floor($Seconds / 5))
$sets = Get-Counter -Counter '\Process(*)\% Processor Time' -SampleInterval 5 -MaxSamples $n
$sum = @{}
foreach ($set in $sets) {
  foreach ($c in $set.CounterSamples) {
    $k = $c.InstanceName
    if ($k -eq '_total' -or $k -eq 'idle') { continue }
    $k = $k -replace '#\d+$', ''
    if (-not $sum.ContainsKey($k)) { $sum[$k] = 0.0 }
    $sum[$k] += $c.CookedValue
  }
}
$sum.GetEnumerator() | Sort-Object Value -Descending | ForEach-Object { "{0}`t{1:F3}" -f $_.Key, ($_.Value / $n / 100) } | Out-File -Encoding utf8 $Out
