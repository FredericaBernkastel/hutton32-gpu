# Re-time GHL against Golly on the current build: the suite (ghl/tests/fixtures/vs_golly_suite.tsv,
# 56 cases) and bench-xl (ghl/tests/fixtures/bench_xl.tsv, 512 cases, split into two interleaved
# halves so that each batch stays well under 20 minutes). GHL runs in its two configurations, auto
# and gpu; Golly's times come from the caches (research/out/vs_golly/golly.tsv for the suite,
# bench-xl-golly.tsv for bench-xl), so Golly is not run again. Run by the GHL session on a quiet
# machine, after the other sessions agreed to hold their builds, tests and timing.
#
# What it does around the timing: wakes the display and keeps it and the system on
# (SetThreadExecutionState; no power setting changed), holds the system timer at 1 ms
# (timeBeginPeriod, after opting out of Windows 11's timer throttling for hidden processes; the
# request ends with this process), logs the timer resolution, and logs the total CPU load once a
# second to <part>-load.csv beside the results.
#
# usage (PowerShell):
#   & C:\git\rust\hutton32-gpu\research\logs\2026-12-07\retime\retime.ps1 -Part build
#   & ...\retime.ps1 -Part suite     # then xl1, then xl2
param([ValidateSet('build', 'suite', 'xl1', 'xl2')] [string]$Part = 'suite')
$ErrorActionPreference = 'Stop'
$root = 'C:\git\rust\hutton32-gpu'
$here = Join-Path $root 'research\logs\2026-12-07\retime'
Set-Location $root
$env:PYTHONIOENCODING = 'utf-8'
# rows reach the log as each case ends (a piped Python otherwise buffers several kilobytes)
$env:PYTHONUNBUFFERED = '1'

if ($Part -eq 'build') {
  cargo build --release -p ghl --example run
  if ($LASTEXITCODE -ne 0) { throw 'build of examples/run failed' }
  cargo build --release --manifest-path research\Cargo.toml
  if ($LASTEXITCODE -ne 0) { throw 'build of ca-research failed' }
  # the two halves of bench-xl, alternate lines, so that both hold runs of every length
  $cases = Get-Content -Encoding utf8 ghl\tests\fixtures\bench_xl.tsv | Where-Object { $_ -and -not $_.StartsWith('#') }
  $a = @(); $b = @()
  for ($i = 0; $i -lt $cases.Count; $i++) { if ($i % 2 -eq 0) { $a += $cases[$i] } else { $b += $cases[$i] } }
  # without a byte-order mark (Set-Content -Encoding utf8 writes one in PowerShell 5.1, and
  # vs_golly.py would read it as part of the first pattern's path)
  $noBom = New-Object System.Text.UTF8Encoding $false
  [IO.File]::WriteAllLines((Join-Path $here 'bench-xl-1-cases.tsv'), [string[]]$a, $noBom)
  [IO.File]::WriteAllLines((Join-Path $here 'bench-xl-2-cases.tsv'), [string[]]$b, $noBom)
  "bench-xl split: $($a.Count) + $($b.Count) cases"
  git -C $root rev-parse HEAD
  git -C $root status --short ghl | Measure-Object | ForEach-Object { "uncommitted files under ghl/: $($_.Count)" }
  return
}

Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class Quiet {
  [StructLayout(LayoutKind.Sequential)]
  public struct Throttle { public uint Version; public uint ControlMask; public uint StateMask; }
  [DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);
  [DllImport("user32.dll")] public static extern void mouse_event(uint f, int dx, int dy, uint d, UIntPtr e);
  [DllImport("kernel32.dll")] public static extern IntPtr GetCurrentProcess();
  [DllImport("kernel32.dll")] public static extern bool SetProcessInformation(IntPtr h, int cls, ref Throttle t, int size);
  [DllImport("winmm.dll")] public static extern uint timeBeginPeriod(uint p);
  [DllImport("winmm.dll")] public static extern uint timeEndPeriod(uint p);
  [DllImport("ntdll.dll")] public static extern int NtQueryTimerResolution(out uint min, out uint max, out uint cur);
  public static double TimerMs() { uint a, b, c; NtQueryTimerResolution(out a, out b, out c); return c / 10000.0; }
  public static bool IgnoreTimerThrottling() {
    // ProcessPowerThrottling = 4; PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION = 4
    Throttle t = new Throttle { Version = 1, ControlMask = 4, StateMask = 0 };
    return SetProcessInformation(GetCurrentProcess(), 4, ref t, Marshal.SizeOf(typeof(Throttle)));
  }
}
'@

# bench-xl cuts GHL off after 30 s, as research/tools/bench_xl.sh does (the paper's method); the
# suite keeps vs_golly.py's default (a hundred times Golly's time, at least 30 s, at most 600 s)
switch ($Part) {
  'suite' { $suite = 'ghl\tests\fixtures\vs_golly_suite.tsv'; $cache = 'research\out\vs_golly\golly.tsv'; $name = 'ghl-vs-golly-suite'; $timeout = '600' }
  'xl1'   { $suite = Join-Path $here 'bench-xl-1-cases.tsv'; $cache = 'research\out\vs_golly\bench-xl-golly.tsv'; $name = 'bench-xl-1'; $timeout = '30' }
  'xl2'   { $suite = Join-Path $here 'bench-xl-2-cases.tsv'; $cache = 'research\out\vs_golly\bench-xl-golly.tsv'; $name = 'bench-xl-2'; $timeout = '30' }
}
$out = Join-Path $here "$name.tsv"
$txt = Join-Path $here "$name.txt"
$csv = Join-Path $here "$name-load.csv"

$before = [Quiet]::TimerMs()
$opt = [Quiet]::IgnoreTimerThrottling()
[void][Quiet]::timeBeginPeriod(1)
[Quiet]::mouse_event(1, 1, 0, 0, [UIntPtr]::Zero)
[Quiet]::mouse_event(1, -1, 0, 0, [UIntPtr]::Zero)
[void][Quiet]::SetThreadExecutionState([uint32]'0x80000003')
Start-Sleep -Seconds 3
$header = "=== {0:yyyy-MM-dd HH:mm:ss} part $Part; timer {1} ms before, {2} ms held (throttling opt-out: {3}); display held on" -f (Get-Date), $before, [Quiet]::TimerMs(), $opt
$header | Set-Content -Encoding utf8 $txt
$header

$load = Start-Job -ArgumentList $csv -ScriptBlock {
  param($csv)
  'time,cpu_percent' | Set-Content -Encoding utf8 $csv
  while ($true) {
    $c = (Get-Counter '\Processor(_Total)\% Processor Time' -SampleInterval 1).CounterSamples[0].CookedValue
    ((Get-Date).ToString('HH:mm:ss') + ',' + [math]::Round($c, 1).ToString([cultureinfo]::InvariantCulture)) | Add-Content -Encoding utf8 $csv
  }
}
$t0 = Get-Date
try {
  "`$ python ghl\tests\fixtures\vs_golly.py --suite $suite --ghl auto,gpu --timeout $timeout --golly-cache $cache --out $out" | Add-Content -Encoding utf8 $txt
  # through cmd so that stderr arrives as plain lines (PowerShell 5.1 would turn it into errors)
  cmd /c "python ghl\tests\fixtures\vs_golly.py --suite `"$suite`" --ghl auto,gpu --timeout $timeout --golly-cache `"$cache`" --out `"$out`" 2>&1" |
    ForEach-Object { $_; Add-Content -Encoding utf8 -Path $txt -Value $_ }
  if ($LASTEXITCODE -ne 0) { throw "vs_golly.py exited with $LASTEXITCODE" }
} finally {
  Stop-Job $load; Remove-Job $load
  [void][Quiet]::timeEndPeriod(1)
  [void][Quiet]::SetThreadExecutionState([uint32]'0x80000000')
  $vals = @(Import-Csv $csv | ForEach-Object { [double]::Parse($_.cpu_percent, [cultureinfo]::InvariantCulture) })
  $mean = if ($vals.Count) { ($vals | Measure-Object -Average).Average } else { [double]::NaN }
  $tail = "=== part $Part done after {0:N0} s; mean CPU load {1:N1} % over {2} s" -f ((Get-Date) - $t0).TotalSeconds, $mean, $vals.Count
  $tail | Add-Content -Encoding utf8 $txt
  $tail
}
