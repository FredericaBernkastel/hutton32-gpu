# First gate-order timing: AVX2 (and u64) time per gate of GHL's embedded networks, each in its
# order as embedded (<rule>.before) and in the order netlist-schedule gives it (<rule>.after), the
# same gates proven equal, each compiled two ways: LLVM's defaults ("default") and with LLVM's
# machine scheduler off ("nomisched", -C llvm-args=-enable-misched=false), which otherwise reorders
# the gates of large networks by itself. Run on 2026-12-07 by the GHL session (logs in
# research/logs/2026-12-07/gate-order: timing.tsv, summary.tsv).
#
# What it does: builds the bench beside this script (a copy of research/bitslice/depthbench that
# times throughput only) once per variant, as that run did: AVX2 for the whole crate
# (-C target-cpu=native), plain entry points (DEPTHBENCH_MODE=crate). Then it wakes the display and
# keeps it on for the run (SetThreadExecutionState; no power setting changed) and runs ROUNDS
# rounds; in every round each variant times every network in both orders, one order right after
# the other. Each time is the best of 3 runs of SECONDS s. Writes OUT\timing.tsv (every round) and
# OUT\summary.tsv (best of the rounds), and prints the summary.
#
# usage (PowerShell, any directory):
#   & C:\git\rust\hutton32-gpu\research\bitslice\schedbench\timing.ps1 [-Rounds 6] [-Seconds 0.05] [-Nets DIR] [-Out DIR]
# NETS (default research\out\schedule\nets) holds the netlists, <rule>.before.netlist and
# <rule>.after.netlist; OUT (default research\out\schedule) gets the results and holds asm.tsv, the
# stack moves counted in the compiled code, which the summary shows beside the times.
# Expected: two builds of 2-5 minutes each, then about 1 minute per round and variant.
param([int]$Rounds = 6, [double]$Seconds = 0.05, [string]$Nets = '', [string]$Out = '')
$bench = $PSScriptRoot
$research = Split-Path (Split-Path $bench)
if ($Nets -eq '') { $Nets = Join-Path $research 'out\schedule\nets' }
if ($Out -eq '') { $Out = Join-Path $research 'out\schedule' }
New-Item -ItemType Directory -Force $Out | Out-Null
$variants = [ordered]@{ default = ''; nomisched = ' -C llvm-args=-enable-misched=false' }
Set-Location $bench
$env:DEPTHBENCH_NETS = $Nets
$env:DEPTHBENCH_MODE = 'crate'
$env:DEPTHBENCH_PIN = '0'
foreach ($v in $variants.Keys) {
  $env:RUSTFLAGS = '-C target-cpu=native' + $variants[$v]
  $env:CARGO_TARGET_DIR = "$bench\target_run_$v"
  cargo build --release
  if ($LASTEXITCODE -ne 0) { throw "build of $v failed" }
}
Remove-Item Env:CARGO_TARGET_DIR, Env:DEPTHBENCH_MODE, Env:DEPTHBENCH_PIN, Env:RUSTFLAGS

Add-Type -Namespace Sched -Name Power -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);
[DllImport("user32.dll")] public static extern void mouse_event(uint f, int dx, int dy, uint d, System.UIntPtr e);
'@
# wake the display (a one-pixel mouse move there and back), keep it and the system on
[Sched.Power]::mouse_event(1, 1, 0, 0, [UIntPtr]::Zero)
[Sched.Power]::mouse_event(1, -1, 0, 0, [UIntPtr]::Zero)
[void][Sched.Power]::SetThreadExecutionState([uint32]'0x80000003')
Start-Sleep -Seconds 3
$lines = @("variant`tround`tnetwork`tinputs`toutputs`tgates`tdepth`tthr64_ns`tthr256_ns")
try {
  $t0 = Get-Date
  for ($r = 1; $r -le $Rounds; $r++) {
    foreach ($v in $variants.Keys) {
      $res = & "$bench\target_run_$v\release\schedbench.exe" 1 $Seconds
      if ($LASTEXITCODE -ne 0) { throw "run of $v failed" }
      foreach ($l in ($res | Select-Object -Skip 1)) { $lines += "$v`t$r`t" + (($l -split "`t", 2)[1]) }
    }
    "round $r of $Rounds done after {0:N0} s" -f ((Get-Date) - $t0).TotalSeconds
  }
} finally {
  [void][Sched.Power]::SetThreadExecutionState([uint32]'0x80000000')
  $lines | Set-Content -Encoding utf8 "$Out\timing.tsv"
}
python "$bench\summarize.py" "$Out"
