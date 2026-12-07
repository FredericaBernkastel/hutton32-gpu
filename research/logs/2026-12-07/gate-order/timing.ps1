# AVX2 (and u64) time per gate of GHL's embedded networks: each in its order as embedded
# (<rule>.before) and in the order netlist-schedule gives it (<rule>.after), the same gates proven
# equal, each compiled two ways: LLVM's defaults ("default") and with LLVM's machine scheduler off
# ("nomisched", -C llvm-args=-enable-misched=false), which otherwise reorders the gates of large
# networks by itself. For the GHL session to run on a quiet machine.
#
# What it does: builds research/out/schedule/bench (a copy of research/bitslice/depthbench that
# times throughput only) once per variant with -C target-cpu=native, wakes the display and keeps it
# on for the run (SetThreadExecutionState; no power setting changed), then ROUNDS rounds; in every
# round each variant times every network in both orders, one order right after the other. Each time
# is the best of 3 runs of SECONDS s. Writes timing.tsv (every round) and summary.tsv (best of the
# rounds), and prints the summary.
#
# usage (PowerShell, any directory):
#   & C:\git\rust\hutton32-gpu\research\out\schedule\timing.ps1 [-Rounds 6] [-Seconds 0.05]
# Expected: two builds of 2-5 minutes each, then about 1 minute per round and variant (12 minutes
# with the defaults; -Rounds 4 for 8).
param([int]$Rounds = 6, [double]$Seconds = 0.05)
$here = 'C:\git\rust\hutton32-gpu\research\out\schedule'
$variants = [ordered]@{ default = ''; nomisched = ' -C llvm-args=-enable-misched=false' }
Set-Location "$here\bench"
$env:DEPTHBENCH_NETS = "$here\nets"
foreach ($v in $variants.Keys) {
  $env:RUSTFLAGS = '-C target-cpu=native' + $variants[$v]
  $env:CARGO_TARGET_DIR = "$here\bench\target_run_$v"
  cargo build --release
  if ($LASTEXITCODE -ne 0) { throw "build of $v failed" }
}
Remove-Item Env:CARGO_TARGET_DIR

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
      $out = & "$here\bench\target_run_$v\release\schedbench.exe" 1 $Seconds
      if ($LASTEXITCODE -ne 0) { throw "run of $v failed" }
      foreach ($l in ($out | Select-Object -Skip 1)) { $lines += "$v`t$r`t" + (($l -split "`t", 2)[1]) }
    }
    "round $r of $Rounds done after {0:N0} s" -f ((Get-Date) - $t0).TotalSeconds
  }
} finally {
  [void][Sched.Power]::SetThreadExecutionState([uint32]'0x80000000')
  $lines | Set-Content -Encoding utf8 "$here\timing.tsv"
}
python "$here\summarize.py" "$here"
