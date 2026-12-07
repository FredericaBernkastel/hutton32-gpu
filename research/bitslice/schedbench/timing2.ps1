# Second gate-order timing: does pinning each gate's value keep the scheduled order through LLVM's
# machine scheduler, and does that pay? Run on 2026-12-07 by the GHL session (logs in
# research/logs/2026-12-07/gate-order: timing2.tsv, summary2.tsv, decision.tsv).
#
# Both builds of the bench beside this script are made the way GHL builds its circuits: no
# crate-wide target feature (RUSTFLAGS cleared), the circuit a generic #[inline(always)] function
# over the word type, inlined into an #[target_feature(enable = "avx2")] entry point per network
# (DEPTHBENCH_MODE=ghl).
#   * plain: the generated code as GHL emits it (DEPTHBENCH_PIN=0);
#   * pin:   every gate but a NOT calls Word::pin on its value (DEPTHBENCH_PIN=trait); for the AVX2
#            word that calls an #[target_feature(enable = "avx")] #[inline] helper holding
#            asm!("", inout(ymm_reg) v, options(nomem, nostack, preserves_flags)), which is inlined
#            into the entry point; for u64, asm! with inout(reg) in the method itself.
# Each times all networks in both orders (<rule>.before as embedded, <rule>.after scheduled).
#
# Same procedure as timing.ps1: display woken and kept on (SetThreadExecutionState; no power setting
# changed), ROUNDS rounds, in each round both builds, each network's two orders back to back, u64
# and AVX2, best of 3 runs of SECONDS s. Writes OUT\timing2.tsv and OUT\summary2.tsv and prints the
# summary.
#
# usage (PowerShell, any directory):
#   & C:\git\rust\hutton32-gpu\research\bitslice\schedbench\timing2.ps1 [-Rounds 6] [-Seconds 0.05] [-Nets DIR] [-Out DIR]
# NETS (default research\out\schedule\nets) holds the netlists, <rule>.before.netlist and
# <rule>.after.netlist; OUT (default research\out\schedule) gets the results and holds asm.tsv, the
# stack moves counted in the compiled code, which the summary shows beside the times.
# Expected: two builds of 2-5 minutes, then about 80 s per round (8 minutes with the defaults).
param([int]$Rounds = 6, [double]$Seconds = 0.05, [string]$Nets = '', [string]$Out = '')
$bench = $PSScriptRoot
$research = Split-Path (Split-Path $bench)
if ($Nets -eq '') { $Nets = Join-Path $research 'out\schedule\nets' }
if ($Out -eq '') { $Out = Join-Path $research 'out\schedule' }
New-Item -ItemType Directory -Force $Out | Out-Null
$variants = [ordered]@{ plain = '0'; pin = 'trait' }
Set-Location $bench
$env:DEPTHBENCH_NETS = $Nets
$env:DEPTHBENCH_MODE = 'ghl'
Remove-Item Env:RUSTFLAGS, Env:CARGO_ENCODED_RUSTFLAGS -ErrorAction SilentlyContinue
foreach ($v in $variants.Keys) {
  $env:DEPTHBENCH_PIN = $variants[$v]
  $env:CARGO_TARGET_DIR = "$bench\target_run2_$v"
  cargo build --release
  if ($LASTEXITCODE -ne 0) { throw "build of $v failed" }
}
Remove-Item Env:CARGO_TARGET_DIR, Env:DEPTHBENCH_PIN, Env:DEPTHBENCH_MODE

Add-Type -Namespace Sched -Name Power -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);
[DllImport("user32.dll")] public static extern void mouse_event(uint f, int dx, int dy, uint d, System.UIntPtr e);
'@
[Sched.Power]::mouse_event(1, 1, 0, 0, [UIntPtr]::Zero)
[Sched.Power]::mouse_event(1, -1, 0, 0, [UIntPtr]::Zero)
[void][Sched.Power]::SetThreadExecutionState([uint32]'0x80000003')
Start-Sleep -Seconds 3
$lines = @("variant`tround`tnetwork`tinputs`toutputs`tgates`tdepth`tthr64_ns`tthr256_ns")
try {
  $t0 = Get-Date
  for ($r = 1; $r -le $Rounds; $r++) {
    foreach ($v in $variants.Keys) {
      $res = & "$bench\target_run2_$v\release\schedbench.exe" 1 $Seconds
      if ($LASTEXITCODE -ne 0) { throw "run of $v failed" }
      foreach ($l in ($res | Select-Object -Skip 1)) { $lines += "$v`t$r`t" + (($l -split "`t", 2)[1]) }
    }
    "round $r of $Rounds done after {0:N0} s" -f ((Get-Date) - $t0).TotalSeconds
  }
} finally {
  [void][Sched.Power]::SetThreadExecutionState([uint32]'0x80000000')
  $lines | Set-Content -Encoding utf8 "$Out\timing2.tsv"
}
python "$bench\summarize.py" "$Out" timing2.tsv summary2.tsv plain:ghl_plain pin:ghl_trait
