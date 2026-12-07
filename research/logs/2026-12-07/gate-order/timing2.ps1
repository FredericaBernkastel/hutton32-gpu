# Second gate-order timing: does pinning each gate's value keep the scheduled order through LLVM's
# machine scheduler, and does that pay? Both builds of research/out/schedule/bench are made the way
# GHL builds its circuits: no crate-wide target feature (RUSTFLAGS cleared), the circuit a generic
# #[inline(always)] function over the word type, inlined into an #[target_feature(enable = "avx2")]
# entry point per network (DEPTHBENCH_MODE=ghl).
#   * plain: the generated code as GHL emits it (DEPTHBENCH_PIN=0);
#   * pin:   every gate but a NOT calls Word::pin on its value (DEPTHBENCH_PIN=trait); for the AVX2
#            word that calls an #[target_feature(enable = "avx")] #[inline] helper holding
#            asm!("", inout(ymm_reg) v, options(nomem, nostack, preserves_flags)), which is inlined
#            into the entry point; for u64, asm! with inout(reg) in the method itself.
# Each times all 42 networks in both orders (<rule>.before as embedded, <rule>.after scheduled).
# For the GHL session to run on a quiet machine.
#
# Same procedure as timing.ps1: display woken and kept on (SetThreadExecutionState; no power setting
# changed), ROUNDS rounds, in each round both builds, each network's two orders back to back, u64
# and AVX2, best of 3 runs of SECONDS s. Writes timing2.tsv and summary2.tsv, prints the summary.
#
# usage (PowerShell, any directory):
#   & C:\git\rust\hutton32-gpu\research\out\schedule\timing2.ps1 [-Rounds 6] [-Seconds 0.05]
# Expected: two builds of 2-5 minutes, then about 80 s per round (8 minutes with the defaults).
param([int]$Rounds = 6, [double]$Seconds = 0.05)
$here = 'C:\git\rust\hutton32-gpu\research\out\schedule'
$variants = [ordered]@{ plain = '0'; pin = 'trait' }
Set-Location "$here\bench"
$env:DEPTHBENCH_NETS = "$here\nets"
$env:DEPTHBENCH_MODE = 'ghl'
Remove-Item Env:RUSTFLAGS, Env:CARGO_ENCODED_RUSTFLAGS -ErrorAction SilentlyContinue
foreach ($v in $variants.Keys) {
  $env:DEPTHBENCH_PIN = $variants[$v]
  $env:CARGO_TARGET_DIR = "$here\bench\target_run2_$v"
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
      $out = & "$here\bench\target_run2_$v\release\schedbench.exe" 1 $Seconds
      if ($LASTEXITCODE -ne 0) { throw "run of $v failed" }
      foreach ($l in ($out | Select-Object -Skip 1)) { $lines += "$v`t$r`t" + (($l -split "`t", 2)[1]) }
    }
    "round $r of $Rounds done after {0:N0} s" -f ((Get-Date) - $t0).TotalSeconds
  }
} finally {
  [void][Sched.Power]::SetThreadExecutionState([uint32]'0x80000000')
  $lines | Set-Content -Encoding utf8 "$here\timing2.tsv"
}
python "$here\summarize.py" "$here" timing2.tsv summary2.tsv plain:ghl_plain pin:ghl_trait
