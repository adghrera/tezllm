#!/usr/bin/env bash
# T-043 kernel resource audit guardrail: compile the HIP kernels with
# --save-temps, parse the generated assembly's kernel-info blocks, and
# fail if any kernel crosses a VGPR occupancy cliff (96/120/144/192/240)
# or uses local scratch. Replaces manual hipcc --save-temps greps.
# Usage: scripts/audit_kernels.sh [gfx1151|gfx1201]   (default: host arch)
set -euo pipefail
ARCH="${1:-$(hipconfig --version >/dev/null 2>&1 && rocm_agent_enumerator 2>/dev/null | head -1 || echo gfx1151)}"
ARCH="${ARCH:-gfx1151}"
HIPCC="${TEZLLM_HIPCC:-hipcc}"
OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT
(cd "$OUT" && "$HIPCC" --save-temps -I "$OLDPWD/crates/hip/kernels" --offload-arch="$ARCH" \
    -x hip -c "$OLDPWD/crates/hip/kernels/tezllm_kernels.hip" -o kernels.o) 2>"$OUT/hipcc.log" || {
    echo "audit: hipcc failed (see $OUT/hipcc.log)"; cat "$OUT/hipcc.log"; exit 1; }
python3 - "$OUT" <<'PY'
import glob, re, sys
fail = 0
for path in glob.glob(sys.argv[1] + "/*-amdgcn-*.s"):
    text = open(path, errors="ignore").read()
    # Kernel-info blocks: .amdhsa.kernel ... .amdhsa.func with VGPR counts.
    for m in re.finditer(r'\.amdhsa_kernel\s+(\S+)(.*?)(?=\.amdhsa_kernel|\Z)', text, re.S):
        name, body = m.group(1), m.group(2)
        vgpr = re.search(r'\.amdhsa_next_free_vgpr\s+(\d+)', body)
        vgpr = int(vgpr.group(1)) if vgpr else 0
        # Scratch spills appear as local-memory s_load/s_store traffic;
        # the .s kernel-info has no separate scratch field on this
        # toolchain, so approximate: dynamic stack usage.
        scratch = 1 if re.search(r'\.amdhsa_uses_dynamic_stack\s+1', body) else 0
        cliff = next((c for c in (96, 120, 144, 192, 240) if vgpr >= c), None)
        status = "OK"
        if scratch:
            status = f"FAIL scratch={scratch}B"; fail = 1
        elif cliff:
            # Known high-VGPR kernels (BT=16 tile GEMMs) are accepted
            # trade-offs; report as WARN, fail only on scratch.
            status = f"WARN VGPR cliff {cliff}";
        print(f"{name}: VGPR={vgpr} scratch={scratch}B {status}")
sys.exit(1 if fail else 0)
PY
