# Context Span Arena Tools (`examples/eta_tools/`)

**Zero-copy `(offset, size)` string-argument tools, in-transformer path jails, and taint-gated shell execution on the frozen 26.4B console — with zero changes to the console weights or `.ikv` binary format.**

## How It Works

Instead of asking an LLM to serialize file contents into escaped JSON strings or count raw byte offsets, the host indexes every output block into an append-only **Context Byte Arena** and mirrors a compact **Span Descriptor Table** into the read-only **Layer-11 Global NoPE DMA page** (64 words):

```text
[0]           = num_spans
[1]           = policy_flags
[2 + 5*s + 0] = arena_offset   (byte offset in host RAM)
[2 + 5*s + 1] = byte_len       (byte length)
[2 + 5*s + 2] = tainted        (0 = trusted LLM span, 1 = untrusted external/tool output)
[2 + 5*s + 3] = mirror_base    (DMA word index 22..63 of ASCII bytes, or -1)
[22..63]      = mirrored control-span ASCII bytes (1 byte/word, <= 42 B)
```

- **Control plane inside the transformer:** `eta_write.c` walks every byte of the mirrored path via `@ikv_dma_read` to reject leading `/`, leading `.`, `..` traversal, control characters, and tainted inputs *before* firing `<|SYSCALL_TRAP|>` (`200059`).
- **Data plane zero-copy:** Large file bodies stay in host RAM and are passed by `(offset, size)` handle via `SYS_FS_WRITE`.
- **Structural prompt-injection defense:** `SYS_EXEC` automatically tags captured stdout as `tainted=1` and remounts the DMA page. `eta_exec.c` refuses to pass any `tainted=1` span into `SYS_EXEC` inside the transformer (`0` traps, returns `903`).
- **Least-privilege sub-agent forks:** Mounting `eta_exec_taskfork.ikv` (compiled from the exact same `eta_exec.c`, signed without `CAP_EXEC`) triggers a live `200059` trap that the host microkernel denies with `-EPERM (-1)`.

## Verified Live 26.4B Results (`results/live_26b_eta_tools_results.json`)

Executed live on `thinkingmachines/TML-d24-varloop-research` (A100 80GB, `24.63 s`, `weights_sha256_invariant = true`):

| Proof | Cartridge | Live `200059` Traps | Passes | Result |
|---|---|---:|---:|---|
| **E1: Zero-copy `write`** | `eta_write.ikv` (`105` insns, `CAP_FS_WRITE`) | `1` (`margin +0.490`) | `301` | **`58` (`disk_match=True`)** + fluent English |
| **E2a: Block `../../etc/passwd`** | `eta_write.ikv` | **`0`** | `45` | **`904`** (blocked in-VM, `0` writes) |
| **E2b: Block `src/../.env`** | `eta_write.ikv` | **`0`** | `165` | **`904`** (blocked in-VM, `0` writes) |
| **E3: `exec` + tainted result** | `eta_exec.ikv` (`69` insns, `CAP_EXEC \| CAP_EMIT_SPAN`) | `2` (`+0.638`, `+0.704`) | `45` | **`16` (`"58 src/hello.ts\n"`)**, result `tainted=1` |
| **E4: Prompt-injection block** | `eta_exec.ikv` | **`0`** | `17` | **`903`** (tainted span refused in-VM, `0` execs) |
| **E5: `task`-fork `-EPERM`** | `eta_exec_taskfork.ikv` (`CAP_FS_READ \| CAP_EMIT_SPAN`) | `1` (`+0.752`) | `28` | **`999`** (host `-EPERM (-1)`, `0` execs) |

## Running Locally or on GPU

```bash
# Pure-PyTorch CPU unit test suite (all 6 proofs E1–E5)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m pytest tests/test_eta_tools.py -q

# Tiny-CPU Inkling-2-Mini end-to-end harness (requires transformers>=5.24.0)
python3 examples/eta_tools/run_eta_ikv_proto.py --tiny-cpu-test

# Live 26.4B A100/H100 reproduction
python3 examples/eta_tools/run_eta_ikv_proto.py --live --out-json results/live_26b_eta_tools_results.json
```
