# Executable KV Cartridges

**Zero-Interference Program Execution and Capability-Mediated Syscalls in Frozen Looped MoE Transformers**

*Paper:* [`paper/executable_kv_cartridges.pdf`](paper/executable_kv_cartridges.pdf) · *Foundation compiler:* [`idxn-io/llvm2weights`](https://github.com/idxn-io/llvm2weights) · *Contact:* `hello@idxn.io`

---

## What This Is

Large language models normally invoke external tools by serializing JSON schemas into every system prompt, emitting JSON text, pausing generation, and injecting untrusted tool payloads straight back into the language context window — paying thousands of tokens per turn and exposing the model to prompt injection.

**Executable KV Cartridges** take a different path. We compile freestanding C programs through Clang and a static LLVM IR verifier (`V0001`–`V0009`) into tiny, SHA-256-signed binary KV-cache ROMs (`.ikv`, **12–24 KB** in BF16), and execute them directly inside a **frozen pretrained 26.4B looped MoE transformer** (`thinkingmachines/TML-d24-varloop-research`) with:

- **Zero training & zero interference:** Pretrained language weights and `lm_head` rows `0..200,057` are **never modified** (`0.00e+00` max logit diff on prose; `0/93,408` prose router hits).
- **One frozen universal console, hot-swappable cartridges:** Swapping programs only swaps the Global NoPE `.ikv` KV prefix — `weights_sha256` stays bit-identical across all 6 cartridges.
- **Zero-token tool schemas (`Regime B`):** Tool dispatch uses unused padded vocabulary slots (`200,058..201,023`, capacity `966` tools), eliminating `588–13,449` tokens of JSON system-prompt schema tax.
- **Capability-mediated `SYSCALL` + read-only NoPE DMA:** Compiled cartridges trap to a host `SyscallMicrokernel` via a single reserved token (`200,059`, `<|SYSCALL_TRAP|>`), enforce SHA-256-signed capability bitmasks (`CAP_KV_READ`, `CAP_DMA_FETCH`, `CAP_COMMIT`), and process untrusted bulk records inside an orthogonal Global NoPE DMA page — **0 bytes of untrusted data ever enter the language token stream**.

![Architecture](paper/figs/ikv_fig1_architecture.png)

---

## Verified Live 26.4B Results (`TML-d24-varloop-research`, A100 80GB)

All live proofs run on the real pretrained `26.4B` BF16 checkpoint (`49.20 GB` VRAM, grafted in `< 2 s`, `results/live_inkling_graft_results.json` & `results/live_26b_syscall_results.json`):

| Proof | Metric | Result |
|---|---|---|
| **Baseline vs. Grafted Mode B** | Exact accuracy on 4 OOD C programs (`lcg_hash`, `collatz_steps`, `gcd`, `poly_mod`) | **25.0% (5/20) → 100.0% (20/20)** |
| **Zero-Interference Invariant** | Max logit diff on prose (`10` compute + `5` syscall prompts); prose slot-128 hits | **`0.00e+00`** · **`0 / 103,680`** |
| **Causal Ablations** | Unmount `.ikv` / Disable slot 128 / Hot-swap `LCG ↔ POLY` | `0/20` · `0/20` · **`4/4` exact** |
| **Regime B Unused-Slot Dispatch** | Held-out plain-English dispatch (`40` prompts) · WikiText-2 prose FPR (`500` prompts) | **`87.5%` (35/40, 0 misdispatches)** · **`0.00%` (0/500)** |
| **S1: Live 3-Syscall + NoPE DMA** | `fetch_audit_commit.ikv`: `3/3` live `200059` traps + 12-elem DMA sum (`144`) + receipt (`17`) | **Exact `161`** (`[16, 21, 16]`) + fluent English |
| **S2: Live `-EPERM` Denial** | `rogue_reader.ikv` (`CAP_DMA_FETCH` only) attempts `SYS_COMMIT` | **Blocked → `-EPERM (-1)`**, `commit_log = []`, exact **`999`** |
| **S3: SHA-256 Tamper Gate** | Forged `CAP_COMMIT` header or 1-bit KV payload flip | **Rejected in `2.6 ms`** before model touch |
| **Frozen Console Invariance** | `weights_sha256` identical across all 6 hot-swapped `.ikv` cartridges | **`6/6` bit-identical** |
| **Bonus: Context Span Arena Tools (`examples/eta_tools/`)** | Zero-copy `(offset, size)` `eta_write` + taint-gated `eta_exec` + `task`-fork `-EPERM` on same frozen 26.4B console (`results/live_26b_eta_tools_results.json`) | **6/6 exact (`E1–E5`)**, `0` traps on `..` traversal & tainted `exec`, `weights_sha256` identical |

### Token Economics vs. Standard JSON Tool Calling (Real 200K BPE Tokenizer)

Measured with the actual `TML-d24-varloop-research` tokenizer (`results/abi_vs_json_token_bench.json`):

| Workload | JSON Tool Calling (KV-cached / No-KV) | `.ikv` SYSCALL + NoPE-DMA | Token Reduction | Untrusted Lang Tokens (JSON vs. `.ikv`) |
|---|---:|---:|---:|---:|
| Schema prompt tax (`M = 4..64` tools) | `588–9,172` compact (`842–13,449` pretty) | **`0`** | **∞** | — |
| Single OOD compute (`M = 4`, 4 tasks) | `670–683` / `1,305–1,327` | **`40–46`** | **`~15×` / `~29×`** | — |
| `fetch_audit_commit` (`N = 12` records) | `890` / `3,117` | **`71`** | **`12.5×` / `43.9×`** | `45` vs. **`0`** |
| `fetch_audit_commit` (`N = 256` records) | `1,381` / `4,097` | **`73`** | **`18.9×` / `56.1×`** | `533` vs. **`0`** |
| `fetch_audit_commit` (`N = 4,096` records) | `9,065` / `19,465` | **`74`** | **`122.5×` / `263.0×`** | `8,214` vs. **`0`** |
| Delimiter spoof (`<|content_invoke_tool_text|>`) | `28–50` adversarial tokens (`76–111` wrapped) | **`0`** | — | `76–111` vs. **`0`** |

*(See Section 7.4 of the paper for honest wall-clock / sequential-pass crossover analysis on dense GPUs vs. JSON prefill at large `N`.)*

---

## Repository Layout

```text
lib/
  ikv_clang_driver.py        # Freestanding Clang driver (-ffreestanding, -disable-loop-idiom-all)
  ikv_ir_verifier.py         # Static LLVM IR verifier (V0001–V0009, affine ownership, syscall allowlist)
  ikv_stdlib.ll              # Zero-libc freestanding scalar LLVM IR primitives
  inkling_looped_target.py   # Looped ReGLU compiler, Global NoPE fetch, whitened-ridge PostNormLogitWriter
  inkling_ikv_cartridge.py   # Signed IKV1 binary ROM format, SyscallMicrokernel, DMAPage, Mode B console
  inkling_live_graft.py      # Live 26.4B TML-d24-varloop-research orthogonal graft & Regime B dispatch
  llvm_bridge_v2.py          # Standalone LLVM IR -> analytical transformer weights bridge
  weight_compiler.py         # Analytical weight-compilation primitives
examples/                    # 6 freestanding C programs (compute + syscall/DMA + rogue capability test)
  eta_tools/                 # Bonus: Context Span Arena zero-copy agent tools (eta_write, eta_exec, taint + -EPERM)
cartridges/                  # Pre-compiled SHA-256-verified .ikv ROMs matching live 26.4B results
scripts/
  run_live_inkling_graft.py      # --tiny-cpu-test (CPU, <10s) | --live (26.4B A100/H100)
  run_live_26b_syscall_proof.py  # --tiny-cpu-test (CPU, <10s) | --live (26.4B A100/H100)
  bench_abi_vs_json_tokens.py    # Real-tokenizer JSON vs. .ikv ABI benchmark
  generate_ikv_paper_figs.py     # Regenerate all 4 publication-grade 300-dpi figures
tests/                       # 63 automated pytest checks (V0001–V0009, Mode B, SYSCALL, DMA, Span Arena, NVFP4/BF16)
results/                     # Verified benchmark & live 26.4B JSON transcripts
paper/                       # LaTeX source, bibliography, figures, and compiled 21-page PDF
```

---

## Quick Start (CPU, < 2 min)

Requires Python 3.10+, PyTorch, and `clang` (tested with Clang 18/19; override with `IKV_CLANG=/path/to/clang`).

```bash
pip install -r requirements.txt

# 1. Run the full 63-test suite (static verifier V0001–V0009, Mode B console, SYSCALL + NoPE DMA, Span Arena tools, NVFP4/BF16)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m pytest -q

# 2. Run CPU smoke tests for the live 26.4B harnesses (requires transformers>=5.24.0 with inkling2_loop)
python3 scripts/run_live_inkling_graft.py --tiny-cpu-test
python3 scripts/run_live_26b_syscall_proof.py --tiny-cpu-test
python3 examples/eta_tools/run_eta_ikv_proto.py --tiny-cpu-test

# 3. Verify a freestanding C cartridge from the CLI
python3 lib/ikv_clang_driver.py compile examples/fetch_audit_commit.c --opt O1

# 4. Regenerate all 4 paper figures from results/*.json
python3 scripts/generate_ikv_paper_figs.py
```

## Reproducing the Live 26.4B Proofs (A100 / H100 80GB)

```bash
# Requires ~50 GB VRAM and HuggingFace access to thinkingmachines/TML-d24-varloop-research
python3 scripts/run_live_inkling_graft.py --live --cartridge-dir cartridges
python3 scripts/run_live_26b_syscall_proof.py --live --cartridge-dir cartridges
```

---

## Related Work

- **[`idxn-io/llvm2weights`](https://github.com/idxn-io/llvm2weights)** — Foundational March 2026 compiler translating freestanding C / LLVM IR directly into standalone analytical transformer weights without training.

## Citation

```bibtex
@techreport{mccabe2026executablekv,
  title       = {Executable KV Cartridges: Zero-Interference Program Execution and Capability-Mediated Syscalls in Frozen Looped MoE Transformers},
  author      = {McCabe, Shayne},
  institution = {Index[n] Corporation},
  year        = {2026},
  month       = nov,
  note        = {Open-source code and 26.4B reproduction harnesses at https://github.com/idxn-io/executable-kv-cartridges}
}
```

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
