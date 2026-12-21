# `rattle-ml` Response to the ML Architecture Audit

This document tracks every finding in the December 20, 2026 source audit of `anthropics/rattle`
commit `3237c149` (<https://macintog.github.io/rattle-ml-audit/>) against the state of this fork
(`EternaPeptix/rattle-ml`).

Each row records:

- **Status**:
  - `Fixed` — implemented directly in this fork.
  - `Guarded` — silent failure or footgun eliminated; full feature still requires deeper
    compiler/MIR/proof work.
  - `Roadmap` — multi-crate compiler, MIR, formal-semantics, or Linux-model change that must be
    developed and proof-checked together with the x86-64 Linux `rattle` bootstrap.
  - `External` — depends on unpublished upstream artifacts, physical silicon, or model-provider
    policies outside this repository.
- **Verification**: what was actually executed vs. what still requires an x86-64 Linux build and
  AnTT recheck.

> [!IMPORTANT]
> The initial edits in this fork were prepared on macOS arm64 without an x86-64 Linux `rattle`
> bootstrap binary (`rattle/bootstrap.sh` takes ~4–6 hours on 12-core x86-64 Linux with 32 GiB RAM).
> Changes inside `antt/crates/antt-export` were compiled and tested locally with Cargo; changes to
> `.rt`, `.bzl`, and documentation files must still be verified via `bazel test` and `bootstrap.sh`
> on x86-64 Linux.

---

## Summary of Direct Fixes in This Fork

| Area | Change | Files | Verification |
|---|---|---|---|
| **~64 GiB Tensor VMA Crash** | Eliminated mixed THP flags on large heap allocations: `declining()` now returns `0` (stops appending `4096` to trigger `MADV_NOHUGEPAGE` on zeroed buffers ≥ 1.5 MiB), and `padding()` now avoids exact 2 MiB `SEGMENT` (`MADV_HUGEPAGE`) across `(SEGMENT - MAPPING_UNIT, SEGMENT]`. All large heap mappings (> `MAX_BLOCK`) now round to 512 KiB multiples with a uniform default huge-page policy so adjacent large blocks can coalesce (a `segment.rt` slab placed directly between two large blocks keeps its slab policy). Updated `alloc-padding` proof record (`Answers.antt`) to remove the eliminated `overflow_sub-then-needed` field. | `rattle/library/heap/src/alloc.rt`, `rattle/library/heap/proofs/Alloc/Answers.antt`, `rattle/library/heap/README.md` | Postconditions `result ≤ 4096` and `result < specs.segment_size` preserved; requires x86-64 Linux `bazel test //library/heap/...` + proof check. |
| **AnTT Export Cryptographic Binding & Header Hardening** | Added single-pass, domain-separated SHA-256 binding manifest (`binding.rs`) committing header hashes (`build`, `made_by`), `session_clean`, `item_count`, and every item's `kind`, `name`, `place`, `admission`, declared digests, hashed message payloads, and hashed `beside` metadata (level names, mentions, data signatures), plus an independent `"antt stored items 2"` verifier (validating unique names, legal inner message tags, `admission` vs `"antt def assumed"`, and declaration outer-vs-inner names) and optional `--binding PATH` CLI sidecar output (checking source-tree isolation, canonical path/`.partial` aliasing, and staging both `.partial` files before renaming either). Hardened input path validation against Unicode line/paragraph separators and bidi/format controls. | `antt/crates/antt-export/src/binding.rs`, `src/lib.rs`, `src/lister.rs`, `src/main.rs`, `Cargo.toml`, `tests/binding.rs` | `cargo test -p antt-export --test antt_export_binding` (4/4 pass); `antt_export_parts` (6/6 pass); `antt_export_vectors` (2/2 pass); `antt_export_command` (10/12 pass on macOS arm64; 2 `ulimit -v` tests fail because macOS rejects `RLIMIT_AS`); `antt-export --binding` cross-verified byte-for-byte with independent Python `hashlib`. |
| **`antt-proved` 32-bit Grammar Truncation** | Replaced truncating `as u32` casts on `Info.at` and `Info.steps` in the unproved outer Rust grammar pre-checker (`grammar.rs:599, 740`) with checked `u32::try_from(...).unwrap_or_else(\|_\| stop(Stop::Limit(2)))`, closing the open 32-bit wraparound soundness bug noted in `antt/docs/soundness-record.md:91` without touching `antt-proved-kernel` or Lean proofs. | `antt/kernels/proved/src/grammar.rs` | `cargo check -p antt-proved --tests` (clean on macOS arm64); runtime stress test requires Linux. |
| **Silent Unproved `rattle_join`** | `rattle_join` previously ignored `proved` kwargs and unconditionally linked with `--unproved`, stripping verification and `asm fn` code. It now fails during Bazel loading unless callers pass `proved = False` explicitly. Updated existing test call sites and docs. | `rattle/bazel/rules.bzl`, `rattle/tests/defs.bzl`, `rattle/tests/ffi/images/BUILD.bazel`, `rattle/compiler/backend/abi/ffi/README.md`, `rattle/docs/THREAT_MODEL_DETAILS.md` | Starlark AST check; requires x86-64 Linux `bazel test //tests/ffi/images/...`. |
| **`.rs` Invisible / Control Unicode Injection** | Hardened `rs_text.rt` (`may_hold` + total, non-panicking `find_rs_invisible`) to reject zero-width (`U+200B..=U+200F`), bidi (`U+061C`, `U+202A..=U+202E`, `U+2066..=U+2069`), line/paragraph separators (`U+2028..=U+2029`), Unicode Tags (`U+E0000..=U+E007F`), Variation Selectors (`U+FE00..=U+FE0F`, `U+E0100..=U+E01EF`), mid-file `U+FEFF`, invisible operators/format controls (`U+2060..=U+2064`, `U+206A..=U+206F`), default-ignorable fillers (`U+00AD`, `U+034F`, `U+070F`, `U+115F..=U+1160`, `U+17B4..=U+17B5`, `U+180B..=U+180F`, `U+3164`, `U+FFA0`, `U+FFF9..=U+FFFB`), C1 (`U+0080..=U+009F`), and ASCII control characters (including `ESC` and `NUL`) inside `.rs` comments and literals. Only lone `\r` inside non-doc `//` or `/*` comments remains permitted (and a leading BOM at byte 0 is stripped by `rs_files.rt`). | `rattle/compiler/syntax/expand/src/rs_text.rt`, `tests/src/characters.rt`, `rattle/tests/dialect/README.md` | Exhaustive Python UTF-8 byte-table verification across all 413 codepoints + scan of all 439 `.rs` files in `rattle/` (0 hits after stripping byte-0 UTF-8 BOM as `rs_files.rt` does); requires x86-64 Linux `bazel test //compiler/syntax/expand/...`. |

---

## Full Audit Matrix (All 7 Classes)

### 1. AI-Gated Workflow, Withheld Oracles, and AnTT Soundness

| Finding | Primary Source | Status | Details / Next Step |
|---|---|---|---|
| Dec 2026 AI-rewritten kernels/elaborator; no human line-by-line audit | `antt/docs/overview.md:12-14, 88-90`, `rattle/docs/THREAT_MODEL.md:21` | **External** | Fork cannot supply upstream human audits or historical rewrite provenance. Use independent recheckers and add fuzz/differential testing in `antt/`. |
| Unpublished Lean proof, Charon/Aeneas patches, 9.9k-LOC reference checker, ~1,950 private fault records | `antt/docs/overview.md:62, 88`, `antt/docs/kernel/proved.md:4, 29, 32` | **External** | Not included in `anthropics/rattle`. Track and triage any newly found faults publicly in this fork. |
| 8 open F-class soundness rows (`E291`, `C116`, `C93`, `E280`, `E273`, `C104`, `C117`, `C125`) | `antt/docs/soundness-record.md:18-25` | **Roadmap** | Fix cache/link atomicity and path-resolution classes in `antt-elab` and `antt-terms`; always pass `--no-cache` or fresh `ANTT_CACHE_DIR` for verdicts of record. |
| `antt-proved` 32-bit `Info.at` / `Info.steps` wraparound in outer grammar pre-checker | `antt/kernels/proved/src/grammar.rs:599, 740`, `antt/docs/soundness-record.md:91` | **Fixed** | Replaced truncating `as u32` casts with checked `u32::try_from(...).unwrap_or_else(\|_\| stop(Stop::Limit(2)))`. Verified via `cargo check -p antt-proved --tests`. |
| `antt-export` lacks cryptographic binding across item name, admission, digests, messages, and `beside` | `antt/crates/antt-export/src/lister.rs:4`, `file.rs:41-67` | **Fixed** | Implemented single-pass `binding.rs` (domain-separated SHA-256 manifest + independent semantic/tag verifier + `--binding PATH`). Note: live kernel-to-lister fidelity remains covered by `tests/asks_the_kernel.rs` inside AnTT. |
| `--unproved` loses memory safety; `bootstrap.sh` compiler binary has no theorem; `AnttMayPanic = Unit {0}` | `rattle/bootstrap.sh:61`, `rattle/compiler/antt/specs/Panics.antt:7-12`, `THREAT_MODEL_DETAILS.md:38, 350-364` | **Roadmap** | Long-term: add runtime bounds/lifetime checks or a safe unproved subset mode (distinct from `--unproved-unchecked`) so incremental dev builds do not corrupt memory. |
| Stage 0 skips post-elaboration checks above 500 variables | `rattle/reference/src/Program/Definitions.antt:64-68, 214-215`, `rattle/reference/stage0/README.md:33` | **Roadmap** | `passes` skips `is_well_formed` when `500 < length f.variables` (because `is_well_formed` is quadratic in variable count). Replace `List` lookup with a tree/map or raise/remove the threshold after benchmarking `stage0.sh` on x86-64 Linux. |

### 2. Quantization, SIMD, and the `vpdpbusd` (AVX-512 / VNNI) Catch-22

| Finding | Primary Source | Status | Details / Next Step |
|---|---|---|---|
| Missing `f16`, `bf16`, `fp8` in `core` and MIR | `rattle/library/core/src/simd.rt:53-71` | **Roadmap** | Add `Format::{Binary16, BFloat16, Float8E4M3Fn, Float8E5M2}` across MIR (`compiler/backend/mir`), typeck, interpreter, baseline/optimizing codegen, x86-64 refinement (`model/floats`), and `core::simd::SimdElement`. Start with software bit-conversion helpers (`f16`/`bf16` ↔ `f32`) in a standalone crate without disturbing `core`'s proofs. |
| Scalar `by_lane` stack-spill loop for SIMD int↔float casts | `rattle/library/core/src/simd/casts.rt:112-137` | **Roadmap** | Add vector float-conversion MIR intrinsics (`simd_int_to_float`, `simd_float_to_int_sat`, `simd_float_cast`) lowered to `vcvtdq2ps` / `vcvttps2dq` / `vcvtps2pd` / `vcvtpd2ps` (AVX2) and `vcvtudq2ps` / `vcvtdq2ps` (AVX-512). |
| Missing `erf` / `erfc`; scalar `f64` vector transcendentals, dynamic swizzles, int SIMD div | `rattle/library/core/src/simd/elementary.rt:13`, `skills/rattle/references/large.md:13` | **Roadmap** | Add `erf` / `erfc` in `core/src/num/elementary/` and `core/src/simd/elementary.rt` (for exact GELU), plus vectorized AVX2/AVX-512 paths for `f64` elementary ops and `vpermd`/`vpermps` dynamic swizzles. |
| `runtime_config()` hardcodes `uses_avx512 ≡ false` | `rattle/compiler/backend/codegen/src/program.rt:47-51` | **Roadmap** | Parameterize `runtime_config()` (and downstream proofs in `codegen/common/linking`, `build/specializing`, `codegen/lemmas/Theorem.antt`) so optimizing codegen can emit AVX-512/VNNI (`vpdpbusd`) when enabled. |
| `--processor` rejected on `build`, `object`, and `verdict --image` | `rattle/compiler/cli/src/arguments.rt:441-446`, `prover/src/verdict.rt:64` | **Roadmap** | Thread `allows_avx512: bool` into `Prover::check_assuming` (`verdict/assuming.rt`) and `hosted.rt`, and allow `--processor` on `build`/`object` with explicit CPUID feature gating. |
| `--unproved` silently drops `asm fn` machine code | `rattle/logic/assembly/README.md:23` | **Roadmap** | Add an opt-in `--run-asm-unproved` (or default-on with CPUID check) path in `build` so local dev benchmarks execute actual `asm fn` kernels instead of slow reference loops. |
| ~30,000-instruction AnTT stack crash; untested VNNI-INT8/INT16/NE-CONVERT/IFMA/AMX silicon | `rattle/logic/assembly/README.md:69`, `x86-model/x86/docs/CLAIM.md:86` | **Roadmap / External** | Modularize large GEMM proofs via composable basic-block lemmas to stay well below AnTT stack depth; hardware validation requires physical Intel/AMD silicon supporting those extensions. |

### 3. Subnormal Floats, Python/GPU FFI, and Binary Hardening

| Finding | Primary Source | Status | Details / Next Step |
|---|---|---|---|
| `Formats.antt` & `User.antt` hardcode MXCSR `denormalsAreZero = false`, `flushToZero = false` | `rattle/compiler/backend/refinement/model/floats/src/Formats.antt:55-61`, `execution/src/User.antt:77` | **Roadmap** | Parameterize MXCSR controls (`FloatMode::{IeeeStrict, FlushDenormals}`) across `Formats.antt`, `User.antt`, and FFI entry/exit guards (saving/restoring MXCSR around C/PyTorch/BLAS/CUDA calls so foreign FTZ/DAZ does not silently violate proofs). |
| `Float` missing from `default_tactic`; `MaybeNan<f32>`/`f64` slice equality uses scalar `in_turn` | `skills/rattle/SKILL.md:148`, `rattle/library/core/src/cmp/scalars.rt:270-271` | **Roadmap** | Add a fast SIMD `eq_by_blocks_nan_aware` (checking bitwise equality OR `(+0, -0)` while rejecting any NaN lane) and expose floating-point range/non-NaN lemmas in default proof tactics. |
| `rattle_join` silently strips proofs (`_hosted_binary` / `--unproved`) | `rattle/bazel/rules.bzl:515-517` | **Guarded** | `rattle_join` now fails loudly unless `proved = False` is passed explicitly. Next step: add verified shared-library/PIC verdict support, reloadable images (removing `-z nodelete` requirement), and multi-library safe allocation routing. |
| FFI verdicts (`verdict --image`) ban `asm fn` and `extern "C" fn` callbacks | `rattle/compiler/backend/abi/ffi/README.md:172` | **Roadmap** | Extend `check_assuming` / `logic/foreign` to carry verified `asm fn` routine proofs and typed callback contracts (enabling `cudaLaunchHostFunc` and hybrid CPU-ASM + GPU binaries). |
| Axiom listing prints raw source text (aliases/wildcards can obscure assumptions) | `rattle/compiler/cli/rattle/src/axioms.rt:78-85`, `THREAT_MODEL_DETAILS.md:73-74, 114` | **Roadmap** | Extend `prover::Import` to include elaborated canonical AnTT contract terms (expanded aliases + bound-variable markers) and print both source and resolved forms in `.verdict.axioms`. |
| 6-command `ioctl` whitelist blocks `/dev/nvidia*`, `/dev/kfd`, DRM compute, RDMA | `rattle/logic/linux/signatures/src/Commands.antt:49-54` | **Roadmap** | Introduce explicitly scoped device/driver ioctl profiles (or confined axiom-tagged ioctl wrappers) modeled in `logic/linux/` rather than a global 6-command ceiling. |
| Unstrippable ELFs, no `PT_GNU_RELRO`, no crash backtraces, strict `SOURCE_HASH` | `rattle/compiler/backend/link/src/elf.rt`, `section.rt:46`, `library/std/README.md:98`, `cli/src/header.rt:51` | **Roadmap** | Add `PT_GNU_RELRO` segment + startup `mprotect(PROT_READ)` for pointer-bearing constants (`TODO(relro)` in `section.rt:46`), optional `--strip` omitting `.symtab`/`.strtab` in `elf.rt`, and optional DWARF/frame-pointer backtraces. Keep `SOURCE_HASH` checking intact—soundness requires proof artifacts to match the exact compiler semantics. |

### 4. Weight Loading, 64 GiB Tensor VMA Crash, Distributed & Concurrency

| Finding | Primary Source | Status | Details / Next Step |
|---|---|---|---|
| Mixed THP flags shatter Linux's ~65,530 VMA limit near ~64 GiB | `rattle/library/heap/src/alloc.rt:139-145, 250-255, 298-307`, `heap/README.md:28` | **Fixed** | `declining()` returns `0` and `padding()` avoids exact 2 MiB `SEGMENT` across `(SEGMENT - MAPPING_UNIT, SEGMENT]`, keeping all large heap tensor allocations on uniform default THP policy so Linux coalesces adjacent VMAs. |
| `mmap`, `munmap`, `mprotect`, `mremap`, `madvise`, `mlock`, and `O_DIRECT` banned | `rattle/logic/linux/calls/src/Calls.antt:534-539`, `SystemCalls.antt:68`, `third_party/rust/std/src/fs/options.rt:139` | **Roadmap** | Model read-only file-backed `mmap` (zero-copy `.safetensors`/`.gguf`), `madvise` hints, `mlock`, and page-aligned `O_DIRECT` in `logic/linux/` + `std::fs` + `refused_flags` tests. |
| `mbind`, `set_mempolicy`, `get_mempolicy`, `sched_setaffinity`, `fork`, `execve`, `shmget`, `shmat`, `process_vm_readv` excluded | `rattle/logic/linux/calls/src/Calls.antt:538-574` | **Roadmap** | Add opt-in NUMA/affinity (`sched_setaffinity`, `mbind`, `set_mempolicy`, `get_mempolicy`) and IPC/worker process primitives in `logic/linux/calls/` and regenerate `Rows.antt`, `Shapes.antt`, `Commands.antt`, and `runtime/src/calls.rt` via `rattle/logic/linux/generate.sh`. |
| `MSG_ZEROCOPY` and `MSG_SOCK_DEVMEM` masked out | `rattle/logic/linux/calls/src/SystemCalls.antt:73-78` | **Roadmap** | Model device-memory/zero-copy send/recv ownership lifetimes (pinned buffer lifetime until completion notification on `MSG_ERRQUEUE`) before re-enabling those flags in `may_send` / `may_receive`. |
| `Ordering::Relaxed` uses acquire/release semantics | `rattle/library/core/src/sync/atomic.rt:12` | **Roadmap** | On x86-64 TSO, loads/stores already preserve acquire/release in hardware; relaxed codegen mainly benefits from allowing compiler reordering in optimizing passes where verified safe by `logic/`. |
| Default `HashMap::new()` uses fixed public seed (`FoldState`) and `.rs` dialect hides `RandomState` | `rattle/library/core/src/hash/fold.rt:14`, `rattle/library/std/src/lang/rust/collections/hash_map.rt:17-32`, `rattle/library/std/src/lang/rust/collections.rt:14`, `rattle/library/std/src/lang/rust.rt:23` | **Roadmap** | Confined/pure Rattle crates cannot call `getrandom`, so `FoldState` stays fixed for purity in native Rattle. In `.rs` dialect files, however, `std::collections` remaps to `std::lang::rust::collections`, which defaults to `FoldState` and keeps `mod hash_map;` private without re-exporting `RandomState`—so `std::collections::hash_map::RandomState` does not resolve in `.rs` mode. Export `RandomState` (and consider defaulting `.rs` `HashMap` to `RandomState` when unconfined) once `//library/std` proofs can be rechecked on x86-64 Linux. |

### 5. Tensor Type Algebra, Specialization Cliffs, Rust Dialect Traps, Confidential VMs

| Finding | Primary Source | Status | Details / Next Step |
|---|---|---|---|
| No generic `const` arithmetic (`const MASK: usize = N - 1`) | `rattle/tests/dialect/README.md:239` | **Roadmap** | Extend frontend/typeck/resolve constant evaluation to support arithmetic over generic `const` parameters (needed for static tensor shapes/strides). |
| Specialization cliffs (depth 120, `--max-type-depth 128`, 5 MB stack, ~100-frame `-O3` recursion, 10M const steps, 50M AnTT step cap) | `THREAT_MODEL_DETAILS.md:23, 27`, `cli/src/arguments.rt:126-142`, `skills/antt/SKILL.md:37, 235` | **Roadmap** | Use existing CLI overrides (`--max-type-depth`, `--max-constant-steps`, `--stack-size`, `--table-space`, `--fuel`) for immediate relief; longer term, add tail-call/stack-growth diagnostics and chunked static-table codegen for large BPE/tiktoken tables. |
| Invisible Unicode characters permitted in `.rs` comments/literals | `rattle/compiler/syntax/expand/src/rs_text.rt` | **Fixed** | `may_hold()` + `find_rs_invisible()` now block zero-width, bidi, line/paragraph separator, Unicode Tags (`U+E0000..=U+E007F`), Variation Selectors (`U+FE00..=U+FE0F`, `U+E0100..=U+E01EF`), mid-file `U+FEFF`, `U+2060..=U+206F`, default-ignorable fillers, C1, and ASCII control characters in `.rs` files (keeping only lone `\r` in non-doc comments). |
| `#[forbid(unsafe_code)]` and lints silently erased | `rattle/compiler/syntax/expand/src/erase/attribute.rt:141` | **Roadmap** | Track `#![forbid(unsafe_code)]` / `#[forbid(unsafe_code)]` through resolution and reject any `unsafe` block/fn/trait/impl inside its scope rather than erasing the attribute (note: `rattle/tests/dialect/conditions/gauges/src/lib.rs` legitimately sets `#![forbid(unsafe_code)]` with zero `unsafe`, so unconditional rejection would break valid code). |
| `.rs` defaults to edition 2024 silently (temporary drop order regression on 2015–2021 code) | `rattle/tests/dialect/README.md:33` | **Roadmap** | Emit a warning or require explicit `--edition` / `crate_edition` when compiling `.rs` roots without an edition attribute. |
| Un-leveled `Mutex` / `Arc` leaks & deadlocks unproved | `rattle/library/std/README.md:57-64` | **Roadmap** | Use leveled locks for deadlock-free verified code; extend `std` proofs as library coverage matures. |
| Confidential VMs (AMD SEV, Intel TDX) & newer CPUID leaves excluded with no startup CPUID check | `THREAT_MODEL_DETAILS.md:240`, `x86-model/x86/docs/CLAIM.md:83` | **Roadmap / External** | Add optional startup CPUID feature verification inside `runtime/src/launch.rt` (especially when `--processor x86-64-v4+vbmi2+vnni+vpopcntdq` is enabled, to fail cleanly rather than crashing with `SIGILL`). SEV/TDX modeling requires substantial `x86-model` specification and validation work. |

### 6. Model-Level Safeguards / External Context

The audit also highlights Anthropic's December 18, 2026 announcement (*Expanding our safeguards on AI research*) concerning model-level blocks and training caps on external LLM research. Those policies reside in closed model weights and service policies outside this open-source repository. `rattle-ml` is independent of any single model provider: its Apache-2.0 toolchain, AnTT specifications, and agent skills (`skills/`) are usable with any capable open- or closed-weight coding/proving model.
