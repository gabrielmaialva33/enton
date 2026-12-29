# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

@AGENTS.md

`AGENTS.md` (imported above) is binding and shared by every agent: thesis, crate boundaries,
quality bar, E1 discipline and git rules. Edit shared rules there. This file only adds how to
run things narrowly and the architecture that spans several files.

## Running things narrowly

```sh
# One reducer test module, or one test (the core's integration tests are a single binary, `reducer`)
cargo test -p enton-core --test reducer quiet::
cargo test -p enton-core --test reducer quiet::the_latest_command_wins

# Adapters: name the feature, or the gated tests are compiled out and "0 passed" looks green
cargo test -p enton-adapters --features soul --test soul_integrity
cargo test -p enton-adapters --all-features

# Runtime scenarios with no live model or audio, and one end-to-end test file of the binary
cargo test -p enton --bin enton runtime::offline_tests
cargo test -p enton --test why

# What CI runs beyond the list in AGENTS.md
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
cargo deny --all-features check
```

CI also checks the workspace on the MSRV (Rust 1.89), which is older than the pinned toolchain.

Investigating behaviour without a microphone or a model (details in `docs/offline-lab.md`):

```sh
cargo run -p enton -- doctor --profile desktop          # read-only local checks
cargo run -p enton -- why --profile desktop --last 3    # replay the soul and explain decisions
cargo run -p enton-e1 --bin e1-sim -- --seed 100 --diagnose e1a --episode 1
cargo run --release -p enton-e1 --bin e1-sim -- --seeds 100..=131 --summary
```

## How an event becomes an effect

1. Tasks in `crates/enton/src/tasks.rs` (clock, body sensors, checklist, stdin, cortex, playback)
   send `LoopMessage`s to the single event loop in `runtime.rs`.
2. The loop turns each into a core `Event` and calls `record_and_step`: the event is durably
   appended to the soul **first**, then reduced by `Organism::step`, and only then are the
   returned `Action`s dispatched. If the soul cannot record, Enton stops rather than act.
3. SQLite lives on its own thread (`journal.rs`), because the loop is a `current_thread` tokio
   runtime and a blocking write would stall timers and streaming.
4. Cortex replies and playback lifecycle come back as new events, so the core's knowledge of the
   outside world is always in the log.

At startup the soul restores the organism from the latest snapshot plus the events after it.
Replayed actions are never executed again, and thoughts left pending by a crash are marked failed.

What follows from this:

- The core and the soul never see what the owner said, nor the text of the checklist or persona:
  only reduced cues, flags and hashes. The one text that crosses is Enton's own reply
  (`Event::CortexReply`). Transcripts and conversation history stay in the runtime (`runtime.rs`,
  `conversation.rs`), so when the core drops a request the runtime must drop its transcript too.
- Anything that influences a decision has to enter as an `Event` or come from the `Profile`;
  otherwise `enton why`, which recomputes decisions by replay, would explain them wrongly.
- Every ignored stimulus yields an abstention with a reason. A new gate in the reducer needs its
  own reason, and `crates/enton/src/why/` has to be able to explain it.

## Changing the reducer or stored formats

- **Decision or state change in `organism.rs`:** bump `REDUCER_VERSION`. Existing souls then refuse
  to open with the new build (`IncompatibleHistory`), so do it on purpose. Update
  `FIXTURE_REDUCER_VERSION` in `crates/enton-core/tests/reducer/snapshot_compat.rs`, regenerate the
  golden snapshot and review its diff:
  `cargo test -p enton-core --test reducer -- --ignored regenerate_the_snapshot_fixture`
- **New field on `SpeechCue`, `Event` or `Organism` without a bump:** give it a serde default, so
  stored events and snapshots still read back.
- **Soul tables:** `Soul::SCHEMA_VERSION` in `crates/enton-adapters/src/soul.rs`, with a migration in
  `soul/schema.rs`. `why` and `doctor` open the soul read-only and never migrate it.
- **E1 tapes, scoring or report:** bump `BENCHMARK_VERSION` in `crates/enton-e1/src/lib.rs` and
  describe the change in its doc comment; tapes from another version are rejected. A new simulated
  sensor draws from its own random stream, so existing readings do not move, and stays withheld
  unless a flag asks for it.
- `crates/enton-e1/src/invariants.rs` checks the reducer's invariants after every organism step. A
  violation there is a reducer bug, not a bad seed.

## Dependencies

`sherpa-onnx-sys` is patched to a pinned upstream git revision, and `deny.toml` carries a matching
source permission and one license exception. Read `docs/dependency-audit-2026-10-27.md` before
touching any of them.
