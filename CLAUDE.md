# Continuum POC — Build Instructions for Claude Code

The full specification is in `SPEC.md`. Read it completely before writing any code. It is the source of truth for architecture, interfaces, numeric defaults, and acceptance criteria. This file governs *how* to execute the build.

## Build order (do not deviate)

**Phase 1 — Build everything against the fake backend first.**
Scaffold the project per SPEC §8, implement all of `engine/` + `server/` + UI + tests, and get `continuum-poc --fake-backend` playing audible, morphing sine-mixture audio end-to-end (real audio device, real buffer, real flush logic — only the generator is stubbed). Run the unit tests. Commit. Do not install `magenta-rt` or download anything large until this phase works, so iteration stays fast.

**Phase 2 — Verify the real backend API before wiring it.**
SPEC §7 describes the *expected* Magenta RealTime 2 surface, which may differ from your training data AND from what is actually published. Resolve it empirically:
1. `pip install magenta-rt` in the venv. If the package doesn't exist or the install fails on this platform, STOP and report to the user with the exact error — do not silently substitute another model or library.
2. Inspect what actually shipped: `python -c "import magenta_rt, inspect; print(magenta_rt.__version__); print(dir(magenta_rt))"`, then read the installed package source (`inspect.getsourcefile`) for the system/init class, the style-embedding call, the chunk-generation call, sample rate, chunk length, and state semantics. Check the package's own README/docstrings.
3. Adapt ONLY `engine/generator.py` and `engine/embeddings.py` to the real surface. Derive embedding dim, sample rate, and chunk length from the package at runtime; the rest of the codebase already reads them from one constants module.
4. If per-chunk state snapshots can't be stored/resumed (SPEC §7 fallback), apply the specified degradation and log it — never break gaplessness.
5. Download weights, run `continuum-poc --check`, then the real thing. Measure and report actual RTF.

**Phase 3 — Acceptance.**
Run the scripted checks (SPEC §14: record_check, stall drill, fake-backend parity/coverage). For the by-ear criteria, start the app, print the URL, and hand off to the user with exactly what to listen for. Fix what fails. Commit per phase with clear messages.

## Hard rules
- macOS host, Apple Silicon. Use `python3.11` (or newest 3.11/3.12 present — check first) in a project venv. Never install into system Python.
- Ask before any download >1 GB (the model fetch). Everything else, proceed autonomously.
- `magenta_rt` imports only in `engine/generator.py` and `engine/embeddings.py`.
- Audio callback: no locks, no allocation, no logging. If you can't satisfy that, redesign — don't relax it.
- Seamlessness outranks everything (SPEC §1 priority order). When in doubt, choose what keeps audio flowing.
- Stay under ~2,500 lines of Python excluding tests. Over-building is failure.
- If reality contradicts SPEC anywhere (API, performance, shapes), report the contradiction and your adaptation in your summary — don't hide it.
