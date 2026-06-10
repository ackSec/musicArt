# CONTINUUM (Proof of Concept) — Engineering Prompt

You are implementing a **proof-of-concept** of *Continuum*: a program that generates a single, continuous, never-stopping stream of instrumental music that **morphs seamlessly** as the operator toggles and blends weighted "influences" (themes, moods, genres, instrumentations, style overlays) in a browser UI. This document is your **only** source of truth — every decision, constraint, and integration detail you need is here. Implement exactly what is specified; numeric values are defaults **and** must be exposed in config.

This POC exists to prove two things on ordinary hardware before any installation build: (1) the audio is gapless and morphs like pigment mixing — no cuts, no crossfading-between-songs feel; (2) a control change is audible within ~2 s and completes its morph within ~10 s. Everything not serving those two goals is out of scope.

---

## 1. Problem Statement, Goals, Non-Goals

**Goals (priority order):**
1. **Seamlessness:** no gaps, skips, hard cuts, or silence — ever. Influence changes mold the music; they never restart it.
2. **Responsiveness:** new influence audible ≤2 s, full morph ≤~10 s.
3. **Musical continuity:** tempo, key, density, motifs evolve gradually across changes.
4. **Runs on the developer's own Apple Silicon Mac** with one command, output through the default audio device, controlled from a normal browser tab with a mouse.
5. **Data-driven influences:** edit a YAML file, restart, new tiles appear.

**Non-goals (explicitly cut from the production spec — do not build):** kiosk/attract mode, touchscreen gestures, multi-user policy, launchd supervision, crash persistence, watchdog/auto-restart, 72 h soak requirements, USB-interface routing and device fallback, disaster-bed audio, Prometheus metrics, config hot-reload (restart to reload is fine). Vocals/lyrics are out (model is instrumental).

---

## 2. Assumptions & Decisions (binding)

| # | Area | Decision |
|---|---|---|
| D1 | Backend | **Magenta RealTime 2, local** (open weights ~2.4 B params, C++/MLX engine on Apple Silicon, ~200 ms control latency, weighted text-prompt steering). No network needed after install. See §7 — authoritative, but subject to the API-verification step in CLAUDE.md. |
| D2 | Hardware | Any Apple Silicon Mac (M1 or later), **16 GB RAM minimum** (model working set ~6–8 GB), macOS 14+, ~10 GB free disk. No external hardware. |
| D3 | Interaction | Normal browser tab at `http://localhost:8080`, mouse only. Click a tile to toggle it on (weight 1.0) / off; an active tile reveals a horizontal slider (0.1–1.0) for its weight. Max **6 active** influences; activating a 7th is rejected with a brief UI notice (no auto-evict in the POC). |
| D4 | Audio out | 48 kHz stereo float32 → `sounddevice` (PortAudio/CoreAudio) → **system default output device**, blocksize 1024 frames. −3 dB master gain + hard clip guard at −1 dBFS (full limiter not required in POC). |
| D5 | Visual feedback | The tiles themselves: active tiles show an animated fill bar of the **live smoothed weight** (not the target), so the operator can watch ramps happen. A header shows buffer depth and generator real-time factor. |
| D6 | Stall behavior | Texture-freeze fallback from a 30 s history of played audio (§6.5) — no loops, no silence. Simplified granular hold, not a full WSOLA engine. |
| D7 | Lifecycle | Start: `continuum-poc` (console script). Stop: Ctrl-C (0.5 s gain fade — the only permitted fade, operator-initiated only). No supervision; if it crashes, the operator restarts it. |
| D8 | Cold start | Stream begins from a built-in `_idle_ambient` embedding ("slow warm ambient pads, weightless, gentle pulse, instrumental"); audio opens once ≥6 s is buffered. Boot-to-audio target ≤90 s (model load dominates). |
| D9 | Scale | Starter config of **20 influences**, single 4×5 grid, one page. Schema supports more; pagination is not built. |

---

## 3. Tech Stack

Python 3.11 · `magenta-rt` (§7) · `numpy ≥1.26` · `sounddevice ≥0.4.6` · FastAPI + uvicorn (WebSocket + static UI) · `pydantic ≥2.6` + `PyYAML` (config) · stdlib `logging` (one rotating file + console) · plain HTML/CSS/JS frontend, no framework, no build step · `pytest` + a fake-backend stub for unit tests. Pin everything in `pyproject.toml`.

---

## 4. System Architecture

One process, four moving parts:

```
influences.yaml ─► EmbeddingCache (startup) ─► SteeringEngine ─► GeneratorWorker ─► ChunkBuffer ─► AudioOutput
                                                  ▲     (50 Hz springs,  (thread; owns      (chunks+state │ (PortAudio
browser tab ◄─ WebSocket ◄─ FastAPI server ───────┘      typed blend,     ALL magenta_rt     snapshots,    │  callback,
   (UI)            (asyncio)                             delta cap)       calls)             PCM ring) ────┘  history→
                                                                                        StallExtender ◄── 30 s history
```

- **EmbeddingCache** — embeds every configured prompt at startup (plus `_idle_ambient`), caches `id → np.float32[D]` in memory and on disk (`var/embeddings/<sha256(model_tag+prompt)>.npy`). **No embedding call ever runs after startup.**
- **SteeringEngine** — targets + critically damped smoothed weights at 50 Hz; composes the typed/layered embedding per chunk; enforces the per-chunk delta cap.
- **GeneratorWorker** — one dedicated thread; the only code (besides EmbeddingCache at startup) that touches `magenta_rt`. Loop: snapshot embedding → `generate_chunk` → push to buffer; handles flush requests.
- **ChunkBuffer** — queue of `(samples, state_snapshot, embedding)`; lock-free SPSC PCM ring for the audio callback; 40 ms equal-power crossfade at every chunk boundary; depth thresholds → extender signals.
- **StallExtender** — 30 s ring of played audio; emergency texture-freeze source.
- **AudioOutput** — `sounddevice.OutputStream` callback: copy from ring (or extender), apply gain, never lock/allocate/log; feeds played audio to the extender history.
- **Server** — serves `static/`, one WebSocket: client sends actions, server broadcasts state at 10 Hz.

Threading contract: steering state behind one mutex (held µs); `read_pcm` paths are wait-free (preallocated, atomic indices); audio callback touches only the ring/extender and atomic counters.

---

## 5. Data & Control Flow

1. Click → `{"type":"toggle","id":"jellyfish"}` over WS.
2. Server validates (exists, ≤6 active, 300 ms debounce per tile) → `SteeringEngine.set_target(id, 1.0)` (or 0.0) → this counts as a **user event**.
3. User event → GeneratorWorker requests **flush to 2 s horizon** (§6.4): buffer truncates, returns the state snapshot of the last kept chunk, generation resumes from it with the now-ramping embedding.
4. Each iteration: one embedding snapshot per chunk → `state, chunk = mrt.generate_chunk(state, style)` → push.
5. Buffer crossfades chunk into the PCM ring; callback plays it; played audio appends to extender history.
6. UI receives 10 Hz state broadcasts and animates tile fills.

Steady state: generator sleeps whenever depth ≥ target (8 s), so embeddings only change during ramps and the stream idles at constant style.

---

## 6. Core Morphing Engine (normative)

### 6.1 Typed, layered weighting — never naïvely average

Each influence: `type ∈ {theme, mood, genre, instrumentation, style}`, user weight *u*ᵢ ∈ [0.1, 1.0], smoothed *w*ᵢ(t). Per chunk:

1. Within each type with any wᵢ > 10⁻³: ŵᵢ = (wᵢ·base_weightᵢ) / Σⱼ∈type (wⱼ·base_weightⱼ).
2. Type coefficients (config `type_coefficients`, defaults: theme 0.30, mood 0.25, genre 0.25, instrumentation 0.15, style 0.05) are **renormalized over active types only** — inactive types never dilute.
3. **e** = Σₜ ĉₜ Σᵢ∈t ŵᵢ Eᵢ — a convex combination; do **not** unit-normalize the result (matches how the backend blends, §7).
4. If nothing is active: use the `_idle_ambient` embedding. Never a zero vector, never silence.

A fading-out influence keeps contributing with its decaying wᵢ — the blend passes *through* intermediate mixtures, which is the pigment-mixing behavior.

### 6.2 Critically damped smoothing (no step changes)

Per influence at 50 Hz (Δt = 20 ms), spring toward target *u*:

```
ω = 4/τ;  a = ω²(u − w) − 2ω·v;  v += a·Δt;  w += v·Δt    # clamp w∈[0,1]; snap when |u−w|,|v| < 1e-4
```

τ = clamp(1.5 + 3.5·|u − w₀|, 1.5, 5.0) s, chosen when the target changes (config `ramp.min_s`/`ramp.max_s`).

### 6.3 Per-chunk embedding delta cap

Before generation, with e_prev = embedding of the last chunk pushed: if ‖e − e_prev‖₂ > `max_embedding_delta` (default **0.10**), scale the delta down to the cap. This bounds style velocity per 2 s block — the mechanism that keeps tempo/key/density/motif transitions gradual no matter how fast the operator clicks. At 0.10/block a full single-influence swap completes in ~5 blocks ≈ 10 s.

### 6.4 Reactive flush-and-regenerate (the responsiveness trick)

The buffer targets **8 s** depth for stall safety, but buffered audio embodies old embeddings. On each user event (coalesced to ≤1 flush per 1.5 s; never triggered by ramp motion alone):

1. Truncate the buffer to `flush_keep_horizon_s = 2.0` of unplayed audio (skip if already ≤2 s).
2. Resume generation from the state snapshot stored with the last kept chunk, using current embeddings.

The model conditions on prior audio via that state, so the splice is an ordinary chunk boundary (40 ms crossfade) — inaudible. Depth refills at (RTF−1) per wall-second. Result: changes audible in ≤2 s while keeping a deep cushion at rest.

### 6.5 Buffering & stall fallback (defaults in `engine.yaml`)

`buffer.target_s: 8`, `arm_extender_s: 4`, `emergency_s: 2`, `flush_keep_horizon_s: 2`, `recover_s: 5`, `history_s: 30`, `crossfade_ms: 40`.

- **<4 s:** arm extender (pre-render 4 s); log `buffer_low`.
- **<2 s:** switch source to extender (250 ms equal-power crossfade). POC extender = simplified texture freeze: read head drifts at 0.85× real time through the last ~12 s of history; emit 100 ms Hann-windowed grains, 50% overlap, start jitter ±20 ms. No exact looping; sustains current character indefinitely.
- **Recover at ≥5 s fresh audio:** 1 s crossfade back. Generator state was never lost (it was late, not dead), so it's the same musical thread.
- Generator thread dies (engine error / no heartbeat 15 s): extender keeps playing; rebuild the backend instance once in a fresh thread (~30–60 s, covered by the extender); if the rebuild fails, log clearly and keep the extender running until Ctrl-C. Never fade to silence.

### 6.6 Chunk boundaries

Every chunk is appended with a 40 ms equal-power (cos²/sin²) crossfade over the previous tail. Model context-conditioning provides musical continuity; the crossfade kills residual sample-level discontinuity.

---

## 7. Backend Integration — Magenta RealTime 2 (reference surface)

> This section describes the expected API surface. It may postdate your training data. **Before wiring the real backend, verify the actual installed package's API per the procedure in CLAUDE.md and adapt `generator.py`/`embeddings.py` to what is actually published** — keeping the rest of the system exactly as specified (everything outside those two files is backend-agnostic by design).

**Install (one-time network):**
```bash
pip install magenta-rt          # macOS arm64; bundles the streaming inference engine
python -m magenta_rt.fetch      # downloads ~6 GB weights to ~/.cache/magenta-rt/
```

**Init (main thread, once per process; 30–60 s):**
```python
from magenta_rt import system
mrt = system.MagentaRT(device="mlx", lazy=False)
```
`generate_chunk` may then be called from a single dedicated worker thread. Never call it from two threads concurrently.

**Embeddings:** `emb = mrt.embed_style("text prompt, instrumental")` → 1-D float32 vector (expected D=768; read D from the actual returned shape and use it everywhere — never hard-code 768 outside one constant). ~50–150 ms/call, startup only. Weighted means of embeddings are the intended steering mechanism. Append `", instrumental"` to every prompt centrally in EmbeddingCache.

**Generation:**
```python
state, chunk = mrt.generate_chunk(state=state, style=blended_vector,
                                  temperature=1.1, topk=40)   # state=None on first call
```
- `chunk.samples`: `np.ndarray (96000, 2) float32`, **2.0 s @ 48 kHz stereo**, ±1.0 nominal. (Verify rate/shape from the real package; adapt constants.)
- `state`: opaque, **immutable** snapshot (~8 MB; rolling ~10 s audio context). Storing per-chunk states and later resuming from any of them is what enables §6.4. Retain ≤5 (4 buffered chunks + 1 in flight). If the real package's state is mutable, deep-copy it per chunk; if copying is unsupported, degrade §6.4 to `flush_keep_horizon_s` = depth (no rewind) and log a `feature_degraded` warning — do not break gaplessness.
- Throughput: expect RTF ≈ 1.25× on M-series (2 s of audio in ~1.6 s); first 2–3 calls are warm-up — generate and discard 3 chunks before the buffering clock starts. Measure and log actual RTF at startup.
- Control latency ~200 ms: the style passed for chunk *k* shapes chunk *k* itself.
- Errors: engine exceptions → rebuild instance (§6.5); a call taking >4 s wall = stall, not an error — let it finish.

---

## 8. Module / File Structure

```
continuum-poc/
├── pyproject.toml                 # pinned deps; console script `continuum-poc`
├── README.md                      # install, run, edit influences, troubleshooting
├── config/
│   ├── engine.yaml                # every numeric default above, same key names
│   └── influences.yaml            # 20 starter influences (§12)
├── continuum_poc/
│   ├── main.py                    # boot, wiring, Ctrl-C shutdown
│   ├── config.py                  # pydantic models + loader (validate, reject unknown keys)
│   ├── engine/
│   │   ├── embeddings.py          # EmbeddingCache  (magenta_rt allowed here, startup only)
│   │   ├── steering.py            # springs, typed blend, delta cap   (pure numpy)
│   │   ├── generator.py           # GeneratorWorker  (ONLY runtime magenta_rt importer)
│   │   ├── buffer.py              # ChunkBuffer + PCM ring + crossfader (pure numpy)
│   │   ├── extender.py            # StallExtender (pure numpy)
│   │   └── output.py              # AudioOutput (sounddevice)
│   └── server/
│       ├── app.py                 # FastAPI: /, /ws, /healthz
│       └── static/ (index.html, app.js, style.css)
└── tests/
    ├── fake_backend.py            # deterministic stub: sine-mixture chunks derived from the
    │                              #   style vector, so steering tests can assert audible-change timing
    ├── test_steering.py  test_buffer.py  test_extender.py  test_config.py
```

Only `engine/generator.py` and `engine/embeddings.py` import `magenta_rt`; everything else tests against `fake_backend.py`.

---

## 9. Setup & Run

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e .
python -m magenta_rt.fetch
continuum-poc                      # loads model, buffers 6 s, starts audio, serves UI
# → open http://localhost:8080 — click tiles, drag sliders
# Ctrl-C to stop (0.5 s fade)
continuum-poc --check              # validate config + embed all prompts, then exit (no audio)
continuum-poc --fake-backend      # run the full app against tests/fake_backend.py — develop the
                                   # UI/buffer/steering without the 6 GB model
```

`--fake-backend` is required functionality, not a test helper: it must exercise the identical code path (threads, buffer, flush, extender) with the stub generator.

---

## 10. Component Interfaces (exact contracts)

```python
class Influence(BaseModel):
    id: str            # ^[a-z0-9_]{1,32}$, unique
    label: str         # ≤24 chars
    type: Literal["theme","mood","genre","instrumentation","style"]
    prompt: str        # 1–200 chars
    base_weight: float = 1.0      # (0, 2]
    color: str | None = None

class EmbeddingCache:
    def build(self, influences, embed_fn) -> None
    def get(self, id: str) -> np.ndarray          # float32[D]
    idle_embedding: np.ndarray

@dataclass(frozen=True)
class SteeringSnapshot:
    embedding: np.ndarray                          # float32[D], blended + delta-capped
    weights: dict[str, float]                      # smoothed, for the UI
    user_event_seq: int                            # bumps on set_target → drives flushes
class SteeringEngine:
    def set_target(self, id: str, weight: float) -> None     # 0.0 = deactivate; thread-safe
    def tick(self, dt: float) -> None                        # 50 Hz timer thread
    def snapshot(self) -> SteeringSnapshot                   # once per chunk
    def notify_pushed_embedding(self, e: np.ndarray) -> None # delta-cap reference

@dataclass
class BufferedChunk:
    samples: np.ndarray        # float32[96000,2]
    state: object              # backend state to resume AFTER this chunk
    embedding: np.ndarray
class ChunkBuffer:
    def push(self, c: BufferedChunk) -> None                 # blocks at target depth
    def flush_to_horizon(self, keep_s: float) -> object|None # → resume state
    def read_pcm(self, frames: int, out: np.ndarray) -> int  # wait-free
    depth_s: float
    on_low: Event; on_emergency: Event; on_recovered: Event

class StallExtender:
    def observe(self, played: np.ndarray) -> None
    def arm(self) -> None
    def read_pcm(self, frames: int, out: np.ndarray) -> int

# WebSocket  client→server:
{"type":"toggle","id":"..."} | {"type":"set_weight","id":"...","weight":0.1-1.0} | {"type":"hello"}
# server→client (10 Hz):
{"type":"state","active":[{"id":"...","user_weight":1.0,"smoothed_weight":0.42}],
 "buffer_s":7.9,"rtf":1.24,"source":"buffer|extender","seq":123}
```

---

## 11. Edge Cases & Error Handling

| Situation | Behavior |
|---|---|
| Buffer <4 s / <2 s | Arm extender / switch to extender (250 ms xfade); recover at ≥5 s (1 s xfade). §6.5. |
| `generate_chunk` >4 s | Stall path; log `gen_slow`; never kill the call. |
| Mid-chunk control change | In-flight chunk finishes with its old embedding; flush (§6.4) makes the change audible ≤2 s regardless. Never abort a backend call. |
| Click bursts | Springs retarget instantly; flushes coalesce ≤1/1.5 s; 300 ms per-tile debounce. |
| 7th activation | Reject, WS error message, UI toast. |
| Everything deselected | Blend → `_idle_ambient`. Never silence. |
| Generator dead (engine error/no heartbeat 15 s) | Extender covers; one rebuild attempt; on failure keep extender + clear log guidance. |
| Default output device changes (headphones unplugged) | PortAudio error → close + reopen on the new default device; generator/buffer unaffected; ≤2 s outage acceptable in POC (log it). |
| Config invalid | `--check` and startup both fail with exact pydantic field errors, non-zero exit. |
| Cache miss at runtime | Log error, substitute idle embedding, keep playing. |
| WS disconnect / tab reload | Engine state is authoritative; `hello` → full catalog + state. Audio never depends on a connected UI. |
| Clipping | −3 dB master gain; hard clip at ±0.89 (−1 dBFS) with `clip_engaged` counter. |
| Numeric drift | Springs snap at convergence; embedding recomposed fresh each chunk from cached vectors; flush denormals. |

---

## 12. Configuration — `config/influences.yaml`

```yaml
version: 1
type_coefficients: {theme: 0.30, mood: 0.25, genre: 0.25, instrumentation: 0.15, style: 0.05}
max_active: 6
influences:        # ship exactly these 20
  - {id: jellyfish,    label: Jellyfish,    type: theme, prompt: "bioluminescent deep-sea drift, undulating, weightless, aquatic textures", color: "#7fd4ff"}
  - {id: space,        label: Space,        type: theme, prompt: "vast cosmic expanse, slow orbital motion, deep sub bass, shimmering overtones"}
  - {id: thunderstorm, label: Thunderstorm, type: theme, prompt: "rolling thunder, rain textures, electric tension, dark dynamic swells"}
  - {id: desert,       label: Desert,       type: theme, prompt: "shimmering heat haze, wide open dunes, sparse and dry"}
  - {id: melancholy,   label: Melancholy,   type: mood,  prompt: "wistful, minor key, tender, introspective"}
  - {id: euphoric,     label: Euphoric,     type: mood,  prompt: "uplifting, radiant, soaring, triumphant"}
  - {id: tense,        label: Tense,        type: mood,  prompt: "suspenseful, coiled, uneasy pulse"}
  - {id: serene,       label: Serene,       type: mood,  prompt: "calm, spacious, gentle, meditative"}
  - {id: techno,       label: Techno,       type: genre, prompt: "driving four-on-the-floor techno, hypnotic"}
  - {id: jazz,         label: Jazz,         type: genre, prompt: "loose swinging jazz, expressive, improvisational"}
  - {id: orchestral,   label: Orchestral,   type: genre, prompt: "cinematic orchestral, lush strings and brass"}
  - {id: dub,          label: Dub,          type: genre, prompt: "heavy dub, deep bass, cavernous delays"}
  - {id: piano,        label: Piano,        type: instrumentation, prompt: "intimate felt piano"}
  - {id: modular,      label: Modular Synth, type: instrumentation, prompt: "bubbling modular synthesizer patterns"}
  - {id: strings,      label: Strings,      type: instrumentation, prompt: "warm legato string ensemble"}
  - {id: hand_drums,   label: Hand Drums,   type: instrumentation, prompt: "organic hand percussion, djembe and frame drums"}
  - {id: vaporwave,    label: Vaporwave,    type: style, prompt: "vaporwave aesthetic, chopped and slowed, hazy retro digital sheen"}
  - {id: spaghetti_western, label: Spaghetti Western, type: style, prompt: "spaghetti western, twangy reverb guitar, desert expanse, Morricone-esque"}
  - {id: synth_80s,    label: 80s Synth,    type: style, prompt: "1980s analog synthesizers, gated reverb drums, neon arpeggios"}
  - {id: lofi,         label: Lo-fi,        type: style, prompt: "lo-fi texture, tape hiss, dusty warmth, relaxed swing"}
```

`config/engine.yaml`: all numerics with the key names used above (`ramp.min_s: 1.5`, `ramp.max_s: 5.0`, `max_embedding_delta: 0.10`, `buffer.*` per §6.5, `gen.temperature: 1.1`, `gen.topk: 40`, `audio.blocksize: 1024`, `server.port: 8080`, `log.path: var/continuum.log`). Reject unknown keys.

---

## 13. Non-Functional Requirements (POC level)

- Runs **≥2 h** without underruns, unbounded memory growth, or audible artifacts on a 16 GB M-series Mac.
- Single rotating log file (10 MB × 3): startup phases, every user event, flush, buffer threshold, extender engage/recover, errors. Console mirrors INFO+.
- `/healthz` returns `{status, buffer_s, rtf, active, source, uptime_s}`.
- Clean Ctrl-C: 0.5 s gain fade → close stream → join threads → flush logs, exit 0.
- UI is functional, not styled-to-death: dark background, 4×5 grid of labeled tiles, fill bars, header stats. No framework, no build step.

---

## 14. Acceptance Criteria (manually verifiable + scripted where cheap)

1. **Gapless:** 30 min of listening with interactions every ~30 s — zero audible gaps/clicks/silence; `underruns == 0` in `/healthz`. Scripted check: `tests/record_check.py` taps the PCM ring pre-output for 10 min and asserts no interval < −70 dBFS for >10 ms.
2. **Responsive:** toggling a contrasting influence (serene→thunderstorm) is audibly different within 2 s and fully morphed within ~10 s, by ear, 5/5 trials.
3. **Pigment, not playlist:** with *jellyfish* active, adding *space* bends the music toward both — verified by ear: no moment that sounds like "the next track started".
4. **Stall drill:** test hook (`POST /debug/stall?s=10`, debug builds only) suspends the generator 10 s — no gap, texture freeze engages, normal stream returns within ~5 s of resume.
5. **Fake-backend parity:** `continuum-poc --fake-backend` runs the whole app, all unit tests pass against the stub, ≥80% line coverage of `engine/`.
6. **Fresh-machine install:** README steps from clean macOS to playing audio with no undocumented steps.

**Definition of done:** all six pass; `--check` runs clean; total Python ≤ ~2,500 lines excluding tests — if you exceed that, you are over-building the POC.

---

*Build exactly this. Where silent, choose the simplest option consistent with goal order — seamlessness first. The production installation spec (kiosk, watchdog, 72 h, touch hardware) layers on later; keep `engine/` free of UI assumptions so it survives that upgrade.*
