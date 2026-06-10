# Continuum POC (musicArt)

An interactive musical art exhibit: one continuous, never-stopping stream of
instrumental music that morphs seamlessly — like pigment mixing — as you
toggle and blend weighted "influences" from a browser. See `SPEC.md` for the
full specification and `CLAUDE.md` for the build phases.

## Requirements

- Apple Silicon Mac (M1+), macOS 14+, 16 GB RAM, ~10 GB free disk
- Python 3.11 or 3.12 (`brew install python@3.11`)
- Speakers/headphones on the system default output device

## Install

```bash
git clone <this repo> && cd musicArt
/opt/homebrew/opt/python@3.11/bin/python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Run

```bash
continuum-poc --fake-backend   # full app with the deterministic sine-mixture
                               # stub — no model needed; develop/demo the
                               # UI, buffering, flush and stall machinery
continuum-poc --check          # validate config + embed all prompts, exit
continuum-poc                  # the real model (requires Phase-2 backend
                               # install + weights; see below)
```

Then open <http://localhost:8080>. Click a tile to toggle an influence
(max 6 active); drag the slider on an active tile to set its weight. The
animated fill bar shows the *live smoothed* weight, so you can watch morphs
ramp. The header shows buffer depth, generator real-time factor, and the
audio source (`buffer` = normal, `extender` = stall fallback). Ctrl-C stops
with a 0.5 s fade.

## Editing influences

Edit `config/influences.yaml` (id, label, type, prompt, optional
base_weight/color), restart the app, and new tiles appear. Engine numerics
(buffer depths, ramp times, delta cap, port...) live in `config/engine.yaml`.
Unknown keys are rejected on startup.

## Tests & acceptance checks

```bash
pytest                                   # unit tests (fake backend)
pytest --cov=continuum_poc/engine       # with engine coverage
python tests/record_check.py            # 10-min scripted gaplessness check
python tests/record_check.py --seconds 90   # quick smoke version
# stall drill (app running with --fake-backend or --debug):
curl -X POST "http://localhost:8080/debug/stall?s=10"
```

## Real backend (verified in Phase 2)

The real backend is **magenta-rt 2.0.2** (Magenta RealTime 2) with the MLX
engine, adapted in `continuum_poc/engine/generator.py` (the only runtime
`magenta_rt` import site). One-time setup:

```bash
pip install -e ".[real]"          # magenta-rt[mlx]==2.0.2
mrt models init                   # shared resources (~1.4 GB: MusicCoCa + SpectroStream)
mrt models download mrt2_base     # 2.79 GB, 2.4B params — needs Max/Pro-class chip
mrt models download mrt2_small    # 0.46 GB, 230M — real-time on any Apple Silicon
continuum-poc --check             # validates config + embeds all prompts
continuum-poc                     # run (or --model-size mrt2_small)
```

Weights live under `~/Documents/Magenta/magenta-rt-v2` (override with
`MAGENTA_HOME`). If the header RTF sits below ~1.1 with `mrt2_base`, run
with `--model-size mrt2_small`.

If `mrt models download` stalls, fetch the files manually (resumable):

```bash
cd ~/Documents/Magenta/magenta-rt-v2/models && mkdir -p mrt2_base mrt2_small
B=https://huggingface.co/google/magenta-realtime-2/resolve/main/models
curl -L -C - -o mrt2_base/mrt2_base.mlxfn                $B/mrt2_base/mrt2_base.mlxfn
curl -L -C - -o mrt2_base/mrt2_base_state.safetensors    $B/mrt2_base/mrt2_base_state.safetensors
curl -L -C - -o mrt2_small/mrt2_small.mlxfn              $B/mrt2_small/mrt2_small.mlxfn
curl -L -C - -o mrt2_small/mrt2_small_state.safetensors  $B/mrt2_small/mrt2_small_state.safetensors
```

## Troubleshooting

- **No sound**: check the system default output device and volume; the app
  follows the default device and reopens the stream if it changes (≤2 s
  outage, logged).
- **Port 8080 busy**: change `server.port` in `config/engine.yaml`.
- **`--fake-backend` says tests/fake_backend.py not found**: run from the
  repo checkout root.
- **Config errors on startup**: the exact pydantic field error is printed;
  fix the YAML key it names (unknown keys are rejected by design).
- **Buffer drops / `extender` badge shows often**: the generator is slower
  than real time on this machine; the texture-freeze fallback is doing its
  job. Check the logged RTF at startup.
- Logs: `var/continuum.log` (rotating, 10 MB × 3) mirrors the console.
