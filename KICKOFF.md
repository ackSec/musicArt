# How to run this build with Claude Code

## One-time setup
1. Make sure `SPEC.md` and `CLAUDE.md` are committed at the root of your GitHub repo (clone it locally if you haven't).
2. Open the repo folder in VS Code, open the terminal (or the Claude Code panel), and start Claude Code.

## Kickoff prompt — paste this into Claude Code:

```
Read CLAUDE.md and SPEC.md in full, then build the Continuum POC from start
to finish: scaffold, implement, test, install dependencies, verify the real
magenta-rt API per CLAUDE.md Phase 2, download the model weights (ask me
before the big download), and finish by running the app for me with the UI
URL printed. Follow the three phases in CLAUDE.md strictly — fake backend
working end-to-end before touching the real model. Commit at the end of each
phase. When you're done, give me: (1) the command to start it, (2) what to
listen for to verify the acceptance criteria, (3) any places where reality
differed from SPEC and what you did about it.
```

## Tips
- **Permissions:** when Claude Code asks to run commands, the fastest workflow is to allow the safe recurring ones (pytest, pip in the venv, git commit) "always for this project". Avoid blanket `--dangerously-skip-permissions` for a build that installs packages.
- **Long build:** Phase 1 is the bulk of the code (~30–60 min of agent work). The model download in Phase 2 (~6 GB) and first model load (30–60 s) are the slow human-visible waits.
- **The riskiest moment** is Phase 2 step 1–2: the spec's backend section may not match the published `magenta-rt` package exactly. CLAUDE.md instructs the agent to verify the installed API empirically and adapt only the two backend files — if it reports the package doesn't exist or looks very different, that's the point to come back and we'll adjust the spec (e.g., fall back to the cloud Lyria RealTime backend).
- **Verifying the result:** acceptance criteria 2 and 3 (responsiveness, pigment-mixing feel) are by-ear — budget 10 minutes of clicking tiles and listening.
- After it works, ask Claude Code to push the branch and open a PR so the working POC is preserved on GitHub.
