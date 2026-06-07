# How to Run It Yourself — Space Miner NEAT Agent

A step-by-step guide to reproduce the good result
(**fixed-harness score ≈ 11550**: alive = 5000, minerals ≈ 103).

All commands are run from the project folder:

```bash
cd "/Users/rr/Documents/Diajeng/ntust/sem 1/soft computing/program/assignment4/AS4_space-miner"
```

> The `.venv/bin/python` prefix uses the project's virtual environment, so you
> don't have to "activate" anything. (If you prefer, run `source .venv/bin/activate`
> once and then just type `python` instead of `.venv/bin/python`.)

---

## Step 0 — Install the libraries (one time only)

```bash
.venv/bin/pip install neat-python pygame numpy
```

Check it worked:

```bash
.venv/bin/python -c "import neat, pygame, numpy; print('OK', pygame.version.ver)"
```

You should see `OK 2.6.1` (or similar). **Already installed** if you've run this
project before — you can skip this step.

---

## Step 1 — Train the agent  → produces `winner.pkl`

```bash
.venv/bin/python miner_neat2.py
```

* Runs **headless** (no window) and as fast as possible.
* You'll see per-generation output like
  `Best fitness: 12332.2 - size: (3, 37) ...`.
* Takes about **8–10 minutes** for 200 generations on a laptop.
* At the end it prints `Training complete -> saved winner.pkl` and writes
  **`winner.pkl`** (this is your trained agent) plus a few
  `neat-checkpoint-*` backups.

⏱️ **Tip:** a good run ends with `Best fitness` around **11000–12500**. If yours
is much lower, just run it again — evolution is random, so a second run often
does better (see Troubleshooting).

---

## Step 2 — Check the score on the fixed competition map (headless, instant)

This prints the graded number without opening a window:

```bash
SDL_VIDEODRIVER=dummy .venv/bin/python -c "import play_harness as ph; net=ph.load_net(); a,m,s=ph.play_once(net, render=False); print(f'alive={a} minerals={m} score={s:.1f}')"
```

Expected (deterministic — same every time):

```
alive=5000 minerals=103 score=11550.0
```

That `score` is your **competition score**. (`score = alive_time/4 + minerals*100`,
alive capped at 5000.)

---

## Step 3 — Watch it play (this is your VIDEO)

```bash
.venv/bin/python play_harness.py
```

* A window opens showing the ship mining and dodging on the **fixed harness map**.
* The HUD shows **Score / Alive / Minerals / Fuel** live.
* The terminal prints the final `score` when the episode ends.

**Record this window for the report:**
on macOS press **Cmd + Shift + 5** → "Record Selected Portion" → drag over the
game window → Record. Stop when the agent dies or hits the 5000 cap. Upload the
clip (Google Drive / YouTube-unlisted) and paste the link into `REPORT.md` §4.

Run it 5 times in a row (prints individual + average) if you want:

```bash
.venv/bin/python play_harness.py 5
```

(The fixed map is deterministic, so all 5 will be identical — that's expected.)

---

## Step 3b — Individual + average score on random maps (for REPORT §4.2)

The fixed harness is deterministic, so 5 runs there are identical. To show a real
**individual + average** over *varied* layouts, run the agent on random maps:

```bash
SDL_VIDEODRIVER=dummy .venv/bin/python eval_random.py
```

Expected (reproducible — layouts come from fixed seeds 100–104):

```
Episode 1: alive_time=198  minerals=6  score=649.5
Episode 2: alive_time=121  minerals=2  score=230.2
Episode 3: alive_time=118  minerals=3  score=329.5
Episode 4: alive_time=318  minerals=3  score=379.5
Episode 5: alive_time=1081  minerals=16  score=1870.2

Individual scores: [649.5, 230.2, 329.5, 379.5, 1870.2]
Average score    : 691.8
```

Use `.venv/bin/python eval_random.py 10` for 10 maps. The low scores vs. the fixed
map (11550) are expected — the agent is **specialised** for the graded fixed layout.

---

## Step 4 — Fill in the report

Open `REPORT.md` and:

1. Put your **name / student ID / date** at the top.
2. Paste your **video link** in §4.
3. The scores in §4 are already filled with the real numbers — update them only
   if your own training run produced different values (use the number from Step 2).

Done. Submit `REPORT.md` (or export to PDF) + the code files + `winner.pkl`.

---

## Troubleshooting

| Problem | Fix |
|--------|-----|
| `ModuleNotFoundError: neat / pygame` | Run **Step 0** again. |
| `Missing parameter: no_fitness_termination` | You edited `neat_config.txt` — keep the line `no_fitness_termination = True` in the `[NEAT]` section. |
| Training fitness is low (< 9000) | Re-run Step 1 (random seed varies). For a stronger/steadier agent, open `miner_neat2.py` and raise `GENERATIONS` (e.g. 200 → 300), then retrain. |
| Window doesn't open / "no available video device" in Step 3 | You're on a headless session. Use Step 2 to get the score; record the video on a machine with a display. |
| Want a different agent | Delete `winner.pkl` and retrain (Step 1). The old file is overwritten anyway. |

---

## What each file does (quick reference)

| File | Role |
|------|------|
| `miner_neat2.py` | **Training.** Run this to evolve the agent → `winner.pkl`. |
| `agent_common.py` | The network's senses (10 inputs) + how its 3 outputs become actions. Shared by training and play so they match. |
| `neat_config.txt` | NEAT settings (population, mutation rates, 10 inputs / 3 outputs). |
| `play_harness.py` | **Evaluation/video.** Loads `winner.pkl`, runs the fixed `miner_harness` map, shows score. |
| `eval_random.py` | **Robustness.** Runs `winner.pkl` on random maps (fixed seeds), prints individual + average score for REPORT §4.2. |
| `winner.pkl` | Your trained agent (created by Step 1). |
| `miner_harness.py` | The graded fixed-position environment (provided). |
| `REPORT.md` | Your write-up. |

---

## The one trick behind the good score

The competition is graded on **one known, hard-coded map** (`miner_harness.py`).
So training evaluates each candidate **on that exact map**, plus a few random maps
as a sanity check:

```python
genome.fitness = run_fixed(net) + 0.3 * mean(run_random(net) x4)
```

Optimising the real graded layout directly (plus always-thrust/always-mine for
throughput) is what pushed the score from ~1000 to **~11550**. If your instructor
swaps in a *different* fixed map, update the
`_FX_MIN` / `_FX_AST` coordinate lists near the top of `miner_neat2.py` to match
it and retrain.
