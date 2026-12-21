# MAD-M² reproduction, audit and Select-or-Debate

Course project reproducing *Multi-Agent Debate with Memory Masking* (MAD-M², ICLR 2026; `2603.20215v1.pdf`), and building on it.

**Team:** Naveensurya V (26AI60R10), Sachet Vijay (26AI60R16), Swarnotaj Kundu (26AI60R09).

**New to the project? Start here:** [report/onboarding_guide.md](report/onboarding_guide.md) (PDF: [report/onboarding_guide.pdf](report/onboarding_guide.pdf)), a 20-minute read that needs only the original paper.
**Report:** [report/report.md](report/report.md) (PDF: [report/report.pdf](report/report.pdf)), with figures F1–F6 in [report/figures/](report/figures/).
**Slides:** [report/slides/MAD-M2_project.pptx](report/slides/MAD-M2_project.pptx) (a 15-minute talk of 15 slides, ending with a summary of everything else we did, with a speaker script in the notes, then backup slides for every other part and the sources).
**Plan:** [Plan.md](Plan.md). **Pre-registration:** [notes/preregistration.md](notes/preregistration.md). **Day-by-day log:** [notes/progress.md](notes/progress.md).

## Results in one paragraph

- **Paper protocol.** Under the paper's protocol (five 100-question seeds), MAD, M²(S) and M²(O) reproduce Table 1 within about one seed std.
- **Full sets.** On the full benchmark sets (2,867 questions, Qwen2.5-7B-Instruct), masking does not beat plain debate:
  - M²(S) − MAD = −0.5 pp [−1.2, +0.3]
  - M²(O) − MAD = −0.9 pp [−2.1, +0.2]
- **Other settings.** The null result repeats on Llama-3.1-8B and JEEBench.
- **Response surface.** A measured response surface replaces Assumption 2.1. From it we derive a break-even for detectors, and M²'s single-pass signals fall just short of it.
- **Select-or-Debate.** Our policy (stop, select, or debate with a learned keep-set) beats both M² variants (+1.9 / +2.1 pp, Holm p < 0.01) and ties MAD. The cheap variant does so at 60% of MAD's tokens, and that result transfers to Llama.

## Layout

| Path | What |
|---|---|
| `madmm/` | All code: engine (vLLM), job builders, analysis, figures |
| `madmm/ref_src/` | The official repository's prompts, answer parser and grader, vendored unchanged |
| `ref_MAD-MM/` | Official repository checkout (provides `processed_data/`) |
| `data/jeebench/` | JEEBench dataset |
| `kaggle/` | Kaggle runner (`kernel_main.py`), code dataset (`code_ds/`), one folder per kernel session |
| `results/` | Tables (`*.md`), per-question JSON and figures per experiment. Raw generations (`*.jsonl`) are git-ignored. |
| `notes/` | Pre-registration and progress log |
| `report/` | Report and figures |

Results by experiment:

| Experiment | Location |
|---|---|
| E1 pool, E2 debate replays | `results/main/` |
| E3 response surface, E4 oracle masking | `results/main/e3e4_tables.md` |
| E5 detectors and break-even | `results/e5/` |
| E6 Select-or-Debate | `results/e6/` |
| E7 injected errors | `results/e7/` |
| JEEBench | `results/jee/` |
| Llama | `results/llama/` |
| Full-precision check | `results/fullprec/` |

## Setup

```bash
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -r requirements.txt
```

Generation needs a GPU and `vllm==0.33.0` (see `kaggle/kernel_main.py` for the isolated install used on Kaggle). Every analysis step runs on CPU from the saved generations.

Kaggle credentials go in `.env` (`KAGGLE_API_TOKEN=...`). The file is git-ignored; never commit it.

## Reproducing

The full command list is in §10 of the report. The usual loop:
1. Build a jobs file with `madmm.build_*`.
2. Run it with `madmm.engine` on a GPU (Kaggle via `kaggle/kernel_main.py` and `kaggle/code_ds/run_config.json`, or locally).
3. Run the matching analysis module.

Every engine run resumes from its JSONL output.

```bash
python -m madmm.figures report/figures     # regenerate F1-F6 from the saved tables
python report/deck/deck_data.py            # collect slide numbers from the result tables
node report/deck/build_deck.js             # rebuild the slides (needs pptxgenjs)
python report/build_pdf.py                 # report.md -> report.pdf (needs markdown + Chrome)
```
