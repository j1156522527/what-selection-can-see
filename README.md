# What Selection Can See

Code, run records, raw logs, and trained policies for the paper:

> **What Selection Can See: Persistence, Credit Assignment, and Exploration Scale in the Evolution of Offspring Provisioning**
>
> Qingwen Ji — Nanjing Institute of Technology, Nanjing 211167, China (`j1156522527@gmail.com`)

This **v1.2** release matches the finalized resubmission manuscript in `paper/latex/` (formatted for *Artificial Life*, MIT Press), adding the targeted rebuttal controls (isolated homogeneous-world 3-arm SUTVA controls, 25-year 80-generation ES extensions on $s_1, s_3$, and 40M `--civilisation` / `--entropy 0` PPO controls), the reproducible statistical audit pipeline (`experiments/revision_audit.py`), and all **87** verified trained policy checkpoints.

EraWorld is a GPU-vectorized, non-episodic multi-agent ecology with birth, juvenile development, senescence, mortality, and local food transfer. In high-survival colonies, mandating food transfer to adjacent hungry juveniles of one's own group raises long-term collective return by 1.95×–3.04×, yet parameter-sharing, group-reward PPO trained from scratch settles on rare, indiscriminate giving. The paper isolates three coupled boundaries governing when cross-generational cooperation enters selection or learning gradients:

- **Ecological persistence and horizon compounding (C1–C2):** whether colonies survive long enough and evaluation spans enough generations for rescued infants to mature and compound group return;
- **Algorithmic credit assignment (C3):** how shared group rewards and an immediate same-step transfer reward trap matched PPO in an indiscriminate-bias attractor while whole-generation ES integrates century-scale gains;
- **High-dimensional exploration scale (C4):** how global $O(\sigma\sqrt{d})$ stability caps force isotropic evolution into a low signal-to-noise regime, and how local scale relaxation unlocks targeted provisioning without engineered conjunction gates.

---

## Contents

| Path | What it holds |
|---|---|
| `tensorworld/` | The EraWorld simulator (`eraworld.py`, `maps.py`), policy network (`agent.py`), group-reward PPO with PopArt (`erappo.py`), and OpenAI-ES (`evolution.py`, `evolve.py`). |
| `experiments/` | Training, evolution, evaluation, rebuttal control (`eval_homogeneous_3arm.py`), and statistical audit (`revision_audit.py`) scripts (see [Where each result comes from](#where-each-result-comes-from)). |
| `experiments/queues/` | The exact job lists from which runs were launched: Kaggle (`kaggle_*.json`, including `kaggle_rebuttal_*.json`), local GPU (`local_*.sh`, `host_batch*.json`), and Colab (`colab_runs.json`). |
| `scripts/` | Reproducible batch launcher (`rebuttal_reruns.sh`) for the targeted v1.2 rebuttal controls. |
| `results/` | Raw logs and JSON summaries for every run in the paper, organized by platform (`era_diag/` local, `kaggle/`, `colab/`, `host_batches/`), plus `revision_audit_summary.json`. |
| `results/era_diag/*.pt` | The 87 trained policies reported in the paper (531.7 MB / 507.1 MiB; excluded from git via `.gitignore`, archived separately; see [Trained policies](#trained-policies)). |
| `results/checkpoints_manifest.json` | Provenance, byte size, and SHA-256 digest for all 87 trained policies. |
| `tests/test_env.py` | 135 unit tests covering the simulator, cue channels, PPO with PopArt, and OpenAI-ES. |
| `paper/` | The authoritative LaTeX manuscript and compiled PDFs (`latex/`), figure scripts (`make_figures.py`, `make_framework_fig.py`, `make_ecology_fig.py`), and headline statistics script (`reproduce_stats.py`). |

---

## Setup

Verified on Python 3.11.15 (CPU) with the pinned package versions in `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate   # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

`requirements.txt` pins the exact versions verified below; `pyproject.toml` specifies looser compatible ranges. GPU runs used the CUDA build of PyTorch available on each platform (NVIDIA T4 on Kaggle, NVIDIA L4 on Colab, and a local RTX 4080).

---

## Check the installation

Run all commands from the repository root.

**Unit tests** (135 tests, ~1–2 minutes on CPU):

```bash
pytest -q
```

Appendix B of the paper notes these 135 public unit tests (plus 10 internal tests for a local GPU job-dispatch wrapper excluded from this public release).

**Deterministic fingerprint** (Appendix B; requires the trained policies in `results/era_diag/`):

```bash
python experiments/world_fingerprint.py t4_instinct_s1_direct_y100 --steps 100 --device cpu
```

Expected output: `t4_instinct_s1_direct_y100 100 steps: living 1234, fingerprint 31a2446a09b0103356f9dc0d`. This uses the default 2 copies per map (other `--copies` values produce distinct, equally deterministic fingerprints) and takes ~10 seconds on CPU.

---

## Recompute the statistics, figures, and manuscript PDF

These commands require only the logs in `results/` and finish in a few seconds:

```bash
python paper/reproduce_stats.py
python experiments/revision_audit.py
python paper/make_figures.py
python paper/make_ecology_fig.py
```

`reproduce_stats.py` prints:

- the 40-cell fitness landscape OLS interaction ($R^2 = 0.8343$, interaction $t = +5.47$);
- the mature-ecology four-bin compounding test (5/5 strictly monotonic);
- Page's trend test across 25/50/100 years ($L = 69$, exact $p = 0.0014$; paired $t = 5.44$);
- the five exact 5-versus-5 Mann–Whitney $U$ tests ($U = 25$, $p = 0.00397$, Holm-adjusted $p_{\mathrm{adj}} = 0.0198$);
- the 20-map-clustered causal net gains and recipient age shares.

The regression, compounding test, and map-clustered net gains are computed directly from raw files in `results/`. Page's test and the Mann–Whitney tests take per-lineage summary values verified against the logs and checkpoints.

`make_figures.py` and `make_ecology_fig.py` write all seven manuscript figures (`fig0_framework.png` through `fig5_demography_and_probes.png`, plus `fig_eraworld_ecology.png`) to `paper/latex/figures/`. `experiments/revision_audit.py` recomputes all rebuttal and lineage-level audit tables into `results/revision_audit_summary.json`.

To recompile the manuscript PDF using [Tectonic](https://tectonic-typesetting.github.io/) (or any LaTeX distribution with BibTeX and `apacite`):

```bash
cd paper/latex && tectonic main.tex
```

Line 3 of `paper/latex/main.tex` toggles between the *Artificial Life* submission layout (`\reviewmodetrue`: dedicated cover page, double spacing, line numbers) and the compact preprint layout (`\reviewmodefalse`, compiled as `paper/latex/main_arxiv.pdf`).

---

## How runs are named

Every run has a canonical stem shared across all log and output files in `results/`, so `find results -name '*t4_instinct_s1_two_y100*'` locates every artifact for a run.

| Name | Run |
|---|---|
| `t4_instinct`, `t4_instinct_s1` … `_s4` | PPO from scratch, 40M steps, seeds 0–4 ($\text{PPO}_0$–$\text{PPO}_4$ in Table 2) |
| `t4_instinct_s<k>_direct_y100` | High-survival baseline $A_k$: 100-year full direct-pass ES, 100 generations, starting from $\text{PPO}_k$. ($A_0$'s logs retain its original stem `t4_instinct_direct_y100`; checkpoint is byte-identical.) |
| `t4_instinct_s<k>_two_y{25,50,100}` | 2-parameter ES on $(w_{\text{cue}}, b_{16})$ at each horizon (Table 5). `_g80` = 80-generation extension; `_l4` = L4 cross-GPU replication. |
| `t4_instinct_s<k>_cue_y100` (`s0`: `t4_instinct_cue_y100`) | Isotropic ES on the full 23,783-parameter cued action head |
| `_bias_y100`, `_fakecue_y100` | Bias-only (1D) and zero-correlation sham-cue (2D) controls |
| `_two_s02_y100`, `_m4a_lr01_y100`, `_m4b_y100` | Small-scale ($\sigma = 0.02$), learning-rate ($\sigma = 0.02, \mathrm{lr} = 0.1$), and mixed-scale ES |
| `_split_y100`, `_dist_y100` | Split cues (3D) and 6-distractor cues (8D) |
| `t4_instinct_s<k>_ppo_two_g9999[_popart[_mc, _lr3e3, _ent05, _ent0, _civ, _400m]]` | Matched PPO on the same 2 parameters ($\gamma = 0.9999$), plus PopArt, 64y Monte Carlo ($\lambda = 1.0$), hyperparameter sweeps ($\mathrm{lr} = 3\times 10^{-3}$, entropy $0.05$, or entropy $0$), cross-death `--civilisation` return, and 400M budget |
| `t4_instinct_cue_ppo_s<k>`, `t4_instinct{,_s1}_400m` | From-scratch direct-cue PPO (40M) and scaled uncued PPO (400M) |

Files per run:

| File | Contents |
|---|---|
| `<run>.log` | Training output (first line prints the full configuration) |
| `<run>.jsonl` | One JSON record per ES generation or PPO update |
| `<run>_eval.log` | 250-year persistence evaluation (survival, median lifespan, terminal population) |
| `why_no_give_<run>.log` | Context giving rates and 3-arm (`as trained` / `always give` / `never give`) comparison (`--repeats 5` logs end in `_no_give5.log` / `_nogive5.log`) |
| `age_<run>.log` | Under-5 mortality per birth and age-stratified giving |
| `post_eval_<run>.json` | 20-map-clustered causal net gain, 2×2 context matrix, same-step reward increment, and recipient age audit |

---

## Where each result comes from

| Paper Element | Script | Result Files |
|---|---|---|
| Figure 1, Table 1 | `paper/make_framework_fig.py` | Conceptual schematic & residual-channel architecture specification (§3) |
| Table 2 | `why_no_give.py <policy> --repeats 5` | `results/host_batches/host_batch{4,5,6}_*/logs/*_no_give5.log` |
| Table 3, Figure 2a | `cue_scan.py` | `results/era_diag/cue_c_<policy>_y{25,50,100,200}.log` |
| Table 4, Figure 2b | `cue_scan.py --years 25 --repeats 12`; `m3b_200y_binned.py` | `results/host_batches/host_batch7_m3_horizon/logs/`; `results/colab/v2_ctrl_l4/era_diag/m3b_200y_*.json` |
| Table 5, Figure 3 | `era_evolve.py` (2D ES), `era_diagnose.py --evaluate`, `why_no_give.py`, `post_eval_details.py` | `*_two_y{25,50,100}*` runs; `post_eval_*.json` |
| Null-drift bands (§4.3, Table 8 notes) | `drift_joint_band.py`, `drift_baseline.py` | `results/era_diag/drift_joint_band.log`, `drift_baseline.log` |
| Tables 6–7, Figure 4 | `era_diagnose.py` (matched PPO & variants) + evaluations | `*_ppo_two_g9999*`, `t4_instinct_cue_ppo_s*`, `*_400m` runs (budgets from `.jsonl` logs) |
| Table 8, Figure 5 | `era_evolve.py` (ablations & controls); `sigma_tol_check.py` (Figure 5a) | Control runs above; `results/colab/v2_ctrl_l4/era_diag/sigma_tol_*.json` |
| Table 9, Figure 6a–b | `post_eval_details.py` | `results/colab/v2_ctrl_l4/era_diag/post_eval_*.json` |
| Table A1, Figure 6c | `probe_give.py` | `results/era_diag/probe_b_s<k>.log`, `results/host_batches/precheck_hs1_probeb/logs/` |
| Generation time (§3.1) | `measure_gens.py` (scripted reference forager) | `results/era_diag/measure_gens.log` |
| Isolated 3-arm SUTVA controls | `eval_homogeneous_3arm.py` | `results/kaggle/rebuttal_homog_{baselines,es100}/results/era_diag/homog_3arm_*.{json,log}` |
| Rebuttal PPO (`--civilisation`, `--entropy 0`) & 25y 80g ES | `scripts/rebuttal_reruns.sh`, `era_diagnose.py`, `era_evolve.py` | `results/kaggle/rebuttal_ppo_civ_ent0/`, `results/kaggle/rebuttal_25y_g80/` |
| Full statistical audit summary | `experiments/revision_audit.py` | `results/revision_audit_summary.json` |
| Fingerprint (Appendix B) | `world_fingerprint.py` | See [Check the installation](#check-the-installation) |

---

## Re-running experiments

Each command below matches the job lists in `experiments/queues/`. Run them from the repository root; training requires a CUDA GPU. Runs read starting checkpoints from `results/era_diag/` and write outputs there.

```bash
# PPO from scratch, 40M alive-agent steps (PPO_1)
python experiments/era_diagnose.py 40e6 --trained-only --instinct --seed 1 --out t4_instinct_s1

# High-survival baseline A_4: ES on the full action head, 100-year horizon, 100 generations
python experiments/era_evolve.py --generations 100 --years 100 --sigma 0.02 --seed 4 \
    --start-from results/era_diag/t4_instinct_s4.pt --direct --evolve move_head,direct_head \
    --weight-decay 0 --out t4_instinct_s4_direct_y100

# Training-free landscape scan at one horizon
python experiments/cue_scan.py t4_instinct_s1_direct_y100 --years 100 --weights 0,0,1,2,3,5,10 --repeats 3

# 2-parameter ES on the cue channel, 100-year horizon, 40 generations (Table 5)
python experiments/era_evolve.py --generations 40 --years 100 --sigma 0.5 --lr 0.1 --direct --cue \
    --evolve "direct_head.weight[16][-1],direct_head.bias[16]" --weight-decay 0 --chunk 16 --seed 2 \
    --start-from results/era_diag/t4_instinct_s2_direct_y100.pt --out t4_instinct_s2_two_y100

# Matched PPO on the same 2 parameters (add --popart for PopArt; see colab_runs.json for other variants)
python experiments/era_diagnose.py 40e6 --trained-only --instinct --direct --cue --two-weights \
    --gamma 0.9999 --start-from t4_instinct_s1_direct_y100 --seed 1 --out t4_instinct_s1_ppo_two_g9999

# Mixed-scale ES: full 23,783D head at sigma=0.02, the two cue parameters at sigma=0.5
python experiments/era_evolve.py --generations 100 --years 100 --sigma 0.02 --lr 0.01 --seed 1 \
    --start-from results/era_diag/t4_instinct_s1_direct_y100.pt --direct --cue --evolve move_head,direct_head \
    --cue-evolve "direct_head.weight[16][-1],direct_head.bias[16]" --cue-sigma 0.5 --cue-lr 0.1 \
    --weight-decay 0 --chunk 32 --out t4_instinct_s1_m4b_y100

# Standardized post-training evaluations
python experiments/era_diagnose.py 0 --instinct --evaluate results/era_diag/t4_instinct_s2_two_y100.pt
python experiments/why_no_give.py t4_instinct_s2_two_y100 --repeats 5
python experiments/why_hungry.py --instinct t4_instinct_s2_two_y100
python experiments/post_eval_details.py t4_instinct_s2_two_y100 --steps 4000 --copies 20
python experiments/m3b_200y_binned.py t4_instinct_s1_direct_y100 --warmup-years 100 --years 100 --bin-years 25 --copies 32 --repeats 3 --chunk 1
python experiments/sigma_tol_check.py t4_instinct_s1_direct_y100 --sigmas 0,0.02,0.05,0.1,0.2,0.5 --years 100 --copies 16 --population 64 --chunk 16
python experiments/probe_give.py t4_instinct_s2 t4_instinct_s2_direct_y100 random_s2

# CPU-only diagnostics
python experiments/drift_baseline.py
python experiments/drift_joint_band.py
python experiments/measure_gens.py
```

Reference wall-clock runtimes on an NVIDIA L4 (from `experiments/queues/colab_runs.json`):

| Run | Time |
|---|---|
| 40M-step matched PPO | 16–27 minutes |
| 400M-step matched PPO | 1.4 hours |
| 100-generation mixed-scale ES | 5.5 hours |

---

## Trained policies

`results/era_diag/` holds the 87 trained policies reported in the paper (531.7 MB / 507.1 MiB total):

- the 5 from-scratch PPO baselines ($\text{PPO}_0$–$\text{PPO}_4$) and 5 high-survival baselines ($A_0$–$\text{A}_4$);
- the final policy of every ES, PPO, ablation, scale-control, and v1.2 rebuttal-control run (`_civ`, `_ent0`, `s1`/`s3` 25y 80g ES);
- the from-scratch direct-cue (40M) and scaled uncued (400M) PPO baselines.

The L4 learning-rate control shares its stem with the T4 run and is stored at `results/colab/v2_m4alr01_s1_l4/era_diag/`.

Because `.gitignore` excludes `*.pt`, the git repository itself contains only code, logs, and manuscript files; all 87 checkpoints are distributed via the separate checkpoint archive (`checkpoints.tar.gz`) on the repository's [GitHub Releases](https://github.com/j1156522527/what-selection-can-see/releases) page. After unpacking the archive into the repository root, verify all 87 policies with:

```bash
python -c "import json,hashlib; m=json.load(open('results/checkpoints_manifest.json')); bad=[x['path'] for x in m if hashlib.sha256(open(x['path'],'rb').read()).hexdigest()!=x['sha256']]; print(len(m)-len(bad), 'ok;', 'bad:', bad)"
```

---

## Known gaps and transparency notes

- **Second baseline fingerprint.** Appendix B also quotes a 100-step CPU check of the default 30-year world (`living=117, hash=ddc3fecf0c6d19eb98490bd2`), originally recorded as a zero-modification check when adding configurable `lifespan` to `eraworld.py`; the exact invocation snippet was not preserved as a standalone script, whereas the primary policy fingerprint (`31a2446a09b0103356f9dc0d`) is directly reproducible via `experiments/world_fingerprint.py`.
- **Seed of the joint null band.** The paper's 95% band `[−1.98, +1.93]` for $w + \Delta b$ came from an earlier 5,000-run simulation whose RNG seed was not saved. `experiments/drift_joint_band.py` (fixed seed 0) produces `[−1.958, +1.999]`; every value in Table 5 lies on the same side of both bands.
- **Hand-launched runs.** $A_0$ and the lineage-0 full-head run were launched manually on the local RTX 4080, so no queue file lists their CLI invocations; their full configurations are logged on line 1 of `t4_instinct_direct_y100.log` and `t4_instinct_cue_y100.log`.
- **Kaggle helper script.** Queue files `experiments/queues/kaggle_*.json` begin with `experiments/kaggle_inputs.py`, a 13-line utility that copies mounted `/kaggle/input/**/*.pt` checkpoints into `results/era_diag/` when running inside Kaggle notebooks (not needed on local machines).
- **Superseded runs retained in `results/`.** Kept for completeness and not reported in the main tables: `kaggle/ed2_ee0` (earlier permuted lineage-0 sham-cue run, $w=+1.45$; the paper uses `kaggle/a4_bcd_ee0`, $w=+1.00$), `kaggle/two_replicate` (second ES seed on lineage 1), `host_batches/host_batch8_f3_pilot_a1` (early matched-PPO pilot), `colab/m6_l4/snapshots` (intermediate snapshots), and four interrupted Colab attempts marked in `colab_runs.json`.
- **Private batch-runner tests.** Ten unit tests targeting the internal local GPU batch dispatcher are omitted from `tests/test_env.py` (135 public unit tests pass).

---

## Citation

```bibtex
@article{ji2026whatselectioncansee,
  title   = {What Selection Can See: Persistence, Credit Assignment, and Exploration Scale in the Evolution of Offspring Provisioning},
  author  = {Ji, Qingwen},
  year    = {2026},
  note    = {Manuscript submitted to Artificial Life (MIT Press)}
}
```

## License

Released under the [MIT License](LICENSE).
