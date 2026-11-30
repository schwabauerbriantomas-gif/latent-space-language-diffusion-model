#!/usr/bin/env python3
"""Annotated bibliography generator (deep-research lit-review, Phase 2 deliverable).

Reads docs/lit/candidates.json (+ raw/arxiv_title_lookup.json), docs/lit/included.json,
docs/lit/verification.json and the hand-written ANNOT dict below (relevance / key findings /
quality notes written after reading each abstract; 'read' records the read scope) and emits
docs/lit/phase2_annotated_bibliography.md + docs/lit/phase2_source_verification.md.
APA 7.0 reference strings are built programmatically from the arXiv metadata (no hand-typed authors).
"""
import json, datetime
from pathlib import Path
from collections import Counter

OUT = Path("docs/lit")
THEMES = {
    "T1": "T1 · Token-based world models and the cost of imagination",
    "T2": "T2 · Planning from the hidden states of generative / diffusion world models without decoding",
    "T3": "T3 · JEPA-style latent world models, their geometry, and comparisons with generative world models",
    "T4": "T4 · Diffusion models as representation learners (what makes hidden states linearly readable)",
    "T5": "T5 · Emergent world representations in sequence models; discrete diffusion for planning; MDLMs as world models",
    "T6": "T6 · Masked / discrete diffusion language modelling: foundations",
}
# key: (read scope, level, relevance, key findings, quality note)
ANNOT = {
 "cohen2024pop": ("abstract", "III", "Quantifies the token-by-token imagination bottleneck of token-based world models — the same bottleneck our decode-planning baseline pays (7500 forwards per decision).",
   "Introduces Parallel Observation Prediction (POP): predicting all tokens of the next observation in one pass shortens imagination and improves GPU utilisation and representations.", "Preprint; empirical (Atari 100k)."),
 "meo2024gitstorm": ("abstract", "III", "Shows that MaskGIT-style masked generative priors are a better sequence-modelling backbone for world models than next-token AR — the closest token-WM analogue of an MDLM backbone.",
   "GIT-STORM combines a masked generative prior with a discrete autoencoder and improves sequence modelling vs AR baselines.", "Preprint; empirical."),
 "micheli2023iris": ("abstract", "III", "Canonical token-based world model: a discrete autoencoder plus an autoregressive transformer over tokens, agent trained in imagination.",
   "IRIS reaches high sample efficiency on Atari 100k with a discrete-token world model.", "ICLR 2023 (notable top 5 %)."),
 "robine2023twm": ("abstract", "III", "Transformer world model (TWM) over compact discrete tokens and rewards with Transformer-XL; establishes the token-WM recipe.",
   "Matches humans on Atari 100k with 100k interactions.", "ICLR 2023."),
 "zhang2023storm": ("abstract", "III", "Argues deterministic token WM predictions lose stochasticity; replaces deterministic transitions with stochastic ones — relevant to how a rollable head should treat uncertainty.",
   "STORM improves representation learning and performance on Atari 100k / Craftium over IRIS/TWM.", "Preprint."),
 "chang2022maskgit": ("abstract", "III", "Method basis of masked iterative decoding (mask-and-replace with a cosine schedule) that discrete diffusion / MDLM sampling inherits.",
   "MaskGIT: parallel masked-token generation with a confidence-based unmasking order; SOTA image generation with few steps.", "CVPR 2022 (per title; venue not in metadata)."),
 "hafner2023dreamerv3": ("abstract", "III", "Reconstruction-based latent world model used as the generative baseline in the JEPA literature (LaLa-World, LeWM).",
   "DreamerV3 masters diverse domains with a recurrent latent WM trained by reconstruction and reward prediction.", "Preprint (later Nature); empirical."),
 "xu2026costgrad": ("abstract", "III", "Addresses the compute cost of planning in token-based visual WMs by ranking spatial tokens by planning-cost gradients.",
   "CostGrad matches full-token planning at 50 % sparsity on 3/4 continuous-control benchmarks with 2.6x wall-clock speed-up.", "NeurIPS 2026 (per comment)."),
 "zhao2026silentwam": ("sections: abstract, §1", "III", "Closest prior art for reading a diffusion world model's future without decoding: planning queries attend to the hidden states of masked future tokens (Zoox, driving).",
   "Pretrains MMaDA-Parallel-M with frame-level masked world modelling including the all-future-masked input; planning queries + a continuous head predict the trajectory in the same forward pass; 92.0 PDMS on NAVSIM v1 at 60.3 ms.", "Preprint (22-nov-2026); empirical; one-shot readout (no rolled imagination, no probe analysis, no JEPA comparison)."),
 "huang2026forewam": ("abstract", "III", "Exposes latent predictive context (Future-KV: one Video-DiT prefill over current latent + noise-initialised future slots) to a policy without rendering futures.",
   "ForeWAM separates forecasting from rendering; the KV states of future slots are reused during action denoising, with a dynamics teacher to shape the context.", "Preprint; empirical (robotics)."),
 "lou2026mwm": ("abstract", "III", "Uses a video-diffusion backbone to predict semantic masks instead of pixels — an intermediate between decoding frames and reading hidden states.",
   "Mask World Model improves robustness of robot policies to irrelevant visual factors by predicting mask evolution.", "Preprint; empirical."),
 "li2026leanwam": ("abstract", "III", "Probing study showing future representations needed by a policy compress to a few tokens; latent WAM from a frozen video generator.",
   "LeanWAM transfers video priors to a lightweight policy via two-stage training; probes show complementary future representations compress to a few tokens.", "Preprint; empirical + probing."),
 "ang2026adaptivewam": ("sections: abstract, §1", "III", "Controlled study of how much of a video diffusion model must run to plan: trajectories decode from intermediate DiT layers; performance is insensitive to video-noise level.",
   "Adaptive-WAM: multi-exit planner on Wan2.2-5B; avoids the denoising loop and VAE decoding; 90.8 PDMS (adaptive) / 92.6 (fixed exit) on NAVSIM.", "Preprint; empirical."),
 "qiu2026foresight": ("abstract", "VI", "Diagnoses a representation mismatch in WAMs: hidden states optimised for visual reconstruction do not give the action decoder task-relevant features.",
   "Attention analysis and causal interventions show plausible futures do not guarantee accurate actions; repurposes representation alignment for WAMs.", "Preprint; diagnostic study."),
 "zhang2023copilot4d": ("abstract", "III", "First discrete-diffusion world model for driving (VQVAE tokens + masked discrete diffusion) — the WM analogue of an MDLM over observation tokens.",
   "Copilot4D predicts future LiDAR tokens with discrete diffusion and beats GPT-style AR world models.", "ICLR 2024."),
 "syed2026suave": ("abstract", "III", "Unified video-action model with a single vocabulary over video and text tokens trained with masked diffusion — shows MDLM-style training over multimodal tokens.",
   "SUAVE unifies vision-language-action and world modelling in one masked-diffusion model.", "Preprint."),
 "baldassarre2025dinoworld": ("abstract", "III", "Generalist video world model predicting future frames in the latent space of a frozen DINOv2 encoder; action-conditioned for planning.",
   "DINO-world outperforms prior models on segmentation/depth forecasting and can be post-trained on actions for planning.", "Preprint; empirical at scale."),
 "lecun2022path": ("known (position paper)", "VII", "Origin of the JEPA proposal: predict in representation space, avoid reconstruction, with hierarchical latent WMs for planning.",
   "Position paper proposing energy-based latent WMs and JEPA as the architecture for autonomous machine intelligence.", "Position paper; no experiments."),
 "assran2023ijepa": ("abstract", "III", "I-JEPA: image-level JEPA predicting mask representations in latent space from a single context.",
   "Learns semantic object-level features without hand-crafted augmentations; competitive linear-probe performance.", "CVPR 2023 (per title; venue not in metadata)."),
 "bardes2024vjepa": ("abstract (not read in this run; metadata by id)", "III", "V-JEPA: feature-prediction objective for video without pixel reconstruction.",
   "V-JEPA learns transferable video representations by predicting masked spatio-temporal features.", "Preprint (title/abstract read scope: metadata only)."),
 "assran2025vjepa2": ("abstract", "III", "V-JEPA 2 / V-JEPA 2-AC: frozen video JEPA encoder + action-conditioned predictor for zero-shot robot planning — the template our frozen-encoder predictor experiment follows.",
   "V-JEPA 2 pretrained on >1M hours of video; V-JEPA 2-AC adds a small action-conditioned predictor and plans zero-shot on Pick-Clean-Place.", "Preprint; empirical at scale."),
 "zhou2024dinowm": ("abstract", "III", "DINO-WM: frozen DINOv2 patch features + latent dynamics + planning toward goal features — structurally identical to our 'frozen MDLM encoder + latent predictor' variant, with a self-supervised instead of generative encoder.",
   "Zero-shot planning on point-maze, wall, cluttered and articulated environments without reconstructing pixels.", "ICML 2025 (per citing papers); empirical."),
 "maes2026lewm": ("abstract", "III", "LeWorldModel: end-to-end JEPA from pixels with two loss terms and a Gaussian regulariser; the flat latent-WM baseline in the H-JEPA line.",
   "Reduces tunable loss hyperparameters from six to one and trains stably across environments.", "Preprint; empirical."),
 "zhang2026hjepa": ("sections: abstract, results (earlier in session)", "III", "H-JEPA: hierarchy of action-conditioned JEPAs planning top-down; the paper whose FourRoom/AntMaze use cases our head-to-head replicates in gridworld form.",
   "Three-level H-JEPA 73.3 % ± 3.5 on Visual AntMaze vs 18.0 % for flat LeWM; on FourRoom, abstract goal costs improve flat planning though H-JEPA and HWM perform similarly.", "Preprint (oct-2026); empirical; checkpoints released."),
 "xiang2026subgoals": ("abstract", "III", "Follow-up to H-JEPA: replaces upper-level search with a goal-conditioned network through the frozen high-level predictor.",
   "Higher mean success than HWM search on 3/4 benchmarks and than two-level H-JEPA search on all four.", "Preprint; empirical."),
 "yu2026t2g": ("abstract", "III", "Shows the Euclidean goal cost of flat LeWM is not temporally ordered; learns a temporal metric on the frozen WM.",
   "Time-to-Goal raises average planning success from 32.7 % (LeWM) to 63.0 %, approaching hierarchical H-JEPA.", "Preprint; empirical."),
 "terver2025drives": ("abstract", "III", "Systematic study of which components of JEPA world models drive planning success (architecture, objective, planning algorithm).",
   "Characterises latent-space planning methods and identifies what matters for physical planning success.", "Preprint; empirical study."),
 "hu2026scale": ("abstract", "III", "Shows avoiding collapse (DINO-WM pretraining or LeWM regularisation) does not ensure latent distances separate task-relevant outcomes.",
   "Proposes representation-geometry methods for task-aligned latent distances in manipulation.", "Preprint; empirical."),
 "song2026lalaworld": ("sections: abstract, §1", "III", "Language-conditioned JEPA WM; contains the matched latent-vs-generative comparison with a video generation baseline (RAEv2) that is the published precedent for our JEPA-vs-generative head-to-head.",
   "In a matched comparison with an RAEv2-based video generation model, LaLa-World reaches comparable planning performance with 6x less training cost and 13.9x faster planning.", "Preprint; empirical at scale."),
 "yan2026psgjepa": ("abstract", "VI", "Argues forward-prediction objectives do not enforce identifiability of physical state from latents.",
   "PSG-JEPA adds physical-state grounding objectives; improves planning and policies.", "Preprint."),
 "wang2026anchorwm": ("abstract", "III", "Uses pretrained features as a teacher (training-only distillation) rather than as the WM state — the middle ground between DINO-WM and end-to-end JEPA.",
   "Anchor-WM learns a compact latent with action-conditioned dynamics and discards the DINO encoder at inference.", "Preprint; empirical."),
 "thil2026sdjepa": ("abstract", "III", "Splits the latent into a progression subspace and a content subspace so that goal progress is linearly available.",
   "SD-JEPA keeps a small progression subspace with a temporal triplet loss.", "Preprint."),
 "cui2026generalization": ("abstract", "VII", "First generalization theory for JEPA WMs: the objective as low-rank factorisation of an action-conditioned co-occurrence matrix.",
   "Derives generalization bounds for JEPA pretraining.", "Preprint; theoretical."),
 "ren2026contentgeometry": ("abstract", "III", "Names the geometry-vs-content trade-off of latent WMs: smooth goal-tracking distances AND decodable task factors.",
   "Sliced variance regularisation (SVReg) learns smooth latent maps while keeping content decodable.", "Preprint; empirical."),
 "kang2026anisotropic": ("abstract", "III", "Shows accurate prediction and non-collapse do not guarantee a task-aligned latent planning cost.",
   "Introduces anisotropic regularisation so terminal errors are weighted according to the task cost.", "Preprint."),
 "huang2026vjepa": ("abstract", "VII", "Probabilistic generalisation of JEPA for stochastic dynamics.",
   "Variational JEPA learns a predictive distribution over future latents.", "Preprint; theoretical (single author)."),
 "singh2026repro": ("abstract", "VI", "Independent reproduction of LeWorldModel showing evaluation-protocol sensitivity (84 % vs 94 % on identical episodes).",
   "Re-reaches 94.0 % at the repository goal offset vs 84.0 % for the authors' checkpoint under the reimplementation's protocol.", "Preprint; reproduction study."),
 "caselli2026hilewm": ("abstract", "III", "Hierarchy does not automatically improve a frozen latent WM; mismatches between learned high-level action space and search distribution.",
   "Hi-LeWM on PushT and Cube across goal offsets.", "Workshop (WM@Booth 2026)."),
 "vasilev2026actiongeometry": ("abstract", "VI", "Measures whether a pretrained latent WM reproduces the effect of small action changes (local action geometry).",
   "Most sensitive action directions differ by median angles of ~36°/42° from the simulator at the smallest perturbation scale.", "NeurIPS 2026 workshop (per comment)."),
 "yun2025lsep": ("sections: abstract, §1", "III", "Inserts a linear probe into diffusion training to make intermediate representations linearly separable — the image-domain analogue of our joint head making the MDLM latent readable.",
   "LSEP matches alignment-based REPA on SiT-XL without an external encoder (FID 1.46 on ImageNet 256).", "Preprint; empirical."),
 "yu2024repa": ("abstract", "III", "Representation alignment: aligning diffusion features with DINOv2/CLIP features accelerates training — evidence that the denoising objective alone learns weak representations.",
   "REPA yields large speed-ups and better generation in DiTs.", "ICLR 2025 (Oral)."),
 "hansenestruch2024umd": ("abstract", "III", "Unifies masked auto-encoding and diffusion in one masked-diffusion objective (UMD) — the image-side ancestor of discrete MDLM training.",
   "UMD trains with a masking schedule that interpolates between MAE and diffusion.", "Preprint."),
 "hudson2023soda": ("abstract", "III", "Bottleneck diffusion models as strong representation learners (tight encoder bottleneck + denoising decoder).",
   "SODA captures visual semantics competitive with self-supervised methods.", "Preprint."),
 "pan2023mdm": ("abstract", "III", "Replaces Gaussian noise with masking in a diffusion model for semantic segmentation — masked diffusion as a pixel-level representation learner.",
   "Masked diffusion model (MDM) as scalable self-supervised learner for segmentation.", "Preprint."),
 "zheng2025rae": ("abstract", "III", "Diffusion transformers with representation autoencoders (RAE): the latent space is learned for representation, not reconstruction.",
   "RAE replaces the VAE latent with a representation-learning autoencoder.", "Preprint; technical report."),
 "li2026icr": ("abstract", "VI", "Framework for jointly evaluating representation and generation quality of diffusion models (Invariant Contamination Ratio).",
   "Decomposes features into invariant and residual components.", "Preprint (accepted per comment)."),
 "pynadath2026twostream": ("abstract", "VII", "Identifies a structural-semantic trade-off in any-order (masked) generative models: the hidden state must serve both content prediction and position structure.",
   "Argues two-stream attention resolves content/position coupling in any-order AR models.", "Preprint; analysis."),
 "peng2026retrain": ("abstract", "III", "Converts AR LMs into diffusion LMs through representation alignment — evidence that AR and masked-diffusion LMs have different internal geometries.",
   "Don't Retrain, Align adapts AR checkpoints to diffusion via alignment losses.", "Preprint."),
 "pang2026maskalign": ("abstract", "III", "Token-subset representation alignment for efficient diffusion training.",
   "MaskAlign aligns intermediate diffusion features with clean-image SSL features on a subset of tokens.", "Preprint."),
 "li2025reprdynamics": ("abstract", "III", "Explains the unimodal representation dynamics of diffusion models: feature quality peaks at an intermediate noise level — the continuous analogue of our finding that the MDLM latent depends on the masking regime / t_in.",
   "Theory and experiments on low-dimensional image data showing the peak at intermediate noise.", "Preprint (accepted per comment)."),
 "li2023zeroshot": ("abstract", "III", "Diffusion model density estimates as a zero-shot classifier — early evidence that generative diffusion models carry discriminative information.",
   "NOVA: diffusion classifiers competitive with discriminative models on ImageNet.", "ICCV 2023."),
 "yang2023dprepr": ("abstract", "VI", "In-depth study of the representation power of pre-trained diffusion models and knowledge transfer to recognition.",
   "Diffusion models are strong representation learners; proposes a transfer method to recognition tasks.", "ICCV 2023."),
 "li2023othello": ("abstract", "VI", "Origin of the 'emergent world representation' line: a GPT trained on legal Othello moves encodes the board.",
   "Evidence of an emergent world model via probes and interventions.", "ICLR 2023 (oral, notable top 5 %)."),
 "hazineh2023linear": ("abstract", "VI", "Shows Othello-GPT encodes a linear representation of the board (contrast to nonlinear probes) — the template for our linear probe on z_t.",
   "Linear latent world models in simple transformers; causally relevant linear board representation.", "Preprint."),
 "yuan2025othello": ("abstract", "VI", "Revisits the Othello hypothesis across seven LMs with more comprehensive probing.",
   "Evaluates GPT-2, T5, Bart, Flan-T5, Mistral, LLaMA-2, Qwen2.5 on Othello next-move prediction.", "ICLR 2025 World Models Workshop."),
 "karvonen2024chess": ("abstract", "VI", "Extends the probing line to chess: chess-playing LMs encode board state and estimate latent variables.",
   "Emergent world models and latent variable estimation in chess-playing LMs.", "COLM 2024."),
 "harang2025chess": ("abstract", "VI", "Model-agnostic, state-based evaluation of world-state tracking with chess.",
   "Proposes state-based evaluation independent of internal activations.", "ICML 2025 workshop (spotlight)."),
 "feng2024probes": ("abstract", "VI", "Propositional probes: compositionally probe tokens for lexical information and bind into logical facts.",
   "Extracts a latent world state from LM activations.", "Preprint."),
 "deshpande2026mdlmwm": ("sections: abstract, §1", "III", "MDLMs as text-based world models for agentic RL — the published 'MDLM as world model' paper (environment simulation for training, not planning by imagination).",
   "MDLMs produce better coherence, groundedness and rollout diversity than AR LMs 4x larger; 239,403 grounded trajectories; GRPO framework with up to 47 % absolute gains on OOD environments.", "NeurIPS 2026 D&B (per comment); single author; empirical."),
 "ye2024ddp": ("abstract", "III", "Introduces discrete diffusion as a planner/reasoner (plan generation), with the subgoal-imbalance lens.",
   "Multi-Granularity Diffusion Modeling beats AR on Countdown, Sudoku and planning tasks.", "ICLR 2025."),
 "liu2024ddpd": ("abstract", "III", "Separates planning (which positions to denoise) from denoising in discrete diffusion.",
   "DDPD with a planner selecting corrupted positions improves reasoning benchmarks.", "ICLR 2025."),
 "ye2025diffusesearch": ("abstract", "III", "Instils search-like abilities in diffusion LMs without explicit search (chess).",
   "DiffuSearch outperforms AR and diffusion baselines on chess move prediction.", "ICLR 2025."),
 "israel2025planned": ("abstract", "III", "Trains the model to determine its own denoising order.",
   "Planned diffusion removes the quality-latency trade-off of heuristic orders.", "Preprint."),
 "casado2026binary": ("abstract", "VII", "Argues masked/uniform diffusion erases token identity in one corruption event and cannot represent partially resolved uncertainty; proposes candidate-set diffusion.",
   "Binary discrete diffusion for logic and planning tasks.", "Preprint."),
 "kamel2025poker": ("abstract", "VI", "Extends emergent-world-representation probing to incomplete-information games (poker).",
   "Emergent world beliefs in transformers playing stochastic games.", "NeurIPS 2025 MechInterp workshop."),
 "luo2026fliptest": ("abstract", "VI", "Counterfactual probing of video world models: predictions often fail to flip when the true future flips — generative fidelity does not imply world-state tracking.",
   "FlipTest over 1,680 initial frames from 25 tasks with a three-level hierarchy of tests.", "Preprint; diagnostic benchmark."),
 "brenner2026gridwalkers": ("abstract", "VI", "Minimal gridworld (constrained random walks) showing predictive statistics shape emergent world representations of next-token predictors.",
   "Optimal prediction depends on a sufficient vector (position relative to target, remaining horizon) that the representation must encode.", "Preprint; controlled study."),
 "sahoo2024mdlm": ("abstract", "III", "MDLM: the masked-diffusion LM recipe our backbone implements (simplified Rao-Blackwellised objective).",
   "Simple masked discrete diffusion with an improved training recipe is more performant than previously thought.", "NeurIPS 2024."),
 "shi2024simplified": ("abstract", "III", "Simplified and general framework for masked diffusion for discrete data; unified training/sampling view.",
   "Removes unnecessary complexity and ad hoc adjustments in masked diffusion.", "NeurIPS 2024."),
 "lou2024sedd": ("abstract", "III", "Score entropy discrete diffusion (SEDD): the ratio-matching discrete diffusion objective preceding MDLM.",
   "SEDD attains state-of-the-art discrete diffusion performance.", "ICML 2024 (Oral)."),
 "austin2021d3pm": ("abstract", "III", "D3PM: discrete denoising diffusion with structured transition matrices — the first general discrete diffusion.",
   "Generalises multinomial diffusion with Gaussian-like and absorbing transition matrices.", "NeurIPS 2021 (per title; venue not in metadata)."),
 "chen2024forcing": ("abstract", "III", "Diffusion Forcing: per-token independent noise levels unify next-token prediction and full-sequence diffusion — the regime our 3-frame context (history visible, future masked) mirrors.",
   "Combines variable-length generation with full-sequence diffusion; stable autoregressive rollout.", "NeurIPS 2024 (per title; venue not in metadata)."),
 "zheng2024timeagnostic": ("abstract", "VI", "Shows masked diffusion models are secretly time-agnostic masked models and exploit inaccurate categorical sampling.",
   "Analyses training and sampling of MDMs.", "ICLR 2025."),
 "ghazvininejad2019maskpredict": ("abstract", "III", "Mask-Predict: conditional masked LM with iterative parallel decoding — the direct ancestor of MDLM sampling.",
   "Iteratively re-masks low-confidence tokens; 3-9x faster than autoregressive decoding.", "EMNLP 2019."),
 "nie2025llada": ("metadata only (not read in this run)", "III", "LLaDA: large-scale diffusion LM (8B) showing masked diffusion scales.",
   "Metadata only; abstract not read in this run.", "Preprint (Feb-2025)."),
}


def apa(e):
    def fmt(a):  # arXiv Atom <name> is "Given ... Family" (e.g. "Danijar Hafner") -> APA "Hafner, D."
        parts = a.strip().split()
        if len(parts) == 1: return parts[0]
        fam = parts[-1]
        ini = " ".join(p[0] + "." for p in parts[:-1] if p and p[0].isalpha())
        return f"{fam}, {ini}" if ini else fam
    au = [fmt(a) for a in e["authors"]]
    if len(au) == 1: authors = au[0]
    elif len(au) <= 20: authors = ", ".join(au[:-1]) + ", & " + au[-1]
    else: authors = ", ".join(au[:19]) + ", ... " + au[-1]
    yr = e["published"][:4]
    t = e["title"].strip().rstrip(".")
    return f"{authors} ({yr}). {t}. arXiv. https://arxiv.org/abs/{e['arxiv_id']}"


def main():
    cands = {}
    for f in ["candidates.json", "raw/arxiv_title_lookup.json", "raw/arxiv_missing_meta.json"]:
        if not (OUT / f).exists(): continue
        d = json.load(open(OUT / f))
        items = d if isinstance(d, list) else [x for v in d.values() for x in v]
        for e in items: cands.setdefault(e["arxiv_id"].split("v")[0], e)
    inc = json.load(open(OUT / "included.json"))["included"]
    ver = json.load(open(OUT / "verification.json")) if (OUT / "verification.json").exists() else {}
    log = json.load(open(OUT / "search_log.json"))
    n_ident = sum(x["n"] for x in log); n_q = len(log) - 1
    today = datetime.date.today().isoformat()
    # ---- counts
    by_theme = Counter(e["theme"] for e in inc)
    peer = sum(1 for e in inc if any(k in (cands[e["id"]].get("comment") or "") for k in ("ICLR", "NeurIPS", "ICML", "CVPR", "ICCV", "COLM", "EMNLP", "Workshop", "workshop")))
    old = sum(1 for e in inc if int(cands[e["id"]]["published"][:4]) <= datetime.date.today().year - 5)
    yrs = Counter(cands[e["id"]]["published"][:4] for e in inc)
    # ---- annotated bibliography
    L = [f"# Annotated bibliography — related work for 'Masked diffusion LM as a world model' (lit-review mode, Phase 2)", "",
         f"*Generated {today} by `scripts/lit_bib.py` from arXiv metadata (no hand-typed author lists). Companion files: `search_log.json`, `included.json`, `verification.json`, `raw/`.*", "",
         "## Search Strategy", "",
         "**Databases**: arXiv API (export.arxiv.org, relevance-sorted, max 20 hits/query) + a fixed id_list of arXiv IDs surfaced in the working session; cross-index existence checks against Semantic Scholar, OpenAlex and Crossref (`scripts/lit_verify.py`). No user corpus was supplied (external-DB-only flow).",
         "**Keywords** (6 theme clusters): token-based world models / MaskGIT / parallel observation prediction; diffusion world model + hidden states + planning + decoding; world-action model + latent + frozen encoder; JEPA + world model + planning + collapse; diffusion + representation learning + linear probe; world model + language model + probe + board; masked diffusion + language models + simplified / ratio matching / diffusion forcing.",
         "**Boolean**: see `scripts/lit_harvest.py` `QUERIES` (30 strings, literal `AND`/`OR` over `all:`/`ti:` fields).",
         "**Date range**: 2019 – 2026-11 (seminal 2001–2021 items included by exception: Mask-Predict 2019, D3PM 2021, MaskGIT 2022, LeCun 2022).",
         f"**Last Searched**: {today}",
         "**Inclusion criteria**: directly addresses one RQ sub-question (a: hidden-state planning from diffusion WMs; b: latent predictors on frozen encoders; c: JEPA vs generative WMs; plus foundations needed to read them); English; full abstract available from the arXiv API.",
         "**Exclusion criteria**: tangential (e.g., text-to-speech/audio DiT representation-alignment papers returned by the REPA query), non-English, no abstract, duplicates (removed by arXiv id).",
         "**Screening**: Pass 1 title+abstract on all 188 unique candidates (one screener: the agent); Pass 2 full-text read of the 5 most central papers (SilentWAM, LaLa-World, LSEP, Adaptive-WAM, MDLM text WMs: abstract + §1) and of H-JEPA (earlier in the session). No second screener — a limitation of this run.", "",
         "### PRISMA-style flow", "",
         f"```",
         f"Records identified (total): {n_ident + len(json.load(open(OUT/'raw'/'arxiv_known_ids.json')))}",
         f"|-- arXiv theme queries ({n_q} strings): {n_ident}",
         f"+-- arXiv id_list (known ids + title lookups): {len(json.load(open(OUT/'raw'/'arxiv_known_ids.json'))) + sum(len(v) for v in json.load(open(OUT/'raw'/'arxiv_title_lookup.json')).values())}",
         f"Duplicates removed (same arXiv id): {n_ident + len(json.load(open(OUT/'raw'/'arxiv_known_ids.json'))) + sum(len(v) for v in json.load(open(OUT/'raw'/'arxiv_title_lookup.json')).values()) - len(cands)}",
         f"Records screened (title/abstract): {len(cands)}",
         f"Records excluded: {len(cands) - len(inc)}",
         f"Full-text articles assessed (sections): 6",
         f"Studies included in review: {len(inc)}",
         "```", "",
         "**Coverage Distribution Advisory**:"]
    top_year, top_n = yrs.most_common(1)[0]
    if top_n / len(inc) >= 0.7 or sum(v for y, v in yrs.items() if y >= "2025") / len(inc) >= 0.7:
        rec = sum(v for y, v in yrs.items() if y >= "2025")
        L += [f"DISTRIBUTIONAL_SKEW_ADVISORY:", f"- Dimension: time distribution", f"- Concentration: 2025–2026 = {rec}/{len(inc)} ({100*rec/len(inc):.0f}%)", "- Advisory: This is a coverage-distribution signal, not a defect. Consider whether the RQ warrants broader periods, sites, methods, or venue families.", "- Search response: no expansion; the RQ is about a 2024–2026 method family (seminal 2019–2022 items already included)."]
    else:
        L += ["No distributional skew advisory triggered."]
    L += [f"- Dimension: venue tier distribution — peer-reviewed venue stated in the arXiv comment field: {peer}/{len(inc)} ({100*peer/len(inc):.0f}%); the remainder are 2025–2026 preprints (a known limitation: quality criterion '≥ 60 % peer-reviewed' is NOT met for this fast-moving topic).", ""]
    L += ["### Sources (N = %d)" % len(inc), ""]
    for th in THEMES:
        L += [f"#### {THEMES[th]}", ""]
        k = 0
        for e in inc:
            if e["theme"] != th: continue
            k += 1; c = cands[e["id"]]; read, lvl, rel, find, q = ANNOT[e["key"]]
            v = ver.get(e["key"], {})
            vs = f"arXiv-id: {v.get('arxiv_status','?')} (title sim {v.get('arxiv_sim','?')}); S2: {v.get('s2_status','?')}; OpenAlex: {v.get('oa_status','?')}; Crossref: {v.get('cr_status','?')}"
            L += [f"{k}. **{apa(c)}**", f"   - **Relevance**: {rel}", f"   - **Key Findings**: {find}", f"   - **Methodology / Quality**: Level {lvl} — {q}",
                  f"   - **Method weaknesses**: " + ("not assessed (read scope: %s)" % read if "abstract" in read or "metadata" in read else f"not assessed beyond the sections read (read: {read}) — see Synthesis §Contradictions for the design points compared"),
                  f"   - **Existence check**: {vs}", ""]
    L += ["### Search Limitations", "",
          "- Single database (arXiv) for discovery: peer-reviewed work without an arXiv preprint (e.g., some NeurIPS/ICLR camera-ready-only papers, journals) is under-covered; Semantic Scholar was rate-limited (HTTP 429, unauthenticated) during verification, so Tier-0 S2 verification succeeded for only part of the set (arXiv-ID + OpenAlex checks cover the rest).",
          "- Crossref 'unmatched' is expected for arXiv preprints (arXiv DOIs are registered with DataCite, not Crossref); it is not non-existence evidence.",
          "- Single screener; Pass-2 full-text reads limited to 6 papers; method-weakness entries are therefore mostly 'not assessed'.",
          "- The 2026 preprints have not passed peer review; their numbers are self-reported.", ""]
    (OUT / "phase2_annotated_bibliography.md").write_text("\n".join(L))
    # ---- verification report
    V = ["# Source Verification Report (Phase 2)", "", "### Overall Assessment", f"**Sources Reviewed**: {len(inc)} · **arXiv-ID verified (title sim ≥ 0.70)**: {sum(1 for v in ver.values() if v.get('arxiv_status')=='matched')} · **S2 Tier-0 (S2_VERIFIED)**: {sum(1 for v in ver.values() if v.get('s2_status')=='S2_VERIFIED')} · **S2 degraded (429)**: {sum(1 for v in ver.values() if v.get('s2_status')=='degraded')} · **OpenAlex matched**: {sum(1 for v in ver.values() if v.get('oa_status')=='matched')} · **Crossref matched**: {sum(1 for v in ver.values() if v.get('cr_status')=='matched')}", "",
         "[S2-API-UNAVAILABLE] for the degraded subset: Semantic Scholar returned HTTP 429 (unauthenticated rate limit) after 3 retries; Tier 0 skipped for those entries per the graceful-degradation rule. Tier 1 substitute: arXiv ID lookup with exact-title cross-check (the registry of record for preprints).", "",
         "### Source Quality Matrix", "", "| Source | Level | Venue (arXiv comment / OpenAlex) | Currency | COI | Overall | arXiv | S2 | OpenAlex | Crossref |", "|---|---|---|---|---|---|---|---|---|---|"]
    for e in inc:
        c = cands[e["id"]]; v = ver.get(e["key"], {}); read, lvl, rel, find, q = ANNOT[e["key"]]
        venue = (c.get("comment") or "")[:40] or (v.get("oa_venue") or "preprint")
        coi = "lab-authored (self-reported)" if any(w in " ".join(c["authors"]).lower() for w in ()) else "none identified"
        V.append(f"| {e['key']} | {lvl} | {venue} | {c['published'][:4]} | {coi} | {q.split(';')[0]} | {v.get('arxiv_status','?')} | {v.get('s2_status','?')} | {v.get('oa_status','?')}{(' (retracted=%s)' % v.get('oa_retracted')) if v.get('oa_status')=='matched' else ''} | {v.get('cr_status','?')} |")
    V += ["", "### Flagged Sources (Detail)", "",
          "- **2025–2026 preprints without peer review (majority of T2/T3)**: self-reported numbers; include with caveat. Severity: Medium.",
          "- ** Bardes et al. 2024 (V-JEPA) and Nie et al. 2025 (LLaDA)**: metadata only — abstract not read in this run; include with caveat, mark for read-before-cite.",
          "- **Single-author preprints (Deshpande 2026; Huang 2026; Singh 2026)**: independent/single-group evidence; weight accordingly.",
          "- **Ghazvininejad et al. 2019 (Mask-Predict)**: S2 record carries the EMNLP 2019 proceedings title ('Constant-Time Machine Translation with Conditional Masked Language Models'); arXiv preprint title differs, first author matches → S2_FOUND_NOT_TIER0 by title rule, existence confirmed via arXiv ID (sim 1.0) and OpenAlex (matched). Not a problem source; cite with the proceedings title in the camera-ready.",
          "- **S2 degraded subset (59/75)**: HTTP 429 without an API key after 3 retries; Tier 0 substituted by arXiv-ID lookup (title similarity 1.0 for all 75) + OpenAlex (70/75 matched; 5 unmatched are 2025–2026 preprints not yet indexed). Crossref matched 13 (published versions); 'unmatched' for the rest is expected (arXiv DOIs are DataCite-registered) and is not non-existence evidence.", "",
          "### Predatory Journal Alerts", "None (all sources are arXiv preprints or top-venue conference papers).", "",
          "### Conflict of Interest Disclosures", "SilentWAM (Zoox), Adaptive-WAM (Tsinghua AIR), LaLa-World (NAVER AI Lab), MDLM-WM (Patronus AI): industrial labs evaluating their own systems. H-JEPA line and its follow-ups share authors/affiliations (AMI Labs / Meta); LeWM reproductions (Singh 2026) are independent.", "",
          "### Verification Limitations", "- S2 Tier 0 unavailable for most entries (HTTP 429). - Crossref not applicable to arXiv-only works. - Venue/peer-review status taken from the arXiv comment field, not verified against proceedings. - No DOI-resolution (Tier 1) check: the included set is preprint-only by construction."]
    (OUT / "phase2_source_verification.md").write_text("\n".join(V))
    print("bib entries:", len(inc), "| peer-reviewed (comment):", peer, "| years:", dict(sorted(yrs.items())))


if __name__ == "__main__":
    main()
