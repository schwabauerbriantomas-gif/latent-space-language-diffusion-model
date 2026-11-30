# Annotated bibliography — related work for 'Masked diffusion LM as a world model' (lit-review mode, Phase 2)

*Generated 2026-11-30 by `scripts/lit_bib.py` from arXiv metadata (no hand-typed author lists). Companion files: `search_log.json`, `included.json`, `verification.json`, `raw/`.*

## Search Strategy

**Databases**: arXiv API (export.arxiv.org, relevance-sorted, max 20 hits/query) + a fixed id_list of arXiv IDs surfaced in the working session; cross-index existence checks against Semantic Scholar, OpenAlex and Crossref (`scripts/lit_verify.py`). No user corpus was supplied (external-DB-only flow).
**Keywords** (6 theme clusters): token-based world models / MaskGIT / parallel observation prediction; diffusion world model + hidden states + planning + decoding; world-action model + latent + frozen encoder; JEPA + world model + planning + collapse; diffusion + representation learning + linear probe; world model + language model + probe + board; masked diffusion + language models + simplified / ratio matching / diffusion forcing.
**Boolean**: see `scripts/lit_harvest.py` `QUERIES` (30 strings, literal `AND`/`OR` over `all:`/`ti:` fields).
**Date range**: 2019 – 2026-11 (seminal 2001–2021 items included by exception: Mask-Predict 2019, D3PM 2021, MaskGIT 2022, LeCun 2022).
**Last Searched**: 2026-11-30
**Inclusion criteria**: directly addresses one RQ sub-question (a: hidden-state planning from diffusion WMs; b: latent predictors on frozen encoders; c: JEPA vs generative WMs; plus foundations needed to read them); English; full abstract available from the arXiv API.
**Exclusion criteria**: tangential (e.g., text-to-speech/audio DiT representation-alignment papers returned by the REPA query), non-English, no abstract, duplicates (removed by arXiv id).
**Screening**: Pass 1 title+abstract on all 188 unique candidates (one screener: the agent); Pass 2 full-text read of the 5 most central papers (SilentWAM, LaLa-World, LSEP, Adaptive-WAM, MDLM text WMs: abstract + §1) and of H-JEPA (earlier in the session). No second screener — a limitation of this run.

### PRISMA-style flow

```
Records identified (total): 236
|-- arXiv theme queries (30 strings): 212
+-- arXiv id_list (known ids + title lookups): 55
Duplicates removed (same arXiv id): 47
Records screened (title/abstract): 220
Records excluded: 145
Full-text articles assessed (sections): 6
Studies included in review: 75
```

**Coverage Distribution Advisory**:
No distributional skew advisory triggered.
- Dimension: venue tier distribution — peer-reviewed venue stated in the arXiv comment field: 23/75 (31%); the remainder are 2025–2026 preprints (a known limitation: quality criterion '≥ 60 % peer-reviewed' is NOT met for this fast-moving topic).

### Sources (N = 75)

#### T1 · Token-based world models and the cost of imagination

1. **Cohen, L., Wang, K., Kang, B., & Mannor, S. (2024). Improving Token-Based World Models with Parallel Observation Prediction. arXiv. https://arxiv.org/abs/2402.05643v5**
   - **Relevance**: Quantifies the token-by-token imagination bottleneck of token-based world models — the same bottleneck our decode-planning baseline pays (7500 forwards per decision).
   - **Key Findings**: Introduces Parallel Observation Prediction (POP): predicting all tokens of the next observation in one pass shortens imagination and improves GPU utilisation and representations.
   - **Methodology / Quality**: Level III — Preprint; empirical (Atari 100k).
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

2. **Meo, C., Lica, M., Ikram, Z., Nakano, A., Shah, V., Didolkar, A. R., Liu, D., Goyal, A., & Dauwels, J. (2024). Masked Generative Priors Improve World Models Sequence Modelling Capabilities. arXiv. https://arxiv.org/abs/2410.07836**
   - **Relevance**: Shows that MaskGIT-style masked generative priors are a better sequence-modelling backbone for world models than next-token AR — the closest token-WM analogue of an MDLM backbone.
   - **Key Findings**: GIT-STORM combines a masked generative prior with a discrete autoencoder and improves sequence modelling vs AR baselines.
   - **Methodology / Quality**: Level III — Preprint; empirical.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

3. **Micheli, V., Alonso, E., & Fleuret, F. (2022). Transformers are Sample-Efficient World Models. arXiv. https://arxiv.org/abs/2209.00588v2**
   - **Relevance**: Canonical token-based world model: a discrete autoencoder plus an autoregressive transformer over tokens, agent trained in imagination.
   - **Key Findings**: IRIS reaches high sample efficiency on Atari 100k with a discrete-token world model.
   - **Methodology / Quality**: Level III — ICLR 2023 (notable top 5 %).
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

4. **Robine, J., Höftmann, M., Uelwer, T., & Harmeling, S. (2023). Transformer-based World Models Are Happy With 100k Interactions. arXiv. https://arxiv.org/abs/2303.07109v1**
   - **Relevance**: Transformer world model (TWM) over compact discrete tokens and rewards with Transformer-XL; establishes the token-WM recipe.
   - **Key Findings**: Matches humans on Atari 100k with 100k interactions.
   - **Methodology / Quality**: Level III — ICLR 2023.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

5. **Zhang, W., Wang, G., Sun, J., Yuan, Y., & Huang, G. (2023). STORM: Efficient Stochastic Transformer based World Models for Reinforcement Learning. arXiv. https://arxiv.org/abs/2310.09615v1**
   - **Relevance**: Argues deterministic token WM predictions lose stochasticity; replaces deterministic transitions with stochastic ones — relevant to how a rollable head should treat uncertainty.
   - **Key Findings**: STORM improves representation learning and performance on Atari 100k / Craftium over IRIS/TWM.
   - **Methodology / Quality**: Level III — Preprint.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: matched

6. **Chang, H., Zhang, H., Jiang, L., Liu, C., & Freeman, W. T. (2022). MaskGIT: Masked Generative Image Transformer. arXiv. https://arxiv.org/abs/2202.04200v1**
   - **Relevance**: Method basis of masked iterative decoding (mask-and-replace with a cosine schedule) that discrete diffusion / MDLM sampling inherits.
   - **Key Findings**: MaskGIT: parallel masked-token generation with a confidence-based unmasking order; SOTA image generation with few steps.
   - **Methodology / Quality**: Level III — CVPR 2022 (per title; venue not in metadata).
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: matched

7. **Hafner, D., Pasukonis, J., Ba, J., & Lillicrap, T. (2023). Mastering Diverse Domains through World Models. arXiv. https://arxiv.org/abs/2301.04104v2**
   - **Relevance**: Reconstruction-based latent world model used as the generative baseline in the JEPA literature (LaLa-World, LeWM).
   - **Key Findings**: DreamerV3 masters diverse domains with a recurrent latent WM trained by reconstruction and reward prediction.
   - **Methodology / Quality**: Level III — Preprint (later Nature); empirical.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: S2_VERIFIED; OpenAlex: unmatched; Crossref: unmatched

8. **Xu, Y., & Grefenstette, E. (2026). Sparse Planning in Visual World Models via Cost Gradients. arXiv. https://arxiv.org/abs/2610.10274**
   - **Relevance**: Addresses the compute cost of planning in token-based visual WMs by ranking spatial tokens by planning-cost gradients.
   - **Key Findings**: CostGrad matches full-token planning at 50 % sparsity on 3/4 continuous-control benchmarks with 2.6x wall-clock speed-up.
   - **Methodology / Quality**: Level III — NeurIPS 2026 (per comment).
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

#### T2 · Planning from the hidden states of generative / diffusion world models without decoding

1. **Zhao, Z., Sun, C., Wang, Z., Ma, S., Zhang, E. T., & Lu, C. (2026). SilentWAM: Planning in the Masked State of a Diffusion World Model. arXiv. https://arxiv.org/abs/2611.29125v1**
   - **Relevance**: Closest prior art for reading a diffusion world model's future without decoding: planning queries attend to the hidden states of masked future tokens (Zoox, driving).
   - **Key Findings**: Pretrains MMaDA-Parallel-M with frame-level masked world modelling including the all-future-masked input; planning queries + a continuous head predict the trajectory in the same forward pass; 92.0 PDMS on NAVSIM v1 at 60.3 ms.
   - **Methodology / Quality**: Level III — Preprint (22-nov-2026); empirical; one-shot readout (no rolled imagination, no probe analysis, no JEPA comparison).
   - **Method weaknesses**: not assessed (read scope: sections: abstract, §1)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

2. **Huang, J., Wu, Z., Xu, S., Zhang, Z., Wang, Z., You, S., Xu, C., & Huang, T. (2026). Foresight Without Seeing: Latent Futures for World Action Models. arXiv. https://arxiv.org/abs/2608.11605v2**
   - **Relevance**: Exposes latent predictive context (Future-KV: one Video-DiT prefill over current latent + noise-initialised future slots) to a policy without rendering futures.
   - **Key Findings**: ForeWAM separates forecasting from rendering; the KV states of future slots are reused during action denoising, with a dynamics teacher to shape the context.
   - **Methodology / Quality**: Level III — Preprint; empirical (robotics).
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

3. **Lou, Y., Chi, X., Zhang, X., Qian, Z., Li, C., Zhang, R., Lyu, Y., Song, G., Fu, C., Xu, H., Wang, P., & Zhang, S. (2026). Mask World Model: Predicting What Matters for Robust Robot Policy Learning. arXiv. https://arxiv.org/abs/2604.19683v2**
   - **Relevance**: Uses a video-diffusion backbone to predict semantic masks instead of pixels — an intermediate between decoding frames and reading hidden states.
   - **Key Findings**: Mask World Model improves robustness of robot policies to irrelevant visual factors by predicting mask evolution.
   - **Methodology / Quality**: Level III — Preprint; empirical.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: S2_VERIFIED; OpenAlex: matched; Crossref: unmatched

4. **Li, S., Fu, H., Chai, J., & Dai, Y. (2026). LeanWAM: Learning Latent World Action Models from Frozen Video Models. arXiv. https://arxiv.org/abs/2611.31740**
   - **Relevance**: Probing study showing future representations needed by a policy compress to a few tokens; latent WAM from a frozen video generator.
   - **Key Findings**: LeanWAM transfers video priors to a lightweight policy via two-stage training; probes show complementary future representations compress to a few tokens.
   - **Methodology / Quality**: Level III — Preprint; empirical + probing.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

5. **Ang, S., Yang, Y., & Wang, Y. (2026). Adaptive-WAM: Quality-Guided Early-Exit Planning from Intermediate Video-Diffusion Features. arXiv. https://arxiv.org/abs/2608.06008**
   - **Relevance**: Controlled study of how much of a video diffusion model must run to plan: trajectories decode from intermediate DiT layers; performance is insensitive to video-noise level.
   - **Key Findings**: Adaptive-WAM: multi-exit planner on Wan2.2-5B; avoids the denoising loop and VAE decoding; 90.8 PDMS (adaptive) / 92.6 (fixed exit) on NAVSIM.
   - **Methodology / Quality**: Level III — Preprint; empirical.
   - **Method weaknesses**: not assessed (read scope: sections: abstract, §1)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

6. **Qiu, L., Li, Y., Chen, Y., Ge, Y., Ge, Y., & Liu, X. (2026). Making Foresight Actionable: Repurposing Representation Alignment in World Action Models. arXiv. https://arxiv.org/abs/2606.12217**
   - **Relevance**: Diagnoses a representation mismatch in WAMs: hidden states optimised for visual reconstruction do not give the action decoder task-relevant features.
   - **Key Findings**: Attention analysis and causal interventions show plausible futures do not guarantee accurate actions; repurposes representation alignment for WAMs.
   - **Methodology / Quality**: Level VI — Preprint; diagnostic study.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

7. **Zhang, L., Xiong, Y., Yang, Z., Casas, S., Hu, R., & Urtasun, R. (2023). Copilot4D: Learning Unsupervised World Models for Autonomous Driving via Discrete Diffusion. arXiv. https://arxiv.org/abs/2311.01017**
   - **Relevance**: First discrete-diffusion world model for driving (VQVAE tokens + masked discrete diffusion) — the WM analogue of an MDLM over observation tokens.
   - **Key Findings**: Copilot4D predicts future LiDAR tokens with discrete diffusion and beats GPT-style AR world models.
   - **Methodology / Quality**: Level III — ICLR 2024.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: S2_VERIFIED; OpenAlex: matched; Crossref: unmatched

8. **Syed, R., Mercat, J., Keh, S., Arora, K., Shah, P., Onol, A., Zhang, M., & Dear, T. (2026). SUAVE: Unified Video-Action Models via Masked Diffusion. arXiv. https://arxiv.org/abs/2610.04009**
   - **Relevance**: Unified video-action model with a single vocabulary over video and text tokens trained with masked diffusion — shows MDLM-style training over multimodal tokens.
   - **Key Findings**: SUAVE unifies vision-language-action and world modelling in one masked-diffusion model.
   - **Methodology / Quality**: Level III — Preprint.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

9. **Baldassarre, F., Szafraniec, M., Terver, B., Khalidov, V., Massa, F., LeCun, Y., Labatut, P., Seitzer, M., & Bojanowski, P. (2025). Back to the Features: DINO as a Foundation for Video World Models. arXiv. https://arxiv.org/abs/2507.19468v1**
   - **Relevance**: Generalist video world model predicting future frames in the latent space of a frozen DINOv2 encoder; action-conditioned for planning.
   - **Key Findings**: DINO-world outperforms prior models on segmentation/depth forecasting and can be post-trained on actions for planning.
   - **Methodology / Quality**: Level III — Preprint; empirical at scale.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: unmatched; Crossref: unmatched

#### T3 · JEPA-style latent world models, their geometry, and comparisons with generative world models

1. **Dawid, A., & LeCun, Y. (2023). Introduction to Latent Variable Energy-Based Models: A Path Towards Autonomous Machine Intelligence. arXiv. https://arxiv.org/abs/2306.02572**
   - **Relevance**: Origin of the JEPA proposal: predict in representation space, avoid reconstruction, with hierarchical latent WMs for planning.
   - **Key Findings**: Position paper proposing energy-based latent WMs and JEPA as the architecture for autonomous machine intelligence.
   - **Methodology / Quality**: Level VII — Position paper; no experiments.
   - **Method weaknesses**: not assessed beyond the sections read (read: known (position paper)) — see Synthesis §Contradictions for the design points compared
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: matched

2. **Assran, M., Duval, Q., Misra, I., Bojanowski, P., Vincent, P., Rabbat, M., LeCun, Y., & Ballas, N. (2023). Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture. arXiv. https://arxiv.org/abs/2301.08243v3**
   - **Relevance**: I-JEPA: image-level JEPA predicting mask representations in latent space from a single context.
   - **Key Findings**: Learns semantic object-level features without hand-crafted augmentations; competitive linear-probe performance.
   - **Methodology / Quality**: Level III — CVPR 2023 (per title; venue not in metadata).
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: matched

3. **Bardes, A., Garrido, Q., Ponce, J., Chen, X., Rabbat, M., LeCun, Y., Assran, M., & Ballas, N. (2024). Revisiting Feature Prediction for Learning Visual Representations from Video. arXiv. https://arxiv.org/abs/2404.08471**
   - **Relevance**: V-JEPA: feature-prediction objective for video without pixel reconstruction.
   - **Key Findings**: V-JEPA learns transferable video representations by predicting masked spatio-temporal features.
   - **Methodology / Quality**: Level III — Preprint (title/abstract read scope: metadata only).
   - **Method weaknesses**: not assessed (read scope: abstract (not read in this run; metadata by id))
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: S2_VERIFIED; OpenAlex: matched; Crossref: unmatched

4. **Assran, M., Bardes, A., Fan, D., Garrido, Q., Howes, R., Mojtaba, Komeili, Muckley, M., Rizvi, A., Roberts, C., Sinha, K., Zholus, A., Arnaud, S., Gejji, A., Martin, A., Hogan, F. R., Dugas, D., Bojanowski, P., Khalidov, V., ... Ballas, N. (2025). V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning. arXiv. https://arxiv.org/abs/2506.09985v1**
   - **Relevance**: V-JEPA 2 / V-JEPA 2-AC: frozen video JEPA encoder + action-conditioned predictor for zero-shot robot planning — the template our frozen-encoder predictor experiment follows.
   - **Key Findings**: V-JEPA 2 pretrained on >1M hours of video; V-JEPA 2-AC adds a small action-conditioned predictor and plans zero-shot on Pick-Clean-Place.
   - **Methodology / Quality**: Level III — Preprint; empirical at scale.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

5. **Zhou, G., Pan, H., LeCun, Y., & Pinto, L. (2024). DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning. arXiv. https://arxiv.org/abs/2411.04983v2**
   - **Relevance**: DINO-WM: frozen DINOv2 patch features + latent dynamics + planning toward goal features — structurally identical to our 'frozen MDLM encoder + latent predictor' variant, with a self-supervised instead of generative encoder.
   - **Key Findings**: Zero-shot planning on point-maze, wall, cluttered and articulated environments without reconstructing pixels.
   - **Methodology / Quality**: Level III — ICML 2025 (per citing papers); empirical.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: S2_VERIFIED; OpenAlex: matched; Crossref: unmatched

6. **Maes, L., Lidec, Q. L., Scieur, D., LeCun, Y., & Balestriero, R. (2026). LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels. arXiv. https://arxiv.org/abs/2603.19312v3**
   - **Relevance**: LeWorldModel: end-to-end JEPA from pixels with two loss terms and a Gaussian regulariser; the flat latent-WM baseline in the H-JEPA line.
   - **Key Findings**: Reduces tunable loss hyperparameters from six to one and trains stably across environments.
   - **Methodology / Quality**: Level III — Preprint; empirical.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

7. **Zhang, W., Terver, B., Rabbat, M., LeCun, Y., & Balestriero, R. (2026). H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning. arXiv. https://arxiv.org/abs/2610.06805v2**
   - **Relevance**: H-JEPA: hierarchy of action-conditioned JEPAs planning top-down; the paper whose FourRoom/AntMaze use cases our head-to-head replicates in gridworld form.
   - **Key Findings**: Three-level H-JEPA 73.3 % ± 3.5 on Visual AntMaze vs 18.0 % for flat LeWM; on FourRoom, abstract goal costs improve flat planning though H-JEPA and HWM perform similarly.
   - **Methodology / Quality**: Level III — Preprint (oct-2026); empirical; checkpoints released.
   - **Method weaknesses**: not assessed (read scope: sections: abstract, results (earlier in session))
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

8. **Kaibo, X., & Qingfeng, L. (2026). Learning Goal-Conditioned Subgoals through Frozen Hierarchical World Models. arXiv. https://arxiv.org/abs/2610.26179v4**
   - **Relevance**: Follow-up to H-JEPA: replaces upper-level search with a goal-conditioned network through the frozen high-level predictor.
   - **Key Findings**: Higher mean success than HWM search on 3/4 benchmarks and than two-level H-JEPA search on all four.
   - **Methodology / Quality**: Level III — Preprint; empirical.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

9. **Yu, R., & Ye, F. (2026). Time-to-Goal: Learned Temporal Metrics for Long-Horizon Planning with JEPA World Models. arXiv. https://arxiv.org/abs/2611.05847v1**
   - **Relevance**: Shows the Euclidean goal cost of flat LeWM is not temporally ordered; learns a temporal metric on the frozen WM.
   - **Key Findings**: Time-to-Goal raises average planning success from 32.7 % (LeWM) to 63.0 %, approaching hierarchical H-JEPA.
   - **Methodology / Quality**: Level III — Preprint; empirical.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

10. **Terver, B., Yang, T., Ponce, J., Bardes, A., & LeCun, Y. (2025). What Drives Success in Physical Planning with Joint-Embedding Predictive World Models?. arXiv. https://arxiv.org/abs/2512.24497v4**
   - **Relevance**: Systematic study of which components of JEPA world models drive planning success (architecture, objective, planning algorithm).
   - **Key Findings**: Characterises latent-space planning methods and identifies what matters for physical planning success.
   - **Methodology / Quality**: Level III — Preprint; empirical study.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

11. **Hu, J., Zheng, Y., Bo, S., Wang, T., Dubost, F., Mottini, A., Liu, J., Srinivasan, A., Zhong, K., Qian, K., Gao, S., & Cui, Q. (2026). Reperesentation Geometry Matters for Planning with JEPA World Models. arXiv. https://arxiv.org/abs/2608.16287v3**
   - **Relevance**: Shows avoiding collapse (DINO-WM pretraining or LeWM regularisation) does not ensure latent distances separate task-relevant outcomes.
   - **Key Findings**: Proposes representation-geometry methods for task-aligned latent distances in manipulation.
   - **Methodology / Quality**: Level III — Preprint; empirical.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

12. **Song, J., Gu, G., Park, J., Nam, H., Maes, L., Heo, B., Han, D., & Yun, S. (2026). LaLa-World: Scaling Latent World Models with Natural Language Actions. arXiv. https://arxiv.org/abs/2610.27851v2**
   - **Relevance**: Language-conditioned JEPA WM; contains the matched latent-vs-generative comparison with a video generation baseline (RAEv2) that is the published precedent for our JEPA-vs-generative head-to-head.
   - **Key Findings**: In a matched comparison with an RAEv2-based video generation model, LaLa-World reaches comparable planning performance with 6x less training cost and 13.9x faster planning.
   - **Methodology / Quality**: Level III — Preprint; empirical at scale.
   - **Method weaknesses**: not assessed (read scope: sections: abstract, §1)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

13. **Yan, H., Zhu, J., Jia, M., Yin, R., He, J., Zhong, Z., Li, J., Lu, J., Li, H., Zhang, T., Chen, J., Song, W., Chen, W., Gao, Y., & Li, H. (2026). Is Forward Prediction Enough? Physical State Grounding for JEPA World Models. arXiv. https://arxiv.org/abs/2608.06799v1**
   - **Relevance**: Argues forward-prediction objectives do not enforce identifiability of physical state from latents.
   - **Key Findings**: PSG-JEPA adds physical-state grounding objectives; improves planning and policies.
   - **Methodology / Quality**: Level VI — Preprint.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: S2_VERIFIED; OpenAlex: matched; Crossref: unmatched

14. **Wang, Y., Lin, N., Böhmer, W., & Alonso-Mora, J. (2026). Pretrained Features as Teachers, Not States: Compact Latent World Models for Visual Planning. arXiv. https://arxiv.org/abs/2610.23984v1**
   - **Relevance**: Uses pretrained features as a teacher (training-only distillation) rather than as the WM state — the middle ground between DINO-WM and end-to-end JEPA.
   - **Key Findings**: Anchor-WM learns a compact latent with action-conditioned dynamics and discards the DINO encoder at inference.
   - **Methodology / Quality**: Level III — Preprint; empirical.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

15. **Thil, L., Read, J., Kaddah, R., & Doquet, G. (2026). Subspace-Decomposed JEPAs: Disentangling Progression and Content in Latent World Models. arXiv. https://arxiv.org/abs/2605.31111**
   - **Relevance**: Splits the latent into a progression subspace and a content subspace so that goal progress is linearly available.
   - **Key Findings**: SD-JEPA keeps a small progression subspace with a temporal triplet loss.
   - **Methodology / Quality**: Level III — Preprint.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: S2_VERIFIED; OpenAlex: matched; Crossref: unmatched

16. **Cui, J., Zhang, Q., Wen, H., Cheng, L., & Wang, Y. (2026). A Generalization Theory for JEPA-Based World Models. arXiv. https://arxiv.org/abs/2606.27014**
   - **Relevance**: First generalization theory for JEPA WMs: the objective as low-rank factorisation of an action-conditioned co-occurrence matrix.
   - **Key Findings**: Derives generalization bounds for JEPA pretraining.
   - **Methodology / Quality**: Level VII — Preprint; theoretical.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

17. **Ren, M., Wang, Y., Hoang, C., Kuang, Y., & LeCun, Y. (2026). The Content-Geometry Tradeoff in World Models: When JEPA Learns Latent Maps. arXiv. https://arxiv.org/abs/2611.35007**
   - **Relevance**: Names the geometry-vs-content trade-off of latent WMs: smooth goal-tracking distances AND decodable task factors.
   - **Key Findings**: Sliced variance regularisation (SVReg) learns smooth latent maps while keeping content decodable.
   - **Methodology / Quality**: Level III — Preprint; empirical.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

18. **Kang, M., Oh, Y., Kim, S., & Lee, J. (2026). Anisotropic Representations Improve Planning in JEPA World Models. arXiv. https://arxiv.org/abs/2609.37441**
   - **Relevance**: Shows accurate prediction and non-collapse do not guarantee a task-aligned latent planning cost.
   - **Key Findings**: Introduces anisotropic regularisation so terminal errors are weighted according to the task cost.
   - **Methodology / Quality**: Level III — Preprint.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

19. **Huang, Y. (2026). VJEPA: Variational Joint Embedding Predictive Architectures as Probabilistic World Models. arXiv. https://arxiv.org/abs/2601.14354**
   - **Relevance**: Probabilistic generalisation of JEPA for stochastic dynamics.
   - **Key Findings**: Variational JEPA learns a predictive distribution over future latents.
   - **Methodology / Quality**: Level VII — Preprint; theoretical (single author).
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

20. **Singh, J. (2026). The Evaluation Protocol Determines the Result: An Independent Reproduction of LeWorldModel on TwoRoom. arXiv. https://arxiv.org/abs/2608.10145v1**
   - **Relevance**: Independent reproduction of LeWorldModel showing evaluation-protocol sensitivity (84 % vs 94 % on identical episodes).
   - **Key Findings**: Re-reaches 94.0 % at the repository goal offset vs 84.0 % for the authors' checkpoint under the reimplementation's protocol.
   - **Methodology / Quality**: Level VI — Preprint; reproduction study.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

21. **Caselli, N., Massafra, F., Punzo, S., Sardo, S. L., Pantelidis, I., & Bhethanabhotla, S. K. (2026). Mind the Gap: Promises and Pitfalls of Hierarchical Planning in LeWorldModel. arXiv. https://arxiv.org/abs/2607.12547v2**
   - **Relevance**: Hierarchy does not automatically improve a frozen latent WM; mismatches between learned high-level action space and search distribution.
   - **Key Findings**: Hi-LeWM on PushT and Cube across goal offsets.
   - **Methodology / Quality**: Level III — Workshop (WM@Booth 2026).
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

22. **Vasilev, V., & Nayak, S. (2026). Does LeWorldModel Preserve Local Action Geometry?. arXiv. https://arxiv.org/abs/2610.31716v1**
   - **Relevance**: Measures whether a pretrained latent WM reproduces the effect of small action changes (local action geometry).
   - **Key Findings**: Most sensitive action directions differ by median angles of ~36°/42° from the simulator at the smallest perturbation scale.
   - **Methodology / Quality**: Level VI — NeurIPS 2026 workshop (per comment).
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

#### T4 · Diffusion models as representation learners (what makes hidden states linearly readable)

1. **Yun, J., Alçalar, Y. U., & Akçakaya, M. (2025). No Alignment Needed for Generation: Learning Linearly Separable Representations in Diffusion Models. arXiv. https://arxiv.org/abs/2509.21565v1**
   - **Relevance**: Inserts a linear probe into diffusion training to make intermediate representations linearly separable — the image-domain analogue of our joint head making the MDLM latent readable.
   - **Key Findings**: LSEP matches alignment-based REPA on SiT-XL without an external encoder (FID 1.46 on ImageNet 256).
   - **Methodology / Quality**: Level III — Preprint; empirical.
   - **Method weaknesses**: not assessed (read scope: sections: abstract, §1)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: unmatched; Crossref: unmatched

2. **Yu, S., Kwak, S., Jang, H., Jeong, J., Huang, J., Shin, J., & Xie, S. (2024). Representation Alignment for Generation: Training Diffusion Transformers Is Easier Than You Think. arXiv. https://arxiv.org/abs/2410.06940v4**
   - **Relevance**: Representation alignment: aligning diffusion features with DINOv2/CLIP features accelerates training — evidence that the denoising objective alone learns weak representations.
   - **Key Findings**: REPA yields large speed-ups and better generation in DiTs.
   - **Methodology / Quality**: Level III — ICLR 2025 (Oral).
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: matched

3. **Hansen-Estruch, P., Vishwanath, S., Zhang, A., & Tomar, M. (2024). Unified Auto-Encoding with Masked Diffusion. arXiv. https://arxiv.org/abs/2406.17688v1**
   - **Relevance**: Unifies masked auto-encoding and diffusion in one masked-diffusion objective (UMD) — the image-side ancestor of discrete MDLM training.
   - **Key Findings**: UMD trains with a masking schedule that interpolates between MAE and diffusion.
   - **Methodology / Quality**: Level III — Preprint.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

4. **Hudson, D. A., Zoran, D., Malinowski, M., Lampinen, A. K., Jaegle, A., McClelland, J. L., Matthey, L., Hill, F., & Lerchner, A. (2023). SODA: Bottleneck Diffusion Models for Representation Learning. arXiv. https://arxiv.org/abs/2311.17901**
   - **Relevance**: Bottleneck diffusion models as strong representation learners (tight encoder bottleneck + denoising decoder).
   - **Key Findings**: SODA captures visual semantics competitive with self-supervised methods.
   - **Methodology / Quality**: Level III — Preprint.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: matched

5. **Pan, Z., Chen, J., & Shi, Y. (2023). Masked Diffusion as Self-supervised Representation Learner. arXiv. https://arxiv.org/abs/2308.05695**
   - **Relevance**: Replaces Gaussian noise with masking in a diffusion model for semantic segmentation — masked diffusion as a pixel-level representation learner.
   - **Key Findings**: Masked diffusion model (MDM) as scalable self-supervised learner for segmentation.
   - **Methodology / Quality**: Level III — Preprint.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

6. **Zheng, B., Ma, N., Tong, S., & Xie, S. (2025). Diffusion Transformers with Representation Autoencoders. arXiv. https://arxiv.org/abs/2510.11690**
   - **Relevance**: Diffusion transformers with representation autoencoders (RAE): the latent space is learned for representation, not reconstruction.
   - **Key Findings**: RAE replaces the VAE latent with a representation-learning autoencoder.
   - **Methodology / Quality**: Level III — Preprint; technical report.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: unmatched; Crossref: unmatched

7. **Li, X., Jia, Y., Zhang, Z., Li, X., Shi, L., Zhou, J., Zhu, Z., Shen, L., & Qu, Q. (2026). Evaluating the Representation Space of Diffusion Models via Self-Supervised Principles. arXiv. https://arxiv.org/abs/2606.09718**
   - **Relevance**: Framework for jointly evaluating representation and generation quality of diffusion models (Invariant Contamination Ratio).
   - **Key Findings**: Decomposes features into invariant and residual components.
   - **Methodology / Quality**: Level VI — Preprint (accepted per comment).
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

8. **Pynadath, P., & Zhang, R. (2026). Why Any-Order Autoregressive Models Need Two-Stream Attention: A Structural-Semantic Tradeoff. arXiv. https://arxiv.org/abs/2602.16092**
   - **Relevance**: Identifies a structural-semantic trade-off in any-order (masked) generative models: the hidden state must serve both content prediction and position structure.
   - **Key Findings**: Argues two-stream attention resolves content/position coupling in any-order AR models.
   - **Methodology / Quality**: Level VII — Preprint; analysis.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

9. **Peng, F. Z., Fox, A., Zhang, A. R., & Tong, A. (2026). Don't Retrain, Align: Adapting Autoregressive LMs to Diffusion LMs via Representation Alignment. arXiv. https://arxiv.org/abs/2605.06885**
   - **Relevance**: Converts AR LMs into diffusion LMs through representation alignment — evidence that AR and masked-diffusion LMs have different internal geometries.
   - **Key Findings**: Don't Retrain, Align adapts AR checkpoints to diffusion via alignment losses.
   - **Methodology / Quality**: Level III — Preprint.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

10. **Pang, L., Pan, T., Da, C., Yu, C., Yang, H., Gai, K., Guo, S., & Luo, W. (2026). MaskAlign: Token-Subset Representation Alignment for Efficient Diffusion Training. arXiv. https://arxiv.org/abs/2606.08788**
   - **Relevance**: Token-subset representation alignment for efficient diffusion training.
   - **Key Findings**: MaskAlign aligns intermediate diffusion features with clean-image SSL features on a subset of tokens.
   - **Methodology / Quality**: Level III — Preprint.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

11. **Li, X., Zhang, Z., Li, X., Chen, S., Zhu, Z., Wang, P., & Qu, Q. (2025). Understanding Representation Dynamics of Diffusion Models via Low-Dimensional Modeling. arXiv. https://arxiv.org/abs/2502.05743v4**
   - **Relevance**: Explains the unimodal representation dynamics of diffusion models: feature quality peaks at an intermediate noise level — the continuous analogue of our finding that the MDLM latent depends on the masking regime / t_in.
   - **Key Findings**: Theory and experiments on low-dimensional image data showing the peak at intermediate noise.
   - **Methodology / Quality**: Level III — Preprint (accepted per comment).
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: S2_VERIFIED; OpenAlex: matched; Crossref: matched

12. **Li, A. C., Prabhudesai, M., Duggal, S., Brown, E., & Pathak, D. (2023). Your Diffusion Model is Secretly a Zero-Shot Classifier. arXiv. https://arxiv.org/abs/2303.16203v3**
   - **Relevance**: Diffusion model density estimates as a zero-shot classifier — early evidence that generative diffusion models carry discriminative information.
   - **Key Findings**: NOVA: diffusion classifiers competitive with discriminative models on ImageNet.
   - **Methodology / Quality**: Level III — ICCV 2023.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: S2_VERIFIED; OpenAlex: matched; Crossref: matched

13. **Yang, X., & Wang, X. (2023). Diffusion Model as Representation Learner. arXiv. https://arxiv.org/abs/2308.10916v1**
   - **Relevance**: In-depth study of the representation power of pre-trained diffusion models and knowledge transfer to recognition.
   - **Key Findings**: Diffusion models are strong representation learners; proposes a transfer method to recognition tasks.
   - **Methodology / Quality**: Level VI — ICCV 2023.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: S2_VERIFIED; OpenAlex: matched; Crossref: matched

#### T5 · Emergent world representations in sequence models; discrete diffusion for planning; MDLMs as world models

1. **Li, K., Hopkins, A. K., Bau, D., Viégas, F., Pfister, H., & Wattenberg, M. (2022). Emergent World Representations: Exploring a Sequence Model Trained on a Synthetic Task. arXiv. https://arxiv.org/abs/2210.13382v5**
   - **Relevance**: Origin of the 'emergent world representation' line: a GPT trained on legal Othello moves encodes the board.
   - **Key Findings**: Evidence of an emergent world model via probes and interventions.
   - **Methodology / Quality**: Level VI — ICLR 2023 (oral, notable top 5 %).
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

2. **Hazineh, D. S., Zhang, Z., & Chiu, J. (2023). Linear Latent World Models in Simple Transformers: A Case Study on Othello-GPT. arXiv. https://arxiv.org/abs/2310.07582v2**
   - **Relevance**: Shows Othello-GPT encodes a linear representation of the board (contrast to nonlinear probes) — the template for our linear probe on z_t.
   - **Key Findings**: Linear latent world models in simple transformers; causally relevant linear board representation.
   - **Methodology / Quality**: Level VI — Preprint.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

3. **Yuan, Y., & Søgaard, A. (2025). Revisiting the Othello World Model Hypothesis. arXiv. https://arxiv.org/abs/2503.04421**
   - **Relevance**: Revisits the Othello hypothesis across seven LMs with more comprehensive probing.
   - **Key Findings**: Evaluates GPT-2, T5, Bart, Flan-T5, Mistral, LLaMA-2, Qwen2.5 on Othello next-move prediction.
   - **Methodology / Quality**: Level VI — ICLR 2025 World Models Workshop.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: S2_VERIFIED; OpenAlex: matched; Crossref: unmatched

4. **Karvonen, A. (2024). Emergent World Models and Latent Variable Estimation in Chess-Playing Language Models. arXiv. https://arxiv.org/abs/2403.15498**
   - **Relevance**: Extends the probing line to chess: chess-playing LMs encode board state and estimate latent variables.
   - **Key Findings**: Emergent world models and latent variable estimation in chess-playing LMs.
   - **Methodology / Quality**: Level VI — COLM 2024.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: S2_VERIFIED; OpenAlex: matched; Crossref: unmatched

5. **Harang, R., Naradowsky, J., Gujju, Y., & Miyao, Y. (2025). Tracking World States with Language Models: State-Based Evaluation Using Chess. arXiv. https://arxiv.org/abs/2508.19851**
   - **Relevance**: Model-agnostic, state-based evaluation of world-state tracking with chess.
   - **Key Findings**: Proposes state-based evaluation independent of internal activations.
   - **Methodology / Quality**: Level VI — ICML 2025 workshop (spotlight).
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: unmatched; Crossref: unmatched

6. **Feng, J., Russell, S., & Steinhardt, J. (2024). Monitoring Latent World States in Language Models with Propositional Probes. arXiv. https://arxiv.org/abs/2406.19501**
   - **Relevance**: Propositional probes: compositionally probe tokens for lexical information and bind into logical facts.
   - **Key Findings**: Extracts a latent world state from LM activations.
   - **Methodology / Quality**: Level VI — Preprint.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

7. **Deshpande, D. (2026). Masked Diffusion Language Models are Strong and Steerable Text-Based World Models for Agentic RL. arXiv. https://arxiv.org/abs/2607.16204v2**
   - **Relevance**: MDLMs as text-based world models for agentic RL — the published 'MDLM as world model' paper (environment simulation for training, not planning by imagination).
   - **Key Findings**: MDLMs produce better coherence, groundedness and rollout diversity than AR LMs 4x larger; 239,403 grounded trajectories; GRPO framework with up to 47 % absolute gains on OOD environments.
   - **Methodology / Quality**: Level III — NeurIPS 2026 D&B (per comment); single author; empirical.
   - **Method weaknesses**: not assessed (read scope: sections: abstract, §1)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

8. **Ye, J., Gao, J., Gong, S., Zheng, L., Jiang, X., Li, Z., & Kong, L. (2024). Beyond Autoregression: Discrete Diffusion for Complex Reasoning and Planning. arXiv. https://arxiv.org/abs/2410.14157v3**
   - **Relevance**: Introduces discrete diffusion as a planner/reasoner (plan generation), with the subgoal-imbalance lens.
   - **Key Findings**: Multi-Granularity Diffusion Modeling beats AR on Countdown, Sudoku and planning tasks.
   - **Methodology / Quality**: Level III — ICLR 2025.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

9. **Liu, S., Nam, J., Campbell, A., Stärk, H., Xu, Y., Jaakkola, T., & Gómez-Bombarelli, R. (2024). Think While You Generate: Discrete Diffusion with Planned Denoising. arXiv. https://arxiv.org/abs/2410.06264**
   - **Relevance**: Separates planning (which positions to denoise) from denoising in discrete diffusion.
   - **Key Findings**: DDPD with a planner selecting corrupted positions improves reasoning benchmarks.
   - **Methodology / Quality**: Level III — ICLR 2025.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

10. **Ye, J., Wu, Z., Gao, J., Wu, Z., Jiang, X., Li, Z., & Kong, L. (2025). Implicit Search via Discrete Diffusion: A Study on Chess. arXiv. https://arxiv.org/abs/2502.19805**
   - **Relevance**: Instils search-like abilities in diffusion LMs without explicit search (chess).
   - **Key Findings**: DiffuSearch outperforms AR and diffusion baselines on chess move prediction.
   - **Methodology / Quality**: Level III — ICLR 2025.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

11. **Israel, D., Jin, T., Cheng, E., Broeck, G. V. d., Grover, A., Subramanian, S., & Carbin, M. (2025). Planned Diffusion. arXiv. https://arxiv.org/abs/2510.18087**
   - **Relevance**: Trains the model to determine its own denoising order.
   - **Key Findings**: Planned diffusion removes the quality-latency trade-off of heuristic orders.
   - **Methodology / Quality**: Level III — Preprint.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

12. **Noguerales, R. C., Rütte, D. v., Schölkopf, B., Hofmann, T., & Raoufi, A. (2026). Binary Discrete Diffusion: Candidate-Set Diffusion for Logic and Planning Tasks. arXiv. https://arxiv.org/abs/2610.28543**
   - **Relevance**: Argues masked/uniform diffusion erases token identity in one corruption event and cannot represent partially resolved uncertainty; proposes candidate-set diffusion.
   - **Key Findings**: Binary discrete diffusion for logic and planning tasks.
   - **Methodology / Quality**: Level VII — Preprint.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

13. **Kamel, A., Rastogi, T., Ma, M., Ranganathan, K., & Zhu, K. (2025). Emergent World Beliefs: Exploring Transformers in Stochastic Games. arXiv. https://arxiv.org/abs/2512.23722**
   - **Relevance**: Extends emergent-world-representation probing to incomplete-information games (poker).
   - **Key Findings**: Emergent world beliefs in transformers playing stochastic games.
   - **Methodology / Quality**: Level VI — NeurIPS 2025 MechInterp workshop.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

14. **Luo, M., Yu, L., Yu, A. W., Cao, A., Sun, B., Yang, M., Hua, N., Hao, Y., Dimakis, A., Xu, Y., Chi, E. H., Wang, X., & Liu, Y. (2026). The Flip Test: Video World Models Fail to Learn the World State. arXiv. https://arxiv.org/abs/2611.19822**
   - **Relevance**: Counterfactual probing of video world models: predictions often fail to flip when the true future flips — generative fidelity does not imply world-state tracking.
   - **Key Findings**: FlipTest over 1,680 initial frames from 25 tasks with a three-level hierarchy of tests.
   - **Methodology / Quality**: Level VI — Preprint; diagnostic benchmark.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

15. **Brenner, S., Knösche, T. R., & Scherf, N. (2026). Predictive Statistics Shape Emergent World Representations of Grid Walkers. arXiv. https://arxiv.org/abs/2603.16689**
   - **Relevance**: Minimal gridworld (constrained random walks) showing predictive statistics shape emergent world representations of next-token predictors.
   - **Key Findings**: Optimal prediction depends on a sufficient vector (position relative to target, remaining horizon) that the representation must encode.
   - **Methodology / Quality**: Level VI — Preprint; controlled study.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

#### T6 · Masked / discrete diffusion language modelling: foundations

1. **Sahoo, S. S., Arriola, M., Schiff, Y., Gokaslan, A., Marroquin, E., Chiu, J. T., Rush, A., & Kuleshov, V. (2024). Simple and Effective Masked Diffusion Language Models. arXiv. https://arxiv.org/abs/2406.07524v2**
   - **Relevance**: MDLM: the masked-diffusion LM recipe our backbone implements (simplified Rao-Blackwellised objective).
   - **Key Findings**: Simple masked discrete diffusion with an improved training recipe is more performant than previously thought.
   - **Methodology / Quality**: Level III — NeurIPS 2024.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: S2_VERIFIED; OpenAlex: matched; Crossref: matched

2. **Shi, J., Han, K., Wang, Z., Doucet, A., & Titsias, M. K. (2024). Simplified and Generalized Masked Diffusion for Discrete Data. arXiv. https://arxiv.org/abs/2406.04329**
   - **Relevance**: Simplified and general framework for masked diffusion for discrete data; unified training/sampling view.
   - **Key Findings**: Removes unnecessary complexity and ad hoc adjustments in masked diffusion.
   - **Methodology / Quality**: Level III — NeurIPS 2024.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: matched

3. **Lou, A., Meng, C., & Ermon, S. (2023). Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution. arXiv. https://arxiv.org/abs/2310.16834**
   - **Relevance**: Score entropy discrete diffusion (SEDD): the ratio-matching discrete diffusion objective preceding MDLM.
   - **Key Findings**: SEDD attains state-of-the-art discrete diffusion performance.
   - **Methodology / Quality**: Level III — ICML 2024 (Oral).
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

4. **Austin, J., Johnson, D. D., Ho, J., Tarlow, D., & Berg, R. v. d. (2021). Structured Denoising Diffusion Models in Discrete State-Spaces. arXiv. https://arxiv.org/abs/2107.03006v3**
   - **Relevance**: D3PM: discrete denoising diffusion with structured transition matrices — the first general discrete diffusion.
   - **Key Findings**: Generalises multinomial diffusion with Gaussian-like and absorbing transition matrices.
   - **Methodology / Quality**: Level III — NeurIPS 2021 (per title; venue not in metadata).
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: S2_VERIFIED; OpenAlex: matched; Crossref: unmatched

5. **Chen, B., Monso, D. M., Du, Y., Simchowitz, M., Tedrake, R., & Sitzmann, V. (2024). Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion. arXiv. https://arxiv.org/abs/2407.01392**
   - **Relevance**: Diffusion Forcing: per-token independent noise levels unify next-token prediction and full-sequence diffusion — the regime our 3-frame context (history visible, future masked) mirrors.
   - **Key Findings**: Combines variable-length generation with full-sequence diffusion; stable autoregressive rollout.
   - **Methodology / Quality**: Level III — NeurIPS 2024 (per title; venue not in metadata).
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: matched

6. **Zheng, K., Chen, Y., Mao, H., Liu, M., Zhu, J., & Zhang, Q. (2024). Masked Diffusion Models are Secretly Time-Agnostic Masked Models and Exploit Inaccurate Categorical Sampling. arXiv. https://arxiv.org/abs/2409.02908**
   - **Relevance**: Shows masked diffusion models are secretly time-agnostic masked models and exploit inaccurate categorical sampling.
   - **Key Findings**: Analyses training and sampling of MDMs.
   - **Methodology / Quality**: Level VI — ICLR 2025.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: S2_VERIFIED; OpenAlex: matched; Crossref: unmatched

7. **Ghazvininejad, M., Levy, O., Liu, Y., & Zettlemoyer, L. (2019). Mask-Predict: Parallel Decoding of Conditional Masked Language Models. arXiv. https://arxiv.org/abs/1904.09324v2**
   - **Relevance**: Mask-Predict: conditional masked LM with iterative parallel decoding — the direct ancestor of MDLM sampling.
   - **Key Findings**: Iteratively re-masks low-confidence tokens; 3-9x faster than autoregressive decoding.
   - **Methodology / Quality**: Level III — EMNLP 2019.
   - **Method weaknesses**: not assessed (read scope: abstract)
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: S2_FOUND_NOT_TIER0; OpenAlex: matched; Crossref: matched

8. **Nie, S., Zhu, F., You, Z., Zhang, X., Ou, J., Hu, J., Zhou, J., Lin, Y., Wen, J., & Li, C. (2025). Large Language Diffusion Models. arXiv. https://arxiv.org/abs/2502.09992**
   - **Relevance**: LLaDA: large-scale diffusion LM (8B) showing masked diffusion scales.
   - **Key Findings**: Metadata only; abstract not read in this run.
   - **Methodology / Quality**: Level III — Preprint (Feb-2025).
   - **Method weaknesses**: not assessed (read scope: metadata only (not read in this run))
   - **Existence check**: arXiv-id: matched (title sim 1.0); S2: degraded; OpenAlex: matched; Crossref: unmatched

### Search Limitations

- Single database (arXiv) for discovery: peer-reviewed work without an arXiv preprint (e.g., some NeurIPS/ICLR camera-ready-only papers, journals) is under-covered; Semantic Scholar was rate-limited (HTTP 429, unauthenticated) during verification, so Tier-0 S2 verification succeeded for only part of the set (arXiv-ID + OpenAlex checks cover the rest).
- Crossref 'unmatched' is expected for arXiv preprints (arXiv DOIs are registered with DataCite, not Crossref); it is not non-existence evidence.
- Single screener; Pass-2 full-text reads limited to 6 papers; method-weakness entries are therefore mostly 'not assessed'.
- The 2026 preprints have not passed peer review; their numbers are self-reported.
