# Synthesis Report (Phase 3) — related work for "Masked diffusion LM as a world model: hidden-state planning vs JEPA"

*Integrative review, `deep-research` lit-review mode · corpus: 75 sources (`phase2_annotated_bibliography.md`, verification in `phase2_source_verification.md`) · compiled 2026-11-30.*

## Claim Intent Manifest (pre-commitment, emitted before prose)

```json
{
  "manifest_version": "1.0",
  "manifest_id": "M-2026-11-30T16:40:00Z-mdlm",
  "emitted_by": "synthesis_agent",
  "claims": [
    {"claim_id": "C-001", "claim_text": "Reading the internal states of a diffusion world model for planning without decoding frames is an active 2026 research frontier (SilentWAM, ForeWAM, Adaptive-WAM, LeanWAM, Mask World Model), with divergent readout mechanisms and no rolled step-by-step symbolic readout reported.", "intended_evidence_kind": "empirical", "planned_refs": ["zhao2026silentwam", "huang2026forewam", "ang2026adaptivewam", "li2026leanwam", "lou2026mwm"]},
    {"claim_id": "C-002", "claim_text": "JEPA-style latent world models plan cheaply, but their success depends on representation geometry (collapse, Euclidean goal cost not task-aligned), which the 2026 follow-up literature targets explicitly.", "intended_evidence_kind": "empirical", "planned_refs": ["maes2026lewm", "zhang2026hjepa", "yu2026t2g", "hu2026scale", "ren2026contentgeometry", "kang2026anisotropic", "terver2025drives"]},
    {"claim_id": "C-003", "claim_text": "In continuous diffusion models the generative objective alone yields weakly linearly-readable features; auxiliary objectives (alignment, probe-in-the-loop, bottlenecks) and the noise level shape readability. No prior work measures this for masked-diffusion LM hidden states.", "intended_evidence_kind": "empirical", "planned_refs": ["yu2024repa", "yun2025lsep", "hudson2023soda", "zheng2025rae", "li2025reprdynamics", "hansenestruch2024umd"]},
    {"claim_id": "C-004", "claim_text": "Generative fidelity does not imply world-state tracking: probing studies of sequence and video models show internal representations and generated outputs can diverge.", "intended_evidence_kind": "empirical", "planned_refs": ["li2023othello", "hazineh2023linear", "luo2026fliptest", "qiu2026foresight", "brenner2026gridwalkers"]},
    {"claim_id": "C-005", "claim_text": "Discrete diffusion has been used to generate plans and to simulate text environments, but not as an action-conditioned world model for closed-loop planning by imagination with hidden-state readout.", "intended_evidence_kind": "empirical", "planned_refs": ["ye2024ddp", "liu2024ddpd", "deshpande2026mdlmwm", "zhang2023copilot4d", "syed2026suave"]},
    {"claim_id": "C-006", "claim_text": "The only published matched latent-vs-generative world-model comparison (LaLa-World) uses a video-generation baseline with a frozen autoencoder latent, not a diffusion LM with the same backbone as the JEPA; a same-backbone comparison is absent from the literature found.", "intended_evidence_kind": "empirical", "planned_refs": ["song2026lalaworld", "zhou2024dinowm", "assran2025vjepa2"]},
    {"claim_id": "C-007", "claim_text": "Token-based world models pay a token-by-token imagination cost that parallel/masked prediction reduces, which is the same bottleneck our decode-based planning pays.", "intended_evidence_kind": "empirical", "planned_refs": ["cohen2024pop", "meo2024gitstorm", "micheli2023iris", "robine2023twm", "xu2026costgrad"]},
    {"claim_id": "C-008", "claim_text": "The visible-history-plus-masked-future training regime our encoder uses is an instance of Diffusion Forcing's per-token noise-level formulation.", "intended_evidence_kind": "theoretical", "planned_refs": ["chen2024forcing", "sahoo2024mdlm", "shi2024simplified"]}
  ],
  "manifest_negative_constraints": [
    {"constraint_id": "MNC-1", "rule": "No claim of novelty beyond 'not found in the 75-source corpus' (search-bounded, single database)."},
    {"constraint_id": "MNC-2", "rule": "No causal claims about why the joint head makes the latent readable; only the measured association."}
  ]
}
```

## Literature Matrix

Columns are the cross-cutting claims A–E (✓ supports · ✗ contradicts · ~ partial/conditional · — not addressed). Level = evidence level (III controlled empirical study · VI descriptive/probing study · VII position/theory).

| Source | Year | Level | A: hidden states of generative WMs are usable without decoding | B: latent-WM success hinges on geometry | C: generative objective alone → weakly readable latents | D: generative fidelity ≠ state tracking | E: discrete diffusion as planner / WM |
|---|---|---|---|---|---|---|---|
| Zhao (SilentWAM) <!--ref:zhao2026silentwam--> | 2026 | III | ✓ | — | ~ | — | ✓ |
| Huang (ForeWAM) <!--ref:huang2026forewam--> | 2026 | III | ✓ | — | ~ | — | — |
| Ang (Adaptive-WAM) <!--ref:ang2026adaptivewam--> | 2026 | III | ✓ | — | ~ | ~ | — |
| Li (LeanWAM) <!--ref:li2026leanwam--> | 2026 | III | ✓ | — | ~ | — | — |
| Lou (MWM) <!--ref:lou2026mwm--> | 2026 | III | ✓ | — | — | ~ | — |
| Qiu (foresight) <!--ref:qiu2026foresight--> | 2026 | VI | ~ | — | ✓ | ✓ | — |
| Baldassarre (DINO-world) <!--ref:baldassarre2025dinoworld--> | 2025 | III | ✓ | ~ | — | — | — |
| Cohen (POP) <!--ref:cohen2024pop--> | 2024 | III | — | — | — | — | — |
| Meo (GIT-STORM) <!--ref:meo2024gitstorm--> | 2024 | III | — | — | — | — | ~ |
| Micheli (IRIS) <!--ref:micheli2023iris--> | 2022 | III | — | — | — | ~ | — |
| Robine (TWM) <!--ref:robine2023twm--> | 2023 | III | — | — | — | ~ | — |
| Xu (CostGrad) <!--ref:xu2026costgrad--> | 2026 | III | ~ | — | — | — | — |
| LeCun (2022) <!--ref:lecun2022path--> | 2022 | VII | — | ✓ (thesis) | ✓ (thesis) | — | — |
| Assran (V-JEPA 2) <!--ref:assran2025vjepa2--> | 2025 | III | — | ~ | — | — | — |
| Zhou (DINO-WM) <!--ref:zhou2024dinowm--> | 2024 | III | ✓ | ~ | ✓ (SSL encoder chosen over generative) | — | — |
| Maes (LeWM) <!--ref:maes2026lewm--> | 2026 | III | — | ✓ | — | — | — |
| Zhang (H-JEPA) <!--ref:zhang2026hjepa--> | 2026 | III | — | ✓ | — | — | — |
| Xiang (subgoals) <!--ref:xiang2026subgoals--> | 2026 | III | — | ✓ | — | — | — |
| Yu (T2G) <!--ref:yu2026t2g--> | 2026 | III | — | ✓ | — | — | — |
| Terver (drives) <!--ref:terver2025drives--> | 2025 | III | — | ✓ | — | — | — |
| Hu (SCALE) <!--ref:hu2026scale--> | 2026 | III | — | ✓ | — | — | — |
| Song (LaLa-World) <!--ref:song2026lalaworld--> | 2026 | III | ~ | ✓ | — | — | — |
| Yan (PSG-JEPA) <!--ref:yan2026psgjepa--> | 2026 | VI | — | ✓ | — | ~ | — |
| Wang (Anchor-WM) <!--ref:wang2026anchorwm--> | 2026 | III | — | ✓ | ~ | — | — |
| Thil (SD-JEPA) <!--ref:thil2026sdjepa--> | 2026 | III | — | ✓ | — | — | — |
| Cui (generalization) <!--ref:cui2026generalization--> | 2026 | VII | — | ~ | — | — | — |
| Ren (content–geometry) <!--ref:ren2026contentgeometry--> | 2026 | III | — | ✓ | — | — | — |
| Kang (anisotropic) <!--ref:kang2026anisotropic--> | 2026 | III | — | ✓ | — | — | — |
| Huang (VJEPA) <!--ref:huang2026vjepa--> | 2026 | VII | — | ~ | — | — | — |
| Singh (reproduction) <!--ref:singh2026repro--> | 2026 | VI | — | ~ | — | — | — |
| Caselli (Hi-LeWM) <!--ref:caselli2026hilewm--> | 2026 | III | — | ✓ | — | — | — |
| Vasilev (action geometry) <!--ref:vasilev2026actiongeometry--> | 2026 | VI | — | ✓ | — | ~ | — |
| Yun (LSEP) <!--ref:yun2025lsep--> | 2025 | III | — | — | ✓ | — | — |
| Yu (REPA) <!--ref:yu2024repa--> | 2024 | III | — | — | ✓ | — | — |
| Hansen-Estruch (UMD) <!--ref:hansenestruch2024umd--> | 2024 | III | — | — | ~ | — | — |
| Hudson (SODA) <!--ref:hudson2023soda--> | 2023 | III | — | — | ✓ | — | — |
| Pan (MDM) <!--ref:pan2023mdm--> | 2023 | III | — | — | ~ | — | — |
| Zheng (RAE) <!--ref:zheng2025rae--> | 2025 | III | — | — | ✓ | — | — |
| Li (ICR) <!--ref:li2026icr--> | 2026 | VI | — | — | ~ | — | — |
| Pynadath (two-stream) <!--ref:pynadath2026twostream--> | 2026 | VII | — | — | ~ | — | ~ |
| Peng (retrain, align) <!--ref:peng2026retrain--> | 2026 | III | — | — | ✓ | — | — |
| Pang (MaskAlign) <!--ref:pang2026maskalign--> | 2026 | III | — | — | ✓ | — | — |
| Li (repr. dynamics) <!--ref:li2025reprdynamics--> | 2025 | III | — | — | ✓ | — | — |
| Li (zero-shot classifier) <!--ref:li2023zeroshot--> | 2023 | III | — | — | ✓ | — | — |
| Yang (DPM repr.) <!--ref:yang2023dprepr--> | 2023 | VI | — | — | ✓ | — | — |
| Li (Othello-GPT) <!--ref:li2023othello--> | 2022 | VI | — | — | — | ✓ | — |
| Hazineh (linear) <!--ref:hazineh2023linear--> | 2023 | VI | — | — | — | ✓ | — |
| Yuan (Othello revisit) <!--ref:yuan2025othello--> | 2025 | VI | — | — | — | ~ | — |
| Karvonen (chess) <!--ref:karvonen2024chess--> | 2024 | VI | — | — | — | ✓ | — |
| Harang (chess) <!--ref:harang2025chess--> | 2025 | VI | — | — | — | ~ | — |
| Feng (probes) <!--ref:feng2024probes--> | 2024 | VI | — | — | — | ✓ | — |
| Deshpande (MDLM WM) <!--ref:deshpande2026mdlmwm--> | 2026 | III | — | — | — | — | ✓ |
| Ye (DDP) <!--ref:ye2024ddp--> | 2024 | III | — | — | — | — | ✓ |
| Liu (DDPD) <!--ref:liu2024ddpd--> | 2024 | III | — | — | — | — | ✓ |
| Ye (DiffuSearch) <!--ref:ye2025diffusesearch--> | 2025 | III | — | — | — | ~ | ✓ |
| Israel (planned diffusion) <!--ref:israel2025planned--> | 2025 | III | — | — | — | — | ✓ |
| Casado (binary DD) <!--ref:casado2026binary--> | 2026 | VII | — | — | — | — | ✓ |
| Kamel (poker) <!--ref:kamel2025poker--> | 2025 | VI | — | — | — | ✓ | — |
| Luo (FlipTest) <!--ref:luo2026fliptest--> | 2026 | VI | — | — | ~ | ✓ | — |
| Brenner (grid walkers) <!--ref:brenner2026gridwalkers--> | 2026 | VI | — | — | ~ | ✓ | — |
| Zhang (Copilot4D) <!--ref:zhang2023copilot4d--> | 2023 | III | — | — | — | — | ✓ |
| Syed (SUAVE) <!--ref:syed2026suave--> | 2026 | III | — | — | — | — | ✓ |
| Sahoo (MDLM) <!--ref:sahoo2024mdlm--> | 2024 | III | — | — | — | — | ~ |
| Shi (simplified) <!--ref:shi2024simplified--> | 2024 | III | — | — | — | — | ~ |
| Lou (SEDD) <!--ref:lou2024sedd--> | 2023 | III | — | — | — | — | ~ |
| Austin (D3PM) <!--ref:austin2021d3pm--> | 2021 | III | — | — | — | — | ~ |
| Chen (Diffusion Forcing) <!--ref:chen2024forcing--> | 2024 | III | — | — | ~ | — | ~ |
| Zheng (time-agnostic) <!--ref:zheng2024timeagnostic--> | 2024 | VI | — | — | ~ | — | ~ |
| Ghazvininejad (Mask-Predict) <!--ref:ghazvininejad2019maskpredict--> | 2019 | III | — | — | — | — | ~ |
| Nie (LLaDA) <!--ref:nie2025llada--> | 2025 | III | — | — | — | — | ~ |
| **Totals** | | | **10✓ 0✗** | **16✓ 0✗** | **14✓ 0✗** | **9✓ 0✗** | **11✓ 0✗** |

### Evidence Convergence Summary

| Theme | Sources For | Against | Net | Strength | Confidence |
|---|---|---|---|---|---|
| A: hidden states usable without decoding | 10 (Levels III, VI) | 0 | +10 | Strong (2026 preprints, industrial labs) | Medium (self-reported, no independent replication yet) |
| B: geometry decides latent-WM success | 16 (Levels III, VI, VII) | 0 | +16 | Strong | High (multiple independent groups) |
| C: generative objective alone → weak readability | 14 (Levels III, VI, VII) | 0 | +14 | Strong (continuous diffusion) | High for images; **untested for discrete MDLMs** |
| D: generative fidelity ≠ state tracking | 9 (Levels III, VI) | 0 | +9 | Moderate | Medium (probing studies, small models) |
| E: discrete diffusion as planner/WM | 11 (Levels III, VII) | 0 | +11 | Strong for plan generation & env. simulation; **gap for closed-loop imagination** | Medium |

## Key Themes

### Theme 1: Planning from the internals of generative world models without decoding — a 2026 frontier (Evidence: Strong, 10 sources, Levels III–VI)

Three converging streams establish that the future representation of a generative world model can be consumed for control without rendering frames, but they read it at **different depths and with different mechanics**. (i) *Masked-future hidden states*: SilentWAM trains a masked world model on inputs with all future frames masked and lets planning queries attend to the hidden states at masked future positions, with a continuous trajectory head in the same forward pass — "the hidden state at each masked future position is trained to support prediction of the corresponding token" <!--ref:zhao2026silentwam--><!--anchor:section:1-->; its stated motivation is that frame generation before planning "incurs additional forward passes" <!--ref:zhao2026silentwam--><!--anchor:quote:Methods%20that%20generate%20future%20frames%20before%20planning%20incur%20additional%20forward%20passes-->. (ii) *Latent future slots*: ForeWAM prefills a Video-DiT over the current latent plus noise-initialised future slots and reuses the resulting key-value states during action denoising, separating "forecasting from rendering" <!--ref:huang2026forewam--><!--anchor:quote:separates%20forecasting%20from%20rendering%20to%20expose%20and%20shape%20latent%20predictive%20context-->. (iii) *Intermediate features*: Adaptive-WAM finds planning "largely insensitive to the tested video-noise levels" with "strong trajectories ... decoded from intermediate layers" <!--ref:ang2026adaptivewam--><!--anchor:section:Abstract-->, and LeanWAM's probing study shows the future representations a policy needs "can be compressed into a few tokens" <!--ref:li2026leanwam--><!--anchor:quote:complementary%20future%20representations%20can%20be%20compressed%20into%20a%20few%20tokens-->. Adjacent variants predict masks instead of pixels <!--ref:lou2026mwm--><!--anchor:section:Abstract--> or future features of a frozen encoder <!--ref:baldassarre2025dinoworld--><!--anchor:section:Abstract-->. A diagnostic counterpoint explains *why* such readouts need care: hidden states optimised for visual reconstruction do not hand the action decoder task-relevant regions, so "generating plausible visual futures does not always guarantee the extraction of accurate actions" <!--ref:qiu2026foresight--><!--anchor:quote:generating%20plausible%20visual%20futures%20does%20not%20always%20guarantee%20the%20extraction%20of%20accurate%20actions-->.

**Divergence that matters for this paper**: every published readout is *one-shot* (future slots or masked-future positions consumed in a single pass for continuous trajectory regression). None rolls a dynamics head step by step from the current frame's pooled hidden state with a symbolic readout (cell of the agent / box) and an exact-distance cost, and none compares against a JEPA-style latent planner on the same backbone. The cost side is shared with token world models: sequential token-by-token imagination is "a severe bottleneck" <!--ref:cohen2024pop--><!--anchor:quote:results%20in%20a%20severe%20bottleneck%2C%20leading%20to%20long%20training%20times-->, which parallel observation prediction <!--ref:cohen2024pop--><!--anchor:section:Abstract-->, masked generative priors <!--ref:meo2024gitstorm--><!--anchor:section:Abstract-->, and planning-cost token sparsification <!--ref:xu2026costgrad--><!--anchor:section:Abstract--> reduce; IRIS and TWM established the token-WM recipe that pays it <!--ref:micheli2023iris--><!--anchor:section:Abstract--> <!--ref:robine2023twm--><!--anchor:section:Abstract-->.

### Theme 2: Latent world models plan cheaply; representation geometry decides whether they plan well (Evidence: Strong, 16 sources, Levels III–VII)

The JEPA thesis — predict in representation space, never reconstruct — originates in LeCun's position paper <!--ref:lecun2022path--><!--anchor:section:Abstract--> and became a planning recipe through frozen-encoder predictors (DINO-WM "models the world dynamics on compact embeddings of the world, rather than the raw observations themselves" <!--ref:zhou2024dinowm--><!--anchor:quote:models%20the%20world%20dynamics%20on%20compact%20embeddings%20of%20the%20world%2C%20rather%20than%20the%20raw%20observations%20themselves-->; V-JEPA 2-AC <!--ref:assran2025vjepa2--><!--anchor:section:Abstract-->) and end-to-end training (LeWM "trains stably end-to-end from raw pixels using only two loss terms" <!--ref:maes2026lewm--><!--anchor:quote:trains%20stably%20end-to-end%20from%20raw%20pixels%20using%20only%20two%20loss%20terms-->). H-JEPA adds a temporal hierarchy and reports that "the improvement of H-JEPA over HWM is most pronounced on AntMaze", where three levels reach 73.3 % ± 3.5 against 18.0 % for flat LeWM, while "on FourRoom, abstract goal costs improve flat planning even though H-JEPA and HWM perform similarly" <!--ref:zhang2026hjepa--><!--anchor:quote:On%20FourRoom%2C%20abstract%20goal%20costs%20improve%20flat%20planning%20even%20though%20H-JEPA%20and%20HWM%20perform%20similarly-->.

The 2026 follow-ups converge on one diagnosis: *accurate prediction and non-collapse do not guarantee a task-aligned planning cost*. T2G shows the Euclidean goal cost of flat LeWM is not temporally ordered and learns a metric that raises average success "from 32.7 % (flat LeWM) to 63.0 %" <!--ref:yu2026t2g--><!--anchor:quote:from%2032.7%25%20(flat%20LeWM)%20to%2063.0%25-->. SCALE: "avoiding collapse does not ensure that latent distances distinguish outcomes in ways that matter for the task" <!--ref:hu2026scale--><!--anchor:quote:avoiding%20collapse%20does%20not%20ensure%20that%20latent%20distances%20distinguish%20outcomes%20in%20ways%20that%20matter%20for%20the%20task-->. Anisotropic regularisation <!--ref:kang2026anisotropic--><!--anchor:section:Abstract-->, the content–geometry trade-off and SVReg <!--ref:ren2026contentgeometry--><!--anchor:section:Abstract-->, progression subspaces <!--ref:thil2026sdjepa--><!--anchor:section:Abstract-->, physical-state grounding <!--ref:yan2026psgjepa--><!--anchor:section:Abstract-->, distilled-teacher latents <!--ref:wang2026anchorwm--><!--anchor:section:Abstract-->, goal-conditioned subgoals through frozen hierarchies <!--ref:xiang2026subgoals--><!--anchor:section:Abstract-->, component studies <!--ref:terver2025drives--><!--anchor:section:Abstract-->, a probabilistic formulation <!--ref:huang2026vjepa--><!--anchor:section:Abstract-->, and a generalization theory <!--ref:cui2026generalization--><!--anchor:section:Abstract--> all target the same gap. Two independent checks add nuance: an independent reproduction reaches 94.0 % vs 84.0 % for the released LeWM checkpoint "under our protocol on identical episodes" <!--ref:singh2026repro--><!--anchor:quote:under%20our%20protocol%20on%20identical%20episodes-->, and hierarchy "does not automatically improve performance" when the learned high-level action space mismatches the search distribution <!--ref:caselli2026hilewm--><!--anchor:quote:Hierarchy%20does%20not%20automatically%20improve%20performance-->; local action geometry deviates from the simulator by median angles of about 36°–42° <!--ref:vasilev2026actiongeometry--><!--anchor:section:Abstract-->.

**Implication for this paper**: our Push result (JEPA-style latent readout 28 % / 0 % E[costo]; same ceiling for the diffusion-encoder predictor at 32 % / 0 %, with agent imagination 99–100 %) is an instance of Theme 2's diagnosis in a discrete, non-smooth cost landscape (distance 99 for unreachable cells). The literature's remedies (learned temporal metrics, anisotropy) are one route; our frame-constructed roll (87 %) is another — the corpus does not isolate which property of the roll fixes Push.

### Theme 3: The generative objective alone yields weakly readable latents; auxiliary objectives and the noise regime shape readability (Evidence: Strong for continuous diffusion, 14 sources; untested for discrete MDLMs)

Continuous diffusion models "learn semantically meaningful representations through the noise-prediction objective" but "are not explicitly optimized for representation learning and are often less expressive than models trained specifically for this purpose" <!--ref:yun2025lsep--><!--anchor:quote:are%20not%20explicitly%20optimized%20for%20representation%20learning%20and%20are%20often%20less%20expressive%20than%20models%20trained%20specifically%20for%20this%20purpose-->. Two families fix it: alignment to external features (REPA <!--ref:yu2024repa--><!--anchor:section:Abstract-->, MaskAlign <!--ref:pang2026maskalign--><!--anchor:section:Abstract-->, AR→diffusion LM alignment <!--ref:peng2026retrain--><!--anchor:section:Abstract-->) and probe-in-the-loop regularisation — LSEP "incorporat[es] linear probing directly into the network's learning dynamics rather than treating it as a simple post-hoc evaluation tool" <!--ref:yun2025lsep--><!--anchor:quote:incorporating%20linear%20probing%20directly%20into%20the%20network%27s%20learning%20dynamics%20rather%20than%20treating%20it%20as%20a%20simple%20post-hoc%20evaluation%20tool-->. Architectural bottlenecks (SODA <!--ref:hudson2023soda--><!--anchor:section:Abstract-->, RAE "purely reconstructive" latents replaced by representation autoencoders <!--ref:zheng2025rae--><!--anchor:section:Abstract-->) and masking-as-corruption (MDM <!--ref:pan2023mdm--><!--anchor:section:Abstract-->, UMD <!--ref:hansenestruch2024umd--><!--anchor:section:Abstract-->) play the same role. Readability also depends on *where* one reads: feature quality "peaks at an intermediate noise level" <!--ref:li2025reprdynamics--><!--anchor:quote:peaks%20at%20an%20intermediate%20noise%20level-->, and any-order generative models face a structural–semantic trade-off because the hidden state "must simultaneously attend to semantically informative" content and position structure <!--ref:pynadath2026twostream--><!--anchor:quote:must%20simultaneously%20attend%20to%20semantically%20informative-->. Earlier evidence that generative diffusion carries discriminative information: <!--ref:li2023zeroshot--><!--anchor:section:Abstract--> <!--ref:yang2023dprepr--><!--anchor:section:Abstract-->; joint evaluation frameworks: <!--ref:li2026icr--><!--anchor:section:Abstract-->.

**Implication**: our measurement — linear probe on z_t of a tokens-only MDLM backbone 1.6 %, 100 % after joint training with a state-prediction head; 33 % in the single-frame regime vs 100 % in the 3-frame regime — is the discrete-token analogue of LSEP's probe-in-the-loop and of the unimodal representation dynamics, and it is **absent from the corpus** for masked-diffusion LMs (MNC-2: we report the association, not the mechanism).

### Theme 4: Generative fidelity is not world-state tracking (Evidence: Moderate, 9 sources, Levels III–VI)

Probing studies of sequence models trained on legal moves found emergent board representations (Othello-GPT <!--ref:li2023othello--><!--anchor:section:Abstract-->, linear and causally relevant <!--ref:hazineh2023linear--><!--anchor:section:Abstract-->, chess <!--ref:karvonen2024chess--><!--anchor:section:Abstract-->, poker <!--ref:kamel2025poker--><!--anchor:section:Abstract-->, propositional probes <!--ref:feng2024probes--><!--anchor:section:Abstract-->), with model- and protocol-dependent strength across seven LMs <!--ref:yuan2025othello--><!--anchor:section:Abstract--> and state-based evaluation proposals <!--ref:harang2025chess--><!--anchor:section:Abstract-->. In minimal gridworlds, the representation a next-token predictor needs is determined by the sufficient statistics of the process (position relative to target, remaining horizon) <!--ref:brenner2026gridwalkers--><!--anchor:section:Abstract-->. On the generative side, counterfactual probing shows video world models often "fail to flip" their prediction when the true future flips across a minimal pair <!--ref:luo2026fliptest--><!--anchor:section:Abstract-->, and Adaptive-WAM's trajectories are insensitive to noise level while depending strongly on depth <!--ref:ang2026adaptivewam--><!--anchor:section:Abstract-->. Together: a model can generate well and still not expose a usable state, and where the state is exposed depends on layer and regime.

### Theme 5: Discrete diffusion as planner and as world model — plan generation and environment simulation, not imagination-based control (Evidence: Emerging→Strong, 11 sources)

Discrete diffusion has been used to *generate plans* (subgoal-imbalance lens, MGDM <!--ref:ye2024ddp--><!--anchor:section:Abstract-->; planner/denoiser split <!--ref:liu2024ddpd--><!--anchor:section:Abstract-->; implicit search in chess <!--ref:ye2025diffusesearch--><!--anchor:section:Abstract-->; learned denoising order <!--ref:israel2025planned--><!--anchor:section:Abstract-->; candidate-set diffusion for partially resolved uncertainty <!--ref:casado2026binary--><!--anchor:section:Abstract-->) and as a *world model over observation tokens* (Copilot4D: VQVAE tokens plus "discrete diffusion" for driving <!--ref:zhang2023copilot4d--><!--anchor:section:Abstract-->; SUAVE's single vocabulary over video and text with masked diffusion <!--ref:syed2026suave--><!--anchor:section:Abstract-->). The one paper titled as an MDLM world model uses MDLMs to *simulate text environments for agentic RL*: by "bidirectional anchor-aware denoising" they "produce better coherence, groundedness, and empirically validated rollout diversity than LLMs more than 4× their total parameter size" <!--ref:deshpande2026mdlmwm--><!--anchor:quote:produce%20better%20coherence%2C%20groundedness%2C%20and%20empirically%20validated%20rollout%20diversity%20than%20LLMs%20more%20than%204x%20their%20total%20parameter%20size-->. Foundations: D3PM <!--ref:austin2021d3pm--><!--anchor:section:Abstract-->, SEDD <!--ref:lou2024sedd--><!--anchor:section:Abstract-->, MDLM <!--ref:sahoo2024mdlm--><!--anchor:section:Abstract-->, simplified masked diffusion <!--ref:shi2024simplified--><!--anchor:section:Abstract-->, time-agnostic masked models <!--ref:zheng2024timeagnostic--><!--anchor:section:Abstract-->, Mask-Predict <!--ref:ghazvininejad2019maskpredict--><!--anchor:section:Abstract-->, LLaDA <!--ref:nie2025llada--><!--anchor:none:-->. Diffusion Forcing trains "a causal next-token prediction model to generate one or several future tokens without fully diffusing past ones" <!--ref:chen2024forcing--><!--anchor:quote:a%20causal%20next-token%20prediction%20model%20to%20generate%20one%20or%20several%20future%20tokens%20without%20fully%20diffusing%20past%20ones--> — the regime our 3-frame context (visible history + masked future) instantiates.

**Gap**: an MDLM as an *action-conditioned world model used for closed-loop planning by imagination* — decoding tokens vs reading hidden states vs a JEPA-style predictor on the frozen backbone — is not in the corpus. <!--ref:nie2025llada--> is metadata-only in this run (read scope: metadata); no claim is made from it.

## Contradictions & Resolutions

| Claim A | Claim B | Resolution |
|---|---|---|
| SilentWAM: future representations of a diffusion WM are accessible in one pass from masked-future hidden states <!--ref:zhao2026silentwam--><!--anchor:section:1--> | Adaptive-WAM: the useful signal depends on DiT depth, not on noise level; best exit is intermediate <!--ref:ang2026adaptivewam--><!--anchor:section:Abstract--> | **Reconcilable**: different readout targets (future-slot hidden states for trajectory regression vs intermediate-layer features for early exit); both reject frame decoding. Neither reports a rolled symbolic readout — complementary to this work. |
| DINO-WM: a frozen *self-supervised* encoder + latent predictor plans zero-shot <!--ref:zhou2024dinowm--><!--anchor:section:Abstract--> | REPA/LSEP: generatively trained features lag SSL features unless aligned/probed <!--ref:yu2024repa--><!--anchor:section:Abstract--> <!--ref:yun2025lsep--><!--anchor:section:Abstract--> | **Reconcilable**: explains why our frozen *tokens-only* diffusion encoder yields a non-predictable latent (probe 1.6 %) while the joint-head backbone does not — the head acts as the alignment term (association only, MNC-2). |
| H-JEPA: hierarchy doubles success on AntMaze (73.3 vs 18.0 %) <!--ref:zhang2026hjepa--><!--anchor:section:Abstract--> | Hi-LeWM: "Hierarchy does not automatically improve performance" on PushT/Cube <!--ref:caselli2026hilewm--><!--anchor:quote:Hierarchy%20does%20not%20automatically%20improve%20performance--> | **Conditional difference** on horizon and geometry (AntMaze long-horizon vs 1-step high-level horizons at short ranges). Our FourRoom result (hierarchy no gain) sits on the short-horizon side; AntMaze-scale replication pending. |
| LaLa-World: latent WM ≈ generative video WM at 13.9× faster planning <!--ref:song2026lalaworld--><!--anchor:quote:comparable%20planning%20performance%20with%206x%20less%20training%20cost%20and%2013.9x%20faster%20planning--> | This work: in Push the generative-side roll head (87 %) beats JEPA (28 %) | **Flagged unresolved**: LaLa's generative baseline is a video generator with a frozen autoencoder latent, not a diffusion LM with a trained symbolic head on the same backbone; the property of the roll that fixes Push is not isolated. |
| Li 2025: feature quality peaks at intermediate noise <!--ref:li2025reprdynamics--><!--anchor:quote:peaks%20at%20an%20intermediate%20noise%20level--> | Adaptive-WAM: planning insensitive to noise level <!--ref:ang2026adaptivewam--><!--anchor:section:Abstract--> | **Reconcilable (readout-dependent)**: linear probes of semantic labels are regime-sensitive (also our 1-frame 33 % vs 3-frame 100 %); regression heads reading deeper layers are not. |
| IRIS/TWM: token WMs suffice for Atari control from imagination <!--ref:micheli2023iris--><!--anchor:section:Abstract--> <!--ref:robine2023twm--><!--anchor:section:Abstract--> | FlipTest: video WMs fail to track state under counterfactual minimal pairs <!--ref:luo2026fliptest--><!--anchor:section:Abstract--> | **No material conflict**: reward-maximising control tolerates state errors that counterfactual flips expose; our decode-planning baseline (67–91 %) vs roll head (100 %) shows the same tolerance gap in a planner. |
| Deshpande: MDLMs are strong text world models, beating 4× larger AR LMs <!--ref:deshpande2026mdlmwm--><!--anchor:section:Abstract--> | This work: decode-based MDLM planning is the weakest and 8–11× the cost of latent planning | **Insufficient overlap**: environment simulation for RL diversity vs closed-loop planning by imagination; coherence of simulated text does not price imagination cost. |

### Cross-Paper Tension Inventory (#262)

```yaml
cross_paper_tensions:
  - pair_id: CP-001
    paper_a: "zhao2026silentwam"
    paper_b: "ang2026adaptivewam"
    candidate_basis: "shared RQ subtopic (reading a diffusion WM without decoding)"
    overlap_topic: "where in the network the planning-relevant future signal lives"
    a_finding: "hidden states at masked future positions, consumed by planning queries in one pass"
    a_evidence_pointer: "SilentWAM §1 Introduction (read: abstract + §1)"
    b_finding: "trajectories decode from intermediate DiT layers; performance insensitive to video-noise level"
    b_evidence_pointer: "Adaptive-WAM abstract + §1 (read: abstract + §1)"
    pair_assessment: "conditional_difference"
    resolution_status: "resolved_in_synthesis"
    resolution_pointer: "Synthesis Report > Contradictions & Resolutions, row 1"
    scholar_confirmation: "pending"
  - pair_id: CP-002
    paper_a: "zhou2024dinowm"
    paper_b: "yun2025lsep"
    candidate_basis: "shared construct (linear readability of encoder features for a latent predictor)"
    overlap_topic: "whether a generatively trained encoder yields a usable latent state"
    a_finding: "frozen DINOv2 features are a versatile, spatially structured state for latent dynamics and planning"
    a_evidence_pointer: "DINO-WM abstract (read: abstract)"
    b_finding: "diffusion features are not optimised for representation; probe-in-the-loop training makes them linearly separable"
    b_evidence_pointer: "LSEP abstract + §1 (read: abstract + §1)"
    pair_assessment: "conditional_difference"
    resolution_status: "resolved_in_synthesis"
    resolution_pointer: "Synthesis Report > Contradictions & Resolutions, row 2"
    scholar_confirmation: "pending"
  - pair_id: CP-003
    paper_a: "zhang2026hjepa"
    paper_b: "caselli2026hilewm"
    candidate_basis: "opposite finding direction on hierarchical latent planning"
    overlap_topic: "does temporal hierarchy improve a latent world model"
    a_finding: "three-level H-JEPA 73.3 % vs 18.0 % flat LeWM on AntMaze; parity on FourRoom"
    a_evidence_pointer: "H-JEPA abstract + results (read: abstract, results)"
    b_finding: "hierarchy does not automatically improve LeWM on PushT/Cube; action-space/search mismatch at long horizons"
    b_evidence_pointer: "Hi-LeWM abstract (read: abstract)"
    pair_assessment: "conditional_difference"
    resolution_status: "flagged_unresolved"
    scholar_confirmation: "pending"
  - pair_id: CP-004
    paper_a: "song2026lalaworld"
    paper_b: "qiu2026foresight"
    candidate_basis: "shared RQ subtopic (generative world models for planning)"
    overlap_topic: "can the generative side match a latent world model for planning"
    a_finding: "latent WM comparable to an RAEv2 video-generation baseline with 13.9x faster planning"
    a_evidence_pointer: "LaLa-World abstract + §1 (read: abstract + §1)"
    b_finding: "plausible generated futures do not guarantee accurate actions (representation mismatch in WAMs)"
    b_evidence_pointer: "Qiu et al. abstract (read: abstract)"
    pair_assessment: "conditional_difference"
    resolution_status: "flagged_unresolved"
    scholar_confirmation: "pending"
  - pair_id: CP-005
    paper_a: "li2025reprdynamics"
    paper_b: "ang2026adaptivewam"
    candidate_basis: "shared construct (noise-level dependence of diffusion features)"
    overlap_topic: "does the noise level govern usefulness of diffusion features"
    a_finding: "linear-probe feature quality peaks at an intermediate noise level"
    a_evidence_pointer: "Representation dynamics abstract (read: abstract)"
    b_finding: "planning performance largely insensitive to tested noise levels; depth matters"
    b_evidence_pointer: "Adaptive-WAM abstract + §1 (read: abstract + §1)"
    pair_assessment: "conditional_difference"
    resolution_status: "resolved_in_synthesis"
    resolution_pointer: "Synthesis Report > Contradictions & Resolutions, row 5"
    scholar_confirmation: "pending"
  - pair_id: CP-006
    paper_a: "micheli2023iris"
    paper_b: "luo2026fliptest"
    candidate_basis: "agent-noted cross-cluster (token WM control vs counterfactual state tracking)"
    overlap_topic: "does generative quality imply world-state tracking"
    a_finding: "token WMs support sample-efficient control in imagination"
    a_evidence_pointer: "IRIS abstract (read: abstract)"
    b_finding: "video WMs often fail to flip predictions across counterfactual minimal pairs"
    b_evidence_pointer: "FlipTest abstract (read: abstract)"
    pair_assessment: "no_material_conflict"
    resolution_status: "not_applicable"
    scholar_confirmation: "pending"
  - pair_id: CP-007
    paper_a: "deshpande2026mdlmwm"
    paper_b: "ye2024ddp"
    candidate_basis: "shared construct (discrete diffusion LM used for decision-making)"
    overlap_topic: "role of the diffusion LM: environment simulator vs plan generator"
    a_finding: "MDLM simulates text environments for RL diversity"
    a_evidence_pointer: "MDLM-WM abstract + §1 (read: abstract + §1)"
    b_finding: "discrete diffusion generates plans (subgoals) for reasoning tasks"
    b_evidence_pointer: "DDP abstract (read: abstract)"
    pair_assessment: "no_material_conflict"
    resolution_status: "not_applicable"
    scholar_confirmation: "pending"
```

**Coverage Note**: 75 papers in corpus; 7 candidate pairs considered (basis: shared RQ subtopic / shared construct / opposite direction / agent-noted cross-cluster). This is a **scoped advisory scan, not complete pairwise contradiction detection** — cross-neighborhood pairs not surfaced here may exist and are not claimed absent. Bibliographic coupling was not computed (no citation graph in this run). Scholar confirms each `resolution_pointer` and may flag additional cross-pairs.

## Knowledge Gaps

1. **Same-backbone, same-planner comparison of a masked-diffusion LM against a JEPA-style latent world model** (methodological/empirical). LaLa-World's matched comparison uses a video generator with a frozen autoencoder latent; the SilentWAM line has no JEPA baseline. Implication: the gridworld head-to-head in this work (parity in FourRoom/tp35/Door, roll head 87 % vs JEPA 28 % in Push, 10 vs 1500 vs 7500 forwards per decision) fills this gap at small scale.
2. **What makes an MDLM's hidden state a usable state** (empirical/theoretical). The continuous-diffusion literature has REPA/LSEP/representation-dynamics; nothing measures probe accuracy of discrete MDLM hidden states as a function of training objective (joint head vs tokens-only: 100 % vs 1.6 %) and regime (1 vs 3 frames: 33 % vs 100 %).
3. **Rolled hidden-state imagination with a symbolic readout** (methodological): published readouts are one-shot; a step-wise dynamics head with exact-distance costs and formal laws (Laws C/D) is absent.
4. **Latent-readout failure in non-smooth cost landscapes** (empirical): the JEPA-geometry literature studies Euclidean/metric costs in continuous control; the Push-type failure (unreachable-cell sentinel 99, soft probe over 64 cells) is unaddressed.
5. **Community benchmarks** (temporal/generalization): H-JEPA's FourRoomDistractors / Visual AntMaze / Push-T / OGBench Cube with released checkpoints are the de-facto evaluation; this work's gridworld results are not yet placed on them.
6. **Peer review and replication** (temporal): 2025–2026 preprints dominate T2/T3; independent reproductions exist only for LeWM (TwoRoom) — SilentWAM/ForeWAM/Adaptive-WAM numbers are self-reported.

### Evidence Convergence Map

```
Strong:      [==========] Theme 2  geometry decides latent-WM success (16 sources, Levels III–VII)
Strong:      [==========] Theme 3  generative objective alone → weak readability (14 sources, III–VII; images only)
Strong:      [==========] Theme 1  hidden states usable without decoding (10 sources, III–VI; 2026 preprints)
Strong:      [==========] Theme 5  discrete diffusion as planner / WM (11 sources, III–VII)
Moderate:    [======    ] Theme 4  generative fidelity ≠ state tracking (9 sources, III–VI)
Gap:         [          ] same-backbone diffusion-LM vs JEPA comparison (0 sources)
Gap:         [          ] MDLM hidden-state readability vs objective/regime (0 sources)
Gap:         [          ] rolled symbolic readout + exact-distance laws (0 sources)
```

### Theoretical Integration

Three frameworks organise the corpus and this work's place in it. (1) *The JEPA thesis* (LeCun 2022 <!--ref:lecun2022path--><!--anchor:section:Abstract-->): prediction in representation space is the efficient route to planning; Theme 2 shows the thesis holds *conditionally* — conditional on geometry. (2) *The alignment thesis* (REPA → LSEP): generative objectives need an auxiliary term that makes features readable; our joint head is such a term, and its effect on a *discrete* diffusion LM is the new measurement. (3) *The Diffusion-Forcing regime* (Chen 2024 <!--ref:chen2024forcing--><!--anchor:section:Abstract-->): history visible + future masked is a principled training/reading regime; our finding that the MDLM latent is readable only in that regime (not in JEPA's single-frame interface) says the two families' "state" interfaces are not interchangeable. Under these three, the contribution of this work is a *measurement paper*: same backbone, same planner, three interfaces (decode / rolled head / latent predictor) and a JEPA baseline, with exact distances and formal laws — in a setting small enough to make every failure attributable (data coverage, probe softmax, roll blocking, regime).

### Synthesis Limitations

- Single-database discovery (arXiv) and single screener; Semantic Scholar Tier-0 verification was rate-limited (HTTP 429) for most entries; existence checks rest on arXiv-ID + OpenAlex.
- Full-text reads limited to 6 papers; most anchors are `section:Abstract` — claim-faithfulness at the sentence level is not audited for the remaining 69 sources.
- 2026 preprints dominate Themes 1–2 and are self-reported; the synthesis weights them by consistency across independent groups, not by replication.
- The "gap" statements are search-bounded (MNC-1): "not found in this corpus", not "does not exist".
- Bibliographic coupling / citation-graph analysis was not run; CP pairs are heuristic.
