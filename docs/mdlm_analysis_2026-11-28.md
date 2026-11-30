# MDLM: análisis, conclusión y criterio crítico de la arquitectura

Fecha: 2026-11-28 · Autor: DeepHarness · Base: mediciones propias en `docs/audit_2026-11-27.md`, `results/`, `eval/reports/`
Repo: `latent-space-language-diffusion-model` (GitHub schwabauerbriantomas-gif) · Hardware: RTX 3090 (WSL2, 12 GB RAM)

---

## 1. Resultados (todo medido, nada estimado)

### 1.1 Texto web (Ultra-FineWeb, 135,9M tokens, held-out v4, protocolo comparable con el publicado)

| Run (20K pasos = 327,7M tokens) | CE@0.5 (PPL) | gen-PPL ratio gpt2 / pythia | CoLA | `<eos>` |
|---|---|---|---|---|
| v4.1 publicado (183M) | 3,991 (54,1) | 3,80 / 4,45 | 0,427 | 0/100 |
| R2 solo datos intra-doc | **3,604 (36,7)** | 1,88 / 2,15 | 0,495 | 0/100 |
| R3 solo receta (u uniforme, dropout 0) | 3,651 (38,5) | 2,08 / 2,36 | 0,503 | 0/100 |
| R1 datos + receta + specials enmascarables | 3,725 (41,5) | 2,15 / 2,42 | 0,491 | 0/100 |

Texto: ensalada con gramática local en los cuatro. Un −10 % de CE con la mitad de ratio en los jueces **no cambia el régimen**: a 327M tokens de web no hay receta que dé coherencia.

### 1.2 TinyStories (543M tokens, valid oficial, mismo presupuesto para ambos)

| 20K pasos = 655M tokens | MDLM 29M | AR 27M | cuentos reales |
|---|---|---|---|
| CE en valid | 1,468 @ t=0,5 · ELBO_hat 2,13 | **1,169** (next-token) | — |
| gen-PPL ratio gpt2-large / pythia-1.4b | 1,83 / 1,99 | **0,70 / 0,74** | 1,00 / 1,00 |
| CoLA | 0,753 | **0,844** | 0,830 |
| rep-2 / distinct-2 | 0,075 / 0,925 | 0,105 / 0,895 | 0,095 / 0,905 |
| cuentos con `<eos>` | **58/60** | 40/60 (tope de 200 tokens) | — |
| palabras de media | 63 | 142 | — |
| tiempo de entrenamiento | 37 min | 61 min | — |

### 1.3 Bugs encontrados y corregidos (efectos medidos)

| Bug | Evidencia | Fix | Efecto |
|---|---|---|---|
| `<eos>` nunca era objetivo | 0/144 top-1, −log p 10,7 | `[bos]…[eos]` por documento + PAD como `<mask>` de entrada | `<eos>` 58/60 en TinyStories |
| Loss re-ponderada (u logit-normal, P(u>0,9)=1,4 %) llamada "ELBO" | curva CE-vs-u sub-entrenada en u alto; el experimento que "descartó el ELBO" comparaba media vs suma ponderada | u uniforme (`--t-dist uniform`) | CE −8,5 % solo (R3) |
| Schedule del sampler guiado dejaba ~35 % de posiciones en `<mask>` | 64 pasos llenaban 64 de 98; 45 palabras en vez de ~98 tokens | coseno acumulada + llenado final | 0 máscaras restantes (test CPU) |
| Guidance del paquete HF empeora | ratio 2,88/3,58 → 6,39/7,43 con guidance | documentado; default off | — |
| `hf_model_v4/inference_v4.py` era más viejo que HEAD | diff no vacío | sincronizado (subida al Hub pendiente de OK) | — |

---

## 2. Conclusión

1. **El proyecto tenía bugs reales y están corregidos**; los fixes tienen efecto medido (terminación, −10 % CE, sampler completo). Eso era la parte "auditable" y está cerrada.
2. **Sobre texto web, el techo no es la receta sino el presupuesto**: 327M tokens para 183M parámetros (≈0,1× Chinchilla). Ni R2 ni R3 cambiaron el texto.
3. **Sobre TinyStories el MDLM deja de ser una patata** (cuentos reconocibles, 58/60 terminan) **pero pierde claro contra el AR a igual presupuesto**: ratio 0,70 vs 1,83, CoLA 0,844 vs 0,753, 2,3× más corto y con errores gramaticales. La intuición de Brian ("el problema no es solo el corpus") queda confirmada.
4. **La brecha es consistente con la literatura, no una anomalía de este repo.** En el paper de MDLM (Sahoo et al., NeurIPS 2024): en OpenWebText, 137M parámetros y **262B tokens**, MDLM ≤23,21 PPL vs AR 17,54 (**+32 %**), y el AR fue entrenado con la **mitad** de pasos para igualar tokens vistos; en LM1B (110M, 33B tokens) queda a +14 %. Este proyecto está **400× por debajo** en tokens (0,33-0,66B) y mide una brecha mucho mayor (PPL 8,4 vs 3,2 en la cantidad comparable, +163 %), que es lo que cabe esperar a esa escala.
5. **Criterio**: para un modelo que hable, el camino es el AR (ya entrenado: `checkpoints/ts_ar_best.pt`, 61 min de 3090) o el loop de Karpathy sobre él. El MDLM solo se justifica como línea de investigación en difusión enmascarada, en el régimen de decenas/cientos de miles de millones de tokens donde el propio paper lo pone a 15-30 % del AR — nunca a 0,3B tokens.

---

## 3. Criterio crítico de la arquitectura MDLM (la de este repo)

### 3.1 El acondicionamiento temporal no se ganó sus parámetros (medido hoy)

Test: CE con el 50 % enmascarado, mintiendo sobre `t` al modelo (`scratch/t_cond_test.py`):

| `t` reportado | ts_mdlm 29M (CE) | v4.1 183M (CE) |
|---|---|---|
| 0,05 | 1,429 | 4,060 |
| 0,2 | 1,431 | 4,059 |
| **0,5 (verdadero)** | **1,468** | **4,058** |
| 0,8 | 1,633 | 4,066 |
| 0,95 | 1,960 | 4,080 |
| aleatorio por muestra | 1,554 | 4,058 |

- **v4.1 (183M) ignora el tiempo**: decirle que hay 5 % o 95 % de máscaras cambia la CE 0,022 nats (0,5 %). El camino temporal (embedding de t → AdaLN) es peso muerto: ≈13 % de los parámetros (2,1M por capa de 14,7M + 2,1M del MLP de t).
- **ts_mdlm (29M) usa `t`, pero al revés**: reportar *menos* máscaras de las que hay **mejora** la CE (1,429 vs 1,468). Aprendió "`t` → nivel de entropía", no "`t` → cuánto inferir del contexto". El 31 % de sus parámetros va al AdaLN (1,05M de 3,28M por capa).

Esto es exactamente lo que predice Zheng et al. (ICLR 2025, *Masked Diffusion Models are Secretly Time-Agnostic Masked Models*, arXiv 2409.02908): el entrenamiento y el muestreo de los MDM son libres de la variable temporal en teoría; el transformer puede contar las máscaras por sí mismo. Consecuencia práctica: **quitar el AdaLN temporal y gastar esos parámetros en capas** es la modificación arquitectónica con mejor relación costo/beneficio; la implementación del paper (MosaicBERT, sin AdaLN) ya lo hace así.

Confianza: alta en la medición; media-alta en la interpretación (alternativa: el modelo infiere `t` del patrón de máscaras — eso también lo hace redundante).

```
bloque 29M (d=512, d_ff=768)            params   % del bloque
atención q,k,v,o    4·d²                 1,05M      32 %
SwiGLU gate/up/down 3·d·d_ff            1,18M      36 %
AdaLN  t → 6·d     2048×512             1,05M      32 %   ← tiempo: redundante (§3.1)
```

### 3.2 La mitad de la señal supervisada por paso
Con u ~ U(0,1), E[u] = 0,5: en cada paso sólo la mitad de los tokens son objetivo; en el AR lo son todos. A igualdad de cómputo, el MDLM recibe **la mitad de los targets**. El paper lo compensa dándole a MDLM el doble de pasos que al AR. En este proyecto nunca hubo una compensación ni una comparación a igual presupuesto: el control AR previo del repo (199M, PPL 18 en web) había visto ~30× más tokens que el MDLM publicado.

### 3.3 Una clase de función más difícil con menos información
El AR aprende n condicionales p(x_i | x_<i). El MDLM pide **p(x_i | cualquier subconjunto)** — 2ⁿ contextos — y el único resumen explícito que recibe es *cuántos* tokens faltan, no *cuáles* (eso debe deducirlo del patrón). Con un modelo que además ignora `t` (§3.1), la calibración por paso es imposible: la confianza del sampler no refleja la incertidumbre real. Por eso la "corrección teórica" del sampler (confianza = p(token muestreado), como MDLM/LLaDA) **colapsó en repetición** sobre v4.1 (rep-2 0,52 vs 0,08) y el ranking por max-prob — estadística distinta, rompe-bucles por accidente — funciona mejor. Síntoma de descalibración, no un bug del sampler.

### 3.4 El sampler compromete ruido temprano e irreversible
La programación cosenoida asigna ~la mitad de los commits al primer tercio de los pasos, cuando la CE es de 4-7 nats (u ≥ 0,7 en las curvas medidas). Esos tokens se eligen **en paralelo sin condicionarse entre sí** y nunca se re-enmascaran: "the red ball saw a ball. a ball was near the ball". El drift es idéntico con datos intra-doc y cross-doc (−0,106 vs −0,107): el defecto es estructural. El AR no lo tiene porque cada token ve todos los anteriores.

### 3.5 El costo de inferencia no lo paga el paralelismo
128 pasadas completas sobre 256 tokens (3 s por cuento) contra 142 tokens autoregresivos **sin KV cache** (5,7 s); con cache el AR es un orden de magnitud más barato. A este tamaño "difusión = más rápido" no se cumple; el first-hitting sampler de Zheng et al. (20×) es la respuesta conocida si se insiste.

### 3.6 Decisiones de diseño del v4 (183M) que limitan por sí solas
- Contexto 128 (~100 palabras): el modelo no puede ver estructura de documento aunque el dato la tenga; por eso el empaquetado intra-doc bajó el CE 10 % pero no movió el drift.
- 10 capas × 1024: ancho y chato, con ~13 % del presupuesto en el camino temporal.
- Vocabulario BPE 10K entrenado en web: sobre TinyStories partía palabras comunes; el tokenizador propio de 4K dio palabras enteras (13 tokens para "Once upon a time, there was a little girl named Lily.").

### 3.7 Lo que NO es culpa de la arquitectura
Los cuatro bugs de §1.3 son de implementación. Corregidos, el modelo hace lo que la arquitectura permite a su escala: terminación aprendida, cuentos reconocibles en 37 minutos. La comparación justa no es "MDLM roto vs AR", es "MDLM correcto vs AR a 0,65B tokens": y ahí pierde 2,6× en ratio de jueces.

### 3.8 Si se insistiera con el MDLM, qué haría (en orden)
1. **Escala primero**: ≥10B tokens con 183M+ (el paper necesita 33-262B para su +14-32 %). En la 3090 son días por run; no hay atajo.
2. **Quitar el AdaLN temporal** (MDLT) y reasignar a capas; medir el delta con el mismo test de §3.1.
3. **Sampler con re-enmascarado** (estilo LLaDA) o first-hitting, en vez de commits irreversibles.
4. **Contexto 512-1024** y tokenizador por corpus.
5. Mantener los fixes de datos (EOS real, PAD como `<mask>`).

Expectativa honesta: acercarse al +15-30 % de PPL del paper respecto del AR, **no** igualarlo a esta escala.

### 3.9 Niveles de confianza
- Altos: todas las cifras (recibos en el repo).
- Medios: la lectura del test de `t` (§3.1) y la atribución del colapso del sampler a descalibración (§3.3).
- La cita del paper de MDLM: tablas 1-2 del PDF de NeurIPS 2024 (PPL OWT 23,21 vs 17,54 con 262B tokens; AR con la mitad de pasos). La de Zheng et al.: arXiv 2409.02908 (ICLR 2025).

---

## 4. Dónde sí destaca la difusión enmascarada (con referencias verificadas 28-nov-2026)

| Aplicación | Evidencia | Por qué le sirve el paradigma |
|---|---|---|
| **Planificación / satisfacción de restricciones** | Dream 7B (arXiv 2508.15487, 0,6T tokens): Sudoku **81,0 vs 21,0** de Qwen2.5-7B (18T tokens), Countdown 16,0 vs 6,2, trip planning 17,8 vs 3,6 | generar en cualquier orden permite llenar primero las casillas fáciles y usarlas para acotar las difíciles; el AR se compromete de izquierda a derecha |
| **Infilling / edición con contexto bilateral** | EvoDiff (proteínas: IDR inpainting, motif scaffolding); Muse (imagen, ICML 2023); fill-in-the-middle en código | las posiciones fijas se dejan desenmascaradas y el modelo completa el resto con ambos lados a la vista |
| **Control con restricciones duras sin reentrenar** | línea "plug-and-play controllable generation for discrete masked models" | las restricciones se imponen manteniendo tokens fijos; sin logit-bias ni heads nuevos |
| **Acelerador *lossless* de LLMs autoregresivos (borrador)** | SpecDiff (2408.05636) hasta 7,2×; FailFast (2512.20573) 1,9-4,9× sobre vanilla y 1,7× sobre EAGLE-3; Uno (2609.04010, Harvard): 1,6× a batch alto, 2,5× a batch 1, más rápido que el speculative decoding estándar en todo rango | el modelo de difusión propone un bloque en paralelo; el AR verifica en una pasada y conserva su distribución exacta |
| **Throughput a escala 7-8B** | D2F-Dream-Base-7B (ICLR 2026) hasta 2,5× más rápido que LLaMA3-8B-Instruct en GSM8K con score igual o mejor | a ese tamaño el AR está limitado por ancho de banda de pesos; el dLLM produce ~n/2 tokens por pasada |
| **Proteínas y moléculas** | EvoDiff (OADM enmascarado + D3PM; incondicional, scaffolding de motivos, condicionado a MSA, inpainting de IDR); GenMol (2025): difusión enmascarada sobre secuencias SAFE con re-enmascarado de fragmentos para optimización molecular; DiGress (2023) sobre grafos | son secuencias/grafos discretos con restricciones; el orden no es natural y las condiciones son posiciones fijas |

Lo que la tabla dice del **repo**: ninguna de esas ventajas sale con el sampler actual (commits irreversibles, sin re-enmascarado, sin bloques semi-autoregresivos) ni a 0,3-0,7B tokens. Dream y LLaDA las obtienen con 0,6-2,3T tokens y samplers tipo LLaDA. Es decir: la arquitectura tiene nichos reales; este proyecto no está en ninguno de ellos todavía.

Lo que **no** es su terreno: prosa abierta (§1.2), PPL como modelo del lenguaje (paper: +14-32 % con 33-262B tokens), MMLU/conocimiento (Dream 69,5 vs Qwen2.5 71,9 con 30× menos tokens — meritorio, pero no ventaja), y cualquier régimen de pocos tokens.

---

## 5. Loop-breaking del AR y guidance sobre el MDLM (medido, 28-nov)

Modelo: `ts_mdlm` 29M; 60 prompts de `eval/prompts_stories.jsonl`; semilla 42; 128 pasos; T0,7. Recibos: `results/ab_loops.json`, `scripts/ab_loops.py`, sampler `src/sampler_v6.py`. (El "guidance" original de `inference_v4.py` —`use_guidance=True` por defecto— era exactamente el paquete de penalizaciones AR: frequency 0,4 + repetition 1,3 + no-repeat-bigram; en la auditoría web ya había empeorado los jueces 2,88/3,58 → 6,39/7,43.)

| config | ratio gpt2 | CoLA | rep-2 | palabras | `<eos>` | s/cuento |
|---|---|---|---|---|---|---|
| base (v5) | **1,83** | **0,753** | 0,098 | 63 | 58 | 3,1 |
| rep-penalty 1,3 (Keskar) | 3,47 | 0,680 | 0,108 | 63 | 60 | 3,1 |
| no-repeat-trigrama bilateral | 2,12 | 0,738 | 0,062 | 73 | 57 | 3,4 |
| rep + trigrama | 4,62 | 0,640 | 0,075 | 78 | 58 | 3,2 |
| remasking de 5-gramas repetidos | 1,93 | 0,750 | 0,081 | 64 | 59 | 3,8 |
| todo junto | 3,71 | 0,660 | 0,008 | 65 | 60 | 4,9 |
| CFG w=1,5 (LLaDA-style, 2 pasadas) | 1,80 | 0,730 | 0,096 | 77 | 55 | 7,9 |
| CFG w=2,0 | 2,08 | 0,701 | 0,090 | 80 | 58 | 5,1 |

Conclusiones:
- **Las penalizaciones de logits del AR no transfieren**: empeoran la calidad juzgada y se componen entre sí. Mecanismo: empujan masa hacia tokens fuera del contexto confirmado (en un modelo chico, cola pobre), castigan los nombres propios que *son* el tema del cuento, y en MDLM se aplican a todas las posiciones enmascaradas a la vez cada paso (en AR, a una por paso).
- **El remasking es el único rompe-bucles casi neutro** (−17 % rep-2, +5 % ratio, CoLA igual): el mecanismo propio del MDLM (deshacer y re-denoizar) funciona donde el castigo de logits no.
- **CFG no ayuda a este modelo**: w=1,5 neutro dentro del ruido, w=2 empeora (+14 % ratio, −0,05 CoLA), con 2× cómputo. La pasada unconditional es válida sin dropout (todo token era enmascarable), así que el problema no es de distribución sino de que el modelo no tiene una dirección condicional fuerte que amplificar a 29M.

## 6. ¿Se entrena "como H-JEPA" (contexto → objetivo en latente)? (medido, 28-nov)

H-JEPA (arXiv 2610.06805): jerarquía de JEPAs condicionados a acción, cada nivel predice más lejos en su latente; `L_pred + λ·SIGReg`, sin recompensa ni reconstrucción; teacher EMA + stop-grad; planificación top-down. Estructuralmente V-JEPA es "predicción enmascarada en embeddings" y el MDLM "predicción enmascarada en tokens": misma máscara, mismo backbone; cambia la loss (L1 a embeddings EMA + anti-colapso en vez de CE de tokens) y el patrón (futuro enmascarado, pasado visible).

Smoke (`scripts/train_jepa_smoke.py`, `jepa_chain.sh`): ventanas de TinyStories, contexto = 128 primeros tokens, objetivo = 128 siguientes; 1.5K pasos idénticos (bs 128, lr 3e-4); JEPA = L1 + VICReg (sustituto de SIGReg) + EMA 0,99; sonda lineal sobre el último token del contexto:

| backbone (1.5K pasos) | token ctx+1 | ctx+8 | ctx+32 | R² embedding medio del objetivo |
|---|---|---|---|---|
| init aleatorio | 12,7 % | 12,6 % | 32,6 % | 0,07 |
| JEPA | 11,9 % | 12,3 % | 30,4 % | 0,14 |
| MDLM-ELBO (CE@0.5 2,78 a 1,5K) | **31,7 %** | 12,9 % | 30,0 % | **0,43** |

(ctx+32 no discrimina: es PAD en la mayoría de las ventanas. Con feature promediada sobre el contexto: random 10,7 / JEPA 10,2 / ELBO 12,9 % en ctx+1; R² 0,13 / 0,14 / 0,54.)

- El JEPA entrenó sin colapso (L1 1,08 → 0,24; std de ẑ 0,62 vs 0,54 del target) pero **no produjo una representación del contexto predecible por encima del init aleatorio**; el ELBO al mismo presupuesto sí (2,5× en token+1, 3× en R²).
- Por qué: en texto el espacio de tokens ya es el latente correcto (discreto, abstracto); JEPA gana en visión evitando predecir píxeles, un problema que los tokens no tienen. Además el teacher EMA a 1.5K pasos es un blanco móvil y el weight-tying del MDLM hace que su hidden sea un vector de logits linealmente decodificable por construcción.
- Lo que sí transfiere de H-JEPA: máscara pasado→futuro, acciones como tokens del contexto, jerarquía por strides. Nada requiere la loss JEPA. Para estados continuos (frames) este MDLM no aplica sin tokenizar (VQ), y ahí el objetivo vuelve a ser CE de tokens (línea Genie).
- Caveat: 1,5K pasos es poco para JEPA; la falsificación es barata y negativa — no invertir más sin una señal distinta.

## 7. ¿Transfiere la simulación de control de H-JEPA al MDLM? (FourRoom de tokens, medido 28-nov)

H-JEPA (arXiv 2610.06805): JEPA condicionado a acciones (L2 en latente + SIGReg, EMA), planificación top-down por
**gradiente sobre acciones continuas** minimizando ‖ẑ_H − g‖², lazo cerrado. Hallazgo propio: el costo del latente de
nivel 1 es casi plano lejos del goal ("cost geometry"); la jerarquía (stride 2) lo arregla (AntMaze 18 % → 73 %).

Experimento (`scripts/gridworld_wm.py`): FourRoom discreto 8×8 + distractor teletransportante; observación = 64 tokens/frame,
5 acciones; 20K trayectorias aleatorias; MISMO backbone (MDLMBPEV4, 4 capas, d128, ~0.9M) entrenado 3000 pasos como
**MDLM** (ELBO, acciones siempre visibles) o como **JEPA nivel 1** (L2 + EMA 0.99 + VICReg). Planificador PLANO, lazo cerrado,
125 planes de 3 acciones enumerados por paso, presupuesto 25 pasos, 100 configuraciones (BFS medio 6.4). Recibos: `results/gridworld_wm.json`.

| Variante (costo) | éxito | corto ≤4 | medio 5-9 | largo ≥10 | fwd/paso |
|---|---|---|---|---|---|
| random | 13 % | 7/27 | 6/60 | 0/13 | 0 |
| jepa_latent (‖ẑ−g‖², H-JEPA eq. 4) | 3 % | 3/27 | 0/60 | 0/13 | 1 |
| mdlm_latent (‖ẑ−g‖²) | 8 % | 7/27 | 1/60 | 0/13 | 1 |
| mdlm_token (−log p(agente en celda goal)) | 24 % | 19/27 | 5/60 | 0/13 | 1 |
| **mdlm_decoded_ar (decodifica t+1..t+3, distancia BFS)** | **36 %** | 17/27 | 19/60 | 0/13 | 15 |

Run 1 (1500 pasos, mismo protocolo, log pisado por el run 2 — números de la salida de terminal): random 13 · jepa 9 ·
mdlm_latent 4 · mdlm_token 9 · mdlm_decoded (one-shot, 8 rondas) 2 %.

Diagnóstico del world model: celda del agente a 1 paso 79 % (baseline copiar frame previo 39.5 %); a 3 pasos one-shot 34 %
(copiar 22 %) → la imaginación multi-frame en una pasada se degrada; decodificar frame a frame (autoregresivo, con commit)
es lo que recupera señal. Video: `scripts/gridworld_video.py` (data con torch, render con matplotlib+ffmpeg).

Lectura:
- La receta H-JEPA tal cual NO transfiere a tokens: el costo latente plano no guía ni en JEPA ni en MDLM (≤ random). Es el mismo
  fenómeno de "cost geometry" que el paper resuelve con jerarquía; acá lo replica el nivel 1 en texto.
- Lo que sí transfiere es la parte generativa que JEPA no tiene: costo probabilístico en tokens (24 %) y **simular-decodificar-medir**
  (36 %): se imagina el frame final y se le aplica la métrica del dominio (BFS). El modelo acierta la celda imaginada ~1 de cada 2
  veces a 3 pasos → el planificador es "medio random": de ahí el 36 % vs 100 % del oráculo BFS.
- Todos los planificadores planos fallan a ≥10 pasos (0/13): falta la jerarquía (stride 2, subgoals), igual que en H-JEPA.
- Las acciones por gradiente no aplican (tokens) pero enumerar 125 planes en un batch es gratis a esta escala; en dominios reales → CEM/muestreo.

## 8. Las dos leyes del MDLM, verificadas en Lean 4 (Mathlib, 28-nov)

Archivo: `formal/MdlmLaws.lean` (proyecto `~/lean-verify/mdlm_laws`, Lean v4.37.0-rc1). `lake env lean MdlmLaws.lean` → 0 errores,
0 `sorry`; `#print axioms` de los 6 teoremas: solo `propext, Classical.choice, Quot.sound`. Chequeo numérico exacto (Fraction):
`scripts/verify_mdlm_laws.py` → 1050/1050 posteriores idénticas entre α ∈ {0.1, 0.5, 0.9}; E[w]=1 y E[w²]=H_T exactos (T=1…1000).

**Ley A — posterior time-agnostic (`posterior_indep`, `posterior_marginal_indep`).** Con corrupción mask-only
q(x_t|x_0) = Π_i [α·1{x_tⁱ=x_0ⁱ} + (1-α)·1{x_tⁱ=M}], para cualquier distribución de datos p sobre secuencias y cualquier
observación corrupta x_t: p(x_0|x_t, α) = p(x_0|x_t, β) para todo 0<α,β<1. Prueba (`qKernel_eq`): la dependencia en α es la
constante α^|S|·(1-α)^(n-|S|) (S = posiciones visibles) que se cancela entre numerador y denominador. Corolario: el denoiser
Bayes-óptimo `p*(x_0ⁱ=a | x_t)` es la misma función para todo nivel de ruido (Zheng et al. 2025, formalizado acá).
Consecuencia para este repo: el camino t→AdaLN (13 % de los parámetros en v4.1, 31 % en 29M) no puede aportar información
sobre el objetivo óptimo; lo medido (ΔCE 0,022 nats al mentir t) es exactamente lo que la ley predice.

**Ley B — pesos del estimador del ELBO (`expected_weight`, `second_moment`, `harmonic_double`).** Tiempo discreto, schedule
lineal, paso k ~ U{1..T}, cada token enmascarado con prob. k/T, CE ponderado por T/k (Sahoo et al. 2024, forma discreta).
Por token: E[w] = 1 (insesgado, exacto), E[w²] = H_T (número armónico) ⇒ Var[w] = H_T − 1, y H_{2T} ≥ H_T + 1/2 ⇒ diverge
como log T; en tiempo continuo (∫_0^1 dt/t) la varianza es infinita. Consecuencia práctica: el estimador con reweighting 1/t
tiene cola pesada cerca de t→0; el repo usa la media sobre tokens enmascarados sin peso (`--t-dist uniform`), que es la
forma estable, y `ELBO_hat` con grilla/trapezoide recorta la cola. La ley dice por qué: no es un detalle de implementación.

Qué NO prueba esto: que el modelo entrenado alcance el óptimo (Law A es sobre el denoiser óptimo; el 29M usa t como knob de
entropía porque está subentrenado/parametrizado para eso), ni la equivalencia ELBO_hat ≈ NELBO (sigue sin verificarse).

## 9. Leyes aplicadas: modelo v7 sin t, kernels Triton del ELBO exacto, y world model jerárquico (29-nov)

### 9.1 Ley A como arquitectura, Ley B como kernel (TinyStories, recipe de §3, 20K pasos, 655M tokens, 28.8M, seed 42)

- `src/mdlm_v7.py`: v4 sin el camino t→AdaLN (recibe t y lo ignora); presupuesto liberado → 12 capas en vez de 8 (28.85M vs 28.86M).
- `src/loss_kernels.py`: kernels Triton `mask_and_weight` (máscara k/T + peso T/k en una pasada) y `weighted_ce` (CE ponderada con log-sum-exp online; backward fusionado). Validación vs eager: error forward ≤ 6e-6, backward ≤ 6e-11; 1.38× en la op. Sobre un batch real: E[w·1{mask}] = 1.028 ± 0.016 (Lean: 1), E[w²·1{mask}] = 6.18 ± 1.10 (Lean: H_T = 7.485, T = 1000).
- `scripts/train_v7.py` (`--loss mean|elbo --kernel triton|torch`); `scripts/eval_stories.py` carga v7.

| run | objetivo | best val CE@0.5 | final | PPL (best) |
|---|---|---|---|---|
| v4 (8L, con t) | CE media (surrogate) | **1.4705** | 1.5312 | 4.4 |
| v7 sin t (12L) | CE media | 1.5411 | 1.5827 | 4.7 |
| v7 sin t (12L) | ELBO exacto (Ley B, Triton) | 1.6728 | 1.9603 | 5.3 |

Lectura: a este presupuesto la Ley A no es receta de mejora (−0.05/−0.07 nats) y el estimador exacto del ELBO arranca más lento (Var = H_T − 1 ≈ 6.5 por token, §8): −0.13 nats vs la misma arquitectura con CE media. Las leyes describen el óptimo; no lo alcanzan 29M parámetros en 655M tokens. Curvas: `docs/laws_v7_curves.png` (`scripts/plot_laws_curves.py`). Video: `scripts/laws_video.py`.

### 9.2 Objetivo "lo mismo que H-JEPA pero con MDLM": planificador jerárquico en FourRoom (`scripts/gridworld_hier.py`)

World model de §7 (MDLM 0.9M, vocab 15, 3.000 pasos; secuencia = frames de 64 tokens precedidos por su acción). Nivel 1 = 125 chunks de 3 acciones decodificados frame a frame (ctx 3 frames), costo = BFS al goal del frame t+3; nivel 2 = los k=3 mejores se extienden con 125 chunks más, con los frames decodificados de t+1..t+3 commiteados como contexto; score = BFS(t+6) + 0.3·BFS(t+3); se ejecuta la 1ª acción del chunk de nivel 1 y se replanifica. 100 configs seed 123, budget 25, distractor que se teletransporta.

| variante (mismo world model con t) | éxito | corto ≤4 | medio 5-9 | largo ≥10 | pasos | forwards/decisión |
|---|---|---|---|---|---|---|
| plano ctx5 (protocolo §7) | 30 % | 13/27 | 16/60 | 1/13 | 19.7 | 1.875 |
| plano ctx3 | 30 % | 14/27 | 14/60 | 2/13 | 20.3 | 1.875 |
| **jerárquico ctx3 + t+6** | **57 %** | **23/27** | **30/60** | **4/13** | 15.1 | 7.500 |

- Jerárquico con el world model **sin t** (Ley A): 6 % (plano sin t 4 %; imaginación a 3 pasos 11.5 % vs 32.6 % con t) → la Ley A no transfiere a este world model a 3.000 pasos.
- Ganancia imaginada promedio = 4.2 BFS en 3 pasos (imposible: máx. 3) → el nivel 1 es sobre-optimista; el planner gana comparando 375 trayectorias entre sí, no por precisión absoluta.
- Error corregido durante la medición: la primera versión de `run_policy` ejecutaba la 1ª acción del chunk de nivel 2 (t+4) → 4 %; el video (`scripts/gridworld_hier_video.py`) usaba la rama correcta. Registro el 4 % como bug, no como resultado.
- Patrón consistente con H-JEPA (AntMaze plano 18 % → jerárquico 73 %) con el MDLM como simulador; el cuello sigue siendo la imaginación (33 % a 3 pasos), que el nivel 2 hereda.
- Optimización de las ventanas de contexto imaginarias (k, peso del subgoal, ctx, largo de la extensión H2, commitear solo el subgoal, rounds): `scripts/gwh_sweep.sh` → `results/gridworld_hier_s*.json`.

### 9.3 Barrido de las ventanas de contexto imaginarias (`scripts/gwh_sweep.sh`, `results/gridworld_hier_sweep.json`)

Mismo world model (v4 con t, 3.000 pasos), 40 configs (seed 123: 7 cortas / 27 medias / 6 largas), budget 25, sin reentrenar. n = 40 → sd binomial ≈ 8 puntos: solo k=1 (25 %) y k=5 (35 %) se separan de la base más allá del ruido.

| setting | k | w | commit / H2 | ctx | rounds | éxito | corto | medio | largo | pasos | fwd/decisión |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 3 | 0.3 | all / 3 | 3 | 4 | **50 %** | 5/7 | 14/27 | 1/6 | 16.9 | 7.500 |
| k=1 | 1 | 0.3 | all / 3 | 3 | 4 | 25 % | 1/7 | 8/27 | 1/6 | 22.0 | 3.750 |
| k=5 | 5 | 0.3 | all / 3 | 3 | 4 | 35 % | 5/7 | 8/27 | 1/6 | 19.9 | 11.250 |
| w=0 | 3 | 0 | all / 3 | 3 | 4 | 50 % | 5/7 | 14/27 | 1/6 | 16.9 | 7.500 |
| w=1 | 3 | 1.0 | all / 3 | 3 | 4 | 50 % | 5/7 | 14/27 | 1/6 | 16.9 | 7.500 |
| solo subgoal, horizonte 8 | 3 | 0.3 | final / 5 | 3 | 4 | 50 % | 4/7 | 15/27 | 1/6 | 16.9 | 11.250 |
| ctx 2, todo, horizonte 7 | 3 | 0.3 | all / 4 | 2 | 4 | 37.5 % | 4/7 | 11/27 | 0/6 | 18.7 | 9.375 |
| ctx 2, solo subgoal, horizonte 9 | 3 | 0.3 | final / 6 | 2 | 4 | 40 % | 4/7 | 12/27 | 0/6 | 18.6 | 13.125 |
| rounds 2 | 3 | 0.3 | all / 3 | 3 | 2 | 40 % | 2/7 | 14/27 | 0/6 | 18.1 | 4.500 |

Lectura:
1. **La ganancia está en k=3 y nowhere else**: extender 1 solo candidato (k=1) cae a la mitad (la extensión a t+6 no corrige al nivel 1 si no hay con qué comparar); extender 5 empeora (35 %) — con un simulador que acierta 33 %, más candidatos = más chances de que una alucinación con BFS(t+6) bajo gane el argmin (sesgo del máximo de estimadores ruidosos). El óptimo es angosto y está en la base.
2. El peso del subgoal es **irrelevante** (w = 0, 0.3 y 1.0 dan decisiones idénticas): el mejor t+6 casi siempre cuelga del mejor t+3.
3. Mirar más lejos no ayuda: horizonte 8 (solo subgoal) empata la base con 1.5× el costo; ctx 2 + horizonte 7/9 pierde (37-40 %) — bajar el contexto real a 2 frames daña más de lo que gana la extensión.
4. Rounds de unmasking 2 → 40 % (los frames imaginados pierden calidad); el costo de 4 rounds se paga.
5. La ganancia imaginada sigue en 4-4.4 BFS por 3 pasos (imposible): el techo es la precisión del simulador, no la ventana. Siguiente palanca: reducir el sesgo optimista del argmin (varias imaginaciones estocásticas por chunk y promediar el BFS = costo esperado en vez de mínimo), o mejorar el world model.

## 9.4 World model del planner: qué transferió de las curvas de texto (commit siguiente)

Mismo planner jerárquico (k=3, H=3+3, 4 rounds, 7500 fwd/decisión), 100 configs, presupuesto 25, seed 123. Cambian (a) el entrenamiento del simulador y (b) la lectura de su salida.

| variante (máscara · LR · peso · puntuación) | imaginación t+3 held-out | éxito | corto | medio | largo | pasos |
|---|---|---|---|---|---|---|
| base: LR cte, máscara random, argmax | 0.72 | 57 % | 23/27 | 30/60 | 4/13 | 15.1 |
| B: anneal 30 % | 0.83 | 46 % | 20/27 | 23/60 | 3/13 | 17.0 |
| A: máscara planner, frames enteros | 0.08 | 5 % | 4/27 | 1/60 | 0/13 | 24.0 |
| F: anneal + peso agente ×10 (`--dyn-w 10`) | 0.95 | 70 % | 21/27 | 42/60 | 7/13 | 14.0 |
| **F + puntuación esperada (`--score exp`)** | 0.95 | **88 %** | 27/27 | 53/60 | 8/13 | 11.5 |
| F3: planner2 + anneal, sin peso | 0.54 | 51 % | 20/27 | 29/60 | 2/13 | 17.5 |
| E3: planner2 + anneal + peso agente | 0.98 | 51 % | 19/27 | 26/60 | 6/13 | 16.1 |
| **E3 + puntuación esperada** | 0.98 | **88 %** | 27/27 | 53/60 | 8/13 | **9.1** |

- *Imaginación* = acierto de la celda del agente en el pipeline real (decode secuencial, held-out, 512 episodios). El "33 %" anterior era a un forward tapando 3 frames: el pipeline real del base da 72 %.
- Train = held-out en todos los regímenes (±0,01): el simulador de 0,9 M está subentrenado, no sobreentrenado (la lección "guardar el best" no aplica).
- **Peso del agente ×10** es el palanco grande (72 → 95 %); ponderar también el distractor daña (45 %: target parcialmente aleatorio). El anneal da +10 puntos gratis. planner2 (máscara alineada al régimen del planner: ctx 2-5 real + v frames comprometidos visibles + cola tapada celda a celda, `--mask-mode planner2`) solo daña (54 %); con el peso, 98 %.
- **Puntuación esperada** (`--score exp`: E[BFS] bajo la softmax del propio modelo sobre las 64 celdas del frame puntuado, renormalizada) es la segunda palanca: 70 → 88 % y 51 → 88 % con los mismos forwards. El argmax explota el 2 % de errores, concentrados en chunks que cruzan muros.
- Negativos: A (frames enteros → el unmasking muestra frames parciales → OOD, 5 %); B (mejor simulador sin mejor selección no planifica mejor).
- Proxy del simulador: `scripts/gridworld_wm_diag.py`; tabla: `scripts/wm_variants_table.py`; PDF: `scripts/wm_variants_pdf.py` → `docs/wm_variantes.pdf`.
- Video con E3 (argmax): corto ✓ 4 pasos, largo ✓ 11 pasos (óptimo), medio ✗ (alucinación de cruce de muro elegida por argmax). Con `--score exp` queda pendiente un video nuevo.

## 9.5 MDLM vs H-JEPA, cabeza a cabeza (29-nov; PDF `docs/mdlm_vs_hjepa.pdf`, commit `d787d94`)

H-JEPA fiel y rodable (`scripts/gridworld_hier_jepa2.py`): el backbone como encoder de UN frame → z = estado oculto medio; predictor MLP (z, a) → z_{t+1} (stride 1) y (z, a, a') → z_{t+2} (stride 2); L2 contra target EMA (0.99) + VICReg; sonda lineal → celda → BFS. Mismos datos, backbone, 3000 pasos, planner y 100 configs que el MDLM.

| lectura del modelo | costo original | + término de camino (w = 0.3) |
|---|---|---|
| H-JEPA, latente ‖z−g‖² (eq. 4 del paper) | 8 % (largo 0/13) | 34 % (0/13) |
| H-JEPA 2 niveles / plano, latente | 18 % / 14 % | 33 % / 33 % |
| H-JEPA, sonda argmax | 44 % | **100 %** (6.4 pasos = BFS óptimo) |
| H-JEPA, sonda E[BFS] | 30 % | 100 % |
| MDLM base argmax / E[BFS] | 57 % / – | 76 % / 72 % |
| MDLM F E[BFS] | 88 % | 91 % (27/27 · 54/60 · 10/13) |
| MDLM E3 E[BFS] | 88 % | 86 % (27/27 · 51/60 · 8/13) |

- **El simulador JEPA es exacto** (100 % de celdas a t+1..t+4, error BFS 0 con `--diag`) con el mismo presupuesto; el MDLM por tokens llega a 99.8 % a t+1 y 98 % a t+3.
- **El cuello del 44 % era el desempate, no el modelo** (`--oracle`: la dinámica real daba lo mismo): costo = BFS(final) solo → "ida–vuelta–ida" empata con "ida–quedarse–quedarse", el argmin elige por índice (acción 10) y el agente oscila a 1 celda del goal (11/17 fracasos). `--path-w 0.3` (costo = BFS(final) + 0.3·Σ BFS(frame)) → oráculo 100 % en pasos óptimos. El 88 % del E3 era real: la lectura esperada ya resolvía los empates.
- **La lectura latente publicada no planifica** (34 %, largo 0/13): el latente codifica posición (sonda 100 %) pero la *distancia* al goal es plana lejos del goal. La jerarquía no aporta (33 % plano vs 34 % jerárquico): en FourRoom el problema es la geometría del costo, no el horizonte.

## 9.6 Igualar al JEPA cambiando la arquitectura: cabeza de dinámica rodable + leyes C/D (30-nov)

**Formalización** (`formal/PlannerLaws.lean`, Mathlib, 0 sorry, axiomas propext/Classical.choice/Quot.sound):
- **Ley C `greedy_path_optimal`**: dinámica determinista con acción "quedarse" y distancia d al goal (dos axiomas: desde todo estado con d>0 alguna acción baja d en 1; ninguna la baja más de 1). Todo chunk de H acciones que minimice `d(final) + w·Σ d(tras k acciones)`, w>0, empieza con una acción que baja d en exactamente 1 — para todo H≥1. Corolario `greedy_reaches`: llega en exactamente d(s₀) pasos y no antes. Con w=0 el enunciado no vale (el 44 % del oráculo es el contraejemplo).
- **Ley D `rollout_exact` / `cost_congr`**: un world model exacto en toda transición imagina toda trayectoria exactamente ⇒ sus costos imaginados son los reales ⇒ la ley C le aplica al planner que los minimiza. La hipótesis es medible: 320 transiciones (64 celdas × 5 acciones), error 0.

**Arquitectura (`scripts/gridworld_hier.py`)**: `--dyn-head mean` añade una cabeza MLP sobre z = estado oculto medio de las 64 celdas del frame t (forward en régimen planner: frames ≤ t visibles, resto tapado) + token de acción → logits sobre las 64 celdas de t+1. `--dyn-roll`: el planner ya no decodifica tokens; imagina con la cabeza y construye el frame t+1 (muros/goal fijos + agente en la celda predicha) y lo vuelve a pasar: **1 forward por paso imaginado** (1500 fwd/decisión vs 7500).

| variante de la cabeza | acierto por paso | planner (w = 0.3) |
|---|---|---|
| solo lectura (backbone congelado), z = estado medio | 5 % | – |
| solo lectura, [estado en la celda del agente, estado medio] | 15 % | – |
| solo lectura, los 64 estados del frame (post hoc sobre E3) | 87 % | – |
| con backprop al backbone, frame t+1 tapado al azar (régimen planner2) | 97 % | 64 % (19/27 · 38/60 · 7/13) |
| **con backprop, frame t+1 tapado COMPLETO (`--dyn-fullmask`, 6000 pasos)** | **100 %** | **100 %** (27/27 · 60/60 · 13/13, 6.4 pasos) · con w = 0: **56 %** (6/13, 15.6 pasos) |
| ídem, otra semilla (datos + init) | 100 % | 100 % (27/27 · 60/60 · 13/13, 6.4) |
| ídem, misma semilla repetida | 100 % | 100 % (27/27 · 60/60 · 13/13, 6.4) |

- **Por qué el decode de tokens no alcanzaba**: su 2 % de error (cruces de muro) viola la hipótesis de la ley D; la cabeza entrenada en su régimen exacto la cumple. Las lecturas de solo lectura fallan porque el estado oculto del backbone MDLM *no codifica la posición* (la pérdida de denoising por celda no lo necesita: la posición está en los logits por celda, no en el estado pooleado); JEPA sí, porque su pérdida fuerza a z a ser predecible.
- **Advertencia sobre la varianza** (nueva, afecta a todos los números anteriores del MDLM): re-entrenando la receta E3 sin cabeza 6 veces, la imaginación held-out t+1..t+6 sale entre 0.82 y 0.997 (misma semilla dos veces: 0.890 vs 0.849). La pérdida cae en dos cuencas a los 2000 pasos (~0.07 vs ~0.13) y eso decide la decodificación iterativa; el modelo de un paso es estable (~0.98). La corrida del 88 % fue el caso alto de la distribución. Regla: todo número del MDLM en este entorno se reporta con sus repeticiones. Medido con el mismo planner (w = 0.3, 100 configs): E3 original 86 % · E3 semilla 1 **67 %** (2/13 largo, 12.7 pasos) · E3 semilla 2 83 % (6/13) · F 91 % → **rango 67–91 %** para el decode de tokens; JEPA re-entrenado a 2 semillas: 100 % y 100 % (imaginación 1.0); cabeza rodable: **100 % en 3 de 3 entrenamientos** (y 56 % con w = 0 — la Ley C se cumple en ambos sentidos). La lectura latente no depende de la cuenca del decode.
- **Corrección al rollout (v2)**: en la primera versión el frame del subgoal (último del chunk) le llegaba a la cabeza tapado y el backbone lo infería en una pasada; ahora también se construye (muros fijos + agente predicho), que es el régimen exacto de entrenamiento. Los tres checkpoints dan 100 % con la versión corregida (`results/gridworld_hier_G8v2_*`).

## 9.7 Tabla comparativa en los casos de uso de H-JEPA: FourRoom con distractores, Push y Door (30-nov; PDF `docs/mdlm_vs_hjepa_envs.pdf`, `scripts/wm_envs_compare.py`)

**Pregunta**: la 9.6 igualó a H-JEPA en FourRoom tp05. ¿Se sostiene en los casos para los que el paper valida H-JEPA como world model (distractores que se teletransportan, objetos que el agente mueve, dinámica que cambia de régimen)? Se extendió el entorno (`--env {fourroom,push,door}`, `--distractor-tp`) con los tres modelos y el mismo planner (jerárquico 3+3, k=3, pw 0,3, 100 configs, mismo presupuesto por modelo).

**Los tres casos y sus techos** (planner con el modelo EXACTO, medido antes de entrenar nada):
- FourRoom **tp35**: distractores que se teletransportan con p=0,35 (la estadística del FourRoomDistractors del paper). Techo 100 %, 6,0 pasos.
- **Push** (análogo Push-T): una caja que el agente empuja; objetivo = caja en GOAL. Dos entidades cuyo estado depende de las acciones. La distancia exacta es un BFS multi-source sobre el espacio conjunto (agente, caja) con aristas reversas (`push_dist`); una caja en el borde no llega a toda celda, así que la mitad de las configuraciones son insolubles y se filtran. Techo 100 %, 14,8 pasos = óptimo (sobre 40 configs).
- **Door**: dos cuartos, puerta cerrada que se abre al tomar la llave (la dinámica misma cambia: el "estado lento" que los niveles superiores de JEPA dicen capturar). Distancia real = BFS a la llave con la puerta cerrada + BFS llave→objetivo con la puerta abierta. Techo 100 %, 11,8 = óptimo (sobre 40).

**Resultados finales** (éxito sobre 100 configs; pasos medios; backbone 0,9M igual para los tres):

| | FourRoom tp05 | FourRoom tp35 | Push | Door |
|---|---|---|---|---|
| H-JEPA (sonda lineal) | 100 % · 6,4 (3 semillas) | 100 % · 6,0 | **28 %** · 24,8 (lectura argmax; 0 % con E[costo]) | 100 % · 12,0 (= óptimo) |
| MDLM + cabeza rodante | 100 % · 6,4 (3 de 3) | 100 % · 6,0 | **87 %** · 17,0 (óptimo 15,2) | 100 % · 14,0 |
| MDLM por tokens (decode) | 67–91 % (3 runs) | 60 % · 13,1 | 37 % · 24,7 | 74 % · 15,4 |

Forwards por decisión: JEPA 10 · cabeza 1500 · tokens 7500. Imaginación held-out a 1 paso: JEPA 1,000 (FourRoom, Door), 0,96–0,998 (Push, solo agente); cabeza 100 %/paso en entrenamiento en los cuatro y **100 % de los pasos imaginados exactos (agente y caja) sobre los 125 chunks en estados de evaluación de Push**; tokens: variable entre re-entrenamientos (ver 9.6).

**Lectura**
- En los dos entornos donde el entorno es estático dado el frame (FourRoom con o sin distractores, Door) los dos modelos latentes empatan en 100 %. El distractor de tp35 no afecta a ninguno: ambos leen solo la celda del agente; el decode de frames completos paga (60 %).
- En Push gana la cabeza rodante (87 % vs 28 %). Dos razones medidas: (a) la sonda de JEPA es lineal y suave (≈0,9 en la celda correcta) y la distancia de empuje vale 99 en los estados inalcanzables, así que E[costo] se infla distinto según el chunk y el ranking se rompe (0 %); con lectura argmax el orden es correcto pero la caja se equivoca en el 1,3 % de los pasos y un error en la caja cuesta más que uno en el agente. (b) La cabeza se entrena con backprop conjunta al backbone (`--dyn-joint`) y su softmax es más filoso. El 13 % que le falta a la cabeza es del planner: cuando varios chunks empatan en costo imaginado, el desempate elige uno que empieza con un no-op y el agente se queda quieto.
- El decode de tokens es igual o peor en los cuatro entornos (Door: 74 %, 51/76 largos, con los mismos datos v4); su ventaja teórica (no necesita reglas del entorno) no se tradujo en ningún caso medido.
- Costo de evaluación medido (`eval_s`, 100 configs): JEPA sin dato propio (10 forwards por decisión) · cabeza 185 s (tp35) / 275 s (Door) / 399 s (Push) · tokens 2095 s / 1572 s / 4296 s: 8–11× más caro que la cabeza.

**Lo que costó llegar (lecciones medidas, todas reproducibles con los JSON en `results/`)**
- **Cobertura de datos manda sobre arquitectura.** Con episodios "solo empuje" la cabeza acertaba el 29 % de los pasos fuera de ese régimen y daba 2 % (JEPA 0 %). Con la mitad de episodios de caminata libre, la misma arquitectura: 87 %. La imaginación — de tokens o de latentes — es exacta solo donde los datos cubrieron la dinámica.
- **Door, cuatro versiones de datos.** v1: el agente llegaba tarde al cuarto derecho → la cabeza predecía la columna corrida allí → 42 %. v2/v3: se agregaron episodios con la puerta ya abierta pero arrancando SOLO en el cuarto derecho → la cabeza aprendió "puerta abierta ⇒ agente en el cuarto derecho" y puso la columna del agente en 5–7 estuviera donde estuviera (imaginación 14 % en ese régimen) → 6 % / 2 %, mientras JEPA con la misma data daba 100 % (su sonda lee z del frame real; no depende de frames construidos). v4: puerta abierta con arranque en cualquier cuarto → imaginación 100 % en los tres regímenes relevantes (`diag_door_regimes.py`) → 100 %.
- **Dos bugs de harness propios**, hallados con trazas por paso (`GWH_TRACE=1`) y corregidos antes de los números de la tabla: el roll dejaba la caja inicial dentro del frame "estático" (frames con dos cajas y el token del agente pisado: 38 % en Push) y la sonda de JEPA softmaxeaba agente y caja en conjunto (la caja con ~1 % de la masa → costo esperado ≈ 0 para todo chunk → 0 %).
- **En Push la parte "exacta por construcción" deja de ser trivial**: la caja la predice el modelo y se re-inserta en el frame; un error suyo se propaga igual que en el decode. En Door la regla llave→puerta se le da a los dos planners como conocimiento determinista.

**Límites**: gridworld 8×8 con el mismo backbone; no AntMaze (dinámica continua), no imágenes; la lectura ‖z−g‖ sigue en 35 % (9.6). Los números de Push/Door son de UN entrenamiento por modelo (las tres corridas son de FourRoom tp05).

## 9.8 El MDLM como encoder de un predictor latente estilo H-JEPA (30-nov; `scripts/gridworld_hier_mdlm_pred.py`)

**Pregunta**: ¿sirve el backbone del MDLM (entrenado por difusión enmascarada + cabeza rodante conjunta) como el encoder E de H-JEPA, con un predictor latente P(z_t, a_t) → z_{t+1} y planificación enteramente en el espacio latente (10 forwards por decisión, sin construir frames)?

**Diseño**: el backbone queda **congelado**; z_t = estado oculto medio del frame t en el régimen de la cabeza (3 frames de historia visibles, 3 enmascarados, t_in = 192/576, acción neutra) o, como control, en la interfaz de JEPA (un frame, t = 0). Encima se entrena solo P (MLP 0,8M, residual) + sonda lineal con las pérdidas de JEPA (MSE a z_{t+1} congelado + CE de la sonda, 1 paso y 3 desenrollados; 3000 steps sobre latentes cacheados, ~1 min). Planificación: el harness de H-JEPA sin cambios (`run_policy` de `gridworld_hier_jepa2.py`).

**Resultados** (100 configs; éxito · pasos; sonda = celda del agente leída de P(z_t, a_t)):

| backbone congelado | régimen de E | sonda @1 / @3 | imaginación held-out t+1..t+4 | FourRoom tp05 | FourRoom tp35 | Push | Door |
|---|---|---|---|---|---|---|---|
| G8 (difusión + cabeza conjunta) | 1 frame (JEPA) | 91 % / 95 % | 0,93 · 0,90 · 0,90 · 0,83 | 94 % · 7,4 (argmax); 88 % E[costo] | — | — | 0 % (sonda 8 %) |
| G8 | 3 frames (cabeza) | **100 % / 100 %** | 1,000 ×4 | **100 % · 6,0** (ambas lecturas) | **100 % · 6,0** (E[costo]); 99 % · 6,2 (argmax) | 32 % · 23,8 (argmax); 0 % E[costo] | **100 % · 12,0** (argmax); 99 % E[costo] |
| E3_seed1 (solo difusión) | 1 frame (JEPA) | 58 % / 59 % | 0,50 · 0,45 · 0,49 · 0,31 | 47 % (argmax); 38 % | — | — | — |
| E3_seed1 | 3 frames (cabeza) | 31 % / 33 % | 0,29 · 0,25 · 0,27 · 0,21 | 25 % (argmax); 20 % | — | — | — |

**Lectura**
- **Sí**: con el backbone entrenado con la cabeza conjunta, el MDLM es un encoder utilizable para un predictor latente: FourRoom y Door a 100 % con 10 forwards por decisión (el roll con cabeza necesita 1500; JEPA 10). El predictor + sonda se entrenan en un minuto sobre latentes cacheados.
- **La difusión sola no produce un latente predecible**: con el backbone solo-tokens la sonda lineal sobre z_t da 1,6 % y tras el predictor 31 % → 20–25 % de planificación. Es el entrenamiento conjunto con la cabeza (que obliga al estado pooleado a codificar la posición) el que convierte a z en un estado; el objetivo de JEPA hace lo mismo por su cuenta.
- **El régimen del encoder importa**: en la interfaz de JEPA (un frame, t = 0) el latente del MDLM pierde el estado (sonda sobre z_t: 33 % FourRoom, 6 % Door); en su régimen de 3 frames, 100 %. La representación del MDLM depende del contexto y de t_in; la de JEPA es una función pura del frame.
- **Push: el techo es del enfoque, no del encoder de JEPA**: el predictor latente sobre el MDLM repite 32 % (argmax) / 0 % (E[costo]) con imaginación del agente 99–100 %: la lectura por sonda lineal en el espacio latente no maneja un costo no suave (99 en estados inalcanzables) ni los errores de la caja; el roll con frames construidos y re-encoding (87 %) sigue siendo la mejor variante para Push.
