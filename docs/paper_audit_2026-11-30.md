# Auditoría del paper: claims vs. artefactos crudos (2026-11-30)

Objeto: `paper/main.md` (draft v1 + correcciones de esta auditoría). Método (skill `bench-claims-audit`): re-contar cada número desde `results/*.json` y `results/*.log` (no desde `paper/results_table.json`), inspeccionar el código que produce cada métrica, y **re-ejecutar el código publicado** sobre los checkpoints para cerrar la única comparación que no era same-set. Nada se tomó de la documentación intermedia (`docs/mdlm_analysis_2026-11-28.md`) sin cruzarlo con el crudo.

## 1. Re-conteo desde el crudo

| Claim en el paper | Valor en el paper | Crudo (`results/`) | Veredicto |
|---|---|---|---|
| Tabla 1, 7 filas (sonda z_t / tras P 1 y 3 pasos / imaginación held-out) | p. ej. tokens-only 3-frame 1,6 / 31,2 / 32,8 % · 0,291→0,213 | `gridworld_hier_mdlm_pred3_E3s1.log` línea `step 3000 … 0.312 … 0.328 … 0.016` + `held-out … [0.291, 0.25, 0.271, 0.213]` | ✓ idéntico en las 7 filas |
| Door: predictor latente 100 % · 12,0 (greedy) / 99 % · 12,2 (E[costo]) | igual | `mdlm_pred3_door4.json`: sym 1.0/12.0 · sym_exp 0.99/12.2 | ✓ |
| tp35: 99 % · 6,2 / 100 % · 6,0 | igual | `mdlm_pred3_tp35.json`: 0.99/6.2 · 1.0/6.0 | ✓ |
| Push: 32 % · 23,8 / 0 % · 30,0 (JEPA 28 % · 24,8 / 0 % · 30,0) | igual | `mdlm_pred3_push2.json` 0.32/23.8 · 0.0/30.0; `jepa_push2v2_sym.json` 0.28/24.8; `jepa_push2v2_pw.json` 0.0/30.0 | ✓ |
| Cabeza rodante: 100·6,0 (tp35), 87 %·17,0 (Push), 100·14,0 (Door) | igual | `head_tp35_roll_pw0.3` 1.0/6.0; `head_push2v2_roll_pw0.3` 0.87/17.0; `head_door4_roll_pw0.3` 1.0/14.0 | ✓ |
| Decode: 60·13,1 / 37·24,7 / 74·15,4 | igual | `E3_tp35_pw_exp` 0.6/13.1; `E3_push2_pw_exp` 0.37/24.7; `E3_door4_pw_exp` 0.74/15.4 | ✓ |
| Decode tp05 "3 semillas 67–86 % · 10,4" | igual | `E3_planner2v_anneal_agentw10_pw_exp` (semilla 0, receta E3) 0.86/8.8 · `E3_seed1_pw_exp` 0.67/12.7 · `E3_seed2_pw_exp` 0.83/9.8 → media 10,43 | ✓ son 3 semillas de la misma receta (F, 91 %, es otra columna vertebral y está bien excluida) |
| Buckets: 2/10, 18/80, 16/80, 69/80, 27/80, 51/76, 21/22 | igual | `by_bucket` de los JSON citados | ✓ |
| Óracles 6,0 / 6,0 / 15,2 / 12,0 | igual | `bfs_oracle_mean_steps` en cada JSON | ✓ |
| Costos 7.500 / 1.500 / 10 forwards por decisión | igual | `fwd_per_step`: 7500.0 (decode), 1500.0 (roll), 10.0 (latentes); conteo en código: 125×3×5 + 375×3×5 = 7.500; 1 encode + 3 P + 6 P = 10 | ✓ (ver A2 sobre la redacción) |
| Parámetros 955.648 / 396.928 | igual | `params` en `mdlm_pred3_G8.json` | ✓ |
| "la caja se equivoca en el 1,3 % de los pasos" (Push, greedy) | 1,3 % | docs §9.7 (trazas por paso) | ✓ trazable; no hay JSON crudo separado |
| JEPA 100 %·6,4 en tp05 (3 semillas) | igual | `jepa_hier2_pw` 1.0/6.4 · `seed1` 1.0/6.4 · `seed2` 1.0/6.4 (sym) | ✓ |

## 2. Hallazgos y correcciones aplicadas

**A1 (ERROR de omisión — corregido).** Faltaba la celda *tokens-only × 1-frame*: `gridworld_hier_mdlm_pred_E3s1.log` (mismo backbone `gwh_E3_seed1.pt`, `ctx=None`) da sonda z_t 6,2 %, tras P 57,8 % / 59,4 %, imaginación 0,496→0,314, planning 47 % (argmax) / 38 % (E[costo]). El 2×2 objetivo × régimen estaba ** completo** y el paper lo ignoraba. Con la fila: el régimen de 3 frames *empeora* al backbone sin cabeza (31 % vs 58 %) y *mejora* al de cabeza conjunta (90,6 %→100 % FourRoom; 7,8 %→100 % Door) → el efecto es la **interacción**, no un efecto principal del régimen. Tabla 1 y §4 reescritos con esa lectura (más fuerte y más honesta).

**A2 (Imprecisión — corregida).** "10 *backbone* forwards" para los planners latentes: el código hace 1 forward del encoder + 9 del predictor (MLP de 0,4 M sobre latentes de 128 dim). Redacción: "10 network forwards — one encoder pass plus nine predictor passes". El 750× es razón de forwards; en FLOPs es mayor todavía (cada forward del decode corre sobre secuencias de varios frames).

**A3 (Sobreafirmación — corregida).** Door "identical to JEPA": JEPA se evaluó sólo con E[costo] (100 %·12,0); el predictor latente bajo esa regla da 99 %·12,2. Ahora lo dice.

**A4 (Atribución parcialmente errónea — corregida).** El spread del decode tp05 se atribuía sólo al sampler estocástico; los docs §9.7 (línea 350) lo miden como **dos cuencas de loss al re-entrenar** (imaginación 0,82–0,997 en 6 re-entrenamientos) **más** no-determinismo del sampler con la misma semilla (0,890 vs 0,849). §5 reescrito con las dos fuentes medidas.

**A5 (Limitaciones incompletas — corregido).** "La única cifra multi-semilla es el decode tp05" era falso: JEPA FourRoom tiene 3 semillas (100/100/100 % sym; 99–100 % E[costo]) y la cabeza rodante 2 semillas + 1 réplica (100/99/100 %). §7 reescrito: multi-semilla sólo en FourRoom tp05; **el predictor latente se entrenó una vez por entorno** — eso queda dicho.

**A6 (Etiquetado de métrica — corregido).** Las "probe accuracies" de la Tabla 1 son **accuracy sobre el batch de entrenamiento** (`idx` = minibatch de `X`, código líneas 78–85 de `gridworld_hier_mdlm_pred.py`) y la pérdida de la sonda es parte del objetivo del predictor → son medidas de *fit*. La medida de generalización es la imaginación held-out (sobre las 100 configs de evaluación con la dinámica verdadera), que es la que usa el planner. Caption y §4 ahora lo dicen; además la lectura gana: una sonda que **no se puede fitear** al 31 % en su propio batch de entrenamiento es más fuerte que un fallo de generalización.

**A7 (Comparación no same-set — CERRADA por re-ejecución).** El run tp05 del predictor latente (generador actual, semilla 123, p=0,05) coincidía en start/goal con el set de tp35 (oráculo 6,0); JEPA, cabeza y decode tp05 eran del set anterior (oráculo 6,4). Re-ejecuté los checkpoints entrenados sobre el set actual:
- `jepa_tp05_v2set_pw.json`: JEPA 100 %·6,0 bajo **ambas** reglas (10/10, 52/52, 38/38), imaginación held-out L1 = 1,0.
- `G8_roll_pw0.3_v2set.json`: cabeza rodante 100 %·6,0.
- Decode semilla 0 (`E3_tp05_v2set_pw_exp`): ver §4 abajo.
→ La fila tp05 de la Tabla 2 es ahora same-set para los cuatro métodos (oráculo 6,0); los números del set anterior quedan como nota.

**A8 (Sin corrección — observación).** `scripts/eval_r10.py` tiene una modificación sin commitear (args `--prompts/--refs`, de la fase TinyStories). No afecta al paper; queda pendiente de commit o descarte.

## 3. Metodología: qué sostiene y qué no

**Sólido.**
- Comparación JEPA vs predictor latente con el **mismo harness, mismo planner, mismo budget, mismas configs, mismas pérdidas**; difieren sólo en el encoder. Verificado en `args` de los JSON (steps 3000, seed 0, path_w 0.3, configs 100).
- La imaginación held-out se mide sobre las 100 configs de evaluación con la dinámica verdadera (`heldout(…, cfgs)`), no sobre datos de entrenamiento.
- Los óracles son BFS exactos y están en cada JSON; las leyes C/D (Lean, 0 `sorry`) fijan qué se puede concluir de un costo exacto.
- Cada fallo reportado tiene causa trazada (ledger del Apéndice B) y los números post-fix son los publicados.

**Débil / a declarar (ya declarado en §7 salvo indicación).**
- *Held-out* = pares start/goal no vistos, **no** estados no vistos: en 8×8 toda celda y todo objetivo aparecen muchas veces en los episodios de entrenamiento (agregado en §7).
- Una semilla para el predictor latente y para todo lo que no sea FourRoom tp05; márgenes grandes (100 vs 60/74 %), pero es una semilla.
- El 2×2 completo existe sólo en FourRoom; en Door/Push/tp35 hay una sola celda por backbone.
- La ventaja de la cabeza rodante en Push (87 %) sigue sin atribuirse (construcción de frames vs señal de entrenamiento); dicho así en §6.
- Decode semillas 1–2 sólo existen en el set anterior (oráculo 6,4): declarado en §3 y §7.

## 4. Re-ejecución del decode tp05 en el set actual

`results/gridworld_hier_E3_tp05_v2set_pw_exp.json` (checkpoint E3 semilla 0, planner decode, w = 0,3, 100 configs del set actual, 17:25–17:41 UTC, EXIT 0): **82 % · 9,0 pasos** (largos 3/10, medios 41/52, cortos 38/38), oráculo 6,0. En el set anterior la misma semilla daba 86 % · 8,8 (oráculo 6,4). Las semillas 1–2 sólo existen en el set anterior (67 % · 12,7 y 83 % · 9,8). Celda de la Tabla 2: `82 % · 9.0 [seeds 1–2, earlier set: 67–83 % · 11.3]`. Con esto las cuatro filas de la Tabla 2 son same-set en los cuatro entornos.

## A8 (ronda 3, post-evaluador ronda 2): "1,3 % de pasos imaginados con el bloque en celda equivocada" era un número sin fuente — y estaba mal

El evaluador ronda 2 (hallazgo 11/18) pidió la fuente de "1.3 % of imagined steps" y de "≈0.9 on the correct cell" (§6). No existía archivo: la cifra salió de una corrida con `GWH_TRACE=1` cuyo stdout no se guardó. Se instrumentó el harness JEPA (`GWH_TRACE` en `gridworld_hier_jepa2.py`, conteos en `TRACE`) y una ruta eval-only en `gridworld_hier_mdlm_pred.py` (`--load-p`, `--steps 0`), y se re-ejecutó el predictor latente en Push (greedy, w = 0,3, 100 configs del set actual) con traza completa → `results/trace_latent_pred_push.log` + `gridworld_hier_trace_latent_pred_push.json` (7.131 frames imaginados de los chunks elegidos).

| horizonte | bloque en celda errónea | agente en celda errónea | p(celda verdadera bloque) | p(celda verdadera agente) |
|---|---|---|---|---|
| t+1 | 0,5 % | 0,0 % | 0,940 | 0,965 |
| t+2 | 6,8 % | 2,1 % | 0,854 | 0,922 |
| t+3 | 22,3 % | 10,2 % | 0,713 | 0,853 |
| todos | **9,9 %** | 4,1 % | 0,836 | 0,913 |

Veredicto: el "1,3 %" del draft era **incorrecto** (≈8× menor que el medido); el "≈0,9" sólo valía para el agente (0,91), no para el bloque (0,84 → 0,71 al final del chunk). El planning se reprodujo exacto en el set actual (32 % · 23,8; buckets 18/80, 13/18, 1/2), confirmando que la traza corre sobre la misma política. El paper ahora reporta la tabla por horizonte con el archivo como fuente. Lección: ningún número entra al paper sin archivo; `GWH_TRACE` ahora persiste.

También en esta ronda: fila tokens-only (1-frame) del predictor latente re-ejecutada same-set (`gridworld_hier_E3s1_latent_v2set.json`: greedy 47 % · 17,7, E[cost] 38 % · 18,6 — idéntico al set anterior) y añadida a la Tabla 2; fuentes de los seis re-entrenos citadas por archivo (`gridworld_hier_E3_seed{0_A,0_B,1,2}.log`, medias ctx-4 0,890/0,849/0,886/0,887).
