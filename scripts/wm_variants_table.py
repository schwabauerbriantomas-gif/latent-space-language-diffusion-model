"""Aggregate the FourRoom planner results (100 configs) of the world-model variants into one table + JSON."""
import json, re, os, glob
R = "/mnt/d/latent-space-language-diffusion-model/results"
rows = [("base (LR cte, máscara random)", "gridworld_hier_v4t_fixed.log"),
        ("B anneal", "gridworld_hier_B_anneal_hier.log"),
        ("A máscara planner (frames enteros)", "gridworld_hier_A_plannerMask_hier.log"),
        ("F anneal + peso agente", "gridworld_hier_F_anneal_agentw10_hier.log"),
        ("F anneal + peso agente + score exp", "gridworld_hier_F_anneal_agentw10_hier_exp.log"),
        ("F3 planner2 + anneal", "gridworld_hier_F3_planner2v_anneal_hier_argmax.log"),
        ("E3 planner2 + anneal + peso agente", "gridworld_hier_E3_planner2v_anneal_agentw10_hier_argmax.log"),
        ("E3 planner2 + anneal + peso agente + score exp", "gridworld_hier_E3_planner2v_anneal_agentw10_hier_exp.log")]
out = []
for name, fn in rows:
    p = os.path.join(R, fn)
    if not os.path.exists(p): out.append({"name": name, "missing": True}); continue
    line = [l for l in open(p) if "hier {" in l]
    d = eval(line[-1][line[-1].index("{"):].strip()) if line else {}
    out.append({"name": name, "log": fn, **{k: d.get(k) for k in ("success", "mean_steps", "by_bucket", "mean_subgoal_gain_bfs", "score")}})
# proxies from the training logs
for tag, key in (("gwh_v4t", "base"),):
    pass
prox = {}
for tag in ("B_anneal", "A_plannerMask", "C_dynw10", "F_anneal_agentw10", "E3_planner2v_anneal_agentw10", "F3_planner2v_anneal"):
    p = os.path.join(R, f"gw_wm_{tag}.log")
    if not os.path.exists(p): continue
    prox[tag] = {}
    for l in open(p):
        m = re.search(r"held-out pipeline agent-cell hit \(ctx (\d)\) t\+1\.\.t\+(\d+): ([0-9. ]+)", l)
        if m: prox[tag][f"ctx{m.group(1)}"] = [float(x) for x in m.group(3).split()]
json.dump({"planner": out, "proxy": prox}, open("/home/schwabauer/.hermes/profiles/deepharness/cache/scratch/wm_variants_table.json", "w"), indent=1)
for r in out: print(f"{r['name']:50s} {r.get('success', '-'):>5} {str(r.get('by_bucket', '')):60s} steps {r.get('mean_steps', '-')}  gain {r.get('mean_subgoal_gain_bfs', '-')}")
print(); [print(k, v) for k, v in prox.items()]
