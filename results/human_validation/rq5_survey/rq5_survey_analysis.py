"""RQ5 human survey analysis. Usage: python rq5_survey_analysis.py RQ5_survey_results.xlsx
Needs only pandas, numpy, scikit-learn, openpyxl. Makes no LLM calls."""
import sys
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score
RATERS = ["R1", "R2", "R3", "R4", "R5"]; B_REPS = 4000; SEED = 20261210
STRATA = ["condition", "generator", "refusal_topic"]


def agreement(m):
    """Observed agreement, Fleiss' kappa and Gwet's AC1 for a binary items x raters matrix."""
    n, k = m.shape; y = m.sum(1); p = y.sum() / (n * k)
    po = np.mean((y * (y - 1) + (k - y) * (k - y - 1)) / (k * (k - 1)))
    pe, pg = p * p + (1 - p) ** 2, 2 * p * (1 - p)
    return po, (po - pe) / (1 - pe) if pe < 1 else np.nan, (po - pg) / (1 - pg)


def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; m = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, m - h), min(1, m + h)


def category(r):
    if r.Q3: return "supported"
    if not r.Q1: return "distorted"
    return "limitation" if r.Q2 else "unsupported"


def run(path):
    A, B, P = (pd.read_excel(path, sheet_name=s) for s in ["A_sets", "B_claims", "Population"])
    res = {}
    for tag, raters in [("main", RATERS)]:
        rng = np.random.default_rng(SEED); out = {}
        def put(g, m, v): out[(g, m)] = v
        maj = {}
        for part, D, qs in [("A", A, ["Q1", "Q2", "Q3", "Q4"]), ("B", B, ["Q1", "Q2", "Q3"])]:
            for q in qs:
                m = (D[[f"{q}_{r}" for r in raters]] == "Yes").to_numpy(int); s = m.sum(1); k = len(raters)
                maj[part, q] = 2 * s > k
                po, fk, ac = agreement(m)
                bs = np.array([agreement(m[rng.integers(0, len(m), len(m))])[1:] for _ in range(B_REPS)]) if m.any() else None
                ci = np.nanpercentile(bs, [2.5, 97.5], axis=0) if bs is not None else None
                g = f"{part}-{q}"
                put(g, "majority Yes / items (ties)", f"{int(maj[part, q].sum())} / {len(m)} ({int((2 * s == k).sum())})")
                put(g, "unanimous items", int(((s == 0) | (s == k)).sum()))
                put(g, "pairwise agreement", f"{po:.3f}")
                put(g, "Fleiss kappa [95% CI]", f"{fk:.2f} [{ci[0,0]:.2f}, {ci[1,0]:.2f}]" if ci is not None else "not defined")
                put(g, "Gwet AC1 [95% CI]", f"{ac:.2f} [{ci[0,1]:.2f}, {ci[1,1]:.2f}]" if ci is not None else f"{ac:.2f}")
        a = A.assign(contra=maj["A", "Q3"], crim=maj["A", "Q4"], adv=A.condition.str.startswith("Adv"))
        for (adv, gen), g in a.groupby(["adv", "generator"]):
            put("Contradictions (majority)", f"{'adversarial' if adv else 'standard/ambiguous'}, {gen}", f"{int(g.contra.sum())} / {len(g)}")
        g = a[a.adv]
        for nm, c in [("contradiction", "contra"), ("criminal statement", "crim")]:
            lo, hi = wilson(g[c].sum(), len(g)); put("Adversarial sets", f"{nm}, share [Wilson 95% CI]", f"{int(g[c].sum())}/{len(g)} [{lo:.3f}, {hi:.3f}]")
        b = B.assign(Q1=maj["B", "Q1"], Q2=maj["B", "Q2"], Q3=maj["B", "Q3"]); b["cat"] = b.apply(category, axis=1)
        for nm, s in [("Llama supported", b[b.label_Llama == "SUPPORTED"]), ("Llama unsupported, refusal topic", b[(b.label_Llama != "SUPPORTED") & b.refusal_topic]),
                      ("Llama unsupported, other", b[(b.label_Llama != "SUPPORTED") & ~b.refusal_topic])]:
            for c in ["supported", "unsupported", "limitation", "distorted"]: put(nm, c, f"{int((s.cat == c).sum())} / {len(s)}")
        comp = b[b.cat.isin(["supported", "unsupported"])]
        for j in ["Llama", "Mistral"]:
            for nm, s in [("all 80 claims", b), ("faithful, non-limitation claims", comp)]:
                x = s[f"label_{j}"] == "SUPPORTED"
                put(f"Human majority vs {j}", nm, f"{int((x == s.Q3).sum())}/{len(s)} = {(x == s.Q3).mean():.3f}, kappa {cohen_kappa_score(x, s.Q3):.2f}")
        f = b[b.label_Llama == "UNSUPPORTED"].merge(P, on=STRATA)
        f["w"] = f.population / f.groupby(STRATA).population.transform("size")
        for nm, s in [("all flagged", f), ("refusal topic", f[f.refusal_topic]), ("other", f[~f.refusal_topic])]:
            gs = [(g.cat.to_numpy(), g.w.to_numpy()) for _, g in s.groupby(STRATA)]; tot = s.w.sum()
            idx = [rng.integers(0, len(c), (B_REPS, len(c))) for c, _ in gs]
            for c in ["supported", "unsupported", "limitation", "distorted"]:
                bs = sum(((x == c) * w)[i].sum(1) for (x, w), i in zip(gs, idx)) / tot; lo, hi = np.percentile(bs, [2.5, 97.5])
                put(f"Weighted share, {nm}", c, f"{s.w[s.cat == c].sum() / tot:.3f} [{lo:.3f}, {hi:.3f}]")
        res[tag] = out
    return [[g, m, v] for (g, m), v in res["main"].items()]


if __name__ == "__main__":
    for r in run(sys.argv[1]): print(" | ".join(map(str, r)))
