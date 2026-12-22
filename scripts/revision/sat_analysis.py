"""SAT/SMT analysis of the 17-rule constraint base and mutation testing of the validator.

The z3 encoding below is a second, hand-written transcription of criteria_v2.check_records.
It is checked against the Python validator (a) on every cell of the discretised space and
(b) on random records including threshold values, before any analysis is reported.

Writes results/strengthening/sat_analysis.json and mutation.csv.
Run: python scripts/revision/sat_analysis.py
"""
import ast
import inspect
import itertools
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import z3

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from syndx.phase1_knowledge import criteria_v2 as cv  # noqa: E402

OUT = ROOT / "results" / "strengthening"
warnings.filterwarnings("ignore", category=FutureWarning)
BOOLS = ["hit_abnormal", "skew", "dix_positive", "neuro", "htn", "cvd", "hearing", "migraine"]
TRIG_ALL = cv.TRIGGERS + ["other"]  # "other" occurs in records but is not enumerated

# ----------------------------------------------------------------- z3 encoding
V = {b: z3.Bool(b) for b in BOOLS}
V.update({k: z3.Int(k) for k in ("timing", "trigger", "nystagmus", "age")})
V.update({"duration_h": z3.Real("duration_h"), "sbp": z3.Real("sbp")})

T = lambda n: V["timing"] == cv.TIMINGS.index(n)  # noqa: E731
G = lambda *n: z3.Or([V["trigger"] == TRIG_ALL.index(x) for x in n])  # noqa: E731
N = lambda *n: z3.Or([V["nystagmus"] == cv.NYSTAGMUS.index(x) for x in n])  # noqa: E731
d = V["duration_h"]
q = z3.RealVal
hit, skew, dix, neuro = V["hit_abnormal"], V["skew"], V["dix_positive"], V["neuro"]
htn, cvd, hear, mig, age = V["htn"], V["cvd"], V["hearing"], V["migraine"], V["age"]
NO = z3.Not

GLOBAL = {
    "G1": [z3.Implies(T("acute"), d >= 24)],
    "G2": [z3.Implies(T("episodic"), d <= 24)],
    "G3": [z3.Implies(T("chronic"), d > 72)],
}
# one rule per named diagnosis, as a list of conjuncts
VN_BASE = [T("acute"), hit, N("peripheral"), NO(skew), NO(neuro)]
RULES = {
    "S1": ("stroke", [T("acute"), G("spontaneous"), NO(N("none")), z3.Or(NO(hit), N("central"), skew)]),
    "T1": ("tia", [T("episodic"), G("spontaneous"), z3.Or(age >= 50, htn, cvd)]),
    "M1": ("ms", [age < 61, z3.Or(neuro, N("central"))]),
    "B1": ("bppv_pc", [T("episodic"), G("positional"), d < q(1) / 60, dix, N("positional"), NO(neuro)]),
    "N1": ("vestibular_neuritis", VN_BASE + [NO(hear)]),
    "L1": ("labyrinthitis", VN_BASE + [hear]),
    "D1": ("menieres", [T("episodic"), hear, d >= q(20) / 60, d <= 12]),
    "V1": ("vestibular_migraine", [T("episodic"), d >= q(5) / 60, d <= 24, mig, NO(neuro), NO(skew)]),
    "P1": ("pppd", [T("chronic"), G("visual", "head_movement", "orthostatic"),
                    NO(hit), N("none"), NO(skew), NO(dix), NO(neuro)]),
    "O1": ("orthostatic_hod", [G("orthostatic"), V["sbp"] <= 120]),
    "C1": ("cardiovascular", [z3.Or(htn, cvd, age > 60)]),
    "R1": ("medication_induced", [NO(hit), N("none", "central"), NO(dix)]),
    "K1": ("cervicogenic", [G("head_movement"), NO(hit), NO(neuro), NO(dix)]),
}
DX_RULE = {dx: rid for rid, (dx, _) in RULES.items()}
NAMED = list(DX_RULE)
DOMAIN = [V["timing"] >= 0, V["timing"] < len(cv.TIMINGS), V["trigger"] >= 0,
          V["trigger"] < len(cv.TRIGGERS), V["nystagmus"] >= 0, V["nystagmus"] < len(cv.NYSTAGMUS),
          age >= 18, age <= 100, d > 0, d <= 8760, V["sbp"] >= 60, V["sbp"] <= 250]


def conjuncts(dx, drop=None):
    """[(label, formula)] that a record labelled dx must satisfy."""
    out = [(g, f[0]) for g, f in GLOBAL.items() if g != drop]
    rid = DX_RULE.get(dx)
    if rid and rid != drop:
        out += [(f"{rid}.{i + 1}", f) for i, f in enumerate(RULES[rid][1])]
    return out


def formula(dx):
    return z3.And([f for _, f in conjuncts(dx)] + [z3.BoolVal(True)])


# ------------------------------------------------- vectorised evaluation of z3 terms
def evaluate(e, env, n):
    if z3.is_true(e):
        return np.ones(n, bool)
    if z3.is_false(e):
        return np.zeros(n, bool)
    if z3.is_int_value(e):
        return e.as_long()
    if z3.is_rational_value(e):
        return e.numerator_as_long() / e.denominator_as_long()
    k = e.decl().kind()
    if k == z3.Z3_OP_UNINTERPRETED:
        return env[e.decl().name()]
    a = [evaluate(c, env, n) for c in e.children()]
    if k == z3.Z3_OP_AND:
        return np.logical_and.reduce([np.ones(n, bool)] + a)
    if k == z3.Z3_OP_OR:
        return np.logical_or.reduce(a)
    if k == z3.Z3_OP_NOT:
        return ~a[0]
    if k == z3.Z3_OP_IMPLIES:
        return ~a[0] | a[1]
    if k == z3.Z3_OP_DIV:
        return a[0] / a[1]
    if k == z3.Z3_OP_TO_REAL:
        return a[0]
    ops = {z3.Z3_OP_EQ: np.equal, z3.Z3_OP_LE: np.less_equal, z3.Z3_OP_LT: np.less,
           z3.Z3_OP_GE: np.greater_equal, z3.Z3_OP_GT: np.greater}
    return ops[k](a[0], a[1])


def env_from(df):
    env = {b: df[b].fillna(False).astype(bool).to_numpy() for b in BOOLS}
    env["timing"] = df["timing"].map(cv.TIMINGS.index).to_numpy()
    env["trigger"] = df["trigger"].map(TRIG_ALL.index).to_numpy()
    env["nystagmus"] = df["nystagmus"].map(cv.NYSTAGMUS.index).to_numpy()
    env["age"] = df["age"].to_numpy(float)
    env["duration_h"] = df["duration_h"].to_numpy(float)
    env["sbp"] = df["sbp"].fillna(0).to_numpy(float)  # not recorded passes "<= 120"
    return env


def random_records(n, seed):
    """Random continuous records; half of the numeric values are exact thresholds."""
    r = np.random.default_rng(seed)

    def num(edges, lo, hi):
        return np.where(r.random(n) < .5, r.choice(edges, n), r.uniform(lo, hi, n))

    df = pd.DataFrame({
        "timing": r.choice(cv.TIMINGS, n), "trigger": r.choice(TRIG_ALL, n),
        "nystagmus": r.choice(cv.NYSTAGMUS, n), "diagnosis": r.choice(cv.DIAGNOSES, n),
        "age": np.floor(num([49, 50, 60, 61], 18, 101)),
        "duration_h": num([1 / 60, 5 / 60, 20 / 60, 12, 24, 72], 0.001, 200),
        "sbp": np.where(r.random(n) < .1, np.nan, num([120, 121], 80, 180))})
    for b in BOOLS:
        df[b] = r.random(n) < .5
    df["neuro"] = df["neuro"].astype(object)
    df.loc[r.random(n) < .1, "neuro"] = np.nan
    return df


def solve(fs):
    s = z3.Solver()
    s.add(DOMAIN + list(fs))
    return s.check() == z3.sat


# ----------------------------------------------------------------- analysis
def analyse():
    res = {"z3_version": z3.get_version_string()}

    # (1) equivalence on the whole discretised space
    cells = cv.cells_for_diagnosis("other").drop(columns="diagnosis")
    n = len(cells)
    env = env_from(cells)
    py, zz, mism = {}, {}, 0
    for dx in cv.DIAGNOSES:
        tmp = cells.assign(diagnosis=dx)
        py[dx] = cv.check_records(tmp)["admissible"].to_numpy()
        zz[dx] = evaluate(formula(dx), env, n)
        mism += int((py[dx] != zz[dx]).sum())
    rr = random_records(200000, 1)
    truth = cv.check_records(rr)["admissible"].to_numpy()
    renv = env_from(rr)
    enc = np.zeros(len(rr), bool)
    for dx in cv.DIAGNOSES:
        m = rr["diagnosis"].to_numpy() == dx
        enc[m] = evaluate(formula(dx), renv, len(rr))[m]
    res["equivalence"] = {"cells_compared": n * len(cv.DIAGNOSES), "cell_mismatches": mism,
                          "random_records": len(rr), "random_mismatches": int((truth != enc).sum()),
                          "random_admissible": int(truth.sum())}
    assert mism == 0 and res["equivalence"]["random_mismatches"] == 0, res["equivalence"]

    # (2) satisfiability, counts
    enum = json.loads((ROOT / "results" / "revision_noresample" / "enumeration_v2.json").read_text())
    res["per_diagnosis"] = {dx: {"satisfiable": solve([formula(dx)]), "admissible_cells": int(zz[dx].sum()),
                                 "matches_enumeration": int(zz[dx].sum()) == enum["valid_cells_per_diagnosis"][dx]}
                            for dx in cv.DIAGNOSES}
    res["total_admissible_cells"] = int(sum(zz[dx].sum() for dx in cv.DIAGNOSES))

    # (3) pairwise overlap of named diagnoses (SMT satisfiability and shared cells)
    pairs = []
    for a, b in itertools.combinations(NAMED, 2):
        sat = solve([formula(a), formula(b)])
        pairs.append({"a": a, "b": b, "overlap_sat": sat, "shared_cells": int((zz[a] & zz[b]).sum())})
    res["pairwise"] = {"n_pairs": len(pairs), "n_disjoint": sum(not p["overlap_sat"] for p in pairs),
                       "n_overlapping": sum(p["overlap_sat"] for p in pairs), "pairs": pairs}

    # (4) coverage and ambiguity over feature vectors
    k = np.sum([zz[dx] for dx in NAMED], axis=0)
    glob = zz["other"]
    res["coverage"] = {"feature_vectors": n, "satisfy_global_rules": int(glob.sum()),
                       "admit_a_named_diagnosis": int((k > 0).sum()),
                       "only_residual_class": int((glob & (k == 0)).sum()),
                       "admit_exactly_one_named": int((k == 1).sum()),
                       "admit_two_or_more_named": int((k >= 2).sum()),
                       "max_named_per_vector": int(k.max())}

    # (5) redundant conjuncts: implied by the other conjuncts for the same diagnosis
    red = []
    for dx in NAMED:
        cj = conjuncts(dx)
        for i, (lab, f) in enumerate(cj):
            others = [g for j, (_, g) in enumerate(cj) if j != i]
            if not solve(others + [z3.Not(f)]):
                red.append({"diagnosis": dx, "conjunct": lab, "formula": str(f).replace("\n", " ")})
    res["implied_conjuncts"] = red
    res["global_rules_binding_for"] = {
        g: [dx for dx in cv.DIAGNOSES
            if solve([f for _, f in conjuncts(dx, drop=g)] + [z3.Not(GLOBAL[g][0])])]
        for g in GLOBAL}
    res["never_binding_rules"] = [g for g, v in res["global_rules_binding_for"].items() if not v] + [
        rid for rid, (dx, fs) in RULES.items()
        if not solve([f[0] for f in GLOBAL.values()] + [z3.Not(z3.And(fs))])]

    # (6) records outside the enumerated space / looseness probes
    fc = pd.read_csv(ROOT / "results" / "revision_noresample" / "final_cohort.csv")
    res["cohort_probe"] = {
        "n": len(fc), "trigger_other_not_enumerated": int((fc.trigger == "other").sum()),
        "pppd_min_duration_h_allowed": ">72 (published criterion: >= 3 months)",
        "pppd_records_below_2160h": int(((fc.diagnosis == "pppd") & (fc.duration_h < 2160)).sum()),
        "pppd_records": int((fc.diagnosis == "pppd").sum()),
        "sbp_missing_by_layer": fc.sbp.isna().groupby(fc.layer).mean().to_dict(),
        "orthostatic_admissible_with_missing_sbp": int(((fc.diagnosis == "orthostatic_hod") & fc.sbp.isna()).sum())}
    return res


# ----------------------------------------------------------------- mutation testing
class Sites(ast.NodeTransformer):
    """Enumerate (or apply, when target is set) single mutations inside the `out` dict."""

    SWAP = {ast.GtE: ast.Gt, ast.Gt: ast.GtE, ast.LtE: ast.Lt, ast.Lt: ast.LtE, ast.Eq: ast.NotEq}
    FLIP = {ast.GtE: ast.LtE, ast.Gt: ast.Lt, ast.LtE: ast.GtE, ast.Lt: ast.Gt}
    STR = {"acute": "episodic", "episodic": "chronic", "chronic": "acute", "spontaneous": "positional",
           "positional": "head_movement", "head_movement": "orthostatic", "orthostatic": "visual",
           "visual": "positional", "peripheral": "central", "central": "peripheral", "none": "peripheral"}

    def __init__(self, target=None):
        self.target, self.count, self.sites, self.rule = target, 0, [], None

    def site(self, op, desc):
        self.sites.append((self.rule, op, desc))
        self.count += 1
        return self.count - 1 == self.target

    def visit_Compare(self, node):
        self.generic_visit(node)
        op = type(node.ops[0])
        src = ast.unparse(node)
        for kind, table in (("relational_boundary", self.SWAP), ("relational_reverse", self.FLIP)):
            if op in table and not (isinstance(node.left, ast.Name) and node.left.id == "dx"):
                if self.site(kind, src):
                    node.ops = [table[op]()]
        return node

    def visit_Constant(self, node):
        v = node.value
        if isinstance(v, str) and v in self.STR:
            if self.site("category_swap", v):
                return ast.Constant(self.STR[v])
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            for f in (0.5, 2):
                if self.site("threshold_change", f"{v} x{f}"):
                    return ast.Constant(v * f)
        return node

    def visit_BinOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, (ast.BitAnd, ast.BitOr)):
            src = ast.unparse(node)
            swapped = ast.BitOr if isinstance(node.op, ast.BitAnd) else ast.BitAnd
            if self.site("connective_swap", src):
                return ast.BinOp(node.left, swapped(), node.right)
            if self.site("drop_right_operand", src):
                return node.left
            if self.site("drop_left_operand", src):
                return node.right
        return node

    def visit_UnaryOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, ast.Invert) and not ast.unparse(node.operand).startswith("(dx"):
            if ast.unparse(node.operand) not in ("acute", "epis", "chron"):
                if self.site("remove_negation", ast.unparse(node)):
                    return node.operand
        return node

    def run(self, tree):
        for stmt in tree.body[0].body:
            is_helper = isinstance(stmt, ast.Assign) and ast.unparse(stmt.targets[0]) in (
                "sbp_low", "normal_exam")
            if is_helper:
                self.rule = ast.unparse(stmt.targets[0])
                stmt.value = self.visit(stmt.value)
            if isinstance(stmt, ast.Assign) and ast.unparse(stmt.targets[0]) == "out":
                for i, (key, val) in enumerate(zip(stmt.value.keys, stmt.value.values)):
                    self.rule = key.value
                    if isinstance(val, ast.Call):  # only(dx, cond): mutate cond; also delete rule
                        if self.site("delete_rule", key.value):
                            val.args[1] = ast.parse("dx == dx", mode="eval").body
                        else:
                            val.args[1] = self.visit(val.args[1])
                    else:  # ~timing | (cond)
                        if self.site("delete_rule", key.value):
                            stmt.value.values[i] = ast.parse("dx == dx", mode="eval").body
                        else:
                            stmt.value.values[i] = self.visit(val)
        return tree


def mutant(i):
    tree = ast.parse(inspect.getsource(cv.check_records))
    m = Sites(i)
    tree = ast.fix_missing_locations(m.run(tree))
    ns = dict(vars(cv))
    exec(compile(tree, "<mutant>", "exec"), ns)
    return ns["check_records"]


def mutation():
    listing = Sites()
    listing.run(ast.parse(inspect.getsource(cv.check_records)))
    tests = json.loads((Path(__file__).parent / "preregistered_conformance_tests.json").read_text())["tests"]
    fc = pd.read_csv(ROOT / "results" / "revision_noresample" / "final_cohort.csv")
    cells = cv.cells_for_diagnosis("other")
    cache = []
    for t in tests:
        pop = fc[fc.diagnosis == t["diagnosis"]].reset_index(drop=True)
        pop["neuro"] = pop["neuro"].astype(object)
        pert = pop.copy()
        for key, v in t["perturbation"].items():
            pert[key] = v
        cache.append((t, pop, pert))
    fc["neuro"] = fc["neuro"].astype(object)
    base = {dx: cv.check_records(cells.assign(diagnosis=dx))["admissible"].to_numpy() for dx in cv.DIAGNOSES}
    rows = []
    for i, (rule, op, desc) in enumerate(listing.sites):
        row = {"mutant": i, "rule": rule, "operator": op, "site": desc[:80]}
        try:
            f = mutant(i)
            killed = []
            for t, pop, pert in cache:
                ok = f(pop)["admissible"].all()
                for dx, exp in t["expected_admissible"].items():
                    ok &= (f(pert.assign(diagnosis=dx))["admissible"] == exp).all()
                if not ok:
                    killed.append(t["id"])
            row["killed_by_tests"] = " ".join(killed)
            row["killed_by_cohort_check"] = bool(not f(fc)["admissible"].all())
            # a per-diagnosis rule can only change verdicts for its own label
            helper = {"sbp_low": "orthostatic_hod", "normal_exam": "pppd"}
            own = helper.get(rule) or (RULES[rule][0] if rule in RULES else None)
            row["cells_changed"] = int(sum((f(cells.assign(diagnosis=dx))["admissible"].to_numpy() != base[dx]).sum()
                                           for dx in ([own] if own else cv.DIAGNOSES)))
            row["error"] = ""
        except Exception as ex:  # a mutant that cannot run counts as detected, listed separately
            row.update(killed_by_tests="", killed_by_cohort_check=False, cells_changed=-1, error=type(ex).__name__)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "mutation.csv", index=False)
    live = df[(df.error == "") & (df.cells_changed > 0)]
    by_test = live.killed_by_tests != ""
    summary = {"mutants": len(df), "errored": int((df.error != "").sum()),
               "equivalent_on_discretised_space": int(((df.error == "") & (df.cells_changed == 0)).sum()),
               "non_equivalent": len(live),
               "killed_by_12_tests": int(by_test.sum()),
               "killed_by_cohort_check": int(live.killed_by_cohort_check.sum()),
               "killed_by_tests_or_cohort_check": int((by_test | live.killed_by_cohort_check).sum()),
               "killed_by_enumeration_counts": len(live),
               "by_operator": {op: {"n": len(g), "tests": int((g.killed_by_tests != "").sum()),
                                    "cohort": int(g.killed_by_cohort_check.sum()),
                                    "either": int(((g.killed_by_tests != "") | g.killed_by_cohort_check).sum())}
                               for op, g in live.groupby("operator")},
               "undetected_by_tests_and_cohort_by_rule":
                   live[~(by_test | live.killed_by_cohort_check)].rule.value_counts().to_dict()}
    return summary


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    res = analyse()
    (OUT / "sat_analysis.json").write_text(json.dumps(res, indent=2, default=float))
    print("analysis saved", flush=True)
    res["mutation"] = mutation()
    (OUT / "sat_analysis.json").write_text(json.dumps(res, indent=2, default=float))
    brief = {k: v for k, v in res.items() if k != "pairwise"}
    print(json.dumps(brief, indent=1, default=float))
    print({k: v for k, v in res["pairwise"].items() if k != "pairs"})
    print([(p["a"], p["b"], p["shared_cells"]) for p in res["pairwise"]["pairs"] if p["overlap_sat"]])
