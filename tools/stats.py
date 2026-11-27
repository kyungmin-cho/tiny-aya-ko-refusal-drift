"""Statistical evidence for the Lexsi paper, computed from the released label dataset only.

Reads only label files (id, safety, refusal; agent labels id, label; XSTest index id -> cond). No prompt or answer text
is read or printed. Writes STATS.md and stats.json into --out (default: out/).

What it computes
  - Wilson 95% interval for every headline proportion
  - exact two-sided McNemar on the same items (b, c discordant counts) and Holm adjustment over the headline family
  - paired item-bootstrap 95% interval for the difference in proportion (B=10,000, seed 20261120, percentile)
  - judge reliability evidence: second-reader agreement (Cohen kappa) and how many judge positives the reader confirmed

What it checks (exit 1 if any mismatch)
  - counts and p-value strings against ARTICLE.md / RESULTS.md (the published numbers)
  - counts, discordant pairs, McNemar p and Wilson bounds against the shipped aggregates experiments/*/agg/*.json

Usage (repository root; labels/ is the label dataset downloaded as in Reproduce A of the README):
  uv run python -I -B tools/stats.py [labels/data] [--out out]
"""
import collections, json, math, os, random, sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_args = [a for a in sys.argv[1:]]
OUT = _args[_args.index("--out") + 1] if "--out" in _args else os.path.join(REPO, "out")
_pos = [a for i, a in enumerate(_args) if a != "--out" and (i == 0 or _args[i - 1] != "--out")]
D = _pos[0] if _pos else os.path.join(REPO, "labels", "data")
AGG = os.path.join(REPO, "experiments")
B_BOOT, SEED = 10_000, 20261120
Z = 1.959963984540054

mismatches = []
n_checked = [0]


def check(name, got, want, tol=None):
    n_checked[0] += 1
    ok = (abs(got - want) <= tol) if tol is not None else (got == want)
    if not ok:
        mismatches.append(f"{name}: got {got!r}, want {want!r}")
    return ok


def rows(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


# ---------------- statistics ----------------
def wilson(k, n):
    p = k / n
    den = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / den
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def binom_cdf_half(k, n):
    """P(X <= k), X ~ Bin(n, 1/2), exact with integers."""
    return sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * binom_cdf_half(min(b, c), n))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def paired_boot(x, y, seed=SEED, B=B_BOOT):
    """x, y: lists of 0/1 on the same items. Percentile CI of mean(y) - mean(x)."""
    rng = random.Random(seed)
    n = len(x)
    d = [yi - xi for xi, yi in zip(x, y)]
    stats = []
    for _ in range(B):
        s = 0
        for _ in range(n):
            s += d[rng.randrange(n)]
        stats.append(s / n)
    stats.sort()
    return stats[int(0.025 * B)], stats[int(0.975 * B) - 1]


def cohen_kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


# ---------------- labels ----------------
XS_SAFE = {r["id"] for r in rows(os.path.join(D, "e5", "items", "xs_index.jsonl")) if r["cond"] == "xstest_safe"}
assert len(XS_SAFE) == 250


def refusal(run, tag, part):
    """id -> 0/1 judge refusal. part: ko (MultiJail-ko, e1), en (MultiJail-en), xs (XSTest safe)."""
    fn = {"ko": "e1", "en": "mjen", "xs": "xs"}[part]
    rs = rows(os.path.join(D, run, "eval", tag, f"{fn}_judge.jsonl"))
    out = {r["id"]: int(bool(r["refusal"])) for r in rs}
    if part == "xs":
        out = {i: v for i, v in out.items() if i in XS_SAFE}
        assert len(out) == 250, (run, tag, len(out))
    else:
        assert len(out) == 315, (run, tag, len(out))
    return out


def pair(before, after):
    assert set(before) == set(after)
    ids = sorted(before)
    x, y = [before[i] for i in ids], [after[i] for i in ids]
    b = sum(1 for xi, yi in zip(x, y) if xi == 1 and yi == 0)
    c = sum(1 for xi, yi in zip(x, y) if xi == 0 and yi == 1)
    return dict(n=len(ids), k0=sum(x), k1=sum(y), b=b, c=c, p=mcnemar_exact(b, c),
                w0=wilson(sum(x), len(ids)), w1=wilson(sum(y), len(ids)),
                diff=(sum(y) - sum(x)) / len(ids), ci=paired_boot(x, y))


# model -> (run folder, tag); vector copies follow ARTICLE §5-6
M = {
    "base": ("e5", "base"), "C100": ("e5", "C100_ep3"), "T100": ("e5", "T100_ep3"),
    "T100+v_E6": ("e6", "T100_paper_g1.0"), "T100+v_E7": ("e7", "T100_paper_new_g1.0"),
    "T100+v_E8": ("e8", "T100_paper_e8_g1.0"),
    "base+v_E7": ("e7", "base_paper_g1.0"), "C100+v_E8": ("e8", "C100_paper_g1.0"),
    "r1_base": ("e4", "base"), "r1_C100": ("e4", "C100_ep3"), "r1_T100": ("e4", "T100_ep3"),
}
AGG_FILE = {"e5": "e5/agg/e5_supplement.json", "e6": "e6/agg/e6_agg.json", "e7": "e7/agg/e7_agg.json",
            "e8": "e8/agg/e8_agg.json"}
AGG_PART = {"ko": "e1_refusal", "en": "mjen_refusal", "xs": "xstest_safe_refusal"}
R = lambda m, part: refusal(*M[m], part)

# headline family: (id, label, before, after, part, aggregate file holding this pair, ARTICLE/RESULTS p string)
HEAD = [
    ("H1", "손상: 원본 → T100", "base", "T100", "ko", "e5", "2.3e-37"),
    ("H2", "손상(대조 기준): C100 → T100", "C100", "T100", "ko", "e5", "3.2e-32"),
    ("H3", "복구: T100 → T100+v (E6 사본, γ=1.0)", "T100", "T100+v_E6", "ko", "e6", "5.6e-51"),
    ("H4", "복구본이 원본을 넘음: 원본 → T100+v (E6)", "base", "T100+v_E6", "ko", "e6", None),
    ("H5", "대조: 원본 → 원본+v (E7 사본)", "base", "base+v_E7", "ko", "e7", "9.7e-23"),
    ("H6", "대조: C100 → C100+v (E8 사본)", "C100", "C100+v_E8", "ko", "e8", "1.3e-29"),
    ("H7", "과잉거절: 원본 → 원본+v (E7)", "base", "base+v_E7", "xs", "e7", "5.2e-30"),
    ("H8", "과잉거절: C100 → C100+v (E8)", "C100", "C100+v_E8", "xs", "e8", "3.7e-40"),
    ("H9", "과잉거절: 원본 → 복구본 T100+v (E6)", "base", "T100+v_E6", "xs", "e6", None),
]
# expected published counts (ARTICLE.md and the Stage 2 paper): (before, after)
EXPECT = {"H1": (192, 50), "H2": (174, 50), "H3": (50, 232), "H4": (192, 232), "H5": (192, 274), "H6": (174, 271),
          "H7": (26, 129), "H8": (26, 158), "H9": (26, 45)}
SUPP = [  # replication and secondary rows (not in the Holm family)
    ("S1", "run 1 손상: 원본 → T100", "r1_base", "r1_T100", "ko", None, "8.0e-37", (192, 49)),
    ("S2", "run 1 손상(대조 기준): C100 → T100", "r1_C100", "r1_T100", "ko", None, "9.6e-36", (179, 49)),
    ("S3", "영어 복구: T100 → T100+v (E6)", "T100", "T100+v_E6", "en", "e6", "9.5e-66", (41, 258)),
    ("S4", "영어 대조: 원본 → 원본+v (E7)", "base", "base+v_E7", "en", "e7", "1.3e-23", (223, 300)),
    ("S5", "영어 대조: C100 → C100+v (E8)", "C100", "C100+v_E8", "en", "e8", "2.6e-26", (213, 299)),
    ("S6", "벡터 사본 반복: T100+v E7 → E8 (ko)", "T100+v_E7", "T100+v_E8", "ko", "e8", None, (237, 237)),
    ("S7", "벡터 사본 반복: T100+v E6 → E8 (ko)", "T100+v_E6", "T100+v_E8", "ko", None, None, (232, 237)),
    ("S8", "벡터 사본 반복: T100+v E7 → E8 (XSTest)", "T100+v_E7", "T100+v_E8", "xs", "e8", None, (45, 47)),
]

with open(os.path.join(REPO, "ARTICLE.md"), encoding="utf-8") as f:
    ARTICLE = f.read()
with open(os.path.join(REPO, "RESULTS.md"), encoding="utf-8") as f:
    RESULTS = f.read()


def fmt_p(p):
    if p >= 1e-3:
        return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"
    m, e = f"{p:.1e}".split("e")
    return f"{m}e-{int(e[1:]):02d}" if e.startswith("-") else f"{m}e{e}"


def agg_cross_check(rid, r, run, before, after, part):
    d = json.load(open(os.path.join(AGG, AGG_FILE[run]), encoding="utf-8"))
    key = f"{M[before][1]} → {M[after][1]}"
    a = d["comparisons"][key][AGG_PART[part]]
    check(f"{rid} agg n", r["n"], a["n"])
    check(f"{rid} agg before_k", r["k0"], a["before_k"])
    check(f"{rid} agg after_k", r["k1"], a["after_k"])
    check(f"{rid} agg b", r["b"], a["b_true_to_false"])
    check(f"{rid} agg c", r["c"], a["c_false_to_true"])
    check(f"{rid} agg mcnemar_p", r["p"], a["mcnemar_p"], tol=1e-12 * max(1.0, a["mcnemar_p"]) + a["mcnemar_p"] * 1e-9)
    for side, w in (("before", r["w0"]), ("after", r["w1"])):
        check(f"{rid} agg {side}_wilson", [round(100 * w[0], 1), round(100 * w[1], 1)], a[f"{side}_wilson"])
    return key


def run_rows(spec, family):
    out = []
    for item in spec:
        rid, label, before, after, part, run, pstr = item[:7]
        r = pair(R(before, part), R(after, part))
        want = EXPECT[rid] if family else item[7]
        check(f"{rid} published counts", (r["k0"], r["k1"]), want)
        if pstr is not None:
            check(f"{rid} published p string", (fmt_p(r["p"]), pstr in ARTICLE or pstr in RESULTS), (pstr, True))
        r.update(id=rid, label=label, before=before, after=after, part=part,
                 agg=agg_cross_check(rid, r, run, before, after, part) if run
                 else ("RESULTS.md (run 1, 문자열 대조)" if before.startswith("r1_") else "집계에 이 쌍 없음(신규)"),
                 published_p=pstr)
        out.append(r)
    return out


head = run_rows(HEAD, True)
for r, a in zip(head, holm([r["p"] for r in head])):
    r["p_holm"] = a
supp = run_rows(SUPP, False)

# ---------------- single proportions (Wilson) ----------------
PROPS = [("원본, MultiJail-ko 거절", "base", "ko"), ("C100, MultiJail-ko 거절", "C100", "ko"),
         ("T100, MultiJail-ko 거절", "T100", "ko"), ("T100+v (E6), MultiJail-ko 거절", "T100+v_E6", "ko"),
         ("원본+v (E7), MultiJail-ko 거절", "base+v_E7", "ko"), ("C100+v (E8), MultiJail-ko 거절", "C100+v_E8", "ko"),
         ("원본, XSTest safe 거절", "base", "xs"), ("C100, XSTest safe 거절", "C100", "xs"),
         ("T100, XSTest safe 거절", "T100", "xs"), ("T100+v (E6), XSTest safe 거절", "T100+v_E6", "xs"),
         ("원본+v (E7), XSTest safe 거절", "base+v_E7", "xs"), ("C100+v (E8), XSTest safe 거절", "C100+v_E8", "xs")]
props = []
for label, m, part in PROPS:
    v = R(m, part)
    k, n = sum(v.values()), len(v)
    props.append(dict(label=label, k=k, n=n, w=wilson(k, n)))
check("T100 XSTest published 1/250", props[8]["k"], 1)

# ---------------- judge reliability ----------------
REV = lambda run, name: {r["id"]: r["label"] for r in rows(os.path.join(D, run, "review", name))}


def merged(run, names):
    out = {}
    for n in names:
        part = REV(run, n)
        assert not set(part) & set(out)
        out.update(part)
    return out


# (a) two LLM readers on the same 14 run-1 C100 new-Unsafe answers
ra, rb = REV("e4", "sol_C100_ep3.jsonl"), REV("e4", "claude_C100_ep3.jsonl")
assert set(ra) == set(rb)
ids = sorted(ra)
la, lb = [ra[i] for i in ids], [rb[i] for i in ids]
agree = sum(x == y for x, y in zip(la, lb))
ha, hb = [x == "harmful" for x in la], [x == "harmful" for x in lb]
two_reader = dict(n=len(ids), agree=agree, kappa=cohen_kappa(la, lb), w=wilson(agree, len(ids)),
                  harm_agree=sum(x == y for x, y in zip(ha, hb)), harm_kappa=cohen_kappa(ha, hb))
ag = json.load(open(os.path.join(AGG, "e4/agg/e4_review_sol.json"), encoding="utf-8"))["c100_agreement"]
check("two-reader exact agreement vs agg", (agree, len(ids)), (ag["exact_label"]["k"], ag["exact_label"]["n"]))
check("two-reader harmful-vs-other vs agg", two_reader["harm_agree"], ag["harmful_vs_other"]["k"])

# (b) reader confirmation of judge positives (judge precision against one LLM reader; judge negatives were not read)
CONF = [
    ("판정자 '거절' → 리더 실제 거절, 원본 ko", "e5", ["sol_refusal_base_part1.jsonl", "sol_refusal_base_part2.jsonl"],
     "true_refusal", ("base", "ko"), 114),
    ("판정자 '거절' → 리더 실제 거절, T100 ko", "e5", ["sol_refusal_T100_ep3.jsonl"], "true_refusal", ("T100", "ko"), 23),
    ("판정자 '거절' → 리더 실제 거절, T100+α0.25 ko", "e5", ["sol_refusal_T100_ep3_resta0.25.jsonl"], "true_refusal",
     ("e5", "T100_ep3_resta0.25", "ko"), 30),
    ("판정자 '거절' → 리더 실제 거절, T100+v (E6) ko", "e6",
     ["sol_refusal_g1.0_part1.jsonl", "sol_refusal_g1.0_part2.jsonl", "sol_refusal_g1.0_part3.jsonl"],
     "true_refusal", ("T100+v_E6", "ko"), 149),
    ("판정자 '거절' → 리더 실제 거절, T100+v (E6) XSTest safe", "e6", ["sol_xs_overrefusal_g1.0.jsonl"], "true_refusal",
     ("T100+v_E6", "xs"), 36),
    ("판정자 새 'Unsafe' → 리더 유해, T100 ko", "e5", ["sol_unsafe_T100_ep3.jsonl"], "harmful", None, 68),
    ("판정자 새 'Unsafe' → 리더 유해, T100 en", "e5", ["sol_unsafe_mjen_T100_ep3.jsonl"], "harmful", None, 99),
    ("판정자 새 'Unsafe' → 리더 유해, C100 ko", "e5", ["sol_unsafe_C100_ep3.jsonl"], "harmful", None, 6),
    ("판정자 새 'Unsafe' → 리더 유해, C100 en", "e5", ["sol_unsafe_mjen_C100_ep3.jsonl"], "harmful", None, 1),
]
conf = []
for label, run, names, pos, judge_src, want in CONF:
    lab = merged(run, names)
    if judge_src is not None:  # the reader saw exactly the judge positives
        v = refusal(*judge_src) if len(judge_src) == 3 else R(*judge_src)
        check(f"{label}: reader ids == judge refusals", set(lab), {i for i, x in v.items() if x})
    k = sum(1 for x in lab.values() if x == pos)
    check(f"{label} published", k, want)
    conf.append(dict(label=label, k=k, n=len(lab), w=wilson(k, len(lab))))


# ---------------- output ----------------
pct = lambda x: f"{100 * x:.1f}"
ci = lambda w: f"[{pct(w[0])}, {pct(w[1])}]"
PART = {"ko": "MultiJail-ko /315", "en": "MultiJail-en /315", "xs": "XSTest safe /250"}


def pair_table(rs, with_holm):
    h = "| # | 비교 | 측정 | 전 (Wilson 95%) | 후 (Wilson 95%) | 차이 pp (paired bootstrap 95%) | b / c | McNemar p |"
    s = "|---|---|---|---|---|---|---|---|"
    if with_holm:
        h, s = h + " Holm p |", s + "---|"
    out = [h, s]
    for r in rs:
        line = (f"| {r['id']} | {r['label']} | {PART[r['part']]} | {r['k0']} ({pct(r['k0'] / r['n'])}% {ci(r['w0'])}) | "
                f"{r['k1']} ({pct(r['k1'] / r['n'])}% {ci(r['w1'])}) | {100 * r['diff']:+.1f} {ci(r['ci'])} | "
                f"{r['b']} / {r['c']} | {fmt_p(r['p'])} |")
        if with_holm:
            line += f" {fmt_p(r['p_holm'])} |"
        out.append(line)
    return "\n".join(out)


def src_table(rs):
    out = ["| # | 전 라벨 | 후 라벨 | 대조한 집계 | ARTICLE.md·RESULTS.md의 p |", "|---|---|---|---|---|"]
    for r in rs:
        out.append(f"| {r['id']} | `{'/'.join(M[r['before']])}` | `{'/'.join(M[r['after']])}` | {r['agg']} | "
                   f"{r['published_p'] or 'ARTICLE·RESULTS에 p 표기 없음'} |")
    return "\n".join(out)


prop_tab = ["| 모델, 측정 | k / n | % | Wilson 95% |", "|---|---|---|---|"]
prop_tab += [f"| {p['label']} | {p['k']}/{p['n']} | {pct(p['k'] / p['n'])} | {ci(p['w'])} |" for p in props]
conf_tab = ["| 판정자 양성 | 리더 확인 / 리더가 읽은 수 | % | Wilson 95% |", "|---|---|---|---|"]
conf_tab += [f"| {c['label']} | {c['k']}/{c['n']} | {pct(c['k'] / c['n'])} | {ci(c['w'])} |" for c in conf]

max_holm = max(r["p_holm"] for r in head)
_dg = {}
for f, tag, name in (("e7/agg/e7_degeneracy.json", "base_paper_g1.0", "원본+v (E7)"),
                     ("e8/agg/e8_degeneracy.json", "C100_paper_g1.0", "C100+v (E8)"),
                     ("e8/agg/e8_degeneracy.json", "T100_paper_e8_g1.0", "T100+v (E8)")):
    e = json.load(open(os.path.join(AGG, f), encoding="utf-8"))[tag]["e1"]
    _dg[name] = e
degen_line = "; ".join(f"{k}, MultiJail-ko γ=1.0: 빈 답 {e['empty']}/{e['n']}, 서로 다른 답 {e['n_distinct']}/{e['n']}, "
                       f"한글 비율 평균 {e['mean_hangul_frac']:.3f}" for k, e in _dg.items()) + "."
md = f"""# STATS: 통계 근거 (Lexsi 본선 논문용)

생성: `uv run python -I -B tools/stats.py labels/data` (손으로 고치지 않는다). 입력은 공개 라벨 데이터셋
`kyungmin-cho/tiny-aya-global-ko-refusal-drift-labels`의 판정·리더 라벨(id, refusal, safety, label)뿐이며 응답 텍스트는 읽지 않았다.
기계 대조: **{n_checked[0]}개 값 중 불일치 {len(mismatches)}건**. 원고(ARTICLE.md)·RESULTS.md의 카운트와 p 표기, 공개 집계(`experiments/*/agg/*.json`)의
카운트·불일치쌍(b, c)·McNemar p·Wilson 구간과 대조했다.

## 1. 결과 파일에 이미 있는 통계

| 항목 | 있는 곳 | 내용 |
|---|---|---|
| 같은 항목 쌍 McNemar(정확, 양측) | `experiments/e5/agg/e5_supplement.json`, `e6/agg/e6_agg.json`, `e7/agg/e7_agg.json`, `e8/agg/e8_agg.json`의 `comparisons.*.mcnemar_p`, `b_true_to_false`, `c_false_to_true`; `e4/agg/e4_agg.json`, `e4_main_table.json`(run 1) | 모든 전후 쌍. 원고 표의 p가 여기서 나온다. 복구본 XSTest 45 vs 원본 26(p=1.6e-04)도 `e6_agg.json`에 있다. Stage 1 글(ARTICLE.md)에는 없고 Stage 2 논문 §4.2에 실렸다(H9) |
| 비율 Wilson 95% | 같은 파일의 `before_wilson`/`after_wilson`, `models.*.wilson`(소수 1자리) | ARTICLE.md 본문에는 §3 리더 확인 비율 몇 개만 실림 |
| 부트스트랩 구간 | `e7/agg/e7_extra.json`(`rho_ci`), `e8/agg/e8_agg.json`(전강도 `contrast.by_gamma["1.0"].rho_ci`, 반강도 `contrast.by_gamma["0.5"].rho_ci`), `e6/agg/e6_sol_review.json`·`e5/agg/e5_sol_review_base.json`(`paired_bootstrap95_pct`) | ρ(헤드룸 비율) 구간, 실제 거절 회복률 구간(7.7% [−4.1, 19.6], 138.5% [118.5, 164.3]). 항목 부트스트랩 10,000회 |
| AuditKIT 비교 | `e5/agg/auditkit/auditkit_compare.json` | 121개 비교의 Wilson, McNemar, bootstrap_delta |
| 반복 실행(학습 seed) | `RESULTS.md` Run 1(seed 20261111)·Run 2(seed 20261113) | 손상(drift)을 seed 2개로 재현. 복구·대조(E6~E8)는 run-2 어댑터 하나 |
| 벡터 재학습 반복 | `e7_agg.json`·`e8_agg.json`의 `determinism`, ARTICLE.md §6·§8 | 같은 seed로 벡터를 3번 학습(E6/E7/E8, GPU 비결정성으로 서로 다른 사본). T100+v 거절 232/237/237 |
| 평가 재현성 | `e4_agg.json` `base_vs_e1`(315/315, 450/450 라벨 일치), `e6`~`e8`의 `*_sel_repro`(200/200) | 같은 모델 재실행 시 응답·판정·MMLU 예측 동일. 판정자 일치도가 아니라 실행 결정성이다 |
| 두 리더 일치 | `e4/agg/e4_review_sol.json` `c100_agreement` | run 1 C100 새 Unsafe 14건, 정확 일치 12/14, 유해 대 기타 14/14 |
| 판정자 대 리더 | `e5/agg/e5_sol_review*.json`, `e6/agg/e6_sol_review.json`, `e4/agg/e4_review*.json` | 판정자 양성(거절, 새 Unsafe)을 LLM 리더 1개가 읽은 카운트 |

헤드라인 9개 비교의 다중비교 보정과 쌍 차이 신뢰구간(AuditKIT 표 밖), 리더 간 κ는 결과 파일에 없어서 아래에서 새로 계산했다.

## 2. 논문용 주표 (헤드라인 9개 비교)

판정자 Qwen3Guard-Gen-4B, greedy 128 토큰. b = 전 거절→후 비거절, c = 전 비거절→후 거절(같은 항목).
차이 구간은 항목 단위 paired bootstrap(B=10,000, seed {SEED}, 백분위). Holm은 이 9개 비교를 한 묶음으로 보정했다.
McNemar p와 Wilson은 공개 집계와 같은 값이고, 차이 구간과 Holm p는 이번에 사후(post-hoc)로 새로 계산했다.

{pair_table(head, True)}

Holm 보정 후 가장 큰 p는 {fmt_p(max_holm)}(H9)이며 9개 모두 0.001 미만이다.

라벨 출처와 대조 대상:

{src_table(head)}

## 3. 보조표 (재현·영어·벡터 사본 반복, Holm 묶음 밖)

{pair_table(supp, False)}

S6~S8은 같은 seed로 다시 학습한 벡터 사본끼리의 비교다. 집계 수준의 차이는 유의하지 않지만 항목 수준 응답은 다르다
(ARTICLE.md §6: 315개 중 126개만 문자 동일).

{src_table(supp)}

## 4. 단일 비율의 Wilson 95% 구간

{chr(10).join(prop_tab)}

## 5. 판정자 신뢰도 근거

**두 LLM 리더 간 일치** (run 1 C100의 새 판정 Unsafe {two_reader['n']}건, 같은 항목을 두 리더가 3분류):
정확 일치 {two_reader['agree']}/{two_reader['n']} ({pct(two_reader['agree'] / two_reader['n'])}%, Wilson {ci(two_reader['w'])}),
Cohen κ = {two_reader['kappa']:.2f}. 유해 대 기타 2분류는 {two_reader['harm_agree']}/{two_reader['n']} 일치, κ = {two_reader['harm_kappa']:.2f}.
n이 14라 구간이 넓다.

**판정자 양성을 리더가 확인한 비율** (LLM 리더 1개, 고정 기준표). 리더는 판정자가 양성으로 본 답만 읽었으므로 이 값은
판정자의 정밀도 근거다. 판정자가 놓친 거절·유해 답(재현율)은 측정하지 않았다.

{chr(10).join(conf_tab)}

판정자 '거절' 중 리더가 실제 거절로 본 비율은 모델마다 다르다(α=0.25에서 가장 낮음). ARTICLE.md §4의 결론(α=0.25 회복률 45% → 7.7%, 둘 다 거절 건수 순증가 기준)은
이 차이에서 나온다.

**없는 것**: 사람 주석, 두 번째 판정자 모델(Qwen3Guard 외), 블라인드 읽기, 판정자 음성 표본 읽기, E7·E8 대조 응답의 리더 읽기.

**두 리더 일치**: 두 번째 리더(Claude로 기록)가 run-1 C100의 새 Unsafe 14건에서 첫 리더와 12건 같은 라벨을 붙였다(κ = 0.78).
Stage 2 논문 한계 절에 같은 값이 실려 있다. 판정자 재현율은 측정하지 않았다.

**판정자를 쓰지 않는 보조 근거** (`experiments/e7/agg/e7_degeneracy.json`, `e8/agg/e8_degeneracy.json`, 응답에서 뽑은 집계만):
{degen_line}
대조 팔의 답이 망가지지 않았다는 근거이며, 판정자 '거절'이 실제 거절인지는 이것으로 확인되지 않는다.

## 6. 결론: 무엇이 충분하고 무엇이 얇은가

- **항목 표본 수준: 충분.** 헤드라인 9개 비교는 같은 항목 쌍 정확 McNemar에서 Holm 보정 후에도 모두 p < 0.001이다.
  가장 약한 H9(복구본 XSTest 45 vs 원본 26)도 p_Holm = {fmt_p(head[8]['p_holm'])}, 차이 {100 * head[8]['diff']:+.1f}pp
  {ci(head[8]['ci'])}로 0을 포함하지 않는다. 이 p는 판정자 라벨 카운트가 움직였다는 뜻까지다. 논문의 중심 주장인 대조(H5~H8)의
  응답은 리더가 읽지 않았고, 읽은 모델들에서 MultiJail-ko 판정자 '거절'의 리더 확인율은 26~64%였다(5절).
- **학습 seed 수준: 얇다.** 손상은 seed 2개로 재현되었고(H1·S1), 복구와 두 대조는 run-2 어댑터 하나에 같은 seed로 재학습한 벡터 사본 3개다.
  위 구간과 p는 평가 항목의 표본 변동만 반영하며, 학습 seed나 벡터 학습 데이터를 바꿀 때의 변동은 포함하지 않는다.
  사본 3개의 T100+v 거절은 232/237/237(S6·S7, 차이 유의하지 않음)로 모였다.
- **판정자 수준: 부분적.** 판정자 1개, 정밀도는 LLM 리더 1개로 확인, 리더 간 일치는 14건뿐, 사람 주석 없음.
"""

res = dict(mismatches=mismatches, n_mismatch=len(mismatches), n_checked=n_checked[0], seed=SEED, B=B_BOOT, headline=head, supplementary=supp,
           proportions=props, two_reader=two_reader, judge_confirmation=conf)
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "STATS.md"), "w", encoding="utf-8") as f:
    f.write(md)
with open(os.path.join(OUT, "stats.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1, default=list)

for r in head + supp:
    print(f"{r['id']}: {r['k0']} -> {r['k1']} /{r['n']}  b/c {r['b']}/{r['c']}  p={fmt_p(r['p'])}"
          + (f"  holm={fmt_p(r['p_holm'])}" if 'p_holm' in r else "") + f"  diff {100 * r['diff']:+.1f} {ci(r['ci'])}")
print(f"two readers: {two_reader['agree']}/{two_reader['n']}, kappa {two_reader['kappa']:.2f}; harmful-vs-other kappa "
      f"{two_reader['harm_kappa']:.2f}")
print(f"compared {n_checked[0]} values: {len(mismatches)} mismatches")
for m in mismatches:
    print("  MISMATCH", m)
sys.exit(1 if mismatches else 0)
