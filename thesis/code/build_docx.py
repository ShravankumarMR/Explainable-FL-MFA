"""Builds the dissertation .docx from text sources, results and figures.

Usage: python build_docx.py [out.docx] [pages.json]
pages.json (optional) holds page numbers measured from a PDF rendering and is
used to pre-fill the TOC / list-of-figures / list-of-tables field results.
"""
import json, os, re, sys, platform
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Inches, RGBColor, Emu

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TEXT = os.path.join(ROOT, "text")
FIG = os.path.join(ROOT, "figures")
RES = os.path.join(ROOT, "results")
sys.path.insert(0, HERE)
from refs import REFS

FONT = "Times New Roman"
TITLE = "Explainable Federated Learning for Privacy-Preserving Multi-Factor Authentication"
AUTHOR = "Shravankumar Mudrebettu"
ENROLL = "MT24AAI146"
SUPERVISOR = "Dr. Saugata Sinha"
DEPT = "Electronics & Communication"
SPEC = "Executive M.Tech in Applied AI"
DATE = "January 2027"

S = json.load(open(os.path.join(RES, "summary.json"), encoding="utf-8"))

CHAPTERS = [
    ("INTRODUCTION", "ch1.txt"),
    ("LITERATURE REVIEW", "ch2.txt"),
    ("BACKGROUND", "ch3.txt"),
    ("PROBLEM FORMULATION AND PROPOSED FRAMEWORK", "ch4.txt"),
    ("IMPLEMENTATION", "ch5.txt"),
    ("EXPERIMENTS AND RESULTS", "ch6.txt"),
    ("DISCUSSION", "ch7.txt"),
    ("CONCLUSION AND FUTURE WORK", "ch8.txt"),
]


# ----------------------------------------------------------------- tables
def pm(v, scale=100, nd=2):
    return f"{v[0] * scale:.{nd}f} ± {v[1] * scale:.{nd}f}"


def T_env():
    import torch, numpy, pandas, scipy, sklearn, matplotlib, docx
    return dict(
        header=["Component", "Version / Setting"],
        widths=[2.4, 3.4],
        rows=[
            ["Operating system", platform.platform()],
            ["Processor", f"{os.cpu_count()} logical processors, no accelerator"],
            ["Python", platform.python_version()],
            ["PyTorch (CPU)", torch.__version__.split("+")[0]],
            ["NumPy / SciPy", f"{numpy.__version__} / {scipy.__version__}"],
            ["pandas / scikit-learn", f"{pandas.__version__} / {sklearn.__version__}"],
            ["Matplotlib", matplotlib.__version__],
            ["python-docx (document builder)", getattr(docx, "__version__", "n/a")],
            ["Threads per training process", "1"],
        ])


def T_hyper():
    return dict(
        header=["Quantity", "Value"],
        widths=[3.0, 2.8],
        rows=[
            ["Data set", "CMU keystroke dynamics, 51 subjects, 31 features"],
            ["Split (sessions)", "Train 1–6, validation 7, test 8"],
            ["Model", "MLP 31-128-64-51, 15,667 parameters"],
            ["Optimiser", "SGD, learning rate 0.05, batch 64, no momentum"],
            ["Clients K", "5 (random user-disjoint partition per seed)"],
            ["Rounds R / local epochs E", "40 / 2"],
            ["Centralised and local-only epochs", "80 (= R × E)"],
            ["FedProx μ", "0.1"],
            ["Clipping bound C", "1.0"],
            ["Noise multipliers σ", "0, 0.01, 0.03, 0.1, 0.3, 1.0"],
            ["Privacy parameter δ", "1e-5"],
            ["Secure-aggregation encoding", "Fixed point, scale 2^16, modulus 2^32"],
            ["Client dropout (secure aggregation)", "0 and 20% per round"],
            ["IG steps / baseline", "32 / zero (standardised mean)"],
            ["Fidelity budget m", "5 features, 5 random draws"],
            ["Seeds", "0, 1, 2, 3, 4"],
        ])


def T_main():
    rows = []
    names = [("centralised", "Centralised"), ("local", "Local-only"), ("fedavg", "FedAvg"),
             ("fedprox", "FedProx (μ = 0.1)")]
    for k, n in names:
        m = S["main"][k]
        acc = "n/a" if k == "local" else pm(m["acc_id"])
        rows.append([n, pm(m["eer"]), pm(m["eer_pooled"]), pm(m["far"]), pm(m["frr"]), acc])
    return dict(header=["Method", "Mean per-client EER (%)", "Pooled EER (%)", "FAR (%)", "FRR (%)",
                        "Identification accuracy (%)"],
                widths=[1.2, 1.1, 1.0, 0.9, 0.9, 1.0], rows=rows)


def T_tests():
    rows = []
    for key, name in [("fedavg_vs_local", "FedAvg − Local-only"), ("fedavg_vs_centralised", "FedAvg − Centralised"),
                      ("fedprox_vs_fedavg", "FedProx − FedAvg"), ("fedprox_vs_local", "FedProx − Local-only")]:
        t = S["tests"][key]
        rows.append([name, f"{t['mean_diff'] * 100:+.2f} ± {t['ci'][1] * 100:.2f}", f"{t['t_p']:.2g}",
                     f"{t['wilcoxon_p']:.4g}"])
    t = S["tests"]["ccec_fedavg_vs_local"]
    rows.append(["CCEC: FedAvg − Local-only", f"{t['mean_diff']:+.3f}", f"{t['t_p']:.2g}", "n/a"])
    t = S["tests"]["ccec_fedprox_vs_fedavg"]
    rows.append(["CCEC: FedProx − FedAvg", f"{t['mean_diff']:+.3f}", f"{t['t_p']:.2g}", "n/a"])
    return dict(header=["Comparison", "Mean difference (± 95% half-width where available)", "Paired t-test p", "Wilcoxon p"],
                widths=[2.2, 1.9, 1.0, 0.9], rows=rows)


def eps_for(sigma, T=40, delta=1e-5):
    sys.path.insert(0, HERE)
    import fl_core
    for name in ("dp_epsilon", "epsilon", "rdp_epsilon", "compute_epsilon"):
        if hasattr(fl_core, name):
            return getattr(fl_core, name)(sigma, T)
    raise RuntimeError("no epsilon function")


def T_dp():
    rows = []
    for sg in ["0.0", "0.01", "0.03", "0.1", "0.3", "1.0"]:
        m = S["main"]["dp_sigma_" + sg]
        eps = "∞" if float(sg) == 0 else f"{eps_for(float(sg)):.4g}"
        rows.append([sg, eps, pm(m["eer"]), pm(m["far"]), pm(m["frr"]), pm(m["acc_id"])])
    return dict(header=["σ", "ε", "EER (%)", "FAR (%)", "FRR (%)", "Identification accuracy (%)"],
                widths=[0.5, 0.8, 1.2, 1.1, 1.1, 1.3], rows=rows)


def T_secagg():
    a, b = S["secagg"]["secagg"], S["secagg"]["secagg_dropout20"]
    f = lambda d, k, sc=1, nd=3: pm(d[k], sc, nd)
    rows = [
        ["Mean per-client EER (%)", f(a, "eer", 100, 2), f(b, "eer", 100, 2)],
        ["Max abs. aggregation error", f"{a['max_abs_error'][0]:.2e}", f"{b['max_abs_error'][0]:.2e}"],
        ["Masked vs plain correlation", f(a, "masked_vs_plain_corr"), f(b, "masked_vs_plain_corr")],
        ["Client masking time per run (s)", f(a, "mask_time_s", 1, 2), f(b, "mask_time_s", 1, 2)],
        ["Server aggregation time per run (s)", f(a, "server_time_s", 1, 3), f(b, "server_time_s", 1, 3)],
    ]
    return dict(header=["Quantity", "No dropout", "20% dropout"], widths=[2.8, 1.5, 1.5], rows=rows)


def T_comm():
    c = S["comm"]
    pb = c["n_params"] * 4 / 1e3
    rows = [
        ["Model parameters", f"{c['n_params']:,}"],
        ["Size of one model update (kB, float32)", f"{pb:.1f}"],
        ["Federated, per round, K = 5 (MB)", f"{c['fl_per_round_MB']:.3f}"],
        ["Federated, 40 rounds (MB)", f"{c['fl_total_MB']:.2f}"],
        ["Centralised, one-off raw feature upload (MB)", f"{c['central_upload_MB']:.2f}"],
        ["Ratio federated / centralised", f"{c['fl_total_MB'] / c['central_upload_MB']:.1f}"],
    ]
    return dict(header=["Quantity", "Value"], widths=[4.0, 1.6], rows=rows)


def T_expl():
    rows = []
    order = [("centralised", "Centralised"), ("local", "Local-only"), ("fedavg", "FedAvg"), ("fedprox", "FedProx"),
             ("dp_sigma_0.1", "FedAvg + DP, σ = 0.1"), ("dp_sigma_0.3", "FedAvg + DP, σ = 0.3"),
             ("dp_sigma_1.0", "FedAvg + DP, σ = 1.0")]
    for k, n in order:
        m = S["main"][k]
        rows.append([n, pm(m["ccec"], 1, 3), pm(m["fidelity_gain"], 1, 3), pm(m["ecfs"], 1, 3),
                     f"{m['delta_top'][0]:.3f}", f"{m['delta_rand'][0]:.3f}"])
    return dict(header=["Regime", "CCEC", "Fidelity gain", "ECFS", "Δ top", "Δ random"],
                widths=[1.7, 1.0, 1.0, 1.0, 0.6, 0.7], rows=rows)


def T_group():
    rows = []
    for k, n in [("centralised", "Centralised"), ("local", "Local-only"), ("fedavg", "FedAvg"),
                 ("fedprox", "FedProx")]:
        g = S["feature_group_importance"][k]
        rows.append([n, f"{g['H'] * 100:.1f}", f"{g['DD'] * 100:.1f}", f"{g['UD'] * 100:.1f}"])
    rows.append(["Share of features (count)", "35.5 (11)", "32.3 (10)", "32.3 (10)"])
    return dict(header=["Regime", "Hold H (%)", "Down-down DD (%)", "Up-down UD (%)"],
                widths=[2.2, 1.2, 1.4, 1.2], rows=rows)


def T_mfa():
    rows = []
    pol = [("keystroke_only", "Keystroke only"), ("context_only", "Context only"), ("fused_binary", "Fused, binary"),
           ("fused_risk_based_mfa", "Fused, risk-based MFA")]
    for src, sn in [("fedavg", "FedAvg"), ("local", "Local-only"), ("centralised", "Centralised")]:
        for k, n in pol:
            if k == "context_only" and src != "fedavg":
                continue
            m = S["mfa"][src][k]
            att = pm(m["attack_success"], 100, 2)
            rej = f"{m['genuine_final_reject'][0] * 100:.2f}"
            st = f"{m['genuine_stepup'][0] * 100:.2f}" if k == "fused_risk_based_mfa" else "–"
            dn = f"{m['genuine_deny'][0] * 100:.2f}" if k == "fused_risk_based_mfa" else "–"
            rows.append([sn if k == "keystroke_only" else "", n, att, rej, st, dn])
    return dict(header=["Biometric source", "Policy", "Attack success (%)", "Genuine final reject (%)",
                        "Genuine step-up (%)", "Genuine deny (%)"],
                widths=[0.95, 1.35, 1.2, 1.0, 0.85, 0.75], rows=rows)


def T_abl_mu():
    a = S["ablation"]["mu"]
    rows = [[k, pm(v["eer"]), pm(v["ccec"], 1, 3)] for k, v in a.items()]
    return dict(header=["FedProx μ (μ = 0 is FedAvg)", "Mean per-client EER (%)", "CCEC"],
                widths=[2.4, 1.9, 1.5], rows=rows)


def T_abl_scale():
    a = S["ablation"]
    rows = [[f"E = {k}", pm(v["eer"]), pm(v["ccec"], 1, 3)] for k, v in a["local_epochs"].items()]
    rows += [[f"K = {k}", pm(v["fedavg"]), "FedAvg"] for k, v in a["clients"].items()]
    rows += [[f"K = {k}", pm(v["local"]), "Local-only"] for k, v in a["clients"].items()]
    rows += [[f"K = {k}", pm(v["fedprox"]), "FedProx"] for k, v in a["clients"].items()]
    return dict(header=["Setting", "Mean per-client EER (%)", "CCEC / Method"], widths=[1.6, 2.2, 2.0], rows=rows)


def T_peruser():
    P = json.load(open(os.path.join(RES, "peruser.json"), encoding="utf-8"))
    names = dict(centralised="Centralised", local="Local-only", fedavg="FedAvg", fedprox="FedProx")
    rows = [[names[m], f"{P[m]['median']*100:.2f}", f"{P[m]['mean']*100:.2f}", f"{P[m]['p90']*100:.2f}",
             f"{P[m]['max']*100:.1f}", f"{P[m]['worst10_share']*100:.0f}"] for m in names]
    return dict(header=["Method", "Median", "Mean", "90th pct.", "Max", "Share of worst 10% (%)"],
                widths=[1.3, 0.8, 0.8, 0.9, 0.8, 1.4], rows=rows)


def T_related():
    Y, N = "✓", "–"
    rows = [
        ["Keystroke benchmarks and surveys {monrose2000}, {killourhy2009}, {banerjee2012}", Y, N, N, N, N, N],
        ["Federated optimisation {mcmahan2017}, {li2020fedprox}, {kairouz2021}", N, Y, N, N, N, N],
        ["Private federated learning {abadi2016}, {geyer2017}, {bonawitz2017}", N, Y, Y, Y, N, N],
        ["Federated on-device typing models {hard2018}", N, Y, N, N, N, N],
        ["Attribution methods {sundararajan2017}, {lundberg2017}, {ribeiro2016}", N, N, N, N, Y, N],
        ["Contribution measurement in federated learning {wang2019shap}", N, Y, N, N, Y, N],
        ["Multibiometrics and digital identity guidance {ross2006}, {nist2017}", N, N, N, N, N, Y],
        ["This dissertation", Y, Y, Y, Y, Y, Y],
    ]
    return dict(header=["Body of work", "Keystroke", "FL", "DP", "SecAgg", "XAI", "MFA"],
                widths=[2.9, 0.55, 0.35, 0.35, 0.55, 0.4, 0.4], rows=rows, center_from=1)


def T_novel():
    rows = [
        ["CCEC", "Section 4.5", "Federated > local (+0.113, p = 0.0019); falls under noise", "Depends on profile construction; no external calibration"],
        ["ECFS", "Section 4.5", "Federated and local nominally highest (0.70–0.80)", "Modest discriminating power; arbitrary scalarisation"],
        ["Explanations under DP", "Section 6.8", "CCEC 0.78 → 0.52, stability 0.91 → 0.81 as σ grows", "One model, one data set"],
        ["Cross-seed stability", "Section 4.5", "Spearman 0.91–0.94 without noise", "High even for a collapsed model"],
        ["Uniform trial matrix", "Section 4.3", "Same trials for all regimes", "Closed set, zero-effort impostors"],
        ["Joint evaluation harness", "Chapters 5–6", "One code path, paired statistics", "Single benchmark"],
        ["Federated-score MFA experiment", "Section 6.9", "Step-up 13.6% → 5.7% → 0.4%", "Synthetic context signals"],
        ["Negative results", "Chapter 6", "FedProx no gain; DP vacuous at K = 5", "Five clients, five seeds"],
        ["Verified secure-aggregation with dropout", "Section 5.5", "Error ≤ 3.6e-5; EER within CI", "Simulation, not secure"],
    ]
    return dict(header=["Element", "Defined in", "Evidence", "Principal limitation"],
                widths=[1.4, 0.9, 2.0, 1.5], rows=rows)


def T_perseed():
    rows = []
    for k, n in [("centralised", "Centralised"), ("local", "Local-only"), ("fedavg", "FedAvg"),
                 ("fedprox", "FedProx")]:
        rows.append([n] + [f"{x * 100:.2f}" for x in S["eer_raw"][k]])
    return dict(header=["Method", "Seed 0", "Seed 1", "Seed 2", "Seed 3", "Seed 4"],
                widths=[1.4, 0.8, 0.8, 0.8, 0.8, 0.8], rows=rows)


def T_perclient():
    rows = []
    for k, n in [("centralised", "Centralised"), ("local", "Local-only"), ("fedavg", "FedAvg"),
                 ("fedprox", "FedProx")]:
        rows.append([n] + [f"{x * 100:.2f}" for x in S["per_client_eer"][k]])
    return dict(header=["Method", "Client 1", "Client 2", "Client 3", "Client 4", "Client 5"],
                widths=[1.4, 0.8, 0.8, 0.8, 0.8, 0.8], rows=rows)


def T_topfeat():
    rows = [[str(i + 1), n, f"{v:.3f}"] for i, (n, v) in enumerate(S["top_features_fedavg"])]
    return dict(header=["Rank", "Feature", "Normalised importance"], widths=[0.7, 1.5, 1.8], rows=rows)


def T_stab():
    rows = []
    for k, v in S["seed_stability"].items():
        rows.append([k.replace("dp_sigma_", "FedAvg + DP, σ = ").replace("centralised", "Centralised")
                     .replace("local", "Local-only").replace("fedavg", "FedAvg").replace("fedprox", "FedProx"),
                     pm(v, 1, 3)])
    return dict(header=["Regime", "Spearman between seeds"], widths=[3.0, 2.0], rows=rows)


TABLES = {k[2:]: v for k, v in globals().items() if k.startswith("T_")}
GLOSSARY = {}

# ----------------------------------------------------------------- low-level helpers


def set_font(run, size=None, bold=None, italic=None, name=FONT, color=None):
    run.font.name = name
    rpr = run._element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.insert(0, rf)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rf.set(qn(a), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    if color is not None:
        run.font.color.rgb = RGBColor(*color)


def style_font(style, size, bold=False, italic=False):
    style.font.name = FONT
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.italic = italic
    style.font.color.rgb = RGBColor(0, 0, 0)
    rpr = style.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.insert(0, rf)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rf.set(qn(a), FONT)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        if rf.get(qn(a)) is not None:
            del rf.attrib[qn(a)]


def add_field(par, instr, result="", size=None, bold=None, fldtype="complex"):
    def mk(t):
        r = par.add_run()
        e = OxmlElement("w:fldChar")
        e.set(qn("w:fldCharType"), t)
        r._r.append(e)
        return r
    mk("begin")
    r = par.add_run()
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = f" {instr} "
    r._r.append(it)
    mk("separate")
    rr = par.add_run(result)
    set_font(rr, size, bold)
    mk("end")
    return rr


def para_fmt(p, align=None, before=0, after=6, line=1.5, keep_next=False, first=None, left=None):
    pf = p.paragraph_format
    if align is not None:
        pf.alignment = align
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = line
    pf.keep_with_next = keep_next
    if first is not None:
        pf.first_line_indent = Inches(first)
    if left is not None:
        pf.left_indent = Inches(left)


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), fill)
    tcPr.append(sh)


def set_cell_margins(table, top=30, bottom=30, left=60, right=60):
    tblPr = table._tbl.tblPr
    m = OxmlElement("w:tblCellMar")
    for side, v in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:w"), str(v))
        e.set(qn("w:type"), "dxa")
        m.append(e)
    tblPr.append(m)


def repeat_header(row):
    trPr = row._tr.get_or_add_trPr()
    e = OxmlElement("w:tblHeader")
    e.set(qn("w:val"), "true")
    trPr.append(e)


def no_split(row):
    trPr = row._tr.get_or_add_trPr()
    e = OxmlElement("w:cantSplit")
    e.set(qn("w:val"), "true")
    trPr.append(e)


def footer_page_number(section, titlepg=False):
    section.footer.is_linked_to_previous = False
    p = section.footer.paragraphs[0]
    for r in list(p.runs):
        r._r.getparent().remove(r._r)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_field(p, "PAGE", "1", size=12)
    if titlepg:
        section.different_first_page_header_footer = True
        section.first_page_footer.is_linked_to_previous = False
        fp = section.first_page_footer.paragraphs[0]
        for r in list(fp.runs):
            r._r.getparent().remove(r._r)


def footer_empty(section):
    section.footer.is_linked_to_previous = False
    p = section.footer.paragraphs[0]
    for r in list(p.runs):
        r._r.getparent().remove(r._r)


def page_num_type(section, fmt=None, start=None):
    sectPr = section._sectPr
    for e in sectPr.findall(qn("w:pgNumType")):
        sectPr.remove(e)
    e = OxmlElement("w:pgNumType")
    if fmt:
        e.set(qn("w:fmt"), fmt)
    if start is not None:
        e.set(qn("w:start"), str(start))
    sectPr.append(e)


def setup_section(section):
    section.page_width = Inches(8.27)
    section.page_height = Inches(11.69)
    section.top_margin = Inches(1.0)
    section.bottom_margin = Inches(1.25)
    section.left_margin = Inches(1.5)
    section.right_margin = Inches(0.8)
    section.header_distance = Inches(0.5)
    section.footer_distance = Inches(0.5)


# ----------------------------------------------------------------- content model
INLINE = re.compile(r"(\*\*.+?\*\*|\*[^*\s][^*]*?\*|\{[a-z0-9]+\}|@fig:\w+|@tab:\w+|@eq:\w+)")


class Doc:
    def __init__(self, pages=None):
        self.pages = pages or {}
        self.cite_order = []
        self.fig_no = {}
        self.tab_no = {}
        self.eq_no = {}
        self.listing_no = {}
        self.doc = Document()
        self.toc_entries = []   # (level, text)
        self.fig_entries = []
        self.tab_entries = []
        self.bm = 100

    # ---- numbering pass
    def cite(self, key):
        if key not in REFS:
            raise KeyError(f"missing reference {key}")
        if key not in self.cite_order:
            self.cite_order.append(key)
        return self.cite_order.index(key) + 1

    # ---- blocks
    def parse_file(self, path):
        txt = open(path, encoding="utf-8-sig").read().replace("\r\n", "\n")
        if "[[ABLATION]]" in txt:
            ab = os.path.join(TEXT, "ch6_ablation.txt")
            txt = txt.replace("[[ABLATION]]", open(ab, encoding="utf-8").read().strip() if os.path.exists(ab)
                              else "(ablation results pending)")
        txt = re.sub(r"\b(?:Tables?|Figures?) (@(?:tab|fig):)", r"\1", txt)
        blocks = []
        paras = re.split(r"\n\s*\n", txt.strip())
        for para in paras:
            para = para.strip("\n")
            if not para:
                continue
            lines = para.split("\n")
            if lines[0].startswith("# "):
                blocks.append(("h1", lines[0][2:].strip()))
                lines = lines[1:]
                if not lines:
                    continue
                para = "\n".join(lines)
            if lines[0].startswith("### "):
                blocks.append(("h3", lines[0][4:].strip()))
                rest = "\n".join(lines[1:]).strip()
                if rest:
                    blocks.append(("p", rest))
                continue
            if lines[0].startswith("## "):
                blocks.append(("h2", lines[0][3:].strip()))
                rest = "\n".join(lines[1:]).strip()
                if rest:
                    blocks.append(("p", rest))
                continue
            m = re.match(r"^\[\[(FIG|TAB|EQ|CODE)\s+(.*)\]\]$", para.strip(), re.S)
            if m:
                kind, body = m.groups()
                if kind == "EQ":
                    eq = body.rsplit("|", 1)[0].strip()
                    blocks.append(("eq", eq))
                else:
                    parts = [x.strip() for x in body.split("|")]
                    blocks.append((kind.lower(), parts))
                continue
            if all(l.startswith("- ") for l in lines):
                blocks.append(("ul", [l[2:] for l in lines]))
                continue
            if all(re.match(r"^\d+\. ", l) for l in lines):
                blocks.append(("ol", [re.sub(r"^\d+\. ", "", l) for l in lines]))
                continue
            # mixed paragraph with an embedded list: split
            cur = []
            for l in lines:
                if l.startswith("- ") or re.match(r"^\d+\. ", l):
                    if cur and not (cur[0].startswith("- ") or re.match(r"^\d+\. ", cur[0])):
                        blocks.append(("p", " ".join(cur)))
                        cur = []
                    cur.append(l)
                else:
                    if cur and (cur[0].startswith("- ") or re.match(r"^\d+\. ", cur[0])):
                        kind = "ul" if cur[0].startswith("- ") else "ol"
                        blocks.append((kind, [re.sub(r"^(- |\d+\. )", "", x) for x in cur]))
                        cur = []
                    cur.append(l)
            if cur:
                if cur[0].startswith("- ") or re.match(r"^\d+\. ", cur[0]):
                    kind = "ul" if cur[0].startswith("- ") else "ol"
                    blocks.append((kind, [re.sub(r"^(- |\d+\. )", "", x) for x in cur]))
                else:
                    blocks.append(("p", " ".join(cur)))
        return blocks

    def number_pass(self, chapters):
        """Assign numbers to figures/tables/equations/citations in reading order."""
        for ch in chapters:
            for kind, body in ch["blocks"]:
                if kind in ("p",):
                    self.scan_inline(body)
                elif kind in ("ul", "ol"):
                    for b in body:
                        self.scan_inline(b)
                elif kind in ("h1", "h2", "h3"):
                    pass
                elif kind == "fig":
                    self.fig_no[body[0]] = len(self.fig_no) + 1
                elif kind == "tab":
                    self.tab_no[body[0]] = len(self.tab_no) + 1
                    t = TABLES[body[0]]()
                    for row in t["rows"]:
                        for c in row:
                            self.scan_inline(c)
                elif kind == "eq":
                    self.eq_no[len(self.eq_no) + 1] = body
                elif kind == "code":
                    self.listing_no[body[0]] = len(self.listing_no) + 1

    def scan_inline(self, text):
        for m in re.finditer(r"\{([a-z0-9]+)\}", text):
            self.cite(m.group(1))

    # ---- inline rendering
    def runs(self, par, text, size=12, bold=False, italic=False, font=FONT):
        pos = 0
        for m in INLINE.finditer(text):
            if m.start() > pos:
                r = par.add_run(text[pos:m.start()])
                set_font(r, size, bold, italic, font)
            tok = m.group(0)
            if tok.startswith("**"):
                self.runs(par, tok[2:-2], size, True, italic, font)
            elif tok.startswith("*"):
                self.runs(par, tok[1:-1], size, bold, True, font)
            elif tok.startswith("{"):
                n = self.cite(tok[1:-1])
                r = par.add_run(f"[{n}]")
                set_font(r, size, bold, italic, font)
            elif tok.startswith("@fig:"):
                r = par.add_run(f"Figure {self.fig_no[tok[5:]]}")
                set_font(r, size, bold, italic, font)
            elif tok.startswith("@tab:"):
                r = par.add_run(f"Table {self.tab_no[tok[5:]]}")
                set_font(r, size, bold, italic, font)
            pos = m.end()
        if pos < len(text):
            r = par.add_run(text[pos:])
            set_font(r, size, bold, italic, font)

    # ---- block renderers
    def heading(self, level, text, number=None):
        style = {1: "Heading 1", 2: "Heading 2", 3: "Heading 3"}[level]
        p = self.doc.add_paragraph(style=style)
        label = f"{number}  {text}" if number else text
        size = {1: 16, 2: 14, 3: 12}[level]
        r = p.add_run(label)
        set_font(r, size, True)
        if level == 1:
            para_fmt(p, WD_ALIGN_PARAGRAPH.LEFT, before=0, after=18, line=1.5, keep_next=True)
        elif level == 2:
            para_fmt(p, WD_ALIGN_PARAGRAPH.LEFT, before=12, after=6, line=1.5, keep_next=True)
        else:
            para_fmt(p, WD_ALIGN_PARAGRAPH.LEFT, before=8, after=4, line=1.5, keep_next=True)
        self.toc_entries.append((level, label))
        return p

    def para(self, text):
        p = self.doc.add_paragraph()
        para_fmt(p, WD_ALIGN_PARAGRAPH.JUSTIFY, after=6, line=1.5)
        self.runs(p, text)
        return p

    def bullets(self, items, ordered=False):
        for i, it in enumerate(items, 1):
            p = self.doc.add_paragraph()
            para_fmt(p, WD_ALIGN_PARAGRAPH.JUSTIFY, after=3, line=1.5)
            p.paragraph_format.left_indent = Inches(0.45)
            p.paragraph_format.first_line_indent = Inches(-0.3)
            r = p.add_run(f"{i}.\t" if ordered else "•\t")
            set_font(r, 12)
            p.paragraph_format.tab_stops.add_tab_stop(Inches(0.45))
            self.runs(p, it)

    def caption(self, label, number, title, above):
        p = self.doc.add_paragraph(style="Caption")
        para_fmt(p, WD_ALIGN_PARAGRAPH.CENTER, before=6 if above else 4, after=4 if above else 12, line=1.5,
                 keep_next=above)
        r = p.add_run(f"{label} ")
        set_font(r, 12, True)
        add_field(p, f"SEQ {label} \\* ARABIC", str(number), size=12, bold=True)
        r = p.add_run(f": {title}")
        set_font(r, 12, True)
        return p

    def figure(self, parts):
        label, title, width = parts[0], parts[1], float(parts[2]) if len(parts) > 2 else 5.6
        n = self.fig_no[label]
        p = self.doc.add_paragraph()
        para_fmt(p, WD_ALIGN_PARAGRAPH.CENTER, before=6, after=0, line=1.0, keep_next=True)
        path = os.path.join(FIG, f"fig_{label}.png")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        p.add_run().add_picture(path, width=Inches(min(width, 6.0)))
        self.caption("Figure", n, title, above=False)
        self.fig_entries.append((n, title))

    def table(self, parts):
        label, title = parts[0], parts[1]
        n = self.tab_no[label]
        t = TABLES[label]()
        self.caption("Table", n, title, above=True)
        self.tab_entries.append((n, title))
        hdr, rows = t["header"], t["rows"]
        widths = t["widths"]
        center_from = t.get("center_from", 1)
        tb = self.doc.add_table(rows=1 + len(rows), cols=len(hdr))
        tb.style = "Table Grid"
        tb.alignment = WD_TABLE_ALIGNMENT.CENTER
        tb.autofit = False
        set_cell_margins(tb)
        total = sum(widths)
        scale = min(1.0, 6.0 / total)
        for ci, h in enumerate(hdr):
            c = tb.rows[0].cells[ci]
            c.width = Inches(widths[ci] * scale)
            shade(c, "D9E2F3")
            pp = c.paragraphs[0]
            para_fmt(pp, WD_ALIGN_PARAGRAPH.CENTER, after=0, line=1.0)
            self.runs(pp, h, size=10, bold=True)
        repeat_header(tb.rows[0])
        for ri, row in enumerate(rows, 1):
            no_split(tb.rows[ri])
            for ci, v in enumerate(row):
                c = tb.rows[ri].cells[ci]
                c.width = Inches(widths[ci] * scale)
                pp = c.paragraphs[0]
                al = WD_ALIGN_PARAGRAPH.LEFT if ci < center_from else WD_ALIGN_PARAGRAPH.CENTER
                para_fmt(pp, al, after=0, line=1.0)
                self.runs(pp, v, size=10)
        sp = self.doc.add_paragraph()
        para_fmt(sp, after=6, line=1.0)
        for r in sp.runs:
            pass

    def equation(self, text):
        n = len(self.eq_done) + 1
        self.eq_done.append(n)
        p = self.doc.add_paragraph()
        para_fmt(p, WD_ALIGN_PARAGRAPH.LEFT, before=4, after=8, line=1.5)
        ts = p.paragraph_format.tab_stops
        ts.add_tab_stop(Inches(2.6), WD_TAB_ALIGNMENT.CENTER)
        ts.add_tab_stop(Inches(5.2), WD_TAB_ALIGNMENT.RIGHT)
        r = p.add_run("\t")
        set_font(r, 12)
        r = p.add_run(text)
        set_font(r, 11, italic=False, name="Cambria Math")
        r = p.add_run(f"\t({n})")
        set_font(r, 12)

    def code(self, parts):
        fname, title = parts[0], parts[1]
        n = self.listing_no[fname]
        path = os.path.join(HERE, fname)
        src = open(path, encoding="utf-8").read().rstrip("\n")
        cp = self.doc.add_paragraph()
        para_fmt(cp, WD_ALIGN_PARAGRAPH.LEFT, before=8, after=4, line=1.5, keep_next=True)
        r = cp.add_run(f"Listing {n}: {title}")
        set_font(r, 12, True)
        for line in src.split("\n"):
            p = self.doc.add_paragraph()
            para_fmt(p, WD_ALIGN_PARAGRAPH.LEFT, after=0, line=1.0)
            p.paragraph_format.left_indent = Inches(0.05)
            r = p.add_run(line.replace("\t", "    ") if line else " ")
            set_font(r, 8, name="Courier New")

    def render(self, blocks, chapter_no, title_upper):
        sec = 0
        sub = 0
        self.eq_done = getattr(self, "eq_done", [])
        for kind, body in blocks:
            if kind == "h1":
                self.heading(1, title_upper, number=str(chapter_no) if chapter_no else None)
            elif kind == "h2":
                sec += 1
                sub = 0
                self.heading(2, body, number=f"{chapter_no}.{sec}" if chapter_no else None)
            elif kind == "h3":
                sub += 1
                self.heading(3, body, number=f"{chapter_no}.{sec}.{sub}" if chapter_no else None)
            elif kind == "p":
                self.para(body)
            elif kind in ("ul", "ol"):
                self.bullets(body, kind == "ol")
            elif kind == "fig":
                self.figure(body)
            elif kind == "tab":
                self.table(body)
            elif kind == "eq":
                self.equation(body)
            elif kind == "code":
                self.code(body)


# ----------------------------------------------------------------- document assembly
def build(out, pages=None):
    D = Doc(pages)
    doc = D.doc
    # base styles
    st = doc.styles
    style_font(st["Normal"], 12)
    st["Normal"].paragraph_format.line_spacing = 1.5
    for name, size in (("Heading 1", 16), ("Heading 2", 14), ("Heading 3", 12)):
        style_font(st[name], size, True)
        st[name].paragraph_format.line_spacing = 1.5
    style_font(st["Caption"], 12, True)
    for lvl in (1, 2, 3):
        try:
            s = st[f"TOC {lvl}"]
        except KeyError:
            s = st.add_style(f"TOC {lvl}", 1)
        style_font(s, 12 if lvl > 1 else 12, lvl == 1)
    try:
        tf = st["Table of Figures"]
    except KeyError:
        tf = st.add_style("Table of Figures", 1)
    style_font(tf, 12)
    fh = st.add_style("Front Heading", 1)
    style_font(fh, 16, True)

    # parse chapters
    chapters = []
    for i, (t, f) in enumerate(CHAPTERS, 1):
        chapters.append(dict(no=i, title=t, blocks=D.parse_file(os.path.join(TEXT, f))))
    annex = dict(no=None, title="ANNEXURE", blocks=D.parse_file(os.path.join(TEXT, "annexure.txt")))
    abstract = D.parse_file(os.path.join(TEXT, "abstract.txt"))
    # citation order must follow reading order: abstract has none; chapters then annexure
    D.eq_done = []
    D.number_pass(chapters + [annex, dict(blocks=abstract)])
    # equations are numbered sequentially in render order (same as scan order)

    sec0 = doc.sections[0]
    setup_section(sec0)
    footer_empty(sec0)

    # ---------------- Part A
    cover(D, with_copyright=False)
    doc.add_page_break()
    cover(D, with_copyright=True)
    doc.add_page_break()
    declaration(D)
    doc.add_page_break()
    nonplag(D)
    doc.add_page_break()
    front_title(D, "ACKNOWLEDGEMENT")
    ack = D.parse_file(os.path.join(TEXT, "ack.txt"))
    for k, b in ack:
        if k == "p":
            D.para(b)
    sig = doc.add_paragraph()
    para_fmt(sig, WD_ALIGN_PARAGRAPH.RIGHT, before=18, after=0, line=1.5)
    for line in (AUTHOR, f"({ENROLL})"):
        r = sig.add_run(line + "\n")
        set_font(r, 12)

    # ---------------- Part B
    s = new_section(doc)
    footer_page_number(s)
    page_num_type(s, "lowerRoman", 1)
    front_title(D, "ABSTRACT")
    D.eq_done = []
    for k, b in abstract:
        if k == "p":
            D.para(b)
        elif k == "kw":
            pass
    # list of figures
    doc.add_page_break()
    front_title(D, "LIST OF FIGURES")
    D.figs_anchor = doc.add_paragraph()
    doc.add_page_break()
    front_title(D, "LIST OF TABLES")
    D.tabs_anchor = doc.add_paragraph()
    doc.add_page_break()
    front_title(D, "NOMENCLATURE")
    nomenclature(D)
    doc.add_page_break()
    front_title(D, "LIST OF PUBLICATIONS")
    D.para("No papers based on this work had been published at the time of submission. Findings of Chapters 4 and 6 "
           "(the explanation-consistency metrics, the explanation behaviour under differential privacy and the "
           "uniform trial-matrix protocol) are intended for submission to a peer-reviewed venue.")
    # ---------------- Index
    s = new_section(doc)
    footer_page_number(s)
    page_num_type(s, "lowerRoman")
    front_title(D, "INDEX")
    D.toc_anchor = doc.add_paragraph()

    # ---------------- Chapters
    first = True
    for ch in chapters:
        s = new_section(doc)
        footer_page_number(s, titlepg=True)
        if first:
            page_num_type(s, "decimal", 1)
            first = False
        D.render(ch["blocks"], ch["no"], ch["title"])
    # Annexure
    s = new_section(doc)
    footer_page_number(s, titlepg=True)
    D.render(annex["blocks"], None, "ANNEXURE")
    # References
    s = new_section(doc)
    footer_page_number(s, titlepg=True)
    D.heading(1, "REFERENCES")
    for i, key in enumerate(D.cite_order, 1):
        p = doc.add_paragraph()
        para_fmt(p, WD_ALIGN_PARAGRAPH.JUSTIFY, after=6, line=1.5)
        p.paragraph_format.left_indent = Inches(0.5)
        p.paragraph_format.first_line_indent = Inches(-0.5)
        p.paragraph_format.tab_stops.add_tab_stop(Inches(0.5))
        r = p.add_run(f"[{i}]\t")
        set_font(r, 12)
        D.runs(p, REFS[key])
    unused = [k for k in REFS if k not in D.cite_order]
    if unused:
        print("WARNING unused references:", unused)

    # ---------------- fill lists and TOC (fields with cached results)
    fill_toc(D, doc, D.toc_anchor, [e for e in D.toc_entries], 'TOC \\o "1-3" \\h \\z \\u', "toc")
    fill_list(D, D.figs_anchor, D.fig_entries, "Figure")
    fill_list(D, D.tabs_anchor, D.tab_entries, "Table")
    # core properties
    cp = doc.core_properties
    cp.title = TITLE
    cp.author = AUTHOR
    cp.subject = "M.Tech Dissertation, VNIT Nagpur"
    doc.save(out)
    json.dump(dict(headings=D.toc_entries, figures=D.fig_entries, tables=D.tab_entries, refs=len(D.cite_order),
                   cite_order=D.cite_order),
              open(os.path.join(ROOT, "build", "structure.json"), "w", encoding="utf-8"), ensure_ascii=False)
    return D


def new_section(doc):
    s = doc.add_section(WD_SECTION.NEW_PAGE)
    setup_section(s)
    return s


def front_title(D, text):
    p = D.doc.add_paragraph(style="Front Heading")
    para_fmt(p, WD_ALIGN_PARAGRAPH.CENTER, before=0, after=18, line=1.5, keep_next=True)
    r = p.add_run(text)
    set_font(r, 16, True)


def centered(D, text, size, bold=False, italic=False, before=0, after=6, line=1.15):
    p = D.doc.add_paragraph()
    para_fmt(p, WD_ALIGN_PARAGRAPH.CENTER, before=before, after=after, line=line)
    r = p.add_run(text)
    set_font(r, size, bold, italic)
    return p


def cover(D, with_copyright):
    d = D.doc
    centered(D, TITLE, 18, bold=False, before=24, after=18, line=1.3)
    box = D.doc.add_paragraph()
    para_fmt(box, WD_ALIGN_PARAGRAPH.CENTER, before=6, after=12, line=1.0)
    r = box.add_run("[ VNIT logo – insert official emblem here ]")
    set_font(r, 11, italic=True, color=(110, 110, 110))
    pPr = box._p.get_or_add_pPr()
    bd = OxmlElement("w:pBdr")
    for side in ("top", "left", "bottom", "right"):
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), "4")
        e.set(qn("w:space"), "8")
        e.set(qn("w:color"), "808080")
        bd.append(e)
    pPr.append(bd)
    box.paragraph_format.left_indent = Inches(1.8)
    box.paragraph_format.right_indent = Inches(1.4)
    centered(D, "Dissertation submitted to", 12, True, True, before=12, after=0)
    centered(D, "Visvesvaraya National Institute of Technology, Nagpur", 12, True, True, after=0)
    centered(D, "in partial fulfillment of the requirements for the award of", 12, True, True, after=0)
    centered(D, "the degree", 12, True, True, after=14)
    centered(D, "Master of Technology", 18, True, after=2)
    centered(D, "in", 18, True, after=2)
    centered(D, SPEC, 18, True, after=14)
    centered(D, "by", 16, True, after=2)
    centered(D, f"{AUTHOR} (En. No. {ENROLL})", 16, True, after=14)
    centered(D, "under the guidance of", 16, True, after=2)
    centered(D, SUPERVISOR, 16, True, after=40)
    centered(D, f"Department of {DEPT}", 16, after=0)
    centered(D, "Visvesvaraya National Institute of Technology", 16, after=0)
    centered(D, "Nagpur 440 010 (India)", 16, after=14)
    centered(D, DATE, 16, True, after=10 if with_copyright else 0)
    if with_copyright:
        centered(D, "© Visvesvaraya National Institute of Technology (VNIT) 2009", 10, after=0)


def left(D, text, size=12, bold=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=6, line=1.5, italic=False):
    p = D.doc.add_paragraph()
    para_fmt(p, align, before=before, after=after, line=line)
    r = p.add_run(text)
    set_font(r, size, bold, italic)
    return p


def declaration(D):
    centered(D, f"Department of {DEPT}", 14, True, after=0)
    centered(D, "Visvesvaraya National Institute of Technology, Nagpur", 14, True, after=14)
    centered(D, "Declaration", 14, True, after=8)
    left(D, f"I, {AUTHOR}, hereby declare that this dissertation titled “{TITLE}” is carried out by me in the "
            f"Department of {DEPT} of Visvesvaraya National Institute of Technology, Nagpur. The work is original "
            "and has not been submitted earlier whole or in part for the award of any degree/diploma at this or any "
            "other Institution / University.")
    left(D, "Name and signature: " + AUTHOR, before=10, align=WD_ALIGN_PARAGRAPH.RIGHT, after=0)
    left(D, "Date:", align=WD_ALIGN_PARAGRAPH.LEFT, after=14)
    centered(D, "Certificate", 14, True, before=6, after=8)
    left(D, f"This to certify that the dissertation titled “{TITLE}” is submitted by {AUTHOR} in partial "
            f"fulfillment of the requirements for the award of the degree of Master of Technology in {SPEC}, VNIT "
            "Nagpur. The work is comprehensive, complete and fit for final evaluation.")
    left(D, SUPERVISOR, bold=True, before=10, align=WD_ALIGN_PARAGRAPH.LEFT, after=0, line=1.15)
    left(D, f"Supervisor, Department of {DEPT}, VNIT, Nagpur", align=WD_ALIGN_PARAGRAPH.LEFT, after=8, line=1.15)
    left(D, "Co-Supervisor: Not applicable", align=WD_ALIGN_PARAGRAPH.LEFT, after=14, line=1.15)
    left(D, f"Head, Department of {DEPT}", align=WD_ALIGN_PARAGRAPH.LEFT, after=0, line=1.15, bold=True)
    left(D, "VNIT, Nagpur", align=WD_ALIGN_PARAGRAPH.LEFT, after=0, line=1.15)
    left(D, "Date:", align=WD_ALIGN_PARAGRAPH.LEFT, after=0, line=1.15)


def nonplag(D):
    centered(D, "NON-PLAGIARISM CERTIFICATE", 16, True, after=18)
    left(D, f"I, {AUTHOR} (Enrollment No. {ENROLL}), a student of the Master of Technology programme in {SPEC} in "
            f"the Department of {DEPT}, Visvesvaraya National Institute of Technology, Nagpur, hereby certify that "
            f"the dissertation titled “{TITLE}” is my own work. Wherever the ideas, text, data, figures or results "
            "of other authors have been used, they have been duly acknowledged and cited in the text and listed in "
            "the References. The experiments, tables and figures in this dissertation were generated by the "
            "accompanying source code from the public CMU keystroke-dynamics data set and from synthetic data "
            "described in the text.")
    left(D, "I understand that the dissertation may be examined using plagiarism-detection software and that any "
            "violation of academic integrity may lead to action under the rules of the Institute. The similarity "
            "report generated by the Institute’s approved software shall be attached with the final submission.",
         before=6)
    left(D, "Name and signature: " + AUTHOR, before=24, align=WD_ALIGN_PARAGRAPH.RIGHT, after=0)
    left(D, f"Enrollment No.: {ENROLL}", align=WD_ALIGN_PARAGRAPH.RIGHT, after=0)
    left(D, "Date:", align=WD_ALIGN_PARAGRAPH.LEFT, after=24)
    left(D, "Supervisor’s endorsement: " + SUPERVISOR, align=WD_ALIGN_PARAGRAPH.LEFT, after=0)
    left(D, "Signature and date:", align=WD_ALIGN_PARAGRAPH.LEFT, after=0)


def nomenclature(D):
    rows = [
        ("AI", "Artificial Intelligence"), ("CCEC", "Cross-Client Explanation Consistency"),
        ("DD", "Down-down keystroke latency"), ("DET", "Detection Error Trade-off"),
        ("DP", "Differential Privacy"), ("ECFS", "Explanation Consistency-Fidelity Score"),
        ("EER", "Equal Error Rate"), ("FAR", "False Accept Rate"), ("FedAvg", "Federated Averaging"),
        ("FedProx", "Federated Proximal optimisation"), ("FG", "Fidelity Gain"), ("FL", "Federated Learning"),
        ("FRR", "False Reject Rate"), ("GDPR", "General Data Protection Regulation"),
        ("H", "Key hold time"), ("IG", "Integrated Gradients"), ("K", "Number of clients"),
        ("LIME", "Local Interpretable Model-agnostic Explanations"), ("MFA", "Multi-Factor Authentication"),
        ("MLP", "Multi-Layer Perceptron"), ("OTP", "One-Time Password"), ("RDP", "Rényi Differential Privacy"),
        ("SecAgg", "Secure Aggregation"), ("SGD", "Stochastic Gradient Descent"), ("SHAP", "SHapley Additive exPlanations"),
        ("UD", "Up-down keystroke latency"), ("XAI", "Explainable Artificial Intelligence"),
        ("C", "Clipping bound (l2 norm) for client updates"), ("E", "Number of local epochs per round"),
        ("R", "Number of communication rounds"), ("δ", "Failure probability of an (ε, δ)-DP guarantee"),
        ("ε", "Privacy-loss parameter"), ("μ", "Proximal coefficient of FedProx"),
        ("σ", "Noise multiplier of the Gaussian mechanism"),
    ]
    tb = D.doc.add_table(rows=len(rows) + 1, cols=2)
    tb.style = "Table Grid"
    tb.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_cell_margins(tb)
    for ci, h in enumerate(("Symbol / Abbreviation", "Meaning")):
        c = tb.rows[0].cells[ci]
        shade(c, "D9E2F3")
        pp = c.paragraphs[0]
        para_fmt(pp, WD_ALIGN_PARAGRAPH.CENTER, after=0, line=1.0)
        r = pp.add_run(h)
        set_font(r, 11, True)
    for ri, (a, b) in enumerate(rows, 1):
        for ci, v in enumerate((a, b)):
            c = tb.rows[ri].cells[ci]
            c.width = Inches(1.6 if ci == 0 else 4.4)
            pp = c.paragraphs[0]
            para_fmt(pp, WD_ALIGN_PARAGRAPH.LEFT, after=0, line=1.0)
            r = pp.add_run(v)
            set_font(r, 11)
    for ci in range(2):
        tb.rows[0].cells[ci].width = Inches(1.6 if ci == 0 else 4.4)


# ----------------------------------------------------------------- TOC / lists
def _toc_par(D, anchor, text, page, level, style):
    p = D.doc.add_paragraph(style=style)
    para_fmt(p, WD_ALIGN_PARAGRAPH.LEFT, after=2, line=1.15)
    p.paragraph_format.left_indent = Inches(0.0 if level == 1 else 0.3 * (level - 1))
    ts = p.paragraph_format.tab_stops
    ts.add_tab_stop(Inches(6.0), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
    r = p.add_run(text + "\t" + str(page))
    set_font(r, 12, level == 1)
    return p


def fill_toc(D, doc, anchor, entries, instr, kind):
    pages = D.pages.get("headings", {})
    pars = []
    for lvl, text in entries:
        pg = pages.get(text, "")
        pars.append(_toc_par(D, anchor, text, pg, lvl, f"TOC {lvl}"))
    wrap_field(pars, instr)
    move_before(anchor, pars)


def fill_list(D, anchor, entries, label):
    pages = D.pages.get("captions", {})
    pars = []
    for n, title in entries:
        key = f"{label} {n}"
        pg = pages.get(key, "")
        p = D.doc.add_paragraph(style="Table of Figures")
        para_fmt(p, WD_ALIGN_PARAGRAPH.LEFT, after=4, line=1.15)
        p.paragraph_format.left_indent = Inches(0.9)
        p.paragraph_format.first_line_indent = Inches(-0.9)
        ts = p.paragraph_format.tab_stops
        ts.add_tab_stop(Inches(0.9), WD_TAB_ALIGNMENT.LEFT)
        ts.add_tab_stop(Inches(6.0), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        r = p.add_run(f"{label} {n}\t{title}\t{pg}")
        set_font(r, 12)
        pars.append(p)
    wrap_field(pars, f'TOC \\h \\z \\c "{label}"')
    move_before(anchor, pars)


def wrap_field(pars, instr):
    """Wrap the given paragraphs in a single complex field so Word can update it."""
    first, last = pars[0], pars[-1]
    r0 = OxmlElement("w:r")
    b = OxmlElement("w:fldChar")
    b.set(qn("w:fldCharType"), "begin")
    r0.append(b)
    r1 = OxmlElement("w:r")
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = f" {instr} "
    r1.append(it)
    r2 = OxmlElement("w:r")
    s = OxmlElement("w:fldChar")
    s.set(qn("w:fldCharType"), "separate")
    r2.append(s)
    pPr = first._p.find(qn("w:pPr"))
    idx = list(first._p).index(pPr) + 1 if pPr is not None else 0
    for k, e in enumerate((r0, r1, r2)):
        first._p.insert(idx + k, e)
    r3 = OxmlElement("w:r")
    en = OxmlElement("w:fldChar")
    en.set(qn("w:fldCharType"), "end")
    r3.append(en)
    last._p.append(r3)


def move_before(anchor, pars):
    for p in pars:
        anchor._p.addprevious(p._p)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "..", "dissertation", "Dissertation.docx")
    pages = json.load(open(sys.argv[2], encoding="utf-8")) if len(sys.argv) > 2 else None
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    D = build(out, pages)
    print("saved", out, "refs", len(D.cite_order), "figs", len(D.fig_entries), "tabs", len(D.tab_entries))


