"""Parity harness: express the original FL/MFA dissertation as a config for the generic vnit-mtech-dissertation skill.

Generates thesis/skill_adapter/config.json and exposes TABLES (the table functions of the original builder, which read
thesis/results/*.json) so the generic builder can rebuild the same document.
Usage: python make_config.py   (then run the skill's build_docx.py --config config.json --out <somewhere>)
"""
import ast, importlib.util, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OLD = os.path.join(ROOT, "code", "build_docx.py")

_spec = importlib.util.spec_from_file_location("old_build_docx", OLD)
_old = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_old)
TABLES = _old.TABLES


def nomenclature_rows():
    tree = ast.parse(open(OLD, encoding="utf-8-sig").read())
    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef) and fn.name == "nomenclature":
            for st in fn.body:
                if isinstance(st, ast.Assign) and st.targets[0].id == "rows":
                    return [list(t) for t in ast.literal_eval(st.value)]
    raise SystemExit("nomenclature rows not found")


def main():
    cfg = {
        "title": _old.TITLE, "author": _old.AUTHOR, "enrollment": _old.ENROLL, "department": _old.DEPT,
        "specialization": _old.SPEC, "supervisor": _old.SUPERVISOR, "co_supervisor": "N/A",
        "date": "January 2027", "logo": None,
        "text_dir": "../text", "figures_dir": "../figures", "listings_dir": "../code", "build_dir": "build",
        "refs_file": "../code/refs.py", "tables_module": "make_config.py",
        "abstract_file": "abstract.txt", "ack_file": "ack.txt", "annexure_file": "annexure.txt",
        "chapters": [{"title": t.title().replace(" And ", " and "), "file": f} for t, f in _old.CHAPTERS],
        "nomenclature": nomenclature_rows(),
        "placeholders": {"ABLATION": "ch6_ablation.txt"},
        "publications_text": ("No papers based on this work had been published at the time of submission. Findings of "
                              "Chapters 4 and 6 (the explanation-consistency metrics, the explanation behaviour under "
                              "differential privacy and the uniform trial-matrix protocol) are intended for submission "
                              "to a peer-reviewed venue."),
        "requirements": {"min_body_pages": 60, "min_refs": 25, "min_words": 20000, "min_captions": 30},
    }
    json.dump(cfg, open(os.path.join(HERE, "config.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("wrote", os.path.join(HERE, "config.json"))


if __name__ == "__main__":
    main()
