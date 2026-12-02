#!/usr/bin/env python3
"""Targeted CMAlign patch: result-level investigative keywords + richer tag prompt.

Run from the CMAlign repository root:
    python update_cmalign_investigative_keywords.py

Does not alter image analysis, RAG retrieval, VR validation, or JSON keyword contents.
Creates .bak backups; performs preflight checks and compiles before writing.
"""
from pathlib import Path
import ast
import shutil
import sys

ROOT = Path(__file__).resolve().parent
FILES = {
    "api/server.py": ROOT / "api/server.py",
    "models/investigative_rag/structured_output.py": ROOT / "models/investigative_rag/structured_output.py",
    "UI/app.py": ROOT / "UI/app.py",
}


def replace_once(text, old, new, name):
    n = text.count(old)
    if n == 1:
        return text.replace(old, new, 1)
    if n == 0 and new in text:
        return text  # This particular change was already applied.
    raise RuntimeError(f"{name}: expected one occurrence of the old text, found {n}. No files changed.")


def patch_server(src):
    old = '''                            "investigative_keywords": model_result.get(
                                "investigative_keywords", []
                            ),
'''
    # Idempotency: a result-level key already exists after the description block.
    new_sibling = '''                    "investigative_keywords": model_result.get(
                        "investigative_keywords", []
                    ),
'''
    if new_sibling in src and old not in src:
        return src
    src = replace_once(src, old, "", "api/server.py: remove nested investigative_keywords")
    anchor = '''                        },
                    },
                })
'''
    replacement = '''                        },
                    },
                    "investigative_keywords": model_result.get(
                        "investigative_keywords", []
                    ),
                })
'''
    return replace_once(src, anchor, replacement, "api/server.py: insert result-level investigative_keywords")


def patch_prompt(src):
    old = '''        "investigative_keywords: 2-3 short, distinct concepts per VALIDATED finding, "
        "based on that finding's observation and significance only. "
        "Do not include VR titles: exact titles will be attached separately. "
        "If there are no validated findings, return an empty investigative_keywords array. "
        "Never invent allegations, victims, intent, or misconduct.\\n"
'''
    new = '''        "investigative_keywords: aim for 2-3 DIFFERENT, image-specific search phrases "
        "for EACH validated finding (rather than 2-3 phrases total). "
        "Go beyond generic risk-category names and obvious paraphrases of VR titles. "
        "Highlight complementary aspects of the evidence: distinctive visible cues, "
        "the contextual information they may disclose, and a conditional privacy "
        "or security implication when actually described in the findings. "
        "Prefer concrete, searchable 2-5 word phrases over abstract repeats such as "
        "'privacy exposure', 'location exposure', or 'social context exposure'. "
        "Avoid recycling the same words across keywords; favor meaningful variety. "
        "Ground EACH term in the neutral image description and/or its corresponding "
        "validated finding; do not turn possibilities into established facts. "
        "Do not include VR titles: exact titles will be attached separately. "
        "If there are no validated findings, return an empty investigative_keywords array. "
        "Never invent an address, identity, school affiliation, criminal activity, "
        "threat, victim, intent, or misconduct.\\n"
'''
    return replace_once(src, old, new, "structured_output.py: keyword prompt")


def patch_ui(src):
    src = replace_once(
        src,
        "def display_rag_results(text):",
        "def display_rag_results(text, investigative_keywords=None):",
        "UI/app.py: function signature",
    )
    old = '''    investigative_keywords = text.get("investigative_keywords", [])
'''
    new = '''    if investigative_keywords is None:
        investigative_keywords = text.get("investigative_keywords", [])
'''
    if new not in src:
        src = replace_once(src, old, new, "UI/app.py: backward-compatible keyword argument")
    old = '''                            display_rag_results(
                                result["description"]["text"]
                            )
'''
    new = '''                            display_rag_results(
                                result["description"]["text"],
                                investigative_keywords=result.get(
                                    "investigative_keywords", []
                                ),
                            )
'''
    return replace_once(src, old, new, "UI/app.py: result-level keyword access")


def main():
    for name, path in FILES.items():
        if not path.is_file():
            sys.exit(f"Not found: {path}\nPlace this script in the CMAlign repository root.")
    old = {key: path.read_text(encoding="utf-8") for key, path in FILES.items()}
    try:
        new = {
            "api/server.py": patch_server(old["api/server.py"]),
            "models/investigative_rag/structured_output.py": patch_prompt(old["models/investigative_rag/structured_output.py"]),
            "UI/app.py": patch_ui(old["UI/app.py"]),
        }
        for name, text in new.items():
            ast.parse(text, filename=name)
    except (RuntimeError, SyntaxError) as exc:
        sys.exit(f"Preflight failed: {exc}")

    for name, path in FILES.items():
        if new[name] == old[name]:
            print(f"Already up to date: {name}")
            continue
        backup = path.with_suffix(path.suffix + ".bak")
        if backup.exists():
            print(f"Existing backup preserved: {backup}")
        else:
            shutil.copy2(path, backup)
        path.write_text(new[name], encoding="utf-8")
        print(f"Updated: {name}")
    print("Python syntax validation passed. No model or deployment test has been run.")


if __name__ == "__main__":
    main()