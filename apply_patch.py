#!/usr/bin/env python3
"""Apply CMAlign v3.3 strict applicability prompt patch.

Targets the feature/multiview-rag structured_output.py, leaves RAG, knowledge,
index, keyword generation, and postprocessing unchanged.
"""
from __future__ import annotations

import ast
import difflib
from pathlib import Path
import shutil
import sys

TARGET = Path('models/investigative_rag/structured_output.py')


def replace_segment(source: str, start: str, end: str, replacement: str) -> str:
    if source.count(start) != 1 or source.count(end) != 1:
        raise ValueError(f'Expected exactly one occurrence of markers: {start!r}, {end!r}')
    a = source.index(start)
    b = source.index(end, a + len(start))
    return source[:a] + replacement + source[b:]


def main() -> int:
    if not TARGET.exists():
        print(f'ERROR: {TARGET} not found. Run from CMAlign repository root.', file=sys.stderr)
        return 2
    original = TARGET.read_text(encoding='utf-8')
    if 'v3.3 STRICT APPLICABILITY' in original:
        print('v3.3 already applied; nothing changed.')
        return 0
    if 'def structured_prompt(existing_prompt, retrieved_records):' not in original:
        print('ERROR: structured_prompt not found; refusing to edit.', file=sys.stderr)
        return 2
    if '14. A VR finding must contain positive visual evidence' not in original:
        print('ERROR: expected existing v3.1/v3.2 Rule 14 absent; refusing to edit.', file=sys.stderr)
        return 2

    changed = original
    rule1 = '''        # v3.3 STRICT APPLICABILITY — retrieval is not evidence.
        + "1. A retrieved VR is only a candidate, not an instruction to report it. "
        + "Report a VR only if concrete visible image evidence matches that "
        + "VR's positive visual evidence requirements AND does not match "
        + "its explicit exclusions. Topical relevance, retrieval rank, generic "
        + "similarity, and possible risk by themselves are insufficient. "
        + "Evidence of an actual crime or unauthorized sharing is NOT required "
        + "when the photograph independently supports the described exposure. "
        + "Use exact allowed VR IDs and titles.\\n"

'''
    changed = replace_segment(changed,
        '        + "1. Select every retrieved VR entry that is visually relevant to the photograph. "',
        '        # + "2. Generate one finding per applicable VR entry. "', rule1)

    rule12 = '''        # v3.3: avoid mistaking an ambiguous workspace for a residence.
        + "12. Apply domestic-interior exposure consistently: a visible kitchen, "
        + "bedroom, living room, or other clearly domestic/personal space may "
        + "support a private-interior finding when actual interior layout, "
        + "furnishings, or possessions are exposed. A desk, office chairs, "
        + "bookshelves, computer, or generic personal items in an office/study "
        + "do NOT on their own establish a private household. When the setting "
        + "is ambiguous between a professional office and a home workspace, "
        + "do not assert domestic status without independently visible "
        + "residential cues. Do not infer identity, ownership, precise location, "
        + "or unauthorized sharing.\\n"

'''
    changed = replace_segment(changed,
        '        # Improved private-interior applicability rule',
        '        + "13. Calibrate risk to the specificity and sensitivity of the "', rule12)

    rule14 = '''        # v3.3: make omission of unsupported categories explicit.
        + "14. Before emitting EACH finding, check: (a) which required positive "
        + "visual cue is actually present, (b) whether the category's exclusion "
        + "applies, and (c) what distinct information exposure is supported. "
        + "If a required cue is absent, OMIT the VR altogether. Do not emit "
        + "a low-confidence or Not assessable finding explaining why a VR "
        + "does not apply. Not assessable is a risk value only for an otherwise "
        + "visually supported finding, never a substitute for applicability. "
        + "Avoid duplicate findings for a single exposure.\\n"

        + "15. Apply the same evidence rule to these common boundary cases: "
        + "For VR-007, an ordinary interior room door is NOT evidence of a "
        + "residential front entrance, visible house frontage, porch, or gate. "
        + "For VR-010, generic houses, trees, roads, vehicles, or a distant "
        + "unreadable sign are NOT a distinctive geographic clue; require a "
        + "legible location-informative sign, recognizable landmark, notable "
        + "skyline, or comparably specific visible clue. "
        + "For VR-013, a professional or ambiguous office/study cannot be "
        + "assumed to be a private household merely from desks, books, or "
        + "personal-looking items. These are boundary examples, not rules "
        + "that suppress genuinely supported findings.\\n"
'''
    changed = replace_segment(changed,
        '        + "14. A VR finding must contain positive visual evidence matching "',
        'def normalize_keywords(values, limit=10):', rule14 + '    )\n\n\n\n\n')

    try:
        ast.parse(changed, filename=str(TARGET))
    except SyntaxError as exc:
        print(f'ERROR: patch resulted in invalid Python: {exc}; no changes written', file=sys.stderr)
        return 2

    backup = TARGET.with_name(TARGET.name + '.pre_v3_3.bak')
    if backup.exists():
        print(f'ERROR: backup {backup} already exists. Move it away before applying.', file=sys.stderr)
        return 2
    shutil.copy2(TARGET, backup)
    TARGET.write_text(changed, encoding='utf-8')
    print(f'Patched {TARGET}')
    print(f'Backup: {backup}')
    print('Only structured_prompt() rules 1, 12, 14 and new 15 were changed.')
    print('--- Patch preview ---')
    preview = difflib.unified_diff(original.splitlines(), changed.splitlines(),
                                    fromfile='v3.2', tofile='v3.3', lineterm='')
    print('\n'.join(preview))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())