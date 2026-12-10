#!/usr/bin/env python3
"""CMAlign v3.2: restore evidence-first finding_rule in compact VR context.

Run from the CMAlign repository root. Only edits the imported
models/investigative_rag/multiview_retrieval.py file.
"""
from pathlib import Path
import ast
import sys

path = Path('models/investigative_rag/multiview_retrieval.py')
if not path.is_file():
    sys.exit(f'ERROR: {path} not found. Run from CMAlign repository root.')
source = path.read_text(encoding='utf-8')
old = '''        evidence = row.get('positive_visual_evidence') or row.get('visual_evidence_required')
        exposure = row.get('information_exposure') or row.get('information_exposed')
        exclusions = row.get('exclusions') or []
'''
new = '''        # v3.2: Evidence-first v2.1 rules live INSIDE finding_rule.
        # The previous compact formatter mistakenly read the top-level keys,
        # leaving positive visual evidence and exclusions mostly blank.
        rule = row.get('finding_rule') or {}
        evidence = (rule.get('positive_visual_evidence')
                    or row.get('positive_visual_evidence')
                    or row.get('visual_evidence_required'))
        exposure = (rule.get('information_exposure')
                    or row.get('information_exposure')
                    or row.get('information_exposed'))
        exclusions = rule.get('exclusions') or row.get('exclusions') or []
'''
if old not in source:
    if new in source:
        sys.exit('v3.2 already applied; nothing changed.')
    sys.exit('ERROR: expected formatter lines were not found. File unchanged.')
if source.count(old) != 1:
    sys.exit('ERROR: ambiguous formatter match. File unchanged.')
if 'selected_ids = []' not in source:
    sys.exit('ERROR: v3.1 coverage-aware retrieval missing from imported file. File unchanged.')
updated = source.replace(old,new,1)
ast.parse(updated, filename=str(path))
backup=path.with_suffix('.py.v3_1.bak')
backup.write_text(source, encoding='utf-8')
path.write_text(updated,encoding='utf-8')
print(f'Updated: {path}')
print(f'Backup:  {backup}')
print('v3.1 candidate selection preserved; knowledge/index untouched.')