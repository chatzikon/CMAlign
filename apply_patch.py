#!/usr/bin/env python3
"""Install or revert the CMAlign multi-view RAG experiment safely.

Run at repository root: python /path/to/apply_patch.py --apply | --check | --revert
"""
import argparse
import ast
from datetime import datetime
from pathlib import Path
import shutil
import sys

REL_SERVICE = Path('models/showo2_qwen3_service.py')
REL_MODULE = Path('models/investigative_rag/multiview_retrieval.py')
ORIGINAL = '''        context, records = retrieve_context(\n            self.rag_retriever,\n            observation,\n            top_k=self.rag_top_k,\n            min_score=self.rag_min_score,\n        )'''
REVISED = '''        from models.investigative_rag.multiview_retrieval import retrieve_context_multiview\n        context, records = retrieve_context_multiview(\n            self.rag_retriever,\n            observation,\n            top_k=self.rag_top_k,\n            min_score=self.rag_min_score,\n        )'''


def main():
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group(required=True)
    for name in ('check', 'apply', 'revert'):
        group.add_argument('--' + name, action='store_true')
    args = p.parse_args()
    root = Path.cwd()
    service, module = root / REL_SERVICE, root / REL_MODULE
    source = Path(__file__).with_name('multiview_retrieval.py')
    if not service.is_file() or not (root / 'models/investigative_rag/inference_support.py').is_file():
        p.error('Run from CMAlign repository root')
    s = service.read_text(encoding='utf-8')
    if args.check:
        print('Service patch state:', 'installed' if REVISED in s else 'not installed' if ORIGINAL in s else 'unknown layout')
        print('Module exists:', module.exists())
        print('Knowledge and FAISS are NOT changed')
        return
    if args.apply:
        if REVISED in s:
            print('Already installed. No modifications.')
            return
        if s.count(ORIGINAL) != 1:
            p.error('Could not find unique original retrieval call; service was not modified')
        if module.exists():
            p.error(f'{module} already exists; refusing to overwrite')
        new_s = s.replace(ORIGINAL, REVISED, 1)
        ast.parse(new_s, filename=str(service))
        ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
        backup = service.with_name(service.name + '.pre_multiview_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '.bak')
        shutil.copy2(service, backup)
        shutil.copy2(source, module)
        service.write_text(new_s, encoding='utf-8')
        print('Installed:', module)
        print('Modified:', service)
        print('Backup:', backup)
    if args.revert:
        if s.count(REVISED) != 1:
            p.error('Patch not found; no modifications')
        new_s = s.replace(REVISED, ORIGINAL, 1)
        ast.parse(new_s, filename=str(service))
        service.write_text(new_s, encoding='utf-8')
        if module.exists() and module.read_bytes() == source.read_bytes():
            module.unlink()
        print('Reverted retrieval call. Other changes preserved.')


if __name__ == '__main__':
    main()