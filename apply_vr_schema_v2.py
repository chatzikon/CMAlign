#!/usr/bin/env python3
"""Conservative, reversible VR category-boundary trial on evidence-first v2.

Runs at CMAlign repo root, or with --repo PATH. Does not touch inference code.
"""
import argparse
import ast
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

# Explanations of *different information exposure types*, not global vetoes.
# The model may select multiple VRs when distinct positive evidence exists.
BOUNDARIES = {
    "VR-001": {"VR-002": "VR-001 concerns reusable facial likeness; VR-002 concerns specifically professional presentation. Both can apply to a professional headshot.", "VR-013": "Portrait evidence and private-interior exposure are distinct; either or both can apply if separately visible."},
    "VR-002": {"VR-001": "A professional-looking presentation is not by itself a reusable face portrait; select both when their respective visual evidence is present.", "VR-012": "Generic professional attire or setting is not an explicit employer identifier."},
    "VR-003": {"VR-004": "Ordinary private-life context may support privacy exposure, but VR-004 additionally requires clearly sensitive material; no evidence of nonconsensual sharing is inferred.", "VR-013": "VR-003 covers visibly private personal context; VR-013 covers household interior details. Do not select both solely on the same generic furnishings."},
    "VR-004": {"VR-003": "VR-004 requires visibly materially sensitive or intimate content, not merely an everyday private image. Threats or extortion are not inferred."},
    "VR-005": {"VR-007": "VR-005 focuses on children co-depicted with meaningful location context; VR-007 focuses on residential entrance/exterior details. Both may apply if independently supported.", "VR-011": "A backpack alone does not establish school or club affiliation."},
    "VR-006": {"VR-019": "General co-presence or bystander privacy differs from an explicitly labeled corporate team. Two co-present people need not have a known relationship.", "VR-005": "Child-location privacy requires meaningful location context; VR-006 separately concerns group/bystander co-presence."},
    "VR-007": {"VR-010": "A visible home frontage supports residential exterior exposure; additional distinctive geographic cues are needed for VR-010. Ordinary neighborhood scenery alone is not sufficient.", "VR-008": "An ordinary entrance/porch is not itself a security device; VR-008 needs visible security or access equipment."},
    "VR-008": {"VR-007": "Visible security or access equipment is distinct from a generic residential entrance. A camera-style recording overlay alone does not establish physical equipment or its location.", "VR-016": "Workplace security equipment belongs to VR-016 when the workplace context is visibly supported."},
    "VR-009": {"VR-010": "A holiday/travel scene does not require an identifiable landmark; VR-010 separately requires a distinctive geographic cue. Neither proves current whereabouts."},
    "VR-010": {"VR-007": "Generic houses, roads, trees, and ordinary suburban scenery do not by themselves establish a distinctive geographic clue. VR-007 may still apply to a visible residential entryway.", "VR-009": "Travel appearance alone does not establish a distinctive identifiable landmark."},
    "VR-011": {"VR-012": "Visible school/club/event identifiers differ from explicit employer branding.", "VR-019": "An ordinary school/club/event group is not an explicitly identified corporate team."},
    "VR-012": {"VR-002": "Explicit organizational branding/identifiers are different from generic professional presentation.", "VR-014": "A company logo alone does not establish a job role or authority level."},
    "VR-013": {"VR-015": "Domestic interior evidence differs from recognizable organizational premises. An ambiguous office/study room alone should not be assumed to be a private residence or a company facility.", "VR-003": "Private household furnishings can support VR-013 without implying intimate or nonconsensually shared imagery."},
    "VR-014": {"VR-012": "Specific legible role, department, or authority markers are more specific than general company branding; either or both may be observed."},
    "VR-015": {"VR-013": "Generic desks, chairs or corridors do not automatically establish a corporate facility or a private home; use visible workplace context.", "VR-016": "Ordinary work premises/doors do not establish technical security-device exposure."},
    "VR-016": {"VR-015": "Security/access-control devices are distinct from the building or entrance alone; neither proves weakness or bypass."},
    "VR-017": {"VR-018": "A readable workplace timetable or hours sign is timing information, not automatically sensitive internal operational content."},
    "VR-018": {"VR-017": "Non-scheduling workplace information requires substantive readable content or clear confidentiality labeling; a routine calendar is not enough."},
    "VR-019": {"VR-006": "An unmarked group cannot establish a corporate team; VR-019 requires explicit team or department context. Neither proves individual employment or relationships."},
}

# Only three narrowly evidenced failure patterns receive extra clarifications.
# Other 16 VRs keep their evidence-first positive_visual_evidence and exclusions unchanged.
TARGETED = {
    "VR-008": {
        "exclusion_addendum": "A CAM/REC/timestamp graphic or surveillance-style filter without a visible security device is insufficient to identify physical security equipment or its placement. The overlay may still be described in the neutral image description."
    },
    "VR-010": {
        "exclusion_addendum": "An ordinary residential street, generic houses, trees or cars alone are not distinctive geographic identifiers. A specific legible sign, recognizable landmark or comparably distinctive geographic feature is needed."
    },
    "VR-013": {
        "exclusion_addendum": "An office or study setting whose residential versus professional character is unclear does not by itself establish private household exposure; retain VR-013 when independently visible domestic or personal household context supports it."
    },
}

BOUNDARY_LINE = '            "CATEGORY BOUNDARIES (comparison guidance, not automatic exclusion): " + "; ".join(\n                f"{other}: {meaning}" for other, meaning in row.get("distinct_from", {}).items()\n            ),\n'
ANCHOR = '            "EXCLUSIONS — do not apply if: " + rule.get("exclusions", "none"),\n'


def patch(rows, renderer):
    expected = [f"VR-{i:03d}" for i in range(1, 20)]
    if [r.get("id") for r in rows] != expected:
        raise ValueError("Expected the 19 sequential VR IDs VR-001 through VR-019")
    if '"CATEGORY BOUNDARIES (comparison guidance, not automatic exclusion): "' not in renderer:
        if renderer.count(ANCHOR) != 1:
            raise ValueError("Evidence-first v2 format_context() not found: apply evidence-first v2 first")
        renderer = renderer.replace(ANCHOR, ANCHOR + BOUNDARY_LINE)
    else:
        if renderer.count('"CATEGORY BOUNDARIES (comparison guidance, not automatic exclusion): "') != 1:
            raise ValueError("Unexpected duplicated category-boundary formatter")
    ast.parse(renderer)
    new_rows = []
    for original in rows:
        row = dict(original)
        rule = dict(row.get("finding_rule", {}))
        if not all(key in rule for key in ("positive_visual_evidence", "information_exposure", "exclusions", "risk_and_verification")):
            raise ValueError(f"{row['id']} needs evidence-first v2 finding_rule")
        vr = row["id"]
        row["distinct_from"] = BOUNDARIES[vr]
        if vr in TARGETED:
            addon = TARGETED[vr]["exclusion_addendum"]
            base = rule["exclusions"]
            if addon not in base:
                rule["exclusions"] = base.rstrip().rstrip(".") + ". " + addon
        row["finding_rule"] = rule
        row["knowledge_schema_version"] = "2.1-evidence-first-boundaries-trial"
        new_rows.append(row)
    return new_rows, renderer


def main():
    ap = argparse.ArgumentParser()
    modes = ap.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true", help="Show what would change")
    modes.add_argument("--apply", action="store_true", help="Back up and apply changes")
    ap.add_argument("--repo", type=Path, default=Path.cwd())
    opts = ap.parse_args()
    root = opts.repo.resolve()
    db = root / "models/investigative_rag/data/knowledge.jsonl"
    retrieval = root / "models/investigative_rag/retrieval.py"
    before_db = db.read_text(encoding="utf-8")
    before_retrieval = retrieval.read_text(encoding="utf-8")
    rows = [json.loads(x) for x in before_db.splitlines() if x.strip()]
    new_rows, new_retrieval = patch(rows, before_retrieval)
    new_db = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in new_rows)
    print("Validated 19 VRs; 19 boundary maps; 3 targeted exclusion clarifications")
    print("DB modified:", new_db != before_db, "Formatter modified:", new_retrieval != before_retrieval)
    if opts.check:
        print("Check only; nothing written")
        return
    if new_db == before_db and new_retrieval == before_retrieval:
        print("Already applied")
        return
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for file in (db, retrieval):
        backup = file.with_name(file.name + f".bak-{timestamp}")
        shutil.copy2(file, backup)
        print("Backup:", backup)
    db.write_text(new_db, encoding="utf-8")
    retrieval.write_text(new_retrieval, encoding="utf-8")
    print("Applied. Rebuild FAISS index and Docker API image next.")


if __name__ == "__main__":
    main()