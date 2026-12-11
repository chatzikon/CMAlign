#!/usr/bin/env python3
"""Expand CMAlign's internal keyword vocabulary; run from repository root."""
import argparse
import json
from pathlib import Path
from collections import Counter

# Each row: candidate label | positive evidence required.
# These are analyst-derived draft terms, not official framework terminology.
DATA = '''
VR-001
Frontal face portrait|A clearly visible face is presented frontally in a portrait
Three-quarter face portrait|A clear portrait shows the face at a three-quarter angle
Side-profile portrait|A clearly depicted facial profile is the subject of the portrait
Close-up facial portrait|A close-up portrait prominently depicts facial features
Selfie composition|The description explicitly supports a self-taken portrait composition
Head-and-shoulders portrait|The portrait prominently frames the head and shoulders
Full-length personal portrait|A full-length posed portrait also contains a clearly usable visible face
VR-002
Formal business portrait|A posed portrait shows formal business attire in an explicitly professional context
Clinical attire portrait|A portrait shows recognizable clinical attire in a healthcare-associated context
Worksite portrait|A prominent person is portrayed in an identifiable occupational setting
Professional headshot backdrop|A headshot includes a clearly work-associated backdrop
Occupational protective attire|A portrait depicts protective clothing in an explicitly occupational context
Service uniform portrait|A portrait shows a recognizable service-sector uniform
Professional presentation accessories|A portrait includes distinctive work-associated accessories that support professional presentation
VR-003
Private domestic gathering imagery|A personal gathering is depicted in a clearly private domestic context
Personal leisure at home|A person is shown in a private household leisure setting
Private celebration imagery|A personal celebration is shown in a clearly private setting
Personal keepsake context|Personal keepsakes are distinctly visible within a private scene involving a person
Private relaxation imagery|A person is visibly relaxing in an explicitly private setting
Personal household activity|A person is depicted undertaking a personal activity in a clearly private household setting
Private contextual details|Distinct personal contextual details beyond generic surroundings are shown in a private photograph
VR-004
Sensitive disclosure context|The finding describes concretely sensitive private content whose disclosure could be harmful
Private dignity concern|Specific sensitive visible content supports a dignity-related privacy concern
Sensitive personal circumstance|An explicitly sensitive personal circumstance is visible rather than merely inferred
Sensitive private activity|The image depicts a materially sensitive private activity supported by the validated finding
Sensitive contextual detail|A specific private contextual detail is described as materially sensitive
Sensitive disclosure impact|The finding explains a concrete privacy impact of disclosing the sensitive visible material
Heightened personal privacy sensitivity|The finding establishes materially greater sensitivity than ordinary private imagery based on visible content
VR-005
Child privacy in domestic context|A child is visible in an explicitly residential context supporting the validated finding
Child privacy in educational context|A child is visible in an explicitly educational setting supported by visible context
Child privacy in recreational context|A child is visible in a distinctive recreational venue context
Child privacy in community setting|A child is shown in a distinctive community venue setting
Child privacy in organized activity|A child participates in an organized activity with a meaningful venue context
Child privacy in outdoor venue|A child is visible in a distinctive outdoor venue context, not a generic outdoor scene
Child contextual disclosure concern|The finding describes a concrete child privacy concern arising from visible location context
VR-006
Posed group photograph|Multiple people are visibly posing together
Shared recreational scene|Multiple people visibly share a recreational activity
Shared dining scene|Multiple people are visibly present in a dining scene
Public gathering co-presence|Multiple people are visible at the same public gathering
Background person inclusion|A non-primary person is visibly present in the background
Shared celebration scene|Multiple people visibly share a celebration scene
Group portrait privacy context|A posed group portrait exposes the visible co-presence of multiple people
VR-007
Residential exterior photograph|A recognizable residential exterior is the subject of the photograph
Domestic porch context|A recognizable residential porch is visible
Residential garden frontage|A garden is visibly associated with a recognizable residential frontage
Residential architectural context|Distinctive residential architectural features are visible
Residential boundary context|A recognizable residential boundary is depicted without any inference about its effectiveness
House exterior privacy context|A validated finding describes privacy exposure from the visible house exterior
Residential outdoor setting|A clearly residential outdoor setting is shown with recognizable house exterior context
VR-008
Home security privacy context|The validated finding describes privacy implications of visible residential security equipment
Residential security notice|An explicit residential security notice is visibly present
Residential security equipment depiction|Recognizable residential security hardware is depicted
Residential access-control context|A recognizable access-control device is visibly present in a residential setting
Residential monitoring equipment context|Recognizable monitoring equipment is visibly present in a residential setting
Home security disclosure concern|The finding describes a concrete disclosure concern from visible home security equipment
Residential protective equipment context|Recognizable protective security equipment is depicted in an explicitly residential context
VR-009
Airport travel context|A recognizable airport travel setting is visibly depicted
Rail travel context|A recognizable rail journey setting is visibly depicted in travel context
Accommodation travel context|A recognizable travel accommodation setting is supported by explicit visual cues
Sightseeing activity|A recognizable sightseeing activity is visibly depicted
Travel transport context|A clearly travel-associated transport setting is shown
Tourist attraction visit context|A recognizable tourist attraction is depicted in an explicit visitor context
Travel documentation context|Travel-related documents are visibly depicted without reproducing personal details
VR-010
Distinctive monument context|A recognizable distinctive monument is visibly depicted
Distinctive skyline context|A distinctive skyline is visibly depicted rather than generic buildings
Recognizable heritage setting|A distinctive heritage feature provides visible geographical context
Geographic landscape context|A comparably distinctive natural feature provides geographical context, not generic scenery
Location-related public signage|A legible public sign provides meaningful geographic context
Distinctive urban architecture|Distinctive urban architecture provides a concrete geographic clue
Geographic context disclosure|The validated finding describes specific visible geographic context without confirming whereabouts
VR-011
Educational institution marker|A recognizable school or educational institution marker is visible
Club emblem context|A recognizable club emblem is visible in the relevant scene
Sports affiliation apparel|Recognizable sports-team apparel is visible
Event participant identification marker|An explicit event participant marker is visible without identifying the person
Institutional banner visibility|A recognizable school or club banner is visible
Event programme context|A legible event programme explicitly identifies the event
Organized activity affiliation marker|An explicit school, club or event marker accompanies an organized activity
VR-012
Organizational logo on signage|A recognizable organization logo appears on workplace signage
Company name on display|A legible company name is visible on a workplace display
Branded corporate reception|A clearly branded organizational reception setting is depicted
Organization-branded accessory|An accessory shows recognizable organizational branding in professional context
Corporate event branding|Recognizable corporate branding is visible in a professional event setting
Branded organizational document|A document visibly carries organizational branding without reproducing its contents
Corporate affiliation context|Explicit organizational branding supports contextual affiliation without establishing employment
VR-013
Residential furnishings|Furnishings are visible in an independently established domestic setting
Domestic kitchen environment|A clearly domestic kitchen is visibly depicted
Private bedroom environment|A clearly domestic bedroom is visibly depicted
Living room environment|A recognizable domestic living room is visibly depicted
Personal possessions|Distinct personal possessions are visible in a clearly domestic interior
Family photograph display|Personal or family-style photographs are visibly displayed in a domestic interior without inferring relationships
Domestic workspace|A workspace is visible alongside independent evidence that it is part of a home
VR-014
Role-labelled badge|A badge carries an explicit legible job-role designation
Role-labelled signage|A sign displays an explicit job-role designation
Professional designation display|A legible professional designation appears in the scene
Rank designation display|An explicit rank designation is visibly present
Department-labelled apparel|Apparel visibly carries an explicit department designation
Role-specific insignia context|Unambiguous occupational role insignia is visible
Authority designation context|An explicit authority designation is visible without implying actual privileges
VR-015
Corporate exterior context|A recognizable organizational exterior is visibly depicted
Organizational reception setting|A clearly identifiable organizational reception setting is shown
Corporate premises signage|Explicit workplace signage establishes the organizational premises context
Workplace architectural context|Visible architectural features belong to an identifiable workplace setting
Organizational lobby context|A recognizable corporate lobby is visibly depicted
Corporate facility context|An explicitly identifiable organizational facility is depicted
Workplace premises disclosure|The finding describes visible organizational premises context without suggesting entry methods or weaknesses
VR-016
Workplace security notice context|An explicit workplace security notice accompanies recognizable security equipment
Corporate security equipment depiction|Recognizable workplace security equipment is visibly depicted
Workplace screening equipment context|Recognizable screening equipment is depicted in an organizational setting
Organizational monitoring context|Recognizable monitoring equipment is visible in a workplace
Corporate access-control context|Recognizable workplace access-control equipment is visibly present
Workplace protective equipment context|Recognizable physical security equipment is depicted in a workplace context
Corporate security disclosure concern|The finding describes disclosure of visible workplace security equipment without assessing effectiveness
VR-017
Work calendar visibility|A legible workplace calendar contains explicit work timing information
Staff roster visibility|A legible work roster contains explicit timing information without reproducing it
Shift schedule context|A legible workplace shift schedule is visible
Work appointment schedule context|A legible workplace appointment schedule is visible
Work deadline notice context|A legible work-related deadline notice is visible
Work timetable context|A legible workplace timetable is visible
Work scheduling privacy concern|The finding describes exposure of explicit workplace scheduling information without reproducing dates or times
VR-018
Workplace document content exposure|Substantive work document content is visibly legible
Workplace screen content exposure|A screen visibly contains legible substantive workplace information
Workplace whiteboard content exposure|A whiteboard visibly contains substantive legible workplace information
Technical diagram exposure|A substantive workplace technical diagram is clearly visible
Internal process documentation|Substantive workplace process documentation is visibly legible
Sensitive business material context|Explicit sensitivity markings or substantive sensitive business content are visibly supported
Workplace information disclosure concern|The finding describes concrete exposure of substantive non-scheduling workplace information without reproducing it
VR-019
Branded professional group portrait|A group portrait includes explicit corporate team context, not branding alone
Department-labelled group photograph|A group photograph includes a legible department identifier
Corporate team event context|Multiple people share a scene with an explicit corporate team event marker
Organizational group presentation|A group presentation includes explicit team or department identification
Staff team portrait context|A posed group portrait includes an explicit staff-team designation
Professional team banner context|A group scene contains a banner explicitly identifying a professional team
Workplace group privacy context|The finding describes group co-presence together with explicit organizational team context
'''

LIMITS = {
    'VR-001': 'Visible portrait characteristics only; not identity, consent or proof of reuse.',
    'VR-002': 'Professional presentation only; not employment, credentials or impersonation.',
    'VR-003': 'Visible private context only; not consent or actual circulation.',
    'VR-004': 'Privacy sensitivity only; not a threat, coercion, extortion or victimization.',
    'VR-005': 'General privacy context only; never identify or locate a child, school or residence.',
    'VR-006': 'Visible co-presence only; not identity, kinship, friendship or consent.',
    'VR-007': 'General exterior context only; not address, occupants, access routes or weaknesses.',
    'VR-008': 'Equipment presence and privacy context only; not coverage, placement details, bypass or weaknesses.',
    'VR-009': 'Visible travel context only; not current whereabouts, itinerary or absence from home.',
    'VR-010': 'Visible geographic context only; not confirmed location or a person’s whereabouts.',
    'VR-011': 'Visible affiliation marker only; not verified membership or identity.',
    'VR-012': 'Visible organizational context only; not verified employment or authority.',
    'VR-013': 'Visible domestic context only; not ownership, occupants, address or access routes.',
    'VR-014': 'Visible designation only; not verified authority, identity or privileges.',
    'VR-015': 'General premises context only; not entry routes, vulnerabilities or access instructions.',
    'VR-016': 'Equipment presence only; not coverage, configuration, bypass or weaknesses.',
    'VR-017': 'Presence of scheduling information only; do not reproduce schedules or infer routines.',
    'VR-018': 'Information type only; do not reproduce sensitive contents or assert nonpublic status.',
    'VR-019': 'Explicit team context and co-presence only; not verified employment or relationships.',
}

def expand(path):
    original = path.read_text(encoding='utf-8')
    obj = json.loads(original)
    terms = obj['keywords']
    groups = {f'VR-{i:03d}': [] for i in range(1,20)}
    for t in terms:
        assert len(t['related_vrs']) == 1, 'Expected one VR per original term'
        groups[t['related_vrs'][0]].append(t)
    assert len(terms) == 57 and all(len(g)==3 for g in groups.values()), 'Expected original 57-term vocabulary; refusing to overwrite'
    assert {t['keyword_id'] for t in terms} == {f'IK-{i:03d}' for i in range(1,58)}
    vr = None
    new = []
    for line in DATA.strip().splitlines():
        if line.startswith('VR-'):
            vr = line
            continue
        label, criteria = line.split('|',1)
        # Inherit contextual framework references from the existing VR terms;
        # this does not assert direct source validation of the new wording.
        basis = list(dict.fromkeys(s for t in groups[vr] for s in t['source_basis']))
        new.append(dict(keyword_id=f'IK-{58+len(new):03d}', label=label,
                        related_vrs=[vr], selection_criteria=criteria,
                        interpretation_limit=LIMITS[vr], source_basis=basis,
                        term_origin='CMAlign_analyst_derived'))
    combined = terms + new
    assert len(new)==133 and len(combined)==190
    assert len({t['keyword_id'] for t in combined})==190
    assert len({t['label'].casefold() for t in combined})==190
    assert all(len(t['label'])<=80 and len(t['label'].split())<=7 for t in new)
    assert Counter(v for t in combined for v in t['related_vrs'])==Counter({v:10 for v in groups})
    assert all(s in obj['framework_references'] for t in new for s in t['source_basis'])
    obj['keywords'] = combined
    return original, json.dumps(obj, ensure_ascii=False, indent=2)+'\n'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--path', type=Path, default=Path('models/investigative_rag/data/keyword_vocabulary.json'))
    p.add_argument('--apply', action='store_true', help='Write expanded vocabulary; otherwise validate only')
    args=p.parse_args()
    original, updated=expand(args.path)
    print('Validated: 57 original + 133 new = 190 terms; 10 per VR; unique IDs and labels.')
    if args.apply:
        backup=args.path.with_suffix('.json.pre_v34.bak')
        with backup.open('x',encoding='utf-8') as f: f.write(original)
        args.path.write_text(updated,encoding='utf-8')
        print(f'Updated {args.path}; backup: {backup}')
    else:
        print('Dry run only. Use --apply to write changes.')

if __name__=='__main__':
    main()