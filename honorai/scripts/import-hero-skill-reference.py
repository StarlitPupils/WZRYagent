"""Read an unchanged workbook into an explicitly historical, non-authoritative catalog."""
from collections import Counter,defaultdict
import hashlib,json,sys
from pathlib import Path
import openpyxl
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.atomic_json import save

def main():
    path=ROOT/'HeroSkillValue_250703.xlsx';digest=hashlib.sha256(path.read_bytes()).hexdigest()
    workbook=openpyxl.load_workbook(path,read_only=True,data_only=False)
    sheet=workbook['Sheet1'];iterator=sheet.iter_rows(values_only=True);headers=list(next(iterator))
    if len(headers)!=36 or len(set(headers))!=36:raise ValueError('Unexpected or ambiguous workbook headers')
    rows=[];heroes=defaultdict(set);ids=Counter();types=Counter();formulas=[]
    for number,values in enumerate(iterator,2):
        if not any(v is not None for v in values):continue
        if len(values)!=36 or type(values[0]) is not int or type(values[3]) is not int:raise ValueError(f'Invalid identity at row {number}')
        for col,v in enumerate(values):
            if isinstance(v,str) and v.startswith('='):formulas.append({'row':number,'column':col+1,'formula':v})
        rows.append({'sheet':'Sheet1','excel_row':number,'values':list(values)})
        heroes[values[0]].add(values[1]);ids[values[3]]+=1;types[values[4]]+=1
    workbook.close()
    if formulas:raise ValueError('Formula rows require explicit cached-value review')
    catalog={'schema':'historical-hero-skill-reference-v1','authority':'historical_reference_only',
        'source_file':str(path),'source_sha256':digest,'claimed_as_of':'2025-07-03',
        'as_of_basis':'user_statement_and_filename_not_independently_verified','headers':headers,'rows':rows,
        'hero_names':{str(k):sorted(v) for k,v in heroes.items()},'row_count':len(rows),
        'hero_or_form_id_count':len(heroes),'nonunique_effect_id_count':sum(n>1 for n in ids.values()),
        'record_types':dict(types),'numeric_strings_and_units_preserved':True,
        'effect_ids_are_not_client_skill_slot_ids':True,'current_season_values_verified':False,
        'usable_as_live_damage_truth':False,'controls_device':False}
    out=ROOT/'configs/historical/hero_skill_values_250703.json';out.parent.mkdir(parents=True,exist_ok=True);save(out,catalog)
    loaded=json.loads(out.read_text(encoding='utf-8'))
    assert loaded['rows']==rows and len(rows)==3369 and len(heroes)==131
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    summary={k:v for k,v in catalog.items() if k not in ('rows','hero_names')}
    summary['fixed_roster_rows']={str(h):sum(r['values'][0]==h for r in rows) for h in (166,107,106,133,175)}
    summary['catalog_path']=str(out);save(ROOT/'docs/HERO_SKILL_REFERENCE_AUDIT_20261022.json',summary)
    print(json.dumps({k:summary[k] for k in ('row_count','hero_or_form_id_count','nonunique_effect_id_count','fixed_roster_rows','catalog_path')},ensure_ascii=False))

if __name__=='__main__':main()
