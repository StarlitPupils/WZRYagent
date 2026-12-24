"""Historical semantic lookup only; never supplies live cooldowns or damage truth."""
from copy import deepcopy
import json
from pathlib import Path

class HeroSkillReference:
    def __init__(self,path=None):
        path=Path(path) if path else Path(__file__).resolve().parents[1]/'configs/historical/hero_skill_values_250703.json'
        self.catalog=json.loads(path.read_text(encoding='utf-8'))
        if (self.catalog.get('schema')!='historical-hero-skill-reference-v1' or
                self.catalog.get('authority')!='historical_reference_only' or self.catalog.get('controls_device') is not False):
            raise ValueError('Expected a historical reference without runtime authority')
        self.by_hero={}
        for row in self.catalog['rows']:self.by_hero.setdefault(row['values'][0],[]).append(row)

    def lookup(self,hero_id,*,effect_id=None,skill_group=None):
        if type(hero_id) is not int:raise ValueError('Exact integer hero/form ID required')
        rows=[r for r in self.by_hero.get(hero_id,[]) if
            (effect_id is None or r['values'][3]==effect_id) and (skill_group is None or r['values'][2]==skill_group)]
        return {'hero_id':hero_id,'status':'historical_reference' if rows else 'not_in_historical_reference',
            'source_sha256':self.catalog['source_sha256'],'claimed_as_of':self.catalog['claimed_as_of'],
            'headers':list(self.catalog['headers']),'matches':deepcopy(rows),'current_values_verified':False,
            'live_damage_prediction_authorized':False,'actual_cast_or_hit_verified':False}
