import hashlib
from pathlib import Path
import unittest
from hok_ai.hero_skill_reference import HeroSkillReference

class HeroSkillReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.ref=HeroSkillReference()
    def test_original_hash_row_provenance_and_coverage(self):
        c=self.ref.catalog
        self.assertEqual(hashlib.sha256(Path(c['source_file']).read_bytes()).hexdigest(),c['source_sha256'])
        self.assertEqual(c['row_count'],3369);self.assertEqual(len(self.ref.by_hero),131)
        for hero,count in ((166,12),(107,23),(106,8),(133,22),(175,17)):
            r=self.ref.lookup(hero);self.assertEqual(len(r['matches']),count)
            self.assertTrue(all(v['sheet']=='Sheet1' and v['excel_row']>=2 for v in r['matches']))
    def test_duplicate_effect_ids_preserve_every_branch(self):
        from collections import Counter
        c=Counter((v['values'][0],v['values'][3]) for v in self.ref.catalog['rows'])
        (hero,effect),count=next((k,n) for k,n in c.items() if n>1)
        self.assertEqual(len(self.ref.lookup(hero,effect_id=effect)['matches']),count)
    def test_missing_hero_and_skill_id_never_guessed(self):
        self.assertEqual(self.ref.lookup(9999)['matches'],[])
        self.assertEqual(self.ref.lookup(175,effect_id=17520)['matches'],[])
        with self.assertRaises(ValueError):self.ref.lookup('175')
    def test_units_missing_and_zero_preserved_and_results_isolated(self):
        r=self.ref.lookup(105);rows=r['matches'];self.assertTrue(any('50/lv' in v['values'] for v in rows))
        self.assertTrue(any(None in v['values'] for v in rows));self.assertTrue(any(0 in v['values'] for v in rows))
        rows[0]['values'][1]='changed';self.assertNotEqual(self.ref.lookup(105)['matches'][0]['values'][1],'changed')
        self.assertFalse(r['live_damage_prediction_authorized']);self.assertFalse(r['current_values_verified'])
if __name__=='__main__':unittest.main()
