import unittest
from unittest.mock import patch
from hok_ai import buff_catalog
from hok_ai.buff_catalog import native_effect_configuration, ReadOnlyConfigurationCache


def sample(label, function):
    return dict(name=label, description="", inactive_description=None,
                configured_duration_ms=5000, configured_duration_growth_raw=0,
                source="synthetic", configuration_only=True, native_record_sha256=None,
                effect_type_raw=1, effect_subtype_raw=0, control_type_raw=0,
                configured_functions=[
                    dict(enum=function, parameters_raw=[7], frequency_raw=250,
                         active_runtime_function_verified=False),
                    dict(type_raw=555, enum=None), dict(enum="UNUSED")])



class NativeBuffCatalogTests(unittest.TestCase):
    def setUp(self):
        self.rows = {"11": sample("shorten", "SHORTEN"), "12": sample("energy", "ENERGY"),
                     "13": sample("unknown", None), "14": sample(None, None)}
        buff_catalog._readonly_configuration.cache_clear()
        self.addCleanup(buff_catalog._readonly_configuration.cache_clear)
        self.enterContext(patch.object(buff_catalog, "_indexed_catalog", return_value=None))
        self.enterContext(patch.object(buff_catalog, "catalog", return_value={"definitions": self.rows}))


    def test_readonly_collector_cache_reuses_equal_immutable_configuration(self):
        from copy import deepcopy
        import json
        row=self.rows['11'];args=(11,row['effect_type_raw'],row['effect_subtype_raw'],row['control_type_raw'])
        first=native_effect_configuration(*args,cache=ReadOnlyConfigurationCache())
        second=native_effect_configuration(*args,cache=ReadOnlyConfigurationCache())
        self.assertIs(first,second);self.assertIs(deepcopy(first),first)
        self.assertEqual(first,self.lookup(11));self.assertEqual(json.loads(json.dumps(first)),self.lookup(11))
        with self.assertRaises(TypeError):first['name']='changed'
        with self.assertRaises(TypeError):first['configured_functions'][0]['parameters_raw'][0]=0
        with self.assertRaises(TypeError):first['configured_functions'].append({})
        with self.assertRaises(TypeError):first.__init__({'changed':True})
        with self.assertRaises(TypeError):first['configured_functions'].__init__([])
        self.assertIsNone(native_effect_configuration(11,2,20,3,cache=ReadOnlyConfigurationCache()))

    def lookup(self,ident):
        row=self.rows[str(ident)]
        return native_effect_configuration(ident,row['effect_type_raw'],row['effect_subtype_raw'],row['control_type_raw'])

    def test_synthetic_functions_distinguish_cooldown_and_energy(self):
        cooldown,energy=self.lookup(11),self.lookup(12)
        self.assertEqual(cooldown['configured_duration_ms'],5000)
        self.assertEqual(cooldown['configured_functions'][0]['enum'],'SHORTEN')
        self.assertEqual(energy['configured_functions'][0]['enum'],'ENERGY')
        self.assertEqual(energy['configured_functions'][0]['frequency_raw'],250)
        self.assertFalse(energy['configured_functions'][0]['active_runtime_function_verified'])
        self.assertNotIn('remaining_ms',energy)

    def test_native_unknown_kind_keeps_raw_and_empty_name_stays_unknown(self):
        slots=self.lookup(13)['configured_functions']
        self.assertEqual(slots[1]['type_raw'],555)
        self.assertIsNone(slots[1]['enum'])
        self.assertIsNone(self.lookup(14)['name'])
        self.assertEqual(slots[2]['enum'],'UNUSED')

    def test_reused_id_with_wrong_categories_never_joins(self):
        self.assertIsNone(native_effect_configuration(11,2,20,3))
        self.assertIsNone(native_effect_configuration(999999999,0,0,0))

    def test_caller_mutation_does_not_corrupt_cached_parameters(self):
        first=self.lookup(11);expected=first['configured_functions'][0]['parameters_raw'][0]
        first['configured_functions'][0]['parameters_raw'][0]=expected+1
        self.assertEqual(self.lookup(11)['configured_functions'][0]['parameters_raw'][0],expected)

    def test_explicit_snapshot_cache_shares_only_same_checked_categories(self):
        row=self.rows['11'];cache={}
        args=(11,row['effect_type_raw'],row['effect_subtype_raw'],row['control_type_raw'])
        first=native_effect_configuration(*args,cache=cache)
        self.assertIs(first,native_effect_configuration(*args,cache=cache))
        self.assertIsNone(native_effect_configuration(11,2,20,3,cache=cache))
        following=native_effect_configuration(*args,cache={})
        expected=following['configured_functions'][0]['parameters_raw'][0]
        first['configured_functions'][0]['parameters_raw'][0]=expected+1
        self.assertEqual(following['configured_functions'][0]['parameters_raw'][0],expected)
        self.assertEqual(self.lookup(11)['configured_functions'][0]['parameters_raw'][0],expected)


if __name__=='__main__':unittest.main()
