import hashlib,json,struct,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from hok_ai.indexed_buff_catalog import IndexedBuffCatalog,build_index,HEADER,ENTRY
from hok_ai import buff_catalog


class IndexedBuffCatalogTests(unittest.TestCase):
    def fixture(self,root):
        source=root/'native_buff_catalog.json';index=source.with_suffix('.hkc')
        definitions={str(k):dict(name='测试',description='未知与精确数值',inactive_description=None,
            configured_duration_ms=100,configured_duration_growth_raw=0,configured_functions=[dict(numbers=[2**64-1,-0.0,1.0000000000000002])],
            source='fixture',configuration_only=True,native_record_sha256='a'*64,
            effect_type_raw=1,effect_subtype_raw=2,control_type_raw=3) for k in (1,902120,3000001)}
        source.write_text(json.dumps(dict(schema=1,game_version='12.1.1.1',table_id=99,definitions=definitions),ensure_ascii=False),encoding='utf-8')
        return source,index,definitions

    def tearDown(self):
        if buff_catalog._indexed_catalog.cache_info().currsize:
            reader=buff_catalog._indexed_catalog()
            if reader is not None:reader.close()
        buff_catalog._indexed_catalog.cache_clear();buff_catalog._readonly_configuration.cache_clear();buff_catalog.catalog.cache_clear()

    def test_all_rows_roundtrip_with_source_and_body_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            source,index,definitions=self.fixture(Path(tmp));report=build_index(source,index)
            self.assertEqual(report['definitions'],3);self.assertTrue(report['all_definitions_equal'])
            reader=IndexedBuffCatalog(source,index)
            try:
                for key,row in definitions.items():self.assertEqual(reader.get(int(key)),row)
                for missing in (0,2,902121,2**32,True,'1'):self.assertIsNone(reader.get(missing))
            finally:reader.close()
            data=bytearray(index.read_bytes());data[-1]^=1;index.write_bytes(data)
            with self.assertRaisesRegex(ValueError,'checksum'):IndexedBuffCatalog(source,index)

    def test_modified_source_and_self_consistent_bad_index_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            source,index,_=self.fixture(Path(tmp));build_index(source,index);original=source.read_bytes()
            source.write_bytes(original+b' ')
            with self.assertRaisesRegex(ValueError,'source hash'):IndexedBuffCatalog(source,index)
            source.write_bytes(original);data=bytearray(index.read_bytes());key,offset,size=ENTRY.unpack_from(data,HEADER.size)
            ENTRY.pack_into(data,HEADER.size,key,offset+1,size);magic,source_sha,_,count=HEADER.unpack_from(data)
            HEADER.pack_into(data,0,magic,source_sha,hashlib.sha256(data[HEADER.size:]).digest(),count);index.write_bytes(data)
            with self.assertRaisesRegex(ValueError,'bounds'):IndexedBuffCatalog(source,index)

    def test_readonly_lookup_does_not_load_full_catalog_and_rejects_category_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            source,index,definitions=self.fixture(Path(tmp));build_index(source,index)
            with patch('hok_ai.buff_catalog.catalog_path',return_value=source),patch('hok_ai.buff_catalog.catalog',side_effect=AssertionError('Full catalog must remain unloaded')):
                buff_catalog._indexed_catalog.cache_clear();buff_catalog._readonly_configuration.cache_clear()
                a=buff_catalog.native_effect_configuration(902120,1,2,3,cache=buff_catalog.ReadOnlyConfigurationCache())
                b=buff_catalog.native_effect_configuration(902120,1,2,3,cache=buff_catalog.ReadOnlyConfigurationCache())
                self.assertIs(a,b);self.assertEqual(a,{k:definitions['902120'][k] for k in buff_catalog.FIELDS})
                self.assertIsNone(buff_catalog.native_effect_configuration(902120,1,2,9,cache=buff_catalog.ReadOnlyConfigurationCache()))
                with self.assertRaises(TypeError):a['configured_functions'][0]['numbers'].append(4)
            self.tearDown()

    def test_missing_or_stale_index_uses_original_source_and_mutable_api_stays_isolated(self):
        with tempfile.TemporaryDirectory() as tmp:
            source,index,definitions=self.fixture(Path(tmp))
            for indexed in (False,True):
                if indexed:build_index(source,index);source.write_text(source.read_text(encoding='utf-8')+' ',encoding='utf-8')
                with patch('hok_ai.buff_catalog.catalog_path',return_value=source):
                    self.tearDown()
                    readonly=buff_catalog.native_effect_configuration(902120,1,2,3,cache=buff_catalog.ReadOnlyConfigurationCache())
                    mutable=buff_catalog.native_effect_configuration(902120,1,2,3,cache={})
                    self.assertEqual(readonly,mutable);mutable['configured_functions'][0]['numbers'].append('changed')
                    self.assertEqual(readonly,{k:definitions['902120'][k] for k in buff_catalog.FIELDS})

if __name__=='__main__':unittest.main()
