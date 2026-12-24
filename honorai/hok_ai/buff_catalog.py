"""Versioned native configuration labels; never a substitute for live states."""
from functools import lru_cache
from copy import deepcopy
import json
from pathlib import Path
try:
    from .frozen_json import freeze
except ImportError:
    from frozen_json import freeze


class ReadOnlyConfigurationCache(dict):
    """Collector opt-in: immutable configuration templates shared across frames."""


FIELDS=('name','description','inactive_description','configured_duration_ms','configured_duration_growth_raw',
        'configured_functions','source','configuration_only','native_record_sha256')


def catalog_path():
    paths=(Path(__file__).with_name('native_buff_catalog.json'),
           Path(__file__).resolve().parents[1]/'configs/native_buff_catalog.json',
           Path(__file__).resolve().parents[1]/'native_buff_catalog.json')
    return next((path for path in paths if path.exists()),None)


@lru_cache(maxsize=1)
def _indexed_catalog():
    source=catalog_path()
    if source is None:return None
    index=source.with_suffix('.hkc')
    if not index.exists():return None
    try:from .indexed_buff_catalog import IndexedBuffCatalog
    except ImportError:from indexed_buff_catalog import IndexedBuffCatalog
    try:return IndexedBuffCatalog(source,index)
    except (OSError,ValueError,OverflowError):return None


@lru_cache(maxsize=1024)
def _readonly_configuration(ident,effect,subtype,control):
    index=_indexed_catalog()
    try:definition=index.get(ident) if index is not None else catalog().get('definitions',{}).get(str(ident))
    except (OSError,ValueError):definition=catalog().get('definitions',{}).get(str(ident))
    if definition is None or (definition['effect_type_raw'],definition['effect_subtype_raw'],definition['control_type_raw'])!=(effect,subtype,control):return None
    return freeze({name:definition[name] for name in FIELDS})


@lru_cache(maxsize=1)
def catalog():
    path=catalog_path()
    if path is not None:
        data=json.loads(path.read_text(encoding='utf8'))
        if data.get('schema')!=1 or data.get('game_version')!='12.1.1.1' or data.get('table_id')!=99:
            raise ValueError('Unsupported native Buff configuration catalog')
        return data
    return {}


def native_effect_configuration(ident,effect,subtype,control,*,cache=None):
    """Require independently read categories, not merely a reused numeric ID."""
    key=(ident,effect,subtype,control)
    if cache is not None and key in cache:return cache[key]
    if isinstance(cache,ReadOnlyConfigurationCache):
        result=_readonly_configuration(ident,effect,subtype,control)
        if result is not None:cache[key]=result
        return result
    definition=catalog().get('definitions',{}).get(str(ident))
    if definition is None or (definition['effect_type_raw'],definition['effect_subtype_raw'],definition['control_type_raw'])!=(effect,subtype,control):
        return None
    result={name:deepcopy(definition[name]) for name in FIELDS}
    # Ordinary caches share only within their snapshot. The opt-in immutable
    # cache can reuse static configuration across frames; live states stay fresh.
    if cache is not None:cache[key]=result
    return result
