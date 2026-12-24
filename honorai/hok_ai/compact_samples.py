"""Lossless binary64 training payloads; preserve all row metadata and labels."""
import numpy as np
import sys


FLOAT_FIELDS=('features','players','effect_history','motion_history','effect_slot_counts')


def compact_row(row):
    # Per-line JSON decoders otherwise allocate identical field names and schema
    # strings once per sample. Interning preserves exact string values.
    result={sys.intern(key):value for key,value in row.items()}
    for name in ('schema','match_id','macro_proxy','relation_to_observer','label_source'):
        if type(result.get(name)) is str:result[name]=sys.intern(result[name])
    for name in FLOAT_FIELDS:
        if name in row and not isinstance(row[name],np.ndarray):
            # JSON floats are binary64. Do not quantize persistent CPU data.
            value=np.asarray(row[name],dtype=np.float64);value.setflags(write=False);result[name]=value
    return result


def joined_features(row):
    if isinstance(row['features'],np.ndarray):
        return np.concatenate((row['features'],row.get('effect_history',[0.]*8),row.get('motion_history',[0.]*8)))
    return row['features']+list(row.get('effect_history',[0.]*8))+list(row.get('motion_history',[0.]*8))
