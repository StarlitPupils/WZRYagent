"""Immutable JSON containers for shared, version-checked configuration values."""
import math


def _immutable(*args,**kwargs):raise TypeError('Shared JSON configuration is read-only')


class FrozenDict(dict):
    __slots__=('_locked',)
    def __init__(self,*args,**kwargs):
        if hasattr(self,'_locked'):raise TypeError('Shared JSON configuration is read-only')
        dict.__init__(self,*args,**kwargs);object.__setattr__(self,'_locked',True)
    __setattr__=__delattr__=_immutable
    __setitem__=__delitem__=clear=pop=popitem=setdefault=update=__ior__=_immutable
    def __deepcopy__(self,memo):return self
    def __copy__(self):return self


class FrozenList(list):
    __slots__=('_locked',)
    def __init__(self,*args,**kwargs):
        if hasattr(self,'_locked'):raise TypeError('Shared JSON configuration is read-only')
        list.__init__(self,*args,**kwargs);object.__setattr__(self,'_locked',True)
    __setattr__=__delattr__=_immutable
    __setitem__=__delitem__=append=clear=extend=insert=pop=remove=reverse=sort=__iadd__=__imul__=_immutable
    def __deepcopy__(self,memo):return self
    def __copy__(self):return self


def freeze(value):
    if type(value) is dict:return FrozenDict((k,freeze(v)) for k,v in value.items())
    if type(value) is list:return FrozenList(freeze(v) for v in value)
    if type(value) in (str,int,bool) or value is None:return value
    if type(value) is float and math.isfinite(value):return value
    raise ValueError('Configuration must contain finite JSON values')


