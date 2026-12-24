"""Read-only capture dictionaries with an unrecorded, frame-local decision cache."""
class NativeFrame(dict):
    __slots__=('_actor_view','_rich_vectors','_sorted_heroes','_enemy_buildings')

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self._actor_view=None;self._rich_vectors={}
        self._sorted_heroes=None;self._enemy_buildings={}

    def __deepcopy__(self,memo):
        from copy import deepcopy
        result=type(self)();memo[id(self)]=result
        result.update(deepcopy(dict(self),memo))
        return result
