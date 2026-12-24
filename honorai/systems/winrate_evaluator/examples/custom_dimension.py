"""Template only: fill the computation after dimension details are specified."""
from winrate_eval.dimensions import DimensionResult,DimensionRegistry

class GuidedDimension:
    def compute(self,snapshot,spec,now_ms):
        # Read projected raw data from snapshot.observations. Unknowns stay None.
        return DimensionResult(None,'unknown',reason='awaiting_user_defined_dimension_formula')

def registry():
    result=DimensionRegistry();result.register('guided',GuidedDimension());return result
