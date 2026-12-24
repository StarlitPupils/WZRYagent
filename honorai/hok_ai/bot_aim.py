"""Geometry checks for attempted skill gestures; no hit or native range claim."""
import math

from .game_stream import project_position


def target_projection(frame, own, target, profile, *, require_visible=True):
    matrix = frame.get('camera_matrix_raw')
    points = [own.get('position_raw'), target.get('position_raw')]
    if (not isinstance(matrix, list) or len(matrix) != 16 or
            not all(isinstance(v, (int, float)) and math.isfinite(v) for v in matrix) or
            any(not isinstance(p, list) or len(p) != 3 or
                not all(isinstance(v, (int, float)) and math.isfinite(v) for v in p) for p in points)):
        return None, 'invalid_camera_or_position'
    if not profile.get('projection_calibrated'):
        return None, 'projection_profile_unverified'
    first, second = [project_position(p, matrix, *profile['resolution']) for p in points]
    if not first or not second:
        return None, 'target_or_self_behind_camera'
    if require_visible and (not first['inside_viewport'] or not second['inside_viewport']):
        return None, 'target_or_self_outside_viewport'
    dx, dy = second['x']-first['x'], second['y']-first['y']
    length = math.hypot(dx, dy)
    if length < 1:
        return None, 'target_projection_too_close'
    return {'self_screen': first, 'target_screen': second, 'direction': [dx/length, dy/length],
            'screen_distance_px': length, 'method': 'actual_target_minus_self_projection',
            'screen_ground_truth_verified': False}, None


def verify_skill_label(label, frame, own, target, profile, *, require_visible=True):
    evidence, problem = target_projection(frame, own, target, profile, require_visible=require_visible)
    if problem:
        return {'status': 'blocked', 'reason': problem, 'aim': evidence}
    if label.get('operation') != 'DRAG':
        return {'status': 'checked_target_projection', 'aim': evidence, 'direction_checked': False}
    width, height = profile['resolution']
    sx, sy = label['start']; ex, ey = label.get('end', [sx, sy])
    dx, dy = (ex-sx)*(width-1), (ey-sy)*(height-1)
    length = math.hypot(dx, dy)
    if length < 1 or not all(math.isfinite(v) for v in (dx, dy, length)):
        return {'status': 'blocked', 'reason': 'skill_drag_vector_invalid', 'aim': evidence}
    cosine = sum(a*b for a, b in zip((dx/length, dy/length), evidence['direction']))
    return {'status': 'passed' if cosine >= .995 else 'error', 'reason': 'skill_drag_toward_projected_target' if cosine >= .995 else 'skill_drag_direction_mismatch',
            'aim': evidence, 'drag_pixels': [dx, dy], 'direction_cosine': cosine,
            'game_acceptance_verified': False, 'target_hit_verified': False}
