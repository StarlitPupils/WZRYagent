"""Attach a verified end ledger to an existing nearby transition, never invent input."""
import math
from .bot_role_reward import SCHEMA


def validate_credit(credit):
    if (not isinstance(credit,dict) or not credit.get('source') or credit.get('winner') not in (1,2) or
            type(credit.get('gap_ms')) is not int or not 0<=credit['gap_ms']<=3000 or
            type(credit.get('reward')) not in (int,float) or not math.isfinite(credit['reward']) or
            credit.get('policy_action_fabricated') is not False):raise ValueError('Invalid verified outcome target')
    return credit


def attach_outcome(rows,outcome,maximum_gap_ms=2000):
    if not outcome.get('valid') or not outcome.get('terminal'):return False
    episode=outcome.get('episode') or {}
    if episode.get('winner') not in (1,2) or episode.get('self_camp') not in (1,2) or not episode.get('outcome_source'):return False
    for row in reversed(rows):
        if row.get('schema')!=SCHEMA or [row['session_id'],row['clock_source']]!=episode.get('scope'):continue
        if row['actor_identity'][-1]!=episode['self_camp']:continue
        if not episode['first_tick_ms']<=row['from_tick_ms']<=row['to_tick_ms']<=episode['last_tick_ms']:continue
        gap=episode['last_tick_ms']-row['to_tick_ms']
        if gap>maximum_gap_ms:return False
        if 'outcome_target' in row:return False
        row['outcome_target']={'reward':outcome['reward'],'gap_ms':gap,'source':episode['outcome_source'],
            'winner':episode['winner'],'policy_action_fabricated':False}
        return True
    return False
