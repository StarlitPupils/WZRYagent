"""Canonical ordering for previously observed effect evidence, without extraction."""
import json


def event_order(event):return event['match_id'],event['first_observed_tick_ms'],event['event_id']


def read_effect_events(path):
    events={}
    if path.exists():
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                if line.strip():
                    event=json.loads(line);events[event['event_id']]=event
    return sorted(events.values(),key=event_order)


def merge_effect_events(*groups):
    events={}
    for group in groups:
        for event in group:events[event['event_id']]=event
    return sorted(events.values(),key=event_order)
