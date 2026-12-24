"""Summarize reported sample provenance without adding overlapping training runs."""
import argparse
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.atomic_json import save


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    reports=[]
    for path in sorted((ROOT/'runs').glob('*/latest-training.json')):
        value=read(path)
        if not str(value.get('schema','')).startswith('native-observer-temporal'):continue
        sources=value.get('loaded_observation_sources',[])
        reports.append(dict(output=str(path.parent),report=str(path),architecture=value.get('architecture','legacy'),
            parameters=value.get('parameters'),samples=value.get('samples'),windows=value.get('windows'),
            warm_started=value.get('warm_started'),checkpoint_sha256=value.get('checkpoint_sha256'),
            duplicates_removed=value.get('duplicate_history_transitions_removed'),
            loaded_sources=sources,partitions=value.get('match_splits',{})))
    families={}
    for report in reports:
        family=report['architecture']
        if family not in families or report['samples']>families[family]['samples']:families[family]=report
    runtime=read(ROOT/'.runtime/current-bot-training.json');training=runtime['training'];source=Path(training['source'])
    config=read(source/'config.json');history=config.get('demonstration_history_sources',[])
    current_paths={str(source.resolve())}|{str(Path(x['source']).resolve()) for x in history}
    legacy=families.get('legacy',{});legacy_paths={str(Path(x['source']).resolve()) for x in legacy.get('loaded_sources',[])}
    legacy_nonzero={str(Path(x['source']).resolve()) for x in legacy.get('loaded_sources',[]) if x.get('rows',0)>0}
    progress=Path(training['output'])/'evidence-extraction-progress.json'
    compatibility=Path(training['output'])/'replay-compatibility.json'
    completed=Path(training['output'])/'latest-training.json'
    result=dict(schema='native-observer-corpus-provenance-audit-v1',checked_unix_s=time.time(),
        completed_reports=len(reports),per_architecture_maximum_report=families,
        global_unique_sample_count=None,
        global_count_note='Reports overlap, epochs reuse samples, and raw archive rows are not all eligible transitions; no global unique count asserted.',
        raw_archives_and_all_prior_reports_scanned_for_unique_transition_keys=False,
        current_training=dict(output=training['output'],source=str(source),history_sources=history,
            seed=config.get('initial_observation_candidate'),reclassification=config.get('partition_reclassification'),
            progress=read(progress) if progress.exists() else None),
        earlier_legacy_sources_not_explicitly_replayed_in_current_recipe=sorted(legacy_paths-current_paths),
        earlier_legacy_nonzero_sources_not_explicitly_replayed_in_current_recipe=sorted(legacy_nonzero-current_paths),
        maximum_legacy_report_nonzero_sources_covered_by_recipe=not bool(legacy_nonzero-current_paths),
        current_replay_compatibility=read(compatibility) if compatibility.exists() else None,
        current_completed_experience_mixture=read(completed).get('experience_replay') if completed.exists() else None,
        all_historical_data_replayed_by_current_large_network=False,
        one_checkpoint_for_all_model_families=False,reports=reports)
    save(args.output,result)
    print(json.dumps(dict(completed_reports=len(reports),family_maximum_samples={k:v['samples'] for k,v in families.items()},
        legacy_sources_not_replayed=len(legacy_paths-current_paths),global_unique_sample_count=None)))

if __name__=='__main__':main()
