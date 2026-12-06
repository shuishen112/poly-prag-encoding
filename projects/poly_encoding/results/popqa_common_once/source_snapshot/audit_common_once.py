"""Independent standard-library scoring audit for the frozen-checkpoint merge ablation."""
import argparse
import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import re
import string
from types import SimpleNamespace
from typing import List, Union

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'outputs/poly-prag-encoding/projects/poly_encoding/results'
SCORER = ROOT / 'work/prag_popqa/official/src/utils.py'
EXPECTED_SCORER = '93eb3ff0082ca42e5e61465ede326f41bf41b6957453ddcf7f759e96253421e9'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def scorer():
    assert sha(SCORER) == EXPECTED_SCORER
    tree = ast.parse(SCORER.read_text())
    selected = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in {'BaseDataset', 'evaluate'}]
    assert [n.name for n in selected] == ['BaseDataset', 'evaluate']
    namespace = dict(re=re, string=string, Counter=Counter, List=List, Union=Union, np=SimpleNamespace(max=max))
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(SCORER), 'exec'), namespace)
    return namespace['evaluate']


def validate(rows, label, evaluate):
    assert len(rows) == 300, (label, len(rows))
    discrepancies = []
    for i, row in enumerate(rows):
        assert row['test_id'] == i
        assert isinstance(row['text'], str)
        rescored = evaluate(row['text'], row['answer'], False)
        for k, expected in rescored.items():
            same = row[k] == expected if k == 'eval_predict' else math.isclose(float(row[k]), float(expected), abs_tol=1e-14, rel_tol=0)
            if not same:
                discrepancies.append({'test_id': i, 'field': k, 'saved': row[k], 'rescored': expected})
    return discrepancies


def metrics(rows):
    return {k: sum(float(r[k]) for r in rows)/len(rows) for k in ('em', 'f1', 'prec', 'recall')}


def comparison(left, right):
    """Independent implementation: right-minus-left; question-paired bootstrap."""
    assert len(left) == len(right) == 300
    for a, b in zip(left, right):
        assert all(a[k] == b[k] for k in ('test_id', 'question', 'answer'))
    n = len(left)
    differences = [[float(b[k])-float(a[k]) for k in ('em', 'f1')] for a,b in zip(left,right)]
    samples = [[], []]
    rng = random.Random(42)
    for _ in range(10000):
        totals = [0., 0.]
        for __ in range(n):
            d = differences[rng.randrange(n)]
            totals[0] += d[0]
            totals[1] += d[1]
        for k in range(2): samples[k].append(totals[k]/n)
    counts = dict(both_correct=0, right_only_correct=0, left_only_correct=0, both_incorrect=0)
    for a,b in zip(left,right):
        x,y = int(float(a['em'])), int(float(b['em']))
        counts['both_correct' if x and y else 'right_only_correct' if y else 'left_only_correct' if x else 'both_incorrect'] += 1
    discordant = counts['right_only_correct']+counts['left_only_correct']
    smaller = min(counts['right_only_correct'], counts['left_only_correct'])
    counts['exact_mcnemar_two_sided_p'] = min(1., 2*sum(math.comb(discordant,k) for k in range(smaller+1))/(1<<discordant)) if discordant else 1.
    deltas = {}
    for i,k in enumerate(('em','f1')):
        ordered = sorted(samples[i])
        def quantile(p):
            position = (len(ordered)-1)*p
            lower,upper = math.floor(position), math.ceil(position)
            return ordered[lower]+(ordered[upper]-ordered[lower])*(position-lower)
        mean = sum(d[i] for d in differences)/n
        deltas[k] = dict(mean=mean, percentage_points=100*mean, paired_bootstrap_95_ci=[quantile(.025),quantile(.975)])
    return dict(n=n, left=metrics(left), right=metrics(right), delta_right_minus_left=deltas, exact_match_disagreements=counts)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--new-dir',type=Path,required=True)
    parser.add_argument('--replay-dir',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    evaluate=scorer()
    olddir=RESULTS/'popqa_query3_1ep/poly2cr'
    officialdir=RESULTS/'popqa_1ep/official'
    report=dict(passed=True, scope='Independent post-run scoring and paired-comparison audit; no model execution or training changes.', scorer=dict(source_url='https://github.com/oneal2000/PRAG/blob/43d7e143383040cbe16f800cd2139575f154184b/src/utils.py',sha256=EXPECTED_SCORER,execution='Executed actual author BaseDataset and evaluate AST nodes; standard-library max adapter for nonempty numeric np.max call.'), input_sha256={}, methods={}, bootstrap=dict(replicates=10000, seed=42, unit='question pair', interval='95% percentile with linear interpolation',scope='One fixed trained run; does not measure training-seed variability.'))
    provenance_dir=args.new_dir.parent
    provenance_files={k:provenance_dir/k for k in ('checkpoint_inventory_before.json','checkpoint_inventory_after.json','ablation.json','verification.json')}
    if all(p.exists() for p in provenance_files.values()):
        provenance={k:load(p) for k,p in provenance_files.items()}
        before=provenance['checkpoint_inventory_before.json']
        after=provenance['checkpoint_inventory_after.json']
        paths=[p for p in before if p.startswith('banks/') and p.endswith('/adapter.pt')]
        oldconfig=load(olddir/'config.json')
        configs={label:load(directory/'config.json')==oldconfig for label,directory in [('common_once',args.new_dir)]+([('original_sum_replay',args.replay_dir)] if args.replay_dir else [])}
        metadata_match={name:before[name]['sha256']==sha(olddir/name) for name in ('config.json','dataset_manifest.json','training.jsonl')}
        recorded=provenance['ablation.json']
        helper=ROOT/'outputs/poly-prag-encoding/projects/poly_encoding/popqa_common_once.py'
        source_match=recorded['new_source_sha256']['popqa_common_once.py']==sha(helper)
        assertions=dict(recorded_checkpoint_inventory_unchanged=before==after, checkpoint_count_is_300=len(paths)==300, all_recorded_checkpoint_sizes_and_hashes_valid=all(before[p]['bytes']>0 and re.fullmatch('[0-9a-f]{64}',before[p]['sha256']) is not None for p in paths), historical_training_metadata_hashes_match=all(metadata_match.values()), frozen_training_configs_match=all(configs.values()), new_helper_hash_matches=source_match, zero_training_steps_recorded=recorded['training_steps_added']==0, supplied_verification_passed=provenance['verification.json']['passed'])
        report['provenance']=dict(assertions=assertions, per_variant_config_match=configs, metadata_hash_match=metadata_match, boundary='Checkpoint inventories were computed on the remote server by the inference runner; this local independent audit verifies inventory equality and metadata/source consistency, and does not reread remote weight files.')
        for name,p in provenance_files.items(): report['input_sha256'][name]=sha(p)
        report['passed'] &= all(assertions.values())
    total=0
    for method in ('prag','combine'):
        newpath=args.new_dir/f'{method}_predictions.json'
        if not newpath.exists(): continue
        paths=dict(common_once=newpath,original_sum=olddir/f'{method}_predictions.json',official=officialdir/method/'predict.json')
        rows={k:load(p) for k,p in paths.items()}
        method_report=dict(rescore={}, pairing=dict(questions=300, ordered_ids_questions_aliases_identical=True,retrieval_identical=True))
        for label, p in paths.items():
            report['input_sha256'][f'{method}_{label}']=sha(p)
            errors=validate(rows[label],label,evaluate)
            method_report['rescore'][label]=dict(generations=300,fields=['eval_predict','em','f1','prec','recall'],discrepancies=errors)
            total+=300
            report['passed'] &= not errors
        assert all(a['retrieval']==b['retrieval'] for a,b in zip(rows['original_sum'],rows['common_once']))
        method_report['versus_original_sum']=comparison(rows['original_sum'],rows['common_once'])
        method_report['versus_official']=comparison(rows['official'],rows['common_once'])
        metricpath=args.new_dir/f'{method}_metrics.json'
        if metricpath.exists():
            saved=load(metricpath)
            report['input_sha256'][f'{method}_common_once_metrics']=sha(metricpath)
            equal=all(math.isclose(metrics(rows['common_once'])[k],float(saved[k]),abs_tol=1e-14,rel_tol=0) for k in ('em','f1','prec','recall'))
            method_report['saved_metrics_match_independent_aggregate']=equal
            report['passed'] &= equal
        if args.replay_dir:
            replaypath=args.replay_dir/f'{method}_predictions.json'
            if replaypath.exists():
                replay=load(replaypath)
                report['input_sha256'][f'{method}_original_sum_replay']=sha(replaypath)
                replayerrors=validate(replay,'replay',evaluate)
                total+=300
                mismatches=[i for i,(a,b) in enumerate(zip(rows['original_sum'],replay)) if a!=b]
                method_report['original_sum_replay']=dict(rescore_discrepancies=replayerrors,entire_prediction_rows_identical=not mismatches,differing_test_ids=mismatches)
                report['passed'] &= not replayerrors and not mismatches
        report['methods'][method]=method_report
    assert report['methods'], 'No complete new predictions found'
    report['total_independently_rescored_generations']=total
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:report[k] for k in ('passed','total_independently_rescored_generations')}))
    for method,r in report['methods'].items():
        print(method,json.dumps({k:r[k] for k in ('versus_original_sum','versus_official')}))
    assert report['passed']

if __name__=='__main__':main()
