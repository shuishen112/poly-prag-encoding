"""Independent, standard-library audit of frozen hash10 Poly common-once inference.

Uses the pinned author's scorer AST directly.  It never loads a model, optimizer,
checkpoint tensor, or project scoring/comparison implementation.
"""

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
REPO = ROOT / 'outputs/poly-prag-encoding'
RESULTS = REPO / 'projects/poly_encoding/results'
SCORER = ROOT / 'work/prag_popqa/official/src/utils.py'
SCORER_SHA256 = '93eb3ff0082ca42e5e61465ede326f41bf41b6957453ddcf7f759e96253421e9'
N = 300


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def author_evaluator():
    assert sha(SCORER) == SCORER_SHA256
    tree = ast.parse(SCORER.read_text())
    selected = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in ('BaseDataset', 'evaluate')]
    assert [node.name for node in selected] == ['BaseDataset', 'evaluate']
    namespace = dict(re=re, string=string, Counter=Counter, List=List, Union=Union, np=SimpleNamespace(max=max))
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(SCORER), 'exec'), namespace)
    return namespace['evaluate']


def rescore(rows, evaluate):
    assert isinstance(rows, list) and len(rows) == N
    discrepancies = []
    for i, row in enumerate(rows):
        assert row['test_id'] == i and isinstance(row['text'], str)
        fresh = evaluate(row['text'], row['answer'], False)
        for field, expected in fresh.items():
            same = row[field] == expected if field == 'eval_predict' else math.isclose(float(row[field]), float(expected), abs_tol=1e-14, rel_tol=0)
            if not same:
                discrepancies.append(dict(test_id=i, field=field, saved=row[field], rescored=expected))
    return dict(generations=N, fields=['eval_predict', 'em', 'f1', 'prec', 'recall'], discrepancies=discrepancies)


def metrics(rows):
    return {field: sum(float(row[field]) for row in rows) / len(rows) for field in ('em', 'f1', 'prec', 'recall')}


def compare(left, right):
    assert len(left) == len(right) == N
    for a, b in zip(left, right):
        assert all(a[field] == b[field] for field in ('test_id', 'question', 'answer'))
    differences = [[float(b[k]) - float(a[k]) for k in ('em', 'f1')] for a, b in zip(left, right)]
    rng = random.Random(42)
    samples = [[], []]
    for _ in range(10000):
        total_em = total_f1 = 0.
        for __ in range(N):
            em, f1 = differences[rng.randrange(N)]
            total_em += em
            total_f1 += f1
        samples[0].append(total_em / N)
        samples[1].append(total_f1 / N)
    counts = dict(both_correct=0, right_only_correct=0, left_only_correct=0, both_incorrect=0)
    for a, b in zip(left, right):
        x, y = int(float(a['em'])), int(float(b['em']))
        name = 'both_correct' if x and y else 'right_only_correct' if y else 'left_only_correct' if x else 'both_incorrect'
        counts[name] += 1
    discordant = counts['right_only_correct'] + counts['left_only_correct']
    minority = min(counts['right_only_correct'], counts['left_only_correct'])
    counts['exact_mcnemar_two_sided_p'] = min(1., 2 * sum(math.comb(discordant, k) for k in range(minority + 1)) / (1 << discordant)) if discordant else 1.
    deltas = {}
    for i, field in enumerate(('em', 'f1')):
        ordered = sorted(samples[i])
        def quantile(p):
            position = (len(ordered) - 1) * p
            lower, upper = math.floor(position), math.ceil(position)
            return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)
        mean = sum(row[i] for row in differences) / N
        deltas[field] = dict(mean=mean, percentage_points=100 * mean, paired_bootstrap_95_ci=[quantile(.025), quantile(.975)])
    return dict(n=N, left=metrics(left), right=metrics(right), delta_right_minus_left=deltas, exact_match_disagreements=counts)


def retrieval_audit(old, new, memberships):
    expected_bank = {doc: f'bank_{bank:03d}' for bank, docs in enumerate(memberships) for doc in docs}
    assert len(expected_bank) == 900
    multiplicities = Counter()
    eligible = []
    unchanged = []
    changed = []
    violations = []
    cases = []
    for i, (a, b) in enumerate(zip(old, new)):
        assert a['retrieval'] == b['retrieval']
        refs = a['retrieval']
        assert len(refs) == 3
        assert [ref[1] for ref in refs] == [f'q{i:04d}_p{pid}' for pid in range(3)]
        assert all(expected_bank[doc] == bank for bank, doc in refs)
        counts = Counter(bank for bank, doc in refs)
        pattern = '+'.join(str(c) for c in sorted(counts.values(), reverse=True))
        multiplicities[pattern] += 1
        repeated = max(counts.values()) > 1
        if repeated:
            eligible.append(i)
        differing_fields = sorted(field for field in set(a) | set(b) if a.get(field) != b.get(field))
        if differing_fields:
            changed.append(i)
            if not repeated:
                violations.append(dict(test_id=i, differing_fields=differing_fields))
        else:
            unchanged.append(i)
        cases.append(dict(test_id=i, bank_document_counts=dict(counts), multiplicity=pattern, common_coefficient_changes=repeated, prediction_identical=not differing_fields, differing_fields=differing_fields))
    fixed_ids = [case['test_id'] for case in cases if not case['common_coefficient_changes']]
    upper_bounds = {}
    for metric in ('em', 'f1'):
        fixed_total = sum(float(old[i][metric]) for i in fixed_ids)
        upper_bounds[metric] = dict(
            unchanged_question_score_sum=fixed_total,
            eligible_questions=len(eligible),
            optimistic_eligible_score_sum=len(eligible),
            maximum_full_dataset_mean=(fixed_total + len(eligible)) / N,
            assumption='Every eligible question scores 1; all distinct-bank questions remain fixed.',
        )
    return dict(
        passed=not violations,
        rule='If all three retrieved documents belong to distinct banks, every bank has k=1 and common-once must preserve the entire saved prediction row exactly.',
        bank_memberships_match_historical_manifest=True,
        multiplicity_counts=dict(multiplicities),
        eligible_to_change_test_ids=eligible,
        unchanged_test_ids=unchanged,
        changed_test_ids=changed,
        unchanged_eligible_test_ids=[i for i in eligible if i in unchanged],
        unchanged_distinct_bank_questions=sum(1 for c in cases if not c['common_coefficient_changes'] and c['prediction_identical']),
        distinct_bank_invariance_violations=violations,
        inference_control_upper_bounds=upper_bounds,
        cases=cases,
    )


def provenance_audit(result, olddir, newdir, replaydir):
    names = ('checkpoint_inventory_before.json', 'checkpoint_inventory_after.json', 'ablation.json', 'verification.json')
    paths = {name: result / name for name in names}
    assert all(path.exists() for path in paths.values()), 'Complete provenance files required'
    data = {name: load(path) for name, path in paths.items()}
    before, after = data['checkpoint_inventory_before.json'], data['checkpoint_inventory_after.json']
    weights = [path for path in before if path.startswith('banks/') and path.endswith('/adapter.pt')]
    oldconfig = load(olddir / 'config.json')
    config_equal = {'common_once': load(newdir / 'config.json') == oldconfig}
    if replaydir is not None:
        config_equal['original_sum_replay'] = load(replaydir / 'config.json') == oldconfig
    metadata_equal = {name: before[name]['sha256'] == sha(olddir / name) for name in ('config.json', 'dataset_manifest.json', 'training.jsonl')}
    recorded = data['ablation.json']
    source_equal = {name: sha(REPO / 'projects/poly_encoding' / name) == expected for name, expected in recorded['new_source_sha256'].items()}
    assertions = dict(
        recorded_checkpoint_inventory_unchanged=before == after,
        historical_group_size_is_10=oldconfig['group_size'] == 10,
        checkpoint_count_is_90=len(weights) == 90,
        all_recorded_checkpoint_sizes_and_hashes_valid=all(before[path]['bytes'] > 0 and re.fullmatch('[0-9a-f]{64}', before[path]['sha256']) is not None for path in weights),
        historical_training_metadata_hashes_match=all(metadata_equal.values()),
        frozen_training_configs_match=all(config_equal.values()),
        new_helper_hashes_match=bool(source_equal) and all(source_equal.values()),
        zero_training_steps_recorded=recorded['training_steps_added'] == 0,
        supplied_verification_passed=data['verification.json']['passed'],
    )
    return dict(
        passed=all(assertions.values()), assertions=assertions,
        per_variant_config_match=config_equal, metadata_hash_match=metadata_equal, helper_hash_match=source_equal,
        input_sha256={name: sha(path) for name, path in paths.items()},
        boundary='Checkpoint inventories were computed remotely by the inference runner; this local audit compares supplied inventories and verifies historical metadata/source hashes, and does not reread remote weight files.',
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-root', type=Path, default=RESULTS / 'popqa_hash10_common_once')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = args.result_root
    newdir = result / 'common_once'
    replaydir = result / 'original_sum_replay'
    assert replaydir.exists(), 'Original-sum replay is required'
    olddir = RESULTS / 'popqa_1ep/poly2cr'
    officialdir = RESULTS / 'popqa_1ep/official'
    query3dir = RESULTS / 'popqa_common_once/common_once'
    evaluate = author_evaluator()
    report = dict(
        passed=True,
        scope='Independent post-run audit of frozen hash10-to-2 common/residual Poly common-once inference; no model execution or training changes.',
        auditor_source_sha256=sha(Path(__file__)),
        official_scorer=dict(source_url='https://github.com/oneal2000/PRAG/blob/43d7e143383040cbe16f800cd2139575f154184b/src/utils.py', source_sha256=SCORER_SHA256, execution='Executed actual author BaseDataset and evaluate AST nodes; standard-library max adapter for nonempty numeric np.max call.'),
        input_sha256={}, methods={},
        bootstrap=dict(replicates=10000, seed=42, unit='question pair', interval='95% percentile with linear interpolation', scope='One fixed trained run; does not measure training-seed variability or correct shared-bank dependence.'),
        query3_reference_boundary='Query3 and hash10 differ in grouping, bank count, total expert count and compression; comparison is descriptive and does not isolate a causal grouping effect.',
    )
    provenance = provenance_audit(result, olddir, newdir, replaydir)
    report['provenance'] = provenance
    report['passed'] &= provenance['passed']
    memberships = load(olddir / 'dataset_manifest.json')['group_memberships']
    total = 0
    for method in ('prag', 'combine'):
        paths = dict(common_once=newdir / f'{method}_predictions.json', original_sum=olddir / f'{method}_predictions.json', official=officialdir / method / 'predict.json', query3_common_once=query3dir / f'{method}_predictions.json')
        rows = {name: load(path) for name, path in paths.items()}
        entry = dict(pairing=dict(questions=N, ordered_ids_questions_aliases_identical=True), rescore={})
        for name, path in paths.items():
            report['input_sha256'][f'{method}_{name}'] = sha(path)
            scored = rescore(rows[name], evaluate)
            entry['rescore'][name] = scored
            report['passed'] &= not scored['discrepancies']
            total += N
        for label in ('original_sum', 'official', 'query3_common_once'):
            entry['versus_' + label] = compare(rows[label], rows['common_once'])
        retrieval = retrieval_audit(rows['original_sum'], rows['common_once'], memberships)
        entry['retrieval_bank_multiplicity'] = retrieval
        report['passed'] &= retrieval['passed']
        metricpath = newdir / f'{method}_metrics.json'
        saved = load(metricpath)
        equal = saved['n'] == N and saved['method'] == method and all(math.isclose(float(saved[k]), v, abs_tol=1e-14, rel_tol=0) for k, v in metrics(rows['common_once']).items())
        entry['saved_metrics_match_independent_aggregate'] = equal
        report['passed'] &= equal
        report['input_sha256'][f'{method}_common_once_metrics'] = sha(metricpath)
        replaypath = replaydir / f'{method}_predictions.json'
        if replaypath.exists():
            replay = load(replaypath)
            errors = rescore(replay, evaluate)
            mismatches = [i for i, (a, b) in enumerate(zip(rows['original_sum'], replay)) if a != b]
            entry['original_sum_replay'] = dict(rescore=errors, entire_prediction_rows_identical=not mismatches, differing_test_ids=mismatches)
            report['passed'] &= not errors['discrepancies'] and not mismatches
            report['input_sha256'][f'{method}_original_sum_replay'] = sha(replaypath)
            total += N
        elif method == 'prag':
            raise AssertionError('Full primary original-sum replay is required')
        report['methods'][method] = entry
    assert report['methods']['prag']['retrieval_bank_multiplicity']['multiplicity_counts'] == report['methods']['combine']['retrieval_bank_multiplicity']['multiplicity_counts']
    report['total_independently_rescored_generations'] = total
    output = args.output or result / 'independent_score_audit.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps({key: report[key] for key in ('passed', 'total_independently_rescored_generations')}))
    for method, entry in report['methods'].items():
        print(method, json.dumps({key: entry[key] for key in ('versus_original_sum', 'versus_official', 'versus_query3_common_once')}))
        print(method, json.dumps({key: entry['retrieval_bank_multiplicity'][key] for key in ('passed', 'multiplicity_counts', 'eligible_to_change_test_ids', 'changed_test_ids', 'unchanged_distinct_bank_questions', 'distinct_bank_invariance_violations')}))
    assert report['passed']


if __name__ == '__main__':
    main()
