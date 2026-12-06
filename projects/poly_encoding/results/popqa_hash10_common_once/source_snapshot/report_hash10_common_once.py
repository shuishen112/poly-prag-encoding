"""Package the completed hash10 per-bank common-once control in English."""

import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / 'outputs/poly-prag-encoding'
RESULTS = REPO / 'projects/poly_encoding/results'
OUT = RESULTS / 'popqa_hash10_common_once'


def load(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pc(value):
    return f'{100 * value:.2f}'


def cell(value):
    return str(value).replace('|', '\\|').replace('\r', '').replace('\n', '<br>')


def answer_cell(row):
    return f"{cell(row['eval_predict']) or '(empty)'} ({pc(float(row['f1']))})"


def main():
    audit = load(OUT / 'independent_score_audit.json')
    verification = load(OUT / 'verification.json')
    assert audit['passed'] and verification['passed']
    assert set(audit['methods']) == {'prag', 'combine'}
    before = load(OUT / 'checkpoint_inventory_before.json')
    assert before == load(OUT / 'checkpoint_inventory_after.json') and len(before) == 93
    olddir = RESULTS / 'popqa_1ep/poly2cr'
    query3dir = RESULTS / 'popqa_common_once/common_once'
    assert load(olddir / 'config.json') == load(OUT / 'common_once/config.json')
    summary = dict(
        status='complete', questions=300, passage_occurrences=900,
        banks=90, documents_per_bank=10, latent_experts_per_bank=2,
        total_latent_experts=180, training_steps_added=0,
        merge_change='Pure common coefficient k_b -> 1 separately within each retrieved bank',
        formulas=load(OUT / 'ablation.json'),
        checkpoint_inventory_files=len(before), checkpoint_and_training_metadata_unchanged=True,
        original_primary_replay_exact=True, independent_audit_passed=True,
        independently_rescored_generations=audit['total_independently_rescored_generations'],
        methods={}, paper_score_reproduced=False,
        query3_reference_boundary='Descriptive only: bank membership, group size, number of banks, total experts, parameters and storage differ together.',
    )
    case_rows = {}
    eligible_ids = None
    for mode in ('prag', 'combine'):
        paths = dict(
            local_prag=RESULTS / f'popqa_1ep/official/{mode}/predict.json',
            original_hash_sum=olddir / f'{mode}_predictions.json',
            hash_common_once=OUT / f'common_once/{mode}_predictions.json',
            query3_common_once=query3dir / f'{mode}_predictions.json',
        )
        rows = {name: load(path) for name, path in paths.items()}
        assert all(len(values) == 300 for values in rows.values())
        for name, values in rows.items():
            assert all(all(a[key] == b[key] for key in ('test_id', 'question', 'answer')) for a, b in zip(values, rows['hash_common_once']))
        entry = dict(
            metrics={name: {metric: sum(float(row[metric]) for row in values) / 300 for metric in ('em', 'f1')} for name, values in rows.items()},
            input_sha256={name: sha(path) for name, path in paths.items()},
            comparisons={},
        )
        for label, key in (('original_hash_sum', 'versus_original_sum'), ('local_prag', 'versus_official'), ('query3_common_once', 'versus_query3_common_once')):
            stats = audit['methods'][mode][key]
            assert all(abs(entry['metrics'][label][metric] - stats['left'][metric]) < 1e-14 and abs(entry['metrics']['hash_common_once'][metric] - stats['right'][metric]) < 1e-14 for metric in ('em', 'f1'))
            entry['comparisons'][label] = dict(
                baseline=label, treatment='hash_common_once', n=300,
                delta_hash_common_once_minus_baseline=stats['delta_right_minus_left'],
                exact_match_disagreements=stats['exact_match_disagreements'],
                bootstrap=audit['bootstrap'],
                boundary=summary['query3_reference_boundary'] if label == 'query3_common_once' else 'Fixed checkpoints; question-paired evaluation.',
            )
        retrieval = audit['methods'][mode]['retrieval_bank_multiplicity']
        entry['retrieval_bank_multiplicity'] = {key: value for key, value in retrieval.items() if key != 'cases'}
        entry['outcome_changes_vs_original_hash'] = dict(
            raw_prediction_changed_questions=len(retrieval['changed_test_ids']),
            f1_gain_test_ids=[i for i in range(300) if float(rows['hash_common_once'][i]['f1']) > float(rows['original_hash_sum'][i]['f1'])],
            f1_loss_test_ids=[i for i in range(300) if float(rows['hash_common_once'][i]['f1']) < float(rows['original_hash_sum'][i]['f1'])],
            em_change_test_ids=[i for i in range(300) if float(rows['hash_common_once'][i]['em']) != float(rows['original_hash_sum'][i]['em'])],
        )
        assert retrieval['passed'] and retrieval['multiplicity_counts'] == {'1+1+1': 287, '2+1': 13}
        if eligible_ids is None:
            eligible_ids = retrieval['eligible_to_change_test_ids']
        assert eligible_ids == retrieval['eligible_to_change_test_ids']
        summary['methods'][mode] = entry
        case_rows[mode] = []
        for i in range(300):
            counts = retrieval['cases'][i]
            case_rows[mode].append(dict(
                test_id=i, question=rows['hash_common_once'][i]['question'], answer=rows['hash_common_once'][i]['answer'],
                retrieval=rows['hash_common_once'][i]['retrieval'],
                bank_document_counts=counts['bank_document_counts'], bank_multiplicity=counts['multiplicity'],
                common_coefficient_changes=counts['common_coefficient_changes'],
                original_hash_prediction_identical=counts['prediction_identical'], differing_fields=counts['differing_fields'],
                **{name: {field: values[i][field] for field in ('text', 'eval_predict', 'em', 'f1', 'prec', 'recall')} for name, values in rows.items()},
                delta_f1_hash_common_once_minus_original_sum=float(rows['hash_common_once'][i]['f1']) - float(rows['original_hash_sum'][i]['f1']),
            ))
    assert len(eligible_ids) == 13
    summary['retrieval'] = dict(
        bank_multiplicity_counts={'1+1+1': 287, '2+1': 13},
        common_coefficient_changes_for_questions=13,
        unchanged_distinct_bank_questions_per_mode=287,
        eligible_to_change_test_ids=eligible_ids,
        semantics='Common once per distinct bank; different banks have independently trained common factors.',
    )
    storage = {}
    for key, path in (
        ('original_hash_sum', olddir / 'prag_metrics.json'),
        ('hash_common_once', OUT / 'common_once/prag_metrics.json'),
        ('query3_common_once', query3dir / 'prag_metrics.json'),
    ):
        m = load(path)
        storage[key] = dict(parameters=m['trainable_parameters'], checkpoint_bytes=m['checkpoint_bytes'], banks=m['bank_count'], latent_experts=2*m['bank_count'])
    assert storage['original_hash_sum'] == storage['hash_common_once']
    storage['local_prag'] = dict(parameters=1_586_995_200, checkpoint_bytes=6_367_955_400, document_loras=900)
    summary['adaptation_storage'] = storage
    primary = summary['methods']['prag']['comparisons']['original_hash_sum']['delta_hash_common_once_minus_baseline']['f1']['percentage_points']
    vsprag = summary['methods']['prag']['comparisons']['local_prag']['delta_hash_common_once_minus_baseline']['f1']['percentage_points']
    summary['conclusion'] = f'Per-bank common-once changes parameter-only F1 by {primary:+.4f} percentage points versus the original hash10 Poly sum and {vsprag:+.4f} points versus local P-RAG.'
    primary_metrics = summary['methods']['prag']['metrics']
    summary['observed_effect'] = (
        f"At the unchanged 180-expert budget, parameter-only F1 changes from {pc(primary_metrics['original_hash_sum']['f1'])}% "
        f"to {pc(primary_metrics['hash_common_once']['f1'])}%, and EM changes from {pc(primary_metrics['original_hash_sum']['em'])}% "
        f"to {pc(primary_metrics['hash_common_once']['em'])}%. The observed effect is limited because only 13 of the 300 questions "
        'retrieve a bank more than once. The paired intervals below quantify question-resampling uncertainty for this fixed run.'
    )
    write(OUT / 'summary.json', summary)
    write(OUT / 'case_comparison.json', case_rows)
    affected = [dict(
        test_id=i, question=case_rows['prag'][i]['question'], answer=case_rows['prag'][i]['answer'], retrieval=case_rows['prag'][i]['retrieval'],
        bank_document_counts=case_rows['prag'][i]['bank_document_counts'],
        prag=case_rows['prag'][i], combine=case_rows['combine'][i],
    ) for i in eligible_ids]
    write(OUT / 'affected_cases.json', affected)
    lines = [
        '# PopQA: Common Once in the Original Hash10 Poly Banks', '',
        summary['conclusion'], '',
        summary['observed_effect'], '',
        'This study reuses the original 90 hash-grouped Poly banks. Each bank encodes ten document occurrences using two latent experts. It changes only how the shared common component is counted at retrieval time. Training, learned factors, routes and the original bank assignment remain fixed; no new optimizer steps are performed.', '',
        '## What common once means', '',
        'For a document in bank `b`, the learned update is `(Ac_b + q_d Da_b)(Bc_b + q_d Db_b)`. If a query retrieves `k_b` documents from that bank, the two inference rules are:', '',
        '```text',
        's1_b = sum(q_d for retrieved documents in bank b)',
        's2_b = sum(q_d ** 2 for retrieved documents in bank b)',
        '',
        'original per bank: k_b Ac_b Bc_b + s1_b (Ac_b Db_b + Da_b Bc_b) + s2_b Da_b Db_b',
        'common once:           Ac_b Bc_b + s1_b (Ac_b Db_b + Da_b Bc_b) + s2_b Da_b Db_b',
        '```', '',
        'Contributions from distinct banks are summed, retaining the original `alpha / rank = 16` multiplier. Different banks have independently trained common factors, so the control retains one common update for every participating bank. It does not choose one global common factor across unrelated banks. Both cross terms and the residual-squared term remain unchanged. The backbone is evaluated once in both variants.', '',
        '## Why only 13 questions can change', '',
        '| Retrieved bank multiplicity | Questions | Effect of the control |',
        '| --- | ---: | --- |',
        '| 1 + 1 + 1: three distinct banks | 287 | Each bank already contributes its common update once; the complete prediction must remain identical. |',
        '| 2 + 1: two documents share one bank | 13 | Only the repeated bank changes its common coefficient from two to one. |',
        '| 3: all documents in one bank | 0 | This pattern does not occur in the original hash grouping. |', '',
        'The independent audit verified exact equality of every saved prediction field, including raw generated text, for all 287 distinct-bank questions in each mode. The full 300-question original parameter-only evaluation was also replayed and reproduced exactly before running the control.', '',
        'This invariance also limits what this particular control can achieve: even if all 13 eligible questions obtained F1 = 1, the unchanged 287 answers would cap parameter-only F1 at **9.2952%** and text-assisted F1 at **15.6706%**. Those optimistic bounds are below the corresponding local P-RAG scores of 9.3573% and 20.1580%. These are bounds on this inference-only intervention with these frozen outputs, not bounds on hash10 Poly after retraining or other method changes.', '',
        '## Complete measured results', '',
        'Scores below are percentages on the same 300 cached PopQA questions. The two hash rows share exactly the same checkpoints and capacity. The query3 row is a descriptive reference with more banks and more adaptation parameters; it does not isolate a causal grouping effect.', '',
        '| Method | Banks / adaptation units | Latent experts | Parameter-only EM | Parameter-only F1 | With retrieved text EM | With retrieved text F1 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for key, label, units, experts in (
        ('local_prag', 'Independent P-RAG', '900 document LoRAs', '—'),
        ('original_hash_sum', 'Hash10 Poly, original sum', '90 banks', '180'),
        ('hash_common_once', '**Hash10 Poly, common once per bank**', '90 banks', '180'),
        ('query3_common_once', 'Query3 Poly, common once (reference)', '300 banks', '600'),
    ):
        values = [summary['methods'][mode]['metrics'][key][metric] for mode in ('prag', 'combine') for metric in ('em', 'f1')]
        lines.append(f'| {label} | {units} | {experts} | ' + ' | '.join(pc(x) for x in values) + ' |')
    lines += ['', '## Paired differences', '',
        'Differences are hash10 common-once minus the named baseline, in percentage points. The 95% intervals use 10,000 question-pair bootstrap replicates, seed 42. They condition on these trained checkpoints and do not measure training-seed variation or correct dependence from shared banks.', '',
        '| Mode | Baseline | EM difference [95% CI] | F1 difference [95% CI] |',
        '| --- | --- | ---: | ---: |']
    for mode, name in (('prag', 'Parameter-only'), ('combine', 'With retrieved text')):
        for baseline, label in (('original_hash_sum', 'Original hash10 sum'), ('local_prag', 'Local P-RAG'), ('query3_common_once', 'Query3 common-once (descriptive)')):
            differences = summary['methods'][mode]['comparisons'][baseline]['delta_hash_common_once_minus_baseline']
            cells = []
            for metric in ('em', 'f1'):
                delta = differences[metric]
                lo, hi = [100 * value for value in delta['paired_bootstrap_95_ci']]
                cells.append(f"{delta['percentage_points']:+.2f} [{lo:+.2f}, {hi:+.2f}]")
            lines.append(f'| {name} | {label} | ' + ' | '.join(cells) + ' |')
    lines += ['', '## All 13 questions eligible to change', '',
        'A repeated bank makes a question eligible for a changed update; the generated answer can still remain identical. Each answer cell gives the official extracted answer followed by its F1 percentage. Raw text, accepted answer aliases, scores and retrieval references are preserved for every case in [affected_cases.json](affected_cases.json); [case_comparison.json](case_comparison.json) contains all 300 paired questions in both modes.', '',
        'All 13 eligible parameter-only raw predictions changed: F1 increased for IDs 89, 219 and 235, decreased for ID 282, and stayed equal for the other nine. In text-assisted mode, 12 raw predictions changed; F1 increased for IDs 89, 219, 235 and 247, with no F1 decreases. No question changed exact-match correctness in either mode, so both EM scores remained unchanged.', '',
        '| ID | Question | Parameter-only: original → common once | With text: original → common once |',
        '| ---: | --- | --- | --- |']
    for i in eligible_ids:
        p, c = case_rows['prag'][i], case_rows['combine'][i]
        lines.append(f"| {i} | {cell(p['question'])} | {answer_cell(p['original_hash_sum'])} → {answer_cell(p['hash_common_once'])} | {answer_cell(c['original_hash_sum'])} → {answer_cell(c['hash_common_once'])} |")
    lines += ['', '## Capacity and fixed settings', '',
        '| Method | Adaptation parameters | Serialized adaptation bytes |',
        '| --- | ---: | ---: |']
    for key, label in (('local_prag', 'Independent P-RAG'), ('original_hash_sum', 'Hash10 Poly, either merge'), ('query3_common_once', 'Query3 Poly reference')):
        data = storage[key]
        lines.append(f"| {label} | {data['parameters']:,} | {data['checkpoint_bytes']:,} |")
    lines += ['',
        'The frozen backbone is excluded. No adapter parameters or checkpoint bytes are added by the common-once rule. The original hash grouping uses 180 latent experts; the query3 reference uses 600, and its parameter count is approximately 3.33 times larger. Group membership and capacity therefore change together between those references.', '',
        'All hash10 settings are inherited from the original run: 300 questions, 900 retrieved document occurrences, rank 2, alpha 32, dropout 0, seed 42, one epoch, batch size 1, common/residual learning rate 0.0003, router learning rate 0.03, AdamW weight decay 0.01, no gradient clipping, FP32 with highest matrix precision, official prompts, greedy generation limited to 20 tokens, and the pinned official answer extraction/scoring. Routing remains a learned per-document-instance-ID lookup. The control does not retrain the router or use query text to choose expert weights.', '',
        '## Verification and provenance', '',
        '- The original parameter-only merge was replayed on all 300 questions. Every raw generation, extracted answer, retrieval and score matched the saved original rows. [Replay check](original_sum_replay/replay_check.json).',
        '- SHA256 inventories of all 90 checkpoints plus the training configuration, dataset manifest and training log were identical before and after the control. [Before](checkpoint_inventory_before.json), [after](checkpoint_inventory_after.json), [verification](verification.json).',
        '- Both saved evaluation configurations equal the historical hash10 training configuration. Inference-only changes and helper hashes are recorded separately in [ablation.json](ablation.json).',
        '- All 287 questions retrieving three distinct banks retained their complete prediction rows in both modes. [Runtime invariance check](retrieval_invariance.json).',
        f"- The [independent audit](independent_score_audit.json) rescored {audit['total_independently_rescored_generations']:,} raw generations through the pinned author's scorer with zero discrepancies, independently recomputed all paired comparisons, and checked retrievals against the historical bank manifest. The local audit compares remotely generated checkpoint inventories; it does not independently reread remote weight files.",
        '- [Math validation log](math_tests.log), [console log](console.log), and [source snapshots](source_snapshot/) are retained with the text evidence. Checkpoint weights remain on the experiment server.', '',
        '## Run the control', '',
        'From the repository root, reuse the completed original hash10 run:', '',
        '```bash',
        'python -m projects.poly_encoding.popqa_hash10_common_once \\',
        '  --official-root work/prag_popqa/official \\',
        '  --run runs/popqa_reproduction/poly2cr_1ep_ieee \\',
        '  --init-adapter runs/popqa_reproduction/official/offline/qwen2.5-1.5b-instruct/rank=2_alpha=32/base_weight \\',
        '  --output-dir runs/popqa_reproduction/poly2cr_hash10_common_once',
        '```', '',
        'Use a new or empty output directory. Set `--run` to the actual frozen hash10 checkpoint directory; the runner verifies the saved source hashes, group size, bank count and protocol. It first replays the original primary evaluation, then runs common-once in both modes, checks the distinct-bank invariance, and hashes the original files again.', '',
        '## Interpretation boundary', '',
        'This experiment isolates per-bank counting of the pure common term at inference for one fixed hash10 checkpoint set. Since only 13 queries retrieve a bank more than once, it tests a substantially smaller affected subset than the query3 control, where all three retrieved documents always share one bank. It does not test averaging independent common factors across banks, retraining with a merge-aware objective, other coefficient values, different routing learning rates or arbitrary future retrieval sets.', '',
        'The local one-epoch P-RAG run remains below the v1 paper\'s previously recorded 18.85% parameter-only F1 reference; the paper result has not been reproduced. Comparisons with the local baseline must therefore be distinguished from reproducing or surpassing the paper.', '',
        '## Evidence and code', '',
        '- [Machine-readable summary](summary.json), [all paired cases](case_comparison.json), and [all 13 eligible cases](affected_cases.json).',
        '- [Parameter-only predictions](common_once/prag_predictions.json) and [metrics](common_once/prag_metrics.json).',
        '- [Text-assisted predictions](common_once/combine_predictions.json) and [metrics](common_once/combine_metrics.json).',
        '- [Hash10 control entrypoint](../../popqa_hash10_common_once.py) and [shared common-once formula](../../popqa_common_once.py).',
        '- [Original hash10 experiment](../popqa_1ep/README.md) and [query3 common-once reference](../popqa_common_once/README.md).', '',
    ]
    (OUT / 'README.md').write_text('\n'.join(lines))
    snapshot = OUT / 'source_snapshot'
    snapshot.mkdir(exist_ok=True)
    for directory in (RESULTS / 'popqa_1ep/source_snapshot',):
        for path in directory.glob('*.py'):
            shutil.copy2(path, snapshot / path.name)
    for name in ('popqa_hash10_common_once.py', 'popqa_common_once.py', 'popqa_evaluate.py', 'tests/test_popqa_common_once.py'):
        path = REPO / 'projects/poly_encoding' / name
        if path.exists():
            shutil.copy2(path, snapshot / path.name)
    for name in ('report_hash10_common_once.py', 'audit_hash10_common_once.py'):
        shutil.copy2(Path(__file__).with_name(name), snapshot / name)
    print(summary['conclusion'])
    for mode, data in summary['methods'].items():
        print(mode, json.dumps(data['metrics']))
        print(mode, json.dumps(data['retrieval_bank_multiplicity']))


if __name__ == '__main__':
    main()
