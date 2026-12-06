"""Write an English evidence report for the completed frozen Poly topic study."""

import hashlib
import json
from pathlib import Path
import re
import shutil
import statistics

ROOT=Path(__file__).resolve().parents[2]
REPO=ROOT/'outputs/poly-prag-encoding'
RESULTS=REPO/'projects/poly_encoding/results'
OUT=RESULTS/'poly_topic_study'
HASH_ARMS=('native','common_only','shuffle_17','shuffle_29','shuffle_43','topic_near','topic_far')
QUERY_ARMS=('native','common_only','bank_mean')
LABELS=dict(native='Native routes',common_only='Common factors only (q = 0)',shuffle_17='Route derangement, seed 17',shuffle_29='Route derangement, seed 29',shuffle_43='Route derangement, seed 43',topic_near='LDA-near route exchange',topic_far='LDA-far route exchange',bank_mean='Mean route within each bank')


def read(path):return json.loads(path.read_text())
def write(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def pct(x):return f'{100*x:.2f}'
def rho(x):return f'{x:+.4f}'
def esc(x):return str(x).replace('|','\\|').replace('\n','<br>')


def main():
    audit=read(OUT/'independent_audit.json')
    h1audit=read(OUT/'semantic_independent_audit.json')
    semantic=read(OUT/'semantic/semantic_analysis.json')
    primary=semantic['primary']
    assert audit['passed'] and h1audit['passed']
    assert audit['semantic_audit_sha256']==sha(OUT/'semantic_independent_audit.json')
    causal=audit['causal']
    assert causal['new_generations_rescored']==3000
    validation=(OUT/'validation_tests.log').read_text()
    test_count=int(re.findall(r'Ran (\d+) tests?',validation)[-1])
    assert validation.strip().endswith('OK')
    summary=dict(
        status='complete',purpose='Test bank-local content/route association and functional route assignment in frozen Poly; no claim of equivalence to LDA.',
        questions_per_arm=300,new_raw_generations=3000,reference_raw_generations_rescored=600,training_steps_added=0,
        semantic_primary=primary,semantic_results=semantic['results'],nuisance_checks=semantic['nuisance_checks'],
        causal_runs=causal['runs'],causal_bootstrap=causal['bootstrap'],numeric_boundary=causal['numeric_boundary'],
        verification=dict(independent_audits_passed=True,native_replays_exact=True,checkpoint_files_unchanged=390,training_metadata_files_unchanged=6,new_raw_generations_rescored=3000,total_raw_generations_rescored=3600,focused_validation_tests_passed=test_count),
        input_sha256=dict(semantic_analysis=sha(OUT/'semantic/semantic_analysis.json'),semantic_independent_audit=sha(OUT/'semantic_independent_audit.json'),independent_audit=sha(OUT/'independent_audit.json')),
        interpretation_limits=['No positive primary content/route association was detected under this specific LDA distance probe.','A route-exchange effect establishes dependence on document-to-route assignment, not that experts are word-distribution topics.','LDA-near/far exchanges also change route and update distance; they are not pure semantic interventions.','Training-position association is observational; its optimization mechanism is not identified.','PopQA here contains only occupation queries; broad topic generalization and unseen-document routing are not established.','The primary semantic test is prespecified; all sensitivity and causal intervals are descriptive, with no multiplicity adjustment.','The local P-RAG baseline still does not reproduce the paper score.'],
    )
    case_rows={}
    for run_name,arms in (('hash10',HASH_ARMS),('query3',QUERY_ARMS)):
        rows={arm:read(OUT/run_name/'arms'/arm/'predictions.json') for arm in arms}
        case_rows[run_name]=[]
        for i in range(300):
            native=rows['native'][i]
            case_rows[run_name].append(dict(
                test_id=i,question=native['question'],answer=native['answer'],retrieval=native['retrieval'],
                arms={arm:{key:values[i][key] for key in ('text','eval_predict','em','f1','prec','recall')} for arm,values in rows.items()},
                delta_f1_from_native={arm:float(values[i]['f1'])-float(native['f1']) for arm,values in rows.items()},
            ))
    shuffle_scores=[causal['runs']['hash10']['arms'][arm]['metrics']['f1'] for arm in ('shuffle_17','shuffle_29','shuffle_43')]
    native_hash=causal['runs']['hash10']['arms']['native']['metrics']['f1']
    summary['shuffle_summary']=dict(f1_mean=statistics.mean(shuffle_scores),f1_sample_sd=statistics.stdev(shuffle_scores),f1_min=min(shuffle_scores),f1_max=max(shuffle_scores),native_f1=native_hash,mean_delta_from_native=statistics.mean(shuffle_scores)-native_hash,scope='Three fixed route-donor permutations, not three training seeds; every seed is reported.')
    summary['conclusion']=(f"The primary LDA8 content/route correlation is {primary['mean_bank_spearman']:+.4f} "
        f"(95% bank interval {primary['bank_bootstrap_ci95'][0]:+.4f} to {primary['bank_bootstrap_ci95'][1]:+.4f}; "
        f"positive-association permutation p = {primary['one_sided_permutation_p_positive']:.3f}). "
        f"Hash10 native F1 is {pct(native_hash)}%; the three route-exchange F1 scores range from {pct(min(shuffle_scores))}% to {pct(max(shuffle_scores))}%.")
    summary['common_only_observation']='; '.join(
        f"{run_name}: native F1 {pct(causal['runs'][run_name]['arms']['native']['metrics']['f1'])}% versus common-only {pct(causal['runs'][run_name]['arms']['common_only']['metrics']['f1'])}%"
        for run_name in ('hash10','query3')
    )+'. These are posthoc interventions on the same full Poly-trained factors; paired uncertainty is reported below.'
    write(OUT/'summary.json',summary)
    write(OUT/'case_comparison.json',case_rows)
    dataset_record=ROOT/'work/prag_popqa/topic_dataset_audit.json'
    shutil.copy2(dataset_record,OUT/'dataset_audit.json')
    lines=[
        '# Are Poly Experts Organised Like Topics?', '',
        summary['conclusion'], '',
        summary['common_only_observation'], '',
        'The prespecified content/route test did not detect a positive LDA-like association. The functional probes below separately test whether the correct document-to-route assignment affects question answering. Those are distinct claims: useful document-specific routing need not form interpretable topic axes.', '',
        'This study adds no training. It reuses the completed common-factor-plus-residual Poly checkpoints, with one common update per participating bank in every inference arm. All 300 cached PopQA questions are evaluated for each of ten prespecified arms, yielding 3,000 new raw generations. Both native arms exactly replay their earlier common-once outputs.', '',
        '## Scope of the analogy', '',
        '[LDA](https://www.jmlr.org/papers/volume3/blei03a/blei03a.pdf) models a document using a mixture over topics defined by word probabilities. Here, each document ID has a learned pair of expert weights in each of 84 adapted modules. Those weights select trainable low-rank factors; they are not vocabulary distributions. Expert indices also have no shared meaning across independently trained banks or modules.', '',
        'With `q = w0 - w1`, the unscaled document update can be written as:', '',
        '```text',
        'U(q) = Ac Bc + q X + q^2 Y',
        'X = Ac Db + Da Bc',
        'Y = Da Db',
        '```', '',
        'Because the A and B factors are mixed separately, the effective update is quadratic in q, rather than a direct linear mixture of complete LoRA updates. The experiments test observable content organisation and functional routing in this parameterisation. They cannot establish that Poly is a generative topic model or that its experts correspond one-to-one with LDA topics.', '',
        '## Data and fixed checkpoints', '',
        '| Run | Documents per bank | Banks | Latent experts per bank | Total latent experts | Adaptation parameters |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
        '| Hash10, primary | 10 | 90 | 2 | 180 | 317,565,360 |',
        '| Query3, secondary | 3 | 300 | 2 | 600 | 1,058,198,400 |', '',
        'The runs use the same 900 retrieved document occurrences from 300 questions, containing 891 unique passage texts. Every evaluation question asks for an occupation. Retrieved excerpts are 100 words each and include biography fragments, ambiguous names and unrelated distractors. Query answer aliases are not document-topic labels and were never supplied to the topic models. The two bank layouts differ in membership and capacity, so cross-layout performance is descriptive rather than a controlled estimate of grouping alone.', '',
        'The earlier [ten-document synthetic fixture](../../data/ten_documents.json) has three explicitly named institution types (4 observatories, 3 seed libraries, 3 archives) within a repeated registry template. Those small lexical classes would be an illustration, not evidence of general topic discovery. [Dataset audit](dataset_audit.json).', '',
        '## Content/route association', '',
        'The primary text reference is batch LDA with 8 topics, seed 42 and 50 iterations, fitted to original retrieved passages only. Count-vectorisation uses English stop words, minimum document frequency 3, maximum frequency 0.9, at most 5,000 features, and alphabetic tokens of at least three characters. Text similarity is the cosine of the square roots of the topic-mixture vectors, also known as the Bhattacharyya coefficient.', '',
        'For each bank, the statistic is Spearman correlation between text similarity and negative mean squared distance across the complete 84-coordinate route vectors. The primary statistic averages bank correlations equally. Exact duplicate-text pairs are excluded: 4,042 of 4,050 hash10 pairs remain. A bank with constant values or fewer than three eligible pairs contributes zero and remains in the analysis.', '',
        'The null permutes complete route vectors within each bank 1,999 times, retaining each fixed text-based mask and reranking the selected distances. These statistical null permutations can contain fixed points. The 95% interval resamples the 90 banks 10,000 times. Topic fits and checkpoints stay fixed; this interval does not capture topic-fit or training-seed variation.', '',
        '| Reference / geometry | Mean bank Spearman | 95% bank bootstrap interval | Positive-association permutation p |',
        '| --- | ---: | --- | ---: |',
    ]
    selected=[
        ('**Primary: article LDA8, seed42 / routes**','article_lda_k8_seed42/route/no_exact_duplicates'),
        ('Article LDA8 / weight-update geometry','article_lda_k8_seed42/update/no_exact_duplicates'),
        ('Article TF-IDF / routes','article_tfidf/route/no_exact_duplicates'),
        ('Article LDA4 / routes','article_lda_k4_seed42/route/no_exact_duplicates'),
        ('Article LDA12 / routes','article_lda_k12_seed42/route/no_exact_duplicates'),
        ('Article LDA8, seed43 / routes','article_lda_k8_seed43/route/no_exact_duplicates'),
        ('Actual training-text LDA8 / routes','training_text_lda_k8_seed42/route/no_exact_duplicates'),
        ('Actual training-text TF-IDF / routes','training_text_tfidf/route/no_exact_duplicates'),
        ('Article LDA8 / routes, all pairs','article_lda_k8_seed42/route/all_pairs'),
        ('Article LDA8 / routes, also remove TF-IDF > 0.8','article_lda_k8_seed42/route/no_exact_or_high_tfidf'),
    ]
    for label,key in selected:
        row=semantic['results']['hash10'][key];lo,hi=row['bank_bootstrap_ci95']
        lines.append(f"| {label} | {rho(row['mean_bank_spearman'])} | [{rho(lo)}, {rho(hi)}] | {row['one_sided_permutation_p_positive']:.4f} |")
    lines += ['',
        'Only the first row is the primary positive-association test. All other rows are prespecified sensitivities; their p-values are descriptive and not multiplicity-adjusted. Actual training text reconstructs the five official encoding sequences per document after truncation, including generated rewrites and QA. That sensitivity can reveal effects of augmented content that differ from the original article.', '',
        'Weight-update distance is computed from the exported low-rank Gram products, retaining the original scale of 16. It measures the squared Frobenius distance between the parameter updates, averaged across modules. It is a parameter diagnostic rather than an exact measure of behavioral similarity.', '',
        '![Bank correlation distributions](semantic/primary_bank_correlations.png)', '',
        '![Prespecified semantic sensitivities](semantic/semantic_sensitivity.png)', '',
        '## Training-order and exposure checks', '',
        '| Hash10 diagnostic | Mean bank Spearman | 95% bank bootstrap interval |',
        '| --- | ---: | --- |',
    ]
    for key,label in (
        ('route_rms_vs_training_position','Route RMS vs within-bank training position'),
        ('route_mean_abs_vs_training_position','Mean absolute route vs training position'),
        ('route_rms_vs_training_nonpadding_tokens','Route RMS vs document training tokens'),
        ('route_mean_abs_vs_training_nonpadding_tokens','Mean absolute route vs training tokens'),
    ):
        row=semantic['nuisance_checks']['hash10'][key];lo,hi=row['bank_bootstrap_ci95']
        lines.append(f"| {label} | {rho(row['mean_bank_spearman'])} | [{rho(lo)}, {rho(hi)}] |")
    lines += ['',
        'The strong negative association with training position is substantially larger than the observed LDA association. It shows that route magnitude is organised by a nonsemantic training variable in these checkpoints. Sequential optimisation or optimizer-state dynamics are possible explanations; this study does not randomise training order or identify that mechanism. The observation does not prove that every aspect of the learned routes is nonsemantic.', '',
        '![Training position and route magnitude](figures/training_order_routes.png)', '',
        '## Functional route interventions', '',
        'All arms share the exact trained factor tensors, cached retrievals, model, common-once merge, official parameter-only prompt and scorer, FP32/highest precision, and greedy generation limited to 20 tokens. No optimizer steps are added. Training originally used rank 2, alpha 32, dropout 0, one epoch, batch size 1, common/residual learning rate 0.0003, router learning rate 0.03, AdamW weight decay 0.01 and no clipping.', '',
        '- **Native** retains each document\'s learned routes.',
        '- **Common only** sets every q to zero, retaining each participating bank\'s trained common update and removing its mixed and residual-squared terms. It is not a separately trained shared-adapter baseline.',
        '- **Route exchange** assigns a donor\'s entire 84-coordinate route vector to each document, using a full within-bank bijection with no fixed points. All original route vectors and their cross-module dependence are preserved. Seeds 17, 29 and 43 are all reported.',
        '- **LDA-near / LDA-far exchange** use full derangements that minimise / maximise total within-bank Hellinger distance under the fixed article LDA8 model. These assignments use text only and are fixed before QA outcomes.',
        '- **Bank mean**, used for query3, gives all bank members their module-wise average q.', '',
        '### Hash10: seven prespecified arms', '',
        '| Arm | EM (%) | F1 (%) | F1 difference from native, pp [95% interval] | Changed raw predictions |',
        '| --- | ---: | ---: | --- | ---: |',
    ]
    for run_name,arms in (('hash10',HASH_ARMS),('query3',QUERY_ARMS)):
        if run_name=='query3':
            lines += ['', '### Query3: secondary mechanism checks', '',
                '| Arm | EM (%) | F1 (%) | F1 difference from native, pp [95% interval] | Changed raw predictions |',
                '| --- | ---: | ---: | --- | ---: |']
        run=causal['runs'][run_name]
        for arm in arms:
            row=run['arms'][arm];m=row['metrics']
            if arm=='native':delta='Reference'
            else:
                d=run['comparisons'][arm]['delta_right_minus_left']['f1'];lo,hi=d['paired_bootstrap_95_ci']
                delta=f"{d['percentage_points']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"
            lines.append(f"| {LABELS[arm]} | {pct(m['em'])} | {pct(m['f1'])} | {delta} | {row['raw_prediction_changes_from_native']} |")
        if run_name=='hash10':
            s=summary['shuffle_summary']
            lines += ['',f"The three route-exchange F1 scores average **{pct(s['f1_mean'])}%**, with a sample SD of **{100*s['f1_sample_sd']:.2f} percentage points** across donor permutations. They are not independent training runs. The native reference is **{pct(native_hash)}%**."]
    lines += ['',
        'QA intervals resample the 300 question pairs 10,000 times, seed 42. They condition on the frozen checkpoints and each donor plan; they do not measure training-seed variation or correct dependence between questions sharing banks. These multiple intervention intervals are descriptive.', '',
        'An interval covering zero does not establish equivalence or noninferiority. The low native hash10 F1 also limits sensitivity to further degradation. Common-only acts on factors already trained jointly with the residual/router; it does not reproduce the optimisation trajectory of a separately trained shared LoRA. Every arm retains the full original checkpoint files and parameter inventory.', '',
        '![Every prespecified QA arm](figures/qa_ablation.png)', '',
        'For query3, each question retrieves all three members of its own bank. Any permutation of document routes leaves both sum(q) and sum(q²) unchanged and therefore leaves the merged update unchanged. A route-ID shuffle is consequently a structural null in this layout, so no extra GPU shuffle arm is presented. The bank-mean intervention preserves sum(q) and removes within-bank route variance from sum(q²). It changes only the residual-squared contribution relative to native; common-only removes both non-common contributions. A query3 difference therefore tests residual computation, not whether route IDs are correctly assigned among those three fully retrieved documents.', '',
        '## Near/far distance diagnostics', '',
        'The following distances are realised changes from the native document routes. LDA-near/far exchange changes semantic distance and can also change route and weight-update displacement. Any performance gap between these arms is therefore not a clean causal effect of topic similarity alone.', '',
        '| Hash10 exchange | Mean LDA Hellinger distance | Mean route RMS displacement | Mean update Frobenius displacement | Exact-text duplicate donors |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for arm in ('shuffle_17','shuffle_29','shuffle_43','topic_near','topic_far'):
        d=causal['runs']['hash10']['arms'][arm]['realized_swap_distances_from_cpu_exports']
        lines.append(f"| {LABELS[arm]} | {d['mean_semantic_hellinger']:.4f} | {d['mean_route_rms']:.6f} | {d['mean_update_frobenius']:.6f} | {d['exact_duplicate_donors']} |")
    nearfar=causal['runs']['hash10']['comparisons']['topic_far_minus_topic_near']['delta_right_minus_left']['f1'];lo,hi=nearfar['paired_bootstrap_95_ci']
    lines += ['',f"LDA-far minus LDA-near F1 is **{nearfar['percentage_points']:+.2f} percentage points**, with a descriptive question-pair interval of **[{100*lo:+.2f}, {100*hi:+.2f}]**. This comparison includes the displacement differences above.", '',
        '![Near/far intervention distances](semantic/intervention_distances.png)', '',
        '## What the text teacher learned', '',
        'These top words describe the external article LDA8 reference; they do not label Poly experts. Some topic components reflect common domains, while others can reflect entity names or biographical vocabulary. This narrow corpus cannot establish broad domain-topic generalisation.', '',
        '| LDA topic | Highest-weight words |',
        '| ---: | --- |',
    ]
    model=read(OUT/'semantic/lda_topics_theta.json')['models']['article_lda_k8_seed42']
    for i,words in enumerate(model['top_words']):lines.append(f"| {i} | {', '.join(esc(w['word']) for w in words[:10])} |")
    lines += ['',
        '## Verification and numerical boundary', '',
        '- Both native 300-question prediction files exactly match the historical common-once references before non-native arms run. [Hash10 replay](hash10/native_replay.json), [query3 replay](query3/native_replay.json).',
        '- SHA256 inventories before and after evaluation are identical for all 390 checkpoint files plus six training metadata files. [Hash10 verification](hash10/verification.json), [query3 verification](query3/verification.json).',
        '- The [semantic independent audit](semantic_independent_audit.json) reconstructs count-matrix entries from text and vocabulary, TF-IDF similarities, theta/Gram pair values, all observed and bank-bootstrap statistics, and the primary LDA8 route/update and article TF-IDF route null distributions. Every near/far donor plan also matches an independent exact assignment optimum.',
        '- The [full independent audit](independent_audit.json) rescores all 3,000 new raw generations plus 600 historical reference generations using the pinned author scorer, checks every arm, donor bijection, prescribed shuffle seed, native replay, paired comparison, source hash and frozen-file inventory. No scoring discrepancies were found.',
        '- Semantic analysis uses exported CPU routes. Inference retains native CUDA-captured routes. Their logged maximum absolute coordinate differences are bounded by 5e-7. [Hash10 rounding record](hash10/route_export_rounding.json), [query3 rounding record](query3/route_export_rounding.json). Nonzero CUDA q digests are not reconstructed exactly from the rounded CPU export; the audit records this boundary, and exact native replay provides the inference compatibility check.',
        '- The native guard initially compared in-memory retrieval tuples with JSON lists, rejecting otherwise identical saved files before any non-native arms. Recorded execution amendments correct the serialization check and reuse those same 600 native generations. Training, prompts, decoding and learned weights are unchanged. Original and continuation source snapshots are retained with each run.',
        f'- **{test_count} focused tests passed**, covering whole-vector intervention maps, unchanged factors/snapshots, route moments, update geometry, semantic statistics and native replay serialization. [Validation log](validation_tests.log).',
        '- The [preregistered protocol](exports/preregistered_protocol.json), [semantic plan](semantic/analysis_plan.json), [hash10 arm plans](hash10/arm_plans.json), and [query3 arm plans](query3/arm_plans.json) make the tested choices reviewable. Every prespecified arm and sensitivity is retained.', '',
        '## Reproduce and inspect', '',
        'Use the prepared environment and cached model/checkpoints from [POPQA.md](../../POPQA.md). These example commands run from the repository root into a fresh `runs/poly_topic_study_fresh` directory. Adjust the official repository and local model paths to their installed locations.', '',
        '```bash',
        'python -m projects.poly_encoding.topic_probe_export --hash-run runs/popqa_reproduction/poly2cr_1ep_ieee --query-run runs/popqa_reproduction/poly2cr_query3_1ep_ieee --official-root work/prag_popqa/official --model models/Qwen2.5-1.5B-Instruct --output-dir runs/poly_topic_study_fresh/exports',
        '',
        'python -m projects.poly_encoding.topic_probe_analysis --routes runs/poly_topic_study_fresh/exports/routes.json --documents runs/poly_topic_study_fresh/exports/documents.json --output-dir runs/poly_topic_study_fresh/semantic --permutations 1999 --bootstraps 10000 --seed 42',
        '',
        'python -m projects.poly_encoding.topic_probe_run --study hash10 --run runs/popqa_reproduction/poly2cr_1ep_ieee --official-root work/prag_popqa/official --reference-predictions runs/popqa_reproduction/poly2cr_hash10_common_once/common_once/prag_predictions.json --routes-export runs/poly_topic_study_fresh/exports/routes.json --intervention-maps runs/poly_topic_study_fresh/semantic/intervention_maps.json --output-dir runs/poly_topic_study_fresh/hash10',
        '',
        'python -m projects.poly_encoding.topic_probe_run --study query3 --run runs/popqa_reproduction/poly2cr_query3_1ep_ieee --official-root work/prag_popqa/official --reference-predictions runs/popqa_reproduction/poly2cr_query3_common_once/common_once/prag_predictions.json --routes-export runs/poly_topic_study_fresh/exports/routes.json --output-dir runs/poly_topic_study_fresh/query3',
        '',
        'python -m projects.poly_encoding.topic_probe_plots --root runs/poly_topic_study_fresh',
        '```', '',
        'Use new output directories. The export references both completed checkpoint runs; inference verifies their frozen configuration and source hashes. Topic assignments must be produced before evaluating the semantic exchange arms. The inference command requires the appropriate historical common-once prediction file for its strict native guard.', '',
        '`--resume-native` was used only for the documented archived recovery after the serialization guard issue. A fresh run with the corrected runner uses the commands above without that flag. Recovery accepts a completed native arm only after validating its bytes, original source, protocol, weights, input hashes, donor plans and actual captured-route digest; it does not silently resume arbitrary partial intervention arms.', '',
        'The recorded package versions are:', '',
        '| Package | Version |',
        '| --- | --- |',
    ]
    versions=dict(read(OUT/'exports/routes.json')['versions'])
    versions.update(read(OUT/'semantic/analysis_plan.json')['versions'])
    versions.update(read(OUT/'hash10/protocol.json')['package_versions'])
    for package,version in sorted(versions.items()):lines.append(f'| {package} | {version} |')
    lines += ['',
        'The study concerns one trained checkpoint set on a fixed cached retrieval workload. It does not test newly arriving documents, a text-conditioned router, retraining under topic supervision, or generalisation across unrelated task domains. The local one-epoch P-RAG result still does not reproduce the paper reference; these routing probes do not change that status.', '',
        'The null primary result concerns the chosen text teacher and route geometry. It does not rule out semantic information in other projections or after different training. Randomising within-bank training order across matched runs would directly test the strongest observed nuisance; that follow-up is outside this frozen-checkpoint study.', '',
        '- [Machine-readable summary](summary.json) and [all 300 paired cases in both bank layouts](case_comparison.json).',
        '- [Complete semantic outputs](semantic/), including all prespecified sensitivities and resampling arrays.',
        '- [Hash10 raw arms](hash10/arms/) and [query3 raw arms](query3/arms/).',
        '- [Exported documents](exports/documents.json), [routes and update Gram geometry](exports/routes.json), and [source snapshots](source_snapshot/).',
        '- [Hash10 common-once baseline](../popqa_hash10_common_once/README.md) and [query3 common-once baseline](../popqa_common_once/README.md).', '',
    ]
    (OUT/'README.md').write_text('\n'.join(lines))
    snapshot=OUT/'source_snapshot';snapshot.mkdir(exist_ok=True)
    for name in ('topic_probe_export.py','topic_probe_analysis.py','topic_probe_run.py','topic_probe_plots.py','topic_probe_protocol.json','tests/test_topic_probe_run.py','tests/test_topic_probe_analysis.py','tests/test_topic_probe_export.py'):
        path=REPO/'projects/poly_encoding'/name
        if path.exists():shutil.copy2(path,snapshot/path.name)
    for name in ('audit_topic_study.py','report_topic_study.py'):
        shutil.copy2(Path(__file__).with_name(name),snapshot/name)
    print(summary['conclusion'])
    print(json.dumps(summary['shuffle_summary']))


if __name__=='__main__':main()
