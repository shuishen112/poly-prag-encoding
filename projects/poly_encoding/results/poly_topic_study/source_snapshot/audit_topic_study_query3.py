"""Independent audit utilities for the preregistered frozen Poly topic study.

The audit does not import project analysis, model code, NumPy, SciPy or sklearn.
Numerical tests are reconstructed from exported arrays and saved randomization
indices.  Model checkpoints remain on the experiment server.
"""

import argparse
import ast
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import re
import string
import struct
from types import SimpleNamespace
from typing import List, Union
import zipfile

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / 'outputs/poly-prag-encoding'
RESULTS = REPO / 'projects/poly_encoding/results'
OUT = RESULTS / 'poly_topic_study'
SCORER = ROOT / 'work/prag_popqa/official/src/utils.py'
SCORER_SHA256 = '93eb3ff0082ca42e5e61465ede326f41bf41b6957453ddcf7f759e96253421e9'
CANONICAL_FIELDS = ('test_id', 'question', 'answer', 'text', 'retrieval', 'eval_predict', 'em', 'f1', 'prec', 'recall')
HASH_ARMS = ('native', 'common_only', 'shuffle_17', 'shuffle_29', 'shuffle_43', 'topic_near', 'topic_far')
QUERY_ARMS = ('native', 'common_only', 'bank_mean')


def read(path):
    if str(path).endswith('.gz'):
        with gzip.open(path, 'rt') as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def finite(value):
    value = float(value)
    assert math.isfinite(value)
    return value


def close(a, b, *, atol=1e-10, rtol=1e-9):
    return math.isclose(float(a), float(b), abs_tol=atol, rel_tol=rtol)


def ranks(values):
    """Average one-based ranks, matching exact-equality tie handling."""
    indexed = sorted((finite(value), index) for index, value in enumerate(values))
    result = [0.] * len(indexed)
    first = 0
    while first < len(indexed):
        end = first + 1
        while end < len(indexed) and indexed[end][0] == indexed[first][0]:
            end += 1
        value = (first + end + 1) / 2
        for _, index in indexed[first:end]:
            result[index] = value
        first = end
    return result


def pearson(a, b):
    assert len(a) == len(b)
    if len(a) < 2:
        return 0.
    am, bm = sum(a)/len(a), sum(b)/len(b)
    ax, bx = [x-am for x in a], [x-bm for x in b]
    denom = math.sqrt(sum(x*x for x in ax)*sum(x*x for x in bx))
    return sum(x*y for x,y in zip(ax,bx))/denom if denom else 0.


def spearman(a, b):
    return pearson(ranks(a), ranks(b))


def normalized_ranks(values):
    values = ranks(values)
    center = sum(values)/len(values) if values else 0.
    values = [value-center for value in values]
    norm = math.sqrt(sum(value*value for value in values))
    return [value/norm for value in values] if norm else [0.]*len(values), not bool(norm)


def bank_spearman(first, second):
    if len(first) < 3:
        return 0., 'insufficient_pairs'
    a, ca = normalized_ranks(first)
    b, cb = normalized_ranks(second)
    if ca or cb:
        return 0., 'constant_both' if ca and cb else 'constant_text' if ca else 'constant_geometry'
    return max(-1.,min(1.,sum(x*y for x,y in zip(a,b)))), 'ok'


def sqrt_theta_similarity(a, b):
    ar, br = [math.sqrt(x) for x in a], [math.sqrt(x) for x in b]
    denominator = math.sqrt(sum(x*x for x in ar)*sum(x*x for x in br))
    return min(1.,max(0.,sum(x*y for x,y in zip(ar,br))/denominator))


def npy_numeric(blob):
    """Read the numeric subset of .npy needed for a scipy CSR count archive."""
    assert blob[:6] == b'\x93NUMPY'
    major = blob[6]
    if major == 1:
        length, start = struct.unpack('<H',blob[8:10])[0],10
    else:
        assert major in (2,3)
        length, start = struct.unpack('<I',blob[8:12])[0],12
    header = ast.literal_eval(blob[start:start+length].decode('latin1').strip())
    assert not header['fortran_order']
    dtype = header['descr']
    formats = {'i1':'b','u1':'B','i2':'h','u2':'H','i4':'i','u4':'I','i8':'q','u8':'Q','f4':'f','f8':'d','b1':'?'}
    endian = '>' if dtype[0] == '>' else '<'
    code = formats[dtype[1:]]
    payload = blob[start+length:]
    values = [item[0] for item in struct.iter_unpack(endian+code,payload)]
    assert len(values) == math.prod(header['shape'])
    return values,header['shape']


def count_archive(path, vocabulary, texts):
    with zipfile.ZipFile(path) as archive:
        data,_ = npy_numeric(archive.read('data.npy'))
        indices,_ = npy_numeric(archive.read('indices.npy'))
        pointers,_ = npy_numeric(archive.read('indptr.npy'))
        shape,_ = npy_numeric(archive.read('shape.npy'))
    assert shape == [len(texts),len(vocabulary)] and len(pointers) == len(texts)+1
    assert pointers[0] == 0 and pointers[-1] == len(data) == len(indices)
    term_index = {term:i for i,term in enumerate(vocabulary)}
    assert len(term_index) == len(vocabulary)
    rows = []
    for i,text in enumerate(texts):
        row = dict(zip(indices[pointers[i]:pointers[i+1]],data[pointers[i]:pointers[i+1]]))
        counts = Counter(re.findall(r'(?u)\b[^\W\d_]{3,}\b',text.lower()))
        expected = {term_index[word]:count for word,count in counts.items() if word in term_index}
        assert row == expected, ('count matrix text mismatch',path.name,i)
        rows.append(row)
    df = Counter(index for row in rows for index in row)
    assert all(3 <= df[i] <= .9*len(rows) for i in range(len(vocabulary)))
    idf = {i:math.log((1+len(rows))/(1+df[i]))+1 for i in range(len(vocabulary))}
    tfidf = []
    for row in rows:
        weighted = {index:count*idf[index] for index,count in row.items()}
        norm = math.sqrt(sum(value*value for value in weighted.values()))
        tfidf.append({index:value/norm for index,value in weighted.items()} if norm else {})
    return tfidf


def sparse_cosine(first, second):
    if len(first)>len(second):
        first,second = second,first
    return max(0.,min(1.,sum(value*second.get(index,0.) for index,value in first.items())))


def percentile(values, q):
    ordered = sorted(values)
    position = (len(ordered)-1)*q
    lo, hi = math.floor(position), math.ceil(position)
    return ordered[lo]+(ordered[hi]-ordered[lo])*(position-lo)


def jensen_shannon(a, b):
    """Natural-log Jensen-Shannon divergence (not its square root)."""
    assert len(a) == len(b)
    assert close(sum(a), 1.) and close(sum(b), 1.) and all(x >= 0 for x in a+b)
    total = 0.
    for p, q in zip(a, b):
        middle = (p+q)/2
        if p:
            total += .5*p*math.log(p/middle)
        if q:
            total += .5*q*math.log(q/middle)
    return max(0., total)


def squared_distance(a, b):
    assert len(a) == len(b)
    return sum((float(x)-float(y))**2 for x,y in zip(a,b))


def route_distance_matrices(bank):
    q = bank['q']
    assert len(q) == len(bank['document_ids']) and all(len(row) == 84 for row in q)
    xx, xy, yy = (bank['gram'][key] for key in ('xx', 'xy', 'yy'))
    assert len(xx) == len(xy) == len(yy) == 84
    count = len(q)
    raw = [[0.] * count for _ in range(count)]
    functional = [[0.] * count for _ in range(count)]
    for i in range(count):
        for j in range(i+1, count):
            raw[i][j] = raw[j][i] = squared_distance(q[i],q[j])
            total = 0.
            for h, (x, y) in enumerate(zip(q[i], q[j])):
                part = xx[h] + 2*(x+y)*xy[h] + (x+y)**2*yy[h]
                tolerance = 1e-7*max(1., abs(xx[h]), abs(2*(x+y)*xy[h]), abs((x+y)**2*yy[h]))
                assert part >= -tolerance, ('negative Gram quadratic form', bank['bank_id'], h, part)
                total += (x-y)**2*max(0., part)
            functional[i][j] = functional[j][i] = total
    return dict(raw_q_squared=raw, functional_squared_unscaled=functional)


def assignment_optimum(costs, maximize=False):
    """Exact O(n 2**n) full assignment with fixed points forbidden."""
    n = len(costs)
    assert 1 < n <= 12 and all(len(row) == n for row in costs)
    infinity = -math.inf if maximize else math.inf
    best = [infinity] * (1 << n)
    best[0] = 0.
    for mask in range(1 << n):
        if best[mask] == infinity:
            continue
        row = mask.bit_count()
        if row == n:
            continue
        for donor in range(n):
            if donor == row or mask & (1 << donor):
                continue
            candidate = best[mask] + costs[row][donor]
            nxt = mask | (1 << donor)
            if (candidate > best[nxt]) if maximize else (candidate < best[nxt]):
                best[nxt] = candidate
    return best[-1]


def valid_derangement(donors, n):
    return sorted(donors) == list(range(n)) and all(i != donor for i, donor in enumerate(donors))


def author_evaluator():
    assert sha(SCORER) == SCORER_SHA256
    tree = ast.parse(SCORER.read_text())
    selected = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in ('BaseDataset', 'evaluate')]
    assert [node.name for node in selected] == ['BaseDataset', 'evaluate']
    namespace = dict(re=re, string=string, Counter=Counter, List=List, Union=Union, np=SimpleNamespace(max=max))
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(SCORER), 'exec'), namespace)
    return namespace['evaluate']


def rescore(rows, evaluate):
    assert isinstance(rows, list) and len(rows) == 300
    errors = []
    for index, row in enumerate(rows):
        assert row['test_id'] == index and isinstance(row['text'], str)
        for field, expected in evaluate(row['text'],row['answer'],False).items():
            same = row[field] == expected if field == 'eval_predict' else close(row[field], expected, atol=1e-14, rtol=0)
            if not same:
                errors.append(dict(test_id=index, field=field, saved=row[field], rescored=expected))
    return dict(generations=300, fields=['eval_predict','em','f1','prec','recall'], discrepancies=errors)


def metrics(rows):
    return {key:sum(float(row[key]) for row in rows)/len(rows) for key in ('em','f1','prec','recall')}


def canonical_changes(left, right):
    assert len(left) == len(right) == 300
    for a,b in zip(left,right):
        assert all(a[key] == b[key] for key in ('test_id','question','answer','retrieval'))
    return [dict(test_id=index, fields=[key for key in CANONICAL_FIELDS if a[key] != b[key]]) for index,(a,b) in enumerate(zip(left,right)) if any(a[key] != b[key] for key in CANONICAL_FIELDS)]


def paired_comparison(left, right, *, replicates=10000, seed=42):
    assert len(left) == len(right) == 300
    for a,b in zip(left,right):
        assert all(a[key] == b[key] for key in ('test_id','question','answer'))
    differences = [(float(b['em'])-float(a['em']),float(b['f1'])-float(a['f1'])) for a,b in zip(left,right)]
    samples = [[],[]]
    rng = random.Random(seed)
    for _ in range(replicates):
        em = f1 = 0.
        for __ in range(300):
            a,b = differences[rng.randrange(300)]
            em += a
            f1 += b
        samples[0].append(em/300)
        samples[1].append(f1/300)
    delta = {}
    for index,key in enumerate(('em','f1')):
        mean = sum(row[index] for row in differences)/300
        delta[key] = dict(mean=mean,percentage_points=100*mean,paired_bootstrap_95_ci=[percentile(samples[index],.025),percentile(samples[index],.975)])
    counts = Counter('both_correct' if float(a['em']) and float(b['em']) else 'right_only_correct' if float(b['em']) else 'left_only_correct' if float(a['em']) else 'both_incorrect' for a,b in zip(left,right))
    for key in ('both_correct','right_only_correct','left_only_correct','both_incorrect'):
        counts.setdefault(key,0)
    n = counts['right_only_correct']+counts['left_only_correct']
    minority = min(counts['right_only_correct'],counts['left_only_correct'])
    counts['exact_mcnemar_two_sided_p'] = min(1.,2*sum(math.comb(n,k) for k in range(minority+1))/(1<<n)) if n else 1.
    return dict(n=300,left=metrics(left),right=metrics(right),delta_right_minus_left=delta,exact_match_disagreements=dict(counts))


def semantic_audit(root):
    directory = root/'semantic'
    exports = root/'exports'
    filenames = ('semantic_analysis.json','analysis_plan.json','lda_topics_theta.json','text_vectorizers.json','per_bank_statistics.json','pair_artifacts.json.gz','permutation_indices.json.gz','bootstrap_indices.json.gz','resampling_distributions.json.gz','intervention_maps.json','intervention_diagnostics.json')
    assert all((directory/name).exists() for name in filenames), 'Wait for the complete semantic output'
    analysis = read(directory/'semantic_analysis.json')
    plan = read(directory/'analysis_plan.json')
    routes = read(exports/'routes.json')
    exported_docs = read(exports/'documents.json')
    documents = sorted(exported_docs['documents'],key=lambda row:row['doc_id'])
    doc_index = {row['doc_id']:i for i,row in enumerate(documents)}
    assert routes['schema'] == 'poly_topic_routes_v1' and len(doc_index) == 900
    dataset = ROOT/'work/prag_popqa/official/data_aug/popqa/qwen2.5-1.5b-instruct/total.json'
    assert exported_docs['dataset_sha256'] == sha(dataset)
    cached = read(dataset)
    for doc in documents:
        i,pid = doc['question_index'],doc['pid']
        assert doc['doc_id'] == f'q{i:04d}_p{pid}'
        aug = cached[i]['augment'][pid]
        content = dict(passage=aug['passage'],rewrite=aug['qwen2.5-1.5b-instruct_rewrite'],qa=aug['qwen2.5-1.5b-instruct_qa'])
        content_hash = hashlib.sha256(json.dumps(content,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        assert doc['passage'] == cached[i]['passages'][pid]
        assert doc['passage_sha256'] == hashlib.sha256(doc['passage'].encode()).hexdigest()
        assert doc['content_sha256'] == content_hash
        assert 'question' not in doc and 'answer' not in doc
    assert sum(doc['training_nonpadding_tokens'] for doc in documents) == 913315
    assert plan['primary'] == dict(run='hash10',reference='article_lda_k8_seed42',geometry='route',mask='no_exact_duplicates',alternative='positive association')
    assert plan['permutations'] == 1999 and plan['bootstrap_replicates'] == 10000 and plan['seed'] == 42
    assert plan['inputs']['routes_sha256'] == sha(exports/'routes.json') and plan['inputs']['documents_sha256'] == sha(exports/'documents.json')
    for name,record in analysis['files'].items():
        assert sha(directory/name) == record['sha256'] and (directory/name).stat().st_size == record['bytes']
    assert read(directory/'route_inputs.json') == routes and read(directory/'document_inputs.json') == exported_docs
    topics = read(directory/'lda_topics_theta.json')
    assert topics['document_ids'] == [doc['doc_id'] for doc in documents]
    vectorizers = read(directory/'text_vectorizers.json')
    tfidf = {}
    for source,vec in vectorizers.items():
        assert vec['parameters'] == plan['vectorizer']
        texts = [doc['passage' if source == 'article' else 'training_text'] for doc in documents]
        tfidf[f'{source}_tfidf'] = count_archive(directory/f'{source}_count_matrix.npz',vec['vocabulary'],texts)
    for name,model in topics['models'].items():
        k = model['k']
        assert len(model['theta']) == 900 and all(len(row)==k and close(sum(row),1.,atol=1e-10) and all(finite(x)>0 for x in row) for row in model['theta'])
        assert model['learning_method'] == 'batch' and model['max_iter'] == 50
        source = 'training_text' if name.startswith('training_text_') else 'article'
        vocabulary = vectorizers[source]['vocabulary']
        assert len(model['components']) == k
        for weights,words in zip(model['components'],model['top_words']):
            assert len(weights)==len(vocabulary) and all(finite(x)>0 for x in weights)
            threshold = sorted(weights)[-15]
            for word in words:
                index = vocabulary.index(word['word'])
                assert close(word['weight'],weights[index]) and weights[index]>=threshold
    pairs = read(directory/'pair_artifacts.json.gz')
    bankstats = read(directory/'per_bank_statistics.json')
    permutations = read(directory/'permutation_indices.json.gz')
    bootstrap = read(directory/'bootstrap_indices.json.gz')
    distributions = read(directory/'resampling_distributions.json.gz')
    donor_maps = read(directory/'intervention_maps.json')
    donor_diagnostics = read(directory/'intervention_diagnostics.json')
    checked_banks = checked_pairs = 0
    all_summary = {}
    pair_errors = dict(geometry_max_abs_error=0.,lda_similarity_max_abs_error=0.,tfidf_similarity_max_abs_error=0.)
    assignments = []
    for run_name,run in routes['runs'].items():
        banks = sorted(run['banks'],key=lambda bank:bank['bank_id'])
        count = len(banks)
        assert count == (90 if run_name=='hash10' else 300)
        olddir = RESULTS/('popqa_1ep/poly2cr' if run_name=='hash10' else 'popqa_query3_1ep/poly2cr')
        manifest = read(olddir/'dataset_manifest.json')
        assert run['config_sha256'] == sha(olddir/'config.json')
        assert run['layer_names'] == sorted(set(run['layer_names'])) and len(run['layer_names'])==84
        assert [bank['document_ids'] for bank in banks] == manifest['group_memberships']
        assert sorted(doc for bank in banks for doc in bank['document_ids']) == sorted(doc_index)
        assert len(bootstrap[run_name])==10000 and all(len(row)==count and all(0<=i<count for i in row) for row in bootstrap[run_name])
        pair_by_id = {row['bank_id']:row for row in pairs[run_name]}
        stat_by_id = {row['bank_id']:row for row in bankstats[run_name]}
        observed_by_key = {key:[] for key in analysis['results'][run_name]}
        nuisance_by_key = {key:[] for key in analysis['nuisance_checks'][run_name]}
        replay_keys = ('article_lda_k8_seed42/route/no_exact_duplicates','article_lda_k8_seed42/update/no_exact_duplicates','article_tfidf/route/no_exact_duplicates')
        null_replay = {key:[0.]*1999 for key in replay_keys}
        for bank in banks:
            bid,ids = bank['bank_id'],bank['document_ids']
            record = pair_by_id[bid]
            stats = stat_by_id[bid]
            assert ids == record['document_ids'] == stats['document_ids']
            q = bank['q']
            assert all(all(math.isfinite(x) and -1.000001<=x<=1.000001 for x in row) for row in q)
            matrices = route_distance_matrices(bank)
            matrices = {'route':[[x/84 for x in row] for row in matrices['raw_q_squared']], 'update':[[256*x/84 for x in row] for row in matrices['functional_squared_unscaled']]}
            expected_pairs = [[i,j] for i in range(len(ids)) for j in range(i+1,len(ids))]
            assert record['pair_indices'] == expected_pairs
            selected = [doc_index[doc] for doc in ids]
            for geometry,matrix in matrices.items():
                for (i,j),stored in zip(expected_pairs,record['distance_squared'][geometry]):
                    error=abs(matrix[i][j]-stored)
                    pair_errors['geometry_max_abs_error']=max(pair_errors['geometry_max_abs_error'],error)
                    assert close(matrix[i][j],stored,atol=1e-11,rtol=1e-8)
            for reference,values in record['text_similarity'].items():
                for (i,j),stored in zip(expected_pairs,values):
                    a,b=selected[i],selected[j]
                    if reference in topics['models']:
                        theta=topics['models'][reference]['theta']
                        expected=sqrt_theta_similarity(theta[a],theta[b])
                        errorkey='lda_similarity_max_abs_error'
                    else:
                        expected=sparse_cosine(tfidf[reference][a],tfidf[reference][b])
                        errorkey='tfidf_similarity_max_abs_error'
                    pair_errors[errorkey]=max(pair_errors[errorkey],abs(expected-stored))
                    assert close(expected,stored,atol=1e-11,rtol=1e-9)
            no_dup=[documents[selected[i]]['passage_sha256'] != documents[selected[j]]['passage_sha256'] for i,j in expected_pairs]
            assert record['masks']['no_exact_duplicates']==no_dup
            assert record['masks']['all_pairs']==[True]*len(expected_pairs)
            assert record['masks']['no_exact_or_high_tfidf']==[valid and lexical<=.8 for valid,lexical in zip(no_dup,record['text_similarity']['article_tfidf'])]
            for key,saved in stats['statistics'].items():
                reference,geometry,mask_name=key.split('/')
                mask=record['masks'][mask_name]
                x=[v for v,use in zip(record['text_similarity'][reference],mask) if use]
                y=[-v for v,use in zip(record['distance_squared'][geometry],mask) if use]
                value,status=bank_spearman(x,y)
                assert close(value,saved['spearman'],atol=2e-13) and status==saved['status'] and sum(mask)==saved['pairs']
                observed_by_key[key].append(value)
            measures={'route_rms':[math.sqrt(sum(x*x for x in row)/84) for row in q], 'route_mean_abs':[sum(abs(x) for x in row)/84 for row in q]}
            predictors={'training_position':list(range(len(ids))),'training_nonpadding_tokens':[documents[i]['training_nonpadding_tokens'] for i in selected]}
            for measure,values in measures.items():
                for predictor,predictor_values in predictors.items():
                    key=f'{measure}_vs_{predictor}'
                    value,status=bank_spearman(values,predictor_values)
                    saved=stats['nuisances'][key]
                    assert close(value,saved['spearman'],atol=2e-13) and status==saved['status']
                    nuisance_by_key[key].append(value)
            null_indices=permutations[run_name][bid]
            assert len(null_indices)==1999 and all(sorted(row)==list(range(len(ids))) for row in null_indices)
            mask=record['masks']['no_exact_duplicates']
            selected_pairs=[pair for pair,use in zip(expected_pairs,mask) if use]
            text_rank={reference:normalized_ranks([v for v,use in zip(record['text_similarity'][reference],mask) if use])[0] for reference in ('article_lda_k8_seed42','article_tfidf')}
            saved_matrices={}
            for geometry in ('route','update'):
                matrix=[[0.]*len(ids) for _ in ids]
                for (i,j),value in zip(expected_pairs,record['distance_squared'][geometry]):matrix[i][j]=matrix[j][i]=value
                saved_matrices[geometry]=matrix
            if len(selected_pairs)>=3:
                for permutation_index,donors in enumerate(null_indices):
                    for geometry in ('route','update'):
                        nr=normalized_ranks([-saved_matrices[geometry][donors[i]][donors[j]] for i,j in selected_pairs])[0]
                        references=('article_lda_k8_seed42','article_tfidf') if geometry=='route' else ('article_lda_k8_seed42',)
                        for reference in references:
                            key=f'{reference}/{geometry}/no_exact_duplicates'
                            null_replay[key][permutation_index]+=sum(x*y for x,y in zip(text_rank[reference],nr))/count
            if run_name=='hash10':
                theta=topics['models']['article_lda_k8_seed42']['theta']
                similarity=[[sqrt_theta_similarity(theta[a],theta[b]) for b in selected] for a in selected]
                costs=[[math.sqrt(max(0.,1-value)) for value in row] for row in similarity]
                for arm in ('topic_near','topic_far'):
                    mapping=donor_maps['hash10'][arm][bid]
                    assert set(mapping)==set(ids) and set(mapping.values())==set(ids)
                    donors=[ids.index(mapping[doc]) for doc in ids]
                    assert valid_derangement(donors,len(ids))
                    actual=sum(costs[i][donor] for i,donor in enumerate(donors))
                    optimum=assignment_optimum(costs,maximize=arm=='topic_far')
                    assert close(actual,optimum,atol=2e-7,rtol=1e-8),('assignment optimum mismatch',bid,arm,actual,optimum)
                    diagnostic=next(row for row in donor_diagnostics['hash10'][arm] if row['bank_id']==bid)
                    assert close(actual/len(ids),diagnostic['mean_lda_hellinger_distance'],atol=2e-8)
                    for geometry,prefix in (('route','route'),('update','update')):
                        values=[matrices[geometry][i][donor] for i,donor in enumerate(donors)]
                        assert close(sum(values)/len(ids),diagnostic[f'mean_{prefix}_squared_distance'],atol=1e-10,rtol=1e-8)
                        suffix='rms' if geometry=='route' else 'frobenius'
                        assert close(sum(math.sqrt(v) for v in values)/len(ids),diagnostic[f'mean_{prefix}_{suffix}_distance'],atol=1e-10,rtol=1e-8)
                    duplicates=sum(documents[selected[i]]['passage_sha256']==documents[selected[j]]['passage_sha256'] for i,j in enumerate(donors))
                    assert duplicates==diagnostic['exact_duplicate_donors']
                    assignments.append(dict(bank_id=bid,arm=arm,cost=actual,independent_optimum=optimum,exact_duplicate_donors=duplicates))
            checked_banks+=1;checked_pairs+=len(expected_pairs)
        results={}
        for key,values in observed_by_key.items():
            saved=analysis['results'][run_name][key]
            dist=distributions[run_name][key]
            observed=sum(values)/count
            assert close(observed,saved['mean_bank_spearman'],atol=2e-13)
            boot=[sum(values[i] for i in selected)/count for selected in bootstrap[run_name]]
            assert len(dist['bootstrap_mean_bank_spearman'])==10000 and all(close(a,b,atol=2e-13) for a,b in zip(boot,dist['bootstrap_mean_bank_spearman']))
            interval=[percentile(boot,.025),percentile(boot,.975)]
            assert all(close(a,b,atol=2e-13) for a,b in zip(interval,saved['bank_bootstrap_ci95']))
            null=dist['permutation_mean_bank_spearman']
            assert len(null)==1999 and all(math.isfinite(x) for x in null)
            ppositive=(1+sum(x>=saved['mean_bank_spearman'] for x in null))/2000
            ptwo=(1+sum(abs(x)>=abs(saved['mean_bank_spearman']) for x in null))/2000
            assert ppositive==saved['one_sided_permutation_p_positive'] and ptwo==saved['two_sided_permutation_p_zero']
            replayed=key in null_replay
            error=max(abs(a-b) for a,b in zip(null_replay[key],null)) if replayed else None
            if replayed:assert error<3e-13
            results[key]=dict(mean_bank_spearman=observed,bank_bootstrap_ci95=interval,p_positive=ppositive,p_two_sided=ptwo,null_indices_independently_replayed=replayed,null_max_abs_error=error)
        for key,values in nuisance_by_key.items():
            saved=analysis['nuisance_checks'][run_name][key]
            assert close(sum(values)/count,saved['mean_bank_spearman'],atol=2e-13)
            boot=[sum(values[i] for i in selected)/count for selected in bootstrap[run_name]]
            assert all(close(a,b,atol=2e-13) for a,b in zip([percentile(boot,.025),percentile(boot,.975)],saved['bank_bootstrap_ci95']))
        all_summary[run_name]=results
        print(json.dumps(dict(event='independent_semantic_run_audited',run=run_name,banks=count)),flush=True)
    return dict(
        passed=True,source_sha256=sha(Path(__file__)),
        input_sha256={name:sha(directory/name) for name in filenames},
        exported_documents_match_original_cached_passages_and_generated_content=True,
        exported_training_token_total=913315,document_occurrences=900,
        original_passage_texts_unique=len({doc['passage_sha256'] for doc in documents}),
        checked_banks=checked_banks,checked_pairs_before_masks=checked_pairs,
        pair_reconstruction_errors=pair_errors,results=all_summary,
        donor_assignment_optima_independently_verified=assignments,
        boundaries=['Does not refit LDA; validates theta probability rows, top-word weights and numerical similarities.', 'Independently reconstructs exported count matrices from text and vocabulary, and TF-IDF similarities from counts.', 'Replays exact null permutations for article LDA8 route/update and article TF-IDF route, no-exact-duplicate mask, in both runs; secondary null summary arithmetic is checked without replaying every secondary null.', 'All observed bank correlations, nuisance correlations and all saved bank-bootstrap distributions are independently recomputed.', 'The exported CPU routes are used for semantic analysis; any native CUDA capture rounding is audited separately for causal interventions.'],
    )


def transformed_q_digest(run, mode, donors, runtime_layer_names=None):
    nested={}
    layer_names=runtime_layer_names or run['layer_names']
    for bank in run['banks']:
        bid,ids=bank['bank_id'],bank['document_ids']
        nested[bid]={}
        for h,name in enumerate(layer_names):
            if mode=='common_only':
                values=dict.fromkeys(ids,0.0)
            elif mode=='bank_mean':
                mean=sum(row[h] for row in bank['q'])/len(ids)
                values=dict.fromkeys(ids,mean)
            elif mode=='permute':
                values={doc:bank['q'][ids.index(donors[bid][doc])][h] for doc in ids}
            else:
                assert mode=='native'
                values={doc:bank['q'][i][h] for i,doc in enumerate(ids)}
            nested[bid][name]=values
    return hashlib.sha256(json.dumps(nested,sort_keys=True).encode()).hexdigest()


def intervention_distance(first,second,gram):
    route=squared_distance(first,second)/84
    total=0.
    for h,(a,b) in enumerate(zip(first,second)):
        d=a-b;d2=a*a-b*b
        total+=d*d*gram['xx'][h]+2*d*d2*gram['xy'][h]+d2*d2*gram['yy'][h]
    return route,max(0.,256*total/84)


def causal_audit(root,run_names=('hash10','query3')):
    exported=read(root/'exports/routes.json')
    documents=read(root/'exports/documents.json')['documents']
    docs={doc['doc_id']:doc for doc in documents}
    topics=read(root/'semantic/lda_topics_theta.json')
    theta=dict(zip(topics['document_ids'],topics['models']['article_lda_k8_seed42']['theta']))
    semantic_maps=read(root/'semantic/intervention_maps.json')
    protocol_source=REPO/'projects/poly_encoding/topic_probe_protocol.json'
    preregistered=read(root/'exports/preregistered_protocol.json')
    assert preregistered==read(protocol_source)
    evaluator=author_evaluator()
    report=dict(passed=True,scope='Independent audit of the completed preregistered frozen-route parameter-only intervention runs listed here.',runs={},new_generations_rescored=0,reference_generations_rescored=0,input_sha256={},auditor_source_sha256=sha(Path(__file__)))
    for run_name,arms in (('hash10',HASH_ARMS),('query3',QUERY_ARMS)):
        if run_name not in run_names:continue
        directory=root/run_name
        required=('protocol.json','arm_plans.json','verification.json','checkpoint_inventory_before.json','checkpoint_inventory_after.json','route_export_rounding.json','native_replay.json','summary_metrics.json')
        assert all((directory/name).exists() for name in required),'Wait for completed causal outputs'
        records={name:read(directory/name) for name in required}
        verification=records['verification.json']
        assert verification['passed'] and verification['training_steps_added']==0 and verification['original_route_snapshots_unchanged'] and verification['native_replay_exact']
        assert verification['arms_completed']==list(arms) and verification['questions_per_arm']==300
        before,after=records['checkpoint_inventory_before.json'],records['checkpoint_inventory_after.json']
        assert before==after and len(before)==(93 if run_name=='hash10' else 303)
        olddir=RESULTS/('popqa_1ep/poly2cr' if run_name=='hash10' else 'popqa_query3_1ep/poly2cr')
        oldconfig=read(olddir/'config.json')
        manifest=read(olddir/'dataset_manifest.json')
        run=exported['runs'][run_name]
        runtime_layer_names=sorted(read(olddir/'banks/bank_000/initialization.json')['per_layer'])
        assert len(runtime_layer_names)==84
        assert all(export_name.endswith(runtime_name) for export_name,runtime_name in zip(run['layer_names'],runtime_layer_names))
        for name in ('config.json','dataset_manifest.json','training.jsonl'):
            assert sha(olddir/name)==before[name]['sha256']
        for bank in run['banks']:
            assert bank['checkpoint_sha256']==before[f"banks/{bank['bank_id']}/adapter.pt"]['sha256']
        protocol=records['protocol.json']
        assert protocol['study']==run_name and protocol['training_steps_added']==0
        assert protocol['frozen_training_config']==oldconfig and protocol['preregistered_protocol']==preregistered
        assert protocol['preregistered_protocol_sha256']==sha(protocol_source)
        assert protocol['routes_export_sha256']==sha(root/'exports/routes.json')
        for package,version in protocol['package_versions'].items():
            assert oldconfig['versions'][package]==version,('package changed',package,version)
        for name,expected in protocol['new_source_sha256'].items():
            assert sha(REPO/'projects/poly_encoding'/name)==expected
        if run_name=='hash10':
            assert protocol['intervention_maps_sha256']==sha(root/'semantic/intervention_maps.json')
        rounding=records['route_export_rounding.json']
        assert rounding['absolute_tolerance']==5e-7 and rounding['maximum_absolute_difference']<=5e-7
        assert len(rounding['banks'])==len(run['banks'])
        assert all(0<=bank['cpu_export_vs_cuda_capture_max_abs']<=5e-7 for bank in rounding['banks'])
        assert max(bank['cpu_export_vs_cuda_capture_max_abs'] for bank in rounding['banks'])==rounding['maximum_absolute_difference']
        plans=records['arm_plans.json']
        assert list(plans)==list(arms)
        reference=RESULTS/('popqa_hash10_common_once/common_once/prag_predictions.json' if run_name=='hash10' else 'popqa_common_once/common_once/prag_predictions.json')
        assert protocol['reference_predictions_sha256']==sha(reference)
        reference_rows=read(reference)
        reference_rescore=rescore(reference_rows,evaluator)
        assert not reference_rescore['discrepancies']
        report['reference_generations_rescored']+=300
        rows_by_arm={}
        entries={}
        doc_bank={doc:f'bank_{i:03d}' for i,members in enumerate(manifest['group_memberships']) for doc in members}
        for arm in arms:
            path=directory/'arms'/arm/'predictions.json'
            metricpath=directory/'arms'/arm/'metrics.json'
            rows,saved=read(path),read(metricpath)
            checked=rescore(rows,evaluator)
            assert not checked['discrepancies']
            report['new_generations_rescored']+=300
            assert saved==records['summary_metrics.json'][arm]
            independent_metrics=metrics(rows)
            assert saved['arm']==arm and saved['n']==300 and all(close(saved[key],value,atol=1e-14,rtol=0) for key,value in independent_metrics.items())
            assert re.fullmatch('[0-9a-f]{64}',saved['q_digest'])
            for i,row in enumerate(rows):
                assert all(row[key]==reference_rows[i][key] for key in ('test_id','question','answer','retrieval'))
                assert row['retrieval']==[[doc_bank[f'q{i:04d}_p{pid}'],f'q{i:04d}_p{pid}'] for pid in range(3)]
            plan=plans[arm]
            expected_mode='permute' if arm.startswith('shuffle_') or arm in ('topic_near','topic_far') else arm
            assert plan['mode']==expected_mode
            donor_maps=plan['donor_maps']
            if expected_mode=='permute':
                assert set(donor_maps)=={bank['bank_id'] for bank in run['banks']}
                for bank_index,bank in enumerate(run['banks']):
                    ids,bid=bank['document_ids'],bank['bank_id']
                    mapping=donor_maps[bid]
                    assert set(mapping)==set(ids) and set(mapping.values())==set(ids) and all(doc!=donor for doc,donor in mapping.items())
                    if arm.startswith('shuffle_'):
                        rng=random.Random(int(arm.split('_')[1])*10000+bank_index)
                        while True:
                            donors=rng.sample(ids,len(ids))
                            if all(doc!=donor for doc,donor in zip(ids,donors)):break
                        assert mapping==dict(zip(ids,donors))
                    else:
                        assert mapping==semantic_maps['hash10'][arm][bid]
            else:
                assert donor_maps=={}
            cpu_digest=transformed_q_digest(run,expected_mode,donor_maps,runtime_layer_names)
            if expected_mode=='common_only':
                assert cpu_digest==saved['q_digest'],'All-zero routes must have an exact digest independent of CPU/CUDA rounding'
            changes=canonical_changes(reference_rows,rows)
            if arm=='native':
                assert not changes
            diag=dict(semantic_hellinger=[],route_squared=[],route_rms=[],update_squared=[],update_frobenius=[],exact_duplicate_donors=0)
            for bank in run['banks']:
                bid,ids=bank['bank_id'],bank['document_ids']
                means=[sum(row[h] for row in bank['q'])/len(ids) for h in range(84)]
                for i,doc in enumerate(ids):
                    native_q=bank['q'][i]
                    if expected_mode=='permute':
                        donor=donor_maps[bid][doc]
                        target_q=bank['q'][ids.index(donor)]
                        diag['semantic_hellinger'].append(math.sqrt(max(0.,1-sqrt_theta_similarity(theta[doc],theta[donor]))))
                        diag['exact_duplicate_donors']+=docs[doc]['passage_sha256']==docs[donor]['passage_sha256']
                    elif expected_mode=='bank_mean':target_q=means
                    elif expected_mode=='common_only':target_q=[0.]*84
                    else:target_q=native_q
                    route,update=intervention_distance(native_q,target_q,bank['gram'])
                    diag['route_squared'].append(route);diag['route_rms'].append(math.sqrt(route))
                    diag['update_squared'].append(update);diag['update_frobenius'].append(math.sqrt(update))
            aggregate_diag={f'mean_{key}':sum(values)/len(values) if values else None for key,values in diag.items() if isinstance(values,list)}
            aggregate_diag['exact_duplicate_donors']=int(diag['exact_duplicate_donors'])
            entries[arm]=dict(metrics=independent_metrics,rescore=checked,prediction_sha256=sha(path),metrics_sha256=sha(metricpath),raw_prediction_changes_from_native=len(changes),changed_test_ids=[row['test_id'] for row in changes],cpu_export_transformed_q_digest=cpu_digest,runner_cuda_q_digest=saved['q_digest'],digest_matches_cpu_export_exactly=cpu_digest==saved['q_digest'],donor_plan_validated=True,realized_swap_distances_from_cpu_exports=aggregate_diag)
            rows_by_arm[arm]=rows
        replay=records['native_replay.json']
        assert replay['passed'] and replay['questions']==300 and replay['differing_test_ids']==[]
        assert replay['prediction_sha256']==sha(directory/'arms/native/predictions.json') and replay['reference_sha256']==sha(reference)
        assert replay['prediction_sha256']==replay['reference_sha256'],'Native serialized bytes must match historical references'
        execution_amendment=None
        if verification.get('native_reused_from_this_study'):
            initial_path=directory/'protocol_initial.json'
            amendment_path=directory/'execution_amendment.json'
            archived_source=directory/'source_provenance/topic_probe_run_native.py'
            initial,amendment=read(initial_path),read(amendment_path)
            assert amendment['training_steps_added']==0 and amendment['native_questions_reused_from_this_study']==300
            assert amendment['native_source_sha256']==initial['new_source_sha256']['topic_probe_run.py']==sha(archived_source)
            assert amendment['continuation_source_sha256']==protocol['new_source_sha256']['topic_probe_run.py']
            assert amendment['reused_native_predictions_sha256']==replay['prediction_sha256']
            assert {k:v for k,v in initial.items() if k!='new_source_sha256'}=={k:v for k,v in protocol.items() if k!='new_source_sha256'}
            assert {k:v for k,v in initial['new_source_sha256'].items() if k!='topic_probe_run.py'}=={k:v for k,v in protocol['new_source_sha256'].items() if k!='topic_probe_run.py'}
            old_ast=ast.parse(archived_source.read_text())
            new_ast=ast.parse((REPO/'projects/poly_encoding/topic_probe_run.py').read_text())
            old_functions={node.name:node for node in old_ast.body if isinstance(node,ast.FunctionDef)}
            new_functions={node.name:node for node in new_ast.body if isinstance(node,ast.FunctionDef)}
            for function in ('random_donor_map','transform_bank','q_digest','inventory'):
                assert ast.dump(old_functions[function])==ast.dump(new_functions[function]),('inference helper changed',function)
            selected_calls={'predict','get_model','restore_adapter_checkpoint','capture_common_residual_bank','retrieved_common_residual','common_once_merge','pin_float32_precision','load_popqa'}
            def inference_calls(tree):
                found=[]
                for node in ast.walk(tree):
                    if isinstance(node,ast.Call):
                        name=node.func.attr if isinstance(node.func,ast.Attribute) else node.func.id if isinstance(node.func,ast.Name) else None
                        if name in selected_calls:found.append(ast.dump(node))
                return sorted(found)
            assert inference_calls(old_ast)==inference_calls(new_ast)
            execution_amendment=dict(verified=True,native_reused_questions=300,native_prediction_bytes_unchanged=True,only_runner_source_changed=True,initial_protocol_sha256=sha(initial_path),amendment_sha256=sha(amendment_path),archived_initial_runner_sha256=sha(archived_source),initial_and_continuation_inference_settings_identical=True,route_transform_helpers_ast_unchanged=True,model_loading_and_generation_calls_ast_unchanged=True)
        comparisons={arm:paired_comparison(rows_by_arm['native'],rows_by_arm[arm]) for arm in arms if arm!='native'}
        if run_name=='hash10':
            comparisons['topic_far_minus_topic_near']=paired_comparison(rows_by_arm['topic_near'],rows_by_arm['topic_far'])
        structural=None
        if run_name=='query3':
            max_sum_error=max_mean_square_identity_error=0.
            min_square_reduction=math.inf
            for bank in run['banks']:
                assert len(bank['document_ids'])==3
                for h in range(84):
                    values=[row[h] for row in bank['q']]
                    mean=sum(values)/3
                    max_sum_error=max(max_sum_error,abs(3*mean-sum(values)))
                    reduction=sum(x*x for x in values)-3*mean*mean
                    centered=sum((x-mean)**2 for x in values)
                    max_mean_square_identity_error=max(max_mean_square_identity_error,abs(reduction-centered))
                    min_square_reduction=min(min_square_reduction,reduction)
            assert max_sum_error<1e-14 and max_mean_square_identity_error<1e-14 and min_square_reduction>=-1e-14
            structural=dict(query3_route_permutation_is_structural_null=True,reason='Each query retrieves all three members of its bank; a donor bijection preserves sum(q) and sum(q^2) in every module.',bank_mean_preserves_first_moment=True,bank_mean_removes_only_within_bank_q_variance_from_second_moment=True,max_first_moment_error=max_sum_error,max_second_moment_variance_identity_error=max_mean_square_identity_error,min_second_moment_reduction=min_square_reduction)
        report['runs'][run_name]=dict(verification_passed=True,checkpoint_files=len(before)-3,metadata_files=3,original_files_hash_unchanged=True,metadata_hashes_match_historical_local_run=True,native_exact_reference_replay=True,reference_predictions_sha256=sha(reference),reference_rescore=reference_rescore,maximum_cpu_export_vs_native_cuda_q_difference=rounding['maximum_absolute_difference'],arms=entries,comparisons=comparisons,query3_structural_checks=structural,execution_amendment=execution_amendment)
        report['input_sha256'][run_name]={name:sha(directory/name) for name in required}
        print(json.dumps(dict(event='independent_causal_run_audited',run=run_name,arms=len(arms))),flush=True)
    assert report['new_generations_rescored']==sum(300*(7 if name=='hash10' else 3) for name in run_names)
    assert report['reference_generations_rescored']==300*len(run_names)
    report['total_raw_generations_rescored']=report['new_generations_rescored']+report['reference_generations_rescored']
    report['bootstrap']=dict(replicates=10000,seed=42,unit='question pair',interval='95% percentile with linear interpolation',boundary='Conditional on one fixed checkpoint set and donor plan; does not measure training-seed variability or correct shared-bank dependence. All arm intervals are descriptive and not multiplicity-adjusted.')
    report['numeric_boundary']='Semantic and diagnostic distances use CPU-exported q values. Inference uses native captured CUDA q values with logged maximum absolute difference <=5e-7. Exact nonzero q digests are not independently reconstructed from the rounded CPU export; native predictions replay exactly, all-zero q digests match exactly, plans and frozen-file hashes are independently validated, and runtime code/tests check complete-vector copying and untouched original snapshots.'
    return report


def verified_component(root,run_name):
    path=root/f'{run_name}_independent_audit.json'
    component=read(path)
    assert component['passed'] and set(component['runs'])=={run_name}
    assert sha(root/f'source_snapshot/audit_topic_study_{run_name}.py')==component['auditor_source_sha256']
    for name,expected in component['input_sha256'][run_name].items():assert sha(root/run_name/name)==expected
    run=component['runs'][run_name]
    for arm,entry in run['arms'].items():
        assert sha(root/run_name/'arms'/arm/'predictions.json')==entry['prediction_sha256']
        assert sha(root/run_name/'arms'/arm/'metrics.json')==entry['metrics_sha256']
    amendment=run['execution_amendment']
    if amendment:
        assert sha(root/run_name/'protocol_initial.json')==amendment['initial_protocol_sha256']
        assert sha(root/run_name/'execution_amendment.json')==amendment['amendment_sha256']
        assert sha(root/run_name/'source_provenance/topic_probe_run_native.py')==amendment['archived_initial_runner_sha256']
    return component


def plot_audit(root,causal):
    directory=root/'figures'
    manifest=read(directory/'plots_manifest.json')
    assert manifest['qa_status']=='both_runs_verified_all_arms_plotted'
    assert manifest['source_sha256']==sha(REPO/'projects/poly_encoding/topic_probe_plots.py')
    for name,expected in manifest['input_sha256'].items():assert sha(root/name)==expected
    for name,expected in manifest['outputs'].items():assert sha(directory/name)==expected
    qa=read(directory/'qa_ablation_data.json')
    for run_name,arms in (('hash10',HASH_ARMS),('query3',QUERY_ARMS)):
        assert [row['arm'] for row in qa['panels'][run_name]]==list(arms)
        for row in qa['panels'][run_name]:
            for key in ('em','f1'):
                assert close(row[f'{key}_percent'],100*causal['runs'][run_name]['arms'][row['arm']]['metrics'][key],atol=1e-12)
    curves=read(directory/'training_order_routes_data.json')
    banks=sorted(read(root/'exports/routes.json')['runs']['hash10']['banks'],key=lambda bank:bank['bank_id'])
    assert curves['bank_ids']==[bank['bank_id'] for bank in banks]
    assert curves['document_ids_training_order']==[bank['document_ids'] for bank in banks]
    raw=[[math.sqrt(sum(x*x for x in row)/84) for row in bank['q']] for bank in banks]
    assert all(close(a,b,atol=1e-14) for arow,brow in zip(raw,curves['route_rms_by_bank']) for a,b in zip(arow,brow))
    normalized=[]
    constants=0
    for row in raw:
        mean=sum(row)/10
        sd=math.sqrt(sum((x-mean)**2 for x in row)/10)
        normalized.append([(x-mean)/sd for x in row] if sd else [0.]*10)
        constants+=not bool(sd)
    assert curves['constant_banks']==constants
    bootstrap=read(root/'semantic/bootstrap_indices.json.gz')['hash10']
    for name,values in (('raw',raw),('within_bank_normalized',normalized)):
        saved=curves['series'][name]
        for position in range(10):
            column=[row[position] for row in values]
            mean=sum(column)/90
            boot=[sum(column[i] for i in indices)/90 for indices in bootstrap]
            assert close(saved['mean'][position],mean,atol=1e-12)
            assert close(saved['ci95_low'][position],percentile(boot,.025),atol=1e-12)
            assert close(saved['ci95_high'][position],percentile(boot,.975),atol=1e-12)
    return dict(passed=True,all_10_qa_arm_values_match_independent_scores=True,training_order_raw_and_standardized_curves_and_bootstrap_bands_independently_recomputed=True,plots_manifest_sha256=sha(directory/'plots_manifest.json'),boundary='Numerical plot data and input/output hashes audited; visual inspection is separate.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-root',type=Path,default=OUT)
    parser.add_argument('--semantic-only',action='store_true')
    parser.add_argument('--causal-run',choices=('hash10','query3'))
    args=parser.parse_args()
    if args.semantic_only:
        result=semantic_audit(args.result_root)
        output=args.result_root/'semantic_independent_audit.json'
        output.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
        snapshot=args.result_root/'source_snapshot'
        snapshot.mkdir(exist_ok=True)
        (snapshot/'audit_topic_study_h1.py').write_bytes(Path(__file__).read_bytes())
        print(json.dumps(dict(passed=result['passed'],primary=result['results']['hash10']['article_lda_k8_seed42/route/no_exact_duplicates'])),flush=True)
    elif args.causal_run:
        result=causal_audit(args.result_root,(args.causal_run,))
        output=args.result_root/f'{args.causal_run}_independent_audit.json'
        output.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
        snapshot=args.result_root/'source_snapshot';snapshot.mkdir(exist_ok=True)
        (snapshot/f'audit_topic_study_{args.causal_run}.py').write_bytes(Path(__file__).read_bytes())
        print(json.dumps(dict(passed=result['passed'],new_generations_rescored=result['new_generations_rescored'])),flush=True)
    else:
        semantic_path=args.result_root/'semantic_independent_audit.json'
        semantic=read(semantic_path)
        assert semantic['passed'] and sha(args.result_root/'source_snapshot/audit_topic_study_h1.py')==semantic['source_sha256']
        assert all(sha(args.result_root/'semantic'/name)==expected for name,expected in semantic['input_sha256'].items())
        plan=read(args.result_root/'semantic/analysis_plan.json')
        assert sha(args.result_root/'exports/routes.json')==plan['inputs']['routes_sha256']
        assert sha(args.result_root/'exports/documents.json')==plan['inputs']['documents_sha256']
        assert sha(REPO/'projects/poly_encoding/topic_probe_analysis.py')==plan['inputs']['analysis_source_sha256']
        exported=read(args.result_root/'exports/routes.json')
        assert exported['source']['module_sha256']==sha(REPO/'projects/poly_encoding/topic_probe_export.py')
        assert exported['source']['protocol_sha256']==sha(REPO/'projects/poly_encoding/topic_probe_protocol.json')
        components=[]
        for run_name in ('hash10','query3'):
            if (args.result_root/f'{run_name}_independent_audit.json').exists():
                components.append(verified_component(args.result_root,run_name))
            else:components.append(causal_audit(args.result_root,(run_name,)))
        causal=dict(components[0])
        causal['runs']={k:v for component in components for k,v in component['runs'].items()}
        causal['input_sha256']={k:v for component in components for k,v in component['input_sha256'].items()}
        for key in ('new_generations_rescored','reference_generations_rescored','total_raw_generations_rescored'):
            causal[key]=sum(component[key] for component in components)
        causal['component_audit_source_sha256']=[component['auditor_source_sha256'] for component in components]
        assert causal['new_generations_rescored']==3000 and causal['total_raw_generations_rescored']==3600
        plots=plot_audit(args.result_root,causal)
        result=dict(passed=semantic['passed'] and causal['passed'] and plots['passed'],semantic_audit_sha256=sha(semantic_path),causal=causal,figures=plots,auditor_source_sha256=sha(Path(__file__)))
        output=args.result_root/'independent_audit.json'
        output.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
        (args.result_root/'source_snapshot/audit_topic_study.py').write_bytes(Path(__file__).read_bytes())
        print(json.dumps(dict(passed=result['passed'],new_generations_rescored=causal['new_generations_rescored'],total_generations_rescored=causal['total_raw_generations_rescored'])),flush=True)


if __name__ == '__main__':
    main()
