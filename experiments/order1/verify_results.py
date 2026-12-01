"""Recalculate the published Order-I measurements from integer counts and per-image predictions."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parents[2] / 'results/order1'


def rows(name):
    with (RESULTS / name).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def record(name):
    return json.loads((RESULTS / name).read_text(encoding='utf-8'))


def verify_pytorch_reference(filename, domains):
    with (RESULTS / filename).open(encoding='utf-8') as stream:
        entries = [json.loads(line) for line in stream if line.strip()]
    matrix = [entry['acc_per_task'] for entry in entries if 'acc_per_task' in entry]
    assert len(matrix) == len(domains)
    assert all(len(row) == len(domains) and all(0 <= x <= 100 for x in row) for row in matrix)
    scores = {
        'avg': mean(mean(row) for row in matrix),
        'last': mean(matrix[-1]),
        'transfer': mean(mean(matrix[i][j] for i in range(j)) for j in range(1, len(domains))),
    }
    for key, value in scores.items():
        assert round(value, 1) == entries[-1][key]
    return scores


def verify():
    stages = rows('stages.csv')
    domains = [r['domain'] for r in stages]
    assert len(set(domains)) == len(domains) == 11
    cells = rows('cell_counts.csv')
    counts = {(r['trained_through'], r['tested_domain']): (int(r['correct']), int(r['total'])) for r in cells}
    assert len(counts) == len(cells) == 121
    matrix = []
    published = rows('accuracy.csv')
    for i, trained in enumerate(domains):
        assert published[i]['trained_through'] == trained
        scores = []
        for j, tested in enumerate(domains):
            correct, total = counts[trained, tested]
            assert 0 <= correct <= total == int(stages[j]['test_images'])
            pct = 100 * correct / total
            assert abs(float(published[i][tested]) - pct) < 0.000051
            scores.append(pct)
        assert counts[trained, trained][0] == int(stages[i]['correct_on_own_test'])
        matrix.append(scores)
    all_scores = mean(mean(row) for row in matrix)
    last = mean(matrix[-1])
    transfer = mean(mean(matrix[i][j] for i in range(j)) for j in range(1, 11))
    metrics = record('metrics.json')
    for k,v in [('average',all_scores),('last',last),('transfer',transfer)]:
        assert math.isclose(metrics[k],v,abs_tol=1e-10)

    photos = rows('aircraft_predictions.csv')
    assert len({r['image_id'] for r in photos}) == len(photos) == 3333
    timeline = rows('aircraft_by_stage.csv')
    assert len(timeline) == len(domains)
    hits = []
    for i, domain in enumerate(domains):
        ok = [r[domain] == r['true_class'] for r in photos]
        before = hits[-1] if hits else ok
        lost = sum(x and not y for x,y in zip(before,ok))
        gained = sum(not x and y for x,y in zip(before,ok))
        row = timeline[i]
        assert domain == row['trained_through'] and int(row['stage']) == i + 1
        assert len(ok) == int(row['total']) and sum(ok) == int(row['correct']) == counts[domain,'Aircraft'][0]
        assert abs(100*sum(ok)/len(ok)-float(row['accuracy_percent'])) < 0.000001
        assert (lost,gained,gained-lost) == tuple(int(row[k]) for k in ('correct_to_wrong_vs_previous','wrong_to_correct_vs_previous','net_vs_previous'))
        hits.append(ok)
    changes = record('aircraft_first_last.json')
    first, final = hits[0], hits[-1]
    for k,a,b in [('both_correct',True,True),('correct_to_wrong',True,False),('wrong_to_correct',False,True),('both_wrong',False,False)]:
        assert changes[k] == sum(x == a and y == b for x,y in zip(first,final))
    independent = record('independent_training.json')
    paired = rows('aircraft_framework_predictions.csv')
    assert len(paired) == len(photos)
    for image, pair in zip(photos, paired):
        assert (pair['image_id'], pair['true_class'], pair['jittor']) == (image['image_id'], image['true_class'], image['Aircraft'])
    assert sum(p['jittor'] != p['pytorch'] for p in paired) == independent['disagreement_count']
    assert sum(p['pytorch'] == p['true_class'] for p in paired) == independent['pytorch_correct']
    jt = record('jittor_weights_in_pytorch.json')['comparisons']['native_merged']
    pt = record('pytorch_weights_in_jittor.json')['comparison']
    assert len(photos) == jt['torch_with_native_weights_vs_jittor']['agreement'] == pt['torch_same_B']['agree']
    assert independent['top1_agreement'] + independent['disagreement_count'] == len(photos)
    assert independent['jittor_correct'] == jt['correct'] == sum(first)
    assert independent['pytorch_correct'] == pt['correct']
    reference_runs = [('KeepLoRA', 'pytorch_keeplora.jsonl'), ('KeepLoRA+', 'pytorch_keeplora_plus.jsonl')]
    for method, filename in reference_runs:
        reference = verify_pytorch_reference(filename, domains)
        print(f"Earlier PyTorch {method}: Average {reference['avg']:.2f}%, Last {reference['last']:.2f}%, Transfer {reference['transfer']:.2f}%.")
    print(f'{len(cells)} cells, {sum(n for _,n in counts.values()):,} predictions. Average {all_scores:.4f}%, Last {last:.4f}%, Transfer {transfer:.4f}%.')
    print(f"Aircraft {sum(first)} -> {sum(final)} / {len(photos)}; correct to wrong {changes['correct_to_wrong']}, wrong to correct {changes['wrong_to_correct']}.")
    print(f"Same-weight agreement 3333/3333 both directions; {independent['disagreement_count']} independent-training differences.")


if __name__ == '__main__':
    verify()

