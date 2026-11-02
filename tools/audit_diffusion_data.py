"""Read-only dataset audit; all outputs go to an explicitly selected local directory.

CSV field names/units are NOT inferred as established facts. Four channel blocks
are only a candidate interpretation until the acquisition writer is checked.
"""
import argparse
import collections
import csv
import json
import math
from pathlib import Path
import statistics


def quantiles(values):
    s = sorted(values)
    if not s:
        return None
    return {str(p): s[round((len(s) - 1) * p / 100)] for p in (0, 5, 50, 95, 99, 100)}


def audit_csv(path):
    counts, timestamps, widths = [], [], collections.Counter()
    malformed, nonfinite, trailing = 0, 0, 0
    ranges = [[math.inf, -math.inf] for _ in range(4)]
    with path.open(newline='', encoding='utf-8-sig') as f:
        for row in csv.reader(f):
            if not row:
                malformed += 1
                continue
            if row[-1] == '':
                trailing += 1
                row.pop()
            widths[len(row)] += 1
            try:
                values = [float(v) for v in row]
            except ValueError:
                malformed += 1
                continue
            if not all(math.isfinite(v) for v in values):
                nonfinite += 1
                continue
            timestamps.append(values[0])
            if (len(values) - 1) % 4:
                malformed += 1
                continue
            n = (len(values) - 1) // 4
            counts.append(n)
            if n:
                for c in range(4):
                    block = values[1 + c*n:1 + (c+1)*n]
                    ranges[c][0] = min(ranges[c][0], min(block))
                    ranges[c][1] = max(ranges[c][1], max(block))
    dt = [b-a for a, b in zip(timestamps, timestamps[1:])]
    return dict(rows=sum(widths.values()), valid_four_block_rows=len(counts),
                malformed_rows=malformed, nonfinite_rows=nonfinite,
                trailing_comma_rows=trailing, empty_candidate_frames=counts.count(0),
                candidate_points_quantiles=quantiles(counts),
                candidate_channel_ranges=[v if math.isfinite(v[0]) else None for v in ranges],
                timestamp_first=timestamps[0] if timestamps else None,
                timestamp_last=timestamps[-1] if timestamps else None,
                timestamp_nonincreasing=sum(d <= 0 for d in dt),
                timestamp_dt_quantiles=quantiles(dt),
                timestamp_gaps_gt_0_1s=sum(d > .1 for d in dt),
                median_rate_hz=1/statistics.median(dt) if dt and statistics.median(dt)>0 else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--sample', action='append', default=[])
    args = p.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    if output == root or root in output.parents:
        p.error('Output must be outside the read-only dataset root')
    sequences = sorted(x for x in root.iterdir() if (x/'smpl/smpl.json').is_file())
    unknown = set(args.sample) - {x.name for x in sequences}
    if unknown:
        p.error(f'Unknown samples: {sorted(unknown)}')
    inventory, samples = [], {}
    for seq in sequences:
        d = json.loads((seq/'smpl/smpl.json').read_text(encoding='utf-8-sig'))
        frames = d['frames']
        indices = [f['frame_index'] for f in frames]
        ids = [x for f in frames for x in f['persons']]
        row = dict(sequence=seq.name, frames=len(frames), declared_frames=d.get('num_frames'),
                   index_first=min(indices) if indices else None,
                   index_last=max(indices) if indices else None,
                   index_duplicates=len(indices)-len(set(indices)),
                   index_nonincreasing=sum(b<=a for a,b in zip(indices,indices[1:])),
                   index_missing=(max(indices)-min(indices)+1-len(set(indices))) if indices else 0,
                   persons_histogram=dict(collections.Counter(len(f['persons']) for f in frames)),
                   person_ids=sorted(set(x['id'] for x in ids)),
                   duplicate_person_id_frames=sum(len({x['id'] for x in f['persons']})!=len(f['persons']) for f in frames),
                   radar1=(seq/'pointcloud/pcdata_aligned.csv').is_file(),
                   radar2=(seq/'pointcloud/pcdata2_aligned.csv').is_file(),
                   calibration=(seq/'calibration/extri.yml').is_file())
        inventory.append(row)
        if seq.name in args.sample:
            first = next((x for x in ids), {})
            item = dict(smpl=row, first_person_fields=list(first),
                        frame_fields=list(frames[0]) if frames else [], radar={})
            for filename in ('pcdata_aligned.csv', 'pcdata2_aligned.csv'):
                path = seq/'pointcloud'/filename
                if path.is_file():
                    result = audit_csv(path)
                    result['row_count_equals_smpl_count'] = result['rows'] == len(frames)
                    item['radar'][filename] = result
            samples[seq.name] = item
            print('Audited', seq.name, flush=True)
    report = dict(dataset_root=str(root), sequence_count=len(inventory),
                  smpl_frames=sum(x['frames'] for x in inventory),
                  scope='All top-level merged SMPL files; CSV only for explicitly selected samples; nested 1radar excluded.',
                  limitations=['Matching row counts do not establish time alignment.',
                               'Four equal channel blocks are a format hypothesis, not verified field semantics.',
                               'No mesh reconstruction or spatial calibration verification performed.'],
                  inventory=inventory, samples=samples)
    output.mkdir(parents=True, exist_ok=True)
    (output/'audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print('Sequences:', report['sequence_count'], 'SMPL frames:', report['smpl_frames'])
    print('Report:', output/'audit.json')


if __name__ == '__main__':
    main()
