"""Auditable checkpoint ranking and descriptive training-budget diagnostics."""
import json
import math
from pathlib import Path


def rank_candidates(candidates):
    """Rank comparable validation generation scores, never loss proxies."""
    if not candidates:
        return []
    protocols = {r['protocol_fingerprint'] for r in candidates}
    if len(protocols) != 1 or None in protocols:
        raise ValueError('Candidate generation protocols differ or are missing')
    if any(not math.isfinite(r['score']) for r in candidates):
        raise ValueError('Candidate score must be finite')
    return sorted(candidates, key=lambda r: (-r['score'], r['step']))


def training_status(events, window=3, min_delta=.002):
    """Compare two recent, nonoverlapping windows on one fixed protocol.

    Descriptive only: no automatic stop, significance or test-set claim.
    Loss and generation can improve in different directions.
    """
    train = [e for e in events if e.get('split') == 'train']
    generation = [e for e in events if e.get('split') == 'val_generation'
                  and e.get('protocol_fingerprint') and e.get('selection_score') is not None
                  and math.isfinite(e['selection_score']) and not e.get('partial')]
    latest = train[-1] if train else {}
    result = dict(latest_step=latest.get('step'), epoch=latest.get('epoch'),
                  epoch_complete=latest.get('epoch_complete'), window=window,
                  meaningful_f1_change=min_delta, generation_state='insufficient_evidence',
                  interpretation='descriptive validation trend; no automatic early stopping or convergence guarantee')
    if not generation:
        result['recommendation'] = 'Enable fixed-protocol validation generation; losses alone cannot establish sufficient epochs.'
        return result
    protocol = generation[-1]['protocol_fingerprint']
    # Resumed logs can contain the same evaluation step twice: keep newest.
    unique = {e['step']: e for e in generation if e['protocol_fingerprint'] == protocol}
    rows = [unique[s] for s in sorted(unique)]
    best = max(rows, key=lambda e: e['selection_score'])
    result.update(protocol_fingerprint=protocol, evaluations=len(rows),
                  best_step=best['step'], best_score=best['selection_score'],
                  latest_evaluated_step=rows[-1]['step'], latest_score=rows[-1]['selection_score'])
    if len(rows) >= 2*window:
        earlier = sum(e['selection_score'] for e in rows[-2*window:-window])/window
        recent = sum(e['selection_score'] for e in rows[-window:])/window
        delta = recent-earlier
        state = 'improving' if delta > min_delta else 'degrading' if delta < -min_delta else 'plateau'
        result.update(generation_state=state, previous_window_score=earlier,
                      recent_window_score=recent, score_change=delta)
    validation = [e for e in events if e.get('split') == 'val'
                  and e.get('count_loss') is not None and math.isfinite(e['count_loss'])]
    if len(validation) >= 2*window:
        recent = sum(e['count_loss'] for e in validation[-window:])/window
        earlier = sum(e['count_loss'] for e in validation[-2*window:-window])/window
        result['validation_count_nll_change'] = recent-earlier
    result['recommendation'] = {
        'improving': 'Recent generation quality is still improving; the current epoch budget has not demonstrated a plateau.',
        'plateau': 'No meaningful recent mean F1 gain; confirm candidates on a larger fixed validation cohort before adding epochs.',
        'degrading': 'Recent mean F1 declined; retain the generation champion and review count calibration/learning rate before extending.',
        'insufficient_evidence': 'Need at least six same-protocol generation evaluations for two three-evaluation trend windows.',
    }[result['generation_state']]
    return result


def read_events(path):
    events = []
    with Path(path).open('rb', buffering=0) as stream:
        content = stream.read()
    for line in content.splitlines():
        try:
            event = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            continue  # A concurrently appended final line may be incomplete.
        if event.get('split') == 'train':
            event = {k: event[k] for k in ('split','step','epoch','epoch_complete') if k in event}
        elif event.get('split') == 'val_generation':
            event = {k: event[k] for k in ('split','step','selection_score','protocol_fingerprint','partial') if k in event}
        events.append(event)
    return events
