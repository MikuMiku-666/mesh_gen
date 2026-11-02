# Single-person subject-disjoint split v1

## Protocol and scope

This is a subject-disjoint split for cross-subject generalization. Every sequence, action, and take with the same parsed subject code stays in one split.

The manifest was derived only from audit inventory sequence labels and frame counts. It did not read point-cloud files or use generation or downstream evaluation results to choose identities.

Identity caveat: subject is parsed from the directory identity code before _peopleN_ and is used only as a split key. The code-to-person mapping has not been verified, so real-world identity separation cannot be claimed.

Sequences labeled people2 or people3 are excluded because the v1 target is a single-person label set. A sequence is not excluded because a radar frame contains no points. The loader should filter windows with empty or incomplete SMPL labels; timestamped radar frames with zero points should remain as valid count=0 supervision samples.

Radar reference: `pointcloud/pcdata_aligned.csv`; window: 15; radar position (m): `[0, 0, 2.1]`; alignment: `row_order_pending_confirmation`.

## Selection objective

Exhaustively enumerate assignments of two subject codes to val and two to test, with all remaining codes in train. First maximize the number of splits containing a fall sequence. Among those candidates, retain assignments whose combined sequence-share and original-frame-share error from 70/15/15 is within 0.005 of the best possible; within that band, minimize missing actions present in at least 4 subject codes, then minimize ratio error. Seed 20261102 resolves exact ties. Uses sequence labels and audited frame counts only.

## Split counts and subject codes

| Split | Subject codes | Subjects | Sequences | Original frames | Sequence share | Frame share | Fall sequences |
|---|---|---:|---:|---:|---:|---:|---:|
| train | jcq, ljz, lzy, qm, qqx, wjz, yzh, zjr, zxs | 9 | 132 | 222,950 | 69.5% | 70.9% | 13 |
| val | fzz, sjy | 2 | 31 | 52,159 | 16.3% | 16.6% | 4 |
| test | lzh, yhl | 2 | 27 | 39,241 | 14.2% | 12.5% | 3 |

## Action coverage

Action labels present in the single-person set (23): move_backfall, move_backwalk, move_bend, move_boxing, move_drink, move_front-leg-stretch, move_frontfall, move_goose-step, move_gym, move_jogging, move_jumping-rope, move_jumpjack, move_lie, move_side-leg-stretch, move_sidebend, move_sidefall, move_sidewalk, move_sit, move_situp, move_squart, move_sweeping, move_walking, move_waving.
Common-action threshold: present in at least 4 of 13 subject codes.

### train

Covered 23/23 action labels: move_backfall, move_backwalk, move_bend, move_boxing, move_drink, move_front-leg-stretch, move_frontfall, move_goose-step, move_gym, move_jogging, move_jumping-rope, move_jumpjack, move_lie, move_side-leg-stretch, move_sidebend, move_sidefall, move_sidewalk, move_sit, move_situp, move_squart, move_sweeping, move_walking, move_waving.
Missing action labels: none.
Missing common actions: none.
Fall coverage: 13 sequences from 6 subject codes (ljz, lzy, qm, wjz, zjr, zxs); fall action labels: move_backfall, move_frontfall, move_sidefall.

### val

Covered 20/23 action labels: move_backfall, move_backwalk, move_bend, move_boxing, move_drink, move_front-leg-stretch, move_frontfall, move_goose-step, move_jogging, move_jumpjack, move_lie, move_side-leg-stretch, move_sidebend, move_sidefall, move_sit, move_situp, move_squart, move_sweeping, move_walking, move_waving.
Missing action labels: move_gym, move_jumping-rope, move_sidewalk.
Missing common actions: none.
Fall coverage: 4 sequences from 2 subject codes (fzz, sjy); fall action labels: move_backfall, move_frontfall, move_sidefall.

### test

Covered 21/23 action labels: move_backfall, move_backwalk, move_bend, move_boxing, move_drink, move_front-leg-stretch, move_frontfall, move_goose-step, move_gym, move_jogging, move_jumpjack, move_side-leg-stretch, move_sidebend, move_sidefall, move_sidewalk, move_sit, move_situp, move_squart, move_sweeping, move_walking, move_waving.
Missing action labels: move_jumping-rope, move_lie.
Missing common actions: move_lie.
Fall coverage: 3 sequences from 1 subject codes (lzh); fall action labels: move_backfall, move_frontfall, move_sidefall.

## Exclusions and totals

Included: 190 single-person sequences and 314,350 original frames across 13 subject codes.
Excluded: 50 sequences (people2: 45; people3: 5).

The manifest is a label-list split only. Filtering empty or incomplete SMPL-label windows remains a loader responsibility; timestamped zero-point radar frames remain valid count=0 samples. The pending row-order alignment is not established by matching frame counts.
