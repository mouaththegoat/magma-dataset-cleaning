"""
This code file reads through a cached subject_id list in MIMIC-IV and assigns a split assignment (train, test, val) for any subject_id that exists in any of the 5 MIMIC sources.
Subjects are randomly assigned to their respective splits using seed = 42 and then saved into /scratch/mma9138/MAGMA/dataset_splits/_split_assignments/mimic_subjects.csv
The output file mimic_subjects.csv is a two-column lookup table with each row mapping one subject_id to its split label.
"""

import os
import numpy as np
import pandas as pd

CACHE = '/scratch/mma9138/MAGMA/dataset_splits/_cache'
ASSIGN = '/scratch/mma9138/MAGMA/dataset_splits/_split_assignments'
os.makedirs(ASSIGN, exist_ok=True)

SEED = 42
TRAIN, VAL, TEST = 0.70, 0.15, 0.15

SOURCES = [
    'mimic_iv',
    'mimic_cxr',
    'mimic_ecg',
    'mimic_note_discharge',
    'mimic_note_radiology',
]

#load cached subject_id sets
subject_sets = {}
for name in SOURCES:
    path = f'{CACHE}/{name}_subject_ids.txt'
    with open(path) as f:
        subject_sets[name] = {int(line.strip()) for line in f if line.strip()}
    print(f'{name:<25} {len(subject_sets[name]):>10,} unique subjects')

#union of cached sets (if a subject appears in ANY mimic source, it gets an assignment)
union = set().union(*subject_sets.values())
print(f'\n{"UNION":<25} {len(union):>10,} unique subjects (Phase 2 split pool)')

# 70/15/15 split
arr = np.array(sorted(union), dtype=np.int64)  
rng = np.random.default_rng(SEED)
perm = rng.permutation(len(arr))
shuffled = arr[perm]

n = len(shuffled)
n_train = int(round(n * TRAIN))
n_val = int(round(n * VAL))
n_test = n - n_train - n_val   

train_ids = shuffled[:n_train]
val_ids = shuffled[n_train:n_train + n_val]
test_ids = shuffled[n_train + n_val:]

#sanity check before writing anything
assert len(train_ids) + len(val_ids) + len(test_ids) == n
assert n_test == len(test_ids)
s_tr, s_va, s_te = set(train_ids.tolist()), set(val_ids.tolist()), set(test_ids.tolist())
assert s_tr.isdisjoint(s_va)
assert s_tr.isdisjoint(s_te)
assert s_va.isdisjoint(s_te)
assert s_tr | s_va | s_te == set(arr.tolist())

print(f'\nSplit (seed={SEED}):')
print(f'  train: {len(train_ids):>10,}  ({len(train_ids)/n*100:.2f}%)')
print(f'  val:   {len(val_ids):>10,}  ({len(val_ids)/n*100:.2f}%)')
print(f'  test:  {len(test_ids):>10,}  ({len(test_ids)/n*100:.2f}%)')

#write assignment CSV (sorted by subject_id)
out = pd.DataFrame({
    'subject_id': np.concatenate([train_ids, val_ids, test_ids]),
    'split': (['train'] * len(train_ids)
              + ['val']   * len(val_ids)
              + ['test']  * len(test_ids)),
}).sort_values('subject_id').reset_index(drop=True)
out_path = f'{ASSIGN}/mimic_subjects.csv'
out.to_csv(out_path, index=False)
print(f'\nSaved -> {out_path}  ({len(out):,} rows)')

#cross-tab per source
print('\n=== Cross-tab: split distribution within each source ===')
hdr = f'{"source":<25} {"total":>10} {"train":>10} {"val":>10} {"test":>10} {"missing":>9}'
print(hdr)
print('-' * len(hdr))
assignment = dict(zip(out['subject_id'].values, out['split'].values))
for name in SOURCES:
    counts = {'train': 0, 'val': 0, 'test': 0}
    missing = 0
    for s in subject_sets[name]:
        if s in assignment:
            counts[assignment[s]] += 1
        else:
            missing += 1
    total = sum(counts.values()) + missing
    print(f'{name:<25} {total:>10,} {counts["train"]:>10,} '
          f'{counts["val"]:>10,} {counts["test"]:>10,} {missing:>9,}')

#overlap with MIMIC-IV-1.0
print('\n=== Subject overlap with MIMIC-IV-1.0 patients.csv ===')
iv = subject_sets['mimic_iv']
print(f'{"source":<25} {"|S|":>10} {"in_v1.0":>10} {"novel":>10} {"% novel":>8}')
for name in SOURCES:
    if name == 'mimic_iv':
        continue
    s = subject_sets[name]
    in_iv = len(s & iv)
    novel = len(s - iv)
    pct = novel / len(s) * 100 if s else 0
    print(f'{name:<25} {len(s):>10,} {in_iv:>10,} {novel:>10,} {pct:>7.2f}%')

print('\nDone.')
