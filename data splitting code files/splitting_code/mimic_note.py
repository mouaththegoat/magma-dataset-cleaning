"""
This code file partitions the MIMIC-Note discharge.csv and radiology.csv by subject_id into the exposed/ (train+val) vs held_out/ (test) assigned using the mimic_split_assignments.py file.
The output preserves the source schema exactly. No 'split' column added.
"""
import os
import time
import pandas as pd

ASSIGN = ('/scratch/mma9138/MAGMA/dataset_splits/'
          '_split_assignments/mimic_subjects.csv')
DST_BASE = '/scratch/fs999/shamoutlab/data/magma'

#build subject_id sets from assignment table
sa = pd.read_csv(ASSIGN)
exposed_set  = set(sa.loc[sa['split'].isin(['train', 'val']), 'subject_id'])
heldout_set  = set(sa.loc[sa['split'] == 'test', 'subject_id'])
print(f'Exposed (train+val) subjects: {len(exposed_set):,}')
print(f'Held-out (test) subjects:     {len(heldout_set):,}')
assert exposed_set.isdisjoint(heldout_set)

FILES = [
    ('mimic_note_discharge',
     '/scratch/fs999/shamoutlab/data/mimic-note/discharge.csv',
     'discharge.csv'),
    ('mimic_note_radiology',
     '/scratch/fs999/shamoutlab/data/mimic-note/radiology.csv',
     'radiology.csv'),
]

for label, src, out_fname in FILES:
    print(f'\n=== {label} ===')
    print(f'  src: {src}')

    exp_path = f'{DST_BASE}/exposed/{label}/{out_fname}'
    hld_path = f'{DST_BASE}/held_out/{label}/{out_fname}'

    #clear any previous output before appending fresh
    for p in (exp_path, hld_path):
        if os.path.exists(p):
            os.remove(p)

    t0 = time.time()
    n_total = n_exp = n_hld = n_orphan = 0
    first = True

    reader = pd.read_csv(src, chunksize=500_000)
    for i, chunk in enumerate(reader):
        n_total += len(chunk)
        is_exp = chunk['subject_id'].isin(exposed_set)
        is_hld = chunk['subject_id'].isin(heldout_set)
        is_orp = ~(is_exp | is_hld)

        n_exp += int(is_exp.sum())
        n_hld += int(is_hld.sum())
        n_orphan += int(is_orp.sum())

        chunk[is_exp].to_csv(exp_path, mode='a', header=first, index=False)
        chunk[is_hld].to_csv(hld_path, mode='a', header=first, index=False)
        first = False

        print(f'  ...chunk {i+1}: total={n_total:,} '
              f'exp={n_exp:,} hld={n_hld:,} orphan={n_orphan:,} '
              f'({time.time()-t0:.0f}s)', flush=True)

    print(f'  DONE: {n_total:,} rows  exposed={n_exp:,}  '
          f'held_out={n_hld:,}  orphan={n_orphan:,}  '
          f'({time.time()-t0:.0f}s)')
    assert n_exp + n_hld + n_orphan == n_total
    print(f'  exposed  -> {exp_path}')
    print(f'  held_out -> {hld_path}')