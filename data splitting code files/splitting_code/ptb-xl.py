"""
This code file partitions the PTB-XL .dat files into the exposed/ (train+val) vs held_out/ (test) assigned using the independent_split_assignments.py file.
The code does so by symlinking the signal files into their respective directories. Each ECG has 4 files:
        {filename_lr}.dat   {filename_lr}.hea   (100 Hz, in records100/)
        {filename_hr}.dat   {filename_hr}.hea   (500 Hz, in records500/)
"""
import os
import time
import pandas as pd

ASSIGN = ('/scratch/mma9138/MAGMA/dataset_splits/'
          '_split_assignments/ptbxl_patients.csv')
SRC_BASE = ('/scratch/mma9138/MAGMA/baseline_testing/ptbxl/'
            'physionet.org/files/ptb-xl/1.0.3')
DST_BASE = '/scratch/fs999/shamoutlab/data/magma'
DATASET = 'ptbxl'

#load patient assignment
sa = pd.read_csv(ASSIGN)
exposed_pids = set(sa.loc[sa['split'].isin(['train', 'val']), 'patient_id'])
heldout_pids = set(sa.loc[sa['split'] == 'test', 'patient_id'])
print(f'Exposed (train+val) patients: {len(exposed_pids):,}')
print(f'Held-out (test) patients:     {len(heldout_pids):,}')

#read full database
db = pd.read_csv(f'{SRC_BASE}/ptbxl_database.csv')
db['patient_id'] = db['patient_id'].astype('int64')
print(f'Total ECG records: {len(db):,}')

#sanity check via vectorized set membership
mask_exp = db['patient_id'].isin(exposed_pids)
mask_hld = db['patient_id'].isin(heldout_pids)
n_exp = int(mask_exp.sum())
n_hld = int(mask_hld.sum())
n_orp = len(db) - n_exp - n_hld
print(f'ECG-level: exposed={n_exp:,}  held_out={n_hld:,}  orphan={n_orp:,}')
assert n_orp == 0, 'Orphan ECGs found!'

#filter and write ptbxl_database.csv per bucket
print('\nWriting filtered ptbxl_database.csv...')
for bucket, mask in [('exposed', mask_exp), ('held_out', mask_hld)]:
    out_dir = f'{DST_BASE}/{bucket}/{DATASET}'
    os.makedirs(out_dir, exist_ok=True)
    db[mask].to_csv(f'{out_dir}/ptbxl_database.csv', index=False)
    print(f'  {bucket}: {int(mask.sum()):,} ECG rows')

#symlink signal files. Bucket decided per row via set membership.
print('\nSymlinking signal files (4 per ECG: lr.dat, lr.hea, hr.dat, hr.hea)...')
t0 = time.time()
counts = {'exposed': 0, 'held_out': 0}
missing = []
for row in db.itertuples(index=False):
    bucket = 'held_out' if row.patient_id in heldout_pids else 'exposed'
    for relpath in (row.filename_lr, row.filename_hr):
        for ext in ('.dat', '.hea'):
            src = f'{SRC_BASE}/{relpath}{ext}'
            dst = f'{DST_BASE}/{bucket}/{DATASET}/{relpath}{ext}'
            if not os.path.exists(src):
                missing.append(src)
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.lexists(dst):
                os.remove(dst)
            os.symlink(src, dst)
            counts[bucket] += 1
    total = sum(counts.values())
    if total > 0 and total % 20000 == 0:
        print(f'  ...{total:,} symlinks ({time.time()-t0:.0f}s)', flush=True)
print(f'Signal symlinks: exposed={counts["exposed"]:,}  '
      f'held_out={counts["held_out"]:,}  total={sum(counts.values()):,}  '
      f'({time.time()-t0:.0f}s)')
if missing:
    print(f'WARNING: {len(missing)} signal files not found in source')
    for m in missing[:5]:
        print(f'  {m}')

#auxiliary files: symlink unchanged to both buckets
AUX = [
    'scp_statements.csv',     
    'LICENSE.txt',
    'RECORDS',
    'SHA256SUMS.txt',
    'ptbxl_v102_changelog.txt',
    'ptbxl_v103_changelog.txt',
    'example_physionet.py',
    'index.html',
]
print('\nSymlinking auxiliary files (identical to both buckets):')
for fn in AUX:
    src = f'{SRC_BASE}/{fn}'
    if not os.path.exists(src):
        print(f'  skip (not in source): {fn}')
        continue
    for bucket in ('exposed', 'held_out'):
        dst = f'{DST_BASE}/{bucket}/{DATASET}/{fn}'
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(src, dst)
    print(f'  linked: {fn}')

#verification
print('\nFinal layout:')
for bucket in ('exposed', 'held_out'):
    d = f'{DST_BASE}/{bucket}/{DATASET}'
    n100 = sum(1 for _, _, fs in os.walk(f'{d}/records100') for _ in fs) \
           if os.path.exists(f'{d}/records100') else 0
    n500 = sum(1 for _, _, fs in os.walk(f'{d}/records500') for _ in fs) \
           if os.path.exists(f'{d}/records500') else 0
    print(f'  {bucket}/{DATASET}/')
    print(f'    records100/: {n100:,} files')
    print(f'    records500/: {n500:,} files')
    top_files = [e for e in sorted(os.listdir(d))
                 if not os.path.isdir(os.path.join(d, e))]
    print(f'    top-level files: {top_files}')