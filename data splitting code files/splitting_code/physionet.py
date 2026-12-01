"""
This code file partitions the PhysioNet 2019 .psv files into the exposed/ (train+val) vs held_out/ (test) assigned using the independent_split_assignments.py file.
The code preserves the original training_setA / training_setB layout.
"""
import os
import pandas as pd

ASSIGN_PATH = ('/scratch/mma9138/MAGMA/dataset_splits/'
               '_split_assignments/physionet2019_patients.csv')
SRC_BASE = '/scratch/mma9138/MAGMA/data/training'
DST_BASE = '/scratch/fs999/shamoutlab/data/magma'
DATASET = 'physionet_2019'

df = pd.read_csv(ASSIGN_PATH)
print(f'Loaded {len(df):,} patient assignments')
print('Split breakdown:')
print(df['split'].value_counts().sort_index())

counts = {'exposed': 0, 'held_out': 0}
missing_src = []
relinked = 0

for row in df.itertuples(index=False):
    pid, setname, split = row.patient_id, row.source_set, row.split
    bucket = 'held_out' if split == 'test' else 'exposed'   # train+val → exposed

    src = f'{SRC_BASE}/training_set{setname}/{pid}.psv'
    dst = (f'{DST_BASE}/{bucket}/{DATASET}/training/'
           f'training_set{setname}/{pid}.psv')

    if not os.path.exists(src):
        missing_src.append(src)
        continue

    #replace existing symlink so re-runs don't error
    if os.path.lexists(dst):
        os.remove(dst)
        relinked += 1
    os.symlink(src, dst)
    counts[bucket] += 1

print(f'\nSymlinks written:')
print(f'  exposed:  {counts["exposed"]:,}')
print(f'  held_out: {counts["held_out"]:,}')
print(f'  total:    {sum(counts.values()):,}')
if relinked:
    print(f'  ({relinked:,} were re-linked over existing entries)')
if missing_src:
    print(f'\nMISSING source files: {len(missing_src):,}')
    for s in missing_src[:5]:
        print(f'  {s}')

# Disk verification
print('\nOn-disk file counts:')
for bucket in ['exposed', 'held_out']:
    for setname in ['A', 'B']:
        d = f'{DST_BASE}/{bucket}/{DATASET}/training/training_set{setname}'
        n = sum(1 for _ in os.scandir(d)) if os.path.exists(d) else 0
        print(f'  {bucket}/training_set{setname}/: {n:>6,} files')

#pick one file from each bucket to verify symlink integrity
print('\nSpot-check (5 random symlinks from each bucket):')
for bucket in ['exposed', 'held_out']:
    sample_dir = f'{DST_BASE}/{bucket}/{DATASET}/training/training_setA'
    if os.path.exists(sample_dir):
        for i, fn in enumerate(sorted(os.listdir(sample_dir))[:5]):
            full = os.path.join(sample_dir, fn)
            target = os.readlink(full)
            ok = os.path.exists(target)
            print(f'  {bucket}/{fn} -> {target}  ({"OK" if ok else "BROKEN"})')