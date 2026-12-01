"""
This code file partitions MIMIC-IV (v1.0) by subject_id into the exposed/ (train+val) vs held_out/ (test) assigned using the mimic_split_assignments.py file.
The logic of the code is as follows: 
  - for patient-keyed CSVs (any with a subject_id column): stream-filter on
    subject_id in chunks then append rows to the bucket's CSV.
  - for dimension tables (d_*.csv: code/lookup dictionaries, no subject_id):
    symlink unchanged to both buckets.
  - for top-level boilerplate files (LICENSE.txt, SHA256SUMS.txt): symlink to both.
  - The files are processed smallest-to-largest within each subdirectory so bugs surface fast on small files. 
"""
import os
import time
import pandas as pd

ASSIGN = ('/scratch/mma9138/MAGMA/dataset_splits/'
          '_split_assignments/mimic_subjects.csv')
SRC = '/scratch/fs999/shamoutlab/data/physionet.org/files/mimic-iv-1.0'
DST_BASE = '/scratch/fs999/shamoutlab/data/magma'
DATASET = 'mimic_iv'
CHUNKSIZE = 500_000

DIMENSION_TABLES = {
    'hosp': ['d_hcpcs.csv', 'd_icd_diagnoses.csv',
             'd_icd_procedures.csv', 'd_labitems.csv'],
    'icu':  ['d_items.csv'],
}
TOP_LEVEL = ['LICENSE.txt', 'SHA256SUMS.txt']

#subject assignment
sa = pd.read_csv(ASSIGN)
exposed_set = set(sa.loc[sa['split'].isin(['train', 'val']), 'subject_id'])
heldout_set = set(sa.loc[sa['split'] == 'test', 'subject_id'])
print(f'Exposed (train+val) subjects: {len(exposed_set):,}')
print(f'Held-out (test) subjects:     {len(heldout_set):,}')

#make destination directories
for bucket in ('exposed', 'held_out'):
    for sub in ('core', 'hosp', 'icu'):
        os.makedirs(f'{DST_BASE}/{bucket}/{DATASET}/{sub}', exist_ok=True)

#top-level boilerplate
print('\n[ top-level ]')
for fn in TOP_LEVEL:
    src_f = f'{SRC}/{fn}'
    if not os.path.exists(src_f):
        print(f'  skip (missing in source): {fn}')
        continue
    for bucket in ('exposed', 'held_out'):
        dst_f = f'{DST_BASE}/{bucket}/{DATASET}/{fn}'
        if os.path.lexists(dst_f):
            os.remove(dst_f)
        os.symlink(src_f, dst_f)
    print(f'  linked: {fn}')

#dimension tables (no subject_id) symlinked to both buckets
print('\n[ dimension tables ]')
for sub, files in DIMENSION_TABLES.items():
    for fn in files:
        src_f = f'{SRC}/{sub}/{fn}'
        if not os.path.exists(src_f):
            print(f'  skip (missing): {sub}/{fn}')
            continue
        for bucket in ('exposed', 'held_out'):
            dst_f = f'{DST_BASE}/{bucket}/{DATASET}/{sub}/{fn}'
            if os.path.lexists(dst_f):
                os.remove(dst_f)
            os.symlink(src_f, dst_f)
        print(f'  linked: {sub}/{fn}')

#patient-keyed filtering
def filter_csv(src_path, exp_path, hld_path):
    """Stream-filter src_path by subject_id. Returns counts + elapsed."""
    #confirm subject_id presence before doing real work
    header = pd.read_csv(src_path, nrows=0)
    if 'subject_id' not in header.columns:
        return None

    #re-runs
    for p in (exp_path, hld_path):
        if os.path.exists(p):
            os.remove(p)

    t0 = time.time()
    n_total = n_e = n_h = n_orp = n_null = 0
    first = True

    for i, chunk in enumerate(pd.read_csv(src_path, chunksize=CHUNKSIZE)):
        n_total += len(chunk)
        nulls = chunk['subject_id'].isna()
        n_null += int(nulls.sum())
        is_e = chunk['subject_id'].isin(exposed_set) & ~nulls
        is_h = chunk['subject_id'].isin(heldout_set) & ~nulls
        n_e += int(is_e.sum())
        n_h += int(is_h.sum())
        n_orp += int((~is_e & ~is_h & ~nulls).sum())

        chunk[is_e].to_csv(exp_path, mode='a', header=first, index=False)
        chunk[is_h].to_csv(hld_path, mode='a', header=first, index=False)
        first = False

        if (i + 1) % 5 == 0:
            print(f'      chunk {i+1}: total={n_total:,} exp={n_e:,} '
                  f'hld={n_h:,} orphan={n_orp:,} null={n_null:,} '
                  f'({time.time()-t0:.0f}s)', flush=True)
    return (n_total, n_e, n_h, n_orp, n_null, time.time() - t0)

print('\n[ patient-keyed CSVs (smallest to largest within each subdir) ]')
for sub in ('core', 'hosp', 'icu'):
    src_dir = f'{SRC}/{sub}'
    skip = set(DIMENSION_TABLES.get(sub, []))
    files = []
    for fn in os.listdir(src_dir):
        if not fn.endswith('.csv') or fn in skip:
            continue
        files.append((os.path.getsize(f'{src_dir}/{fn}'), fn))
    files.sort()  #ascending by size

    print(f'\n--- {sub}/ ({len(files)} files to filter) ---')
    for size, fn in files:
        size_mb = size / (1024 ** 2)
        src_path = f'{src_dir}/{fn}'
        exp_path = f'{DST_BASE}/exposed/{DATASET}/{sub}/{fn}'
        hld_path = f'{DST_BASE}/held_out/{DATASET}/{sub}/{fn}'
        print(f'  {sub}/{fn}  ({size_mb:,.0f} MB)')
        result = filter_csv(src_path, exp_path, hld_path)
        if result is None:
            print(f'    SKIPPED: no subject_id column found')
            continue
        n_total, n_e, n_h, n_orp, n_null, elapsed = result
        print(f'    DONE: total={n_total:,} exp={n_e:,} hld={n_h:,} '
              f'orphan={n_orp:,} null={n_null:,} ({elapsed:.0f}s)')

#final layout
print('\n[ final layout ]')
for bucket in ('exposed', 'held_out'):
    print(f'\n  {bucket}/{DATASET}/')
    for sub in ('core', 'hosp', 'icu'):
        d = f'{DST_BASE}/{bucket}/{DATASET}/{sub}'
        if not os.path.exists(d):
            continue
        entries = sorted(os.listdir(d))
        print(f'    {sub}/  ({len(entries)} entries)')
    top = sorted(e for e in os.listdir(f'{DST_BASE}/{bucket}/{DATASET}')
                 if not os.path.isdir(f'{DST_BASE}/{bucket}/{DATASET}/{e}'))
    print(f'    top-level: {top}')