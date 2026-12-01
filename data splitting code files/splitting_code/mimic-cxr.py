"""
This script partitions the MIMIC-CXR dataset by subject_id into the exposed/ (train+val) vs held_out/ (test) assigned using the mimic_split_assignments.py file.

In our dataset, all 377,110 images live flat in resized/<dicom_id>.jpg. The npy files paths.npy and new_paths.npy are 377,110-element string arrays. 
We regenerate per-bucket npy files in metadata row order, which is a cleaner property that baselines can rely on.
This script does not depend on row-alignment between npy files and metadata, it routes images using meta['dicom_id'] -> resized/<dicom_id>.jpg directly.

"""
import os
import time
import numpy as np
import pandas as pd

ASSIGN = ('/scratch/mma9138/MAGMA/dataset_splits/'
          '_split_assignments/mimic_subjects.csv')
SRC = '/scratch/fs999/shamoutlab/data/physionet.org/files/mimic-cxr-jpg/2.0.0'
DST_BASE = '/scratch/fs999/shamoutlab/data/magma'
DATASET = 'mimic_cxr'

#load subject assignments
sa = pd.read_csv(ASSIGN)
exposed_set = set(sa.loc[sa['split'].isin(['train', 'val']), 'subject_id'])
heldout_set = set(sa.loc[sa['split'] == 'test', 'subject_id'])
print(f'Exposed (train+val) subjects: {len(exposed_set):,}')
print(f'Held-out (test) subjects:     {len(heldout_set):,}')

#load metadata and classify rows
print('\nLoading metadata.csv...')
meta = pd.read_csv(f'{SRC}/mimic-cxr-2.0.0-metadata.csv')
print(f'  rows: {len(meta):,}, columns: {list(meta.columns)[:5]}...')

mask_exp = meta['subject_id'].isin(exposed_set)
mask_hld = meta['subject_id'].isin(heldout_set)
n_exp, n_hld = int(mask_exp.sum()), int(mask_hld.sum())
n_orp = len(meta) - n_exp - n_hld
print(f'  DICOM-level: exposed={n_exp:,}  held_out={n_hld:,}  orphan={n_orp:,}')
assert n_orp == 0, 'Orphan DICOMs!'

print('\nSpot-checking resized/<dicom_id>.jpg pattern (20 random rows)...')
sample = meta['dicom_id'].sample(n=20, random_state=0).tolist()
n_ok = sum(os.path.exists(f'{SRC}/resized/{d}.jpg') for d in sample)
print(f'  {n_ok}/20 sampled dicom_ids have a matching .jpg in resized/')
assert n_ok == 20, 'resized/<dicom_id>.jpg pattern broken'

print('\nDiagnosing source npy file contents (informational only)...')
def _basename_no_jpg(p):
    fn = os.path.basename(str(p))
    return fn[:-4] if fn.endswith('.jpg') else fn

src_new = np.load(f'{SRC}/new_paths.npy', allow_pickle=True)
src_old = np.load(f'{SRC}/paths.npy', allow_pickle=True)
new_set = {_basename_no_jpg(p) for p in src_new}
old_set = {_basename_no_jpg(p) for p in src_old}
meta_set = set(meta['dicom_id'])
print(f'  new_paths.npy: {len(src_new):,} entries, {len(new_set):,} unique dicom_ids')
print(f'  paths.npy:     {len(src_old):,} entries, {len(old_set):,} unique dicom_ids')
print(f'  metadata:      {len(meta):,} rows,    {len(meta_set):,} unique dicom_ids')
print(f'  new_paths set == metadata set: {new_set == meta_set}')
print(f'  paths set     == metadata set: {old_set == meta_set}')
print(f'  source new_paths in metadata row order: '
      f"{[_basename_no_jpg(p) for p in src_new[:3]] == meta['dicom_id'].head(3).tolist()}")

#make destination directories
for bucket in ('exposed', 'held_out'):
    os.makedirs(f'{DST_BASE}/{bucket}/{DATASET}/resized', exist_ok=True)

#filter and write metadata.csv
print('\nWriting filtered mimic-cxr-2.0.0-metadata.csv...')
meta[mask_exp].to_csv(
    f'{DST_BASE}/exposed/{DATASET}/mimic-cxr-2.0.0-metadata.csv', index=False)
meta[mask_hld].to_csv(
    f'{DST_BASE}/held_out/{DATASET}/mimic-cxr-2.0.0-metadata.csv', index=False)
print(f'  exposed={n_exp:,}  held_out={n_hld:,}')

#filter and write the other small CSVs
SMALL = [
    'mimic-cxr-2.0.0-chexpert.csv',
    'binary-mimic-cxr-2.0.0-chexpert.csv',
    'mimic-cxr-2.0.0-negbio.csv',
    'mimic-cxr-pheno.csv',
    'mimic_cxr_reports_processed.csv',
]
print('\nFiltering small subject_id-keyed CSVs...')
for fn in SMALL:
    path = f'{SRC}/{fn}'
    df = pd.read_csv(path)
    if 'subject_id' not in df.columns:
        print(f'  {fn}: no subject_id column, SKIPPING')
        continue
    me = df['subject_id'].isin(exposed_set)
    mh = df['subject_id'].isin(heldout_set)
    df[me].to_csv(f'{DST_BASE}/exposed/{DATASET}/{fn}', index=False)
    df[mh].to_csv(f'{DST_BASE}/held_out/{DATASET}/{fn}', index=False)
    print(f'  {fn}: {len(df):,} -> exp={int(me.sum()):,} '
          f'hld={int(mh.sum()):,} orphan={len(df)-int(me.sum())-int(mh.sum()):,}')

#filter big reports CSV 
print('\nFiltering mimic_cxr_reports.csv (chunked)...')
rsrc = f'{SRC}/mimic_cxr_reports.csv'
rexp = f'{DST_BASE}/exposed/{DATASET}/mimic_cxr_reports.csv'
rhld = f'{DST_BASE}/held_out/{DATASET}/mimic_cxr_reports.csv'
for p in (rexp, rhld):
    if os.path.exists(p):
        os.remove(p)
t0 = time.time()
n_total = n_e = n_h = n_orp = 0
first = True
for i, chunk in enumerate(pd.read_csv(rsrc, chunksize=200_000)):
    n_total += len(chunk)
    is_e = chunk['subject_id'].isin(exposed_set)
    is_h = chunk['subject_id'].isin(heldout_set)
    n_e += int(is_e.sum())
    n_h += int(is_h.sum())
    n_orp += int((~(is_e | is_h)).sum())
    chunk[is_e].to_csv(rexp, mode='a', header=first, index=False)
    chunk[is_h].to_csv(rhld, mode='a', header=first, index=False)
    first = False
    print(f'  ...chunk {i+1}: total={n_total:,} '
          f'exp={n_e:,} hld={n_h:,} orphan={n_orp:,} '
          f'({time.time()-t0:.0f}s)', flush=True)
print(f'  DONE ({time.time()-t0:.0f}s): exp={n_e:,} hld={n_h:,} orphan={n_orp:,}')

#symlink images
print('\nSymlinking resized/<dicom_id>.jpg...')
t0 = time.time()
counts = {'exposed': 0, 'held_out': 0}
missing = []
buckets = np.where(mask_exp.values, 'exposed',
                   np.where(mask_hld.values, 'held_out', 'orphan'))
for dicom_id, bucket in zip(meta['dicom_id'].values, buckets):
    src_jpg = f'{SRC}/resized/{dicom_id}.jpg'
    dst_jpg = f'{DST_BASE}/{bucket}/{DATASET}/resized/{dicom_id}.jpg'
    if not os.path.exists(src_jpg):
        missing.append(src_jpg)
        continue
    if os.path.lexists(dst_jpg):
        os.remove(dst_jpg)
    os.symlink(src_jpg, dst_jpg)
    counts[bucket] += 1
    total = sum(counts.values())
    if total > 0 and total % 50000 == 0:
        print(f'  ...{total:,} symlinks ({time.time()-t0:.0f}s)', flush=True)
print(f'Image symlinks: exposed={counts["exposed"]:,}  '
      f'held_out={counts["held_out"]:,}  '
      f'total={sum(counts.values()):,}  ({time.time()-t0:.0f}s)')
if missing:
    print(f'WARNING: {len(missing)} source images not found')
    for m in missing[:5]:
        print(f'  {m}')

#rebuild paths.npy / new_paths.npy per bucket
print('\nWriting rebased paths.npy and new_paths.npy...')
for bucket, mask in [('exposed', mask_exp), ('held_out', mask_hld)]:
    sub = meta[mask].reset_index(drop=True)
    base = f'{DST_BASE}/{bucket}/{DATASET}/resized'
    arr = np.array([f'{base}/{did}.jpg' for did in sub['dicom_id'].values])
    np.save(f'{DST_BASE}/{bucket}/{DATASET}/new_paths.npy', arr)
    np.save(f'{DST_BASE}/{bucket}/{DATASET}/paths.npy', arr)
    print(f'  {bucket}: {len(arr):,} entries written to both .npy files')

#symlink boilerplate files
AUX = ['LICENSE.txt', 'README', 'index.html', 'SHA256SUMS.txt']
print('\nSymlinking aux files (identical to both buckets):')
for fn in AUX:
    src_f = f'{SRC}/{fn}'
    if not os.path.exists(src_f):
        print(f'  skip (not in source): {fn}')
        continue
    for bucket in ('exposed', 'held_out'):
        dst_f = f'{DST_BASE}/{bucket}/{DATASET}/{fn}'
        if os.path.lexists(dst_f):
            os.remove(dst_f)
        os.symlink(src_f, dst_f)
    print(f'  linked: {fn}')

src_tut = f'{SRC}/tutorial'
if os.path.isdir(src_tut):
    for bucket in ('exposed', 'held_out'):
        dst_t = f'{DST_BASE}/{bucket}/{DATASET}/tutorial'
        if os.path.lexists(dst_t):
            os.remove(dst_t)
        os.symlink(src_tut, dst_t)
    print('  linked: tutorial/  (directory symlink)')

#final verification
print('\nFinal layout:')
for bucket in ('exposed', 'held_out'):
    d = f'{DST_BASE}/{bucket}/{DATASET}'
    n_imgs = (sum(1 for _ in os.scandir(f'{d}/resized'))
              if os.path.exists(f'{d}/resized') else 0)
    entries = sorted(os.listdir(d))
    other = [e for e in entries if e != 'resized']
    print(f'  {bucket}/{DATASET}/')
    print(f'    resized/: {n_imgs:,} files')
    print(f'    other:    {other}')