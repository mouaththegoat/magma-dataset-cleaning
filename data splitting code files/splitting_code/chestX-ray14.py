"""
This code file partition the ChestX-ray14 dataset the exposed/ (train+val) vs held_out/ (test) assigned using the independent_split_assignments.py file.
The code runs by initially filtering the dataset using patient ID and image index, and then symlinking each image to its relevant directory.
Note: NIH train_list.txt / val_list.txt / test_list.txt / train_val_list.txt are deliberately not propagated as they contain the deprecated official split labels and would defeat the purpose of the new patient-level partition.
"""
import os
import time
import pandas as pd

ASSIGN = ('/scratch/mma9138/MAGMA/dataset_splits/'
          '_split_assignments/chestxray14_patients.csv')
SRC_BASE = '/scratch/fs999/shamoutlab/data/nih_chest_xrays'
DST_BASE = '/scratch/fs999/shamoutlab/data/magma'
DATASET = 'chestxray14'

#check patient assignment ---
sa = pd.read_csv(ASSIGN)
exposed_pids = set(sa.loc[sa['split'].isin(['train', 'val']), 'patient_id'])
heldout_pids = set(sa.loc[sa['split'] == 'test', 'patient_id'])
print(f'Exposed (train+val) patients: {len(exposed_pids):,}')
print(f'Held-out (test) patients:     {len(heldout_pids):,}')

#filter data using Data_Entry_2017.csv
de = pd.read_csv(f'{SRC_BASE}/Data_Entry_2017.csv')
print(f'\nData_Entry_2017.csv: {len(de):,} rows, {len(de.columns)} columns')

mask_exp = de['Patient ID'].isin(exposed_pids)
mask_hld = de['Patient ID'].isin(heldout_pids)
n_exp = int(mask_exp.sum())
n_hld = int(mask_hld.sum())
n_orp = len(de) - n_exp - n_hld
print(f'Image-level: exposed={n_exp:,}  held_out={n_hld:,}  orphan={n_orp:,}')
assert n_orp == 0, 'Orphan images found!'

#build image-filename -> bucket lookup once, reused for image symlinks and BBox filter
image_to_bucket = {}
for img, pid in zip(de['Image Index'], de['Patient ID']):
    image_to_bucket[img] = 'held_out' if pid in heldout_pids else 'exposed'

print('\nFiltering Data_Entry_2017.csv...')
for bucket, mask in [('exposed', mask_exp), ('held_out', mask_hld)]:
    out_dir = f'{DST_BASE}/{bucket}/{DATASET}'
    os.makedirs(out_dir, exist_ok=True)
    de[mask].to_csv(f'{out_dir}/Data_Entry_2017.csv', index=False)
    print(f'  {bucket}: {int(mask.sum()):,} rows')

#image symlinks
print(f'\nSymlinking images from {SRC_BASE}/images/ ...')
t0 = time.time()
counts = {'exposed': 0, 'held_out': 0}
missing = []
#pre-create the destination images/ dirs once
for bucket in ('exposed', 'held_out'):
    os.makedirs(f'{DST_BASE}/{bucket}/{DATASET}/images', exist_ok=True)

for img, bucket in image_to_bucket.items():
    src = f'{SRC_BASE}/images/{img}'
    dst = f'{DST_BASE}/{bucket}/{DATASET}/images/{img}'
    if not os.path.exists(src):
        missing.append(src)
        continue
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(src, dst)
    counts[bucket] += 1
    total = sum(counts.values())
    if total > 0 and total % 25000 == 0:
        print(f'  ...{total:,} symlinks ({time.time()-t0:.0f}s)', flush=True)
print(f'Image symlinks: exposed={counts["exposed"]:,}  '
      f'held_out={counts["held_out"]:,}  '
      f'total={sum(counts.values()):,}  ({time.time()-t0:.0f}s)')
if missing:
    print(f'WARNING: {len(missing)} source images not found')
    for m in missing[:5]:
        print(f'  {m}')

#filter using image_to_bucket lookup using BBox_List_2017.csv
print('\nFiltering BBox_List_2017.csv...')
bbox = pd.read_csv(f'{SRC_BASE}/BBox_List_2017.csv')
print(f'  source rows: {len(bbox):,}, columns: {list(bbox.columns)}')

bbox_bucket = bbox['Image Index'].map(image_to_bucket)
n_orphan_bbox = int(bbox_bucket.isna().sum())
if n_orphan_bbox > 0:
    print(f'  NOTE: {n_orphan_bbox} BBox rows reference Image Index not in Data_Entry '
          f'(left out of both buckets)')
for bucket in ['exposed', 'held_out']:
    sub = bbox[bbox_bucket == bucket]
    sub.to_csv(f'{DST_BASE}/{bucket}/{DATASET}/BBox_List_2017.csv', index=False)
    print(f'  {bucket}: {len(sub):,} rows')

#symlink oilerplate PDFs
AUX = ['ARXIV_V5_CHESTXRAY.pdf', 'FAQ_CHESTXRAY.pdf',
       'LOG_CHESTXRAY.pdf', 'README_CHESTXRAY.pdf']
print('\nSymlinking boilerplate PDFs (identical to both buckets):')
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


#final verification
print('\nFinal layout:')
for bucket in ('exposed', 'held_out'):
    d = f'{DST_BASE}/{bucket}/{DATASET}'
    n_imgs = (sum(1 for _, _, fs in os.walk(f'{d}/images') for _ in fs)
              if os.path.exists(f'{d}/images') else 0)
    top = sorted(e for e in os.listdir(d)
                 if not os.path.isdir(os.path.join(d, e)))
    print(f'  {bucket}/{DATASET}/')
    print(f'    images/: {n_imgs:,} files')
    print(f'    top-level files: {top}')
