"""
This code file partition MIMIC-ECG by subject_id into the exposed/ (train+val) vs held_out/ (test) assigned using the mimic_split_assignments.py file.
The logic of the code is to: (i) filter the three subject_id-keyed CSVs (record_list, waveform_note_links,
machine_measurements) into bucket copies; then (ii) pre-compute output sizes by scanning patient_id from each input HDF5; and (iii) allocate two output HDF5s (exposed/data.hdf5, held_out/data.hdf5) with     the source schema (12 leads + date + patient_id + study_id + cum_seq_len)
and re-bucket every record from train/val/test inputs by patient_id.
"""
import os
import time
import numpy as np
import pandas as pd
import h5py
import warnings
warnings.filterwarnings('ignore', category=pd.errors.DtypeWarning)

ASSIGN = ('/scratch/mma9138/MAGMA/dataset_splits/'
          '_split_assignments/mimic_subjects.csv')
SRC = '/scratch/fs999/shamoutlab/data/mimic-iv-ecg'
DST = '/scratch/fs999/shamoutlab/data/magma'
DATASET = 'mimic_ecg'

LEADS = ['I', 'II', 'III', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6',
         'aVF', 'aVL', 'aVR']
SIG_KEYS = LEADS + ['date']      #all per-sample (12 leads + date)
META_KEYS = ['patient_id', 'study_id']
SAMPLES_PER_RECORD = 5000
BATCH_RECORDS = 500              
INPUT_FILES = ['train_data.hdf5', 'val_data.hdf5', 'test_data.hdf5']

#subject sets
sa = pd.read_csv(ASSIGN)
exposed_set = set(sa.loc[sa['split'].isin(['train', 'val']), 'subject_id'])
heldout_set = set(sa.loc[sa['split'] == 'test', 'subject_id'])
exposed_arr = np.fromiter(exposed_set, dtype=np.int64)
heldout_arr = np.fromiter(heldout_set, dtype=np.int64)
print(f'Exposed (train+val) subjects: {len(exposed_set):,}')
print(f'Held-out (test) subjects:     {len(heldout_set):,}')

#CSVs and symlinks
print('\n=== CSVs and symlinks ===')
for bucket in ('exposed', 'held_out'):
    os.makedirs(f'{DST}/{bucket}/{DATASET}', exist_ok=True)

#filter the three subject_id-keyed CSVs
for fn in ['record_list.csv', 'waveform_note_links.csv', 'machine_measurements.csv']:
    df = pd.read_csv(f'{SRC}/{fn}')
    me = df['subject_id'].isin(exposed_set)
    mh = df['subject_id'].isin(heldout_set)
    n_orp = len(df) - int(me.sum()) - int(mh.sum())
    df[me].to_csv(f'{DST}/exposed/{DATASET}/{fn}', index=False)
    df[mh].to_csv(f'{DST}/held_out/{DATASET}/{fn}', index=False)
    print(f'  {fn}: total={len(df):,} exp={int(me.sum()):,} '
          f'hld={int(mh.sum()):,} orphan={n_orp:,}')

#symlink dimension/aux files (no patient data) to both buckets
for fn in ['machine_measurements_data_dictionary.csv', 'LICENSE.txt', 'SHA256SUMS.txt']:
    src = f'{SRC}/{fn}'
    if not os.path.exists(src):
        print(f'  skip (missing): {fn}')
        continue
    for bucket in ('exposed', 'held_out'):
        dst = f'{DST}/{bucket}/{DATASET}/{fn}'
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(src, dst)
    print(f'  linked: {fn}')

#count records per bucket
print('\n=== counting records per bucket ===')
total = {'exposed': 0, 'held_out': 0, 'orphan': 0}
for fn in INPUT_FILES:
    with h5py.File(f'{SRC}/{fn}', 'r') as f:
        pids = f['patient_id'][:]
        in_e = int(np.isin(pids, exposed_arr).sum())
        in_h = int(np.isin(pids, heldout_arr).sum())
        in_o = len(pids) - in_e - in_h
        total['exposed']  += in_e
        total['held_out'] += in_h
        total['orphan']   += in_o
        print(f'  {fn}: total={len(pids):,} exp={in_e:,} hld={in_h:,} orphan={in_o:,}')
assert total['orphan'] == 0
print(f'  GRAND: exp={total["exposed"]:,}  hld={total["held_out"]:,}')

#allocate output HDF5s and re-bucket
out_paths = {
    'exposed':  f'{DST}/exposed/{DATASET}/data.hdf5',
    'held_out': f'{DST}/held_out/{DATASET}/data.hdf5',
}
n_rec = total
n_sam = {b: n_rec[b] * SAMPLES_PER_RECORD for b in ('exposed', 'held_out')}
print(f'\n=== HDF5 Pass 2: allocate + re-bucket ===')
for b in ('exposed', 'held_out'):
    p = out_paths[b]
    if os.path.exists(p):
        os.remove(p)
    print(f'  {b}/data.hdf5 → {n_rec[b]:,} records, {n_sam[b]:,} samples per signal')

#open output handles, pre-allocate datasets
out = {}
for b in ('exposed', 'held_out'):
    f = h5py.File(out_paths[b], 'w')
    out[b] = f
    chunk_sig = (min(1_000_000, n_sam[b]),)  # ~4 MB chunks
    chunk_meta = (min(10_000, n_rec[b]),)
    for k in SIG_KEYS:
        f.create_dataset(k, shape=(n_sam[b],), dtype='float32',
                         chunks=chunk_sig, compression='lzf')
    for k in META_KEYS:
        f.create_dataset(k, shape=(n_rec[b],), dtype='int64',
                         chunks=chunk_meta)
    #cum_seq_len is just np.arange(1, n+1) * 5000 — write directly
    f.create_dataset('cum_seq_len',
                     data=np.arange(1, n_rec[b]+1, dtype=np.int64) * SAMPLES_PER_RECORD)

#pass 2 main loop
out_pos_rec = {'exposed': 0, 'held_out': 0}   #output position in records
t0 = time.time()
total_done = 0

for fn in INPUT_FILES:
    print(f'\n  Reading {fn}...', flush=True)
    with h5py.File(f'{SRC}/{fn}', 'r') as f_in:
        pids = f_in['patient_id'][:]
        sids = f_in['study_id'][:]
        n = len(pids)

        is_exp_all = np.isin(pids, exposed_arr)
        is_hld_all = np.isin(pids, heldout_arr)

        for batch_start in range(0, n, BATCH_RECORDS):
            batch_end = min(batch_start + BATCH_RECORDS, n)
            bs = batch_end - batch_start
            sample_lo = batch_start * SAMPLES_PER_RECORD
            sample_hi = batch_end * SAMPLES_PER_RECORD

            is_exp = is_exp_all[batch_start:batch_end]
            is_hld = is_hld_all[batch_start:batch_end]
            n_e = int(is_exp.sum())
            n_h = int(is_hld.sum())

            for k in SIG_KEYS:
                data2d = f_in[k][sample_lo:sample_hi].reshape(bs, SAMPLES_PER_RECORD)
                if n_e > 0:
                    pos = out_pos_rec['exposed']
                    out['exposed'][k][pos*SAMPLES_PER_RECORD:(pos+n_e)*SAMPLES_PER_RECORD] = \
                        data2d[is_exp].reshape(-1)
                if n_h > 0:
                    pos = out_pos_rec['held_out']
                    out['held_out'][k][pos*SAMPLES_PER_RECORD:(pos+n_h)*SAMPLES_PER_RECORD] = \
                        data2d[is_hld].reshape(-1)

            #metadata
            batch_pids = pids[batch_start:batch_end]
            batch_sids = sids[batch_start:batch_end]
            if n_e > 0:
                pos = out_pos_rec['exposed']
                out['exposed']['patient_id'][pos:pos+n_e] = batch_pids[is_exp]
                out['exposed']['study_id'][pos:pos+n_e]   = batch_sids[is_exp]
                out_pos_rec['exposed'] += n_e
            if n_h > 0:
                pos = out_pos_rec['held_out']
                out['held_out']['patient_id'][pos:pos+n_h] = batch_pids[is_hld]
                out['held_out']['study_id'][pos:pos+n_h]   = batch_sids[is_hld]
                out_pos_rec['held_out'] += n_h

            total_done += bs
            if total_done % (BATCH_RECORDS * 50) == 0:
                el = time.time() - t0
                rate = total_done / el if el > 0 else 0
                eta = (800_035 - total_done) / rate if rate > 0 else 0
                print(f'    done {total_done:,}/800,035 records | '
                      f'exp_pos={out_pos_rec["exposed"]:,} '
                      f'hld_pos={out_pos_rec["held_out"]:,} | '
                      f'{el:.0f}s elapsed, ~{eta:.0f}s remaining', flush=True)

#close outputs
for f in out.values():
    f.close()

#verification
print(f'\n=== Verification ===')
print(f'Final record positions: exposed={out_pos_rec["exposed"]:,}  '
      f'held_out={out_pos_rec["held_out"]:,}')
print(f'Expected:               exposed={n_rec["exposed"]:,}  '
      f'held_out={n_rec["held_out"]:,}')
assert out_pos_rec['exposed']  == n_rec['exposed']
assert out_pos_rec['held_out'] == n_rec['held_out']

print('\nFinal layout:')
for b in ('exposed', 'held_out'):
    d = f'{DST}/{b}/{DATASET}'
    entries = sorted(os.listdir(d))
    print(f'  {b}/{DATASET}/')
    for e in entries:
        p = f'{d}/{e}'
        sz = os.path.getsize(p) / (1024**3)
        kind = 'symlink' if os.path.islink(p) else 'file'
        print(f'    {e}  ({sz:.2f} GB, {kind})')

print(f'\nTotal time: {time.time()-t0:.0f}s')