"""
This code file builds patient-level 70/15/15 splits for the PhysioNet 2019, NIH ChestX-ray14, and PTB-XL datasets.
We do so by writing a <name>_patients.csv file indicating the split assignments for each dataset, with columns: patient_id, [source_set,] split. 
The split assignment csv file is saved in /scratch/mma9138/MAGMA/dataset_splits/_split_assignments/.
"""

import os
import numpy as np
import pandas as pd

ASSIGN = '/scratch/mma9138/MAGMA/dataset_splits/_split_assignments'
os.makedirs(ASSIGN, exist_ok=True)

SEED = 42
TRAIN, VAL, TEST = 0.70, 0.15, 0.15

#patient-level deterministic split
def split_70_15_15(ids, seed=SEED):
    arr = np.array(sorted(set(ids)))
    rng = np.random.default_rng(seed)
    shuffled = arr[rng.permutation(len(arr))]
    n = len(shuffled)
    n_train = int(round(n * TRAIN))
    n_val = int(round(n * VAL))
    n_test = n - n_train - n_val   # remainder absorbs rounding
    a = {}
    for x in shuffled[:n_train]:           a[x] = 'train'
    for x in shuffled[n_train:n_train+n_val]: a[x] = 'val'
    for x in shuffled[n_train+n_val:]:     a[x] = 'test'
    return a, (n_train, n_val, n_test)


# ============================================================
#  PhysioNet 2019 Sepsis Challenge
# ============================================================
print('=' * 60)
print('PhysioNet 2019 Sepsis Challenge')
print('=' * 60)

SETA = '/scratch/mma9138/MAGMA/data/training/training_setA'
SETB = '/scratch/mma9138/MAGMA/data/training/training_setB'

records = []
for setname, setdir in [('A', SETA), ('B', SETB)]:
    for fn in sorted(os.listdir(setdir)):
        if fn.endswith('.psv'):
            records.append((fn[:-4], setname))    # 'p000001', 'A'
df_p = pd.DataFrame(records, columns=['patient_id', 'source_set'])
assert df_p['patient_id'].is_unique, 'patient_id collision between sets!'
print(f"Total patients: {len(df_p):,} "
      f"(setA={int((df_p.source_set=='A').sum()):,}, "
      f"setB={int((df_p.source_set=='B').sum()):,})")

assignment, (ntr, nva, nte) = split_70_15_15(df_p['patient_id'].tolist())
df_p['split'] = df_p['patient_id'].map(assignment)
print(f'Split: train={ntr:,}  val={nva:,}  test={nte:,}')
print('source_set × split (verifying both hospitals contribute to each split):')
print(df_p.groupby(['source_set', 'split']).size().unstack(fill_value=0))
df_p.sort_values('patient_id').to_csv(
    f'{ASSIGN}/physionet2019_patients.csv', index=False)
print(f'Saved -> {ASSIGN}/physionet2019_patients.csv')

# ============================================================
#  ChestX-ray14 (NIH)
# ============================================================
print('\n' + '=' * 60)
print('ChestX-ray14 (NIH)')
print('=' * 60)

NIH = '/scratch/fs999/shamoutlab/data/nih_chest_xrays/Data_Entry_2017.csv'
nih = pd.read_csv(NIH)
unique_pids = nih['Patient ID'].unique()
print(f'Total patients: {len(unique_pids):,},  total images: {len(nih):,}')

assignment, (ntr, nva, nte) = split_70_15_15(unique_pids.tolist())
df_n = pd.DataFrame({'patient_id': sorted(assignment.keys())})
df_n['split'] = df_n['patient_id'].map(assignment)
print(f'Split (patient-level): train={ntr:,}  val={nva:,}  test={nte:,}')

nih['split'] = nih['Patient ID'].map(assignment)
print('Image-level distribution per split:')
print(nih.groupby('split').agg(
    images=('Image Index', 'count'),
    patients=('Patient ID', 'nunique'),
    pct_no_finding=('Finding Labels',
                    lambda x: (x == 'No Finding').mean()),
    pct_pneumonia=('Finding Labels',
                   lambda x: x.str.contains('Pneumonia').mean()),
    pct_cardiomegaly=('Finding Labels',
                      lambda x: x.str.contains('Cardiomegaly').mean()),
).round(4))
df_n.to_csv(f'{ASSIGN}/chestxray14_patients.csv', index=False)
print(f'Saved -> {ASSIGN}/chestxray14_patients.csv')


# ============================================================
#  PTB-XL
# ============================================================
print('\n' + '=' * 60)
print('PTB-XL')
print('=' * 60)

PTBXL = ('/scratch/mma9138/MAGMA/baseline_testing/ptbxl/'
         'physionet.org/files/ptb-xl/1.0.3/ptbxl_database.csv')
ptbxl = pd.read_csv(PTBXL)
ptbxl['patient_id'] = ptbxl['patient_id'].astype('int64')
unique_pids = ptbxl['patient_id'].unique()
print(f'Total patients: {len(unique_pids):,},  total ECG records: {len(ptbxl):,}')

assignment, (ntr, nva, nte) = split_70_15_15(unique_pids.tolist())
df_pt = pd.DataFrame({'patient_id': sorted(assignment.keys())})
df_pt['split'] = df_pt['patient_id'].map(assignment)
print(f'Split (patient-level): train={ntr:,}  val={nva:,}  test={nte:,}')

ptbxl['split'] = ptbxl['patient_id'].map(assignment)
print('ECG-level distribution per split:')
print(ptbxl.groupby('split').agg(
    ecgs=('ecg_id', 'count'),
    patients=('patient_id', 'nunique'),
    pct_norm=('scp_codes',
              lambda x: x.astype(str).str.contains("'NORM'").mean()),
).round(4))
df_pt.to_csv(f'{ASSIGN}/ptbxl_patients.csv', index=False)
print(f'Saved -> {ASSIGN}/ptbxl_patients.csv')

print('\nDone.')