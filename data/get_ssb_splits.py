import pickle
import os

from config import osr_split_dir

ssb_splits_dir = osr_split_dir
os.makedirs(ssb_splits_dir, exist_ok=True)

pets_splits = {
    'known_classes': list(range(19)),
    'unknown_classes': {
        'Hard': list(range(19, 25)),
        'Medium': list(range(25, 31)),
        'Easy': list(range(31, 37))
    }
}

pets_pkl_path = os.path.join(ssb_splits_dir, 'pets_osr_splits.pkl')
with open(pets_pkl_path, 'wb') as f:
    pickle.dump(pets_splits, f)

print(f"Created {pets_pkl_path}")
