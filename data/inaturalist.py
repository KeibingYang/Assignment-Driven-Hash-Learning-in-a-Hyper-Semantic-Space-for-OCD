import os
from copy import deepcopy
import numpy as np
from typing import Any, Tuple
from PIL import Image
from torchvision.datasets.vision import VisionDataset
import json
from config import inaturalist_root


class INaturalist_SUB(VisionDataset):
    def __init__(self, root, version='2018', subclassname='', transform=None, target_transform=None, download=False):
        super().__init__(root, transform=transform, target_transform=target_transform)

        self.version = version
        json_file = os.path.join(root, version, f'train{version}.json')
        if not os.path.exists(json_file):
            raise FileNotFoundError(f"Training annotation file not found: {json_file}")

        with open(json_file, 'r') as f:
            self.data = json.load(f)

        self._build_category_mapping()

        valid_super_categories = [
            'Actinopterygii', 'Amphibia', 'Animalia', 'Arachnida',
            'Aves', 'Chromista', 'Fungi', 'Insecta',
            'Mammalia', 'Mollusca', 'Plantae', 'Protozoa', 'Reptilia'
        ]
        if subclassname and subclassname not in valid_super_categories:
            raise ValueError(f"Invalid subclassname '{subclassname}'. Please provide one of {valid_super_categories}.")

        self._filter_dataset(subclassname)
        self.uq_idxs = np.arange(len(self.index))

    def _build_category_mapping(self):
        """Build category_id -> super_category mapping from JSON annotations."""
        self.category_to_super = {}

        for cat in self.data['categories']:
            cid = cat['id']
            if 'supercategory' in cat and cat['supercategory']:
                super_cat = cat['supercategory']
            else:
                name = cat['name']
                super_cat = name.split('/')[0] if '/' in name else name

            self.category_to_super[cid] = super_cat

    def _filter_dataset(self, subclassname):
        """Filter samples by supercategory and rebuild index."""
        filtered_index = []
        self.index_map = {}
        self.category_num = 0

        image_map = {img['id']: img['file_name'] for img in self.data['images']}

        for ann in self.data['annotations']:
            cat_id = ann['category_id']
            image_id = ann['image_id']

            if cat_id in self.category_to_super:
                super_cat = self.category_to_super[cat_id]
                if super_cat == subclassname:
                    if cat_id not in self.index_map:
                        self.index_map[cat_id] = self.category_num
                        self.category_num += 1

                    if image_id in image_map:
                        filename = image_map[image_id]
                        filtered_index.append((self.index_map[cat_id], filename))

        self.index = filtered_index
        self.reverse_index_map = {v: k for k, v in self.index_map.items()}

    def __getitem__(self, index: int) -> Tuple[Any, Any, int, int]:
        cat_id, fname = self.index[index]

        img_path = os.path.join(self.root, self.version, fname)
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Image file not found: {img_path}")

        img = Image.open(img_path)
        if img.mode != 'RGB':
            img = img.convert('RGB')

        target = cat_id

        if self.transform:
            img = self.transform(img)
        if self.target_transform:
            target = self.target_transform(target)

        uq = int(self.uq_idxs[index])
        return img, target, uq, uq

    def __len__(self) -> int:
        return len(self.index)


def subsample_instances(dataset, prop_indices_to_subsample=0.8):
    np.random.seed(0)
    subsample_indices = np.random.choice(range(len(dataset)), replace=False,
                                         size=(int(prop_indices_to_subsample * len(dataset)),))
    return subsample_indices


def subsample_dataset(dataset, idxs):
    if len(idxs) == 0:
        return dataset
    else:
        dataset.index = [dataset.index[i] for i in idxs]
        dataset.uq_idxs = dataset.uq_idxs[idxs]
        return dataset


def subsample_classes(dataset, include_classes=(0, 1, 8, 9)):
    class_indices = [index for index, _ in dataset.index]
    cls_idxs = [idx for idx, class_index in enumerate(class_indices) if class_index in include_classes]

    target_xform_dict = {}
    for i, k in enumerate(include_classes):
        target_xform_dict[k] = i

    if len(cls_idxs) == 0:
        return dataset

    dataset = subsample_dataset(dataset, cls_idxs)
    return dataset


def get_train_val_indices(train_dataset, val_split=0.2):
    targets = np.array([x for (x, _) in train_dataset.index])
    train_classes = np.unique(targets)

    train_idxs = []
    val_idxs = []
    for cls in train_classes:
        cls_idxs = np.where(targets == cls)[0]
        v_ = np.random.choice(cls_idxs, replace=False, size=((int(val_split * len(cls_idxs))),))
        t_ = [x for x in cls_idxs if x not in v_]
        train_idxs.extend(t_)
        val_idxs.extend(v_)

    return train_idxs, val_idxs


def get_inaturalist_datasets(train_transform,
                          test_transform,
                          subclassname='',
                          train_classes=(0, 1, 8, 9),
                          prop_train_labels=0.8,
                          split_train_val=False,
                          seed=0,
                          data_root=inaturalist_root):

    np.random.seed(seed)

    whole_training_set = INaturalist_SUB(root=inaturalist_root, subclassname=subclassname, transform=train_transform)

    if train_classes is None:
        available_classes = sorted(set([cls for cls, _ in whole_training_set.index]))
        train_classes = range(len(available_classes))

    train_dataset_labelled = subsample_classes(deepcopy(whole_training_set), include_classes=train_classes)
    subsample_indices = subsample_instances(train_dataset_labelled, prop_indices_to_subsample=prop_train_labels)
    train_dataset_labelled = subsample_dataset(train_dataset_labelled, subsample_indices)

    train_idxs, val_idxs = get_train_val_indices(train_dataset_labelled)
    train_dataset_labelled_split = subsample_dataset(deepcopy(train_dataset_labelled), train_idxs)
    val_dataset_labelled_split = subsample_dataset(deepcopy(train_dataset_labelled), val_idxs)
    val_dataset_labelled_split.transform = test_transform

    unlabelled_indices = set(whole_training_set.uq_idxs) - set(train_dataset_labelled.uq_idxs)
    train_dataset_unlabelled = subsample_dataset(deepcopy(whole_training_set), np.array(list(unlabelled_indices)))

    whole_test_dataset = INaturalist_SUB(root=data_root, subclassname=subclassname, transform=test_transform)
    test_dataset = subsample_classes(deepcopy(whole_test_dataset), include_classes=train_classes)

    train_dataset_labelled = train_dataset_labelled_split if split_train_val else train_dataset_labelled
    val_dataset_labelled = val_dataset_labelled_split if split_train_val else None

    return {
        'train_labelled': train_dataset_labelled,
        'test': test_dataset,
        'train_unlabelled': train_dataset_unlabelled,
        'val_labelled': val_dataset_labelled
    }
