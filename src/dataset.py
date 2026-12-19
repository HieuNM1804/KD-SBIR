import os
import hashlib
import re
import numpy as np
import torch
from torchvision import transforms
from PIL import Image
from src.data_config import UNSEEN_CLASSES

CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]


def sample_seed(global_seed, epoch, index):
    """Stable seed that does not depend on which DataLoader worker gets a sample."""
    key = f"{global_seed}:{epoch}:{index}".encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=8).digest()
    return int.from_bytes(digest, "little") & ((1 << 63) - 1)


class WorkerInvariantSampler(torch.utils.data.Sampler):
    """Shuffle by epoch and pass the epoch to Dataset.__getitem__."""

    def __init__(self, dataset, seed):
        self.dataset = dataset
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        epoch = self.epoch
        self.epoch += 1
        generator = torch.Generator().manual_seed(sample_seed(self.seed, epoch, -1))
        indices = torch.randperm(len(self.dataset), generator=generator).tolist()
        return iter((epoch, index) for index in indices)

    def __len__(self):
        return len(self.dataset)


def normal_transform(size=224):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
    ])


def image_paths(root, mode, category):
    # Some class folders also contain subdirectories such as _contact_sheets.
    directory = os.path.join(root, mode, category)
    if not os.path.isdir(directory):
        return []
    extensions = Image.registered_extensions()
    with os.scandir(directory) as entries:
        return sorted(e.path for e in entries if e.is_file() and not e.name.startswith(".")
                      and os.path.splitext(e.name)[1].lower() in extensions)


class TrainDataset(torch.utils.data.Dataset):
    def __init__(self, args):
        self.seed = args.seed
        self.max_size = args.max_size
        self.normal_transform = normal_transform(self.max_size)

        sketch_root = os.path.join(args.root, "sketch")
        excluded = set(UNSEEN_CLASSES[args.dataset]) | {".ipynb_checkpoints"}
        with os.scandir(sketch_root) as entries:
            self.all_categories = sorted(
                e.name for e in entries if e.is_dir() and e.name not in excluded
            )
        self.category_to_label = {
            category: label for label, category in enumerate(self.all_categories)
        }
        self.all_sketches_path = []
        self.all_photos_path = {}
        self.onehot = args.mode == "onehot"
        self.all_photo_paths = []
        self.photo_path_to_index = {}
        self.teacher_sketch_features = None
        self.teacher_photo_features = None

        for category in self.all_categories:
            sketch_paths = image_paths(args.root, "sketch", category)
            photo_paths = image_paths(args.root, "photo", category)
            if not sketch_paths or not photo_paths:
                raise ValueError(f"Missing sketches or photos for seen class {category!r}")
            self.all_sketches_path.extend(sketch_paths)
            self.all_photos_path[category] = photo_paths
            if self.onehot:
                continue
            for path in photo_paths:
                self.photo_path_to_index[path] = len(self.all_photo_paths)
                self.all_photo_paths.append(path)

    def set_teacher_features(self, sketch_features, photo_features):
        if len(sketch_features) != len(self.all_sketches_path):
            raise ValueError("Sketch feature cache has the wrong length.")
        if len(photo_features) != len(self.all_photo_paths):
            raise ValueError("Photo feature cache has the wrong length.")
        self.teacher_sketch_features = sketch_features
        self.teacher_photo_features = photo_features

    def __len__(self):
        return len(self.all_sketches_path)
        
    def __getitem__(self, sample_key):
        if isinstance(sample_key, tuple):
            epoch, index = sample_key
        else:
            epoch, index = 0, sample_key

        current_seed = sample_seed(self.seed, epoch, index)
        photo_rng = np.random.default_rng(current_seed)
        filepath = self.all_sketches_path[index]
        category = filepath.split(os.path.sep)[-2]

        photo_paths = self.all_photos_path[category]
        img_path = photo_paths[photo_rng.integers(len(photo_paths))]

        sk_data = load_image(filepath, self.max_size)
        img_data = load_image(img_path, self.max_size)
        sk_tensor = self.normal_transform(sk_data)
        img_tensor = self.normal_transform(img_data)

        if self.onehot:
            return img_tensor, sk_tensor, self.category_to_label[category]

        if self.teacher_sketch_features is None:
            teacher_sketch_feature = torch.empty(0)
            teacher_photo_feature = torch.empty(0)
        else:
            teacher_sketch_feature = self.teacher_sketch_features[index]
            teacher_photo_feature = self.teacher_photo_features[
                self.photo_path_to_index[img_path]
            ]

        return (
            img_tensor,
            sk_tensor,
            teacher_photo_feature,
            teacher_sketch_feature,
            self.category_to_label[category],
        )


class TeacherFeatureDataset(torch.utils.data.Dataset):
    def __init__(self, paths, max_size):
        self.paths = paths
        self.max_size = max_size
        self.transform = normal_transform(self.max_size)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = load_image(self.paths[index], self.max_size)
        return self.transform(image)


class ValidDataset(torch.utils.data.Dataset):
    def __init__(self, args, mode="photo"):
        super().__init__()
        self.max_size = args.max_size
        self.transform = normal_transform(self.max_size)
        self.unseen_classes = UNSEEN_CLASSES[args.dataset]

        unseen_paths = []
        for category in self.unseen_classes:
            unseen_paths.extend(image_paths(args.root, mode, category))

        self.paths = unseen_paths

    def __getitem__(self, index):
        filepath = self.paths[index]
        category = filepath.split(os.path.sep)[-2]

        image = load_image(filepath, self.max_size)
        image_tensor = self.transform(image)

        return image_tensor, self.unseen_classes.index(category)
    
    def __len__(self):
        return len(self.paths)


def canonical_category_name(category):
    """Normalize harmless dataset-specific spelling without merging concepts."""
    category = re.sub(r"\([^)]*\)", " ", category.lower())
    category = re.sub(r"[^a-z0-9]+", " ", category).strip()
    aliases = {
        "car sedan": "car",
        "tablelamp": "table lamp",
        "teddy bear": "teddy bear",
    }
    return aliases.get(category, category)


class CrossDatasetValidDataset(torch.utils.data.Dataset):
    """Sketch or photo evaluation subset for cross-dataset ZS-SBIR."""

    def __init__(self, root, classes, max_size, mode="photo"):
        super().__init__()
        if mode not in {"photo", "sketch"}:
            raise ValueError(f"Unknown validation modality: {mode}")
        if not classes:
            raise ValueError("Cross-dataset evaluation requires at least one class.")

        self.root = root
        self.classes = list(classes)
        self.max_size = max_size
        self.mode = mode
        self.transform = normal_transform(max_size)
        self.category_to_label = {
            category: index for index, category in enumerate(self.classes)
        }
        self.paths = []
        missing = []
        for category in self.classes:
            paths = image_paths(root, mode, category)
            if not paths:
                missing.append(category)
            self.paths.extend(paths)
        if missing:
            raise FileNotFoundError(
                f"Target {mode} categories have no files: " + ", ".join(missing)
            )

    def __getitem__(self, index):
        filepath = self.paths[index]
        category = filepath.split(os.path.sep)[-2]
        image = load_image(filepath, self.max_size)
        return self.transform(image), self.category_to_label[category]

    def __len__(self):
        return len(self.paths)


def load_image(path, _size):
    with Image.open(path) as image:
        return image.convert("RGB")
