from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent  # the folder above backend/
SEED = 42
IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

FABRICS = {
    "cotton_poly": "A", "linen_poly": "B", "denim_poly": "C", "velveteen_poly": "D",
    "polyester_poly": "E", "satin_core": "F", "chiffon_poly": "G", "nylon_core": "H",
    "jacquard_poly": "I", "oxford_core": "J", "polyester_coated_core": "K",
}
ALL_CATEGORIES = list(FABRICS)
CATEGORIES = ["cotton_poly", "denim_poly", "satin_core"]  # change this line to use other fabrics

# real defect classes of the dataset (folder id -> name). id 0 = normal.
REAL_DEFECT_CLASSES = {
    1: "skipped_stitch", 2: "broken_stitch", 3: "pinched_fabric", 4: "crooked_seam",
    5: "thread_sagging", 7: "stain_and_damage", 10: "overlapped_stitch",
}

SUPPORT_SIZES = {"full": None, "defects_20": 20, "defects_5": 5}
SETTINGS = list(SUPPORT_SIZES)

GROUP_DIRS = {
    "train_good": "train/good",
    "val_good": "val/good",
    "test_good": "test/good",
    "train_defect": "train/defect",
    "val_defect": "val/defect",
    "test_defect": "test/defect",
}

# which groups each dataset part is made of
PARTS = {
    "train": ["train_good"],
    "val": ["val_good", "val_defect"],
    "test": ["test_good", "test_defect"],
    "support": ["support_defect"],
    "train_with_support": ["train_good", "support_defect"],
}

# paths
RAW_DIR = PROJECT_DIR  # the dataset (dataset/ + splits/ or the .zip) is somewhere inside the project folder
DATA_DIR = PROJECT_DIR / "data"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
SPLITS_FILE = DATA_DIR / "splits.json"
INDEX_FILE = DATA_DIR / "index.csv"
INSPECTIONS_FILE = DATA_DIR / "inspections.csv"  # SIMULATED inspection log (make_inspections.py)
MANIFEST_FILE = DATA_DIR / "manifest.json"

# synthetic defects
DEFECT_TYPES = ["cutpaste", "blob", "scratch"]
SYNTHETIC_PER_TYPE = 100
