"""YOLOX experiment: the ten aerial classes at 1280 px, fine-tuned from COCO.

Environment: AERIAL_SIZE (s or m), AERIAL_COCO (the yolo2coco.py folder),
AERIAL_EPOCHS (default 60), AERIAL_MAX_LABELS (default 1000),
AERIAL_OUTPUT (where checkpoints go).
"""
import json
import os

import yolox.data.data_augment as _aug
from yolox.exp import Exp as BaseExp

# YOLOX keeps at most 50 boxes per image (120 after mosaic) and drops the
# rest without a word. A car park seen from above has hundreds of cars, and
# a dropped box is taught as background, so the cap is raised for both.
_MAX_LABELS = int(os.environ.get("AERIAL_MAX_LABELS", "1000"))
_orig_init = _aug.TrainTransform.__init__


def _init(self, max_labels=50, flip_prob=0.5, hsv_prob=1.0):
    _orig_init(self, max_labels=max(max_labels, _MAX_LABELS), flip_prob=flip_prob, hsv_prob=hsv_prob)


_aug.TrainTransform.__init__ = _init


class Exp(BaseExp):
    def __init__(self):
        super().__init__()
        size = os.environ.get("AERIAL_SIZE", "m")
        self.depth, self.width = {"s": (0.33, 0.50), "m": (0.67, 0.75)}[size]
        task = os.environ.get("YX_TASK", "aerial")
        self.exp_name = f"{task}_yolox_{size}_1280"
        self.data_dir = os.environ["AERIAL_COCO"]
        with open(os.path.join(self.data_dir, "annotations", "train.json")) as f:
            self.num_classes = len(json.load(f)["categories"])
        self.output_dir = os.environ.get("AERIAL_OUTPUT", "./YOLOX_outputs")
        self.train_ann, self.val_ann, self.test_ann = "train.json", "val.json", "test.json"
        self.input_size = self.test_size = (1280, 1280)
        self.multiscale_range = 3          # 1184-1376 px during training
        self.max_epoch = int(os.environ.get("AERIAL_EPOCHS", "60"))
        self.no_aug_epochs = 10
        self.warmup_epochs = 2
        # Mosaic on, mixup off: mixup blends two scenes and the small
        # objects (a swimmer is often under 20 px) fade into the other one.
        self.enable_mixup, self.mixup_prob = False, 0.0
        self.eval_interval = 5
        # One checkpoint per evaluated epoch filled the 19 GB disk in job 077;
        # best, last and latest are all a run needs.
        self.save_history_ckpt = False
        self.data_num_workers = 12
        self.test_conf, self.nmsthre = 0.001, 0.65
