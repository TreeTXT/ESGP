"""Local paths. Edit this file or set the corresponding environment variables."""
import os

_ROOT = os.path.dirname(os.path.abspath(__file__))

config = {
    'workspace_path': os.environ.get('ESGP_WORKSPACE', _ROOT),
    'visualization_path': os.environ.get('ESGP_VIS', os.path.join(_ROOT, 'visualization')),
    'checkpoint_path': os.environ.get('ESGP_CKPT', os.path.join(_ROOT, 'checkpoints')),
    # PASCAL-5i: folder containing JPEGImages/ and SegmentationClassAug/
    'pascal_path': os.environ.get('ESGP_PASCAL', '/path/to/VOCdevkit/VOC2012'),
    # COCO-20i: folder containing images/ (train2014/, val2014/) and annotations/ (train2014/, val2014/)
    'coco_path': os.environ.get('ESGP_COCO', '/path/to/COCO2014'),
}
