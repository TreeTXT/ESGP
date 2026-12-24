"""Train and evaluate ESGP on PASCAL-5i / COCO-20i.

Examples:
    python main.py --dataset pascal --shot 1 --backbone resnet50 --fold 0 --train --test
    python main.py --dataset coco   --shot 5 --backbone resnet101 --fold 2 --test --checkpoint path/to/ckpt.pth.tar
"""
import argparse
import os
import random

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, RandomSampler

from local_config import config
from fss.models.build import build_model
import fss.datasets.pascal as pascal
import fss.datasets.coco as coco
from fss.datasets.transform import Compose, Normalize, Resize, ToTensor, RandomHorizontalFlip
from fss.trainers.fss_trainer import FSSTrainer
from fss.evaluation.fss_evaluator import FSSEvaluator

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Settings used for the experiments in the paper. One epoch = 8000 episodes, i.e. 1000 iterations
# with a batch of 8 episodes -> 20k iterations on PASCAL-5i and 40k iterations on COCO-20i.
DATASET_SETTINGS = {
    'pascal': dict(train_size=384, test_size=448, num_epochs=20, lr_drop_epoch=10, test_episodes=5000),
    'coco': dict(train_size=512, test_size=512, num_epochs=40, lr_drop_epoch=31, test_episodes=20000),
}


def get_args():
    parser = argparse.ArgumentParser(description="ESGP: Efficient Sampling-based Gaussian Processes for FSS")
    parser.add_argument("--dataset", choices=['pascal', 'coco'], default='pascal')
    parser.add_argument("--fold", type=int, default=0, choices=[0, 1, 2, 3])
    parser.add_argument("--shot", type=int, default=1, help="number of support images during training")
    parser.add_argument("--test_shot", type=int, default=None, help="support images at test time (default: --shot)")
    parser.add_argument("--backbone", choices=['resnet50', 'resnet101'], default='resnet50')
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--checkpoint", type=str, default=None, help="checkpoint to load before train/test")
    parser.add_argument("--resume", action="store_true", help="resume from the latest checkpoint of this run")
    parser.add_argument("--train_batch", type=int, default=8)
    parser.add_argument("--val_batch", type=int, default=8)
    parser.add_argument("--test_batch", type=int, default=1)
    parser.add_argument("--train_episodes", type=int, default=8000, help="episodes per epoch")
    parser.add_argument("--val_episodes", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--backbone_lr", type=float, default=1e-6)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", type=str, default=None, help="run name used for checkpoints / visualizations")
    parser.add_argument("--epochs", type=int, default=None, help="override the number of epochs (debugging)")
    parser.add_argument("--test_episodes", type=int, default=None, help="override the number of test episodes")
    parser.add_argument("--no_pretrained", action="store_true", help="do not load ImageNet weights (debugging)")
    # GP layer (defaults = ESGP in the paper)
    parser.add_argument("--gp", choices=['esgp', 'dgp'], default='esgp', help="'dgp' = DGPNet baseline")
    parser.add_argument("--num_bases", type=int, default=128, help="number of RFF bases l")
    parser.add_argument("--kernel", choices=['rbf', 'laplace', 'linear'], default='rbf')
    parser.add_argument("--dkl_weight", type=float, default=1e-3, help="beta of the DKL loss, 0 disables it")
    parser.add_argument("--fix_weight_space", action="store_true", help="ablation: no DKL-W")
    parser.add_argument("--fix_function_space", action="store_true", help="ablation: no DKL-F")
    parser.add_argument("--no_weight_space", action="store_true", help="ablation: function space only")
    parser.add_argument("--no_function_space", action="store_true", help="ablation: weight space only")
    parser.add_argument("--no_sampling", action="store_true", help="use all support points as inducing points")
    parser.add_argument("--levels", nargs='+', default=['s32', 's16'], choices=['s32', 's16'])
    args = parser.parse_args()
    if args.test_shot is None:
        args.test_shot = args.shot
    if args.name is None:
        args.name = f"{args.gp}_{args.shot}shot_{args.dataset}_{args.backbone}_fold{args.fold}_seed{args.seed}"
    return args


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def transforms(size, train):
    t = [RandomHorizontalFlip()] if train else []
    return Compose(t + [Resize((size, size)), ToTensor(), Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)])


def make_dataset(args, split, shot, mode, size, train_aug=False):
    if args.dataset == 'pascal':
        return pascal.DatasetPASCAL(
            datapath=config['pascal_path'], fold=args.fold, transform=transforms(size, train_aug),
            split=split, shot=shot, mode=mode,
            data_list_path=os.path.join(config['workspace_path'], 'data_splits', 'pascal'))
    return coco.DatasetCOCO(
        datapath=config['coco_path'], fold=args.fold, transform=transforms(size, train_aug),
        split=split, shot=shot, mode=mode,
        data_list_path=os.path.join(config['workspace_path'], 'data_splits', 'coco'),
        class_balance=(mode == 'evaluation'))


def train(args, model, device):
    s = dict(DATASET_SETTINGS[args.dataset])
    if args.epochs is not None:
        s['num_epochs'] = args.epochs
    training_data = make_dataset(args, 'train', args.shot, 'training', s['train_size'], train_aug=True)
    validation_data = make_dataset(args, 'val', args.shot, 'training', s['train_size'])
    training_loader = DataLoader(
        training_data, batch_size=args.train_batch, num_workers=args.num_workers,
        sampler=RandomSampler(training_data, num_samples=args.train_episodes, replacement=True))
    validation_loader = DataLoader(
        validation_data, batch_size=args.val_batch, num_workers=args.num_workers,
        sampler=RandomSampler(validation_data, num_samples=args.val_episodes, replacement=True))

    # The backbone is fine-tuned with a lower learning rate; the 1x1 projections count as new layers.
    # (Lists in a fixed order, so that optimizer states can be restored when resuming.)
    image_encoder = model.learner.image_encoder
    bb_ids = {id(p) for p in image_encoder.parameters()} - {id(p) for p in image_encoder.terminal_module_dict.parameters()}
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW([
        {'params': [p for p in params if id(p) not in bb_ids]},
        {'params': [p for p in params if id(p) in bb_ids], 'lr': args.backbone_lr},
    ], lr=args.lr, weight_decay=args.weight_decay)
    lr_sched = optim.lr_scheduler.LambdaLR(optimizer, lambda n: 1.0 if n < s['lr_drop_epoch'] else 0.1)

    trainer = FSSTrainer(
        model=model, optimizer=optimizer, lr_sched=lr_sched,
        train_loader=training_loader, val_loaders=[validation_loader],
        checkpoint_path=config['checkpoint_path'], visualization_path=config['visualization_path'],
        save_name=args.name, device=device, checkpoint_epochs=[s['num_epochs']],
        print_interval=100, visualization_epochs=[2, s['num_epochs']],
    )
    if args.resume:
        trainer.load_checkpoint()
    trainer.train(s['num_epochs'])


def test(args, model, device):
    s = dict(DATASET_SETTINGS[args.dataset])
    if args.test_episodes is not None:
        s['test_episodes'] = args.test_episodes
    data = make_dataset(args, 'val', args.test_shot, 'evaluation', s['test_size'])
    if args.dataset == 'pascal':
        sampler = pascal.SequentialSampler(data, s['test_episodes'])
    else:
        sampler = RandomSampler(data, replacement=True, num_samples=s['test_episodes'])
    loader = DataLoader(data, sampler=sampler, batch_size=args.test_batch, num_workers=args.num_workers)
    evaluator = FSSEvaluator(
        visualization_path=os.path.join(config['visualization_path'], f"{args.name}_test{args.test_shot}shot"),
        device=device)
    return evaluator.evaluate(model, loader, evaluation_identifier=args.name)


def main():
    args = get_args()
    print(args)
    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for key in ['visualization_path', 'checkpoint_path']:
        os.makedirs(config[key], exist_ok=True)

    model = build_model(
        backbone=args.backbone, gp=args.gp, levels=tuple(args.levels), pretrained=not args.no_pretrained,
        strides={'s32': 1, 's16': 1} if args.no_sampling else None,
        **({} if args.gp == 'dgp' else dict(
            num_bases=args.num_bases, kernel=args.kernel, dkl_weight=args.dkl_weight,
            learn_weight_space=not args.fix_weight_space, learn_function_space=not args.fix_function_space,
            use_weight_space=not args.no_weight_space, use_function_space=not args.no_function_space)),
    )
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        missing, unexpected = model.load_state_dict(state.get('net', state), strict=False)
        print(f"Loaded {args.checkpoint}\n  missing keys: {missing}\n  unexpected keys: {unexpected}")
    model.to(device)

    if args.train:
        train(args, model, device)
    if args.test:
        test(args, model, device)
    if not (args.train or args.test):
        print("Nothing to do, pass --train and/or --test.")


if __name__ == '__main__':
    main()
