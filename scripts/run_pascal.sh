#!/bin/bash
# All PASCAL-5i experiments of Table 1 (4 folds x {1,5}-shot x {ResNet-50, ResNet-101}).
set -e
cd "$(dirname "$0")/.."
for backbone in resnet50 resnet101; do
  for shot in 1 5; do
    for fold in 0 1 2 3; do
      python main.py --dataset pascal --shot $shot --backbone $backbone --fold $fold --train --test
    done
  done
done
