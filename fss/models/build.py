"""Builds the full few-shot segmentation network used in the paper."""
import torch
import torch.nn as nn
import torchvision as tv

from fss.models.modules import FSSModel, FSSLearner, ImageEncoder, AnnoEncoder, DFN, RRB, CAB
from fss.models.esgp import ESGPLayer, DGPLayer

# Inducing points are sampled by nearest-neighbour downsampling of the support features.
# s32 (layer4) uses all support points, s16 (layer3) every second point in each direction.
DEFAULT_STRIDES = {'s32': 1, 's16': 2}


def build_backbone(name, pretrained=True):
    if name == 'resnet50':
        return tv.models.resnet50(weights='IMAGENET1K_V1' if pretrained else None)
    if name == 'resnet101':
        return tv.models.resnet101(weights='IMAGENET1K_V1' if pretrained else None)
    raise ValueError(f"Unknown backbone {name}")


def build_model(backbone='resnet50', gp='esgp', levels=('s32', 's16'), strides=None,
                covar_size=5, covariance_output_mode='concatenate variance', pretrained=True,
                bg_fg_weight=(1.0, 4.0), **gp_kwargs):
    """
    Args:
        backbone: 'resnet50' or 'resnet101'.
        gp: 'esgp' (ours) or 'dgp' (DGPNet baseline).
        levels: feature levels that get a GP layer (Table 8: ('s16',), ('s32',) or both).
        strides: dict level -> stride of the inducing point downsampling. Use {'s32': 1, 's16': 1}
                 for "ESGP w/o sampling" (Table 5).
        gp_kwargs: forwarded to ESGPLayer (num_bases, kernel, learn_weight_space, ...).
    """
    strides = {**DEFAULT_STRIDES, **(strides or {})}
    gp_out_dim = 64 + (covar_size ** 2 if covariance_output_mode == 'concatenate variance' else 0)

    def make_gp(level):
        if gp == 'esgp':
            return ESGPLayer(feature_dim=512, output_dim=64, stride=strides[level], covar_size=covar_size,
                             covariance_output_mode=covariance_output_mode, **gp_kwargs)
        if gp == 'dgp':
            return DGPLayer(stride=strides[level], covar_size=covar_size,
                            covariance_output_mode=covariance_output_mode)
        raise ValueError(f"Unknown GP layer {gp}")

    image_encoder = ImageEncoder(
        resnet=build_backbone(backbone, pretrained),
        terminal_module_dict=nn.ModuleDict({
            's32': nn.Conv2d(2048, 512, 1, 1, 0),
            's16': nn.Conv2d(1024, 512, 1, 1, 0),
        }),
        freeze_bn=True,
    )
    anno_encoder = AnnoEncoder(input_dim=1, init_dim=16, res_dims=[32, 64, 64], out_dims=[32, 64, 64],
                               use_bn=True, use_terminal_bn=True)
    upsampler = DFN(
        internal_dim=256,
        feat_input_modules=nn.ModuleDict({'s8': nn.Identity(), 's4': nn.Identity()}),
        pred_input_modules=nn.ModuleDict({level: nn.Identity() for level in levels}),
        rrb_d_dict=nn.ModuleDict({
            's32': RRB(gp_out_dim, 256),
            's16': RRB(gp_out_dim, 256),
            's8': RRB(512, 256),
            's4': RRB(256, 256),
        }),
        cab_dict=nn.ModuleDict({key: CAB(2 * 256, 256) for key in ['s32', 's16', 's8', 's4']}),
        rrb_u_dict=nn.ModuleDict({key: RRB(256, 256) for key in ['s32', 's16', 's8', 's4']}),
        terminal_module=nn.Conv2d(256, 2, 1, 1, 0),
    )
    learner = FSSLearner(
        image_encoder=image_encoder,
        anno_encoder=anno_encoder,
        model_dict=nn.ModuleDict({level: make_gp(level) for level in levels}),
        upsampler=upsampler,
    )
    loss = nn.CrossEntropyLoss(weight=torch.tensor(bg_fg_weight), ignore_index=255)
    return FSSModel(learner, loss=loss)
