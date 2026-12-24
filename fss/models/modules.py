"""Network components shared by ESGP and the DGPNet baseline.

DFN code (CAB, RRB, DFN) adapted from https://github.com/lxtGH/dfn_seg.git
ImageEncoder adapted from torchvision resnet.
FSSLearner / FSSModel adapted from DGPNet (https://github.com/joakimjohnander/dgpnet).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def psd_safe_cholesky(A, jitter=1e-8, max_tries=7):
    """Cholesky decomposition of A. If A is only p.s.d., increasing jitter is added to the diagonal."""
    try:
        return torch.linalg.cholesky(A)
    except RuntimeError as e:
        if torch.isnan(A).any():
            raise ValueError(f"cholesky: {torch.isnan(A).sum().item()} of {A.numel()} elements of the "
                             f"{tuple(A.shape)} tensor are NaN.") from e
        Aprime = A.clone()
        jitter_prev = 0.
        for i in range(max_tries):
            jitter_new = jitter * (10 ** i)
            Aprime.diagonal(dim1=-2, dim2=-1).add_(jitter_new - jitter_prev)
            jitter_prev = jitter_new
            L, info = torch.linalg.cholesky_ex(Aprime)
            if not torch.any(info):
                return L
        # Last resort: shift the spectrum so that the smallest eigenvalue becomes positive.
        min_eig = torch.linalg.eigvalsh(A).min(dim=-1).values.clamp(max=0.)
        shift = (-min_eig + jitter * (10 ** max_tries))[..., None]
        eye = torch.eye(A.shape[-1], device=A.device, dtype=A.dtype)
        return torch.linalg.cholesky(A + shift[..., None] * eye)


def tri_solve(L, b, lower=True):
    """Solves L x = b for triangular L."""
    return torch.linalg.solve_triangular(L, b, upper=not lower)


def get_covar_neighbours(v_q, K):
    """Converts a covariance of shape (B, H, W, H, W) to (B, H, W, K**2), i.e. the covariance between
    each point and the points in a K x K neighbourhood around it."""
    B, H, W, _, _ = v_q.shape
    v_q = F.pad(v_q, 4 * (K // 2,))
    r = torch.arange(-(K // 2), K // 2 + 1)
    delta = torch.stack(torch.meshgrid(r, r, indexing='ij'), dim=-1)
    positions = torch.stack(torch.meshgrid(torch.arange(K // 2, H + K // 2),
                                           torch.arange(K // 2, W + K // 2), indexing='ij'), dim=-1)
    neighbours = positions[:, :, None, None, :] + delta[None, :, :]
    points = torch.arange(H * W)[:, None].expand(H * W, K ** 2)
    v_q = v_q.reshape(B, H * W, H + K - 1, W + K - 1)
    return v_q[:, points.flatten(), neighbours[..., 0].flatten(), neighbours[..., 1].flatten()].reshape(B, H, W, K ** 2)


# --------------------------------------------------------------------------------------------------
# Decoder (Discriminative Feature Network)
# --------------------------------------------------------------------------------------------------
class CAB(nn.Module):
    def __init__(self, in_channels, out_channels, use_silu=False):
        super().__init__()
        self.global_pooling = nn.AdaptiveAvgPool2d(1)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
        self.relu = nn.SiLU() if use_silu else nn.ReLU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=1, stride=1, padding=0)
        self.sigmod = nn.Sigmoid()

    def forward(self, x):
        x1, x2 = x
        x = torch.cat([x1, x2], dim=1)
        x = self.global_pooling(x)
        x = self.conv1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.sigmod(x)
        return x * x2 + x1


class RRB(nn.Module):
    def __init__(self, in_channels, out_channels, use_silu=False):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.relu = nn.SiLU() if use_silu else nn.ReLU()
        self.bn = nn.BatchNorm2d(out_channels)
        self.conv3 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        x = self.conv1(x)
        res = self.conv2(x)
        res = self.bn(res)
        res = self.relu(res)
        res = self.conv3(res)
        return self.relu(x + res)


class DFN(nn.Module):
    """Decoder that fuses multi-scale GP outputs with shallow image features."""

    def __init__(self, internal_dim, feat_input_modules, pred_input_modules,
                 rrb_d_dict, cab_dict, rrb_u_dict, terminal_module=None,
                 internal_upsample_mode='nearest', terminal_upsample_mode='bilinear'):
        super().__init__()
        self.internal_dim = internal_dim
        self.feat_input_modules = feat_input_modules
        self.pred_input_modules = pred_input_modules
        self.rrb_d = rrb_d_dict
        self.cab = cab_dict
        self.rrb_u = rrb_u_dict
        self.terminal_module = terminal_module if terminal_module is not None else nn.Identity()
        self.internal_upsample_mode = internal_upsample_mode
        self.terminal_upsample_mode = terminal_upsample_mode

    def forward(self, anno_enc_preds, feats):
        B, N, _, H32, W32 = feats['s32'].size()
        H = {f's{scale}': H32 * 32 // scale for scale in [32, 16, 8, 4, 1]}
        W = {f's{scale}': W32 * 32 // scale for scale in [32, 16, 8, 4, 1]}
        device = feats['s32'].device

        input_feats = {key: module(feats[key].view(B * N, *feats[key].size()[2:]))
                       for key, module in self.feat_input_modules.items()}
        input_preds = {key: module(anno_enc_preds[key].view(B * N, *anno_enc_preds[key].size()[2:]))
                       for key, module in self.pred_input_modules.items()}
        out = torch.zeros((B * N, self.internal_dim, H32, W32), device=device)
        for key in ['s32', 's16', 's8', 's4']:
            if key in input_feats and key in input_preds:
                new_stuff = torch.cat([input_feats[key], input_preds[key]], dim=1)
            elif key in input_feats:
                new_stuff = input_feats[key]
            elif key in input_preds:
                new_stuff = input_preds[key]
            else:
                continue
            new_stuff = self.rrb_d[key](new_stuff)
            if out.size()[2:] != (H[key], W[key]):
                out = F.interpolate(out, size=(H[key], W[key]), mode=self.internal_upsample_mode,
                                    align_corners=False if self.internal_upsample_mode == 'bilinear' else None)
            out = self.cab[key]([out, new_stuff])
            out = self.rrb_u[key](out)

        out = self.terminal_module(out)
        out = F.interpolate(out, size=(H['s1'], W['s1']), mode=self.terminal_upsample_mode, align_corners=False)
        return out.view(B, N, -1, H['s1'], W['s1'])


# --------------------------------------------------------------------------------------------------
# Encoders
# --------------------------------------------------------------------------------------------------
class ImageEncoder(nn.Module):
    """ResNet image encoder Psi. Returns a dict of multi-level features of shape (B, N, D, H/s, W/s)."""

    def __init__(self, resnet, terminal_module_dict, freeze_bn=False):
        super().__init__()
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.freeze_bn = freeze_bn
        self.terminal_module_dict = terminal_module_dict

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_bn:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self

    def forward(self, x):
        B, N, _, H, W = x.size()
        x = rearrange(x, "b n c h w -> (b n) c h w")
        feats = {}
        x = self.relu(self.bn1(self.conv1(x)))
        feats['s2'] = x
        x = self.layer1(self.maxpool(x))
        feats['s4'] = x
        x = self.layer2(x)
        feats['s8'] = x
        x = self.layer3(x)
        feats['s16'] = x
        x = self.layer4(x)
        feats['s32'] = x
        for name, layer in self.terminal_module_dict.items():
            feats[name] = layer(feats[name])
        return {key: val.view(B, N, -1, H // int(key[1:]), W // int(key[1:])) for key, val in feats.items()}


def conv_block(in_planes, out_planes, kernel_size=3, stride=1, padding=1, dilation=1, bias=True,
               batch_norm=True, relu=True):
    layers = [nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride,
                        padding=padding, dilation=dilation, bias=bias)]
    if batch_norm:
        layers.append(nn.BatchNorm2d(out_planes))
    if relu:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class BasicBlock(nn.Module):
    expansion = 1

    @staticmethod
    def conv3x3(in_planes, out_planes, stride=1, dilation=1):
        return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                         padding=dilation, bias=False, dilation=dilation)

    def __init__(self, inplanes, planes, stride=1, downsample=None, dilation=1, use_bn=True):
        super().__init__()
        self.use_bn = use_bn
        self.conv1 = BasicBlock.conv3x3(inplanes, planes, stride, dilation=dilation)
        if use_bn:
            self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = BasicBlock.conv3x3(planes, planes, dilation=dilation)
        if use_bn:
            self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        if self.use_bn:
            out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        if self.use_bn:
            out = self.bn2(out)
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        return self.relu(out)


class AnnoEncoder(nn.Module):
    """Light-weight mask encoder Upsilon. Maps masks (B, N, C+1, H, W) to dicts of (B, N, C', H/s, W/s)."""

    def __init__(self, input_dim, init_dim, res_dims, out_dims, use_bn=True, use_terminal_bn=True):
        super().__init__()
        self.conv_block = conv_block(input_dim, init_dim, kernel_size=3, stride=2, padding=1, batch_norm=use_bn)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        ds1 = nn.Conv2d(init_dim, res_dims[0], kernel_size=3, padding=1, stride=2)
        self.res1 = BasicBlock(init_dim, res_dims[0], stride=2, downsample=ds1, use_bn=use_bn)
        ds2 = nn.Conv2d(res_dims[0], res_dims[1], kernel_size=3, padding=1, stride=2)
        self.res2 = BasicBlock(res_dims[0], res_dims[1], stride=2, downsample=ds2, use_bn=use_bn)
        ds3 = nn.Conv2d(res_dims[1], res_dims[2], kernel_size=3, padding=1, stride=2)
        self.res3 = BasicBlock(res_dims[1], res_dims[2], stride=2, downsample=ds3, use_bn=use_bn)

        self.label_pred1 = conv_block(res_dims[0], out_dims[0], batch_norm=use_terminal_bn)
        self.label_pred2 = conv_block(res_dims[1], out_dims[1], batch_norm=use_terminal_bn)
        self.label_pred3 = conv_block(res_dims[2], out_dims[2], batch_norm=use_terminal_bn)
        self.res_dims = res_dims

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def forward(self, y):
        assert y.dim() == 5
        B, N, Cp1, H, W = y.size()
        y = y.reshape(B * N, Cp1, H, W)[:, 1:]  # drop background channel
        y = self.pool(self.conv_block(y))       # (B*N, _, H/4, W/4)
        y8 = self.res1(y)                       # (B*N, _, H/8, W/8)
        y16 = self.res2(y8)                     # (B*N, _, H/16, W/16)
        y32 = self.res3(y16)                    # (B*N, _, H/32, W/32)
        return {
            's8': self.label_pred1(y8).view(B, N, -1, H // 8, W // 8),
            's16': self.label_pred2(y16).view(B, N, -1, H // 16, W // 16),
            's32': self.label_pred3(y32).view(B, N, -1, H // 32, W // 32),
        }


# --------------------------------------------------------------------------------------------------
# Few-shot learner and model wrapper
# --------------------------------------------------------------------------------------------------
class FSSLearner(nn.Module):
    """Encodes support/query images and masks and applies one GP layer per feature level."""

    def __init__(self, image_encoder, anno_encoder, model_dict, upsampler):
        super().__init__()
        self.image_encoder = image_encoder
        self.anno_encoder = anno_encoder
        self.model_dict = model_dict
        self.upsampler = upsampler

    def learn(self, images, segmaps):
        """Conditions the GP layers on the support set. Returns a dict with one 'online model' per level."""
        encoded_images = self.image_encoder(images)
        encoded_segmentations = self.anno_encoder(segmaps)
        return {key: model.learn(encoded_images[key], encoded_segmentations[key])
                for key, model in self.model_dict.items()}

    def forward(self, images, segmaps, online_model):
        """Predicts query segmentation scores (B, Q, 2, H, W) and returns the summed DKL loss."""
        encoded_images = self.image_encoder(images)
        if segmaps is not None:
            # The query masks are not used by the GP layers. The call is kept so that the BatchNorm
            # statistics of the mask encoder are updated exactly as in the experiments of the paper.
            self.anno_encoder(segmaps)
        predicted_encodings = {}
        dkl_loss = 0
        for key, model in self.model_dict.items():
            predicted_encodings[key], loss = model(encoded_images[key], online_model[key])
            dkl_loss = dkl_loss + loss
        segscores = self.upsampler(predicted_encodings, encoded_images)
        return segscores, dkl_loss


class FSSModel(nn.Module):
    """Episode-level wrapper: support set -> GP posterior -> query prediction (+ losses)."""

    def __init__(self, learner, loss=None):
        super().__init__()
        self.learner = learner
        self.loss = loss if loss is not None else nn.CrossEntropyLoss(ignore_index=255)
        self.calculate_losses = True

    @staticmethod
    def get_loss_idfs():
        return ['query seg CE', 'query seg iou']

    def get_losses(self, segscores, segs, segannos, classes, dkl_loss):
        assert segs.size() == segannos.size(), 'Segs and segannos must be of same shape'
        B, Q, Cp1, H, W = segscores.size()
        loss = self.loss(segscores.view(B * Q, Cp1, H, W), segannos.view(B * Q, H, W))
        loss = loss + dkl_loss.mean()   # L = L_CE + beta * L_DKL (beta is applied inside the GP layer)
        iou = self._get_iou(segs, segannos, classes)
        return {'total': loss, 'partial': {'query seg CE': {'val': loss, 'N': B * Q}, 'query seg iou': iou}}

    @staticmethod
    def _get_iou(segs, segannos, classes):
        """Training-time IoU (per episode). Not the mIoU reported in the paper."""
        B, Q, H, W = segs.size()
        _, _, C = classes.size()
        iou = torch.zeros((B, Q, C), device=classes.device)
        segs = segs.clone()
        segs[segannos == 255] = 255
        for c in range(1, C + 1):
            mask_pred = (segs == c)
            mask_anno = (segannos == c)
            intersection = (mask_pred * mask_anno).sum(dim=(2, 3))
            union = mask_pred.sum(dim=(2, 3)) + mask_anno.sum(dim=(2, 3)) - intersection
            iou[:, :, c - 1] = (intersection + 1e-5) / (union + 1e-5)
        return {'val': iou.mean(), 'N': B * Q * C}

    @staticmethod
    def _seg_to_segmap(segmentation, classes):
        """(B, N, H, W) label map -> (B, N, C+1, H, W) one-hot float map (channel 0 is background)."""
        C = classes.size(2)
        return torch.stack([(segmentation == c) for c in range(0, C + 1)], dim=2).float()

    def forward(self, data, state=None, visualize=False, epoch=0):
        """
        Args:
            data (dict):
                support_images        Tensor(B, S, 3, H, W)
                support_segmentations LongTensor(B, S, H, W)
                support_classes       LongTensor(B, S, C)
                query_images          Tensor(B, Q, 3, H, W)
                query_segmentations   LongTensor(B, Q, H, W)   (optional, training only)
                query_classes         LongTensor(B, Q, C)
        """
        if state is None:
            state = {}
        if data.get('support_images') is not None:
            state['distributions'] = self.learner.learn(
                data['support_images'],
                self._seg_to_segmap(data['support_segmentations'], data['support_classes']))

        query_segmaps = None
        if data.get('query_segmentations') is not None:
            query_segmaps = self._seg_to_segmap(data['query_segmentations'], data['query_classes'])
        segscores, dkl_loss = self.learner(data['query_images'], query_segmaps, state['distributions'])
        segs = segscores.argmax(dim=2)

        losses = None
        if self.calculate_losses:
            losses = self.get_losses(segscores, segs, data['query_segmentations'], data['query_classes'], dkl_loss)
        return {'query_segmentations': segs, 'query_segscores': segscores}, state, losses
