
import sys
import glob
import copy
from pathlib import Path
import math
import os
PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import Subset, ConcatDataset, DataLoader

from Self_Supervising_Loss import MaskedVisibilityLoss
from Spatial_KFold import SpatialKfoldMask 
from rat_stack import TimeSlicedVisDataset
from MSE_Loss_Amplitude_Phase import MaskedComplexMSE,polar_to_cartesian
from Data_Loading_and_Vizualization.ReconstructVisualization import visualize_reconstruction
from enum import Enum
from Visibility_Standerdizer import VisibilityStandardizer
from Polarization_Standardization import PolarizationStandardization
import torch.nn.functional as F
try:
    import optuna
except ImportError:
    optuna=None

chuchichaestli_src = Path(
    "/home/edione/Projects/chuchichaestli/src"
)
if str(chuchichaestli_src) not in sys.path:
    sys.path.insert(0, str(chuchichaestli_src))

from chuchichaestli.models.autoencoder import Autoencoder

###################
# CONFIGURATION
###################
WINDOW_SIZE=1
TARGET_SIZE=1
STRIDE=8
BATCH_SIZE=1
EPOCHS = int(os.environ.get("EPOCHS", "150"))
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", "1e-4"))
K_FOLDS=5
MAX_UV=70000
HOLDOUT_RATIO = 0.20
SEED=42
AMPLITUDE_SCALE=0.1
N_CHANNELS = int(os.environ.get("N_CHANNELS", "16"))
KERNEL_SIZE = int(os.environ.get("KERNEL_SIZE", "3"))
WEIGHT_DECAY = float(os.environ.get("WEIGHT_DECAY", "1e-4"))
#UVW to tensor approach
USE_UVW = True
N_VIS_CHANNELS = 8
IN_CHANNELS = N_VIS_CHANNELS + 3 if USE_UVW else N_VIS_CHANNELS
START_MHZ=120
END_MHZ=170
MAX_SHIFT = float(os.environ.get("MAX_SHIFT", "0.05"))
FREQS_HZ = torch.linspace(START_MHZ * 1e6, END_MHZ * 1e6, 64, dtype=torch.float64)

LATENT_DIM = int(os.environ.get("LATENT_DIM", "4"))

VAL_OBS = os.environ.get("VAL_OBS", "s40")
use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")
LOSS_MODE = os.environ.get("LOSS_MODE", "physical")

LR_SCHEDULE = os.environ.get("LR_SCHEDULE", "none") # can be none or cosine
RESUME = os.environ.get("RESUME")
RUN_TAG = os.environ.get("RUN_TAG", "")

class Model_Type(Enum):
    AUTOENCODER_BASE="AUTOENCODER_BASE" # Compression of 8
    AUTOENCODER_COMPRESSION_4="AUTOENCODER_COMPRESSION_4"
    AUTOENCODER_COMPRESSION_16="AUTOENCODER_COMPRESSION_16"
    AUTOENCODER_COMPRESSION_32="AUTOENCODER_COMPRESSION_32"
class Training_Strategy(Enum):
    ONE_VISIBILITY="ONE_VISIBILITY"
    ONE_VISIBILITY_FULL = "ONE_VISIBILITY_FULL"
    ONE_VISIBILITY_DISTRIBUTED = "ONE_VISIBILITY_DISTRIBUTED"
    FIVE_FOLD_CROSS="FIVE_FOLD_CROSS"
    POOLED_STRATIFIED_SPLIT="POOLED_STRATIFIED_SPLIT"
    LEAVE_ONE_OUT="LEAVE_ONE_OUT"

###################
# DATA_HANDLING
###################

class PhysicalComplexMSE(nn.Module):
    """
    Computes complex reconstruction MSE in original visibility units,
    up to one fixed global scaling factor.

    Input channels:
    [P0_real, P0_imag, P1_real, P1_imag,
     P2_real, P2_imag, P3_real, P3_imag]
    """

    def __init__(self, standardizer):
        super().__init__()

        real_std = standardizer.real_std.detach().flatten()
        imag_std = standardizer.imag_std.detach().flatten()

        if real_std.numel() != 4 or imag_std.numel() != 4:
            raise ValueError("Expected four polarization standard deviations")

        std = torch.stack(
            (real_std, imag_std), dim=1
        ).flatten()

        if not torch.isfinite(std).all() or (std <= 0).any():
            raise ValueError("Invalid standardization statistics")

        weights = std.square()
        weights = weights / weights.mean()

        self.register_buffer(
            "weights",
            weights.view(1, 8, 1) #was 1,8,1,1
        )

    def forward(self, prediction, target):
        squared_error = (prediction - target).square()
        return (squared_error * self.weights).mean()
    
C = 299_792_458.0
class TransformDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, transform, standardizer,uvw_scale=None,frequencies=None,max_shift=0.0):
        self.dataset=dataset
        self.transform=transform
        self.standardizer=standardizer
        self.uvw_scale=uvw_scale
        self.frequencies=frequencies
        self.max_shift=max_shift

    def phase_shift(self, vis, uvw):
        l0, m0 = (torch.rand(2, dtype=torch.float64) * 2 - 1) * self.max_shift
        n0 = torch.sqrt(1 - l0**2 - m0**2)
        inv_lambda = (self.frequencies / C)[None, :, None]                     
        u, v, w = (uvw[..., k].double()[:, None, :] * inv_lambda for k in range(3))  
        phase = -2 * torch.pi * (u * l0 + v * m0 + w * (n0 - 1))
        rotation = torch.polar(torch.ones_like(phase), phase).to(vis.dtype)
        return vis * rotation[..., None]
                    
    def __getitem__(self, index):
        sample = self.dataset[index]
        vis = sample["vis"]
        if self.max_shift > 0:
            vis = self.phase_shift(vis, sample["uvw"])
        normalized = self.standardizer.transform(vis)
        vis=self.transform(normalized).squeeze(0)
        if self.uvw_scale is None:
            return vis
        uvw = sample["uvw"][0].float() / self.uvw_scale 
        uvw = uvw.T[:, None, :].expand(3, vis.shape[1], vis.shape[2]) 
        return torch.cat([vis, uvw], dim=0)
                   
    def __len__(self):
        return len(self.dataset)

def to_baselines(x):
    return x[0].permute(2, 0, 1).contiguous()

def to_slice(t):
    return t.permute(1, 2, 0).unsqueeze(0)

def makeDataset(paths:list[str],use_cuda):
    dataset=TimeSlicedVisDataset(
        paths=paths,
        window_size=WINDOW_SIZE,
        target_size=TARGET_SIZE,
        stride=STRIDE,
        pin_memory=False,
        read_uvw=True,
    )
    return dataset
###################
# MODEL
###################
#Model Builder
def makeModel(device,model_type:Model_Type,kernel_size=3,n_channels=16):
    if model_type==Model_Type.AUTOENCODER_BASE:
        return Autoencoder.build(
                dimensions=1,
                in_channels=IN_CHANNELS,
                out_channels=N_VIS_CHANNELS,
                latent_dim=LATENT_DIM,
                res_act_fn="silu",
                res_norm_type="group",
                res_kernel_size=kernel_size,
                encoder_args={
                    "n_channels": n_channels,
                    "down_block_types": (
                        "AutoencoderDownBlock",
                        "AutoencoderDownBlock",
                        "AttnAutoencoderDownBlock",
                    ),
                    "block_out_channel_mults": (1, 2, 2),
                    "num_layers_per_block": 1,
                },
                decoder_args={
                    "up_block_types": (
                        "AttnAutoencoderUpBlock",
                        "AutoencoderUpBlock",
                        "AutoencoderUpBlock",
                    ),
                    "block_out_channel_mults": (1, 2, 2),
                    "num_layers_per_block": 1,
                },
            ).to(device)
    elif model_type==Model_Type.AUTOENCODER_COMPRESSION_4:
           return Autoencoder.build(
                        dimensions=1,
                        in_channels=IN_CHANNELS,
                        out_channels=N_VIS_CHANNELS,
                        latent_dim=LATENT_DIM+4,
                        res_act_fn="silu",
                        res_norm_type="group",
                        res_kernel_size=kernel_size,
                        encoder_args={
                            "n_channels": n_channels,
                            "down_block_types": (
                                "AutoencoderDownBlock",
                                "AutoencoderDownBlock",
                                "AttnAutoencoderDownBlock",
                            ),
                            "block_out_channel_mults": (1, 2, 2),
                            "num_layers_per_block": 1,
                        },
                        decoder_args={
                            "up_block_types": (
                                "AttnAutoencoderUpBlock",
                                "AutoencoderUpBlock",
                                "AutoencoderUpBlock",
                            ),
                            "block_out_channel_mults": (1, 2, 2),
                            "num_layers_per_block": 1,
                        },
                    ).to(device)
    elif model_type==Model_Type.AUTOENCODER_COMPRESSION_16:
               return Autoencoder.build(
                            dimensions=1,
                            in_channels=IN_CHANNELS,
                            out_channels=N_VIS_CHANNELS,
                            latent_dim=LATENT_DIM-2,
                            res_act_fn="silu",
                            res_norm_type="group",
                            res_kernel_size=kernel_size,
                            encoder_args={
                                "n_channels": n_channels,
                                "down_block_types": (
                                    "AutoencoderDownBlock",
                                    "AutoencoderDownBlock",
                                    "AttnAutoencoderDownBlock",
                                ),
                                "block_out_channel_mults": (1, 2, 2),
                                "num_layers_per_block": 1,
                            },
                            decoder_args={
                                "up_block_types": (
                                    "AttnAutoencoderUpBlock",
                                    "AutoencoderUpBlock",
                                    "AutoencoderUpBlock",
                                ),
                                "block_out_channel_mults": (1, 2, 2),
                                "num_layers_per_block": 1,
                            },
                        ).to(device)
    elif model_type==Model_Type.AUTOENCODER_COMPRESSION_32:
               return Autoencoder.build(
                            dimensions=1,
                            in_channels=IN_CHANNELS,
                            out_channels=N_VIS_CHANNELS,
                            latent_dim=LATENT_DIM-3,
                            res_act_fn="silu",
                            res_norm_type="group",
                            res_kernel_size=kernel_size,
                            encoder_args={
                                "n_channels": n_channels,
                                "down_block_types": (
                                    "AutoencoderDownBlock",
                                    "AutoencoderDownBlock",
                                    "AttnAutoencoderDownBlock",
                                ),
                                "block_out_channel_mults": (1, 2, 2),
                                "num_layers_per_block": 1,
                            },
                            decoder_args={
                                "up_block_types": (
                                    "AttnAutoencoderUpBlock",
                                    "AutoencoderUpBlock",
                                    "AutoencoderUpBlock",
                                ),
                                "block_out_channel_mults": (1, 2, 2),
                                "num_layers_per_block": 1,
                            },
                        ).to(device)
    return 0

###################
# METRICS
###################
def channels_to_complex(channels):
    # Input: [1, 8, F, B]
    assert channels.ndim == 4
    assert channels.shape[0] == 1
    assert channels.shape[1] == 8

    _, _, freq, baselines = channels.shape

    components = channels.squeeze(0).reshape(
        4, 2, freq, baselines
    )

    components = components.permute(2, 3, 0, 1)

    return torch.complex(
        components[..., 0].contiguous(),
        components[..., 1].contiguous(),
    )

@torch.no_grad()
def compute_reconstruction_metrics(pred, target, standardizer):
    # pred / target: [1, 8, F, B], standardized
    pred_complex = channels_to_complex(pred.cpu())
    target_complex = channels_to_complex(target.cpu())

    pred_original = standardizer.inverse_transform(pred_complex)
    target_original = standardizer.inverse_transform(target_complex)

    error = (
        (pred_original - target_original)
        .abs()
        .square()
        .sum()
        .item()
    )

    power = (
        target_original
        .abs()
        .square()
        .sum()
        .item()
    )
    err_pol = (pred_original - target_original).abs().square().sum(dim=(0, 1))
    pow_pol = target_original.abs().square().sum(dim=(0, 1))

    return error, power, err_pol,pow_pol

###################
# EVALUATION
###################

@torch.no_grad()
def validate_model(model, val_loader, criterion, device, standardizer):
    model.eval()

    total_loss = 0.0
    total_samples = 0

    total_error = 0.0
    total_power = 0.0

    total_err_pol = torch.zeros(4, dtype=torch.float64)
    total_pow_pol = torch.zeros(4, dtype=torch.float64)

    for batch in val_loader:
        x = to_baselines(batch.to(device))     

        output = model(x)                      
        target = x[:, :N_VIS_CHANNELS]

        if total_samples == 0:
            print(
                "Validation input power:",
                target.square().mean().item()
            )
            print(
                "Validation predicted power:",
                output.square().mean().item()
            )
            print(
                "Validation predicted/input power ratio:",
                (
                    output.square().sum()
                    / target.square().sum().clamp_min(1e-12)
                ).item()
            )

        loss = criterion(output, target)

        total_loss += loss.item()            
        total_samples += 1                      

        error, power, err_pol, pow_pol = compute_reconstruction_metrics(
            to_slice(output), to_slice(target), standardizer
        )

        total_error += error
        total_power += power
        total_err_pol += err_pol.double()
        total_pow_pol += pow_pol.double()

    if total_samples == 0 or total_power <= 0:
        raise RuntimeError("Invalid validation dataset")

    val_loss = total_loss / total_samples
    nmse = total_error / total_power
    snr_db = -10.0 * math.log10(nmse) if nmse > 0 else math.inf
    nmse_pol = total_err_pol / total_pow_pol.clamp_min(1e-30)

    return val_loss, nmse, snr_db,nmse_pol


###################
# TRAIN ONE FOLD
###################
def train_one_fold(
    fold_number,
    train_paths,
    val_paths,
    output_dir,
    device,
    training_strategy
):
    print("\n" + "=" * 70)
    print(f"FOLD {fold_number}/5")
    print("Training observations:", train_paths)
    print("Validation observation:", val_paths)
    print("=" * 70)

    use_cuda = device.type == "cuda"
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    train_dataset = makeDataset(train_paths, use_cuda)
    val_dataset = makeDataset(val_paths, use_cuda)

    if training_strategy==Training_Strategy.ONE_VISIBILITY:
        raw_dataset = train_dataset

        train_count = min(256, len(raw_dataset) - 1)
        val_count = min(64, len(raw_dataset) - train_count)

        if train_count < 1 or val_count < 1:
            raise RuntimeError("Not enough windows for testing")

        train_dataset = Subset(
            raw_dataset,
            list(range(train_count))
        )
        val_dataset = Subset(
            raw_dataset,
            list(range(train_count, train_count + val_count))
        )

    elif training_strategy == Training_Strategy.POOLED_STRATIFIED_SPLIT:
        train_parts = []
        val_parts = []

        for path in train_paths:
            dataset = makeDataset([path], use_cuda)

            if len(dataset) < 40:
                raise RuntimeError(
                    f"Not enough windows in {path}"
                )

            train_parts.append(
                Subset(dataset, range(0, 32))
            )

            val_parts.append(
                Subset(dataset, range(32, 40))
            )

        train_dataset = ConcatDataset(train_parts)
        val_dataset = ConcatDataset(val_parts)
    
    elif training_strategy == Training_Strategy.ONE_VISIBILITY_DISTRIBUTED:
        dataset = train_dataset
        n = len(dataset)

        split = int(0.8 * n)

        if split < 32 or n - split < 8:
            raise RuntimeError("Not enough windows for distributed test")

        train_indices = torch.linspace(
            0, split - 1, steps=32
        ).round().long().tolist()

        val_indices = torch.linspace(
            split, n - 1, steps=8
        ).round().long().tolist()

        train_dataset = Subset(dataset, train_indices)
        val_dataset = Subset(dataset, val_indices)

        print("Total available windows:", n)
        print("Training indices:", train_indices)
        print("Validation indices:", val_indices)
    
    elif training_strategy == Training_Strategy.ONE_VISIBILITY_FULL:
        raw_dataset = train_dataset

        total_windows = len(raw_dataset)
        split = int(0.8 * total_windows)

        if split == 0 or split == total_windows:
            raise RuntimeError("Not enough windows for splitting")

        train_dataset = Subset(
            raw_dataset,
            range(0, split)
        )

        val_dataset = Subset(
            raw_dataset,
            range(split, total_windows)
        )

        print("Total windows:", total_windows)
        print("Training windows:", len(train_dataset))
        print("Validation windows:", len(val_dataset))


        
    elif training_strategy not in (Training_Strategy.FIVE_FOLD_CROSS,
                                   Training_Strategy.LEAVE_ONE_OUT):
        raise ValueError("Unknown Strategy or didn't select strategy")


    standardizer = VisibilityStandardizer()


    num_stats_samples = min(32, len(train_dataset))

    indices = torch.linspace(
            0,
            len(train_dataset) - 1,
            steps=num_stats_samples
        ).long()

    stats_samples = [train_dataset[i] for i in indices.tolist()]

    statistics_data = torch.cat([s["vis"] for s in stats_samples], dim=0)
    standardizer.fit(statistics_data)
    del statistics_data

    uvw_scale = None
    if USE_UVW:
        uvw_scale = (
            torch.cat([s["uvw"] for s in stats_samples], dim=0)
            .float().abs().amax(dim=(0, 1))   
            .clamp_min(1e-6)
        )
        print("UVW scale:", uvw_scale)
    del stats_samples

    val_standardizer = standardizer
    if training_strategy == Training_Strategy.LEAVE_ONE_OUT:
        val_indices = torch.linspace(
            0, len(val_dataset) - 1, steps=min(32, len(val_dataset))
        ).long().tolist()
        val_standardizer = VisibilityStandardizer()
        val_standardizer.fit(
            torch.cat([val_dataset[i]["vis"] for i in val_indices], dim=0)
        )
        print("Validation std / training std (real):",
              (val_standardizer.real_std / standardizer.real_std).tolist())

    channel_transform = PolarizationStandardization()

    train_dataset = TransformDataset(
        train_dataset, channel_transform, standardizer,uvw_scale,frequencies=FREQS_HZ,max_shift=MAX_SHIFT
    )

    val_dataset = TransformDataset(
        val_dataset, channel_transform, val_standardizer, uvw_scale, frequencies=FREQS_HZ, max_shift=0.0
    )
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise RuntimeError(
            f"Fold {fold_number} has an empty dataset. "
            "Check file paths and time-window settings."
        )
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=False,
        multiprocessing_context="fork",
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=False,
        multiprocessing_context="fork",
    )

    model = makeModel(device, Model_Type.AUTOENCODER_BASE, n_channels=N_CHANNELS, kernel_size=KERNEL_SIZE)

    with torch.no_grad():
        latent = model.encode(torch.zeros(1, IN_CHANNELS, 64, device=device))
    print(
        f"Latent per baseline: {tuple(latent.shape[1:])} | "
        f"compression {N_VIS_CHANNELS * 64 / latent[0].numel():.1f}x | "
        f"parameters: {sum(p.numel() for p in model.parameters()):,}"
    )


    if LOSS_MODE == "standardized":
        criterion = nn.MSELoss()

    elif LOSS_MODE == "physical":
        criterion = PhysicalComplexMSE(standardizer).to(device)

    else:
        raise ValueError(f"Unknown loss mode: {LOSS_MODE}")

    print("Loss function:", LOSS_MODE)

    if LOSS_MODE == "physical":
        print("Physical loss channel weights:", criterion.weights.flatten())


    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )


    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LEARNING_RATE * 0.01)
             if LR_SCHEDULE == "cosine" else None)
    
    best_nmse = float("inf")
    best_snr = float("-inf")
    best_state = None
    history = {
        "train_loss": [],
        "val_loss": [],
        "val_nmse": [],
        "val_snr": [],
        "val_nmse_pol":[],
    }
    state_path = output_dir / "last_state.pt"
    start_epoch = 0
    if state_path.exists():
        state = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scheduler is not None and state["scheduler"] is not None:
            scheduler.load_state_dict(state["scheduler"])
        start_epoch = state["epoch"]
        best_nmse, best_snr, history = state["best_nmse"], state["best_snr"], state["history"]
        print(f"Continuing from {state_path} at epoch {start_epoch + 1}/{EPOCHS}, best so far {best_nmse:.6f}")
    elif RESUME:
        model.load_state_dict(torch.load(RESUME, map_location=device)["model_state_dict"])
        print("Resumed from:", RESUME)

    for epoch in range(start_epoch, EPOCHS):
        model.train()

        total_train_loss = 0.0
        total_train_batches = 0

        for batch in train_loader:
            
            x = to_baselines(batch.to(device))   

            if not torch.isfinite(x).all():
                raise RuntimeError(f"Non-finite input at epoch {epoch + 1}")

            optimizer.zero_grad()

            outputs = model(x)                     
            target = x[:, :N_VIS_CHANNELS]
            if not torch.isfinite(outputs).all():
                raise RuntimeError(
                    f"Non-finite model output at epoch {epoch + 1}"
                )
            
            if epoch == 0 and total_train_batches == 0:
                print("Input shape:", tuple(x.shape))
                print("Input mean:", x.mean(dim=(0, 2)))
                print("Input std:", x.std(dim=(0, 2), correction=0))
                print("Input min:", x.min().item())
                print("Input max:", x.max().item())
                print("Output mean:", outputs.mean(dim=(0, 2)))
                print("Output std:", outputs.std(dim=(0, 2), correction=0))  

            loss = criterion(outputs, target)
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss at epoch {epoch + 1}: {loss.item()}"
                )
            loss.backward()
            for name, parameter in model.named_parameters():
                if parameter.grad is not None:
                    if not torch.isfinite(parameter.grad).all():
                        raise RuntimeError(
                            f"Non-finite gradient in {name} "
                            f"at epoch {epoch + 1}"
                        )
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
                error_if_nonfinite=True,
            )
            
            optimizer.step()

            total_train_loss += loss.item()
            total_train_batches += 1

        avg_train_loss = (
            total_train_loss / max(total_train_batches, 1)
        )

        val_loss, val_nmse, val_snr, val_nmse_pol = validate_model(
                model, val_loader, criterion, device, val_standardizer,
            )
        
        if (epoch + 1) in (1, 5, 10, 20, 30, 40, 50):
            _, train_nmse, train_snr, _ = validate_model(
                model,
                train_loader,
                criterion,
                device,
                standardizer,
            )

            print(
                f"Epoch {epoch + 1} | "
                f"Train NMSE: {train_nmse:.6f} | "
                f"Train SNR: {train_snr:.2f} dB"
            )


        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(val_loss)
        history["val_nmse"].append(val_nmse)
        history["val_snr"].append(val_snr)
        history["val_nmse_pol"].append(val_nmse_pol.tolist())

        pol_str = " ".join(f"{v:.4f}" for v in val_nmse_pol.tolist())
        print(
            f"Fold {fold_number}/5 | "
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train loss: {avg_train_loss:.6f} | "
            f"Val loss: {val_loss:.6f} | "
            f"Val NMSE: {val_nmse:.6f} | "
            f"Val NMSE per pol [P0 P1 P2 P3]: {pol_str} | "
            f"Val SNR: {val_snr:.2f} dB"
        )

 
        if val_nmse < best_nmse:
            best_nmse = val_nmse
            best_snr = val_snr
            best_state = copy.deepcopy(model.state_dict())

            checkpoint_path = (
                output_dir / f"fold_{fold_number}_best.pt"
            )

            torch.save(
                {
                    "fold": fold_number,
                    "epoch": epoch + 1,
                    "model_state_dict": best_state,
                    "best_val_nmse": best_nmse,
                    "best_val_snr":best_snr,
                    "val_snr_db": val_snr,
                    "train_paths": train_paths,
                    "val_paths": val_paths,
                    "normalization": {
                        "real_mean": standardizer.real_mean.cpu(),
                        "real_std": standardizer.real_std.cpu(),
                        "imag_mean": standardizer.imag_mean.cpu(),
                        "imag_std": standardizer.imag_std.cpu(),
                        "uvw_scale": None if uvw_scale is None else uvw_scale.cpu(),
                    },
                    "config": {
                        "latent_dim": LATENT_DIM,
                        "n_channels": N_CHANNELS,
                        "kernel_size": KERNEL_SIZE,
                        "learning_rate": LEARNING_RATE,
                        "weight_decay": WEIGHT_DECAY,
                        "max_shift": MAX_SHIFT,
                        "epochs": EPOCHS,
                    },
                },
                checkpoint_path,
            )

        if scheduler is not None:
            scheduler.step()
            
        tmp = state_path.with_suffix(".tmp")
        torch.save({
                "epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
                "best_nmse": best_nmse, "best_snr": best_snr, "history": history,
            }, tmp)
        tmp.replace(state_path)
    
    if best_state is not None:
        model.load_state_dict(best_state)

    print(
        f"\nFold {fold_number} best NMSE: {best_nmse:.6f}"
    )

    return model, history, best_nmse


############################
# Five-Fold Cross Validation
###########################

def train_model(paths,training_strategy):

    paths = sorted(paths)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    output_dir = (
        Path("results")
        / training_strategy.value.lower()
        / (f"{LOSS_MODE}_perbaseline_lat{LATENT_DIM}_ch{N_CHANNELS}_k{KERNEL_SIZE}"
           + ("_uvw" if USE_UVW else "")
           + (f"_shift{MAX_SHIFT}" if MAX_SHIFT > 0 else "")+RUN_TAG)
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    print("Device:", device)
    print("Number of observations:", len(paths))

    if training_strategy == Training_Strategy.ONE_VISIBILITY_FULL:
        if not paths:
            raise ValueError("No observations provided")

        results = []

        for index, path in enumerate(paths, start=1):
            observation_name = Path(path).stem

            observation_dir = output_dir / observation_name
            observation_dir.mkdir(parents=True, exist_ok=True)

            print(f"\nObservation {index}/{len(paths)}: {observation_name}")

            _, history, best_nmse = train_one_fold(
                fold_number=index,
                train_paths=[path],
                val_paths=[path],
                output_dir=observation_dir,
                device=device,
                training_strategy=training_strategy,
            )

            results.append({
                "observation": observation_name,
                "best_nmse": best_nmse,
                "history": history,
            })

        print("\nFULL 80/20 TRAINING SUMMARY")
        for result in results:
            print(
                f"{result['observation']}: "
                f"Best NMSE = {result['best_nmse']:.6f}"
            )

        return results

    if training_strategy in (
        Training_Strategy.ONE_VISIBILITY,
        Training_Strategy.ONE_VISIBILITY_DISTRIBUTED,
    ):
        if len(paths) != 1:
            raise ValueError(
                f"{training_strategy.value} requires one observation"
            )

        train_one_fold(
            1, paths, paths, output_dir, device, training_strategy
        )
        return []

    if training_strategy == Training_Strategy.POOLED_STRATIFIED_SPLIT:
        if len(paths) != 5:
            raise ValueError("Pooled training requires five observations")

        train_one_fold(
            1, paths, paths, output_dir, device, training_strategy
        )
        return []
    
    if training_strategy == Training_Strategy.LEAVE_ONE_OUT:
        val_paths = [p for p in paths if f"_{VAL_OBS}_" in Path(p).name]
        train_paths = [p for p in paths if p not in val_paths]
        if len(val_paths) != 1 or len(train_paths) < 1:
            raise ValueError(
                f"LEAVE_ONE_OUT: VAL_OBS={VAL_OBS} must match exactly one file; "
                f"validation {val_paths}, training {train_paths}"
            )
        print(f"Holding out {VAL_OBS}; training on {len(train_paths)} observation(s)")
        fold_dir = output_dir / VAL_OBS
        fold_dir.mkdir(parents=True, exist_ok=True)
        _, history, best_nmse = train_one_fold(
            1, train_paths, val_paths, fold_dir, device, training_strategy
        )
        return [{"validation_path": val_paths[0], "best_nmse": best_nmse, "history": history}]
    
    # Five-fold cross-validation
    if training_strategy != Training_Strategy.FIVE_FOLD_CROSS:
        raise ValueError(f"Unsupported strategy: {training_strategy}")

    if len(paths) != 5:
        raise ValueError("Five-fold cross-validation requires five observations")

    # Keep your existing code from here:
    fold_results = []

    for val_idx in range(K_FOLDS):
        val_paths = [paths[val_idx]]
        train_paths = [
            path
            for idx, path in enumerate(paths)
            if idx != val_idx
        ]

        fold_number = val_idx + 1

        _, history, best_nmse = train_one_fold(
                fold_number=fold_number,
                train_paths=train_paths,
                val_paths=val_paths,
                output_dir=output_dir,
                device=device,
                training_strategy=training_strategy
            )

        fold_results.append({
                "fold": fold_number,
                "validation_path": val_paths[0],
                "best_nmse": best_nmse,
                "history": history,
            })

    scores = torch.tensor(
            [result["best_nmse"] for result in fold_results],
            dtype=torch.float64,
        )

    print("\n" + "=" * 70)
    print("FIVE-FOLD CROSS-VALIDATION SUMMARY")
    print("=" * 70)

    for result in fold_results:
        print(
                f"Fold {result['fold']}: "
                f"{result['validation_path']} | "
                f"Best NMSE: {result['best_nmse']:.6f}"
            )

    print(f"Mean best NMSE: {scores.mean().item():.6f}")
    print(f"Std best NMSE:  {scores.std(unbiased=False).item():.6f}")
    print("=" * 70)

    summary_path = output_dir / "fold_summary.pt"
    torch.save(
            [
                {
                    "fold": result["fold"],
                    "validation_path": result["validation_path"],
                    "best_nmse": result["best_nmse"],
                }
                for result in fold_results
            ],
            summary_path,
        )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for result in fold_results:
            epochs = range(
                1, len(result["history"]["val_nmse"]) + 1
            )

            axes[0].plot(
                epochs,
                result["history"]["val_nmse"],
                label=f"Fold {result['fold']}",
            )

            axes[1].plot(
                epochs,
                result["history"]["val_snr"],
                label=f"Fold {result['fold']}",
            )

    axes[0].set_title("Validation NMSE")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("NMSE")
    axes[0].legend()

    axes[1].set_title("Validation SNR")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("SNR (dB)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(
            output_dir / "cross_validation_metrics.png",
            dpi=300,
        )
    plt.show()

    return fold_results

###################
# TESTING FUNCTIONS
###################
def check_model_functionalities(path:list[str]):
    model=makeModel(device=device,model_type=Model_Type.AUTOENCODER_BASE)
    model.eval()
    data=makeDataset(paths,use_cuda=use_cuda)
    sample=data[1]
    x=sample["input_grid"].unsqueeze(0).to(device)
    print("Input shape:",x.shape)
    print("\n")
    with torch.no_grad():
        latent=model.encode(x)
        print("Latent type:", type(latent))
        print("Latent shape:", getattr(latent, "shape", None))
        if not isinstance(latent, torch.Tensor):
            raise TypeError(
                "Inspect the encode() return value before decoding."
        )
        reconstruct=model.decode(latent)
        direct_output=model(x)
    print("Input:", x.shape)
    print("Latent:", latent.shape)
    print("Reconstructed:", reconstruct.shape)

    assert reconstruct.shape == (1, 2, 256, 256)
    assert direct_output.shape == reconstruct.shape

    difference = (
        direct_output - reconstruct
    ).abs().max().item()

    print("Maximum forward/decode difference:", difference)

    original = sample["target_grid"]

    original_bytes = original.numel() * original.element_size()
    latent_bytes = latent.numel() * latent.element_size()

    print(
        "Tensor-size ratio:",
        original_bytes / latent_bytes
    )


def test_overfit_single_slice(model, model_input, device, steps=100):
    import torch
    import torch.nn.functional as F

    model = model.to(device)
    model.train()

    x = model_input.to(device)
    height, width = x.shape[-2:]

    pad_h = (-height) % 4
    pad_w = (-width) % 4
    x_padded = F.pad(x, (0, pad_w, 0, pad_h))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=0.0
    )

    losses = []

    for step in range(steps):
        optimizer.zero_grad()

        reconstruction = model(x_padded)
        reconstruction = reconstruction[..., :height, :width]

        loss = F.mse_loss(reconstruction, x)

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        losses.append(loss.item())

        if step == 0 or (step + 1) % 10 == 0:
            print(f"Step {step + 1}: MSE = {loss.item():.6f}")

    initial = losses[0]
    final = losses[-1]

    improvement = (initial - final) / initial * 100

    print(f"\nInitial MSE: {initial:.6f}")
    print(f"Final MSE:   {final:.6f}")
    print(f"Improvement: {improvement:.2f}%")

    return losses




##################
#Diagnostics
#################

@torch.no_grad()
def diagnose_reconstruction(model, loader, device, amplitude_scale):
    model.eval()
    was_training = model.training
    batch = next(iter(loader))
    x = batch["input_grid"].to(device)
    target = batch["target_grid"].to(device)

    output = model(x)

    mask = x[:, 2].bool()

    raw_amp = output[:, 0][mask]
    predicted_phase = output[:, 1][mask]

    true_log_amp = x[:, 0][mask]

    prediction = polar_to_cartesian(
        output,
        amplitude_scale=amplitude_scale,
    )

    pred_complex = torch.complex(
        prediction[:, 0],
        prediction[:, 1],
    )

    true_complex = torch.complex(
        target[:, 0],
        target[:, 1],
    )

    pred_amp = pred_complex.abs()[mask]
    true_amp = true_complex.abs()[mask]

    error = (pred_complex[mask] - true_complex[mask]).abs().square()
    power = true_complex[mask].abs().square()

    print("\n--- Reconstruction diagnostic ---")
    print("Occupancy:", mask.float().mean().item())

    print(
        "True amplitude (mean/max):",
        true_amp.mean().item(),
        true_amp.max().item(),
    )

    print(
        "Predicted amplitude (mean/max):",
        pred_amp.mean().item(),
        pred_amp.max().item(),
    )

    print(
        "True log amplitude (mean):",
        true_log_amp.mean().item(),
    )

    print(
        "Raw amplitude output (min/mean/max):",
        raw_amp.min().item(),
        raw_amp.mean().item(),
        raw_amp.max().item(),
    )

    print(
        "Predicted phase (min/mean/max):",
        predicted_phase.min().item(),
        predicted_phase.mean().item(),
        predicted_phase.max().item(),
    )

    print("Batch NMSE:", (error.sum() / power.sum()).item())
    model.train(was_training)

    
if __name__ == "__main__":
   
    paths = sorted({
        str(Path(p).resolve())
        for arg in sys.argv[1:]
        for p in (glob.glob(arg) or [arg])
        if Path(p).is_file()
    })
    assert len(paths) >= 2, f"Expected the training observations plus {VAL_OBS}, found: {paths}"
    train_model(paths=paths, training_strategy=Training_Strategy.LEAVE_ONE_OUT)
    