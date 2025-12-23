# --> Super-Resolution Only (standalone upscale L8 30m to S2 10m but not inside the transformer model like the SRB)
import os
import io
import h5py
import numpy as np
import torch
from torch import nn
import lightning.pytorch as pl 
import lightning as L
import torch.optim as optim
import torch.nn.functional as F
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from einops import rearrange, repeat, reduce
from einops.layers.torch import Rearrange
import torchvision
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import torchmetrics
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import argparse
import seaborn as sns
import json
import datetime
from utils.utils_data import min_max_normalize, calculate_class_weights, MyHDF5Dataset, label_lc_filter_h5_in_memory, filter_lu_h5_in_memory, merge_h5_files2
from utils.utils_data import min_max_normalize2, quantiles2, MyHDF5Dataset2
from utils.utils_model import LucasS2DataModule
from utils.utils_post import plot_conf_matrix, plot_classification_report


class SuperResolutionDataset(Dataset):
    """Dataset for L8 to S2 super-resolution training"""
    def __init__(self, dataset_l8, dataset_s2):
        self.dataset_l8 = dataset_l8
        self.dataset_s2 = dataset_s2
        
    def __len__(self):
        return len(self.dataset_l8)
    
    def __getitem__(self, idx):
        # Get L8 data (input) - ignore labels
        l8_data, _, _ = self.dataset_l8[idx]  # (T, channels)
        # Get S2 data (target) - ignore labels  
        s2_data, _, _ = self.dataset_s2[idx]  # (T, channels, 3, 3)
        return l8_data, s2_data

class SuperResolutionBlock(nn.Module):
    """
    Enhanced upscaling of L8 pixel to a 3x3 S2 patch.
    """
    def __init__(self, l8_channels, s2_channels, hidden_dim=256):
        super().__init__()
        # Multi-layer feature extraction
        self.feature_extractor = nn.Sequential(
            nn.Linear(l8_channels, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # Separate pathways for center and context
        self.center_projection = nn.Linear(hidden_dim, s2_channels)
        self.context_projection = nn.Linear(hidden_dim, 8 * s2_channels)  # 8 surrounding pixels
        
        self.s2_channels = s2_channels

    def forward(self, l8_pixel):
        # l8_pixel: (B, l8_channels)
        features = self.feature_extractor(l8_pixel)  # (B, hidden_dim)
        
        # Generate center pixel with high fidelity
        center = self.center_projection(features)  # (B, s2_channels)
        
        # Generate context pixels
        context = self.context_projection(features)  # (B, 8*s2_channels)
        context = context.view(-1, self.s2_channels, 8)  # (B, s2_channels, 8)
        
        # Construct 3x3 patch
        batch_size = l8_pixel.shape[0]
        patch = torch.zeros(batch_size, self.s2_channels, 3, 3, device=l8_pixel.device)
        
        # Fill patch: center pixel
        patch[:, :, 1, 1] = center
        
        # Fill surrounding pixels
        positions = [(0,0), (0,1), (0,2), (1,0), (1,2), (2,0), (2,1), (2,2)]
        for idx, (i, j) in enumerate(positions):
            patch[:, :, i, j] = context[:, :, idx]
            
        return patch

class AttentionBlock(nn.Module):
    def __init__(self, embed_dim, hidden_dim, num_heads, dropout=0.0):
        super().__init__()
        self.layer_norm_1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout)
        self.layer_norm_2 = nn.LayerNorm(embed_dim)
        self.linear = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        inp_x = self.layer_norm_1(x)
        attn_out, _ = self.attn(inp_x, inp_x, inp_x)
        x = x + attn_out
        x = x + self.linear(self.layer_norm_2(x))
        return x

class SuperResolutionTransformer(nn.Module):
    """
    Transformer-based Super-Resolution model for L8 to S2 upscaling
    """
    def __init__(
        self,
        l8_channels,
        s2_channels,
        embed_dim,
        hidden_dim,
        num_heads,
        num_layers,
        num_patches,
        dropout=0.0
    ):
        super().__init__()
        self.srb = SuperResolutionBlock(l8_channels, s2_channels, hidden_dim=256)
        
        # Input processing
        self.input_layer = nn.Linear(s2_channels, embed_dim)
            
        self.transformer = nn.Sequential(
            *(AttentionBlock(embed_dim, hidden_dim, num_heads, dropout=dropout)
              for _ in range(num_layers))
        )
        
        # Output projection to reconstruct S2 patches
        self.output_projection = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, s2_channels * 9)  # 3x3 patch
        )
        
        self.dropout = nn.Dropout(dropout)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.pos_embedding = nn.Parameter(torch.randn(1, 1 + num_patches, embed_dim))
        self.s2_channels = s2_channels
        self._init_parameters()

    def _init_parameters(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)

    def forward(self, l8_pixel):
        # l8_pixel: (B, T, l8_channels)
        B, T, C = l8_pixel.shape
        l8_pixel = l8_pixel.view(B * T, C)
        
        # Generate initial S2 patches using SRB
        l8_patch_pred = self.srb(l8_pixel)  # (B*T, s2_channels, 3, 3)
        
        # Flatten patches and use center pixels for transformer input
        center_pixels = l8_patch_pred[:, :, 1, 1]  # (B*T, s2_channels)
        center_pixels = center_pixels.view(B, T, -1)  # (B, T, s2_channels)
        
        # Transform through attention layers
        x = self.input_layer(center_pixels)  # (B, T, embed_dim)
        cls_token = self.cls_token.repeat(B, 1, 1)
        x = torch.cat([cls_token, x], dim=1)
        x = x + self.pos_embedding[:, :x.shape[1]]
        x = self.dropout(x)
        x = x.transpose(0, 1)
        x = self.transformer(x)
        
        # Use all tokens (not just CLS) for reconstruction
        x = x[1:]  # Remove CLS token, keep (T, B, embed_dim)
        x = x.transpose(0, 1)  # (B, T, embed_dim)
        
        # Project to S2 patches
        refined_patches = self.output_projection(x)  # (B, T, s2_channels * 9)
        refined_patches = refined_patches.view(B, T, self.s2_channels, 3, 3)
        
        # Combine with initial SRB prediction
        l8_patch_pred = l8_patch_pred.view(B, T, self.s2_channels, 3, 3)
        final_patches = l8_patch_pred + refined_patches  # Residual connection
        
        return final_patches

class SuperResolutionLightning(L.LightningModule):
    """Lightning module for super-resolution training"""
    def __init__(self, model_kwargs, lr=1e-3):
        super().__init__()
        self.save_hyperparameters()
        self.model = SuperResolutionTransformer(**model_kwargs)
        self.mse_loss = nn.MSELoss()
        self.mae_loss = nn.L1Loss()
        
        # Metrics
        self.train_mse = torchmetrics.MeanSquaredError()
        self.val_mse = torchmetrics.MeanSquaredError()
        self.test_mse = torchmetrics.MeanSquaredError()
        
        self.train_mae = torchmetrics.MeanAbsoluteError()
        self.val_mae = torchmetrics.MeanAbsoluteError()
        self.test_mae = torchmetrics.MeanAbsoluteError()

    def forward(self, l8_pixel):
        return self.model(l8_pixel)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=0.01)
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50, eta_min=1e-6)
        return [optimizer], [lr_scheduler]

    def _calculate_loss(self, batch, mode="train"):
        l8_pixel, s2_target = batch
        # l8_pixel: (B, T, l8_channels)
        # s2_target: (B, T, s2_channels, 3, 3)
        
        s2_pred = self.model(l8_pixel)  # (B, T, s2_channels, 3, 3)
        
        # Calculate losses
        mse_loss = self.mse_loss(s2_pred, s2_target)
        mae_loss = self.mae_loss(s2_pred, s2_target)
        
        # Combined loss (MSE + MAE for better reconstruction)
        total_loss = mse_loss + 0.1 * mae_loss
        
        # Update metrics
        if mode == "train":
            self.train_mse(s2_pred, s2_target)
            self.train_mae(s2_pred, s2_target)
        elif mode == "val":
            self.val_mse(s2_pred, s2_target)
            self.val_mae(s2_pred, s2_target)
        elif mode == "test":
            self.test_mse(s2_pred, s2_target)
            self.test_mae(s2_pred, s2_target)
            
        # Log metrics
        self.log(f"{mode}_loss", total_loss, sync_dist=True)
        self.log(f"{mode}_mse", mse_loss, sync_dist=True)
        self.log(f"{mode}_mae", mae_loss, sync_dist=True)
        
        return total_loss

    def training_step(self, batch, batch_idx):
        return self._calculate_loss(batch, mode="train")
    
    def validation_step(self, batch, batch_idx):
        return self._calculate_loss(batch, mode="val")
    
    def test_step(self, batch, batch_idx):
        return self._calculate_loss(batch, mode="test")
        
    def on_train_epoch_end(self):
        self.log('train_mse_epoch', self.train_mse.compute())
        self.log('train_mae_epoch', self.train_mae.compute())
        self.train_mse.reset()
        self.train_mae.reset()
        
    def on_validation_epoch_end(self):
        self.log('val_mse_epoch', self.val_mse.compute())
        self.log('val_mae_epoch', self.val_mae.compute())
        self.val_mse.reset()
        self.val_mae.reset()
        
    def on_test_epoch_end(self):
        self.log('test_mse_epoch', self.test_mse.compute())
        self.log('test_mae_epoch', self.test_mae.compute())
        self.test_mse.reset()
        self.test_mae.reset()

def train_sr_model(dm, model_kwargs, lr=1e-3, log_path="test", version=None):
    """Train the super-resolution model"""
    logger = TensorBoardLogger(
        save_dir=log_path,
        name="super_resolution",
        version=version,
        default_hp_metric=False
    )
    
    mse_checkpoint = ModelCheckpoint(
        save_weights_only=True, 
        mode="min", 
        monitor="val_mse", 
        filename="best-mse", 
        verbose=True
    )
    
    trainer = L.Trainer(
        default_root_dir=os.path.join(log_path),
        accelerator="gpu",
        devices=4, 
        strategy="ddp_find_unused_parameters_true",
        num_nodes=1,
        max_epochs=100,
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=logger,
        callbacks=[
            mse_checkpoint,
            LearningRateMonitor("epoch"),
        ],
    )
    
    trainer.logger._log_graph = True
    trainer.logger._default_hp_metric = None
    L.seed_everything(42)
    
    model = SuperResolutionLightning(
        model_kwargs=model_kwargs, 
        lr=lr
    )
    
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.log_hyperparams({
        "learning_rate": lr,
        "embed_dim": model_kwargs["embed_dim"],
        "hidden_dim": model_kwargs["hidden_dim"],
        "num_heads": model_kwargs["num_heads"],
        "num_layers": model_kwargs["num_layers"],
        "dropout": model_kwargs["dropout"],
        "batch_size": 32,
        "total_params": total_params,
    })
    
    trainer.fit(model, dm)
    
    if mse_checkpoint.best_model_path:
        best_model = SuperResolutionLightning.load_from_checkpoint(
            mse_checkpoint.best_model_path,
            model_kwargs=model_kwargs,
            lr=lr
        )
        test_result = trainer.test(best_model, datamodule=dm, verbose=False)
        val_result = trainer.validate(best_model, datamodule=dm, verbose=False)
    else:
        val_result = trainer.validate(model, datamodule=dm, verbose=False)
        test_result = trainer.test(model, datamodule=dm, verbose=False)
    
    if trainer.is_global_zero:
        print("Model checkpoints saved to:")
        if mse_checkpoint.best_model_path:
            print(f"{mse_checkpoint.best_model_path}")
        print("="*80)
    
    return model, {"test": test_result, "val": val_result}

def load_trained_sr_model(checkpoint_path, model_kwargs, lr=1e-3):
    """Load a trained super-resolution model"""
    model = SuperResolutionLightning.load_from_checkpoint(
        checkpoint_path,
        model_kwargs=model_kwargs,
        lr=lr
    )
    model.eval()
    return model

def generate_upscaled_data(model, l8_data):
    """
    Generate upscaled S2 data from L8 input using trained SR model
    
    Args:
        model: Trained SuperResolutionLightning model
        l8_data: L8 input tensor (B, T, l8_channels)
    
    Returns:
        s2_upscaled: Upscaled S2 tensor (B, T, s2_channels, 3, 3)
    """
    model.eval()
    with torch.no_grad():
        s2_upscaled = model(l8_data)
    return s2_upscaled

def main():  
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    

    parser = argparse.ArgumentParser(description="Train Super-Resolution model for L8 to S2 upscaling")
    parser.add_argument("--ff", type=str, default="h5cpx2", help="Prefix for HDF5 files (e.g., 'h5cpx2')")
    parser.add_argument("--ff2", type=str, default=None, help="Prefix for HDF5 files (e.g., 'h5cpx2')")
    parser.add_argument("--inputs_key", type=str, default="inputs", help="Key for input data in HDF5 files")
    parser.add_argument("--tb_name", type=str, default=None, help="TensorBoard log name")
    parser.add_argument("--embed_dim", type=int, default=128, help="Embedding dimension")
    parser.add_argument("--hidden_dim", type=int, default=512, help="Hidden dimension for FFN")
    parser.add_argument("--num_heads", type=int, default=4, help="Number of attention heads")
    parser.add_argument("--num_layers", type=int, default=3, help="Number of transformer layers")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout rate")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--label_map_json", type=str, default="/p/project/geofm4eo/maddonni1/crop-stats/step2/crops_yaml/cropland2b.json", help="Path to label mapping JSON file")
    parser.add_argument("--l8_drop_bands", nargs="+", type=int, default=None, help="List of Landsat 8 band indices to drop (0-indexed)")
    parser.add_argument("--s2_drop_bands", nargs="+", type=int, default=None, help="List of Sentinel-2 band indices to drop (0-indexed)")
    parser.add_argument("--no_normalize", action="store_true", default=False, help="Disable min-max normalization of input data")
    parser.add_argument("--enhance_mod", type=int, default=0, help="Enhancement to the model")
    parser.add_argument("--q2", action="store_true", default=False)
    parser.add_argument("--q2_p1", type=float, default=0.01)
    parser.add_argument("--q2_p2", type=float, default=90)
    parser.add_argument("--q2_mod", action="store_true", default=False)
    args = parser.parse_args()

    # Set default drop bands if not provided
    # For L8: drop band 0 (e.g., [0])
    # For S2: drop bands 3, 4, 5, 7 (e.g., [3, 4, 5, 7])
    if 1 == 2:
        if args.l8_drop_bands is None:
            args.l8_drop_bands = [0, 7]
        if args.s2_drop_bands is None:
            args.s2_drop_bands = [3, 4, 5, 7]

    ff = args.ff
    train_f = h5py.File(f'/p/scratch/geofm4eo/maddonni1/Sen4Map_Data/{ff}_train.h5', 'r')
    val_f = h5py.File(f'/p/scratch/geofm4eo/maddonni1/Sen4Map_Data/{ff}_val.h5', 'r')
    test_f = h5py.File(f'/p/scratch/geofm4eo/maddonni1/Sen4Map_Data/{ff}_test.h5', 'r')



    if args.ff2 is not None:
        def merge_h5_files3(f1, f2):
            merged_f = {}
            merged_f['country'] = np.concatenate((f1['country'], f2['country']), axis=0)
            merged_f['inputs_l8'] = np.concatenate((f1['inputs_l8'], f2['inputs_l8']), axis=0)
            merged_f['inputs_s2w'] = np.concatenate((f1['inputs_s2w'], f2['inputs_s2w']), axis=0)
            merged_f['lc'] = np.concatenate((f1['lc'], f2['lc']), axis=0)
            merged_f['lu'] = np.concatenate((f1['lu'], f2['lu']), axis=0)
            merged_f['lucas_ids'] = np.concatenate((f1['lucas_ids'], f2['lucas_ids']), axis=0)
            return merged_f
        ff2 = args.ff2
        train_ff2 = h5py.File(f'/p/scratch/geofm4eo/maddonni1/Sen4Map_Data/{ff2}_train.h5', 'r')
        val_ff2 = h5py.File(f'/p/scratch/geofm4eo/maddonni1/Sen4Map_Data/{ff2}_val.h5', 'r')
        test_ff2 = h5py.File(f'/p/scratch/geofm4eo/maddonni1/Sen4Map_Data/{ff2}_test.h5', 'r')
        train_f = merge_h5_files3(train_f, train_ff2)
        val_f = merge_h5_files3(val_f, val_ff2)
        test_f = merge_h5_files3(test_f, test_ff2)

    if args.label_map_json is not None:
        with open(args.label_map_json, "r") as f:
            label_mapping = json.load(f)
            args.num_classes = max(label_mapping.values())
    else:
        label_mapping = None
        args.num_classes = 8


    train_f = label_lc_filter_h5_in_memory(train_f, label_mapping)
    val_f = label_lc_filter_h5_in_memory(val_f, label_mapping)
    test_f = label_lc_filter_h5_in_memory(test_f, label_mapping) 

    # Filter data as before
    train_f = filter_lu_h5_in_memory(train_f, lu_values=['U370', 'U113'])
    val_f = filter_lu_h5_in_memory(val_f, lu_values=['U370', 'U113'])
    test_f = filter_lu_h5_in_memory(test_f, lu_values=['U370', 'U113'])


    inputs1 = 'inputs_l8'
    all_data1 = np.concatenate((train_f[inputs1], val_f[inputs1], test_f[inputs1]), axis=0)
    q_low1, q_high1 = quantiles2(all_data1, p1=args.q2_p1, p2=args.q2_p2, mod=args.q2_mod)

    # TEMPORARY drop bands for testing
    ################################################
    args.l8_drop_bands = [7]
    ################################################

    def make_dataset1(h5_file):
        return MyHDF5Dataset2(
            h5_file,
            inputs_key=inputs1,
            return_lucas_ids=True,
            drop_bands=args.l8_drop_bands,
            normalize=not args.no_normalize,
            q_low=q_low1, q_high=q_high1,
        )
    train_dataset_l8 = make_dataset1(train_f)
    val_dataset_l8 = make_dataset1(val_f)
    test_dataset_l8 = make_dataset1(test_f)

    inputs2 = 'inputs_s2w'
    all_data2 = np.concatenate((train_f[inputs2], val_f[inputs2], test_f[inputs2]), axis=0)
    q_low2, q_high2 = quantiles2(all_data2, p1=args.q2_p1, p2=args.q2_p2, mod=args.q2_mod)
    def make_dataset2(h5_file):
        return MyHDF5Dataset2(
            h5_file,
            inputs_key=inputs2,
            return_lucas_ids=True,
            drop_bands=args.s2_drop_bands,
            normalize=not args.no_normalize,
            q_low=q_low2, q_high=q_high2,
        )
    train_dataset_s2w = make_dataset2(train_f)
    val_dataset_s2w = make_dataset2(val_f)
    test_dataset_s2w = make_dataset2(test_f)


    # Create super-resolution datasets (no labels needed)
    train_dataset = SuperResolutionDataset(train_dataset_l8, train_dataset_s2w)
    val_dataset = SuperResolutionDataset(val_dataset_l8, val_dataset_s2w)
    test_dataset = SuperResolutionDataset(test_dataset_l8, test_dataset_s2w)

    dm = LucasS2DataModule(train_dataset, val_dataset, test_dataset, num_workers=1)

    LOG_PATH = os.environ.get("PATH_CHECKPOINT", "test")

    # Get data dimensions
    l8_channels = train_dataset[0][0].shape[-1]
    s2_channels = train_dataset[0][1].shape[1]
    num_patches = train_dataset[0][0].shape[0]

    model_kwargs = {
        "l8_channels": l8_channels,
        "s2_channels": s2_channels,
        "embed_dim": args.embed_dim,
        "hidden_dim": args.hidden_dim,
        "num_heads": args.num_heads,
        "num_layers": args.num_layers,
        "num_patches": num_patches,
        "dropout": args.dropout,
    }

    # if rank is zero print the configuration
    #if trainer.is_global_zero:
    print(f'model_kwargs = {model_kwargs}')

    print(f"Training Super-Resolution model with:")
    print(f"L8 channels: {l8_channels}")
    print(f"S2 channels: {s2_channels}")
    print(f"Num patches: {num_patches}")
    print("="*80)

    model, results = train_sr_model(
        dm=dm,
        model_kwargs=model_kwargs,
        lr=args.lr,
        log_path=LOG_PATH,
        version=args.tb_name if args.tb_name else None
    )
    
    print("Training completed!")
    #print(f"Test results: {results['test']}")
    #print(f"Validation results: {results['val']}")

if __name__ == "__main__":
    main()
