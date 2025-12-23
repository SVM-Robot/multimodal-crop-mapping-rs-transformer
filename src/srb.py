# --> Super-Resolution Block (Guided Super Resolution (upscale L8 30m to S2 10m) inside the RS Transformer)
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
import argparse
import seaborn as sns
import json
import datetime
from utils.utils_data import calculate_class_weights, label_lc_filter_h5_in_memory, filter_lu_h5_in_memory, merge_h5_files2
from utils.utils_data import min_max_normalize2, quantiles2, MyHDF5Dataset2
from utils.utils_model import LucasS2DataModule
from utils.utils_post import plot_conf_matrix, plot_classification_report

class MultiModalDataset(Dataset):
    def __init__(self, dataset_l8, dataset_s2, return_lucas_ids=False):
        self.dataset_l8 = dataset_l8
        self.dataset_s2 = dataset_s2
        self.return_lucas_ids = return_lucas_ids
    def __len__(self):
        return len(self.dataset_l8)
    def __getitem__(self, idx):
        if self.return_lucas_ids:
            l8_data, l8_label, l8_lucas_id = self.dataset_l8[idx]
            s2_data, s2_label, s2_lucas_id = self.dataset_s2[idx]
            return l8_data, s2_data, l8_label, l8_lucas_id
        else:
            l8_data, l8_label = self.dataset_l8[idx]
            s2_data, s2_label = self.dataset_s2[idx]
            return l8_data, s2_data, l8_label



class SuperResolutionBlockGuided(nn.Module):
    """
    Enhanced upscaling of L8 pixel to a 3x3 patch with better feature extraction.
    """
    def __init__(self, l8_channels, s2_channels, hidden_dim=128):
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
            
        return patch, center, features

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

class VisionTransformerSRBGuided(nn.Module):
    def __init__(
        self,
        l8_channels,
        s2_channels,
        embed_dim,
        hidden_dim,
        num_heads,
        num_layers,
        num_classes,
        num_patches,
        dropout=0.0,
        use_spatial_features=True
    ):
        super().__init__()
        self.use_spatial_features = use_spatial_features
        self.srb = SuperResolutionBlockGuided(l8_channels, s2_channels)
        
        # Enhanced input processing
        if use_spatial_features:
            # Use both center pixel and spatial context
            self.input_layer = nn.Linear(s2_channels + 128, embed_dim)  # s2_channels + SRB features
        else:
            # Just use center pixel
            self.input_layer = nn.Linear(s2_channels, embed_dim)
            
        self.transformer = nn.Sequential(
            *(AttentionBlock(embed_dim, hidden_dim, num_heads, dropout=dropout)
              for _ in range(num_layers))
        )
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )
        self.dropout = nn.Dropout(dropout)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.pos_embedding = nn.Parameter(torch.randn(1, 1 + num_patches, embed_dim))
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
        l8_patch_pred, center_pixel, srb_features = self.srb(l8_pixel)  # Enhanced SRB output
        
        # Reshape back to sequence
        center_pixel = center_pixel.view(B, T, -1)  # (B, T, s2_channels)
        srb_features = srb_features.view(B, T, -1)   # (B, T, hidden_dim)
        
        if self.use_spatial_features:
            # Combine center pixel with SRB features
            combined_features = torch.cat([center_pixel, srb_features], dim=-1)
            x = self.input_layer(combined_features)  # (B, T, embed_dim)
        else:
            x = self.input_layer(center_pixel)  # (B, T, embed_dim)
            
        cls_token = self.cls_token.repeat(B, 1, 1)
        x = torch.cat([cls_token, x], dim=1)
        x = x + self.pos_embedding[:, :x.shape[1]]
        x = self.dropout(x)
        x = x.transpose(0, 1)
        x = self.transformer(x)
        cls = x[0]
        out = self.mlp_head(cls)
        return out, l8_patch_pred

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        if alpha is not None:
            self.register_buffer('alpha', alpha)
        else:
            self.alpha = None
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, weight=self.alpha, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class ViT_SRBGuided(L.LightningModule):
    def __init__(self, model_kwargs, lr, class_weights=None, use_focal_loss=False, sr_loss_weight=1.0, adaptive_sr_loss=True, warmup_epochs=5):
        super().__init__()
        self.save_hyperparameters()
        self.use_focal_loss = use_focal_loss
        self.sr_loss_weight = sr_loss_weight
        self.adaptive_sr_loss = adaptive_sr_loss
        self.warmup_epochs = warmup_epochs
        self.model = VisionTransformerSRBGuided(**model_kwargs)
        self.kappa = torchmetrics.CohenKappa(task="multiclass", num_classes=model_kwargs['num_classes'])
        self.f1_score = torchmetrics.F1Score(task="multiclass", num_classes=model_kwargs['num_classes'])
        self.accuracy = torchmetrics.Accuracy(task="multiclass", num_classes=model_kwargs['num_classes'])
        self.predictions = []
        self.labels_ = []
        self.lucas_ids_ = []
        if class_weights is not None:
            class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32)
            self.register_buffer('class_weights', class_weights_tensor)
        else:
            self.class_weights = None
        if self.use_focal_loss:
            self.focal_loss = FocalLoss(alpha=self.class_weights, gamma=2.0)
        else:
            self.focal_loss = None

    def forward(self, l8_pixel):
        return self.model(l8_pixel)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=0.01)
        lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[10, 30, 70], gamma=0.1)
        return [optimizer], [lr_scheduler]

    def _calculate_loss(self, batch, mode="train"):
        # batch: (l8_pixel, s2_patch, label, lucas_ids)
        if len(batch) == 4:
            l8_pixel, s2_patch, labels, lucas_ids = batch
        else:
            l8_pixel, s2_patch, labels = batch
            lucas_ids = None
        preds, l8_patch_pred = self.model(l8_pixel)

        B, T, s2_channels, H, W = s2_patch.shape
        s2_patch = s2_patch.view(B * T, s2_channels, H, W)
        
        # Crop classification loss
        if self.use_focal_loss:
            crop_loss = self.focal_loss(preds, labels)
        elif self.class_weights is not None:
            crop_loss = F.cross_entropy(preds, labels, weight=self.class_weights)
        else:
            crop_loss = F.cross_entropy(preds, labels)
            
        # Adaptive super-resolution guidance loss
        if self.adaptive_sr_loss and mode == "train":
            # Reduce SR loss weight as training progresses
            current_epoch = self.current_epoch
            if current_epoch < self.warmup_epochs:
                # High SR loss during warmup
                adaptive_weight = self.sr_loss_weight
            else:
                # Gradually reduce SR loss weight
                decay_factor = max(0.1, 1.0 - (current_epoch - self.warmup_epochs) / 20.0)
                adaptive_weight = self.sr_loss_weight * decay_factor
        else:
            adaptive_weight = self.sr_loss_weight if mode == "train" else 0.0  # No SR loss during validation/test
            
        if mode == "train" and adaptive_weight > 0:
            sr_loss = F.mse_loss(l8_patch_pred, s2_patch)
            total_loss = crop_loss + adaptive_weight * sr_loss
        else:
            sr_loss = torch.tensor(0.0, device=crop_loss.device)
            total_loss = crop_loss
            
        pred_classes = preds.argmax(dim=-1)
        acc_all = (pred_classes == labels).float().mean()
        kappa = self.kappa(pred_classes, labels)
        f1_score = self.f1_score(pred_classes, labels)
        acc = self.accuracy(pred_classes, labels)
        
        # Store predictions for test mode
        if mode == "test":
            self.predictions.append(pred_classes.detach().cpu())
            self.labels_.append(labels.detach().cpu())
            if lucas_ids is not None:
                self.lucas_ids_.append(lucas_ids.detach().cpu())
                
        self.log(f"{mode}_loss", total_loss, sync_dist=True)
        self.log(f"{mode}_crop_loss", crop_loss, sync_dist=True)
        self.log(f"{mode}_sr_loss", sr_loss, sync_dist=True)
        if mode == "train" and self.adaptive_sr_loss:
            self.log(f"{mode}_sr_weight", adaptive_weight, sync_dist=True)
        self.log(f"{mode}_acc_all", acc_all, sync_dist=True)
        self.log(f"{mode}_kappa", kappa, sync_dist=True)
        self.log(f"{mode}_f1_score", f1_score, sync_dist=True)
        self.log(f"{mode}_acc", acc, sync_dist=True)
        return total_loss

    def training_step(self, batch, batch_idx):
        return self._calculate_loss(batch, mode="train")
    def validation_step(self, batch, batch_idx):
        self._calculate_loss(batch, mode="val")
    def test_step(self, batch, batch_idx):
        self._calculate_loss(batch, mode="test")

    def save_wrong_predictions(self, final_preds, final_labels, final_lucas_ids, timestamp):
        wrong_preds = []
        for i, (pred, label) in enumerate(zip(final_preds, final_labels)):
            if pred != label:
                lucas_id = final_lucas_ids[i] if final_lucas_ids is not None else i
                wrong_preds.append({
                    "lucas_id": int(lucas_id),
                    "true": label + 1,
                    "pred": pred + 1
                })
        if wrong_preds:
            wrong_preds_df = pd.DataFrame(wrong_preds)
            wrong_preds_csv = f"/p/project1/geofm4eo/maddonni1/crop-stats/sbatching/0_out_extra/wrong_predictions_{timestamp}.csv"
            wrong_preds_df.to_csv(wrong_preds_csv, index=False)
            return wrong_preds_csv
        else:
            return None  

    def on_test_epoch_end(self):
        if self.predictions and self.labels_:
            all_preds = torch.cat(self.predictions, dim=0)
            all_labels = torch.cat(self.labels_, dim=0)
            all_lucas_ids = torch.cat(self.lucas_ids_, dim=0) if self.lucas_ids_ else None
            gathered_preds = self.all_gather(all_preds)
            gathered_labels = self.all_gather(all_labels)
            gathered_lucas_ids = self.all_gather(all_lucas_ids) if all_lucas_ids is not None else None
            if self.trainer.is_global_zero:
                final_preds = gathered_preds.flatten().cpu().numpy()
                final_labels = gathered_labels.flatten().cpu().numpy()
                final_lucas_ids = gathered_lucas_ids.flatten().cpu().numpy() if gathered_lucas_ids is not None else None
                print("="*80)
                print("")
                print("="*80)
                print("Detailed Classification Report (All Classes):")
                class_names = [f'Class_{i}' for i in range(1, self.hparams.model_kwargs['num_classes'] + 1)]
                report_dict = classification_report(
                    final_labels, 
                    final_preds, 
                    target_names=class_names,
                    digits=4,
                    output_dict=True
                )
                if 1 == 1:
                    # Calculate Cohen's Kappa
                    from sklearn.metrics import cohen_kappa_score
                    kappa_score = cohen_kappa_score(final_labels, final_preds)
            
                    # Add Cohen's Kappa to the report dictionary
                    report_dict['cohen_kappa'] = {
                        'precision': kappa_score,
                        'recall': kappa_score,
                        'f1-score': kappa_score,
                        'support': len(final_labels)
                    }

                print(classification_report(
                    final_labels, 
                    final_preds, 
                    target_names=class_names,
                    digits=4
                ))
                print(f"Cohen's Kappa: {kappa_score:.4f}")
                print("="*80)
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                report_df = pd.DataFrame(report_dict).transpose()
                csv_report_name = f"/p/project1/geofm4eo/maddonni1/crop-stats/sbatching/0_out_extra/2/classification_report_{timestamp}.csv"
                report_df.to_csv(csv_report_name, index=True)
                crop_names = '/p/project1/geofm4eo/maddonni1/crop-stats/step2/crops_yaml/cropland2b_names.csv'
                save_png_report = f'/p/project1/geofm4eo/maddonni1/crop-stats/sbatching/0_out_extra/report_{timestamp}.png'
                plot_classification_report(csv_report_name, classes=self.hparams.model_kwargs['num_classes'], crop_names_csv=crop_names, save_png=save_png_report)
                cm = confusion_matrix(final_labels, final_preds)
                class_names = [f'Class_{i}' for i in range(1, self.hparams.model_kwargs['num_classes'] + 1)]
                cm_normalized = confusion_matrix(final_labels, final_preds, normalize='true')
                df_cm = pd.DataFrame(cm_normalized, index=class_names, columns=class_names)
                csv_name = f"/p/project1/geofm4eo/maddonni1/crop-stats/sbatching/0_out_extra/2/confusion_matrix_{timestamp}.csv"
                df_cm.to_csv(csv_name, index=True)
                save_png_cm = f'/p/project1/geofm4eo/maddonni1/crop-stats/sbatching/0_out_extra/cm/confusion_matrix_{timestamp}.png'
                plot_conf_matrix(csv_name, save_png=save_png_cm)
                wrong_preds_csv = self.save_wrong_predictions(final_preds, final_labels, final_lucas_ids, timestamp)
                print(f"{timestamp}")
                if 1 == 2:
                    print(f"Classification report and confusion matrix saved to:\n{csv_report_name}\n{csv_name}\n{timestamp}")
                    if wrong_preds_csv:
                        print("="*80)
                        print(f"Wrong predictions saved to:\n{wrong_preds_csv}")
                    print("="*80)
            self.predictions.clear()
            self.labels_.clear()
            self.lucas_ids_.clear()

def train_model(dm, model_kwargs, lr=3e-4, class_weights=None, log_path="test", version=None, use_focal_loss=False, sr_loss_weight=1.0, adaptive_sr_loss=True, warmup_epochs=5):
    logger = TensorBoardLogger(
        save_dir=log_path,
        name="tr1b3_srb_guided",
        version=version,
        default_hp_metric=False
    )
    f1_checkpoint = ModelCheckpoint(
        save_weights_only=True, 
        mode="max", 
        monitor="val_f1_score", 
        filename="best-f1", 
        verbose=True
    )
    acc_checkpoint = ModelCheckpoint(
        save_weights_only=True, 
        mode="max", 
        monitor="val_acc", 
        filename="best-acc", 
        verbose=True
    )
    trainer = L.Trainer(
        default_root_dir=os.path.join(log_path),
        accelerator="gpu",
        devices=4, 
        strategy="ddp_find_unused_parameters_true",
        num_nodes=1,
        max_epochs=50,
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=logger,
        callbacks=[
            f1_checkpoint,
            acc_checkpoint,
            LearningRateMonitor("epoch"),
        ],
    )
    trainer.logger._log_graph = True
    trainer.logger._default_hp_metric = None
    L.seed_everything(42)
    model = ViT_SRBGuided(
        model_kwargs=model_kwargs, 
        lr=lr, 
        class_weights=class_weights, 
        use_focal_loss=use_focal_loss, 
        sr_loss_weight=sr_loss_weight,
        adaptive_sr_loss=adaptive_sr_loss,
        warmup_epochs=warmup_epochs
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
        "num_classes": model_kwargs["num_classes"],
        "total_params": total_params,
        "sr_loss_weight": sr_loss_weight,
        "adaptive_sr_loss": adaptive_sr_loss,
        "warmup_epochs": warmup_epochs,
        "use_spatial_features": model_kwargs.get("use_spatial_features", True),
    })
    trainer.fit(model, dm)
    if f1_checkpoint.best_model_path:
        best_model = ViT_SRBGuided.load_from_checkpoint(
            f1_checkpoint.best_model_path,
            model_kwargs=model_kwargs,
            lr=lr,
            class_weights=class_weights,
            use_focal_loss=use_focal_loss,
            sr_loss_weight=sr_loss_weight,
            adaptive_sr_loss=adaptive_sr_loss,
            warmup_epochs=warmup_epochs
        )
        test_result = trainer.test(best_model, datamodule=dm, verbose=False)
        val_result = trainer.validate(best_model, datamodule=dm, verbose=False)
    else:
        val_result = trainer.validate(model, datamodule=dm, verbose=False)
        test_result = trainer.test(model, datamodule=dm, verbose=False)
    if trainer.is_global_zero:
        print("Model checkpoints saved to:")
        if f1_checkpoint.best_model_path:
            print(f"{f1_checkpoint.best_model_path}")
        if acc_checkpoint.best_model_path:
            pass
        print("="*80)
    return model, {"test": test_result, "val": val_result}

def main():  
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    parser = argparse.ArgumentParser(description="Train SRB-guided Vision Transformer for crop mapping")
    parser.add_argument("--ff", type=str, default="h5cpx2", help="Prefix for HDF5 files (e.g., 'h5cpx2')")
    parser.add_argument("--ff2", type=str, default=None, help="Prefix for HDF5 files (e.g., 'h5cpx2')")
    parser.add_argument("--inputs_key", type=str, default="inputs", help="Key for input data in HDF5 files")
    parser.add_argument("--tb_name", type=str, default="a", help="TensorBoard log name")
    parser.add_argument("--num_classes", type=int, default=8, help="Number of output classes")
    parser.add_argument("--embed_dim", type=int, default=192, help="Embedding dimension")
    parser.add_argument("--hidden_dim", type=int, default=768, help="Hidden dimension for FFN")
    parser.add_argument("--num_heads", type=int, default=6, help="Number of attention heads")
    parser.add_argument("--num_layers", type=int, default=3, help="Number of transformer layers")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout rate")
    parser.add_argument("--label_map_json", type=str, default="/p/project1/geofm4eo/maddonni1/crop-stats/step2/crops_yaml/cropland2b.json", help="Path to label mapping JSON file")
    parser.add_argument("--drop_bands", nargs="+", type=int, default=None, help="List of band indices to drop (e.g., 1 2 3)")
    parser.add_argument("--l8_drop_bands", nargs="+", type=int, default=None, help="List of Landsat 8 band indices to drop (0-indexed)")
    parser.add_argument("--s2_drop_bands", nargs="+", type=int, default=None, help="List of Sentinel-2 band indices to drop (0-indexed)")
    parser.add_argument("--class_weights_strategy", type=str, default="focal", choices=["none", "balanced", "focal", "custom"], help="Class weights strategy")
    parser.add_argument("--use_focal_loss", action="store_true", default=True, help="Use Focal Loss instead of Cross Entropy Loss")
    parser.add_argument("--sr_loss_weight", type=float, default=0.1, help="Weight for SR guidance loss")
    parser.add_argument("--adaptive_sr_loss", action="store_true", default=False, help="Use adaptive SR loss weighting")
    parser.add_argument("--warmup_epochs", type=int, default=5, help="Number of warmup epochs for SR loss")
    parser.add_argument("--use_spatial_features", action="store_true", default=False, help="Use spatial features from SRB")
    parser.add_argument("--no_normalize", action="store_true", default=False, help="Disable min-max normalization of input data")
    parser.add_argument("--enhance_mod", type=int, default=0, help="Enhancement to the model")
    parser.add_argument("--q2", action="store_true", default=True)
    parser.add_argument("--q2_p1", type=float, default=0.1)
    parser.add_argument("--q2_p2", type=float, default=90.0)
    parser.add_argument("--q2_mod", action="store_true", default=False)
    args = parser.parse_args()

    ff = args.ff
    train_f = h5py.File(f'/p/scratch/geofm4eo/maddonni1/Sen4Map_Data/{ff}_train.h5', 'r')
    val_f = h5py.File(f'/p/scratch/geofm4eo/maddonni1/Sen4Map_Data/{ff}_val.h5', 'r')
    test_f = h5py.File(f'/p/scratch/geofm4eo/maddonni1/Sen4Map_Data/{ff}_test.h5', 'r')


    if args.ff2 is not None:
        def merge_h5_files3(f1, f2):
            merged = {}
            for key in f1.keys():
                if key in f2:
                    merged[key] = np.concatenate([f1[key][:], f2[key][:]], axis=0)
                #else:
                    #merged[key] = f1[key][:]
            #for key in f2.keys():
                #if key not in merged:
                    #merged[key] = f2[key][:]
            return merged
        ff2 = args.ff2
        train_f2 = h5py.File(f'/p/scratch/geofm4eo/maddonni1/Sen4Map_Data/{ff2}_train.h5', 'r')
        val_f2 = h5py.File(f'/p/scratch/geofm4eo/maddonni1/Sen4Map_Data/{ff2}_val.h5', 'r')
        test_f2 = h5py.File(f'/p/scratch/geofm4eo/maddonni1/Sen4Map_Data/{ff2}_test.h5', 'r')
        train_f = merge_h5_files3(train_f, train_f2)
        val_f = merge_h5_files3(val_f, val_f2)
        test_f = merge_h5_files3(test_f, test_f2)

    with open(args.label_map_json, "r") as f:
        label_mapping = json.load(f)
        args.num_classes = max(label_mapping.values())

    train_f = label_lc_filter_h5_in_memory(train_f, label_mapping)
    val_f = label_lc_filter_h5_in_memory(val_f, label_mapping)
    test_f = label_lc_filter_h5_in_memory(test_f, label_mapping) 

    train_f = filter_lu_h5_in_memory(train_f, lu_values=['U370', 'U113'])
    val_f = filter_lu_h5_in_memory(val_f, lu_values=['U370', 'U113'])
    test_f = filter_lu_h5_in_memory(test_f, lu_values=['U370', 'U113'])

    # Create individual datasets for each modality
    args.inputs_key = 'inputs_l8'
    args.drop_bands = args.l8_drop_bands
    
    # TEMPORARY: drop band
    args.drop_bands = [7]

    all_data = np.concatenate([train_f[args.inputs_key][:], val_f[args.inputs_key][:], test_f[args.inputs_key][:]], axis=0)
    q_low, q_high = quantiles2(all_data, p1=args.q2_p1, p2=args.q2_p2, mod=args.q2_mod)
    def make_dataset2(h5file):
        return MyHDF5Dataset2(
            h5file,
            drop_bands=args.drop_bands,
            return_lucas_ids=True,
            normalize=not args.no_normalize,
            inputs_key=args.inputs_key,
            q_low=q_low, q_high=q_high
        )
    train_dataset_l8 = make_dataset2(train_f)
    val_dataset_l8 = make_dataset2(val_f)
    test_dataset_l8 = make_dataset2(test_f)


    args.inputs_key = 'inputs_s2w'
    args.drop_bands = args.s2_drop_bands
    all_data = np.concatenate([train_f[args.inputs_key][:], val_f[args.inputs_key][:], test_f[args.inputs_key][:]], axis=0)
    q_low, q_high = quantiles2(all_data, p1=args.q2_p1, p2=args.q2_p2, mod=args.q2_mod)
    def make_dataset2(h5file):
        return MyHDF5Dataset2(
            h5file,
            drop_bands=args.drop_bands,
            return_lucas_ids=True,
            normalize=not args.no_normalize,
            inputs_key=args.inputs_key,
            q_low=q_low, q_high=q_high
        )
    train_dataset_s2w = make_dataset2(train_f)
    val_dataset_s2w = make_dataset2(val_f)
    test_dataset_s2w = make_dataset2(test_f)


    # Create multimodal datasets which is an adaptation that returns (l8_pixel, s2_patch, label, lucas_ids)
    train_dataset = MultiModalDataset(train_dataset_l8, train_dataset_s2w, return_lucas_ids=True)
    val_dataset = MultiModalDataset(val_dataset_l8, val_dataset_s2w, return_lucas_ids=True)
    test_dataset = MultiModalDataset(test_dataset_l8, test_dataset_s2w, return_lucas_ids=True)


    dm = LucasS2DataModule(train_dataset, val_dataset, test_dataset, num_workers=1)

    LOG_PATH = os.environ.get("PATH_CHECKPOINT", "test")
    class_weights = calculate_class_weights(train_dataset, num_classes=args.num_classes, strategy=args.class_weights_strategy, label_index=2)
    l8_channels = train_dataset[0][0].shape[-1]
    s2_channels = train_dataset[0][1].shape[1]
    num_patches = train_dataset[0][0].shape[0]

    print(f"L8 channels: {l8_channels}, S2 channels: {s2_channels}, Num patches: {num_patches}")

    model_kwargs = {
        "l8_channels": l8_channels,
        "s2_channels": s2_channels,
        "embed_dim": args.embed_dim,
        "hidden_dim": args.hidden_dim,
        "num_heads": args.num_heads,
        "num_layers": args.num_layers,
        "num_patches": num_patches,
        "num_classes": args.num_classes,
        "dropout": args.dropout,
        "use_spatial_features": args.use_spatial_features
    }

    model, results = train_model(
        dm=dm,
        model_kwargs=model_kwargs,
        lr=3e-4,
        class_weights=class_weights,
        use_focal_loss=args.use_focal_loss,
        log_path=LOG_PATH,
        version=args.tb_name if args.tb_name else None,
        sr_loss_weight=args.sr_loss_weight,
        adaptive_sr_loss=args.adaptive_sr_loss,
        warmup_epochs=args.warmup_epochs
    )

if __name__ == "__main__":
    main()