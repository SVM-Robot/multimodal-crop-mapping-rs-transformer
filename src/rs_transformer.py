# --> Remote Sensing Transformer with main Temporal Attention Block
import os
import io
import h5py
import numpy as np
import torch
from torch import nn
import torch.nn.init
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
from utils.utils_data import calculate_class_weights, label_lc_filter_h5_in_memory, filter_lu_h5_in_memory, merge_h5_files2, merge_h5_files3
from utils.utils_data import min_max_normalize2, quantiles2, MyHDF5Dataset2
from utils.utils_model import LucasS2DataModule
from utils.utils_post import plot_conf_matrix, plot_classification_report

class PatchEncoder(nn.Module):
    """Encodes spatial patches (C, H, W) into vectors"""
    def __init__(self, num_channels, patch_size, embed_dim, dropout=0.0):
        super().__init__()
        self.patch_size = patch_size
        self.num_channels = num_channels
        self.conv_encoder = nn.Sequential(
            nn.Conv2d(num_channels, 64, kernel_size=3, padding=1),  # (B*T, C, H, W) -> (B*T, 64, H, W)
            nn.BatchNorm2d(64),                                     # (B*T, 64, H, W)
            nn.GELU(),                                              # (B*T, 64, H, W)
            nn.Conv2d(64, 128, kernel_size=3, padding=1),           # (B*T, 64, H, W) -> (B*T, 128, H, W)
            nn.BatchNorm2d(128),                                    # (B*T, 128, H, W)
            nn.GELU(),                                              # (B*T, 128, H, W)
            nn.AdaptiveAvgPool2d(1),                                # (B*T, 128, H, W) -> (B*T, 128, 1, 1)
            nn.Flatten(),                                           # (B*T, 128, 1, 1) -> (B*T, 128)
            nn.Linear(128, embed_dim),                              # (B*T, 128) -> (B*T, embed_dim)
            nn.LayerNorm(embed_dim),                                # (B*T, embed_dim)
            nn.Dropout(dropout)                                     # (B*T, embed_dim)
        )
    
    def forward(self, x):
        # x: (B, T, C, H, W)
        B, T, C, H, W = x.shape                      # x: (B, T, C, H, W)
        # reshape to combine batch 
        # and time for conv:
        x = x.view(B * T, C, H, W)                   # x: (B*T, C, H, W)
        # conv_encoder reduces spatial dims
        # and projects to embed_dim:
        x = self.conv_encoder(x)                     # x: (B*T, embed_dim)
        # restore batch and time dims:
        x = x.view(B, T, -1)                         # x: (B, T, embed_dim)
        return x



class SpectralAttentionBlock(nn.Module):
    """Self-attention over the spectral (band) dimension for each time step."""
    def __init__(self, num_channels, embed_dim, num_heads=2, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.channel_proj = nn.Linear(1, embed_dim)  # Each channel value → embedding
        self.pre_norm = nn.LayerNorm(embed_dim)
        if num_channels <= 2:
            num_heads = 1
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.post_norm = nn.LayerNorm(embed_dim)
        self.aggregate = nn.Linear(num_channels * embed_dim, embed_dim)

    def forward(self, x):
        # x: (B, T, C)
        B, T, C = x.shape
        x = x.view(B * T, C, 1)                 # (B*T, C, 1) - each channel is a token
        x = self.channel_proj(x)                # (B*T, C, embed_dim) - C tokens per timestep
        x = self.pre_norm(x)                    # (B*T, C, embed_dim)
        attn_out, _ = self.attn(x, x, x)        # (B*T, C, embed_dim) - attention over C channels
        x = self.post_norm(attn_out + x)        # (B*T, C, embed_dim)
        x = x.reshape(B * T, -1)                # (B*T, C*embed_dim)
        x = self.aggregate(x)                   # (B*T, embed_dim)
        x = x.view(B, T, self.embed_dim)        # (B, T, embed_dim)
        return x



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

    def forward(self, x, return_attn=False):
        # x: (seq_len, B, embed_dim)
        inp_x = self.layer_norm_1(x)                                # (seq_len, B, embed_dim)
        attn_out, attn_weights = self.attn(inp_x, inp_x, inp_x)     # (seq_len, B, embed_dim), (B, seq_len, seq_len)
        x = x + attn_out                                            # (seq_len, B, embed_dim)
        x = x + self.linear(self.layer_norm_2(x))                   # (seq_len, B, embed_dim)
        if return_attn:
            return x, attn_weights
        return x

class VisionTransformer(nn.Module):
    def __init__(
        self,
        input_dim,
        embed_dim,
        hidden_dim,
        num_heads,
        num_layers,
        num_classes,
        num_patches,
        num_channels,
        dropout=0.0,
        patch_input=False,
        enhance_mod=0,
        use_cls_token=True,
        swap_channels_time=False
    ):
        super().__init__()

        
        if enhance_mod == 1:
            self.input_layer = nn.Linear(embed_dim, embed_dim) 
            self.spectral_attn = SpectralAttentionBlock(num_channels, embed_dim, num_heads=2, dropout=dropout)
        else:
             self.input_layer = nn.Linear(input_dim, embed_dim)
             self.spectral_attn = None
        
        if patch_input:
            self.patch_encoder = PatchEncoder(
                num_channels=num_channels,
                patch_size=input_dim,
                embed_dim=embed_dim,
                dropout=dropout
            )
        else:
            self.patch_encoder = None

        self.enhance_mod = enhance_mod
        self.use_cls_token = use_cls_token

        self.transformer_blocks = nn.ModuleList(
            [AttentionBlock(embed_dim, hidden_dim, num_heads, dropout=dropout) 
                for _ in range(num_layers)]
        )
        
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(embed_dim), 
            nn.Linear(embed_dim, num_classes)
        )
        self.dropout = nn.Dropout(dropout)     
        # Only create cls_token if using it
        if self.use_cls_token:
            self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
            self.pos_embedding = nn.Parameter(torch.randn(1, 1 + num_patches, embed_dim))
        else:
            self.cls_token = None
            self.pos_embedding = nn.Parameter(torch.randn(1, num_patches, embed_dim))

        self._init_parameters()
    
    def _init_parameters(self):
        # Only initialize cls_token if it exists
        if self.cls_token is not None:
            nn.init.trunc_normal_(self.cls_token, std=0.02)
        
        if hasattr(self, 'pos_embedding'):
            nn.init.trunc_normal_(self.pos_embedding, std=0.02)
        
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        if self.patch_encoder is not None:
            B, T, C, _, _ = x.shape
            x = self.patch_encoder(x)
        else:
            B, T, _ = x.shape   
            if self.enhance_mod == 1:
                x = self.spectral_attn(x)
                x = self.input_layer(x)
            else:
                x = self.input_layer(x)
                
        # Conditional CLS token handling
        if self.use_cls_token:
            cls_token = self.cls_token.repeat(B, 1, 1)
            x = torch.cat([cls_token, x], dim=1)
        x = x + self.pos_embedding[:, : x.shape[1]]
        x = self.dropout(x)
        x = x.transpose(0, 1)
        for block in self.transformer_blocks:
            x = block(x)
        # Different aggregation based on cls_token usage
        if self.use_cls_token:
            cls = x[0]  # Use CLS token
        else:
            cls = x.mean(dim=0)  # Global average pooling over sequence
        
        out = self.mlp_head(cls)
        return out

    def get_attention_maps(self, x):
        attn_maps = []
        if self.patch_encoder is not None:
            B, T, C, _, _ = x.shape
            x = self.patch_encoder(x)
        else:
            B, T, _ = x.shape
            if self.enhance_mod == 1:
                x = self.spectral_attn(x)
                x = self.input_layer(x)
            else:
                x = self.input_layer(x)
        
        if self.use_cls_token:
            cls_token = self.cls_token.repeat(B, 1, 1)
            x = torch.cat([cls_token, x], dim=1)
        x = x + self.pos_embedding[:, : x.shape[1]]
        x = self.dropout(x)
        x = x.transpose(0, 1)
        for block in self.transformer_blocks:
            x, attn_weights = block(x, return_attn=True)
            attn_maps.append(attn_weights.detach().cpu())
        return attn_maps


class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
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

class ViT(L.LightningModule):
    def __init__(self, model_kwargs, lr, class_weights=None, use_focal_loss=False):
        super().__init__()
        self.save_hyperparameters()
        self.use_focal_loss = use_focal_loss
        self.model = VisionTransformer(**model_kwargs)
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
            self.focal_loss = FocalLoss(
                alpha=self.class_weights,
                gamma=2.0
            )
        else:
            self.focal_loss = None

    def forward(self, x):
        return self.model(x)

    def configure_optimizers(self):
        optimizer = optim.AdamW(
            self.parameters(), 
            lr=self.hparams.lr,
            weight_decay=0.01
        )
        lr_scheduler = optim.lr_scheduler.MultiStepLR(
            optimizer, 
            milestones=[10, 30, 70], 
            gamma=0.1
        )
        return [optimizer], [lr_scheduler]

    def _calculate_loss(self, batch, mode="train"):
        if len(batch) == 3:
            sample, labels, lucas_ids = batch
        else:
            sample, labels = batch
            lucas_ids = None
        preds = self.model(sample)
        if self.use_focal_loss:
            loss = self.focal_loss(preds, labels)
        elif self.class_weights is not None:
            loss = F.cross_entropy(preds, labels, weight=self.class_weights)
        else:
            loss = F.cross_entropy(preds, labels)
        pred_classes = preds.argmax(dim=-1)
        acc_all = (pred_classes == labels).float().mean()
        kappa = self.kappa(pred_classes, labels)
        f1_score = self.f1_score(pred_classes, labels)
        softmax_probs = F.softmax(preds, dim=1)
        entropy = -(softmax_probs * torch.log(softmax_probs + 1e-8)).sum(dim=1).mean()
        acc = self.accuracy(pred_classes, labels)
        if mode == "test":
            self.predictions.append(pred_classes.detach().cpu())
            self.labels_.append(labels.detach().cpu())
            if lucas_ids is not None:
                self.lucas_ids_.append(lucas_ids.detach().cpu())
        self.log(f"{mode}_loss", loss, sync_dist=True)
        self.log(f"{mode}_acc_all", acc_all, sync_dist=True)
        self.log(f"{mode}_kappa", kappa, sync_dist=True)
        self.log(f"{mode}_f1_score", f1_score, sync_dist=True)
        self.log(f"{mode}_entropy", entropy, sync_dist=True)
        self.log(f"{mode}_acc", acc, sync_dist=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self._calculate_loss(batch, mode="train")
    def validation_step(self, batch, batch_idx):
        self._calculate_loss(batch, mode="val")  
    def test_step(self, batch, batch_idx):
        self._calculate_loss(batch, mode="test")
           
    def on_validation_epoch_end(self):
        if self.current_epoch == 0 and self.class_weights is not None:
            for i, weight in enumerate(self.class_weights):
                self.log(f"class_weight_{i}", weight)
        if hasattr(self.trainer, 'logged_metrics'):
            val_loss = self.trainer.logged_metrics.get('val_loss')
            val_f1 = self.trainer.logged_metrics.get('val_f1_score')
            if val_loss is not None and val_f1 is not None:
                self.log("val_loss_f1_ratio", val_loss / (val_f1 + 1e-8))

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
            wrong_preds_csv = f"/p/project1/geofm4eo/maddonni1/crop-stats/sbatching/0_out_extra/2/wrong_predictions_{timestamp}.csv"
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

def train_model(dm, model_kwargs, lr=3e-4, class_weights=None, log_path="test", version=None, use_focal_loss=False, max_epochs=50):
    logger = TensorBoardLogger(
        save_dir=log_path,
        name="tr3_final1",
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
        max_epochs=max_epochs,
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
    model = ViT(model_kwargs=model_kwargs, lr=lr, class_weights=class_weights, use_focal_loss=use_focal_loss)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total_params:,}")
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
    })
    trainer.fit(model, dm)
    if f1_checkpoint.best_model_path:
        best_model = ViT.load_from_checkpoint(
            f1_checkpoint.best_model_path,
            model_kwargs=model_kwargs,
            lr=lr,
            class_weights=class_weights,
            use_focal_loss=use_focal_loss
        )
        test_result = trainer.test(best_model, datamodule=dm, verbose=False)
        val_result = trainer.validate(best_model, datamodule=dm, verbose=False)
    else:
        val_result = trainer.validate(model, datamodule=dm, verbose=False)
        test_result = trainer.test(model, datamodule=dm, verbose=False)
    if trainer.is_global_zero:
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
    parser = argparse.ArgumentParser(description="Train Vision Transformer on HDF5 data")
    parser.add_argument("--ff", type=str, default=None, help="Prefix for HDF5 files (e.g., 'h5cpx2')")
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
    parser.add_argument("--class_weights_strategy", type=str, default="focal", choices=["none", "balanced", "focal", "custom"], help="Class weights strategy")
    parser.add_argument("--use_focal_loss", action="store_true", default=True, help="Use Focal Loss instead of Cross Entropy Loss")
    parser.add_argument("--patch_input", action="store_true", default=False, help="Use patch input for the model")
    parser.add_argument("--swap_channels_time", action="store_true", default=False, help="Swap channels and time dimensions in input data")
    parser.add_argument("--no_normalize", action="store_true", default=False, help="Disable min-max normalization of input data")
    parser.add_argument("--enhance_mod", type=int, default=0, help="Enhancement to the model")
    parser.add_argument("--q2", action="store_true", default=True)
    parser.add_argument("--q2_p1", type=float, default=0.1)
    parser.add_argument("--q2_p2", type=float, default=90.0)
    parser.add_argument("--q2_mod", action="store_true", default=False)
    parser.add_argument("--use_cls_token", type=int, default=1, help="Use CLS token in the model (1 for True, 0 for False)")
    parser.add_argument("--max_epochs", type=int, default=50, help="Maximum number of training epochs")

    #
    parser.add_argument("--downsample_s2", action="store_true", default=False)
    #


    args = parser.parse_args()
    ff = args.ff
    train_f = h5py.File(f'/p/scratch/geofm4eo/maddonni1/Sen4Map_Data/{ff}_train.h5', 'r')
    val_f = h5py.File(f'/p/scratch/geofm4eo/maddonni1/Sen4Map_Data/{ff}_val.h5', 'r')
    test_f = h5py.File(f'/p/scratch/geofm4eo/maddonni1/Sen4Map_Data/{ff}_test.h5', 'r')

    if args.ff2 is not None:
        ff2 = args.ff2
        train_ff2 = h5py.File(f'/p/scratch/geofm4eo/maddonni1/Sen4Map_Data/{ff2}_train.h5', 'r')
        val_ff2 = h5py.File(f'/p/scratch/geofm4eo/maddonni1/Sen4Map_Data/{ff2}_val.h5', 'r')
        test_ff2 = h5py.File(f'/p/scratch/geofm4eo/maddonni1/Sen4Map_Data/{ff2}_test.h5', 'r')
        train_f = merge_h5_files2(train_f, train_ff2, inputs_key1=args.inputs_key, inputs_key2=args.inputs_key, inputs_key_out=args.inputs_key)
        val_f = merge_h5_files2(val_f, val_ff2, inputs_key1=args.inputs_key, inputs_key2=args.inputs_key, inputs_key_out=args.inputs_key)
        test_f = merge_h5_files2(test_f, test_ff2, inputs_key1=args.inputs_key, inputs_key2=args.inputs_key, inputs_key_out=args.inputs_key)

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
    train_f = filter_lu_h5_in_memory(train_f, lu_values=['U370', 'U113'])
    val_f = filter_lu_h5_in_memory(val_f, lu_values=['U370', 'U113'])
    test_f = filter_lu_h5_in_memory(test_f, lu_values=['U370', 'U113'])
    if args.q2:
        all_data = np.concatenate([train_f[args.inputs_key][:], val_f[args.inputs_key][:], test_f[args.inputs_key][:]], axis=0)
        q_low, q_high = quantiles2(all_data, p1=args.q2_p1, p2=args.q2_p2, mod=args.q2_mod)
        def make_dataset2(h5file):
            return MyHDF5Dataset2(
                h5file,
                drop_bands=args.drop_bands,
                return_lucas_ids=True,
                swap_channels_time=args.swap_channels_time,
                normalize=not args.no_normalize,
                inputs_key=args.inputs_key,
                q_low=q_low, q_high=q_high,
                downsample_s2=args.downsample_s2
            )
        train_dataset = make_dataset2(train_f)
        val_dataset = make_dataset2(val_f)
        test_dataset = make_dataset2(test_f)
    else:
        def make_dataset(h5file):
            return MyHDF5Dataset(
                h5file,
                drop_bands=args.drop_bands,
                return_lucas_ids=True,
                swap_channels_time=args.swap_channels_time,
                normalize=not args.no_normalize,
                inputs_key=args.inputs_key
            )
        train_dataset = make_dataset(train_f)
        val_dataset = make_dataset(val_f)
        test_dataset = make_dataset(test_f)
    dm = LucasS2DataModule(train_dataset, val_dataset, test_dataset, num_workers=1)
    LOG_PATH = os.environ.get("PATH_CHECKPOINT", "test")
    class_weights = calculate_class_weights(train_dataset, num_classes=args.num_classes, strategy=args.class_weights_strategy)

    INPUT_DIM = train_dataset[0][0].shape[-1]
    N_PATCHES = train_dataset[0][0].shape[0]
    N_CHANNELS = train_dataset[0][0].shape[1]


    #N_CHANNELS = train_dataset[0][0].shape[0] if args.swap_channels_time else train_dataset[0][0].shape[1]
    

    model_kwargs = {
        "input_dim": INPUT_DIM,
        "num_channels": N_CHANNELS,
        "embed_dim": args.embed_dim,
        "hidden_dim": args.hidden_dim,
        "num_heads": args.num_heads,
        "num_layers": args.num_layers,
        "num_patches": N_PATCHES,
        "num_classes": args.num_classes,
        "dropout": args.dropout,
        "patch_input": args.patch_input,
        "enhance_mod": args.enhance_mod,
        "use_cls_token": bool(args.use_cls_token),
        "swap_channels_time": args.swap_channels_time
    }
    model, results = train_model(
        dm=dm,
        model_kwargs=model_kwargs,
        lr=3e-4,
        class_weights=class_weights,
        use_focal_loss=args.use_focal_loss,
        log_path=LOG_PATH,
        version=args.tb_name if args.tb_name else None,
        max_epochs=args.max_epochs
    )

if __name__ == "__main__":
    main()