# --> Fusion of S2, S1 and L8 [Early, Middle, Late Fusion]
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
import json
import datetime
from utils.utils_data import calculate_class_weights, label_lc_filter_h5_in_memory, filter_lu_h5_in_memory, merge_h5_files2, merge_h5_files3
from utils.utils_data import min_max_normalize2, quantiles2, MyHDF5Dataset2
from utils.utils_model import LucasS2DataModule
from utils.utils_post import plot_conf_matrix, plot_classification_report

def custom_collate_fn(batch):
    """Custom collate function to handle None values in multimodal data"""
    # Separate the data and labels
    data_batch, label_batch = zip(*batch)
    
    # Separate each modality
    s2_batch, s1_batch, l8_batch = zip(*data_batch)
    
    # Convert to tensors, handling None values
    s2_tensor = torch.stack([torch.tensor(x, dtype=torch.float32) for x in s2_batch]) if s2_batch[0] is not None else None
    
    # Handle S1 data which might be None
    if s1_batch[0] is not None:
        s1_tensor = torch.stack([torch.tensor(x, dtype=torch.float32) for x in s1_batch])
    else:
        s1_tensor = None
    
    # Handle L8 data which might be None
    if l8_batch[0] is not None:
        l8_tensor = torch.stack([torch.tensor(x, dtype=torch.float32) for x in l8_batch])
    else:
        l8_tensor = None
    
    # Convert labels to tensor
    labels = torch.tensor(label_batch, dtype=torch.long)
    
    return (s2_tensor, s1_tensor, l8_tensor), labels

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
        # Pre-layer normalization
        inp_x = self.layer_norm_1(x)
        # Self-attention with residual connection
        attn_out, _ = self.attn(inp_x, inp_x, inp_x)
        x = x + attn_out
        # Feed-forward network with residual connection
        x = x + self.linear(self.layer_norm_2(x))
        return x


class MultiModalVisionTransformer(nn.Module):
    def __init__(
        self,
        input1_dim,    # S2 features
        input2_dim,    # S1 features  
        input3_dim,    # L8 features
        embed_dim,
        hidden_dim,
        num_heads,
        num_layers,
        num_classes,
        num_patches,
        fusion_type="early",  # "early", "middle", "late"
        dropout=0.0,
        use_s1=True,  # Whether S1 data is available
        use_l8=True,  # Whether L8 data is available
        use_s2=True,  # Whether S2 data is available
    ):
        super().__init__()
        self.fusion_type = fusion_type
        self.num_patches = num_patches
        self.use_s1 = use_s1
        self.use_l8 = use_l8
        self.use_s2 = use_s2
        
        # Count active modalities
        num_modalities = sum([use_s2, use_s1, use_l8])
        assert num_modalities >= 2, "At least two modalities must be enabled"
        # Count active modalities
        num_modalities = sum([use_s2, use_s1, use_l8])
        assert num_modalities >= 2, "At least two modalities must be enabled"
        
        if fusion_type == "early":
            # Early fusion: concatenate features before projection
            combined_input_dim = 0
            if use_s2:
                combined_input_dim += input1_dim
            if use_s1:
                combined_input_dim += input2_dim
            if use_l8:
                combined_input_dim += input3_dim
            self.input_layer = nn.Linear(combined_input_dim, embed_dim)
            
        elif fusion_type == "middle":
            # Middle fusion: separate projections then fuse
            if use_s2:
                self.input_layer_s2 = nn.Linear(input1_dim, embed_dim)
            if use_s1:
                self.input_layer_s1 = nn.Linear(input2_dim, embed_dim)
            if use_l8:
                self.input_layer_l8 = nn.Linear(input3_dim, embed_dim)
            # Cross-attention fusion layer
            self.fusion_layer = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout)
            self.fusion_norm = nn.LayerNorm(embed_dim)
            
        elif fusion_type == "late":
            # Late fusion: separate transformers, fuse at the end
            if use_s2:
                self.input_layer_s2 = nn.Linear(input1_dim, embed_dim)
                self.transformer_s2 = nn.Sequential(
                    *(AttentionBlock(embed_dim, hidden_dim, num_heads, dropout=dropout) 
                      for _ in range(num_layers))
                )
                self.pos_embedding_s2 = nn.Parameter(torch.randn(1, 1 + num_patches, embed_dim))
            if use_s1:
                self.input_layer_s1 = nn.Linear(input2_dim, embed_dim)
                self.transformer_s1 = nn.Sequential(
                    *(AttentionBlock(embed_dim, hidden_dim, num_heads, dropout=dropout) 
                      for _ in range(num_layers))
                )
                self.pos_embedding_s1 = nn.Parameter(torch.randn(1, 1 + num_patches, embed_dim))
            if use_l8:
                self.input_layer_l8 = nn.Linear(input3_dim, embed_dim)
                self.transformer_l8 = nn.Sequential(
                    *(AttentionBlock(embed_dim, hidden_dim, num_heads, dropout=dropout) 
                      for _ in range(num_layers))
                )
                self.pos_embedding_l8 = nn.Parameter(torch.randn(1, 1 + num_patches, embed_dim))
            
            # Late fusion
            fusion_dim = embed_dim * num_modalities
            self.late_fusion = nn.Sequential(
                nn.Linear(fusion_dim, embed_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(embed_dim * 2, embed_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
        
        # Shared transformer (for early and middle fusion)
        if fusion_type in ["early", "middle"]:
            self.transformer = nn.Sequential(
                *(AttentionBlock(embed_dim, hidden_dim, num_heads, dropout=dropout) 
                  for _ in range(num_layers))
            )
        
        # Classification head
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(embed_dim), 
            nn.Linear(embed_dim, num_classes)
        )
        
        # Dropout layer
        self.dropout = nn.Dropout(dropout)
        
        # Learnable parameters
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        
        if fusion_type == "early":
            self.pos_embedding = nn.Parameter(torch.randn(1, 1 + num_patches, embed_dim))
        elif fusion_type == "middle":
            # Adjust for number of modalities
            self.pos_embedding = nn.Parameter(torch.randn(1, 1 + num_patches * num_modalities, embed_dim))
        else:  # late fusion
            if use_s2:
                self.pos_embedding_s2 = nn.Parameter(torch.randn(1, 1 + num_patches, embed_dim))
            if use_s1:
                self.pos_embedding_s1 = nn.Parameter(torch.randn(1, 1 + num_patches, embed_dim))
            if use_l8:
                self.pos_embedding_l8 = nn.Parameter(torch.randn(1, 1 + num_patches, embed_dim))
        
        # Initialize parameters
        self._init_parameters()
    
    def _init_parameters(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        if hasattr(self, 'pos_embedding'):
            nn.init.trunc_normal_(self.pos_embedding, std=0.02)
        if hasattr(self, 'pos_embedding_s2'):
            nn.init.trunc_normal_(self.pos_embedding_s2, std=0.02)
        if hasattr(self, 'pos_embedding_s1'):
            nn.init.trunc_normal_(self.pos_embedding_s1, std=0.02)
        if hasattr(self, 'pos_embedding_l8'):
            nn.init.trunc_normal_(self.pos_embedding_l8, std=0.02)
            
        # Initialize linear layers
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)

    def forward(self, x_s2, x_s1, x_l8):
        # Get batch size and time dimension from first available modality
        if x_s2 is not None:
            B, T, _ = x_s2.shape
        elif x_s1 is not None:
            B, T, _ = x_s1.shape
        elif x_l8 is not None:
            B, T, _ = x_l8.shape
        else:
            raise ValueError("At least one modality must be provided")
            
        if self.fusion_type == "early":
            # Early fusion: concatenate features
            modalities = []
            if self.use_s2 and x_s2 is not None:
                modalities.append(x_s2)
            if self.use_s1 and x_s1 is not None:
                modalities.append(x_s1)
            if self.use_l8 and x_l8 is not None:
                modalities.append(x_l8)
            
            x = torch.cat(modalities, dim=-1)  # (B, T, combined_features)
            x = self.input_layer(x)  # (B, T, embed_dim)
            
            # Add classification token
            cls_token = self.cls_token.repeat(B, 1, 1)  # (B, 1, embed_dim)
            x = torch.cat([cls_token, x], dim=1)  # (B, T+1, embed_dim)
            
            # Add positional embeddings
            x = x + self.pos_embedding[:, : T + 1]  # (B, T+1, embed_dim)
            x = self.dropout(x)
            
            # Transpose for transformer (sequence-first)
            x = x.transpose(0, 1)  # (T+1, B, embed_dim)
            x = self.transformer(x)  # (T+1, B, embed_dim)
            cls = x[0]  # (B, embed_dim)
            
        elif self.fusion_type == "middle":
            # Middle fusion: separate projections then fuse
            projected = []
            if self.use_s2 and x_s2 is not None:
                x_s2_proj = self.input_layer_s2(x_s2).transpose(0, 1)
                projected.append(('s2', x_s2_proj))
            if self.use_s1 and x_s1 is not None:
                x_s1_proj = self.input_layer_s1(x_s1).transpose(0, 1)
                projected.append(('s1', x_s1_proj))
            if self.use_l8 and x_l8 is not None:
                x_l8_proj = self.input_layer_l8(x_l8).transpose(0, 1)
                projected.append(('l8', x_l8_proj))
            
            # Cross-attention fusion between all pairs
            fused = []
            for i, (name_i, proj_i) in enumerate(projected):
                attended = [proj_i]
                for j, (name_j, proj_j) in enumerate(projected):
                    if i != j:
                        attn_out, _ = self.fusion_layer(proj_i, proj_j, proj_j)
                        attended.append(attn_out)
                fused.append(sum(attended) / len(attended))
            
            # Concatenate fused features
            x = torch.cat(fused, dim=0)
            x = self.fusion_norm(x)
            # Add classification token
            cls_token = self.cls_token.repeat(B, 1, 1).transpose(0, 1)  # (1, B, embed_dim)
            x = torch.cat([cls_token, x], dim=0)  # (seq_len+1, B, embed_dim)
            
            # Add positional embeddings (need to transpose back for pos embedding)
            x = x.transpose(0, 1)  # (B, seq_len+1, embed_dim)
            seq_len = T * len(projected)
            x = x + self.pos_embedding[:, : seq_len + 1]  # (B, seq_len+1, embed_dim)
            x = self.dropout(x)
            x = x.transpose(0, 1)  # (seq_len+1, B, embed_dim)
            
            x = self.transformer(x)  # (seq_len+1, B, embed_dim)
            cls = x[0]  # (B, embed_dim)
            
        elif self.fusion_type == "late":
            # Late fusion: separate processing then combine
            cls_tokens = []
            
            if self.use_s2 and x_s2 is not None:
                x_s2 = self.input_layer_s2(x_s2)
                cls_token_s2 = self.cls_token.repeat(B, 1, 1)
                x_s2 = torch.cat([cls_token_s2, x_s2], dim=1)
                x_s2 = x_s2 + self.pos_embedding_s2[:, : T + 1]
                x_s2 = self.dropout(x_s2).transpose(0, 1)
                x_s2 = self.transformer_s2(x_s2)
                cls_tokens.append(x_s2[0])
            
            if self.use_s1 and x_s1 is not None:
                x_s1 = self.input_layer_s1(x_s1)
                cls_token_s1 = self.cls_token.repeat(B, 1, 1)
                x_s1 = torch.cat([cls_token_s1, x_s1], dim=1)
                x_s1 = x_s1 + self.pos_embedding_s1[:, : T + 1]
                x_s1 = self.dropout(x_s1).transpose(0, 1)
                x_s1 = self.transformer_s1(x_s1)
                cls_tokens.append(x_s1[0])
            
            if self.use_l8 and x_l8 is not None:
                x_l8 = self.input_layer_l8(x_l8)
                cls_token_l8 = self.cls_token.repeat(B, 1, 1)
                x_l8 = torch.cat([cls_token_l8, x_l8], dim=1)
                x_l8 = x_l8 + self.pos_embedding_l8[:, : T + 1]
                x_l8 = self.dropout(x_l8).transpose(0, 1)
                x_l8 = self.transformer_l8(x_l8)
                cls_tokens.append(x_l8[0])
            
            # Fuse with attention
            cls_combined = torch.stack(cls_tokens, dim=1)  # (B, num_modalities, embed_dim)
            attn_weights = F.softmax(torch.matmul(cls_combined, cls_combined.transpose(1, 2)), dim=-1)
            cls_attended = torch.matmul(attn_weights, cls_combined)
            cls = cls_attended.view(B, -1)
            cls = self.late_fusion(cls)
        
        # Apply classification head
        out = self.mlp_head(cls)  # (B, num_classes)
        return out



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


class MultiModalDataset(Dataset):
    def __init__(self, dataset_s2=None, dataset_s1=None, dataset_l8=None):
        self.dataset_s2 = dataset_s2
        self.dataset_s1 = dataset_s1
        self.dataset_l8 = dataset_l8
        
        # Filter out None datasets
        datasets = [d for d in [dataset_s2, dataset_s1, dataset_l8] if d is not None]
        assert len(datasets) >= 2, "At least two datasets must be provided"
        
        # Check all non-None datasets have the same length
        lengths = [len(d) for d in datasets]
        assert all(l == lengths[0] for l in lengths), \
            "All provided datasets must have the same length"
        
        # Store reference length
        self.length = lengths[0]
    
    def __len__(self):
        return self.length
    
    def __getitem__(self, idx):
        # Get data from available datasets
        label = None
        
        if self.dataset_s2 is not None:
            s2_data, s2_label = self.dataset_s2[idx]
            label = s2_label
        else:
            s2_data = None
        
        if self.dataset_s1 is not None:
            s1_data, s1_label = self.dataset_s1[idx]
            if label is not None:
                assert label == s1_label, f"Labels must match at index {idx}"
            else:
                label = s1_label
        else:
            s1_data = None
        
        if self.dataset_l8 is not None:
            l8_data, l8_label = self.dataset_l8[idx]
            if label is not None:
                assert label == l8_label, f"Labels must match at index {idx}"
            else:
                label = l8_label
        else:
            l8_data = None
        
        return (s2_data, s1_data, l8_data), label


class MultiModalDataModule(L.LightningDataModule):
    def __init__(self, train_dataset, val_dataset, test_dataset, batch_size=32):
        super().__init__()
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.test_dataset = test_dataset
        self.batch_size = batch_size

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True,
            collate_fn=custom_collate_fn,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
            collate_fn=custom_collate_fn,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
            collate_fn=custom_collate_fn,
        )


class MultiModalViT(L.LightningModule):
    def __init__(self, model_kwargs, lr, class_weights=None, use_focal_loss=False):
        super().__init__()
        self.save_hyperparameters()
        self.use_focal_loss = use_focal_loss
        self.model = MultiModalVisionTransformer(**model_kwargs)
        self.kappa = torchmetrics.CohenKappa(task="multiclass", num_classes=model_kwargs['num_classes'])
        self.f1_score = torchmetrics.F1Score(task="multiclass", num_classes=model_kwargs['num_classes'])
        self.accuracy = torchmetrics.Accuracy(task="multiclass", num_classes=model_kwargs['num_classes'])
        self.predictions = []
        self.labels_ = []
        self.lucas_ids_ = []
        if class_weights is not None:
            self.register_buffer('class_weights', torch.tensor(class_weights, dtype=torch.float32))
        else:
            self.class_weights = None
        if self.use_focal_loss:
            self.focal_loss = FocalLoss(
                alpha=self.class_weights,
                gamma=2.0
            )
        else:
            self.focal_loss = None

    def forward(self, x_s2, x_s1, x_l8):
        return self.model(x_s2, x_s1, x_l8)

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
        (s2_data, s1_data, l8_data), labels = batch
        preds = self.model(s2_data, s1_data, l8_data)
        
        if self.use_focal_loss:
            loss = self.focal_loss(preds, labels)
        elif self.class_weights is not None:
            loss = F.cross_entropy(preds, labels, weight=self.class_weights)
        else:
            loss = F.cross_entropy(preds, labels)

        # Calculate metrics
        pred_classes = preds.argmax(dim=-1)
        acc_all = (pred_classes == labels).float().mean()
        kappa = self.kappa(pred_classes, labels)
        f1_score = self.f1_score(pred_classes, labels)
        
        # Calculate entropy
        softmax_probs = F.softmax(preds, dim=1)
        entropy = -(softmax_probs * torch.log(softmax_probs + 1e-8)).sum(dim=1).mean()
        
        acc = self.accuracy(pred_classes, labels)
        
        # Store predictions for test mode
        if mode == "test":
            self.predictions.append(pred_classes.detach().cpu())
            self.labels_.append(labels.detach().cpu())
        
        # Log metrics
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


def train_model(dm, model_kwargs, lr=3e-4, class_weights=None, log_path="test", version=None, use_focal_loss=False):
    logger = TensorBoardLogger(
        save_dir=log_path,
        name="fusion1",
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

    model = MultiModalViT(model_kwargs=model_kwargs, lr=lr, class_weights=class_weights, use_focal_loss=use_focal_loss)
    
    # Count and print total parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    #print(f"Total parameters: {total_params:,}")
    #print(f"Trainable parameters: {trainable_params:,}")
    #print(f"Non-trainable parameters: {total_params - trainable_params:,}")
    
    # Log hyperparameters
    logger.log_hyperparams({
        "learning_rate": lr,
        "fusion_type": model_kwargs["fusion_type"],
        "embed_dim": model_kwargs["embed_dim"],
        "hidden_dim": model_kwargs["hidden_dim"],
        "num_heads": model_kwargs["num_heads"],
        "num_layers": model_kwargs["num_layers"],
        "dropout": model_kwargs["dropout"],
        "batch_size": 32,
        "num_classes": model_kwargs["num_classes"],
    })
    # Train model
    trainer.fit(model, dm)
    # Evaluate model
    # Load the best model for testing
    if f1_checkpoint.best_model_path:
        best_model = MultiModalViT.load_from_checkpoint(
            f1_checkpoint.best_model_path,
            model_kwargs=model_kwargs,
            lr=lr,
            class_weights=class_weights,
            use_focal_loss=use_focal_loss
        )
        # Test with the best model
        test_result = trainer.test(best_model, datamodule=dm, verbose=False)
        val_result = trainer.validate(best_model, datamodule=dm, verbose=False)
    else:
        # Fallback to current model if no checkpoint saved
        val_result = trainer.validate(model, datamodule=dm, verbose=False)
        test_result = trainer.test(model, datamodule=dm, verbose=False)

    if trainer.is_global_zero:
        #print("="*80)
        #print("Model checkpoints saved to:")
        if f1_checkpoint.best_model_path:
            print(f"{f1_checkpoint.best_model_path}")
        if acc_checkpoint.best_model_path:
            #print(f"{acc_checkpoint.best_model_path}")
            pass
        print("="*80)
    

    return model, {"test": test_result, "val": val_result}


def main():  
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    
    parser = argparse.ArgumentParser(description="Train Multimodal Vision Transformer on HDF5 data")
    parser.add_argument("--fusion_type", type=str, default="early", choices=["early", "middle", "late"], help="Fusion type")
    parser.add_argument("--ff", type=str, default=None, help="Prefix for HDF5 files (e.g., 'h5cpx2')")
    parser.add_argument("--ff2", type=str, default=None, help="Prefix for HDF5 files (e.g., 'h5cpx2')")
    parser.add_argument("--use_s1", action="store_true", default=False, help="Use S1 data if available (default: False)")
    parser.add_argument("--use_l8", action="store_true", default=False, help="Use L8 data if available (default: True)")
    parser.add_argument("--use_s2", action="store_true", default=False, help="Use S2 data if available (default: True)")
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
    parser.add_argument("--cpx", action="store_true", default=False)

    args = parser.parse_args()
    ff = args.ff
    train_f = h5py.File(f'/p/scratch/geofm4eo/maddonni1/Sen4Map_Data/{ff}_train.h5', 'r')
    val_f = h5py.File(f'/p/scratch/geofm4eo/maddonni1/Sen4Map_Data/{ff}_val.h5', 'r')
    test_f = h5py.File(f'/p/scratch/geofm4eo/maddonni1/Sen4Map_Data/{ff}_test.h5', 'r')


    if args.ff2 is not None:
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

    def cpx2_in_memory(h5_file):
        # Check if h5_file is already a dictionary (processed data)
        if isinstance(h5_file, dict):
            data = h5_file
            for key in list(data.keys()):
                if key.startswith('inputs'):
                    # Assuming 'inputs_w' is in shape (N, T, C, W, W)
                    inputs_w = data[key]
                    # Extract center pixel (assuming W=3)
                    center_pixel = inputs_w[:, :, :, 1, 1]  # shape (N, T, C)
                    data[key] = center_pixel
            return data

        # Original logic for h5py.File objects
        with h5py.File(h5_file, 'r') if isinstance(h5_file, str) else h5_file as f:
            data = {k: f[k][:] for k in f.keys()}

            for key in list(data.keys()):
                if key.startswith('inputs'):
                    # Assuming 'inputs_w' is in shape (N, T, C, W, W)
                    inputs_w = data[key]
                    # Extract center pixel (assuming W=3)
                    center_pixel = inputs_w[:, :, :, 1, 1]  # shape (N, T, C)
                    data[key] = center_pixel
            return data

    if args.cpx:
        train_f = cpx2_in_memory(train_f)
        val_f = cpx2_in_memory(val_f)
        test_f = cpx2_in_memory(test_f)


    def make_dataset2(h5file, inputs_key, q_low, q_high):
        return MyHDF5Dataset2(
            h5file,
            drop_bands=args.drop_bands,
            return_lucas_ids=False,
            swap_channels_time=args.swap_channels_time,
            normalize=not args.no_normalize,
            inputs_key=inputs_key,
            q_low=q_low, q_high=q_high
        )

    # Create individual datasets for each modality
    train_dataset_s2 = None
    val_dataset_s2 = None
    test_dataset_s2 = None
    
    if args.use_s2 and 'inputs_s2' in train_f:
        inputs_key_s2 = 'inputs_s2'
        all_data = np.concatenate([train_f[inputs_key_s2][:], val_f[inputs_key_s2][:], test_f[inputs_key_s2][:]], axis=0)
        q_low_s2, q_high_s2 = quantiles2(all_data, p1=args.q2_p1, p2=args.q2_p2, mod=args.q2_mod)
        train_dataset_s2 = make_dataset2(train_f, inputs_key_s2, q_low_s2, q_high_s2)
        val_dataset_s2 = make_dataset2(val_f, inputs_key_s2, q_low_s2, q_high_s2)
        test_dataset_s2 = make_dataset2(test_f, inputs_key_s2, q_low_s2, q_high_s2)

    # Check if S1 data is available and user wants to use it
    train_dataset_s1 = None
    val_dataset_s1 = None 
    test_dataset_s1 = None
    
    if args.use_s1 and 'inputs_s1' in train_f:
        inputs_key_s1 = 'inputs_s1'
        all_data = np.concatenate([train_f[inputs_key_s1][:], val_f[inputs_key_s1][:], test_f[inputs_key_s1][:]], axis=0)
        q_low_s1, q_high_s1 = quantiles2(all_data, p1=args.q2_p1, p2=args.q2_p2, mod=args.q2_mod)
        train_dataset_s1 = make_dataset2(train_f, inputs_key_s1, q_low_s1, q_high_s1)
        val_dataset_s1 = make_dataset2(val_f, inputs_key_s1, q_low_s1, q_high_s1)
        test_dataset_s1 = make_dataset2(test_f, inputs_key_s1, q_low_s1, q_high_s1)
        #print("Using S1 data")
    else:
        if args.use_s1:
            print("Warning: S1 data requested but not found in HDF5 files. Proceeding without S1.")
        args.use_s1 = False

    train_dataset_l8 = None
    val_dataset_l8 = None
    test_dataset_l8 = None
    
    if args.use_l8 and 'inputs_l8' in train_f:
        inputs_key_l8 = 'inputs_l8'
        all_data = np.concatenate([train_f[inputs_key_l8][:], val_f[inputs_key_l8][:], test_f[inputs_key_l8][:]], axis=0)
        q_low_l8, q_high_l8 = quantiles2(all_data, p1=args.q2_p1, p2=args.q2_p2, mod=args.q2_mod)
        train_dataset_l8 = make_dataset2(train_f, inputs_key_l8, q_low_l8, q_high_l8)
        val_dataset_l8 = make_dataset2(val_f, inputs_key_l8, q_low_l8, q_high_l8)
        test_dataset_l8 = make_dataset2(test_f, inputs_key_l8, q_low_l8, q_high_l8)
    else:
        if args.use_l8:
            print("Warning: L8 data requested but not found in HDF5 files. Proceeding without L8.")
        args.use_l8 = False

    # Verify at least 2 modalities are active
    active_modalities = sum([args.use_s2, args.use_s1, args.use_l8])
    assert active_modalities >= 2, "At least two modalities must be enabled"
    

    # Create multimodal datasets
    train_dataset = MultiModalDataset(train_dataset_s2, train_dataset_s1, train_dataset_l8)
    val_dataset = MultiModalDataset(val_dataset_s2, val_dataset_s1, val_dataset_l8)
    test_dataset = MultiModalDataset(test_dataset_s2, test_dataset_s1, test_dataset_l8)


    dm = MultiModalDataModule(train_dataset, val_dataset, test_dataset, batch_size=32)

    LOG_PATH = os.environ.get("PATH_CHECKPOINT", "test")
    class_weights = calculate_class_weights(train_dataset, num_classes=args.num_classes, strategy=args.class_weights_strategy)
    #INPUT_DIM = train_dataset[0][0].shape[-1]
    N_PATCHES = train_dataset[0][0][0].shape[0] if train_dataset[0][0][0] is not None else \
                (train_dataset[0][0][1].shape[0] if train_dataset[0][0][1] is not None else train_dataset[0][0][2].shape[0])
    
    # Get input dimensions
    INPUT1_DIM = train_dataset_s2[0][0].shape[-1] if train_dataset_s2 is not None else 0
    INPUT2_DIM = train_dataset_s1[0][0].shape[-1] if train_dataset_s1 is not None else 0
    INPUT3_DIM = train_dataset_l8[0][0].shape[-1] if train_dataset_l8 is not None else 0
    

    # Model configuration
    model_kwargs = {
        "input1_dim": INPUT1_DIM,
        "input2_dim": INPUT2_DIM,
        "input3_dim": INPUT3_DIM,
        "embed_dim": args.embed_dim,
        "hidden_dim": args.hidden_dim,
        "num_heads": args.num_heads,
        "num_layers": args.num_layers,
        "num_patches": N_PATCHES,
        "num_classes": args.num_classes,
        "dropout": args.dropout,
        "fusion_type": args.fusion_type,
        "use_s1": args.use_s1,
        "use_l8": args.use_l8,
        "use_s2": args.use_s2,
    }

    # Build version name based on active modalities
    modality_str = ""
    if args.use_s2:
        modality_str += "s2"
    if args.use_s1:
        modality_str += "s1"
    if args.use_l8:
        modality_str += "l8"

    version_out = f"{args.fusion_type}_{modality_str}_{args.tb_name}" if args.tb_name else f"{args.fusion_type}_{modality_str}"

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    # Train model
    model, results = train_model(
        dm=dm,
        model_kwargs=model_kwargs,
        lr=3e-4,
        class_weights=class_weights,
        use_focal_loss=args.use_focal_loss,
        log_path=LOG_PATH,
        version=f"{args.fusion_type}_{modality_str}_{timestamp}"
    )

if __name__ == "__main__":
    main()