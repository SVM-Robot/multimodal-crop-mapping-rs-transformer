# --> Adaptation of PRESTO Foundation Model
import presto
import torch
import h5py
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from einops import rearrange
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix
import numpy as np
import pandas as pd
import os
import json
import datetime
from utils.utils_data import calculate_class_weights, label_lc_filter_h5_in_memory, filter_lu_h5_in_memory, merge_h5_files2
from utils.utils_data import min_max_normalize2, quantiles2, MyHDF5Dataset2
import tqdm
import argparse

class FocalLoss(torch.nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        if alpha is not None:
            self.register_buffer('alpha', torch.tensor(alpha, dtype=torch.float32))
        else:
            self.alpha = None
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # Ensure alpha is on the same device as inputs
        alpha = self.alpha
        if alpha is not None:
            alpha = alpha.to(inputs.device)
        
        ce_loss = F.cross_entropy(inputs, targets, weight=alpha, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

def merge_datasets(ds1, ds2):
    class MergedDataset(Dataset):
        def __init__(self, ds1, ds2):
            self.ds1 = ds1
            self.ds2 = ds2
            assert len(ds1) == len(ds2), "Datasets must be of the same length"

        def __len__(self):
            return len(self.ds1)

        def __getitem__(self, idx):
            inputs1, label, latlon = self.ds1[idx]
            inputs2, _, _ = self.ds2[idx]  # Assuming labels and latlons are the same
            return (inputs1, inputs2), label, latlon

    return MergedDataset(ds1, ds2)


def plot_classification_report(report_dict, title="Classification Report", classes=16, crop_names_csv=None, save_png=None, display_report=False):

    crop_names = crop_names_csv
    # Load crop names mapping
    crop_names_df = pd.read_csv(crop_names)
    crop_name_mapping = dict(zip(crop_names_df['id'], crop_names_df['name']))
    
    # Extract class-specific data from report_dict
    class_data = []
    class_names = []
    
    # Get class data (excluding 'accuracy', 'macro avg', 'weighted avg')
    for key in report_dict:
        if key not in ['accuracy', 'macro avg', 'weighted avg']:
            class_names.append(key)
            class_data.append({
                'Class': key,
                'precision': report_dict[key]['precision'],
                'recall': report_dict[key]['recall'],
                'f1-score': report_dict[key]['f1-score'],
                'support': report_dict[key]['support']
            })
    
    # Add summary rows
    class_data.append({
        'Class': 'accuracy',
        'precision': '',
        'recall': '',
        'f1-score': report_dict['accuracy'],
        'support': report_dict['weighted avg']['support']
    })
    class_data.append({
        'Class': 'macro avg',
        'precision': report_dict['macro avg']['precision'],
        'recall': report_dict['macro avg']['recall'],
        'f1-score': report_dict['macro avg']['f1-score'],
        'support': report_dict['macro avg']['support']
    })
    class_data.append({
        'Class': 'weighted avg',
        'precision': report_dict['weighted avg']['precision'],
        'recall': report_dict['weighted avg']['recall'],
        'f1-score': report_dict['weighted avg']['f1-score'],
        'support': report_dict['weighted avg']['support']
    })
    
    # Convert to DataFrame
    report_df = pd.DataFrame(class_data)
    
    # Replace Class_X with actual crop names if mapping provided
    if crop_name_mapping is not None:
        for i, class_name in enumerate(report_df['Class']):
            if isinstance(class_name, str) and class_name.startswith('Class_'):
                try:
                    class_id = int(class_name.split('_')[1])
                    if class_id in crop_name_mapping:
                        report_df.loc[i, 'Class'] = str(class_id) + " - " + crop_name_mapping[class_id]
                except Exception:
                    pass
    
    # Round numeric columns to 2 decimal places
    report_df_rounded = report_df.copy()
    for col in ['precision', 'recall', 'f1-score']:
        report_df_rounded[col] = report_df_rounded[col].apply(
            lambda x: f"{x:.2f}" if isinstance(x, (int, float)) and x != '' else x
        )
    
    # Convert support to int where possible
    report_df_rounded['support'] = report_df_rounded['support'].apply(
        lambda x: int(x) if isinstance(x, (int, float)) and x != '' else x
    )
    
    # Add empty row before summary statistics
    empty_row = pd.Series({col: "" for col in report_df_rounded.columns})
    report_df_final = pd.concat([
        report_df_rounded.iloc[:classes],
        pd.DataFrame([empty_row]),
        report_df_rounded.iloc[classes:]
    ], ignore_index=True)
    
    # Style the table
    numeric_cols = ['precision', 'recall', 'f1-score', 'support']
    styled_table = (
        report_df_final
        .style
        .hide_index()
        .set_table_styles([
            {'selector': 'th.col_heading', 'props': [('text-align', 'center')]},
            {'selector': 'th.col_heading.level0.col0', 'props': [('text-align', 'left !important')]},
            {'selector': 'td.col0', 'props': [('text-align', 'left !important')]},
            {'selector': 'td', 'props': [('vertical-align', 'middle')]},
        ], overwrite=False)
        .set_properties(subset=['Class'], **{'text-align': 'left'})
        .set_properties(subset=numeric_cols, **{'text-align': 'right'})
    )
    
    if save_png:
        try:
            import dataframe_image as dfi
            dfi.export(styled_table, save_png, table_conversion="matplotlib")
        except ImportError:
            print("dataframe_image not available. Install with: pip install dataframe_image")
    
    if display_report:
        from IPython.display import display
        display(styled_table)
    
    return styled_table



parser = argparse.ArgumentParser(description='Finetune PRESTO with central pixel')
parser.add_argument('--ff', type=str, default='s2_1822d')
parser.add_argument('--epochs', type=int, default=10)
parser.add_argument('--s2s1', default=False, action='store_true', help='Use S2 and S1 data')
parser.add_argument('--no_latlon', default=False, action='store_true', help='Do not use latlon')
args = parser.parse_args()

ff = args.ff

train_f = h5py.File(f'/p/scratch/geofm4eo/maddonni1/Sen4Map_Data/{ff}_train.h5', 'r')
val_f = h5py.File(f'/p/scratch/geofm4eo/maddonni1/Sen4Map_Data/{ff}_val.h5', 'r')
test_f = h5py.File(f'/p/scratch/geofm4eo/maddonni1/Sen4Map_Data/{ff}_test.h5', 'r')

with open('/p/project1/geofm4eo/maddonni1/crop-stats/step2/crops_yaml/cropland2b.json', "r") as f:
    label_mapping = json.load(f)
    num_classes = max(label_mapping.values())

train_f = label_lc_filter_h5_in_memory(train_f, label_mapping)
val_f = label_lc_filter_h5_in_memory(val_f, label_mapping)
test_f = label_lc_filter_h5_in_memory(test_f, label_mapping) 

train_f = filter_lu_h5_in_memory(train_f, lu_values=['U370', 'U113'])
val_f = filter_lu_h5_in_memory(val_f, lu_values=['U370', 'U113'])
test_f = filter_lu_h5_in_memory(test_f, lu_values=['U370', 'U113'])

if args.s2s1:
    # S2
    key1 = 'inputs_s2'
    # inputs are 3x3 patches, so (N, 12, C, 3, 3), we want only central pixel
    train_f[key1] = train_f[key1][:, :, :, 1, 1]
    val_f[key1] = val_f[key1][:, :, :, 1, 1]
    test_f[key1] = test_f[key1][:, :, :, 1, 1]
    print(train_f[key1].shape, val_f[key1].shape, test_f[key1].shape)
    all_data1 = np.concatenate([train_f[key1][:], val_f[key1][:], test_f[key1][:]], axis=0)
    q_low1, q_high1 = quantiles2(all_data1, p1=0.1, p2=90, mod=False)
    def make_dataset2(h5file):
        return MyHDF5Dataset2(
            h5file,
            ret_latlons=True,
            return_lucas_ids=False,
            inputs_key=key1,
            q_low=q_low1, q_high=q_high1
        )
    train_dataset1 = make_dataset2(train_f)
    val_dataset1 = make_dataset2(val_f)
    test_dataset1 = make_dataset2(test_f)

    # S1
    key2 = 'inputs_s1'
    train_f[key2] = train_f[key2][:, :, :, 1, 1]
    val_f[key2] = val_f[key2][:, :, :, 1, 1]
    test_f[key2] = test_f[key2][:, :, :, 1, 1]
    print(train_f[key2].shape, val_f[key2].shape, test_f[key2].shape)
    all_data2 = np.concatenate([train_f[key2][:], val_f[key2][:], test_f[key2][:]], axis=0)
    q_low2, q_high2 = quantiles2(all_data2, p1=0.1, p2=90, mod=False)
    def make_dataset2(h5file):
        return MyHDF5Dataset2(
            h5file,
            ret_latlons=True,
            return_lucas_ids=False,
            inputs_key=key2,
            q_low=q_low2, q_high=q_high2
        )
    train_dataset2 = make_dataset2(train_f)
    val_dataset2 = make_dataset2(val_f)
    test_dataset2 = make_dataset2(test_f)

    train_dataset = merge_datasets(train_dataset1, train_dataset2)
    val_dataset = merge_datasets(val_dataset1, val_dataset2)
    test_dataset = merge_datasets(test_dataset1, test_dataset2)

else:
    all_data = np.concatenate([train_f['inputs'][:], val_f['inputs'][:], test_f['inputs'][:]], axis=0)
    q_low, q_high = quantiles2(all_data, p1=0.1, p2=90, mod=False)
    def make_dataset2(h5file):
        return MyHDF5Dataset2(
            h5file,
            ret_latlons=True,
            return_lucas_ids=False,
            inputs_key='inputs',
            q_low=q_low, q_high=q_high
        )
    train_dataset = make_dataset2(train_f)
    val_dataset = make_dataset2(val_f)
    test_dataset = make_dataset2(test_f)

# Create dataloaders
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32)
test_loader = DataLoader(test_dataset, batch_size=32)


def prepare_batch(batch_inputs, batch_labels):
    # Presto expects (B, T, C)

    if args.s2s1:
        s2 = batch_inputs[0]
        s1 = batch_inputs[1]
        batch_size = s2.shape[0]
        # Prepare lists to collect processed inputs
        x_list, mask_list, dw_list = [], [], []
        for i in range(batch_size):
            # For each sample, process with Presto's utility
            x, mask, dw = presto.construct_single_presto_input(
                s2=s2[i],  # shape (12, 10)
                s2_bands=['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12'],
                s1=s1[i],  # shape (12, 2)
                s1_bands=['VV', 'VH'],
                normalize=False
            )
            x_list.append(x)
            mask_list.append(mask)
            dw_list.append(dw)
    else:
        s2 = batch_inputs
        batch_size = s2.shape[0]
        # Prepare lists to collect processed inputs
        x_list, mask_list, dw_list = [], [], []
        for i in range(batch_size):
            # For each sample, process with Presto's utility
            x, mask, dw = presto.construct_single_presto_input(
                s2=s2[i],  # shape (12, 10)
                s2_bands=['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12'],
                normalize=False
            )
            x_list.append(x)
            mask_list.append(mask)
            dw_list.append(dw)

    # Stack to get batch tensors
    x = torch.stack(x_list, dim=0)      # (B, 12, 17)
    mask = torch.stack(mask_list, dim=0)
    dw = torch.stack(dw_list, dim=0)
    dw = dw.long()

    latlons = torch.zeros((batch_size, 2))
    month = torch.zeros(batch_size, dtype=torch.long)

    return x, batch_labels, dw, latlons, mask, month



# Initialize pretrained model
pretrained_model = presto.Presto.load_pretrained()
pretrained_model.eval()

# Create finetuning model
model = pretrained_model.construct_finetuning_model(
    num_outputs=num_classes,
    regression=False
)

# Training loop
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)


use_focal_loss = True
if use_focal_loss:
    class_weights = calculate_class_weights(train_dataset, num_classes=num_classes, strategy="focal")
    criterion = FocalLoss(alpha=class_weights, gamma=2.0)
else:
    class_weights = None
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32) if class_weights is not None else None)

# Move criterion to device
criterion = criterion.to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

num_epochs = args.epochs
train_losses = []
val_losses = []

for epoch in tqdm.tqdm(range(num_epochs)):
    model.train()
    train_loss = 0
    correct = 0
    total = 0
    
    for batch_inputs, batch_labels, batch_latlon in train_loader:
        
        # --> Prepare inputs
        inputs, labels, dw, latlons, mask, month = prepare_batch(batch_inputs, batch_labels)
        inputs, labels, dw, latlons, mask, month = inputs.to(device), labels.to(device), dw.to(device), latlons.to(device), mask.to(device), month.to(device)
        batch_latlon = batch_latlon.to(device)
        
        optimizer.zero_grad()
        
        # --> Forward pass
        latlon = latlons if args.no_latlon else batch_latlon
        outputs = model(inputs, dynamic_world=dw, latlons=latlon, mask=mask, month=month)
        loss = criterion(outputs, labels)
        # --> Backward pass
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
    train_losses.append(train_loss / len(train_loader) if len(train_loader) else 0)
    
    
    # --> Validation
    model.eval()
    val_loss = 0
    correct = 0 
    total = 0
    
    all_labels = []
    all_predictions = []
    
    with torch.no_grad():
        for batch_inputs, batch_labels, batch_latlon in val_loader:
            inputs, labels, dw, latlons, mask, month = prepare_batch(batch_inputs, batch_labels)
            inputs, labels = inputs.to(device), labels.to(device)
            dw, latlons, mask, month = dw.to(device), latlons.to(device), mask.to(device), month.to(device)
            batch_latlon = batch_latlon.to(device)
            
            latlon = latlons if args.no_latlon else batch_latlon
            outputs = model(inputs, dynamic_world=dw, latlons=latlon, mask=mask, month=month)
            loss = criterion(outputs, labels)
            
            val_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())
            
    val_losses.append(val_loss / len(val_loader) if len(val_loader) else 0)

# --> Calculate accuracy and F1 score for validation
accuracy = accuracy_score(all_labels, all_predictions) if all_labels else 0
f1 = f1_score(all_labels, all_predictions, average='weighted') if all_labels else 0

report = classification_report(all_labels, all_predictions) if all_labels else ""

# Test Evaluation
model.eval()
test_loss = 0
correct = 0 
total = 0


timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
# Save model checkpoint
checkpoint_dir = "/p/project1/geofm4eo/maddonni1/crop-stats/sbatching/0_out_extra/checkpoints"
os.makedirs(checkpoint_dir, exist_ok=True)
checkpoint_path = os.path.join(checkpoint_dir, f"presto_{timestamp}.pth")

# Save only model state_dict
torch.save(model.state_dict(), checkpoint_path)
print(f"Model checkpoint saved: {checkpoint_path}")

# Initialize lists for test evaluation
test_labels = []
test_predictions = []

with torch.no_grad():
    for batch_inputs, batch_labels, batch_latlon in test_loader:
        inputs, labels, dw, latlons, mask, month = prepare_batch(batch_inputs, batch_labels)
        inputs, labels = inputs.to(device), labels.to(device)
        dw, latlons, mask, month = dw.to(device), latlons.to(device), mask.to(device), month.to(device)
        batch_latlon = batch_latlon.to(device)
        
        latlon = latlons if args.no_latlon else batch_latlon
        outputs = model(inputs, dynamic_world=dw, latlons=latlon, mask=mask, month=month)
        loss = criterion(outputs, labels)
        
        test_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        test_labels.extend(labels.cpu().numpy())
        test_predictions.extend(predicted.cpu().numpy())

test_acc = 100. * correct / total if total else 0

# Calculate accuracy and F1 score for test
test_accuracy = accuracy_score(test_labels, test_predictions) if test_labels else 0
test_f1 = f1_score(test_labels, test_predictions, average='weighted') if test_labels else 0

# Generate classification report for test
test_report = classification_report(test_labels, test_predictions) if test_labels else ""

print("Test Report:\n", test_report)

# calculate and print also kappa
from sklearn.metrics import cohen_kappa_score
kappa = cohen_kappa_score(test_labels, test_predictions) if test_labels else 0
print(f"Test Cohen's Kappa: {kappa}")

timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
print(f"{timestamp}")

class_names = [f'Class_{i}' for i in range(1, 17)]
report_dict = classification_report(
    test_labels, 
    test_predictions, 
    target_names=class_names,
    digits=4,
    output_dict=True
) if test_labels else {}

a = plot_classification_report(
    report_dict,
    title='Presto - Val',
    display_report=False,
    crop_names_csv='/p/project1/geofm4eo/maddonni1/crop-stats/step2/crops_yaml/cropland2b_names.csv',
    save_png=f'/p/project1/geofm4eo/maddonni1/crop-stats/sbatching/0_out_extra/presto_report_{timestamp}.png'
)

# --- save confusion matrix (normalized) as CSV and PNG ---
try:
    if test_labels:
        cm = confusion_matrix(test_labels, test_predictions)
        cm_norm = confusion_matrix(test_labels, test_predictions, normalize='true')
        df_cm = pd.DataFrame(cm_norm, index=class_names[:cm_norm.shape[0]], columns=class_names[:cm_norm.shape[1]])
        out_dir = "/p/project1/geofm4eo/maddonni1/crop-stats/sbatching/0_out_extra"
        os.makedirs(out_dir, exist_ok=True)
        cm_csv = os.path.join(out_dir, f"confusion_matrix_{timestamp}.csv")
        df_cm.to_csv(cm_csv, index=True)
        print(f"Saved confusion matrix CSV: {cm_csv}")

        # Save heatmap PNG
        try:
            import seaborn as sns
            import matplotlib.pyplot as plt
            cm_dir = os.path.join(out_dir, "cm")
            os.makedirs(cm_dir, exist_ok=True)
            save_png_cm = os.path.join(cm_dir, f"confusion_matrix_{timestamp}.png")
            plt.figure(figsize=(12, 10))
            sns.heatmap(df_cm, annot=True, fmt=".2f", cmap="viridis", cbar=True,
                        xticklabels=df_cm.columns, yticklabels=df_cm.index)
            plt.title(f"Confusion Matrix (normalized) - {timestamp}")
            plt.xlabel("Predicted")
            plt.ylabel("True")
            plt.tight_layout()
            plt.savefig(save_png_cm)
            plt.close()
            print(f"Saved confusion matrix PNG: {save_png_cm}")
        except Exception as e:
            print("Could not save confusion matrix PNG (seaborn/matplotlib error):", e)
    else:
        print("No test labels available, skipping confusion matrix save.")
except Exception as e:
    print("Failed to compute/save confusion matrix:", e)

# plot losses
import matplotlib.pyplot as plt
plt.figure(figsize=(10, 5))
plt.plot(train_losses, label='Train Loss', marker='o')
plt.plot(val_losses, label='Validation Loss', marker='x')
plt.title('Presto')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid()
plt.savefig(f'/p/project1/geofm4eo/maddonni1/crop-stats/sbatching/0_out_extra/presto_losses_{timestamp}.png')
#plt.show()