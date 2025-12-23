import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import h5py
import json


def ff_to_ds(ff, label_mapping=None):

    if label_mapping is None:
        with open('/p/project1/geofm4eo/maddonni1/crop-stats/step2/crops_yaml/cropland2b.json', "r") as f:
            label_mapping = json.load(f)

    train_f = h5py.File(f'/p/scratch/geofm4eo/maddonni1/Sen4Map_Data/{ff}_train.h5', 'r')
    val_f = h5py.File(f'/p/scratch/geofm4eo/maddonni1/Sen4Map_Data/{ff}_val.h5', 'r')
    test_f = h5py.File(f'/p/scratch/geofm4eo/maddonni1/Sen4Map_Data/{ff}_test.h5', 'r')

    train_f = label_lc_filter_h5_in_memory(train_f, label_mapping)
    val_f = label_lc_filter_h5_in_memory(val_f, label_mapping)
    test_f = label_lc_filter_h5_in_memory(test_f, label_mapping) 

    train_f = filter_lu_h5_in_memory(train_f, lu_values=['U370', 'U113'])
    val_f = filter_lu_h5_in_memory(val_f, lu_values=['U370', 'U113'])
    test_f = filter_lu_h5_in_memory(test_f, lu_values=['U370', 'U113'])

    return train_f, val_f, test_f


def quantiles2(data, p1=0.1, p2=99.9, mod=False):
    # replace 0 values with NaN
    data = np.where(data == 0, np.nan, data)
    # Use nanpercentile to ignore NaN values
    q_low = np.nanpercentile(data, p1, axis=(0, 1))  # shape (C,)
    q_high = np.nanpercentile(data, p2, axis=(0, 1))  # shape (C,)
    # round to 1 decimal place
    q_low = np.round(q_low, 3)
    q_high = np.round(q_high, 3)

    if mod:
        # --> !!
        q_low = np.zeros_like(q_low)
        # --> !!
    
    return q_low, q_high

    
def min_max_normalize2(tensor, q_low, q_hi, denormalize=False):

    # these were the original quantiles values for Sentinel-2
    #q_low = [67.0, 122.0, 93.27, 158.5, 160.77, 174.27, 162.27, 149.0, 84.5, 66.27]
    #q_hi = [2089.0, 2598.45, 3214.5, 3620.45, 4033.61, 4613.0, 4825.45, 4945.72, 5140.84, 4414.45]

    dtype = tensor.dtype
    device = tensor.device
    num_channels = tensor.shape[1]  # Assumes shape is (T, C) or (T, C, H, W)
    
    # Handle different tensor shapes
    if tensor.dim() == 2:  # Shape: (T, C) 
        spatial_dims = False
    elif tensor.dim() == 4:  # Shape: (T, C, H, W) e.g., (T, C, 3, 3)
        spatial_dims = True
    else:
        raise ValueError(f"Unsupported tensor shape: {tensor.shape}")

    if num_channels == 2:
        #convert_from_linear = True

        # we don't need to convert from linear to dB because we already did it when loading the data
        #if not denormalize:
            #tensor = 10 ** (tensor / 10.0)

        convert_from_linear = False
    else:
        convert_from_linear = False
                
    q_low = torch.as_tensor(q_low, dtype=dtype, device=device)
    q_hi = torch.as_tensor(q_hi, dtype=dtype, device=device)
    
    # Reshape bounds based on tensor dimensions
    if spatial_dims:  # For (T, C, H, W)
        q_low = q_low.reshape(1, num_channels, tensor.shape[2], tensor.shape[3])  # Shape: (1, C, H, W)
        q_hi = q_hi.reshape(1, num_channels, tensor.shape[2], tensor.shape[3])    # Shape: (1, C, H, W)
    else:  # For (T, C) or (T, C*F)
        q_low = q_low.reshape(1, -1)        # Shape: (1, C) or (1, C*F)
        q_hi = q_hi.reshape(1, -1)          # Shape: (1, C) or (1, C*F)
    
    y = torch.exp(torch.tensor(-12.0, dtype=dtype, device=device))
    
    if denormalize:
        # Reverse the normalization: tensor = (tensor * (q_hi - q_low + y)) + q_low
        denormalized = tensor * (q_hi - q_low + y) + q_low
        
        # Convert back from linear scale to dB for Sentinel-1 if needed
        if convert_from_linear:
            denormalized = 10.0 * torch.log10(denormalized)
        
        return denormalized
    else:
        # Original normalization
        tensor = (tensor - q_low) / (q_hi - q_low + y)
        return tensor


def downsample_s2_to_match_l8_resolution_aware(s2_patch):
    import cv2
    import numpy as np
    """
    Downsample S2 patches to match L8 30m resolution, accounting for different S2 band resolutions
    
    Args:
        s2_patch: S2 data with shape (T, C, 3, 3) where bands are ['B2','B3','B4','B5','B6','B7','B8','B8A','B11','B12']
    
    Returns:
        Downsampled S2 patch with shape (T, C) - single pixel per timestep
    """
    T, C, H, W = s2_patch.shape
    
    # S2 band resolution mapping for your specific bands
    # ['B2','B3','B4','B5','B6','B7','B8','B8A','B11','B12']
    s2_band_resolutions = [10, 10, 10, 20, 20, 20, 10, 20, 20, 20]  # meters
    
    downsampled = np.zeros((T, C), dtype=s2_patch.dtype)
    
    for t in range(T):
        for c in range(C):
            resolution = s2_band_resolutions[c]
            
            if resolution == 10:
                # 10m bands (B2, B3, B4, B8): Average all 9 pixels to simulate 30m
                downsampled[t, c] = np.mean(s2_patch[t, c])
                
            elif resolution == 20:
                # 20m bands (B5, B6, B7, B8A, B11, B12): Use center pixel (closest to 30m)
                center_idx = H // 2  # = 1 for 3x3 grid
                downsampled[t, c] = s2_patch[t, c, center_idx, center_idx]
    
    return downsampled


class MyHDF5Dataset2(Dataset):
    
    def __init__(self, h5_file, inputs_key='inputs', drop_bands=None, return_lucas_ids=False, ret_latlons=False, swap_channels_time=False, normalize=True, q_low=None, q_high=None, downsample_s2=False, return_modality=False):
        self.h5_file = h5_file
        self.inputs_key = inputs_key
        self.drop_bands = drop_bands
        self.return_lucas_ids = return_lucas_ids
        self.ret_latlons = ret_latlons
        self.swap_channels_time = swap_channels_time
        self.normalize = normalize
        self.q_low = q_low
        self.q_high = q_high
        self.downsample_s2 = downsample_s2
        self.return_modality = return_modality

        # Calculate quantiles on the correct data structure
        if self.normalize and q_low is not None and q_high is not None:
            if self.downsample_s2:
                # If downsampling, quantiles should be for single pixels, not patches
                # You need to recalculate these from your downsampled training data
                #print("Warning: Using patch quantiles for downsampled data - consider recalculating")
                # Convert patch quantiles to single pixel quantiles (approximation)
                if len(q_low.shape) > 1:  # If q_low has spatial dimensions
                    self.q_low = np.mean(q_low.reshape(q_low.shape[0], -1), axis=1)  # Average over spatial dims
                    self.q_high = np.mean(q_high.reshape(q_high.shape[0], -1), axis=1)
                else:
                    self.q_low = q_low
                    self.q_high = q_high
            else:
                self.q_low = q_low
                self.q_high = q_high
        else:
            self.q_low = q_low
            self.q_high = q_high
        
    def __len__(self):
        return len(self.h5_file[self.inputs_key])
        
    def __getitem__(self, idx):
        labels = self.h5_file['labels'][idx] if 'labels' in self.h5_file else 0
        labels = torch.tensor(labels, dtype=torch.long).squeeze()
        labels = labels - 1
        
        inputs = self.h5_file[self.inputs_key][idx]
        inputs = torch.tensor(inputs, dtype=torch.float32)

        # DOWNSAMPLE FIRST (before normalization)
        if self.downsample_s2 and inputs.dim() == 4:
            if inputs.shape[2] == 3 and inputs.shape[3] == 3:
                inputs_np = inputs.numpy()
                inputs_np = downsample_s2_to_match_l8_resolution_aware(inputs_np)
                inputs = torch.tensor(inputs_np, dtype=torch.float32)
            else:
                print(f"Warning: Expected 3x3 patches, got {inputs.shape[2]}x{inputs.shape[3]}")

        # Now normalize with the correct quantiles
        if self.normalize:
            inputs = min_max_normalize2(inputs, self.q_low, self.q_high)

        
        if self.drop_bands is not None:
            # drop_bands should be a list of band indices to drop
            inputs = np.delete(inputs, self.drop_bands, axis=1) 

        if self.swap_channels_time:
            if inputs.dim() == 2:
                inputs = inputs.permute(1, 0)  # For 2D: swap time and channels
            elif inputs.dim() == 4:
                inputs = inputs.permute(1, 0, 2, 3)  # For 4D: swap time and channels, keep spatial dims
    

        if self.return_lucas_ids:
            lucas_ids = self.h5_file['lucas_ids'][idx]
            lucas_ids = torch.tensor(lucas_ids, dtype=torch.long)
            
            if self.return_modality:
                modality = self.h5_file['modality'][idx]
                modality = torch.tensor(modality, dtype=torch.long)
                return inputs, labels, lucas_ids, modality
                
            return inputs, labels, lucas_ids   

        if self.ret_latlons:
            lat = self.h5_file['lats'][idx]
            lon = self.h5_file['longs'][idx]
            latlons = torch.tensor([lat, lon], dtype=torch.float32)
            return inputs, labels, latlons
        
        return inputs, labels





def label_lc_filter_h5_in_memory(h5_file, label_mapping):

    if label_mapping is None or not isinstance(label_mapping, dict):
        print("Using default label mapping.")
        label_mapping = {
            'B11': 1, 'B12': 1, 'B13': 1, 'B14': 1, 'B15': 1, 'B16': 1, 'B17': 1, 'B18': 1, 'B19': 1,
            'B21': 2, 'B22': 2, 'B23': 2,
            'B34': 3, 'B35': 3, 'B36': 3, 'B37': 3, 'B31': 3, 'B32': 3, 'B33': 3,
            'B41': 4, 'B42': 4, 'B43': 4, 'B44': 4, 'B45': 4,
            'B51': 5, 'B52': 5, 'B53': 5, 'B54': 5,
            'B71': 7, 'B72': 7, 'B73': 7, 'B74': 7, 'B75': 7, 'B76': 7, 'B77': 7, 'B81': 7, 'B82': 7, 'B83': 7, 'B84': 7,
            'C10': 7, 'C21': 7, 'C22': 7, 'C23': 7, 'C31': 7, 'C32': 7, 'C33': 7, 'D10': 7, 'D20': 7,
            'B55': 8, 'E10': 8, 'E20': 8, 'E30': 8,
            'F10': 6, 'F20': 6, 'F30': 6, 'F40': 6
        }

    def map_labels(lcs, mapping):
        # Convert bytes to str if needed
        if len(lcs) > 0 and isinstance(lcs[0], bytes):
            lcs = np.array([x.decode('utf-8') for x in lcs])
        return np.array([mapping.get(str(lc), -1) for lc in lcs], dtype=np.int32)

    # Check if h5_file is already a dictionary (processed data)
    if isinstance(h5_file, dict):
        data = h5_file
        # Use 'lc' for label mapping
        mapped_labels = map_labels(data['lc'], label_mapping)
        valid_mask = mapped_labels != -1
        # Filter all datasets
        filtered_data = {k: v[valid_mask] for k, v in data.items()}
        # Update labels in filtered data
        filtered_data['labels'] = mapped_labels[valid_mask]
        return filtered_data
    
    # Original logic for h5py.File objects
    with h5py.File(h5_file, "r") if isinstance(h5_file, str) else h5_file as f:
        data = {k: f[k][:] for k in f.keys()}
        # Use 'lc' for label mapping
        mapped_labels = map_labels(data['lc'], label_mapping)
        valid_mask = mapped_labels != -1
        # Filter all datasets
        filtered_data = {k: v[valid_mask] for k, v in data.items()}
        # Update labels in filtered data
        filtered_data['labels'] = mapped_labels[valid_mask]

    return filtered_data


def filter_lu_h5_in_memory(h5_file, lu_values=None):
    # Check if h5_file is already a dictionary (processed data)
    if isinstance(h5_file, dict):
        data = h5_file
        if lu_values is not None:
            # Handle bytes data properly
            lu1_data = data['lu']
            lu1_decoded = [item.decode('utf-8') if isinstance(item, bytes) else str(item) for item in lu1_data]
            
            # Create mask to exclude samples with lu1 values in lu_values
            valid_mask = ~np.isin(lu1_decoded, lu_values)
        else:
            # If no lu_values specified, keep all samples
            valid_mask = np.ones(len(data['lu']), dtype=bool)

        filtered_data = {k: v[valid_mask] for k, v in data.items()}
        return filtered_data
    
    # Original logic for h5py.File objects
    with h5py.File(h5_file, 'r') if isinstance(h5_file, str) else h5_file as f:
        data = {k: f[k][:] for k in f.keys()}

        if lu_values is not None:
            # Handle bytes data properly
            lu1_data = data['lu']
            lu1_decoded = [item.decode('utf-8') for item in lu1_data]
            
            # Create mask to exclude samples with lu1 values in lu_values
            valid_mask = ~np.isin(lu1_decoded, lu_values)
        else:
            # If no lu_values specified, keep all samples
            valid_mask = np.ones(len(data['lu']), dtype=bool)

        filtered_data = {k: v[valid_mask] for k, v in data.items()}

    return filtered_data

def calculate_class_weights(train_dataset, num_classes=8, strategy='balanced', label_index=1):

    if strategy == 'none':
        return None
    all_labels = []
    for i in range(len(train_dataset)):
        #_, label = train_dataset[i]
        label = train_dataset[i][label_index]
        all_labels.append(label.item())
    all_labels = np.array(all_labels)
    class_counts = np.bincount(all_labels, minlength=num_classes)
    
    if strategy == 'balanced':
        total_samples = len(all_labels)
        class_weights = total_samples / (num_classes * class_counts + 1e-6)
    elif strategy == 'focal':
        total_samples = len(all_labels)
        class_weights = (total_samples / (class_counts + 1e-6)) ** 0.5
    elif strategy == 'custom':
        # Use boost factors directly since baseline uses no weights
        if num_classes == 16:
            # Direct boost factors based on performance from classification report
            class_weights1 = np.array([1.0, 1.5, 1.2, 2.0, 1.0, 1.0, 1.3, 1.0, 1.0, 1.0, 1.2, 1.0, 1.8, 1.0, 1.6, 1.1])
            class_weights = class_weights1
        elif num_classes == 8:
            class_weights = np.array([1.0, 1.0, 1.0, 1.2, 1.15, 1.15, 1.0, 1.0])
        else:
            # Default: no boost for other class counts
            class_weights = np.array([1.0] * num_classes)

    return class_weights

def merge_h5_files2(f1, f2, inputs_key1='inputs', inputs_key2='inputs', inputs_key_out='inputs'):
    merged_f = {}
    merged_f['country'] = np.concatenate((f1['country'], f2['country']), axis=0)
    #merged_f['inputs'] = np.concatenate((f1[inputs_key1], f2[inputs_key2]), axis=0)  # concatenate samples
    merged_f[inputs_key_out] = np.concatenate((f1[inputs_key1], f2[inputs_key2]), axis=0)  # concatenate samples
    merged_f['lc'] = np.concatenate((f1['lc'], f2['lc']), axis=0)
    merged_f['lu'] = np.concatenate((f1['lu'], f2['lu']), axis=0)
    merged_f['lucas_ids'] = np.concatenate((f1['lucas_ids'], f2['lucas_ids']), axis=0)
    #merged_f['lats'] = np.concatenate((f1['lats'], f2['lats']), axis=0)
    #merged_f['longs'] = np.concatenate((f1['longs'], f2['longs']), axis=0)
    return merged_f


def merge_h5_files3(f1, f2):
    merged = {}
    for key in f1.keys():
        if key in f2:
            merged[key] = np.concatenate([f1[key][:], f2[key][:]], axis=0)
    return merged
    

class MyHDF5Dataset(Dataset):
    
    def __init__(self, h5_file, inputs_key='inputs', drop_bands=None, return_lucas_ids=False, ret_latlons=False, swap_channels_time=False, normalize=True):
        self.h5_file = h5_file
        self.inputs_key = inputs_key
        self.drop_bands = drop_bands
        self.return_lucas_ids = return_lucas_ids
        self.ret_latlons = ret_latlons
        self.swap_channels_time = swap_channels_time
        self.normalize = normalize
        
    def __len__(self):
        return len(self.h5_file[self.inputs_key])
        
    def __getitem__(self, idx):
        labels = self.h5_file['labels'][idx] if 'labels' in self.h5_file else 0
        labels = torch.tensor(labels, dtype=torch.long).squeeze()
        labels = labels - 1
        
        inputs = self.h5_file[self.inputs_key][idx]
        inputs = torch.tensor(inputs, dtype=torch.float32)

        if self.normalize:
            inputs = min_max_normalize(inputs)
        
        if self.drop_bands is not None:
            # drop_bands should be a list of band indices to drop
            inputs = np.delete(inputs, self.drop_bands, axis=1) 

        if self.swap_channels_time: 
            # normally is (T, C)
            inputs = inputs.permute(1, 0)  # Swap time and channels to (C, T)

        if self.return_lucas_ids:
            lucas_ids = self.h5_file['lucas_ids'][idx]
            lucas_ids = torch.tensor(lucas_ids, dtype=torch.long)
            return inputs, labels, lucas_ids   

        if self.ret_latlons:
            lat = self.h5_file['lats'][idx]
            lon = self.h5_file['longs'][idx]
            latlons = torch.tensor([lat, lon], dtype=torch.float32)
            return inputs, labels, latlons
        
        return inputs, labels





# -----------------------------------------------------------

def min_max_normalize(tensor, denormalize=False):
    dtype = tensor.dtype
    device = tensor.device
    num_channels = tensor.shape[1]  # Assumes shape is (T, C) or (T, C, H, W)
    
    # Handle different tensor shapes
    if tensor.dim() == 2:  # Shape: (T, C) 
        spatial_dims = False
    elif tensor.dim() == 4:  # Shape: (T, C, H, W) e.g., (T, C, 3, 3)
        spatial_dims = True
    else:
        raise ValueError(f"Unsupported tensor shape: {tensor.shape}")

    if num_channels == 10:  # Sentinel-2 bounds (10 bands)
        q_low = [67.0, 122.0, 93.27, 158.5, 160.77, 174.27, 162.27, 149.0, 84.5, 66.27]
        q_hi = [2089.0, 2598.45, 3214.5, 3620.45, 4033.61, 4613.0, 4825.45, 4945.72, 5140.84, 4414.45]
        convert_from_linear = False
    elif num_channels == 2:  # Sentinel-1 bounds (2 bands: VH and VV polarization)
        if 1 == 1:
            q_low = [0.005094135645776987, 0.035972997546195984]
            q_hi = [0.08345663547515869, 0.3966212868690491]
            convert_from_linear = True  # Need to convert back to dB when denormalizing
            if not denormalize:
                tensor = 10 ** (tensor / 10.0)  # Convert dB to linear scale 
        else:
            q_low = [-25.64177, -16.56169]
            q_hi = [-8.213252, -0.7034548]
            convert_from_linear = False
    elif num_channels == 77:  # Landsat 8 bounds if using 'ST_B6' as last
        q_low = [6042.0, 6357.0, 7345.0, 7082.0, 8647.5693359375, 7864.0, 7664.0]
        q_hi = [22466.0, 22153.0, 21548.5, 21657.0, 27986.0, 22739.0, 19198.0]
    elif num_channels == 7:  # Landsat 8 bounds if using 'ST_B10' as last
        q_low = [6042.0, 6357.0, 7345.0, 7082.0, 8647.5693359375, 7864.0, 35751.0]
        q_hi = [22466.0, 22153.0, 21548.5, 21657.0, 27986.0, 22739.0, 52395.0]
        convert_from_linear = False
    elif num_channels == 6:  # L8 and S2 common bands
        q_low = [6357.0, 7345.0, 7082.0, 8647.5693359375, 7864.0, 7664.0]
        q_hi = [22153.0, 21548.5, 21657.0, 27986.0, 22739.0, 19198.0]
        convert_from_linear = False
    else:
        raise ValueError(f"Unsupported number of channels: {num_channels}")
                
    q_low = torch.as_tensor(q_low, dtype=dtype, device=device)
    q_hi = torch.as_tensor(q_hi, dtype=dtype, device=device)
    
    # Reshape bounds based on tensor dimensions
    if spatial_dims:  # For (T, C, H, W)
        q_low = q_low.reshape(1, -1, 1, 1)  # Shape: (1, C, 1, 1)
        q_hi = q_hi.reshape(1, -1, 1, 1)    # Shape: (1, C, 1, 1)
    else:  # For (T, C) or (T, C*F)
        q_low = q_low.reshape(1, -1)        # Shape: (1, C) or (1, C*F)
        q_hi = q_hi.reshape(1, -1)          # Shape: (1, C) or (1, C*F)
    
    y = torch.exp(torch.tensor(-12.0, dtype=dtype, device=device))
    
    if denormalize:
        # Reverse the normalization: tensor = (tensor * (q_hi - q_low + y)) + q_low
        denormalized = tensor.mul(q_hi.sub(q_low).add(y)).add_(q_low)
        
        # Convert back from linear scale to dB for Sentinel-1 if needed
        if convert_from_linear:
            denormalized = 10.0 * torch.log10(denormalized)
        
        return denormalized
    else:
        # Original normalization
        tensor.sub_(q_low).div_((q_hi.sub_(q_low)).add(y))
        return tensor




def flatten_input_data(inputs, expected_time_steps=12):
    if inputs.dim() == 2:        # Shape is (T, C) - already in the right format
        T, C = inputs.shape
        return inputs
    elif inputs.dim() == 3:       # Shape is (T, C, F) - reshape to (T, C*F)
        T, C, F = inputs.shape
        return inputs.reshape(T, C * F)
    elif inputs.dim() == 4:       # Shape is (T, C, H, W) - reshape to (T, C*H*W)
        T, C, H, W = inputs.shape
        return inputs.reshape(T, C * H * W)


def merge_h5_files(f1, f2):
    merged_f = {}
    #merged_f['country'] = np.concatenate((f1['country'], f2['country']), axis=0)
    merged_f['inputs'] = np.concatenate((f1['inputs'], f2['inputs']), axis=0)  # concatenate samples
    merged_f['lc'] = np.concatenate((f1['lc'], f2['lc']), axis=0)
    merged_f['lu'] = np.concatenate((f1['lu'], f2['lu']), axis=0)
    merged_f['lucas_ids'] = np.concatenate((f1['lucas_ids'], f2['lucas_ids']), axis=0)
    return merged_f