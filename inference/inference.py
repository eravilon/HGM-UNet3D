import os
import torch
import numpy as np
import SimpleITK as sitk
from tqdm import tqdm
from scipy.ndimage import binary_erosion, generate_binary_structure
from scipy.spatial import cKDTree

data_path = ""
label_path = ""
model_path = ""
pred_path = ""
metrics_path = ""
ping_indices_path = ""

PATCH_SIZE = 64
STRIDE = 32
PADDING = 16
THRESHOLD = 0.5
PING_AXIS = 0
RUN_PREDICTION = True
USE_PHYSICAL_SPACING = False
IGNORE_UNKNOWN_BOUNDARY = True
BOUNDARY_TOLERANCE = 3.0
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def check_image_geometry(image, reference):
    if image.GetDimension() != 3 or reference.GetDimension() != 3:
        raise ValueError("Input data must be 3D images!")
    if image.GetNumberOfComponentsPerPixel() != 1 or reference.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("Input must be single-channel images!")
    if image.GetSize() != reference.GetSize():
        raise ValueError("Image size mismatch!")
    if not np.allclose(image.GetOrigin(), reference.GetOrigin()):
        raise ValueError("Image origin mismatch!")
    if not np.allclose(image.GetSpacing(), reference.GetSpacing()):
        raise ValueError("Image spacing mismatch!")
    if not np.allclose(image.GetDirection(), reference.GetDirection()):
        raise ValueError("Image direction mismatch!")


def save_nifti(array, reference, save_path):
    image = sitk.GetImageFromArray(array.astype(np.uint8))
    image.CopyInformation(reference)
    sitk.WriteImage(image, save_path)
    print("Saved:", save_path)


@torch.inference_mode()
def sliding_window_predict(model, image_array):
    original_shape = image_array.shape
    extra_pad = [(STRIDE - dim % STRIDE) % STRIDE for dim in original_shape]
    padded_shape = tuple(dim + extra for dim, extra in zip(original_shape, extra_pad))
    image_padded = np.pad(image_array, [(PADDING, PADDING + extra_pad[0]), (PADDING, PADDING + extra_pad[1]), (PADDING, PADDING + extra_pad[2])], mode="constant", constant_values=0)
    print("\n========== Sliding Window ==========")
    print("Original Shape:", original_shape)
    print("Padded Shape:", image_padded.shape)
    print("Patch Size:", PATCH_SIZE)
    print("Stride:", STRIDE)
    z_positions = range(0, padded_shape[0], STRIDE)
    y_positions = range(0, padded_shape[1], STRIDE)
    x_positions = range(0, padded_shape[2], STRIDE)
    total_patches = len(z_positions) * len(y_positions) * len(x_positions)
    print("Total Patches:", total_patches)
    label_pred = np.zeros(padded_shape, dtype=np.uint8)
    with tqdm(total=total_patches, desc="EM122 Testing", ncols=120) as pbar:
        for z in z_positions:
            for y in y_positions:
                for x in x_positions:
                    image_patch = image_padded[z:z + PATCH_SIZE, y:y + PATCH_SIZE, x:x + PATCH_SIZE]
                    image_patch = np.ascontiguousarray(image_patch, dtype=np.float32)
                    image_tensor = torch.from_numpy(image_patch).unsqueeze(0).unsqueeze(0).to(device)
                    pred_logits = model(image_tensor)
                    pred_prob = torch.sigmoid(pred_logits)
                    pred_center = pred_prob[0, 0, PADDING:PADDING + STRIDE, PADDING:PADDING + STRIDE, PADDING:PADDING + STRIDE]
                    pred_center = (pred_center > THRESHOLD).cpu().numpy().astype(np.uint8)
                    label_pred[z:z + STRIDE, y:y + STRIDE, x:x + STRIDE] = pred_center
                    pbar.update(1)
    label_pred = label_pred[:original_shape[0], :original_shape[1], :original_shape[2]]
    return label_pred


def get_valid_ping_mask(target, ping_axis):
    if ping_axis not in (0, 1, 2):
        raise ValueError("PING_AXIS must be 0, 1, or 2!")
    other_axes = tuple(axis for axis in range(3) if axis != ping_axis)
    valid_pings = np.any(target, axis=other_axes)
    valid_indices = np.flatnonzero(valid_pings)
    if len(valid_indices) == 0:
        raise ValueError("No pings containing annotated foreground were found!")
    mask_shape = [1, 1, 1]
    mask_shape[ping_axis] = target.shape[ping_axis]
    evaluation_mask = np.broadcast_to(valid_pings.reshape(mask_shape), target.shape)
    print("\n========== Valid Pings ==========")
    print("Ping Axis:", ping_axis)
    print("Total Pings:", len(valid_pings))
    print("Evaluated Pings:", len(valid_indices))
    print("Excluded Pings:", len(valid_pings) - len(valid_indices))
    print(f"Evaluated Ratio: {len(valid_indices) / len(valid_pings):.2%}")
    print("First Valid Ping:", valid_indices[0])
    print("Last Valid Ping:", valid_indices[-1])
    np.savetxt(ping_indices_path, valid_indices, fmt="%d", header="Evaluated Ping Indices (0-based)")
    return evaluation_mask, valid_indices


def calculate_metrics(pred, target, evaluation_mask):
    pred_eval = pred[evaluation_mask]
    target_eval = target[evaluation_mask]
    pred_eval = pred_eval.astype(bool, copy=False)
    target_eval = target_eval.astype(bool, copy=False)
    tp = int(np.count_nonzero(pred_eval & target_eval))
    fp = int(np.count_nonzero(pred_eval & ~target_eval))
    fn = int(np.count_nonzero(~pred_eval & target_eval))
    
    def safe_divide(numerator, denominator):
        if denominator == 0:
            return float("nan")
        return numerator / denominator
        
    dsc = safe_divide(2.0 * tp, 2.0 * tp + fp + fn)
    iou = safe_divide(tp, tp + fp + fn)
    voe = 1.0 - iou
    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    return {"DSC": dsc, "IoU": iou, "VOE": voe, "Precision": precision, "Recall": recall}


def extract_surface(volume, evaluation_mask, ignore_unknown_boundary=True):
    volume = volume.astype(bool, copy=False)
    structure = generate_binary_structure(rank=3, connectivity=1)
    if ignore_unknown_boundary:
        volume_for_erosion = volume | ~evaluation_mask
        eroded = binary_erosion(volume_for_erosion, structure=structure, border_value=0)
        surface = volume & evaluation_mask & ~eroded
    else:
        eroded = binary_erosion(volume, structure=structure, border_value=0)
        surface = volume & ~eroded & evaluation_mask
    return surface


def calculate_boundary_f1(distances_pred_to_target, distances_target_to_pred, tolerance=3.0):
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Boundary tolerance must be a non-negative finite value!")
    if len(distances_pred_to_target) == 0 and len(distances_target_to_pred) == 0:
        return float("nan"), float("nan"), float("nan")
    if len(distances_pred_to_target) == 0 or len(distances_target_to_pred) == 0:
        boundary_precision = float("nan") if len(distances_pred_to_target) == 0 else 0.0
        boundary_recall = float("nan") if len(distances_target_to_pred) == 0 else 0.0
        return boundary_precision, boundary_recall, 0.0
    
    boundary_precision = float(np.mean(distances_pred_to_target <= tolerance))
    boundary_recall = float(np.mean(distances_target_to_pred <= tolerance))
    denominator = boundary_precision + boundary_recall
    boundary_f1 = 0.0 if denominator == 0 else 2.0 * boundary_precision * boundary_recall / denominator
    return boundary_precision, boundary_recall, boundary_f1


def calculate_boundary_metrics(pred, target, evaluation_mask, spacing):
    print("\n========== Boundary Evaluation ==========")
    spacing = np.asarray(spacing, dtype=np.float64)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("Invalid voxel spacing!")
    if not np.isfinite(BOUNDARY_TOLERANCE) or BOUNDARY_TOLERANCE < 0:
        raise ValueError("Invalid boundary tolerance!")
        
    pred_surface = extract_surface(pred, evaluation_mask, IGNORE_UNKNOWN_BOUNDARY)
    target_surface = extract_surface(target, evaluation_mask, IGNORE_UNKNOWN_BOUNDARY)
    pred_indices = np.argwhere(pred_surface)
    target_indices = np.argwhere(target_surface)
    n_pred = len(pred_indices)
    n_target = len(target_indices)
    
    results = {"BF1": float("nan")}
    
    if n_pred == 0 or n_target == 0:
        print("Warning: At least one surface set is empty!")
        if n_pred > 0 or n_target > 0:
            _, _, bf1 = calculate_boundary_f1(np.full(n_pred, np.inf), np.full(n_target, np.inf), tolerance=BOUNDARY_TOLERANCE)
            results["BF1"] = bf1
        return results
        
    pred_points = pred_indices.astype(np.float64) * spacing
    target_points = target_indices.astype(np.float64) * spacing
    print("\nComputing bidirectional surface distances...")
    
    pred_tree = cKDTree(pred_points)
    target_tree = cKDTree(target_points)
    
    distances_pred_to_target, _ = target_tree.query(pred_points, k=1, workers=-1)
    distances_target_to_pred, _ = pred_tree.query(target_points, k=1, workers=-1)
    
    bp, br, bf1 = calculate_boundary_f1(distances_pred_to_target, distances_target_to_pred, tolerance=BOUNDARY_TOLERANCE)
    results["BF1"] = bf1
    
    print(f"\nBoundary F1-score (Tolerance={BOUNDARY_TOLERANCE}): {bf1:.6f}")
    
    return results


def main():
    print("=" * 75)
    print("HGM-UNet3D Independent Test - EM122")
    print("=" * 75)
    print("Device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        
    required_paths = [data_path, label_path]
    if RUN_PREDICTION:
        required_paths.append(model_path)
    else:
        required_paths.append(pred_path)
        
    for path in required_paths:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"File not found:\n{path}")
            
    image_sitk = sitk.ReadImage(data_path)
    target_sitk = sitk.ReadImage(label_path)
    check_image_geometry(image_sitk, target_sitk)
    
    target_array = sitk.GetArrayFromImage(target_sitk)
    if not np.isfinite(target_array).all():
        raise ValueError("Ground-truth label contains NaN or Inf!")
        
    print("\n========== Data Information ==========")
    print("Image Size (X,Y,Z):", image_sitk.GetSize())
    print("Array Shape (Z,Y,X):", target_array.shape)
    print("NIfTI Spacing (X,Y,Z):", image_sitk.GetSpacing())
    
    if not np.isin(np.unique(target_array), [0, 1, 255]).all():
        raise ValueError("Ground-truth label is not the expected binary encoding (0/1 or 0/255)!")
        
    target = target_array > 0.5
    del target_array
    if not target.any():
        raise ValueError("Ground-truth label contains no foreground target!")
        
    if RUN_PREDICTION:
        from models.HGM_Unet3D import HGM_UNet3D
        print("\n========== Model Inference ==========")
        model = HGM_UNet3D(input_ch=1, output_ch=1, init_feats=16).to(device)
        model.load_state_dict(torch.load(model_path, weights_only=True, map_location=device), strict=True)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        print("Model Loaded Successfully!")
        image_array = sitk.GetArrayFromImage(image_sitk).astype(np.float32)
        if not np.isfinite(image_array).all():
            raise ValueError("Input image contains NaN or Inf!")
        pred_array = sliding_window_predict(model, image_array)
        save_nifti(pred_array, image_sitk, pred_path)
        pred = pred_array > 0.5
        del pred_array
        del image_array
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        print("\n========== Loading Existing Prediction ==========")
        pred_sitk = sitk.ReadImage(pred_path)
        check_image_geometry(pred_sitk, target_sitk)
        pred_array = sitk.GetArrayFromImage(pred_sitk)
        if not np.isfinite(pred_array).all():
            raise ValueError("Prediction contains NaN or Inf!")
        if not np.isin(np.unique(pred_array), [0, 1, 255]).all():
            raise ValueError("Existing prediction file is not the expected binary mask!")
        pred = pred_array > 0.5
        del pred_array
        print("Prediction Loaded Successfully!")
        
    if pred.shape != target.shape:
        raise ValueError("Prediction and ground-truth label size mismatch!")
        
    evaluation_mask, valid_indices = get_valid_ping_mask(target, PING_AXIS)
    
    metrics = calculate_metrics(pred, target, evaluation_mask)
    
    if USE_PHYSICAL_SPACING:
        spacing = tuple(reversed(image_sitk.GetSpacing()))
        distance_unit = "SimpleITK spacing unit"
    else:
        spacing = (1.0, 1.0, 1.0)
        distance_unit = "voxel"
        
    print("\nDistance Unit:", distance_unit)
    print("Spacing (Z,Y,X):", spacing)
    print("Ignore Unknown Boundary:", IGNORE_UNKNOWN_BOUNDARY)
    
    boundary_metrics = calculate_boundary_metrics(pred=pred, target=target, evaluation_mask=evaluation_mask, spacing=spacing)
    metrics.update(boundary_metrics)
    
    print("\n" + "=" * 75)
    print("EM122 Final Test Results")
    print("=" * 75)
    print(f"DSC       : {metrics['DSC']:.6f}")
    print(f"IoU       : {metrics['IoU']:.6f}")
    print(f"VOE       : {metrics['VOE']:.6f}")
    print(f"BF1       : {metrics['BF1']:.6f}")
    print(f"Precision : {metrics['Precision']:.6f}")
    print(f"Recall    : {metrics['Recall']:.6f}")
    print("=" * 75)
    
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write("HGM-UNet3D Test Results - EM122\n")
        f.write("=" * 75 + "\n")
        f.write(f"Image: {data_path}\n")
        f.write(f"Label: {label_path}\n")
        f.write(f"Prediction: {pred_path}\n")
        f.write(f"Run Prediction: {RUN_PREDICTION}\n")
        if RUN_PREDICTION:
            f.write(f"Model: {model_path}\n")
        f.write(f"Ping Axis: {PING_AXIS}\n")
        f.write(f"Total Pings: {target.shape[PING_AXIS]}\n")
        f.write(f"Evaluated Pings: {len(valid_indices)}\n")
        f.write(f"Excluded Pings: {target.shape[PING_AXIS] - len(valid_indices)}\n")
        f.write("Evaluation: Foreground-containing pings\n")
        f.write(f"Spacing (Z,Y,X): {spacing}\n")
        f.write(f"Distance Unit: {distance_unit}\n")
        f.write(f"Ignore Unknown Boundary: {IGNORE_UNKNOWN_BOUNDARY}\n")
        f.write(f"Boundary Tolerance: {BOUNDARY_TOLERANCE}\n")
        f.write("Surface extraction: 3D six-neighborhood\n")
        f.write("Boundary F1: Harmonic mean of boundary precision and boundary recall\n")
        f.write("=" * 75 + "\n")
        
        for name in ["DSC", "IoU", "VOE", "BF1", "Precision", "Recall"]:
            value = metrics[name]
            if isinstance(value, (float, np.floating)):
                f.write(f"{name}: {value:.6f}\n")
            else:
                f.write(f"{name}: {value}\n")
                
    print("\n========== Saved Files ==========")
    print("Prediction:", pred_path)
    print("Metrics:", metrics_path)
    print("Valid Pings:", ping_indices_path)
    print("\nEvaluation Completed!")


if __name__ == "__main__":
    main()
