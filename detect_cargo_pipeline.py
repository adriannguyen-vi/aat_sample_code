import os
import cv2
import numpy as np
import onnxruntime as ort
import argparse
from pathlib import Path
from tqdm import tqdm
from sam3_client import SAM3Client

def process_images_pipeline(seg_model_path, cls_model_path, input_folder, output_folder, use_sam3=False):
    # Initialize ONNX Runtime sessions
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if 'CUDAExecutionProvider' in ort.get_available_providers() else ['CPUExecutionProvider']
    try:
        cls_session = ort.InferenceSession(cls_model_path, providers=providers)
    except Exception as e:
        print(f"Error loading ONNX models: {e}")
        return
        
    cls_input_details = cls_session.get_inputs()[0]
    cls_input_name = cls_input_details.name
    cls_input_shape = cls_input_details.shape
    # According to model: [1, 3, 168, 168]
    cls_input_h = cls_input_shape[2] if isinstance(cls_input_shape[2], int) else 168
    cls_input_w = cls_input_shape[3] if isinstance(cls_input_shape[3], int) else 168

    if use_sam3:
        sam3_client = SAM3Client()
    else:
        try:
            seg_session = ort.InferenceSession(seg_model_path, providers=providers)
        except Exception as e:
            print(f"Error loading ONNX segmentation model: {e}")
            return
            
        seg_input_details = seg_session.get_inputs()[0]
        seg_input_name = seg_input_details.name
        seg_input_shape = seg_input_details.shape
        seg_input_h = seg_input_shape[2] if isinstance(seg_input_shape[2], int) else 576
        seg_input_w = seg_input_shape[3] if isinstance(seg_input_shape[3], int) else 576

    input_path = Path(input_folder)
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Handle mask directories depending on the pipeline used
    if use_sam3:
        floor_mask_sam3_path = input_path / "floor_mask_sam3"
        floor_mask_sam3_path.mkdir(parents=True, exist_ok=True)
    else:
        non_floor_mask_path = input_path / "non_floor_mask"
        non_floor_mask_path.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        print(f"Input directory does not exist: {input_path}")
        return

    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    image_paths = [p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in image_extensions]
    
    print(f"Found {len(image_paths)} images in {input_folder}")
    if not image_paths:
        return
        
    for img_path in tqdm(image_paths, desc="Processing Images Pipeline"):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
            
        orig_h, orig_w = img.shape[:2]
        
        # --- 1. & 2. SEGMENTATION PIPELINE & EXTRACT MASK ---
        if use_sam3:
            # Query for the floor specifically
            floor_mask = sam3_client.get_vegetation_mask(img, queries="floor")
            
            # Save the raw SAM3 floor mask for performance testing
            cv2.imwrite(str(floor_mask_sam3_path / img_path.name), floor_mask)
            
            # Invert the floor mask to get the non-floor mask for cargo detection
            non_floor_mask = cv2.bitwise_not(floor_mask)
        else:
            img_resized = cv2.resize(img, (seg_input_w, seg_input_h))
            x_seg = img_resized.astype(np.float32)
            x_seg = np.transpose(x_seg, (2, 0, 1))
            x_seg = np.expand_dims(x_seg, axis=0)
            
            seg_outputs = seg_session.run(None, {seg_input_name: x_seg})
            seg_output = seg_outputs[0] 
            
            if len(seg_output.shape) == 4:
                pred_mask = np.argmax(seg_output[0], axis=0)
            else:
                continue
    
            # Resize mask back to original image size
            pred_mask_orig = cv2.resize(pred_mask.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
            
            # --- 2. EXTRACT NON-FLOOR MASK ---
            # Floor is index 1
            floor_mask = (pred_mask_orig == 1).astype(np.uint8) * 255
            
            # Invert the floor mask to get non-floor mask. 
            # (Assuming anything that is not floor could potentially have cargo)
            non_floor_mask = cv2.bitwise_not(floor_mask)
        
        # --- 3. EXTRACT BOUNDING BOXES (Classic CV) ---
        # Find contours in non-floor mask
        contours, _ = cv2.findContours(non_floor_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        output_img = img.copy()
        
        for contour in contours:
            # Filter small noise contours if necessary
            area = cv2.contourArea(contour)
            if area < 500: # Threshold can be tuned
                continue
                
            x, y, w, h = cv2.boundingRect(contour)
            
            # --- 4. CLASSIFICATION PIPELINE ---
            # Crop the patch
            patch = img[y:y+h, x:x+w]
            
            # Optionally check if patch is too small or invalid
            if patch.shape[0] < 10 or patch.shape[1] < 10:
                continue
                
            # Resize patch for classifier
            patch_resized = cv2.resize(patch, (cls_input_w, cls_input_h))
            x_cls = patch_resized.astype(np.float32)
            x_cls = np.transpose(x_cls, (2, 0, 1))
            x_cls = np.expand_dims(x_cls, axis=0)
            
            # Run classifier
            cls_outputs = cls_session.run(None, {cls_input_name: x_cls})
            logits = cls_outputs[0] # Shape [1, 2]
            
            pred_class_idx = np.argmax(logits[0])
            
            # Assuming class 1 is cargo (and class 0 is non-cargo/background)
            if pred_class_idx == 0:
                # Draw green bounding box for cargo
                cv2.rectangle(output_img, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(output_img, "Cargo", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            else:
                # Draw red bounding box for non-cargo
                cv2.rectangle(output_img, (x, y), (x+w, y+h), (0, 0, 255), 2)
                cv2.putText(output_img, "Not Cargo", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                
        # Save visualization to final folder
        cv2.imwrite(str(output_path / img_path.name), output_img)
        
        # Save non-floor mask (only if NOT using sam3, per original logic structure)
        if not use_sam3:
            cv2.imwrite(str(non_floor_mask_path / img_path.name), non_floor_mask)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Two-stage Pipeline: Segmentation -> Classification")
    parser.add_argument("--seg-model", type=str, default="upernet_convext_tiny_aat_576x576_2025-10-13_opset17.onnx", help="Path to segmentation model")
    parser.add_argument("--cls-model", type=str, default="iscargo_pphgnetv2_b2_2025-10-04_168x168.onnx", help="Path to classification model")
    parser.add_argument("--input", type=str, default="data", help="Input directory")
    parser.add_argument("--output", type=str, default="cargo_detection", help="Output directory")
    parser.add_argument("--use-sam3", action="store_true", help="Use SAM3 client instead of ONNX segmentation model")
    
    args = parser.parse_args()
    process_images_pipeline(args.seg_model, args.cls_model, args.input, args.output, args.use_sam3)