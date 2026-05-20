import os
import cv2
import numpy as np
import onnxruntime as ort
import argparse
from pathlib import Path
from tqdm import tqdm

def process_images(model_path, input_folder):
    # Initialize ONNX Runtime session
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if 'CUDAExecutionProvider' in ort.get_available_providers() else ['CPUExecutionProvider']
    try:
        session = ort.InferenceSession(model_path, providers=providers)
    except Exception as e:
        print(f"Error loading ONNX model: {e}")
        return
        
    input_details = session.get_inputs()[0]
    input_name = input_details.name
    
    # Expected shape: [1, 3, 576, 576]
    input_shape = input_details.shape
    input_h = input_shape[2] if isinstance(input_shape[2], int) else 576
    input_w = input_shape[3] if isinstance(input_shape[3], int) else 576

    input_path = Path(input_folder)
    
    if not input_path.exists():
        print(f"Input directory does not exist: {input_path}")
        return

    floor_dir = input_path / "floor"
    cargo_dir = input_path / "cargo"
    
    floor_dir.mkdir(parents=True, exist_ok=True)
    cargo_dir.mkdir(parents=True, exist_ok=True)

    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    image_paths = [p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in image_extensions]
    
    print(f"Found {len(image_paths)} images in {input_folder}")
    if not image_paths:
        return
        
    print(f"Model expected input resolution: {input_w}x{input_h}")

    color_floor = np.array([0, 255, 0], dtype=np.uint8)    # Green
    color_cargo = np.array([255, 0, 0], dtype=np.uint8)    # Blue

    for img_path in tqdm(image_paths, desc="Processing Images"):
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Could not read {img_path}")
            continue
            
        orig_h, orig_w = img.shape[:2]
        
        # Preprocessing:
        # 1. Resize to expected Input Shape
        # 2. No normalization, BGR format directly from cv2.imread
        # 3. HWC to CHW -> [3, 576, 576]
        # 4. Add batch dimension -> [1, 3, 576, 576]
        img_resized = cv2.resize(img, (input_w, input_h))
        x = img_resized.astype(np.float32)
        x = np.transpose(x, (2, 0, 1))
        x = np.expand_dims(x, axis=0)
        
        # Run inference
        outputs = session.run(None, {input_name: x})
        output = outputs[0] # Expected shape [1, 3, 576, 576] for 3 classes
        
        if len(output.shape) == 4:
            pred_mask = np.argmax(output[0], axis=0)
        else:
            print(f"Unexpected output shape: {output.shape}")
            continue

        # Resize mask back to original image size using NN interpolation
        pred_mask_orig = cv2.resize(pred_mask.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        
        # Categories mapping: 0: background, 1: floor, 2: cargo
        
        # 1. Floor visualization (index 1)
        # Overlay mask using cv2.addWeighted
        floor_vis = img.copy()
        mask_floor = (pred_mask_orig == 1)
        if np.any(mask_floor):
            # Create a color overlay where mask is True
            color_overlay = np.zeros_like(img, dtype=np.uint8)
            color_overlay[mask_floor] = color_floor
            
            # Blend original image and the color overlay
            cv2.addWeighted(color_overlay, 0.5, floor_vis, 0.5, 0, floor_vis)
            # Ensure non-mask regions remain unaffected
            floor_vis[~mask_floor] = img[~mask_floor]
        
        cv2.imwrite(str(floor_dir / img_path.name), floor_vis)
        
        # 2. Cargo visualization (index 2)
        cargo_vis = img.copy()
        mask_cargo = (pred_mask_orig == 2)
        if np.any(mask_cargo):
            color_overlay = np.zeros_like(img, dtype=np.uint8)
            color_overlay[mask_cargo] = color_cargo
            
            cv2.addWeighted(color_overlay, 0.5, cargo_vis, 0.5, 0, cargo_vis)
            cargo_vis[~mask_cargo] = img[~mask_cargo]

        cv2.imwrite(str(cargo_dir / img_path.name), cargo_vis)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Segmentation on ONNX model")
    parser.add_argument("--model", type=str, default="upernet_convext_tiny_aat_576x576_2025-10-13_opset17.onnx", help="Path to the ONNX model")
    parser.add_argument("--input", type=str, default="data", help="Input directory containing images")
    
    args = parser.parse_args()
    process_images(args.model, args.input)
