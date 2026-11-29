# -*- coding: utf-8 -*-
# point IsiwarePerfectImageColors_v11
import os
import time
import sys
import colorsys
from collections import Counter
from PIL import Image

def generate_1024_cylindrical_palette():
    palette = {}
    step_index = 0
    # 16 Hues around the wheel (360 / 16 = 22.5 degrees per step)
    num_hues = 16
    # 4 Saturation steps (from 25% faded to 100% full vibrant color)
    num_sats = 4
    # Increased to 16 Brightness/Value steps for a 1,024 color space
    num_vals = 16
    
    for h_step in range(num_hues):
        hue = (h_step * 22.5) / 360.0
        for s_step in range(num_sats):
            sat = 0.25 + (s_step * (0.75 / (num_sats - 1))) if num_sats > 1 else 1.0
            for v_step in range(num_vals):
                val = 0.0625 + (v_step * (0.9375 / (num_vals - 1))) if num_vals > 1 else 1.0
                r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
                palette[step_index] = (int(r * 255), int(g * 255), int(b * 255))
                step_index += 1
    return palette

def find_closest_palette_color(original_rgb, palette):
    or_r, or_g, or_b = original_rgb[:3]
    min_distance = float('inf')
    closest_step = 0
    for step, pal_rgb in palette.items():
        pal_r, pal_g, pal_b = pal_rgb
        distance = (or_r - pal_r)**2 + (or_g - pal_g)**2 + (or_b - pal_b)**2
        if distance < min_distance:
            min_distance = distance
            closest_step = step
    return closest_step

def decode_step_to_hsv_indices(step_index):
    """Deconstructs a flat 0-1023 index into its structural layer positions."""
    # Reverse engineering for a 16-brightness model: index = (h_step * 64) + (s_step * 16) + v_step
    h_step = step_index // 64
    remainder = step_index % 64
    s_step = remainder // 16
    v_step = remainder % 16
    
    hue_degrees = h_step * 22.5
    sat_percentage = 25.0 + (s_step * 25.0)
    val_percentage = 6.25 + (v_step * 6.25)
    
    return h_step, s_step, v_step, hue_degrees, sat_percentage, val_percentage

def encode_hsv_indices_to_step(h_step, s_step, v_step):
    return (h_step * 64) + (s_step * 16) + v_step

def process_full_image_blocks(image_path):
    try:
        palette = generate_1024_cylindrical_palette()
        with Image.open(image_path) as img:
            rgb_img = img.convert("RGB")
            pixels = rgb_img.load()
            width, height = rgb_img.size
            
            # Enforce strict 256x256 size constraints for the 1024 grid execution matrix
            if width != 256 or height != 256:
                print("Error: Target image must be exactly 256x256 pixels.")
                sys.exit(1)
                
            total_pixels = width * height
            step_counts = Counter()
            
            # Create a clean master destination canvas
            new_img = Image.new("RGB", (width, height))
            new_pixels = new_img.load()
            
            # Independently iterate block-by-block through all 1,024 chunks (32 blocks x 32 blocks)
            for block_y in range(0, height, 8):
                for block_x in range(0, width, 8):
                    
                    # Process every pixel individually within the isolated 8x8 structural boundary
                    for y in range(block_y, block_y + 8):
                        for x in range(block_x, block_x + 8):
                            current_rgb = pixels[x, y]
                            closest_step = find_closest_palette_color(current_rgb, palette)
                            
                            # Decode entry to process spatial filters
                            h_idx, s_idx, v_idx, _, _, _ = decode_step_to_hsv_indices(closest_step)
                            
                            # Adjust brightness index to guarantee that the final 1-based index is even
                            if v_idx % 2 == 0:
                                odd_v_idx = 15 if v_idx == 14 else v_idx + 1
                            else:
                                odd_v_idx = v_idx
                            
                            # Re-encode back to verified even index position
                            even_step = encode_hsv_indices_to_step(h_idx, s_idx, odd_v_idx)
                            
                            step_counts[even_step] += 1
                            new_pixels[x, y] = palette[even_step]
            
            output_dir = os.path.dirname(image_path)
            raw_filename = os.path.splitext(os.path.basename(image_path))
            short_timestamp = int(time.time())
            
            new_filename = f"{raw_filename}IsiWareImageColors_{short_timestamp}.png"
            output_path = os.path.join(output_dir, new_filename)
            new_img.save(output_path)
            
            print("\n" + "="*90)
            print("---   256x256 IMAGE 1024-BLOCK PROCESSING READOUT (DIVISIBLE-BY-2 BALANCING)   ---")
            print("="*90)
            print(f"Total Unique Steps Used: {len(step_counts)} / 1024 (Even Only)")
            print(f"Total Blocks Processed : 1,024 independent 8x8 pixel grids")
            print(f"Total Image Dimensions : {width}x{height} ({total_pixels} total pixels)")
            print("="*90)
            print(f"\nSaved master processed image to:\n-> {output_path}\n")
            
    except Exception as e:
        sys.exit(1)

def run_pydroid_selection():
    pydroid_docs_path = "/storage/emulated/0/Documents/Pydroid3"
    if not os.path.exists(pydroid_docs_path):
        pydroid_docs_path = os.path.expanduser("~/Documents")
        if not os.path.exists(pydroid_docs_path):
            pydroid_docs_path = "."
            
    try:
        all_files = os.listdir(pydroid_docs_path)
        png_files = [f for f in all_files if f.lower().endswith('.png')]
    except Exception:
        sys.exit(1)

    if png_files:
        for idx, filename in enumerate(png_files):
            print(f"[{idx}] {filename}")
    else:
        sys.exit(1)

    user_input = input("\nSelection Number: ").strip()
    if not user_input or not user_input.isdigit():
        sys.exit(1)
        
    idx = int(user_input)
    if 0 <= idx < len(png_files):
        target_path = os.path.join(pydroid_docs_path, png_files[idx])
        process_full_image_blocks(target_path)
    else:
        sys.exit(1)

if __name__ == "__main__":
    run_pydroid_selection()
