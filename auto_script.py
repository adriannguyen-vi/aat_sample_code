import os

DATA_DIR = "/home/ubuntu/adrian/oversea_project/aat/data"

data_dirs = [x for x in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, x))]
data_dirs.sort()

for image_dir in data_dirs:
    output_dir = os.path.join(DATA_DIR, image_dir, "cargo_detection_all")
    os.system(f"""python3 /home/ubuntu/adrian/oversea_project/aat/detect_cargo_pipeline.py --input "{os.path.join(DATA_DIR, image_dir)}" --output "{output_dir}" --use-sam3""")
    os.system(f""" python3 /home/ubuntu/adrian/oversea_project/aat/run_segmentation.py --input  "{os.path.join(DATA_DIR, image_dir)}" """)
    # os.system(f""" python3 /home/ubuntu/adrian/oversea_project/aat/concat_comparisons.py --input "{os.path.join(DATA_DIR, image_dir)}" """)