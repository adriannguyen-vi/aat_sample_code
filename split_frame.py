import subprocess
from pathlib import Path

# --- Configuration ---
DATA_DIR = "/home/ubuntu/adrian/oversea_project/aat/data"
VIDEO_DIR = "/home/ubuntu/adrian/oversea_project/aat/videos"
TARGET_FPS = 1/30

def main():
    data_dir = Path(DATA_DIR) 
    video_dir = Path(VIDEO_DIR)
    video_files = list(video_dir.glob("*.avi"))

    if not video_files:
        print(f"No .avi files found in {video_dir}")
        return

    print(f"Found {len(video_files)} video(s). Starting FFmpeg extraction...\n")

    for video_file in video_files:
        # Create target directory
        output_dir = data_dir / video_file.stem
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Define output pattern (e.g., frame_00001.jpg, frame_00002.jpg)
        output_pattern = str(output_dir / "frame_%05d.jpg")
        
        print(f"Processing: {video_file.name}...")
        
        # Construct the FFmpeg command
        command = [
            "ffmpeg",
            "-i", str(video_file),          # Input file
            "-vf", f"fps={TARGET_FPS}",     # Target framerate filter
            "-qscale:v", "2",               # High quality JPEG output
            output_pattern,                 # Output path pattern
            "-y"                            # Overwrite without prompting
        ]
        
        # Execute silently
        subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        print(f"[+] Finished extracting {video_file.name}")

if __name__ == "__main__":
    main()