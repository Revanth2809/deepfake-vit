import cv2
import os
import argparse
from tqdm import tqdm

def extract_frames(video_path, output_folder, frames_per_video=10):
    """Extract frames from a video and save them as images."""
    os.makedirs(output_folder, exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_interval = max(frame_count // frames_per_video, 1)  # Extract evenly spaced frames
    
    count = 0
    success, image = cap.read()
    while success:
        if count % frame_interval == 0:
            frame_filename = os.path.join(output_folder, f"{os.path.basename(video_path).split('.')[0]}_frame{count}.jpg")
            cv2.imwrite(frame_filename, image)
        success, image = cap.read()
        count += 1
    cap.release()

def process_videos(input_folder, output_folder, frames_per_video=10):
    """Process all videos in a given folder and extract frames."""
    video_files = [f for f in os.listdir(input_folder) if f.endswith(('.mp4', '.avi', '.mov'))]
    
    for video in tqdm(video_files, desc=f"Extracting Frames from {input_folder}"):
        video_path = os.path.join(input_folder, video)
        extract_frames(video_path, output_folder, frames_per_video)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real_videos", type=str, default="../Dataset/real", help="Path to real videos folder")
    parser.add_argument("--fake_videos", type=str, default="../Dataset/fake", help="Path to fake videos folder")
    parser.add_argument("--real_frames", type=str, default="../Dataset/real_frames", help="Path to save real frames")
    parser.add_argument("--fake_frames", type=str, default="../Dataset/fake_frames", help="Path to save fake frames")
    parser.add_argument("--frames_per_video", type=int, default=10, help="Number of frames to extract per video")
    args = parser.parse_args()

    print("\nExtracting Real Frames...")
    process_videos(args.real_videos, args.real_frames, args.frames_per_video)
    print("\nExtracting Fake Frames...")
    process_videos(args.fake_videos, args.fake_frames, args.frames_per_video)

    print("✅ Frame extraction complete for all videos!")