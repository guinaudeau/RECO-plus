
import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt
from skimage.color import rgb2lab
from tqdm import tqdm

def calculate_warmth_score(video_path):
    """
    Analyzes a video to calculate its warmth score based on color temperature.
    
    Parameters:
    video_path (str): Path to the video file.

    Returns:
    float: Percentage of warm frames in the video.
    """

    cap = cv.VideoCapture(video_path)
    frame_count = int(cap.get(cv.CAP_PROP_FRAME_COUNT)) 
    sample_interval = 10 # Define the interval for sampling frames (every 10th frame)

    # Initialize counters for warm and cool frames
    warm_frames = 0
    cool_frames = 0

    # Loop through the video, processing frames at the defined interval
    for i in tqdm(range(0, frame_count, sample_interval), desc="Processing frames", unit="frame"):
        cap.set(cv.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()

        if not ret: # Stop if the frame cannot be read
            break
        
        # Convert frame from BGR (OpenCV default) to RGB (for correct color processing)
        frame_rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)

        # Convert RGB to LAB color space
        frame_lab = rgb2lab(frame_rgb)

        # Extract the 'a' (green-red) and 'b' (blue-yellow) channels 
        a_channel = frame_lab[:, :, 1]
        b_channel = frame_lab[:, :, 2]

        # Calculate the mean of the 'a' and 'b' channels
        mean_a = np.mean(a_channel)
        mean_b = np.mean(b_channel)


        # Determine if the frame is predominantly warm or cool
        if mean_a > 0 and mean_b > 0:
            warm_frames += 1
        else:
            cool_frames += 1

    # Release the video capture object
    cap.release()
    
    # Calculate the ratio of warm frames to total frames
    total_frames = warm_frames + cool_frames
    warmth_ratio = warm_frames / total_frames if total_frames > 0 else 0
    print("nombre de frames chaudes", warm_frames, "nombre de frames froides", cool_frames)
    return warmth_ratio*100

'''
def create_color_warmth_scale_image(video_extract_name,a_values, b_values):
    fig, ax = plt.subplots(figsize=(10, 2))
    x = np.arange(len(a_values))
    ax.plot(x, a_values, label='a (Green-Red)', color='red')
    ax.plot(x, b_values, label='b (Blue-Yellow)', color='yellow')
    ax.fill_between(x, a_values, b_values, color='orange', alpha=0.3)
    ax.set_xlabel('Frame Index')
    ax.set_ylabel('Scaled Value (0-100)')
    ax.set_title('Warmth Scale over Frames')
    ax.legend()
    plt.savefig(f'Test/{video_extract_name}')
    plt.close()
'''

# Usage for a single video
video_path='C:/Users/Agathe/Desktop/CNRS/Computer_Vision/TV_series_first_episod/NEW/Upload_S01E01.mp4'

warmth_score = calculate_warmth_score(video_path)
print(f'Warmth score for the video {video_path}: {warmth_score:.2f}')

