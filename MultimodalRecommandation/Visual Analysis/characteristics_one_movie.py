import cv2
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import os
import pandas as pd
from scipy.stats import iqr
from scipy.fftpack import fft
import logging

'''
This script processes a video file to compute various frame-level statistics, including:

- Brightness (average pixel intensity in grayscale)
- Contrast (standard deviation of pixel intensity in grayscale)
- Saturation (average saturation in HSV color space)

Workflow:

1. Load the video file using OpenCV.
2. Iterate over each frame to compute brightness, contrast, and saturation.
3. Store per-frame statistics in lists.
4. Compute aggregate statistics (mean, std deviation, median, min, max, IQR).
5. Perform frequency analysis using Fourier Transform.
6. Save results to an Excel file for further analysis.

'''

# Configure logging to track errors and information
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Path to the video file
movie_file='C:/Users/Agathe/Desktop/CNRS/Computer_Vision/TV series first episod/NEW/Upload _S01E01.mp4'

# Function to calculate contrast, brightness, and saturation of a frame
def calculate_metrics(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = np.mean(hsv[:, :, 1])
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    brightness = np.mean(gray)
    contrast = np.std(gray)
    return contrast, brightness, saturation


# Initialize dictionaries to store statistics for each video
video_stats = {}
aggregate_stats = {'brightness': [], 'contrast': [], 'saturation': []}
overall_metrics_list = []

# Open the video file
video_capture = cv2.VideoCapture(movie_file)
if not video_capture.isOpened():
    logging.error(f"Error: Could not open video file {movie_file}")
    exit()

total_frames = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))
frame_counter =0

# Lists to store per-frame metrics
contrast_list = []
brightness_list = []
saturation_list = []

# Process the video frame by frame
with tqdm(total=total_frames, desc=f'Processing {os.path.basename(movie_file)}') as pbar:
    while True:
        ret, frame = video_capture.read()
        if not ret:
            break
            
        contrast, brightness, saturation = calculate_metrics(frame)
        contrast_list.append(contrast)
        brightness_list.append(brightness)
        saturation_list.append(saturation)

        frame_counter += 1
        pbar.update(1)

video_capture.release()

# Check if data was collected
if not brightness_list or not contrast_list or not saturation_list:
    logging.error("Error: No data was collected from the video. Lists are empty.")
    exit()

# Function to compute statistical features
def compute_temporal_features(data):
    return [np.mean(data), np.std(data), np.min(data), np.max(data)]

# Compute features for each parameter
brightness_features = compute_temporal_features(brightness_list)
saturation_features = compute_temporal_features(saturation_list)
contrast_features = compute_temporal_features(contrast_list)

# Print features for each parameter
print("\nBrightness Features (mean, std, min, max):")
print(brightness_features)

print("Contrast Features (mean, std, min, max):")
print(contrast_features)

print("\nSaturation Features (mean, std, min, max):")
print(saturation_features)

# Store video statistics
video_stats[movie_file] = {
    'brightness': brightness_list,
    'contrast': contrast_list,
    'saturation': saturation_list
}

# Aggregate statistics for multiple videos (if needed in the future)
aggregate_stats['brightness'].extend(brightness_list)
aggregate_stats['contrast'].extend(contrast_list)
aggregate_stats['saturation'].extend(saturation_list)

# Extract video name for saving results
video_name = os.path.splitext(os.path.basename(movie_file))[0]

# Function to calculate additional statistical metrics
def calculate_additional_metrics(data):
    return {
        'mean': np.mean(data),
        'std_dev': np.std(data),
        'median': np.median(data),
        'iqr': iqr(data),
        'fft': fft(data),
        'hist': np.histogram(data, bins=50)[0]
    }

brightness_metrics = calculate_additional_metrics(brightness_list)
contrast_metrics = calculate_additional_metrics(contrast_list)
saturation_metrics = calculate_additional_metrics(saturation_list)

# Ensure metrics were calculated successfully
if not brightness_metrics or not contrast_metrics or not saturation_metrics:
    logging.error("Error: Failed to calculate additional metrics.")
    exit()

# Plotting brightness, contrast, and saturation with additional statistics
plt.figure(figsize=(12, 8))

# Brightness Metrics
plt.subplot(3, 1, 1)
plt.plot(range(len(video_stats[movie_file]['brightness'])), video_stats[movie_file]['brightness'], color='blue')
plt.axhline(y=brightness_metrics['mean'], color='r', linestyle='-', label='Mean')
plt.axhline(y=brightness_metrics['median'], color='g', linestyle='-', label='Median')
plt.fill_between(range(len(video_stats[movie_file]['brightness'])),
                 brightness_metrics['median'] - 0.5 * brightness_metrics['iqr'],
                 brightness_metrics['median'] + 0.5 * brightness_metrics['iqr'],
                 color='yellow', alpha=0.3, label='IQR')
plt.axhline(y=brightness_metrics['mean'] + 1.5 * brightness_metrics['std_dev'], color='orange', linestyle='--', label='High Std Dev')
plt.axhline(y=brightness_metrics['mean'] - 1.5 * brightness_metrics['std_dev'], color='orange', linestyle='--')
plt.title(f'Brightness Variation ({video_name})')
plt.xlabel('Frame Number')
plt.ylabel('Brightness')
plt.ylim(0, 255)
plt.legend()

# Contrast Metrics
plt.subplot(3, 1, 2)
plt.plot(range(len(video_stats[movie_file]['contrast'])), video_stats[movie_file]['contrast'], color='green')
plt.axhline(y=contrast_metrics['mean'], color='r', linestyle='-', label='Mean')
plt.axhline(y=contrast_metrics['median'], color='g', linestyle='-', label='Median')
plt.fill_between(range(len(video_stats[movie_file]['contrast'])),
                 contrast_metrics['median'] - 0.5 * contrast_metrics['iqr'],
                 contrast_metrics['median'] + 0.5 * contrast_metrics['iqr'],
                 color='yellow', alpha=0.3, label='IQR')
plt.axhline(y=contrast_metrics['mean'] + 1.5 * contrast_metrics['std_dev'], color='orange', linestyle='--', label='High Std Dev')
plt.axhline(y=contrast_metrics['mean'] - 1.5 * contrast_metrics['std_dev'], color='orange', linestyle='--')
plt.title(f'Contrast Variation ({video_name})')
plt.xlabel('Frame Number')
plt.ylabel('Contrast')
plt.ylim(0, 255)
plt.legend()

# Saturation Metrics
plt.subplot(3, 1, 3)
plt.plot(range(len(video_stats[movie_file]['saturation'])), video_stats[movie_file]['saturation'], color='red')
plt.axhline(y=saturation_metrics['mean'], color='r', linestyle='-', label='Mean')
plt.axhline(y=saturation_metrics['median'], color='g', linestyle='-', label='Median')
plt.fill_between(range(len(video_stats[movie_file]['saturation'])),
                 saturation_metrics['median'] - 0.5 * saturation_metrics['iqr'],
                 saturation_metrics['median'] + 0.5 * saturation_metrics['iqr'],
                 color='yellow', alpha=0.3, label='IQR')
plt.axhline(y=saturation_metrics['mean'] + 1.5 * saturation_metrics['std_dev'], color='orange', linestyle='--', label='High Std Dev')
plt.axhline(y=saturation_metrics['mean'] - 1.5 * saturation_metrics['std_dev'], color='orange', linestyle='--')
plt.title(f'Saturation Variation ({video_name})')
plt.xlabel('Frame Number')
plt.ylabel('Saturation')
plt.ylim(0, 255)
plt.legend()

plt.tight_layout()
plt.savefig(f'{video_name}_metrics_with_stats.png')
plt.close()


# Save overall statistics and color groups to Excel
df_stats = pd.DataFrame({
    'Video': [os.path.basename(video_file) for video_file in video_stats.keys()],
    'Mean Brightness': [np.mean(stats['brightness']) for stats in video_stats.values()],
    'Min Brightness': [min(stats['brightness']) for stats in video_stats.values()],
    'Max Brightness': [max(stats['brightness']) for stats in video_stats.values()],
    'Std Dev Brightness': [np.std(stats['brightness']) for stats in video_stats.values()],
    'Median Brightness': [np.median(stats['brightness']) for stats in video_stats.values()],
    'IQR Brightness': [iqr(stats['brightness']) for stats in video_stats.values()],
    'Mean Contrast': [np.mean(stats['contrast']) for stats in video_stats.values()],
    'Min Contrast': [min(stats['contrast']) for stats in video_stats.values()],
    'Max Contrast': [max(stats['contrast']) for stats in video_stats.values()],
    'Std Dev Contrast': [np.std(stats['contrast']) for stats in video_stats.values()],
    'Median Contrast': [np.median(stats['contrast']) for stats in video_stats.values()],
    'IQR Contrast': [iqr(stats['contrast']) for stats in video_stats.values()],
    'Mean Saturation': [np.mean(stats['saturation']) for stats in video_stats.values()],
    'Min Saturation': [min(stats['saturation']) for stats in video_stats.values()],
    'Max Saturation': [max(stats['saturation']) for stats in video_stats.values()],
    'Std Dev Saturation': [np.std(stats['saturation']) for stats in video_stats.values()],
    'Median Saturation': [np.median(stats['saturation']) for stats in video_stats.values()],
    'IQR Saturation': [iqr(stats['saturation']) for stats in video_stats.values()]
})

# Save results to Excel
detailed_metrics_file_path = os.path.join(f'detailed_metrics_{video_name}.xlsx')
df_stats.to_excel(detailed_metrics_file_path, index=False)

'''
# Save Fourier transform results to a CSV file
fft_data = {
    'brightness_fft': brightness_metrics['fft'],
    'contrast_fft': contrast_metrics['fft'],
    'saturation_fft': saturation_metrics['fft']
}
fft_df = pd.DataFrame(fft_data)
fft_file_path = os.path.join(f'fft_metrics_{video_name}.csv')
fft_df.to_csv(fft_file_path, index=False)
'''
logging.info('Brightness, contrast, and saturation calculation completed and saved to Excel.')

'''
# Visualization of the FFT results
plt.figure(figsize=(12, 8))

# Magnitude Spectrum of FFT - Brightness
plt.subplot(3, 1, 1)
plt.plot(np.abs(brightness_metrics['fft']), color='blue')
plt.title('Magnitude Spectrum of FFT - Brightness')
plt.ylabel('Magnitude')
plt.xlabel('Frequency')

# Magnitude Spectrum of FFT - Contrast
plt.subplot(3, 1, 2)
plt.plot(np.abs(contrast_metrics['fft']), color='green')
plt.title('Magnitude Spectrum of FFT - Contrast')
plt.ylabel('Magnitude')
plt.xlabel('Frequency')

# Magnitude Spectrum of FFT - Saturation
plt.subplot(3, 1, 3)
plt.plot(np.abs(saturation_metrics['fft']), color='red')
plt.title('Magnitude Spectrum of FFT - Saturation')
plt.ylabel('Magnitude')
plt.xlabel('Frequency')

plt.tight_layout()
plt.savefig(f'{video_name}_fft_magnitude_spectrum.png')
plt.close()
'''
'''
# Thresholds for high and low interpretation
std_dev_threshold_high = 1.5  # Multiply by mean
std_dev_threshold_low = 0.5   # Multiply by mean

# Example of how to interpret standard deviation
brightness_std_dev = brightness_metrics['std_dev']
print(brightness_std_dev)
brightness_mean = brightness_metrics['mean']

if brightness_std_dev > std_dev_threshold_high * brightness_mean:
    logging.info(f'Brightness Std Dev ({brightness_std_dev:.2f}) is considered high.')
elif brightness_std_dev < std_dev_threshold_low * brightness_mean:
    logging.info(f'Brightness Std Dev ({brightness_std_dev:.2f}) is considered low.')
else:
    logging.info(f'Brightness Std Dev ({brightness_std_dev:.2f}) is within normal range.')


saturation_std_dev = saturation_metrics['std_dev']
print(saturation_std_dev)
saturation_mean = saturation_metrics['mean']

if saturation_std_dev > std_dev_threshold_high * saturation_mean:
    logging.info(f'Saturation Std Dev ({saturation_std_dev:.2f}) is considered high.')
elif saturation_std_dev < std_dev_threshold_low * saturation_mean:
    logging.info(f'Saturation Std Dev ({saturation_std_dev:.2f}) is considered low.')
else:
    logging.info(f'Saturation Std Dev ({saturation_std_dev:.2f}) is within normal range.')

contrast_std_dev = contrast_metrics['std_dev']
print(contrast_std_dev)
contrast_mean = contrast_metrics['mean']

if contrast_std_dev > std_dev_threshold_high * contrast_mean:
    logging.info(f'Contrast Std Dev ({contrast_std_dev:.2f}) is considered high.')
elif contrast_std_dev < std_dev_threshold_low * contrast_mean:
    logging.info(f'Contrast Std Dev ({contrast_std_dev:.2f}) is considered low.')
else:
    logging.info(f'Contrast Std Dev ({contrast_std_dev:.2f}) is within normal range.')
'''