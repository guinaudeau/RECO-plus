Visual criteria code:

- Saturation / Contrast / Brightness : "characteristics_one_movie.py" - To use it, change the path to the video you want to analyze in movie_file=''. You will have files {video_name}metrics_with_stats.png and detailed_metrics_{video_name}.xlsx saved with the mean, std, min, max of  Brightness/ Contrast / Saturation

- Warm/Cold tones : "color_tones.py" - This script processes a video to determine its warmth score, which is based on the color temperature of frames. It evaluates whether frames tend to be warmer (red/yellow tones) or cooler (blue/green tones).

- Shot rythm : from the git : https://github.com/soCzech/TransNetV2?tab=readme-ov-file - "shot_detection.py" - This project utilizes the TransNetV2 model for automatic shot boundary detection in videos. It analyzes video files to detect scene transitions, categorize shot lengths, and compute relevant statistics such as the average scene duration.
To use it, you need to see the requirements from the git: 
    - I create a virtual environment and activate it: transnet-env\Scripts\activate
    - cd TransNetV2
    - git lfs install
    - git lfs pull
    - Run the code. 
You will have /path/to/video.mp4.scenes.txt file containing a list of scenes - pairs of start-frame-index, end-frame-index (indexed from zero, both limits inclusive). /path/to/video.mp4.predictions.txt file with each line containing raw predictions for corresponding frame (first number is from the first 'single-frame-per-transition' head, the second from 'all-frames-per-transition' head).
Optionally it creates visualization in file /path/to/video.mp4.vis.png 
You will get the proportion of Very quick shots/ Quick shots/ Medium shots/ Long shots/ Very long shots & the ratio number of scenes / seconds.

- Optical Flow : This script analyzes a video using optical flow, a technique that tracks motion between consecutive frames. It estimates how objects move in a scene and computes a motion intensity score. In the terminal, you will get the Maximum Optical Flow, Optical Flow score, Optical Flow std & a plot of the evolution of the optical flow.
    1. Loads the video and detects keypoints using Shi-Tomasi corner detection.
    2. Tracks motion using the Lucas-Kanade optical flow method.
    3. Calculates motion vectors between frames.
    4. Computes statistics:
        - Optical flow score: Average motion magnitude.
        - Standard deviation: Measures variation in motion.
        - Plots motion over time (optional).

- Face detection : "test_deepface.py" - This script processes a video file to detect and analyze faces in its frames. It tracks the occurrence of each unique face, performs facial emotion, age, gender, and race analysis, and stores the results in specified output files. The script uses OpenCV for video frame extraction and the DeepFace library for face detection, recognition, and analysis.