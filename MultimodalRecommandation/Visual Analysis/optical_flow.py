
import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt


def calculate_optical_flow_and_visualize(video_path, win_size, max_level):

    """
    Computes and visualizes the optical flow of a video using the Lucas-Kanade method.

    Parameters:
    video_path (str): Path to the video file.
    win_size (int): Size of the search window at each pyramid level.
    max_level (int): Number of pyramid levels for the optical flow calculation.

    Returns:
    tuple: (optical_flow_data, optical_flow_score, optical_flow_std_dev, magnitudes)
        - optical_flow_data: List of movement vectors ((x_old, y_old), (x_new, y_new))
        - optical_flow_score: Mean magnitude of the optical flow vectors
        - optical_flow_std_dev: Standard deviation of the flow magnitudes
        - magnitudes: List of all individual magnitudes
    """

    # Parameters for Shi-Tomasi feature detection (corner detection)
    feature_params = dict(maxCorners = 5, qualityLevel = 0.8, minDistance = 15, blockSize = 50)

    # Explanation of feature detection parameters:
    # - maxCorners: Maximum number of corners to return. If there are more, the strongest ones are kept.
    # - qualityLevel: Minimum quality of corners (0-1). 1 means only the strongest corners are kept.
    # - minDistance: Minimum distance between detected corners.
    # - blockSize: Neighborhood size for averaging during corner detection.

    # Parameters for Lucas-Kanade optical flow
    lk_params = dict(winSize=(win_size, win_size),
                     maxLevel=max_level,
                     criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 1000, 0.03))
    
    # Explanation of optical flow parameters:
    # - winSize: Size of the search window at each pyramid level.
    # - maxLevel: Number of pyramid levels for tracking motion at different scales.
    # - criteria: Stopping criteria:
    # - Stops after 1000 iterations OR when the position difference is below 0.03.

    # Open the video file
    cap = cv.VideoCapture(video_path)
    ret, old_frame = cap.read()
    
    # Loop until we find a valid frame with detectable features
    while ret:
        old_gray = cv.cvtColor(old_frame, cv.COLOR_BGR2GRAY)
        p0 = cv.goodFeaturesToTrack(old_gray, mask=None, **feature_params)
        if p0 is not None and len(p0) > 0:
            break
        ret, old_frame = cap.read()
    
    if not ret:
        print("Cannot find good features to track in the video")
        return

    # Create a mask for visualization (tracks optical flow paths)
    mask = np.zeros_like(old_frame)

    frame_count = 0
    optical_flow_data = [] # Stores movement vectors

    # Process each frame in the video
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY) # Convert to grayscale

        if p0 is not None and len(p0) > 0:
            # Compute optical flow using Lucas-Kanade method
            p1, st, err = cv.calcOpticalFlowPyrLK(old_gray, frame_gray, p0, None, **lk_params)

            if p1 is not None:
                # Keep only good feature points (where tracking was successful)
                good_new = p1[st == 1]
                good_old = p0[st == 1]

                for i, (new, old) in enumerate(zip(good_new, good_old)):
                    a, b = new.ravel() # New position
                    c, d = old.ravel() # Previous position

                    # Draw the optical flow paths
                    mask = cv.line(mask, (int(a), int(b)), (int(c), int(d)), (0, 255, 0), 2)
                    frame = cv.circle(frame, (int(a), int(b)), 5, (0, 255, 0), -1)

                    # Store movement vectors
                    optical_flow_data.append(((c, d), (a, b)))
                    
                '''
                img = cv.add(frame, mask)
                cv.imshow('frame', img)
                if cv.waitKey(30) & 0xFF == 27:
                    break
                '''
                # Update previous frame and points
                old_gray = frame_gray.copy()
                p0 = good_new.reshape(-1, 1, 2)
            else:
                p0 = None
        else:
            # Re-detect features if too few remain
            p0 = cv.goodFeaturesToTrack(frame_gray, mask=None, **feature_params)
            old_gray = frame_gray.copy()
        
        frame_count += 1
        if p0 is None or len(p0) <2:
            p0 = cv.goodFeaturesToTrack(frame_gray, mask=None, **feature_params)
            if p0 is not None:
                old_gray = frame_gray.copy()

    cap.release()
    cv.destroyAllWindows()

    # Compute magnitude of optical flow vectors
    magnitudes = [np.linalg.norm(np.array(new) - np.array(old)) for (old, new) in optical_flow_data]
    #print("Valeur maximale: ", max(magnitudes))

    # Calculate mean and standard deviation of the movement
    optical_flow_score = np.mean(magnitudes) if magnitudes else 0
    optical_flow_std_dev = np.std(magnitudes) if magnitudes else 0

    return optical_flow_data, optical_flow_score, optical_flow_std_dev, magnitudes

def plot_magnitudes(magnitudes, mean, std_dev):

    """
    Plots the optical flow magnitudes over time.

    Parameters:
    magnitudes (list): List of movement magnitudes.
    mean (float): Mean magnitude.
    std_dev (float): Standard deviation of magnitudes.
    """

    plt.figure(figsize=(10, 5))
    plt.plot(magnitudes, label='Optical Flow Magnitudes')
    plt.axhline(y=mean, color='r', linestyle='-', label='Mean')
    plt.axhline(y=mean + std_dev, color='g', linestyle='--', label='Mean + 1 Std Dev')
    plt.axhline(y=mean - std_dev, color='g', linestyle='--', label='Mean - 1 Std Dev')
    plt.xlabel('Frame')
    plt.ylabel('Magnitude')
    plt.title('Optical Flow Magnitudes Over Time')
    plt.legend()
    plt.show()

# Example usage
movie_path='file.mp4'

win_size = 32  # Window size for optical flow tracking
max_level = 10  # Number of pyramid levels

# Run the optical flow analysis
optical_flow_data, optical_flow_score, optical_flow_std_dev, magnitudes = calculate_optical_flow_and_visualize(movie_path, win_size, max_level)

# Print results
print("Optical Flow Score:", optical_flow_score)
print("Optical Flow Standard Deviation:", optical_flow_std_dev)

# Plot the magnitudes
plot_magnitudes(magnitudes, optical_flow_score, optical_flow_std_dev)
