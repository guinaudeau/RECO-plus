import cv2
import os
from deepface import DeepFace
import json
import numpy as np
from collections import defaultdict

def analyze_video(video_path, output_folder, tolerance=0.6):
    """
    Analyze faces in a video directly from frames without saving them to disk,
    and track the number of occurrences of each unique face.

    :param video_path: Path to the video file.
    :param output_folder: Folder to save the analysis results.
    :param frame_rate: Number of frames to skip between each analysis (e.g., frame_rate=1 means analyze every frame).
    :param tolerance: Tolerance for face comparison (lower values mean stricter matching).
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    video = cv2.VideoCapture(video_path)
    fps = video.get(cv2.CAP_PROP_FPS)
    frame_rate = int(fps)  # Analyze one frame per second

    count = 0
    known_faces = [] # List to store known faces and their embeddings
    face_counts = defaultdict(int) # Dictionary to track the occurrences of each face ID

    # Iterate over video frames
    while True:
        ret, frame = video.read()
        if not ret:
            break
        if count % frame_rate == 0: # Only analyze one frame per second (can be adjusted)
            print(f"Analyzing frame {count}")

            # Detect faces in the current frame
            try:
                # Ensure frame is in uint8 format (required by DeepFace)
                if frame.dtype != np.uint8:
                    frame = frame.astype(np.uint8)

                # Extract faces from the frame using DeepFace
                face_objs = DeepFace.extract_faces(frame, detector_backend="mtcnn", enforce_detection=False)

                '''
                # Inspecter visuellement les visages extraits
                for face_obj in face_objs:
                    face = face_obj["face"]
                    cv2.imshow("Detected Face", face)
                    cv2.waitKey(0)
                    cv2.destroyAllWindows()
                '''

            except Exception as e:
                print(f"Error extracting faces in frame {count}: {e}")
                continue

            # Save the full frame (with faces detected) for later inspection
            frame_filename = os.path.join(output_folder, f"frame_{count:04d}.jpg")
            cv2.imwrite(frame_filename, frame)
            print(f"Saved frame {count}")

            if face_objs:
                for i, face_obj in enumerate(face_objs):
                    print(face_obj)
                    face = face_obj["face"] # Extract the face image
                    # Save the face image for later inspection
                    face_filename = os.path.join(output_folder, f"frame_{count:04d}_face_{i}.jpg")

                    try:
                        # Normalize the face image (ensure pixel values are between 0 and 255)
                        if face.max() <= 1.0:
                            face = (face * 255).astype(np.uint8)

                        # Convert face image to BGR (DeepFace works with RGB, but OpenCV saves as BGR)
                        if face.shape[2] == 3:  # If the face is in color (3 channels)
                            face_bgr = cv2.cvtColor(face, cv2.COLOR_RGB2BGR)
                        else:
                            face_bgr = face # For grayscale faces (1 channel)

                        # Debugging: Check the face image data before saving
                        print(f"Face {i} data in frame {count}: dtype={face_bgr.dtype}, shape={face_bgr.shape}, min={face_bgr.min()}, max={face_bgr.max()}")

                        # Save the face image
                        cv2.imwrite(face_filename, face_bgr)
                        print(f"Saved face image for frame {count}, face {i}")
                        
                        # Perform analysis (emotion, age, gender, race) using DeepFace
                        analysis = DeepFace.analyze(face, actions=['emotion', 'age', 'gender', 'race'], enforce_detection=False)
                        analysis_filename = os.path.join(output_folder, f"frame_{count:04d}_face_{i}_analysis.json")
                        with open(analysis_filename, 'w') as f:
                            json.dump(analysis, f, indent=4)
                        print(f"Saved analysis for frame {count}, face {i}")

                        # Get the facial embedding (a numerical representation of the face)
                        embedding = DeepFace.represent(face, model_name='Facenet', enforce_detection=False)[0]["embedding"]
                        matched = False

                        # Compare the face with known faces
                        for known_face in known_faces:
                            known_embedding = known_face["encoding"]
                            try:
                                # Use cosine distance to compare face embeddings
                                distance = DeepFace.verify(img1_path={"embedding": known_embedding}, img2_path={"embedding": embedding}, model_name='Facenet', distance_metric='cosine', enforce_detection=False)["distance"]
                                if distance < tolerance: # If distance is below the tolerance, faces match
                                    face_counts[known_face["id"]] += 1
                                    matched = True # Mark face as matched
                                    break
                            except Exception as e:
                                print(f"Error verifying face {i} in frame {count}: {e}")
                                continue

                        if not matched: # If no match was found, assign a new ID to this face
                            face_id = len(known_faces) + 1
                            known_faces.append({
                                "id": face_id,
                                "encoding": embedding,
                                "file": face_filename
                            })
                            face_counts[face_id] += 1

                    except Exception as e:
                        print(f"Error analyzing face {i} in frame {count}: {e}")

        count += 1

    video.release() # Release the video capture object when done


    # Save the main characters (faces) and their counts to a JSON file
    main_characters = [{"id": face["id"], "file": face["file"], "count": face_counts[face["id"]]} for face in known_faces]
    main_characters.sort(key=lambda x: x["count"], reverse=True)

    main_characters_filename = os.path.join(output_folder, "main_characters.json")
    with open(main_characters_filename, 'w') as f:
        json.dump(main_characters, f, indent=4)

    print("Finished analyzing video.")
    print(f"Saved main characters analysis to {main_characters_filename}")

# Example usage
video_path = 'C:/Users/Agathe/Desktop/CNRS/Computer_Vision/test_homeland_visage.mp4'
output_folder = 'C:/Users/Agathe/Desktop/CNRS/Computer_Vision/Face detection/Results/Sex and the City'
analyze_video(video_path, output_folder, tolerance=0.6)  # Analyze one frame per second

    