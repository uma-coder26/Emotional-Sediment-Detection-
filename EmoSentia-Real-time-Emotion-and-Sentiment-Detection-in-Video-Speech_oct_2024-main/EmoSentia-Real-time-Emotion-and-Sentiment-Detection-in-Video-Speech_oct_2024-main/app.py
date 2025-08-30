import cv2
from deepface import DeepFace
import streamlit as st
import tempfile
import time
from pydub import AudioSegment
import speech_recognition as sr
from transformers import pipeline  # Hugging Face's sentiment analysis pipeline
from pydub.exceptions import CouldntDecodeError
from speech_recognition import UnknownValueError
import ffmpeg  # ffmpeg-python library to check for audio stream

st.title("Live Emotion and Sentiment Detection on Video")

# Initialize the sentiment analysis pipeline
sentiment_analysis = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

# Upload a video file
uploaded_file = st.file_uploader("Choose a video...", type=["mp4", "mov", "avi"])

if uploaded_file is not None:
    # Save the uploaded video to a temporary file
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_file.read())

    # Check if the video file has an audio stream
    try:
        probe = ffmpeg.probe(tfile.name)
        audio_streams = [stream for stream in probe['streams'] if stream['codec_type'] == 'audio']
        
        if audio_streams:
            # Extract audio if the video has an audio stream
            audio_path = tempfile.mktemp(suffix='.wav')
            video = AudioSegment.from_file(tfile.name)
            video.export(audio_path, format="wav")
            
            # Initialize the speech recognizer
            recognizer = sr.Recognizer()
            audio_file = sr.AudioFile(audio_path)
        else:
            st.write("Warning: The uploaded video file has no audio stream. Sentiment analysis will not be performed.")
            audio_file = None

    except Exception as e:
        st.write("Error during audio stream check:", e)
        audio_file = None

    # Open the video file using OpenCV
    cap = cv2.VideoCapture(tfile.name)

    # Get video properties for output video writer
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    # Create a temporary file to save the processed video
    output_path = tempfile.mktemp(suffix='.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 'mp4v' codec for compatibility with .mp4 format
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

    if not out.isOpened():
        st.write("Error: VideoWriter failed to initialize.")
    else:
        stframe = st.empty()  # Placeholder for displaying frames in real-time

        # If audio is available, process it in segments for sentiment analysis
        if audio_file:
            segment_duration = 3  # Duration of each segment in seconds
            segment_number = 1

            with audio_file as source:
                recognizer.adjust_for_ambient_noise(source)
                
                while True:
                    try:
                        # Process each audio segment
                        audio_data = recognizer.record(source, duration=segment_duration)
                        if not audio_data.frame_data:
                            break  # Exit loop if no more audio data

                        # Transcribe the audio segment
                        try:
                            text = recognizer.recognize_google(audio_data)
                            st.write(f"Segment {segment_number} Text:", text)

                            # Perform sentiment analysis
                            sentiment = sentiment_analysis(text[:512])  # Truncate text if too long
                            sentiment_label = sentiment[0]['label'] if sentiment else "No sentiment detected"
                            st.write(f"Segment {segment_number} Sentiment:", sentiment_label)

                        except UnknownValueError:
                            st.write(f"Segment {segment_number} could not be understood and was skipped.")

                        segment_number += 1

                    except Exception as e:
                        st.write("Error in processing audio segment:", e)
                        break

        # Process video for emotion detection
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Convert the frame from BGR to RGB for DeepFace compatibility
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            try:
                # Use DeepFace to analyze the frame for emotions
                result = DeepFace.analyze(rgb_frame, actions=['emotion'], enforce_detection=False)

                # Extract the dominant emotion
                emotion = result[0]['dominant_emotion']
                face_areas = result[0]['region']  # Get face coordinates

                # Draw bounding box around the detected face
                x, y, w, h = face_areas['x'], face_areas['y'], face_areas['w'], face_areas['h']
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

                # Overlay emotion on top of the detected face
                cv2.putText(frame, f"Emotion: {emotion}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

                # Write the processed frame to the output video file
                out.write(frame)

                # Convert frame to RGB for displaying in Streamlit
                rgb_frame_with_emotion = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Display the frame in Streamlit
                stframe.image(rgb_frame_with_emotion, channels="RGB")

                # Control frame rate
                time.sleep(0.03)

            except Exception as e:
                st.write("Error detecting emotion:", e)
                break

        # Release resources
        cap.release()
        out.release()

        # Display the processed video
        st.video(output_path)
