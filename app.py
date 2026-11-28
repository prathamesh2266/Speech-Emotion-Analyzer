import streamlit as st
import subprocess
import tempfile
import os
import json
from datetime import datetime


# -------------------------------------------------
# Page configuration
# -------------------------------------------------

st.set_page_config(
    page_title="Speech Emotion Analyzer",
    page_icon="🎙️",
    layout="centered"
)

if "reset_recording" not in st.session_state:
    st.session_state.reset_recording = False

# -------------------------------------------------
# Create recordings folder
# -------------------------------------------------

RECORDINGS_FOLDER = "recordings"

os.makedirs(RECORDINGS_FOLDER, exist_ok=True)


# -------------------------------------------------
# Title
# -------------------------------------------------

st.title("🎙️ Speech Emotion Analyzer")

st.write(
    "Analyze emotions from speech using a trained deep learning model."
)

st.divider()


# -------------------------------------------------
# Record voice
# -------------------------------------------------

st.subheader("🎤 Record Your Voice")

audio_recording = st.audio_input(
    "Click here to record your voice",
    key="voice_recorder"
)


# -------------------------------------------------
# Upload WAV file
# -------------------------------------------------

st.write("**Or upload a WAV audio file:**")

uploaded_file = st.file_uploader(
    "Choose a WAV file",
    type=["wav"]
)


# -------------------------------------------------
# Select audio
# -------------------------------------------------

audio_file = None

if audio_recording is not None:

    audio_file = audio_recording

    st.success("Voice recording received.")

elif uploaded_file is not None:

    audio_file = uploaded_file

    st.success("Audio file uploaded.")


# -------------------------------------------------
# Analyze audio
# -------------------------------------------------

if audio_file is not None:

    st.audio(audio_file)

    if st.button(
        "🔍 Analyze Voice",
        use_container_width=True
    ):

        try:

            # -------------------------------------------------
            # Create unique filename
            # -------------------------------------------------

            timestamp = datetime.now().strftime(
                "%Y%m%d_%H%M%S"
            )

            recording_name = (
                f"recording_{timestamp}.wav"
            )

            recording_path = os.path.join(
                RECORDINGS_FOLDER,
                recording_name
            )


            # -------------------------------------------------
            # Save recording permanently
            # -------------------------------------------------

            with open(recording_path, "wb") as file:

                file.write(
                    audio_file.getvalue()
                )


            st.info(
                f"Recording saved as: {recording_name}"
            )


            # -------------------------------------------------
            # Path to model environment
            # -------------------------------------------------

            model_python = (
                r"C:\Users\prath\anaconda3\envs"
                r"\speech-emotion\python.exe"
            )


            # -------------------------------------------------
            # Run prediction
            # -------------------------------------------------

            result = subprocess.run(
                [
                    model_python,
                    "predict.py",
                    recording_path
                ],
                capture_output=True,
                text=True,
                cwd=os.getcwd()
            )


            # -------------------------------------------------
            # Check prediction result
            # -------------------------------------------------

            if result.returncode != 0:

                st.error(
                    "Something went wrong while "
                    "analyzing the audio."
                )

                st.code(result.stderr)


            else:

                # -------------------------------------------------
                # Read JSON prediction
                # -------------------------------------------------

                prediction = json.loads(
                    result.stdout.strip()
                )


                label = prediction["label"]

                confidence = prediction["confidence"]

                class_index = prediction["class_index"]


                # -------------------------------------------------
                # Separate gender and emotion
                # -------------------------------------------------

                parts = label.split(" ", 1)

                gender = parts[0]

                emotion = parts[1]


                # -------------------------------------------------
                # Display result
                # -------------------------------------------------

                st.divider()

                st.subheader("📊 Analysis Result")

                st.write("### 👤 Gender")
                st.write(f"### {gender}")

                st.write("### 🎭 Emotion")
                st.write(f"### {emotion}")

                st.write("### 🎯 Confidence")
                st.write(f"### {confidence * 100:.2f}%")

                st.progress(confidence)

                st.divider()

                if st.button(
                    "🔄 Record Another Voice",
                    use_container_width=True
                ):
                    st.session_state.reset_recording = True
                    st.rerun()


                st.caption(
                    f"Model class: {class_index}"
                )


        except Exception as e:

            st.error(
                "Unable to process the audio."
            )

            st.code(str(e))


# -------------------------------------------------
# Previous recordings
# -------------------------------------------------

# -------------------------------------------------
# Footer
# -------------------------------------------------

st.divider()

st.caption(
    "Speech Emotion Analyzer • "
    "By Prathamesh Patil"
)