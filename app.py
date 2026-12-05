
import streamlit as st
import cv2
import av
from threading import Lock
from deepface import DeepFace
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

st.set_page_config(
    page_title="AI Emotion Detection",
    page_icon="😊",
    layout="wide"
)

# Shared storage for last detected emotion scores
@st.cache_resource
def get_emotion_store():
    return {
        "emotion": "Detecting...",
        "emotions": {},
        "region": {},
        "lock": Lock()
    }


store = get_emotion_store()

st.title("😊 AI Facial Emotion Detection")
st.write("Real-Time Facial Expression Recognition")


class EmotionProcessor(VideoProcessorBase):

    def __init__(self):
        self.frame_count = 0

    def recv(self, frame):

        img = frame.to_ndarray(format="bgr24")
        self.frame_count += 1

        if self.frame_count % 10 == 0:

            try:
                result = DeepFace.analyze(
                    img,
                    actions=["emotion"],
                    enforce_detection=False,
                    detector_backend="opencv"
                )

                with store["lock"]:
                    store["emotion"] = result[0]["dominant_emotion"]
                    store["emotions"] = result[0]["emotion"].copy()
                    store["region"] = result[0]["region"].copy()

            except Exception as e:
                print("Detection Error:", e)

        with store["lock"]:
            region = store["region"].copy()
            emotion = store["emotion"]

        if region:
            x = region.get("x", 0)
            y = region.get("y", 0)
            w = region.get("w", 0)
            h = region.get("h", 0)

            if w > 0 and h > 0:
                cv2.rectangle(
                    img,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

        cv2.putText(
            img,
            "Emotion: " + emotion.upper(),
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        return av.VideoFrame.from_ndarray(
            img,
            format="bgr24"
        )


        st.markdown("""
<style>
video {
    width: 200px !important;
    max-width: 100% !important;
     height: 300px !important;
    max-height: 100% !important;
}
</style>
""")



st.subheader("📷 Live Camera")



ctx = webrtc_streamer(
    key="emotion-dashboard",
    video_processor_factory=EmotionProcessor,
    media_stream_constraints={
        "video": True,
        "audio": False
    },
    async_processing=True
)

st.divider()

st.subheader("📊 Emotion Analysis")

with store["lock"]:
    current_emotion = store["emotion"]
    current_emotions = store["emotions"].copy()

if current_emotions:

    if ctx.state.playing:
        st.success("Camera is running")
    else:
        st.info("Camera stopped - Showing last detected scores")

    st.metric(
        "Dominant Emotion",
        current_emotion.upper()
    )

    columns = st.columns(2)

    for index, (emotion, score) in enumerate(current_emotions.items()):

        with columns[index % 2]:

            st.write(f"**{emotion.upper()} - {score:.2f}%**")

            st.progress(
                min(100, max(0, int(score)))
            )

else:
    st.info("Start camera to detect emotions.")

st.divider()


