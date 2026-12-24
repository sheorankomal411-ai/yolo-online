import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO

st.set_page_config(page_title="Object Detector", page_icon="🔍")


@st.cache_resource
def load_model():
    return YOLO("yolov5su.pt")  # pretrained YOLOv5, downloads on first run


st.title("🔍 Object Detector")
st.write("Upload a photo and see what is in it.")
file = st.file_uploader("Choose a photo", type=["jpg", "jpeg", "png"])

if file:
    photo = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    with st.spinner("Detecting..."):
        result = load_model()(photo, conf=0.4)[0]
    st.image(result.plot(), channels="BGR")
    names = [result.names[int(c)] for c in result.boxes.cls]
    if names:
        st.success(", ".join(f"{n}: {names.count(n)}" for n in sorted(set(names))))
    else:
        st.info("No objects found.")
