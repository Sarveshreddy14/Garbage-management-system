# paste into your Streamlit app prediction page
import tensorflow as tf
import streamlit as st
import io
from PIL import Image
import numpy as np
from tensorflow.keras.applications.efficientnet import preprocess_input

# load model once (cached)
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("efficientnet_b0_best_finetuned.h5")

model = load_model()
class_names = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
img_size = (224, 224)

st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Introduction", "Garbage Prediction"])

if page == "Introduction":
    st.title("🗑️ Garbage Image Classification Using Deep Learning")
    st.write("""
    This project aims to classify garbage into 6 categories:
    **Cardboard, Glass, Metal, Paper, Plastic, Trash.**

    ### Model Used
    - **Base Model**: EfficientNetB0 (pretrained on ImageNet)
    - **Fine-tuning**: Last 20 layers unfrozen, trained with learning rate scheduling
    - **Class Balancing**: Used class weights to reduce bias from imbalanced dataset
    - **Accuracy**: Achieved over 85% validation accuracy

    ### Why This Project?
    Efficient garbage classification can help in automating waste segregation, 
    reducing human effort, and enabling better recycling and waste management.
    """)

elif page == "Garbage Prediction":
    st.title("♻️ Garbage Prediction")

    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        # --- debug info to confirm new upload ---
        st.write("Filename:", uploaded_file.name)
        try:
            st.write("File size (bytes):", uploaded_file.size)
        except Exception:
            st.write("File size not available")

        # read bytes fresh every time (important)
        img_bytes = uploaded_file.getvalue()            # returns bytes

        # open via BytesIO to ensure independent object each time
        image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        if st.checkbox("Show uploaded image", value=True):
            st.image(image, caption="Uploaded Image", use_container_width=True)

        # preprocess for model
        img = image.resize(img_size)
        arr = np.asarray(img).astype(np.float32)       # shape (224,224,3)
        

        # EfficientNet expects preprocess_input
        arr_p = preprocess_input(arr)                  # do not divide by 255 if you used preprocess_input during training

        batch = np.expand_dims(arr_p, axis=0)          # shape (1,224,224,3)

        # Make sure predict is *not* cached
        preds = model.predict(batch, verbose=0)
        pred_idx = int(np.argmax(preds, axis=1)[0])
        pred_class = class_names[pred_idx]
        confidence = float(np.max(preds) * 100)

        st.success(f"Predicted: **{pred_class}** ({confidence:.2f}%)")
