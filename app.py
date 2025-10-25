import streamlit as st
import numpy as np
from PIL import Image
from insightface.app import FaceAnalysis
from sklearn.metrics.pairwise import cosine_similarity

# ------------------------------
# Load Buffalo_L model
# ------------------------------
@st.cache_resource
def load_model():
    model = FaceAnalysis(name="buffalo_l", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    model.prepare(ctx_id=0)
    return model

model = load_model()

threshold = 90

# ------------------------------
# Session State Initialization
# ------------------------------
if "face_db" not in st.session_state:
    st.session_state.face_db = []  # list of tuples (name, embedding)

# ------------------------------
# Streamlit App
# ------------------------------
st.title("UniFace: AI-Powered Facial Deduplication System")
st.write("Upload an image and provide a name. When you click **Apply**, the system checks if this face already exists. If not, it adds it automatically.")

# threshold = st.slider("Similarity Threshold (%)", 80, 99, 95)
uploaded_image = st.file_uploader("Upload a face image", type=["jpg", "jpeg", "png"])
person_name = st.text_input("Enter the person's name")

apply_button = st.button("✅ Apply")

if apply_button:
    if not uploaded_image:
        st.error("⚠️ Please upload an image first.")
    elif not person_name:
        st.error("⚠️ Please enter a name for the person.")
    else:
        image = Image.open(uploaded_image).convert("RGB")
        st.image(image, caption=f"Uploaded Image: {person_name}", width=300)
        img_np = np.array(image)

        faces = model.get(img_np)
        if len(faces) == 0:
            st.error("❌ No face detected in this image.")
        else:
            query_embedding = faces[0].embedding.reshape(1, -1)

            if st.session_state.face_db:
                # Compare with existing embeddings
                names, stored_embeddings = zip(*st.session_state.face_db)
                stored_embeddings = np.array(stored_embeddings)

                similarities = cosine_similarity(query_embedding, stored_embeddings)[0]
                best_idx = np.argmax(similarities)
                best_score = similarities[best_idx] * 100
                matched_name = names[best_idx]

                if best_score >= threshold:
                    st.warning(
                        f"✅ Match Found! This face already exists as **{matched_name}** "
                        f"({best_score:.2f}% similarity)"
                    )
                else:
                    # st.warning(
                    #     f"🆕 No match found (closest: {matched_name}, {best_score:.2f}%). "
                    #     f"Adding **{person_name}** to the database..."
                    # )
                    st.session_state.face_db.append((person_name, faces[0].embedding))
                    st.success(f"✅ Added **{person_name}** successfully! Total in DB: {len(st.session_state.face_db)}")
            else:
    
                st.session_state.face_db.append((person_name, faces[0].embedding))
                # st.success(f"✅ Added **{person_name}** as the first entry in the database.")
