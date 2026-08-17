import streamlit as st

st.title("Brain Tumor Detection")

st.write(
    "Upload an MRI image to detect tumor."
)

uploaded_file = st.file_uploader(
    "Choose MRI Image",
    type=["jpg", "png", "jpeg"]
)

if uploaded_file:

    st.image(
        uploaded_file,
        caption="Uploaded MRI",
        use_container_width=True
    )

    st.success(
        "Image Uploaded Successfully"
    )