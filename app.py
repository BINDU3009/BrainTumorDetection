
import streamlit as st
import cv2
import numpy as np
import joblib
import os
import json

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Brain Tumour Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = "model/brain_tumor_svm.joblib"
RESULTS_PATH = "model/evaluation_results.json"


# ==========================================
# 2. MODERN DASHBOARD DESIGN
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #f4f7fc;
}

/* Main content */

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background: #102b4e;
}

section[data-testid="stSidebar"] * {
    color: white !important;
}

section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 12px;
}

section[data-testid="stSidebar"] label {
    background: rgba(255,255,255,0.07);
    padding: 12px;
    border-radius: 9px;
}

/* Header */

.dashboard-header {
    background: linear-gradient(120deg, #12345a, #1769aa);
    padding: 28px;
    border-radius: 16px;
    color: white;
    margin-bottom: 24px;
}

.dashboard-header h1 {
    color: white;
    font-size: 30px;
    margin: 0;
}

.dashboard-header p {
    color: #dceafa;
    font-size: 14px;
    margin-bottom: 0;
}

/* Section titles */

.section-heading {
    color: #16385f;
    font-size: 22px;
    font-weight: 750;
    margin-top: 20px;
    margin-bottom: 15px;
}

/* Metric cards */

.metric-card {
    background: white;
    border: 1px solid #e2eaf3;
    border-radius: 13px;
    padding: 20px;
    min-height: 112px;
    box-shadow: 0 3px 12px rgba(30,60,90,0.04);
}

.metric-label {
    color: #6c7d91;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #16385f;
    font-size: 27px;
    font-weight: 800;
    margin-top: 8px;
}

/* Information panels */

.info-panel {
    background: white;
    border: 1px solid #e2eaf3;
    border-radius: 13px;
    padding: 22px;
    margin-bottom: 15px;
}

/* Upload area */

div[data-testid="stFileUploader"] {
    background: white;
    border: 1px dashed #83a9d3;
    border-radius: 13px;
    padding: 15px;
}

/* Buttons */

.stButton > button {
    background: #1769aa;
    color: white;
    border: none;
    border-radius: 9px;
    height: 45px;
    font-weight: 650;
    width: 100%;
}

.stButton > button:hover {
    background: #10558e;
    color: white;
}

/* Footer */

.footer {
    color: #8190a3;
    text-align: center;
    font-size: 12px;
    padding: 25px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD MODEL
# ==========================================

if not os.path.exists(MODEL_PATH):
    st.error("Trained model not found. Please run train_model.py.")
    st.stop()


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()


# ==========================================
# 4. LOAD EVALUATION RESULTS
# ==========================================

if os.path.exists(RESULTS_PATH):
    with open(RESULTS_PATH, "r") as file:
        evaluation = json.load(file)
else:
    evaluation = None


# ==========================================
# 5. FEATURE EXTRACTION
# Must match train_model.py
# ==========================================

def extract_features(image):

    gray = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    )

    resized = cv2.resize(
        gray, (64, 64)
    )

    normalized = resized.astype(
        np.float32
    ) / 255.0

    mean = np.mean(normalized)
    std = np.std(normalized)
    minimum = np.min(normalized)
    maximum = np.max(normalized)

    histogram = cv2.calcHist(
        [resized],
        [0],
        None,
        [32],
        [0, 256]
    ).flatten()

    histogram = histogram / (
        histogram.sum() + 1e-7
    )

    features = np.concatenate([
        normalized.flatten(),
        histogram,
        np.array([
            mean,
            std,
            minimum,
            maximum
        ])
    ])

    return features.reshape(1, -1)


# ==========================================
# 6. SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.markdown(
        "<h1 style='font-size:25px;'>🧠 NeuroScan</h1>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='font-size:12px;color:#b9cce0 !important;'>"
        "BRAIN MRI ANALYSIS SYSTEM</p>",
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown(
        "<p style='font-weight:700;'>MAIN MENU</p>",
        unsafe_allow_html=True
    )

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "MRI Detection",
            "Model Performance",
            "About Project"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown(
        "<p style='font-size:12px;color:#b9cce0 !important;'>"
        "PROJECT TECHNOLOGY</p>",
        unsafe_allow_html=True
    )

    st.markdown("""
    - Python
    - OpenCV
    - NumPy
    - Scikit-learn
    - Support Vector Machine
    - Streamlit
    """)

    st.divider()

    st.caption("Academic Project | 2026")


# ==========================================
# 7. COMMON HEADER
# ==========================================

st.markdown("""
<div class="dashboard-header">
    <h1>Brain Tumour Detection System</h1>
    <p>
        MRI Image Processing, Segmentation and
        Machine Learning Classification
    </p>
</div>
""", unsafe_allow_html=True)

left, right = st.columns([4, 1])

with left:
    st.markdown(
        "<p style='color:#62758c;font-size:13px;'>"
        "Welcome to your MRI analysis workspace"
        "</p>",
        unsafe_allow_html=True
    )

with right:
    st.markdown(
        "<p style='text-align:right;color:#16845b;"
        "font-size:13px;font-weight:700;'>● SYSTEM READY</p>",
        unsafe_allow_html=True
    )


# ==========================================
# 8. REUSABLE METRIC CARD
# ==========================================

def metric_card(label, value):

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# 9. DASHBOARD HOME
# ==========================================

if page == "Dashboard":

    st.markdown(
        '<div class="section-heading">Dashboard Overview</div>',
        unsafe_allow_html=True
    )

    if evaluation:

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            metric_card(
                "Total MRI Images",
                evaluation["total_images"]
            )

        with c2:
            metric_card(
                "Training Images",
                evaluation["training_images"]
            )

        with c3:
            metric_card(
                "Testing Images",
                evaluation["testing_images"]
            )

        with c4:
            metric_card(
                "Model Accuracy",
                f'{evaluation["accuracy"] * 100:.2f}%'
            )

    else:
        st.warning(
            "Evaluation data not found. Run train_model.py."
        )

    st.markdown(
        '<div class="section-heading">System Modules</div>',
        unsafe_allow_html=True
    )

    modules = [
        ("01", "MRI Image Upload", "Upload brain MRI images."),
        ("02", "Preprocessing", "Grayscale conversion and noise removal."),
        ("03", "Image Enhancement", "Improve image contrast."),
        ("04", "Image Segmentation", "Separate image regions using thresholding."),
        ("05", "Feature Extraction", "Extract image statistics and histogram features."),
        ("06", "SVM Classification", "Classify images into two classes.")
    ]

    for i in range(0, len(modules), 2):

        col1, col2 = st.columns(2)

        for col, module in zip(
            [col1, col2],
            modules[i:i+2]
        ):

            with col:
                st.markdown(f"""
                <div class="info-panel">
                    <div style="color:#1769aa;font-weight:800;">
                        MODULE {module[0]}
                    </div>
                    <h4 style="color:#16385f;margin-bottom:5px;">
                        {module[1]}
                    </h4>
                    <p style="color:#718096;font-size:13px;">
                        {module[2]}
                    </p>
                </div>
                """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">Quick Start</div>',
        unsafe_allow_html=True
    )

    st.info(
        "Select MRI Detection from the sidebar to upload "
        "an image and start the analysis."
    )


# ==========================================
# 10. MRI DETECTION PAGE
# ==========================================

elif page == "MRI Detection":

    st.markdown(
        '<div class="section-heading">MRI Image Analysis</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="info-panel">
        <h4 style="color:#16385f;">Upload Brain MRI Image</h4>
        <p style="color:#718096;font-size:13px;">
            Supported formats: JPG, JPEG and PNG
        </p>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose an MRI image",
        type=["jpg", "jpeg", "png"],
        key="mri_upload"
    )

    if uploaded_file is not None:

        file_bytes = np.frombuffer(
            uploaded_file.getvalue(),
            dtype=np.uint8
        )

        image = cv2.imdecode(
            file_bytes,
            cv2.IMREAD_COLOR
        )

        if image is None:
            st.error("Unable to read the uploaded image.")
            st.stop()

        # Clear old result when a different file is uploaded
        current_file = uploaded_file.name

        if st.session_state.get("last_file") != current_file:
            st.session_state.pop("analysis_result", None)
            st.session_state["last_file"] = current_file

        st.markdown(
            '<div class="section-heading">Original MRI Image</div>',
            unsafe_allow_html=True
        )

        st.image(
            cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
            use_container_width=True
        )

        if st.button("ANALYSE MRI IMAGE"):

            with st.spinner("Processing MRI image..."):

                # Grayscale
                gray = cv2.cvtColor(
                    image, cv2.COLOR_BGR2GRAY
                )

                # Noise removal
                blurred = cv2.GaussianBlur(
                    gray, (5, 5), 0
                )

                # Enhancement
                enhanced = cv2.equalizeHist(
                    blurred
                )

                # Segmentation
                _, segmented = cv2.threshold(
                    enhanced,
                    0,
                    255,
                    cv2.THRESH_BINARY + cv2.THRESH_OTSU
                )

                # Morphological processing
                kernel = np.ones(
                    (3, 3), np.uint8
                )

                segmented = cv2.morphologyEx(
                    segmented,
                    cv2.MORPH_OPEN,
                    kernel
                )

                segmented = cv2.morphologyEx(
                    segmented,
                    cv2.MORPH_CLOSE,
                    kernel
                )

                # Candidate region highlighting
                output = image.copy()

                contours, _ = cv2.findContours(
                    segmented,
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE
                )

                min_area = max(
                    20,
                    int(
                        image.shape[0]
                        * image.shape[1]
                        * 0.001
                    )
                )

                candidates = [
                    contour for contour in contours
                    if cv2.contourArea(contour) >= min_area
                ]

                for contour in candidates:
                    cv2.drawContours(
                        output,
                        [contour],
                        -1,
                        (0, 0, 255),
                        2
                    )

                # SVM classification
                features = extract_features(image)

                prediction = int(
                    model.predict(features)[0]
                )

                # Save results in session
                st.session_state.analysis_result = {
                    "gray": gray,
                    "enhanced": enhanced,
                    "segmented": segmented,
                    "output": output,
                    "candidates": len(candidates),
                    "prediction": prediction
                }

        # Display saved results
        if "analysis_result" in st.session_state:

            result = st.session_state.analysis_result

            st.success("Image analysis completed!")

            st.markdown(
                '<div class="section-heading">Processing Results</div>',
                unsafe_allow_html=True
            )

            col1, col2 = st.columns(2)

            with col1:
                st.image(
                    result["gray"],
                    caption="Grayscale MRI",
                    use_container_width=True
                )

            with col2:
                st.image(
                    result["enhanced"],
                    caption="Enhanced MRI",
                    use_container_width=True
                )

            col3, col4 = st.columns(2)

            with col3:
                st.image(
                    result["segmented"],
                    caption="Segmented MRI",
                    use_container_width=True
                )

            with col4:
                st.image(
                    cv2.cvtColor(
                        result["output"],
                        cv2.COLOR_BGR2RGB
                    ),
                    caption="Candidate Regions Highlighted",
                    use_container_width=True
                )

            st.markdown(
                '<div class="section-heading">Classification Result</div>',
                unsafe_allow_html=True
            )

            c1, c2 = st.columns(2)

            with c1:
                metric_card(
                    "Candidate Regions",
                    result["candidates"]
                )

            with c2:
                prediction_text = (
                    "Tumour Class"
                    if result["prediction"] == 1
                    else "No Tumour Class"
                )

                metric_card(
                    "SVM Prediction",
                    prediction_text
                )

            if result["prediction"] == 1:
                st.error("SVM Prediction: Tumour Class")
            else:
                st.success("SVM Prediction: No Tumour Class")

            # Download report
            report_text = f"""
BRAIN TUMOUR DETECTION REPORT
================================

Image Name: {uploaded_file.name}

SVM Prediction: {prediction_text}

Candidate Regions: {result["candidates"]}

IMAGE PROCESSING STEPS

1. Grayscale Conversion
2. Noise Removal
3. Image Enhancement
4. Image Segmentation
5. Morphological Operations
6. Candidate Region Highlighting
7. SVM Classification

NOTE:
This is an experimental academic project.
It is not a medical diagnostic system.
"""

            st.download_button(
                "DOWNLOAD DETECTION REPORT",
                data=report_text,
                file_name="brain_tumour_report.txt",
                mime="text/plain"
            )

            st.warning(
                "Red outlines show candidate image regions, "
                "not confirmed tumour boundaries. This system "
                "is not a medical diagnostic tool."
            )


# ==========================================
# 11. MODEL PERFORMANCE PAGE
# ==========================================

elif page == "Model Performance":

    st.markdown(
        '<div class="section-heading">Model Performance Analysis</div>',
        unsafe_allow_html=True
    )

    if evaluation:

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            metric_card(
                "Accuracy",
                f'{evaluation["accuracy"] * 100:.2f}%'
            )

        with c2:
            metric_card(
                "Precision",
                f'{evaluation["precision"] * 100:.2f}%'
            )

        with c3:
            metric_card(
                "Recall",
                f'{evaluation["recall"] * 100:.2f}%'
            )

        with c4:
            metric_card(
                "F1 Score",
                f'{evaluation["f1_score"] * 100:.2f}%'
            )

        st.markdown(
            '<div class="section-heading">Confusion Matrix</div>',
            unsafe_allow_html=True
        )

        matrix = evaluation["confusion_matrix"]

        st.markdown(f"""
        <div class="info-panel">
        <table style="width:100%;text-align:center;border-collapse:collapse;">
        <tr style="background:#eaf2fb;color:#16385f;">
            <th style="padding:14px;">Actual / Predicted</th>
            <th style="padding:14px;">No Tumor</th>
            <th style="padding:14px;">Tumor</th>
        </tr>
        <tr style="color:#263c55;">
            <td style="padding:14px;">No Tumor</td>
            <td style="padding:14px;font-weight:bold;">{matrix[0][0]}</td>
            <td style="padding:14px;font-weight:bold;">{matrix[0][1]}</td>
        </tr>
        <tr style="color:#263c55;">
            <td style="padding:14px;">Tumor</td>
            <td style="padding:14px;font-weight:bold;">{matrix[1][0]}</td>
            <td style="padding:14px;font-weight:bold;">{matrix[1][1]}</td>
        </tr>
        </table>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(
            '<div class="section-heading">Classification Report</div>',
            unsafe_allow_html=True
        )

        report = evaluation["classification_report"]

        rows = [
            ["Class", "Precision", "Recall", "F1 Score", "Support"]
        ]

        for label in [
            "No Tumor",
            "Tumor",
            "macro avg",
            "weighted avg"
        ]:

            values = report[label]

            rows.append([
                label,
                f'{values["precision"]:.2f}',
                f'{values["recall"]:.2f}',
                f'{values["f1-score"]:.2f}',
                str(int(values["support"]))
            ])

        table_html = """
        <div class="info-panel">
        <table style="width:100%;border-collapse:collapse;text-align:center;">
        """

        for index, row in enumerate(rows):

            if index == 0:
                table_html += "<tr style='background:#eaf2fb;color:#16385f;'>"
                for item in row:
                    table_html += (
                        f"<th style='padding:12px;'>{item}</th>"
                    )
            else:
                table_html += "<tr style='color:#263c55;'>"
                for item in row:
                    table_html += (
                        f"<td style='padding:12px;border-top:1px solid #e5edf5;'>{item}</td>"
                    )

            table_html += "</tr>"

        table_html += "</table></div>"

        st.markdown(
            table_html,
            unsafe_allow_html=True
        )

        st.caption(
            "Evaluation is based on the current 51-image test split. "
            "It is a preliminary experimental result."
        )

    else:
        st.warning(
            "Evaluation results not found. "
            "Run python train_model.py first."
        )


# ==========================================
# 12. ABOUT PROJECT PAGE
# ==========================================

elif page == "About Project":

    st.markdown(
        '<div class="section-heading">About the Project</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="info-panel">
        <h3 style="color:#16385f;">
            Brain Tumour Detection in MRI Images
        </h3>

        <p style="color:#62758c;">
            This project uses image processing and machine
            learning techniques to classify brain MRI images
            into tumour and no-tumour categories.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">Project Objectives</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    - Process MRI images using OpenCV.
    - Remove noise and improve image quality.
    - Perform image segmentation.
    - Extract image features.
    - Train an SVM classification model.
    - Display experimental classification results.
    """)

    st.markdown(
        '<div class="section-heading">Technologies Used</div>',
        unsafe_allow_html=True
    )

    technologies = [
        ("Python", "Main programming language"),
        ("OpenCV", "Image processing"),
        ("NumPy", "Numerical operations"),
        ("Scikit-learn", "Machine learning"),
        ("SVM", "Image classification"),
        ("Streamlit", "Frontend development")
    ]

    for name, description in technologies:

        st.markdown(f"""
        <div class="info-panel">
            <b style="color:#1769aa;">{name}</b>
            <p style="color:#718096;margin:5px 0 0 0;">
                {description}
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.warning(
        "This project is intended for academic and research "
        "purposes. It is not a medical diagnostic system."
    )


# ==========================================
# 13. FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    Brain Tumour Detection using Image Segmentation
    <br>
    Final Year Engineering Project
</div>
""", unsafe_allow_html=True)
