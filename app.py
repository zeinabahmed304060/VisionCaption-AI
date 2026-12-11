
import streamlit as st
import torch
import hashlib
from PIL import Image
from transformers import (
    BlipProcessor,
    BlipImageProcessor,
    BlipForConditionalGeneration,
    AutoTokenizer
)


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="VisionCaption AI",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. MODEL CONFIGURATION
# ==========================================

MODEL_ID = "zeinab-403/visioncaption-blip-finetuned"
BASE_MODEL_ID = "Salesforce/blip-image-captioning-base"


# ==========================================
# 3. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1200px;
}

.main-header {
    text-align: center;
    padding: 25px 10px 15px 10px;
}

.main-title {
    font-size: 43px;
    font-weight: 800;
    letter-spacing: -1px;
    color: #7667F5;
    margin-bottom: 5px;
}

.subtitle {
    font-size: 16px;
    opacity: 0.7;
    margin-bottom: 10px;
}

.section-title {
    font-size: 22px;
    font-weight: 700;
    margin-bottom: 15px;
}

.info-card {
    background: var(--secondary-background-color);
    border: 1px solid rgba(128,128,128,0.2);
    padding: 18px;
    border-radius: 14px;
    margin-bottom: 12px;
}

.caption-box {
    background: var(--secondary-background-color);
    border: 1px solid rgba(118,103,245,0.35);
    border-left: 5px solid #7667F5;
    padding: 24px;
    border-radius: 13px;
    font-size: 19px;
    line-height: 1.7;
    margin-top: 12px;
}

.feature-card {
    background: var(--secondary-background-color);
    border: 1px solid rgba(128,128,128,0.2);
    border-radius: 13px;
    padding: 18px;
    text-align: center;
    min-height: 115px;
}

.feature-icon {
    font-size: 27px;
    margin-bottom: 8px;
}

.feature-name {
    font-size: 14px;
    font-weight: 650;
}

.stButton > button {
    border-radius: 10px;
    min-height: 46px;
    font-weight: 650;
}

.stDownloadButton > button {
    border-radius: 10px;
    min-height: 43px;
    font-weight: 600;
}

.footer {
    text-align: center;
    opacity: 0.6;
    font-size: 13px;
    padding: 25px 5px 10px 5px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("## 👁️ VisionCaption AI")

    st.caption("Image Captioning Application")

    st.divider()

    st.markdown("### 🤖 Model Information")

    st.write("**Architecture:** BLIP")

    st.write("**Model:** Fine-tuned BLIP Base")

    st.write("**Dataset:** Flickr8k")

    st.write("**Task:** Image Captioning")

    st.divider()

    st.markdown("### ✨ Features")

    st.write("📷 Image Upload")
    st.write("🧠 AI Caption Generation")
    st.write("🔄 Caption Regeneration")
    st.write("⬇️ Download Results")

    st.divider()

    st.caption("Developed as an AI & Deep Learning Project.")


# ==========================================
# 5. HEADER
# ==========================================

st.markdown("""
<div class="main-header">
    <div class="main-title">
        👁️ VisionCaption AI
    </div>
    <div class="subtitle">
        Transform your images into meaningful captions using Deep Learning
    </div>
</div>
""", unsafe_allow_html=True)

st.divider()


# ==========================================
# 6. LOAD FINE-TUNED BLIP MODEL
# ==========================================

@st.cache_resource(show_spinner=False)
def load_blip_model():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    dtype = (
        torch.float16
        if device.type == "cuda"
        else torch.float32
    )

    # Load original BLIP image processor
    image_processor = BlipImageProcessor.from_pretrained(
        BASE_MODEL_ID
    )

    # Load fine-tuned tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID
    )

    # Create processor
    processor = BlipProcessor(
        image_processor=image_processor,
        tokenizer=tokenizer
    )

    # Load fine-tuned model
    model = BlipForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype
    )

    model = model.to(device)
    model.eval()

    return processor, model, device


# ==========================================
# 7. GENERATE IMAGE CAPTION
# ==========================================

def generate_caption(image, random_caption=False):

    processor, model, device = load_blip_model()

    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.inference_mode():

        if random_caption:

            output = model.generate(
                **inputs,
                do_sample=True,
                top_p=0.9,
                temperature=0.8,
                max_new_tokens=40
            )

        else:

            output = model.generate(
                **inputs,
                num_beams=3,
                max_new_tokens=40
            )

    caption = processor.decode(
        output[0],
        skip_special_tokens=True
    )

    return caption


# ==========================================
# 8. IMAGE UPLOAD
# ==========================================

st.markdown(
    '<div class="section-title">📤 Upload Your Image</div>',
    unsafe_allow_html=True
)

st.write(
    "Choose an image and let VisionCaption AI describe its content."
)

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"],
    help="Supported formats: JPG, JPEG and PNG."
)


# ==========================================
# 9. DISPLAY IMAGE AND INFORMATION
# ==========================================

if uploaded_file is not None:

    image_bytes = uploaded_file.getvalue()

    image_key = hashlib.md5(image_bytes).hexdigest()

    image = Image.open(uploaded_file).convert("RGB")

    # Reset caption when uploaded image changes
    if st.session_state.get("image_key") != image_key:

        st.session_state.image_key = image_key
        st.session_state.caption = None

    st.divider()

    col1, col2 = st.columns([1.2, 1], gap="large")

    with col1:

        st.markdown("### 🖼️ Image Preview")

        st.image(
            image,
            use_container_width=True
        )

    with col2:

        st.markdown("### 📋 Image Information")

        st.markdown(
            f"""
            <div class="info-card">
                <b>📁 File Name</b><br>
                {uploaded_file.name}
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            f"""
            <div class="info-card">
                <b>📐 Image Dimensions</b><br>
                {image.width} × {image.height} pixels
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            f"""
            <div class="info-card">
                <b>💾 File Size</b><br>
                {uploaded_file.size / 1024:.2f} KB
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            """
            <div class="info-card">
                <b>🤖 AI Model</b><br>
                Fine-tuned BLIP
            </div>
            """,
            unsafe_allow_html=True
        )

    st.divider()


    # ==========================================
    # 10. GENERATION CONTROLS
    # ==========================================

    st.markdown(
        '<div class="section-title">✨ Generate Image Caption</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Generate a caption or explore an alternative description."
    )

    col1, col2 = st.columns(2)

    with col1:

        generate_button = st.button(
            "✨ Generate Caption",
            type="primary",
            use_container_width=True
        )

    with col2:

        regenerate_button = st.button(
            "🔄 Regenerate Caption",
            use_container_width=True
        )


    # ==========================================
    # 11. GENERATION PROCESS
    # ==========================================

    if generate_button or regenerate_button:

        try:

            with st.spinner("🧠 AI is analyzing your image..."):

                caption = generate_caption(
                    image,
                    random_caption=regenerate_button
                )

                st.session_state.caption = caption

        except Exception as e:

            st.error(
                f"Caption generation failed: {e}"
            )


    # ==========================================
    # 12. DISPLAY GENERATED CAPTION
    # ==========================================

    if st.session_state.get("caption"):

        caption = st.session_state.caption

        st.divider()

        st.markdown(
            '<div class="section-title">📝 Generated Caption</div>',
            unsafe_allow_html=True
        )

        # Display caption safely
        st.markdown(
            '<div class="caption-box">',
            unsafe_allow_html=True
        )

        st.write(caption)

        st.markdown(
            '</div>',
            unsafe_allow_html=True
        )

        st.success("Caption generated successfully!")

        col1, col2 = st.columns(2)

        with col1:

            st.download_button(
                label="⬇️ Download Caption",
                data=caption,
                file_name="visioncaption.txt",
                mime="text/plain",
                use_container_width=True
            )

        with col2:

            if st.button(
                "🗑️ Clear Caption",
                use_container_width=True
            ):

                st.session_state.caption = None
                st.rerun()

        with st.expander("📋 View Caption Text"):

            st.code(
                caption,
                language=None
            )


else:

    # Empty upload state
    st.markdown("""
    <div class="info-card" style="text-align:center; padding:35px;">
        <div style="font-size:45px;">🖼️</div>
        <h3>Ready to Describe Your Image?</h3>
        <p style="opacity:0.7;">
            Upload an image to start generating AI-powered captions.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### ⚡ How It Works")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">📤</div>
            <div class="feature-name">Upload Image</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">🧠</div>
            <div class="feature-name">AI Analysis</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:

        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">📝</div>
            <div class="feature-name">Get Caption</div>
        </div>
        """, unsafe_allow_html=True)


# ==========================================
# 13. FOOTER
# ==========================================

st.divider()

st.markdown("""
<div class="footer">
    <b>VisionCaption AI</b><br>
    Powered by Deep Learning, Computer Vision & BLIP<br>
    Image Captioning | Flickr8k Dataset
</div>
""", unsafe_allow_html=True)
