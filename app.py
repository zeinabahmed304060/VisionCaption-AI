
import streamlit as st
import torch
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
    layout="wide"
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

.main-title {
    font-size: 42px;
    font-weight: 800;
    text-align: center;
    color: #6C63FF;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    font-size: 17px;
    color: var(--text-color);
    opacity: 0.75;
    margin-bottom: 35px;
}

.section-title {
    font-size: 23px;
    font-weight: 700;
    margin-bottom: 15px;
}

.caption-box {
    background: var(--secondary-background-color);
    border: 1px solid rgba(128, 128, 128, 0.25);
    border-left: 5px solid #6C63FF;
    padding: 22px;
    border-radius: 12px;
    font-size: 18px;
    line-height: 1.7;
    margin-top: 15px;
}

.stButton > button {
    border-radius: 10px;
    font-weight: 600;
    min-height: 45px;
}

.footer {
    text-align: center;
    color: var(--text-color);
    opacity: 0.6;
    font-size: 13px;
    margin-top: 60px;
    padding: 15px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. HEADER
# ==========================================

st.markdown(
    '<div class="main-title">👁️ VisionCaption AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Transform your images into meaningful captions using AI'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# 5. LOAD FINE-TUNED BLIP MODEL
# ==========================================

@st.cache_resource
def load_blip_model():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    dtype = (
        torch.float16
        if device.type == "cuda"
        else torch.float32
    )

    # Load image processor from original BLIP
    image_processor = BlipImageProcessor.from_pretrained(
        BASE_MODEL_ID
    )

    # Load tokenizer from fine-tuned repository
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID
    )

    # Create BLIP processor manually
    processor = BlipProcessor(
        image_processor=image_processor,
        tokenizer=tokenizer
    )

    # Load fine-tuned BLIP model
    model = BlipForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype
    )

    model = model.to(device)
    model.eval()

    return processor, model, device


# ==========================================
# 6. GENERATE IMAGE CAPTION
# ==========================================

def generate_caption(image, random_caption=False):

    processor, model, device = load_blip_model()

    # Prepare image for the model
    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    # Move inputs to selected device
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

    # Decode generated caption
    caption = processor.decode(
        output[0],
        skip_special_tokens=True
    )

    return caption


# ==========================================
# 7. IMAGE UPLOAD
# ==========================================

st.markdown(
    '<div class="section-title">📤 Upload Your Image</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"],
    help="Upload a JPG, JPEG, or PNG image."
)


# ==========================================
# 8. DISPLAY IMAGE AND INFORMATION
# ==========================================

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    # Identify uploaded image
    image_id = (
        uploaded_file.name,
        uploaded_file.size
    )

    # Reset previous caption when image changes
    if st.session_state.get("image_id") != image_id:

        st.session_state.image_id = image_id
        st.session_state.caption = None

    col1, col2 = st.columns([1.2, 1])

    with col1:

        st.markdown("### 🖼️ Image Preview")

        st.image(
            image,
            use_container_width=True
        )

    with col2:

        st.markdown("### 📋 Image Information")

        st.write(f"**File name:** {uploaded_file.name}")

        st.write(f"**Image width:** {image.width} px")

        st.write(f"**Image height:** {image.height} px")

        st.write(f"**Image format:** {uploaded_file.type}")

        st.write("**Model:** Fine-tuned BLIP")

        st.write("**Dataset:** Flickr8k")

    st.divider()


    # ==========================================
    # 9. GENERATE CAPTION BUTTON
    # ==========================================

    st.markdown(
        '<div class="section-title">✨ Generate Caption</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        generate_button = st.button(
            "✨ Generate Caption",
            use_container_width=True,
            type="primary"
        )

    with col2:

        regenerate_button = st.button(
            "🔄 Regenerate Caption",
            use_container_width=True
        )


    # ==========================================
    # 10. GENERATION PROCESS
    # ==========================================

    if generate_button or regenerate_button:

        try:

            with st.spinner(
                "AI is analyzing your image..."
            ):

                caption = generate_caption(
                    image,
                    random_caption=regenerate_button
                )

                st.session_state.caption = caption

        except Exception as e:

            st.error(
                f"An error occurred while generating the caption: {e}"
            )


    # ==========================================
    # 11. DISPLAY GENERATED CAPTION
    # ==========================================

    if st.session_state.get("caption"):

        st.markdown(
            '<div class="section-title">📝 Generated Caption</div>',
            unsafe_allow_html=True
        )

        caption = st.session_state.caption

        st.markdown(
            f'<div class="caption-box">{caption}</div>',
            unsafe_allow_html=True
        )

        # Download generated caption
        st.download_button(
            label="⬇️ Download Caption",
            data=caption,
            file_name="visioncaption.txt",
            mime="text/plain",
            use_container_width=True
        )

        # Display copyable caption
        st.markdown("#### Copy Your Caption")

        st.code(
            caption,
            language=None
        )


else:

    st.info(
        "👆 Please upload an image to start generating captions."
    )


# ==========================================
# 12. FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    <p>VisionCaption AI | Fine-tuned BLIP Model</p>
    <p>Powered by Deep Learning & Computer Vision</p>
</div>
""", unsafe_allow_html=True)
