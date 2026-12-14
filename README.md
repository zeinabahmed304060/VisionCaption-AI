# 🖼️ VisionCaption AI

### Image Captioning Using Deep Learning: Spatial Attention LSTM and Fine-Tuned BLIP

VisionCaption AI is a deep learning project that automatically generates natural-language descriptions for images. Given an image, the system analyzes its visual content and produces a meaningful caption describing the objects, actions, and scene.

The project explores two deep learning approaches for image captioning:

- **Spatial Attention LSTM:** A custom image captioning architecture combining InceptionV3, Bahdanau Spatial Attention, and an LSTM decoder.
- **Fine-Tuned BLIP:** A pretrained vision-language model fine-tuned on the Flickr8k dataset.

The fine-tuned BLIP model is deployed through an interactive Streamlit web application.

---

## 🎯 Project Objectives

- Build an image captioning system using deep learning.
- Understand the relationship between computer vision and natural language processing.
- Implement a custom CNN + Attention + LSTM architecture.
- Fine-tune a pretrained vision-language model.
- Compare the performance of both approaches.
- Deploy the best-performing model in a user-friendly web application.

## 🗂️ Dataset

The project uses the **Flickr8k dataset**, which contains images paired with human-written captions.

| Dataset Information |  Value |
| ------------------- | -----: |
| Total Images        |  8,091 |
| Total Captions      | 40,455 |
| Captions per Image  |      5 |
| Training Images     |  6,472 |
| Validation Images   |    809 |
| Testing Images      |    810 |
| Vocabulary Size     |  4,721 |

### Data Preprocessing

The preprocessing pipeline includes:

1. Converting captions to lowercase.
2. Removing punctuation and unnecessary characters.
3. Normalizing whitespace.
4. Tokenizing captions into words.
5. Building a vocabulary with a minimum frequency of 2.
6. Adding special tokens: `<pad>`, `<unk>`, `<start>`, and `<end>`.
7. Padding sequences to a maximum length of 38 tokens.

The dataset was split into training, validation, and testing sets using an 80/10/10 image-level split.

## 🧠 Models & Architecture

### 1. Spatial Attention LSTM

A custom image captioning model consisting of:

- **InceptionV3:** Extracts visual features from input images.
- **Spatial Feature Extraction:** Represents each image using 64 spatial regions, each with 2,048 features.
- **Bahdanau Attention:** Learns to focus on relevant image regions while generating each word.
- **LSTM Decoder:** Generates captions sequentially using visual context and previously generated words.

**Architecture Configuration**

| Component           | Configuration          |
| ------------------- | ---------------------- |
| CNN Encoder         | Pretrained InceptionV3 |
| Spatial Regions     | 64                     |
| Feature Dimension   | 2,048                  |
| Word Embedding      | 300                    |
| LSTM Hidden Size    | 512                    |
| Attention Dimension | 256                    |
| Dropout             | 0.3                    |

### 2. Fine-Tuned BLIP

The second approach uses **BLIP (Bootstrapping Language-Image Pre-training)**, a pretrained vision-language model.

- Base model: `Salesforce/blip-image-captioning-base`
- Fine-tuned on Flickr8k.
- Training performed using PyTorch.
- Mixed precision (FP16) used on an NVIDIA Tesla T4 GPU.
- The vision encoder was frozen during fine-tuning.
- Best validation loss: **1.8772**.
- Training completed for 3 epochs.

## ⚙️ Project Workflow

```text
          Input Image
               |
               v
       Image Preprocessing
               |
               v
       Image Feature Extraction
               |
        +------+------+
        |             |
        v             v
  Spatial Attention   Fine-Tuned
       LSTM              BLIP
        |                 |
        v                 v
   Generated Caption  Generated Caption
        |                 |
        +--------+--------+
                 |
                 v
         Model Evaluation
                 |
                 v
        Streamlit Deployment
```

## 📊 Model Evaluation

Both approaches were evaluated on the test set containing 810 images, with five reference captions per image.

### BLEU Score Comparison

| Metric | Spatial Attention LSTM | Fine-Tuned BLIP |
| ------ | ---------------------: | --------------: |
| BLEU-1 |                 0.6099 |      **0.7196** |
| BLEU-2 |                 0.4306 |      **0.5667** |
| BLEU-3 |                 0.2983 |      **0.4340** |
| BLEU-4 |                 0.2086 |      **0.3279** |

### Additional BLIP Evaluation Metrics

| Metric  |  Score |
| ------- | -----: |
| METEOR  | 0.2830 |
| ROUGE-L | 0.5732 |
| CIDEr   | 0.9995 |

**Result:** Fine-Tuned BLIP achieved higher BLEU scores across all four n-gram levels compared with the custom Spatial Attention LSTM model.

## 🚀 Deployment

The fine-tuned BLIP model is deployed using **Streamlit**, providing an interactive interface where users can:

1. Upload an image.
2. Let the model analyze its visual content.
3. Generate an AI-powered description.
4. View the generated caption.

### Live Resources

- **Hugging Face Model:** [zeinab-403/visioncaption-blip-finetuned](https://huggingface.co/zeinab-403/visioncaption-blip-finetuned)
- **GitHub Repository:** [VisionCaption-AI](https://github.com/zeinabahmed304060/VisionCaption-AI)
-  **Drive Link :** [VisionCaption-AI](https://drive.google.com/drive/folders/1WqtLidk2lcOgeUr2Ry30LRG6JMZveWac?usp=drive_link)
  -  **Presentation Canva Link :** [VisionCaption-AI](https://canva.link/zuuq7hz4yxdhxdv)
  -  **Streamlit App Link  :** [VisionCaption-AI](https://visioncaption-ai.streamlit.app/)




## 🛠️ Technologies Used

- Python
- PyTorch
- TensorFlow / Deep Learning concepts
- Transformers (Hugging Face)
- InceptionV3
- LSTM
- Bahdanau Attention
- BLIP
- NumPy
- Pandas
- Matplotlib
- NLTK
- Streamlit
- Google Colab
- Hugging Face Hub
- Git & GitHub

## 💻 Run Locally

### 1. Clone the Repository

```bash
git clone https://github.com/zeinabahmed304060/VisionCaption-AI.git
cd VisionCaption-AI
```

### 2. Create a Virtual Environment (Optional)

```bash
python -m venv venv
```

Activate it:

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal to use the application.

## 🔮 Future Improvements

- Experiment with larger and more diverse image-captioning datasets.
- Improve caption diversity and descriptive accuracy.
- Explore more advanced attention mechanisms.
- Compare additional vision-language models.
- Improve inference speed and deployment efficiency.
- Add multilingual caption generation.

## 👩‍💻 Author

**Zeinab Ahmed Hamed**

Computer Engineering Student | AI & Data Science

GitHub: [@zeinabahmed304060](https://github.com/zeinabahmed304060)

---

⭐ If you find this project interesting, feel free to explore the repository and the deployed model.
