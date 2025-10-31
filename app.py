import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
import json
import requests
import pickle
import os

# ==================== MODEL DEFINITIONS ====================

class ImageEncoder(nn.Module):
    """Image Encoder using ResNet101"""
    def __init__(self, embed_dim: int = 2048, train_cnn: bool = False):
        super(ImageEncoder, self).__init__()
        from torchvision.models import resnet101, ResNet101_Weights
        
        resnet = resnet101(weights=ResNet101_Weights.IMAGENET1K_V1)
        modules = list(resnet.children())[:-1]
        self.resnet = nn.Sequential(*modules)
        
        self.linear = nn.Linear(resnet.fc.in_features, embed_dim)
        self.bn = nn.BatchNorm1d(embed_dim)
        self.dropout = nn.Dropout(0.5)
        
        if not train_cnn:
            for param in self.resnet.parameters():
                param.requires_grad = False

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        with torch.set_grad_enabled(self.training):
            features = self.resnet(images)
        
        features = features.reshape(features.size(0), -1)
        features = self.linear(features)
        features = self.bn(features)
        features = self.dropout(features)
        
        return features


class TopDownAttention(nn.Module):
    """Simplified Top-Down Attention for global image features"""
    def __init__(self, embed_dim: int, decoder_dim: int, vocab_size: int, 
                 word2idx: dict, encoder_dim: int = 512, dropout: float = 0.5):
        super().__init__()
        
        self.word2idx = word2idx
        self.encoder_dim = encoder_dim
        self.embed_dim = embed_dim
        self.decoder_dim = decoder_dim
        self.vocab_size = vocab_size
        self.dropout = dropout
        
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.dropout_layer = nn.Dropout(dropout)
        
        self.attention_lstm = nn.LSTMCell(encoder_dim + embed_dim, decoder_dim)
        self.language_lstm = nn.LSTMCell(decoder_dim, decoder_dim)
        
        self.fc = nn.Linear(decoder_dim, vocab_size)
        
        self.init_weights()

    def init_weights(self):
        self.embedding.weight.data.uniform_(-0.1, 0.1)
        self.fc.bias.data.fill_(0)
        self.fc.weight.data.uniform_(-0.1, 0.1)

    def sample(self, encoder_out, beam_size=5):
        """Generate a caption using beam search"""
        k = beam_size
        vocab_size = self.vocab_size
        device = encoder_out.device
        
        encoder_out = encoder_out.unsqueeze(1).expand(-1, k, -1).reshape(-1, self.encoder_dim)
        
        h_att = torch.zeros(k, self.decoder_dim).to(device)
        c_att = torch.zeros(k, self.decoder_dim).to(device)
        h_lang = torch.zeros(k, self.decoder_dim).to(device)
        c_lang = torch.zeros(k, self.decoder_dim).to(device)
        
        start_tokens = torch.LongTensor([1] * k).to(device)
        embeddings = self.embedding(start_tokens)
        
        seqs = start_tokens.unsqueeze(1)
        top_k_scores = torch.zeros(k, 1).to(device)
        complete_seqs = []
        complete_seqs_scores = []
        
        active_seqs = list(range(k))
        
        for step in range(50):
            lstm_input = torch.cat([embeddings, encoder_out], dim=1)
            h_att, c_att = self.attention_lstm(lstm_input, (h_att, c_att))
            h_lang, c_lang = self.language_lstm(h_att, (h_lang, c_lang))
            
            scores = self.fc(h_lang)
            scores = F.log_softmax(scores, dim=1)
            scores = top_k_scores.expand_as(scores) + scores
            
            if step == 0:
                scores = scores[0]
                top_k_scores, top_k_words = scores.topk(k, dim=0)
                top_k_scores = top_k_scores.unsqueeze(1)
                prev_word_inds = torch.zeros(k, dtype=torch.long).to(device)
                next_word_inds = top_k_words
            else:
                scores = scores.view(-1)
                top_k_scores, top_k_pos = scores.topk(k, dim=0)
                prev_word_inds = top_k_pos // vocab_size
                next_word_inds = top_k_pos % vocab_size
                top_k_scores = top_k_scores.unsqueeze(1)
            
            new_seqs = torch.zeros(k, seqs.size(1) + 1, dtype=torch.long).to(device)
            new_h_att = torch.zeros_like(h_att)
            new_c_att = torch.zeros_like(c_att)
            new_h_lang = torch.zeros_like(h_lang)
            new_c_lang = torch.zeros_like(c_lang)
            new_active_seqs = []
            
            for i in range(k):
                prev_idx = prev_word_inds[i].item()
                next_word = next_word_inds[i].item()
                
                if prev_idx not in active_seqs:
                    continue
                
                if next_word == self.word2idx['<end>']:
                    complete_seqs.append(seqs[prev_idx].cpu().tolist())
                    complete_seqs_scores.append(top_k_scores[i].item())
                    continue
                
                new_seqs[i, :-1] = seqs[prev_idx]
                new_seqs[i, -1] = next_word
                new_h_att[i] = h_att[prev_idx]
                new_c_att[i] = c_att[prev_idx]
                new_h_lang[i] = h_lang[prev_idx]
                new_c_lang[i] = c_lang[prev_idx]
                new_active_seqs.append(i)
            
            seqs = new_seqs
            h_att = new_h_att
            c_att = new_c_att
            h_lang = new_h_lang
            c_lang = new_c_lang
            active_seqs = new_active_seqs
            
            embeddings = self.embedding(next_word_inds)
            
            if len(active_seqs) == 0:
                break
        
        if complete_seqs:
            best_idx = complete_seqs_scores.index(max(complete_seqs_scores))
            best_sequence = complete_seqs[best_idx]
        else:
            best_idx = top_k_scores.argmax().item()
            best_sequence = seqs[best_idx].cpu().tolist()
        
        return best_sequence


# ==================== HELPER FUNCTIONS ====================

@st.cache_resource
def load_models(weights_path, vocab_path):
    """Load the trained models and vocabulary"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load vocabulary
    with open(vocab_path, 'rb') as f:
        vocab_data = pickle.load(f)
    
    word2idx = vocab_data['word2idx']
    idx2word = vocab_data['idx2word']
    vocab_size = len(word2idx)
    
    # Initialize models
    encoder = ImageEncoder(embed_dim=512).to(device)
    generator = TopDownAttention(
        embed_dim=512,
        decoder_dim=1024,
        vocab_size=vocab_size,
        word2idx=word2idx,
        encoder_dim=512
    ).to(device)
    
    # Load weights
    checkpoint = torch.load(weights_path, map_location=device)
    encoder.load_state_dict(checkpoint['encoder_state_dict'])
    generator.load_state_dict(checkpoint['generator_state_dict'])
    
    encoder.eval()
    generator.eval()
    
    return encoder, generator, word2idx, idx2word, device


def download_file_from_google_drive(file_id: str, destination: str):
    """Download large files from Google Drive handling the confirmation token.

    Args:
        file_id: Google Drive file id (the long id in the share URL)
        destination: local file path to write to
    """
    URL = "https://docs.google.com/uc?export=download"

    session = requests.Session()

    response = session.get(URL, params={"id": file_id}, stream=True)

    token = None
    for key, value in response.cookies.items():
        if key.startswith("download_warning"):
            token = value
            break

    if token:
        params = {"id": file_id, "confirm": token}
        response = session.get(URL, params=params, stream=True)

    CHUNK_SIZE = 32768

    with open(destination, "wb") as f:
        for chunk in response.iter_content(CHUNK_SIZE):
            if chunk:  # filter out keep-alive chunks
                f.write(chunk)


def ensure_weights_available(weights_path: str, gdrive_file_id: str):
    """Ensure the weights file exists locally; if not, download from Google Drive.

    Returns the local path to the weights file.
    """
    if os.path.exists(weights_path):
        return weights_path

    # Create parent directory if needed
    os.makedirs(os.path.dirname(os.path.abspath(weights_path)) or ".", exist_ok=True)

    print(f"Weights not found at {weights_path}. Downloading from Google Drive (id={gdrive_file_id})...")
    download_file_from_google_drive(gdrive_file_id, weights_path)
    print("Download complete.")
    return weights_path


def preprocess_image(image):
    """Preprocess the uploaded image"""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    image = image.convert('RGB')
    return transform(image).unsqueeze(0)


def generate_caption(image, encoder, generator, word2idx, idx2word, device, beam_size=5):
    """Generate caption for the given image"""
    image_tensor = preprocess_image(image).to(device)
    
    with torch.no_grad():
        encoder_out = encoder(image_tensor)
        seq = generator.sample(encoder_out, beam_size=beam_size)
    
    caption_tokens = []
    for idx_val in seq:
        idx = idx_val.item() if isinstance(idx_val, torch.Tensor) else idx_val
        if idx not in [word2idx['<pad>'], word2idx['<start>'], word2idx['<end>']]:
            caption_tokens.append(idx2word[idx])
    
    return ' '.join(caption_tokens)


# ==================== STREAMLIT APP ====================

def main():
    st.set_page_config(
        page_title="AI Image Captioning",
        page_icon="🖼️",
        layout="wide"
    )
    
    # Custom CSS
    st.markdown("""
        <style>
        .main-header {
            font-size: 3rem;
            font-weight: bold;
            text-align: center;
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.5rem;
        }
        .sub-header {
            text-align: center;
            color: #666;
            margin-bottom: 2rem;
        }
        .caption-box {
            padding: 1.5rem;
            border-radius: 10px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            font-size: 1.2rem;
            text-align: center;
            margin-top: 1rem;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }
        .stButton>button {
            width: 100%;
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 0.75rem;
            font-size: 1.1rem;
            border-radius: 5px;
            cursor: pointer;
        }
        </style>
    """, unsafe_allow_html=True)
    
    # Header
    st.markdown('<p class="main-header">🖼️ AI Image Captioning</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Upload an image and let AI describe it for you</p>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        weights_path = st.text_input(
            "Model Weights Path",
            value="final_model_weights.pth",
            help="Path to the trained model weights file"
        )
        
        vocab_path = st.text_input(
            "Vocabulary Path",
            value="vocab.pkl",
            help="Path to the vocabulary pickle file"
        )
        
        beam_size = st.slider(
            "Beam Size",
            min_value=1,
            max_value=10,
            value=5,
            help="Higher values may produce better captions but take longer"
        )
        
        st.markdown("---")
        st.markdown("### About")
        st.markdown("""
        This app uses a neural image captioning model trained with adversarial learning.
        
        **Model Architecture:**
        - ResNet101 Image Encoder
        - Top-Down Attention Generator
        - GAN-based Training
        """)
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📤 Upload Image")
        uploaded_file = st.file_uploader(
            "Choose an image...",
            type=['png', 'jpg', 'jpeg'],
            help="Upload an image to generate a caption"
        )
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_container_width=True)
    
    with col2:
        st.subheader("💬 Generated Caption")
        
        if uploaded_file is not None:
            if st.button("🚀 Generate Caption"):
                try:
                    with st.spinner("Loading models..."):
                        encoder, generator, word2idx, idx2word, device = load_models(
                            weights_path, vocab_path
                        )
                    
                    with st.spinner("Generating caption..."):
                        caption = generate_caption(
                            image, encoder, generator, 
                            word2idx, idx2word, device, beam_size
                        )
                    
                    st.markdown(
                        f'<div class="caption-box">"{caption}"</div>',
                        unsafe_allow_html=True
                    )
                    
                    st.success("Caption generated successfully!")
                    
                except FileNotFoundError as e:
                    st.error(f"Error: Could not find file - {str(e)}")
                    st.info("Please make sure the model weights and vocabulary files are in the correct location.")
                except Exception as e:
                    st.error(f"Error generating caption: {str(e)}")
                    st.info("Please check your model files and try again.")
        else:
            st.info("👈 Upload an image to get started!")
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<p style='text-align: center; color: #666;'>Built with ❤️ using Streamlit | "
        "Powered by PyTorch & GAN-based Image Captioning</p>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()