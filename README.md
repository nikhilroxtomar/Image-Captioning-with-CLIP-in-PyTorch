# Image-Captioning-with-CLIP-in-PyTorch

This repository contains an **image captioning model** built using **CLIP** as the image encoder (frozen) and a **GRU-based decoder** for text generation. The model is trained on the **Flickr8k dataset** to generate descriptive captions for images.  

---

## 🚀 Overview  
- **Encoder**: Pre-trained CLIP image encoder (frozen).  
- **Decoder**: GRU-based RNN for generating captions.  
- **Dataset**: Flickr8k dataset (8,000 images + multiple captions).  
- **Training**: The GRU decoder is trained while keeping CLIP frozen.  
- **Testing**: Generate captions for unseen images using the trained model.  

---

## 📂 Project Structure
<pre>
├── images/ # Test images
├── train.py # Training & validation loop
├── test.py # Caption generation for new images
├── requirements.txt
└── README.md
</pre>

---

## 📂 Dataset
Download the Flickr8k dataset: [Flickr8k dataset](https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_Dataset.zip)

---

## 🔍 Testing
Generate captions for new images:
python test.py --image_path path/to/image.jpg --model_checkpoint path/to/checkpoint.pth

---

## 📌 Future Improvements
- Add beam search decoding for better caption quality.
- Fine-tune CLIP encoder instead of freezing.
- Experiment with transformer-based decoders.


