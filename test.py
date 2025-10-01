"""
Simple demo script to generate caption for a single image using trained CLIP + GRU model.
Usage:
    python clip_image_caption_demo.py --image_path /path/to/image.jpg --model_checkpoint ./checkpoints/epoch_3_clip_caption.pt --data_root /path/to/flickr8k
"""

import os
import argparse
import torch
from PIL import Image
import clip
from train import Vocab, EncoderCLIP, DecoderGRU, CaptioningModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_path', type=str, required=True)
    parser.add_argument('--model_checkpoint', type=str, default='./checkpoints/best_clip_caption.pt')
    parser.add_argument('--data_root', type=str, default='../flickr8k')
    parser.add_argument('--images_dir', type=str, default='Images')
    parser.add_argument('--captions_file', type=str, default='Flickr8k.token.txt')
    parser.add_argument('--max_len', type=int, default=30)
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Load vocab (from captions file)
    captions_file = os.path.join(args.data_root, args.captions_file)
    vocab = Vocab(min_freq=2, max_size=8000)
    with open(captions_file, 'r', encoding='utf-8') as f:
        sentences = [line.strip().split('\t')[1] for line in f if line.strip()]
    vocab.build_vocab(sentences)

    # Encoder & Decoder
    encoder = EncoderCLIP(device=device)
    decoder = DecoderGRU(len(vocab), embed_size=300, hidden_size=512)

    # Model
    model = CaptioningModel(encoder, decoder).to(device)

    # Load checkpoint
    checkpoint = torch.load(args.model_checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()

    # Load image
    if not os.path.exists(args.image_path):
        raise FileNotFoundError(f"Image not found: {args.image_path}")
    image = Image.open(args.image_path).convert('RGB')
    image = encoder.preprocess(image).unsqueeze(0).to(device)

    # Generate caption
    with torch.no_grad():
        gen_ids = model.generate(image, max_len=args.max_len, 
                                 sos_idx=vocab.word2idx[vocab.SOS],
                                 eos_idx=vocab.word2idx[vocab.EOS],
                                 device=device)
    caption = vocab.decode(gen_ids[0])
    print('Generated Caption:')
    print(caption)


if __name__ == '__main__':
    main()