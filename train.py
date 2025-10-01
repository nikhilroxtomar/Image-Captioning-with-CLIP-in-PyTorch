"""
Lightweight Image Captioning with CLIP (ViT-B/32) + GRU Decoder
Full-blown, modular .py script suitable for training on a low-end GPU (GTX 1050 Ti).

Modules / Classes:
- Vocab: build and manage word<->index mappings
- Flickr8kDataset: PyTorch Dataset for Flickr8k captions + images
- EncoderCLIP: wrapper around CLIP image encoder (frozen)
- DecoderGRU: embedding + GRU + linear for word-by-word decoding
- CaptioningModel: ties Encoder + Decoder for convenience
- Trainer: training loop, validation, checkpointing

Notes & requirements:
- You must download Flickr8k images and captions file (captions.txt)
  and place them in a directory structure like:
    /path/to/flickr8k/images/  (all images)
    /path/to/Flickr8k.token.txt  (captions file)

- Install dependencies (recommended inside a venv):
    pip install torch torchvision tqdm clip --extra-index-url https://download.pytorch.org/whl/cu102
  Note: the `clip` package is OpenAI's clip. If unavailable, you can use
  `transformers`' CLIPModel + CLIPProcessor with minor code edits.

- Designed to freeze CLIP encoder and train only decoder (low VRAM).
- Default hyperparams chosen for GTX 1050 Ti-friendly training.

Run example (demo with subset):
    python flickr8k_clip_captioning.py --data_root /path/to/flickr8k --epochs 5 --demo

"""

import os
import csv
import random
from collections import Counter

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from torch.cuda.amp import autocast, GradScaler
from PIL import Image
import clip
from tqdm import tqdm
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------- Vocab ----------------------
"""
This class handles the entire text preprocessing pipeline for us:
1. Build the word dictionary
2. Convert sentences into numerical format for training
3. Convert predictions back into human-readable sentences."
"""

class Vocab:
    def __init__(self, min_freq=1, max_size=None):
        self.min_freq = min_freq
        self.max_size = max_size
        self.word2idx = {}
        self.idx2word = {}

        # special tokens
        self.PAD = '<PAD>'
        self.SOS = '<SOS>'
        self.EOS = '<EOS>'
        self.UNK = '<UNK>'

    def build_vocab(self, sentences):
        counter = Counter()
        for s in sentences:
            tokens = self.tokenize(s)
            counter.update(tokens)

        # filter by min_freq
        items = [(w, c) for w, c in counter.items() if c >= self.min_freq]
        items.sort(key=lambda x: (-x[1], x[0]))
        if self.max_size:
            items = items[:self.max_size]

        # reserve indices for specials
        idx = 0
        for sp in [self.PAD, self.SOS, self.EOS, self.UNK]:
            self.word2idx[sp] = idx
            self.idx2word[idx] = sp
            idx += 1

        for w, _ in items:
            if w in self.word2idx:
                continue
            self.word2idx[w] = idx
            self.idx2word[idx] = w
            idx += 1

    def tokenize(self, s):
        # simple tokenizer: lowercase + split on spaces, strip punctuation
        s = s.lower().strip()

        # replace common punctuation with space
        for ch in [".", ",", "!", "?", ";", ":", '"', "'", "(", ")"]:
            s = s.replace(ch, ' ')
            
        tokens = [t for t in s.split() if t]
        return tokens

    def encode(self, s):
        tokens = [self.SOS] + self.tokenize(s) + [self.EOS]
        ids = [self.word2idx.get(t, self.word2idx[self.UNK]) for t in tokens]
        return ids

    def decode(self, ids):
        words = []
        for i in ids:
            w = self.idx2word.get(i, self.UNK)
            if w == self.EOS:
                break
            if w in (self.SOS, self.PAD):
                continue # Skip special tokens
            words.append(w)
        return ' '.join(words)

    def __len__(self):
        return len(self.word2idx)


# ---------------------- Dataset ----------------------
"""
this dataset class handles everything:
✅ Loads the raw images
✅ Reads the captions
✅ Converts them into numbers
✅ Pads them into uniform batches

This way, when we plug it into a PyTorch DataLoader, we get mini-batches of ready-to-train image–caption pairs.
"""
class Flickr8kDataset(Dataset):
    """
    Expects a captions file where each line is: <image_name>#<caption_idx>\t<caption_text>
    e.g. "1000268201_693b08cb0e.jpg#0\tA child in a pink dress is climbing up a set of stairs in an entry way ."
    """
    def __init__(self, images_root, captions_file, vocab, clip_preprocess, transform=None, max_caption_len=30, subset=None):
        self.images_root = images_root
        self.captions_file = captions_file
        self.vocab = vocab
        self.clip_preprocess = clip_preprocess
        self.transform = transform
        self.max_caption_len = max_caption_len

        self.items = []  # list of (image_path, caption_text)
        self._load_captions()
        if subset is not None and subset < len(self.items):
            random.seed(42)
            self.items = random.sample(self.items, subset)

    
    def _load_captions(self):
        with open(self.captions_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    imgcap, caption = line.split('\t')
                except ValueError:
                    continue
                img_name = imgcap.split('#')[0]
                img_path = os.path.join(self.images_root, img_name)
                if not os.path.exists(img_path):
                    continue
                self.items.append((img_path, caption))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img_path, caption = self.items[idx]
        image = Image.open(img_path).convert('RGB')
        image = self.clip_preprocess(image)

        # caption -> ids
        ids = self.vocab.encode(caption)
        if len(ids) > self.max_caption_len:
            ids = ids[:self.max_caption_len-1] + [self.vocab.word2idx[self.vocab.EOS]]
        return image, torch.tensor(ids, dtype=torch.long)

    @staticmethod
    def collate_fn(batch):
        images, captions = zip(*batch)
        images = torch.stack(images, dim=0)
        lengths = [len(c) for c in captions]
        max_len = max(lengths)
        padded = torch.full((len(captions), max_len), fill_value=0, dtype=torch.long)
        for i, c in enumerate(captions):
            padded[i, :len(c)] = c
        return images, padded, torch.tensor(lengths, dtype=torch.long)


# ---------------------- Encoder (CLIP) ----------------------
"""
This class uses CLIP to turn an image into a vector representation that our decoder can understand.
"""
class EncoderCLIP(nn.Module):
    def __init__(self, device='cpu'):
        super().__init__()
        self.device = device
        self.model, self.preprocess = clip.load('ViT-B/32', device=device)
        # freeze parameters
        for p in self.model.parameters():
            p.requires_grad = False
        # CLIP's image encoder outputs a vector; we'll use its output dimension
        # depending on the model, e.g., 512
        # We'll wrap encode_image to return normalized vector

    def forward(self, images):
        # images: preprocessed images tensor (B, 3, H, W)
        with torch.no_grad():
            img_features = self.model.encode_image(images)

            # We normalize these vectors (divide by their norm) so they all lie on the same scale — this helps the decoder learn more smoothly.
            img_features = img_features / img_features.norm(dim=-1, keepdim=True)
            img_features = img_features.to(torch.float32)

        return img_features


# ---------------------- Decoder (GRU) ----------------------
"""
This class takes the image features from CLIP and generates a caption, word by word.
"""

"""
1. We start with an embedding layer that turns each word ID into a dense vector. This helps the model capture meaning beyond just raw numbers.
2. Next, we have img2hidden, a linear layer that projects the CLIP feature vector (size 512) into the hidden size of our GRU (default 512). This way, the decoder’s hidden state is initialized directly from the image.
3. The main engine is a GRU (Gated Recurrent Unit), which processes one word at a time and keeps track of context.
4. Finally, a fully connected layer (fc) maps the GRU’s hidden states into vocabulary scores, so we can pick the next word.
"""
class DecoderGRU(nn.Module):
    def __init__(self, vocab_size, embed_size=300, hidden_size=512, num_layers=1, dropout=0.3):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_size = embed_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, embed_size)
        # project image feature (CLIP 512) into hidden size
        self.img2hidden = nn.Linear(512, hidden_size)
        # GRU takes (embed_size) as input, hidden state initialized from image
        self.gru = nn.GRU(embed_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, vocab_size)

    
    def forward(self, captions, img_features, lengths=None, teacher_forcing=True):
        # captions: (B, T) token ids including SOS at pos 0
        # img_features: (B, 512)
        B, T = captions.size()
        device = captions.device
        embeddings = self.embedding(captions)  # (B, T, E)
        # initial hidden from image
        h0 = torch.tanh(self.img2hidden(img_features))  # (B, H)
        # GRU expects (num_layers, B, H)
        h0 = h0.unsqueeze(0).repeat(self.num_layers, 1, 1)

        outputs = torch.zeros(B, T, self.vocab_size, device=device)

        if teacher_forcing:
            # pack and run GRU once on full sequence (shifted inputs)
            # we will feed the embeddings except the last token, because we predict next
            gru_in = embeddings[:, :-1, :]
            out, _ = self.gru(gru_in, h0)
            logits = self.fc(out)  # (B, T-1, V)
            outputs[:, 1:, :] = logits
            return outputs
        else:
            # step-by-step generation (used for eval)
            input_t = embeddings[:, 0:1, :]  # SOS embedding
            hidden = h0
            for t in range(1, T):
                out, hidden = self.gru(input_t, hidden)
                logit = self.fc(out.squeeze(1))  # (B, V)
                outputs[:, t, :] = logit
                # next input is embedding of argmax
                next_token = logit.argmax(dim=-1)
                input_t = self.embedding(next_token).unsqueeze(1)
            return outputs

    
    def generate(self, img_features, max_len=30, sos_idx=1, eos_idx=2, device='cpu'):
        # greedy decoding for a single image or batch
        if img_features.dim() == 1:
            img_features = img_features.unsqueeze(0)
        B = img_features.size(0)
        generated = torch.full((B, max_len), fill_value=0, dtype=torch.long, device=device)
        hidden = torch.tanh(self.img2hidden(img_features)).unsqueeze(0)
        input_t = self.embedding(torch.tensor([sos_idx]*B, device=device)).unsqueeze(1)
        for t in range(1, max_len):
            out, hidden = self.gru(input_t, hidden)
            logit = self.fc(out.squeeze(1))
            next_token = logit.argmax(dim=-1)
            generated[:, t] = next_token
            input_t = self.embedding(next_token).unsqueeze(1)
        # convert to list of lists
        return generated.tolist()


# ---------------------- CaptioningModel ----------------------
class CaptioningModel(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, images, captions, teacher_forcing=True):
        img_feats = self.encoder(images)
        outputs = self.decoder(captions, img_feats, teacher_forcing=teacher_forcing)
        return outputs

    def generate(self, images, max_len=30, sos_idx=1, eos_idx=2, device='cpu'):
        img_feats = self.encoder(images)
        gen = self.decoder.generate(img_feats, max_len=max_len, sos_idx=sos_idx, eos_idx=eos_idx, device=device)
        return gen


# ---------------------- Trainer ----------------------
"""
Trainer, handles everything related to training, validation, and saving our model. It’s basically the control room of our project.
"""
class Trainer:
    def __init__(self, model, vocab, device='cpu', save_dir='./checkpoints'):
        self.model = model
        self.vocab = vocab
        self.device = device
        self.criterion = nn.CrossEntropyLoss(ignore_index=self.vocab.word2idx[self.vocab.PAD])
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)

    def train_epoch(self, dataloader, optimizer, epoch, clip_grad=5.0):
        self.model.train()
        total_loss = 0.0
        pbar = tqdm(dataloader, desc=f"Train Epoch {epoch}")
        
        scaler = GradScaler()
        
        for images, captions, lengths in pbar:
            images = images.to(self.device)
            captions = captions.to(self.device)
            optimizer.zero_grad()
            
            with autocast():
                outputs = self.model(images, captions, teacher_forcing=True)  # (B, T, V)
                targets = captions
                B, T, V = outputs.size()
                outputs_flat = outputs[:, 1:, :].contiguous().view(-1, V)
                targets_flat = targets[:, 1:].contiguous().view(-1)
                loss = self.criterion(outputs_flat, targets_flat)
                
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip_grad)
                scaler.step(optimizer)
                scaler.update()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
        return total_loss / len(dataloader)

    @torch.no_grad()
    def validate(self, dataloader):
        self.model.eval()
        total_loss = 0.0
        for images, captions, lengths in tqdm(dataloader, desc='Valid'):
            images = images.to(self.device)
            captions = captions.to(self.device)
            outputs = self.model(images, captions, teacher_forcing=True)
            B, T, V = outputs.size()
            outputs_flat = outputs[:, 1:, :].contiguous().view(-1, V)
            targets_flat = captions[:, 1:].contiguous().view(-1)
            loss = self.criterion(outputs_flat, targets_flat)
            total_loss += loss.item()
        return total_loss / len(dataloader)

    def save_checkpoint(self, epoch, optimizer, name='checkpoint.pt'):
        path = os.path.join(self.save_dir, f'{name}')
        state = {
            'epoch': epoch,
            'model_state': self.model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'vocab': self.vocab.word2idx,
        }
        torch.save(state, path)
        print(f"Saved checkpoint: {path}")

    def load_checkpoint(self, path):
        state = torch.load(path, map_location=self.device)
        self.model.load_state_dict(state['model_state'])
        print(f"Loaded checkpoint from {path}")


# Utilities
def build_vocab_from_captions(captions_file, min_freq=2, max_size=10000):
    sents = []
    with open(captions_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                _, caption = line.split('\t')
            except ValueError:
                continue
            sents.append(caption)
    vocab = Vocab(min_freq=min_freq, max_size=max_size)
    vocab.build_vocab(sents)
    print(f"Vocab size: {len(vocab)}")
    return vocab


def make_dataloaders(images_root, captions_file, vocab, encoder, batch_size=8, subset=None):
    preprocess = encoder.preprocess
    dataset = Flickr8kDataset(images_root, captions_file, vocab, clip_preprocess=preprocess, subset=subset)
    # split into train/val small split
    n = len(dataset)
    idxs = list(range(n))
    random.shuffle(idxs)
    split = int(0.9 * n)
    train_idxs, val_idxs = idxs[:split], idxs[split:]
    train_ds = Subset(dataset, train_idxs)
    val_ds = Subset(dataset, val_idxs)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=Flickr8kDataset.collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=Flickr8kDataset.collate_fn)
    return train_loader, val_loader


def main():
    # Config
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('Device:', device)

    # Paths
    data_root = '../flickr8k'
    images_dir = 'Images'
    captions_file = 'Flickr8k.token.txt'

    images_root = os.path.join(data_root, images_dir)
    captions_file_path = os.path.join(data_root, captions_file)

    if not os.path.exists(images_root):
        raise FileNotFoundError(f"Images directory not found: {images_root}")
    if not os.path.exists(captions_file_path):
        raise FileNotFoundError(f"Captions file not found: {captions_file_path}")

    # Hyperparameters
    epochs = 100
    batch_size = 32
    embed_size = 300
    hidden_size = 512
    lr = 1e-3
    vocab_size = 8000
    subset = None     # None for full dataset
    save_dir = './checkpoints'

    # Build Vocab
    vocab = build_vocab_from_captions(captions_file_path, min_freq=2, max_size=vocab_size)

    # Model
    encoder = EncoderCLIP(device=device)
    decoder = DecoderGRU(len(vocab), embed_size=embed_size, hidden_size=hidden_size)
    model = CaptioningModel(encoder, decoder).to(device)

    # Dataloaders
    train_loader, val_loader = make_dataloaders(images_root, captions_file_path, vocab, encoder, batch_size=batch_size, subset=subset)

    # Trainer & Optimizer
    trainer = Trainer(model, vocab, device=device, save_dir=save_dir)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)

    # Logfile
    log_file = os.path.join(save_dir, 'loss_log.csv')
    os.makedirs(save_dir, exist_ok=True)

    # write header if file doesn't exist
    if not os.path.exists(log_file):
        with open(log_file, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['epoch', 'train_loss', 'val_loss'])

    # Earlt stopping params
    best_val_loss = float('inf')
    patience = 5
    counter = 0

    # Training Loop
    for epoch in range(1, epochs + 1):
        train_loss = trainer.train_epoch(train_loader, optimizer, epoch)
        val_loss = trainer.validate(val_loader)
        print(f"Epoch {epoch}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")

        # Log CSV
        with open(log_file, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch, train_loss, val_loss])
        
        # Early stopping + checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            counter = 0
            trainer.save_checkpoint(epoch, optimizer, name='best_clip_caption.pt')
            print(f"Validation loss decreased, checkpoint saved.")
        else:
            counter += 1
            print(f"No improvement in val loss. Counter: {counter}/{patience}")
            if counter >= patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

        # Demo captions
        model.eval()
        with torch.no_grad():
            for images, captions, lengths in val_loader:
                images = images.to(device)
                gen_ids = model.generate(images[:4], max_len=20,
                                        sos_idx=vocab.word2idx[vocab.SOS],
                                        eos_idx=vocab.word2idx[vocab.EOS],
                                        device=device)
                for i in range(min(4, len(gen_ids))):
                    gen = vocab.decode(gen_ids[i])
                    gt = vocab.decode(captions[i].tolist())
                    print('GT :', gt)
                    print('PRED:', gen)
                    print('---')
                break

    print('Training finished.')

    # Plot losses
    df = pd.read_csv('checkpoints/loss_log.csv')
    plt.plot(df['epoch'], df['train_loss'], label='Train Loss')
    plt.plot(df['epoch'], df['val_loss'], label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.show()



if __name__ == '__main__':
    main()
