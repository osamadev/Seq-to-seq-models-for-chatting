# Ubuntu Dialogue Corpus - Seq2Seq Chatbot

A neural conversational chatbot built using an Encoder-Decoder architecture with Bahdanau Attention, trained on the Ubuntu Dialogue Corpus.

---

## Project Overview

This project implements a sequence-to-sequence (Seq2Seq) chatbot capable of generating contextual responses to user queries about Ubuntu/Linux topics. The model uses bidirectional GRU encoders and attention-based decoders to learn conversational patterns from real IRC chat logs.

---

## Dataset

**Ubuntu Dialogue Corpus** - A large dataset of multi-turn dialogues extracted from Ubuntu IRC support channels.

| Statistic | Value |
|-----------|-------|
| Total Messages | 1,038,324 |
| Unique Dialogues | 346,108 |
| Unique Users | 164,083 |
| Query-Response Pairs | 402,335 |
| Date Range | 2004-2012 |

### Data Structure

| Column | Description |
|--------|-------------|
| `folder` | Folder number the dialogue belongs to |
| `dialogueID` | Unique ID for each dialogue |
| `date` | Timestamp of the message |
| `from` | User who sent the message |
| `to` | User being replied to |
| `text` | The dialogue text content |

---

## Data Preprocessing Pipeline

1. **Load Data** - Read Ubuntu Dialogue Corpus CSV files
2. **Create Pairs** - Extract (query, response) pairs from consecutive messages
3. **Text Cleaning**:
   - Lowercase normalization
   - Contraction expansion (I'm → I am, won't → will not)
   - URL normalization
   - Number tokenization
   - Special character handling
4. **Tokenization** - Word-level tokenization using NLTK
5. **Vocabulary Building** - Top 30,000 words with special tokens:
   - `<PAD>` - Padding token (index 0)
   - `<SOS>` - Start of sequence (index 1)
   - `<EOS>` - End of sequence (index 2)
   - `<UNK>` - Unknown token (index 3)
6. **Sequence Processing** - Convert tokens to indices with padding
7. **DataLoader Creation** - Batch with dynamic padding

---

## Model Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        ENCODER                                   │
│  ┌─────────────┐                                                │
│  │  Embedding  │ → [batch, seq_len, 256]                        │
│  └─────────────┘                                                │
│         ↓                                                        │
│  ┌─────────────────────────────────────┐                        │
│  │  Bidirectional GRU (2 layers)       │                        │
│  │  → outputs: [batch, seq, 1024]      │                        │
│  │  → hidden: [2, batch, 512]          │                        │
│  └─────────────────────────────────────┘                        │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                    BAHDANAU ATTENTION                            │
│  score = V · tanh(W_q · decoder_hidden + W_k · encoder_outputs) │
│  context = softmax(scores) · encoder_outputs                    │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                        DECODER                                   │
│  ┌─────────────┐                                                │
│  │  Embedding  │ → [batch, 1, 256]                              │
│  └─────────────┘                                                │
│         ↓                                                        │
│  ┌─────────────────────────────────────┐                        │
│  │  GRU (2 layers) + Attention Context │                        │
│  └─────────────────────────────────────┘                        │
│         ↓                                                        │
│  ┌─────────────────────────────────────┐                        │
│  │  Linear → vocab_size (30,000)       │                        │
│  └─────────────────────────────────────┘                        │
└─────────────────────────────────────────────────────────────────┘
```

### Model Configuration

| Component | Configuration |
|-----------|---------------|
| **Encoder** | Bidirectional GRU, 2 layers, 512 hidden |
| **Attention** | Bahdanau (Additive), 256 dimensions |
| **Decoder** | GRU, 2 layers, 512 hidden |
| **Embeddings** | 256 dimensional |
| **Dropout** | 0.3 |
| **Total Parameters** | 81,489,968 |

---

## Training Configuration

| Hyperparameter | Value |
|----------------|-------|
| Batch Size | 64 |
| Learning Rate | 0.001 |
| Optimizer | Adam |
| Scheduler | ReduceLROnPlateau (patience=3, factor=0.5) |
| Gradient Clipping | 1.0 |
| Teacher Forcing Ratio | 0.5 |
| Epochs | 20 |
| Train/Val Split | 90%/10% |

---

## Evaluation Results

The model was evaluated using multiple metrics on 1,000 validation samples:

### Final Evaluation Summary

| Category | Metric | Score | Interpretation |
|----------|--------|-------|----------------|
| Fluency | Perplexity | 620.78 | Lower is better |
| Overlap | BLEU-1 | 0.0813 | Higher is better (0-1) |
| Overlap | BLEU-2 | 0.0427 | Higher is better (0-1) |
| Overlap | BLEU-3 | 0.0297 | Higher is better (0-1) |
| Overlap | BLEU-4 | 0.0208 | Higher is better (0-1) |
| Recall | ROUGE-L Precision | 0.1673 | Higher is better (0-1) |
| Recall | ROUGE-L Recall | 0.1002 | Higher is better (0-1) |
| Recall | ROUGE-L F1 | 0.1091 | Higher is better (0-1) |
| Diversity | Distinct-1 | 0.1226 | Higher = more diverse |
| Diversity | Distinct-2 | 0.3510 | Higher = more diverse |
| Length | Avg Reference Length | 10.12 | Baseline (tokens) |
| Length | Avg Generated Length | 5.99 | Model output (tokens) |
| Length | Length Ratio | 0.59 | 1.0 = same length |

### Sample Conversations

```
User: How do I install ubuntu?
Bot: just type the cd and install it

User: My wifi is not working
Bot: what you you using ?

User: What is the command to update packages?
Bot: sudo apt get update

User: How do I fix the grub bootloader?
Bot: grub is not the grub
```

---

## Project Files

| File | Description |
|------|-------------|
| `ubuntu_chatbot_seq2seq.ipynb` | Main notebook with complete implementation |
| `best_chatbot_model.pt` | Best model checkpoint (by validation loss) |
| `final_chatbot_model.pt` | Final trained model with all components |
| `chatbot_vocab.pkl` | Saved vocabulary (word2idx, idx2word mappings) |
| `evaluation_results.csv` | Exported evaluation metrics |
| `requirements.txt` | Python dependencies |

---

## Usage

### Loading the Trained Model

```python
import torch
import pickle

# Load checkpoint
checkpoint = torch.load('final_chatbot_model.pt', map_location='cpu')

# Reconstruct model using saved hyperparameters
hp = checkpoint['hyperparameters']

# Load vocabulary
vocab_word2idx = checkpoint['vocab_word2idx']
vocab_idx2word = checkpoint['vocab_idx2word']

# Load model weights
model.load_state_dict(checkpoint['model_state_dict'])
```

### Generating Responses

```python
def chat(model, text, vocab, preprocessor, device, max_len=50):
    model.eval()
    tokens = preprocessor.process(text)
    indices = vocab.encode(tokens)
    src = torch.tensor([indices]).to(device)
    src_len = torch.tensor([len(indices)])
    generated, _ = model.generate(src, src_len, max_len=max_len)
    response_tokens = vocab.decode(generated)
    return ' '.join(response_tokens)

# Example
response = chat(model, "How do I install ubuntu?", vocab, preprocessor, device)
print(response)
```

---

## Requirements

- Python 3.8+
- PyTorch 1.9+
- NLTK
- NumPy
- Pandas
- tqdm
- matplotlib

Install dependencies:
```bash
pip install -r requirements.txt
```

---

## Potential Improvements

1. **Pre-trained Embeddings** - Use GloVe or FastText for better word representations
2. **Beam Search Decoding** - Improve generation quality over greedy decoding
3. **Copy Mechanism** - Better handle out-of-vocabulary words
4. **Transformer Architecture** - Replace GRU with self-attention
5. **Data Augmentation** - Back-translation, paraphrasing
6. **Longer Training** - More epochs with early stopping
7. **Larger Model** - Increase hidden dimensions and layers

---

## License

This project is for educational purposes as part of the NLP Module coursework.

---

## Acknowledgments

- Ubuntu Dialogue Corpus dataset
- PyTorch framework
- NLTK library for text processing

