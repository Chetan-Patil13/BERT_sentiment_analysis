# BERT Sentiment Analysis on IMDB Dataset

A complete implementation of BERT fine-tuning for binary sentiment classification using the IMDB movie reviews dataset. This project achieves high accuracy in classifying movie reviews as positive or negative.

## 🎯 Overview

This project fine-tunes a pre-trained BERT model (`bert-base-uncased`) on the IMDB dataset for sentiment analysis. The implementation includes training, evaluation, and inference capabilities with a simple-to-use API.

## ✨ Features

- 🚀 **Complete End-to-End Pipeline**: From data loading to inference
- 📊 **Comprehensive Evaluation**: Training, validation, and test set metrics
- 💾 **Model Checkpointing**: Automatically saves the best model based on validation accuracy
- 🎯 **Easy Inference**: Simple function to predict sentiment on new text
- 📈 **Progress Tracking**: Visual progress bars and detailed metrics
- 🔧 **GPU Support**: Automatic GPU detection and utilization

## 📋 Requirements

```bash
torch>=1.9.0
transformers>=4.0.0
datasets>=2.0.0
tqdm>=4.62.0
numpy>=1.19.0
```

## 🔧 Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/bert-sentiment-analysis.git
cd bert-sentiment-analysis
```

2. Install dependencies:
```bash
pip install torch transformers datasets tqdm numpy
```

## 🚀 Quick Start

### Training the Model

```python
# Run the complete training script
python bert_sentiment_analysis.ipynb
```

The script will:
1. Download and prepare the IMDB dataset
2. Tokenize the data using BERT tokenizer
3. Train the model for 3 epochs
4. Save the best model to `./results/best_model`
5. Evaluate on the test set
6. Display inference examples

## 📊 Dataset

The project uses the [IMDB Movie Reviews Dataset](https://huggingface.co/datasets/imdb):
- **Train**: 20,000 samples (80% of original train set)
- **Validation**: 5,000 samples (20% of original train set)
- **Test**: 25,000 samples
- **Classes**: Binary (Positive/Negative)

## 🏗️ Model Architecture

- **Base Model**: `bert-base-uncased`
- **Parameters**: ~110M
- **Max Sequence Length**: 512 tokens
- **Output**: Binary classification (2 classes)

## ⚙️ Training Configuration

| Parameter | Value |
|-----------|-------|
| Learning Rate | 2e-5 |
| Batch Size | 8 |
| Epochs | 3 |
| Weight Decay | 0.01 |
| Optimizer | AdamW |
| Scheduler | Linear with warmup |
| Max Length | 512 tokens |

## 📈 Expected Results

After training for 3 epochs, you can expect:
- **Validation Accuracy**: ~92-94%
- **Test Accuracy**: ~91-93%
- **Training Time**: ~2-3 hours on GPU (Google Colab T4)

## 📁 Project Structure

```
bert-sentiment-analysis/
│
├── bert_sentiment_analysis.ipynb    # Main training and evaluation script
├── README.md                      # Project documentation
├── requirements.txt               # Python dependencies
│
└── results/
    └── best_model/               # Saved model checkpoint
        ├── config.json
        ├── pytorch_model.bin
        └── tokenizer files
```

## 🔍 Code Structure

The main script is organized into sections:

1. **Data Loading**: Load and split IMDB dataset
2. **Tokenization**: Tokenize text using BERT tokenizer
3. **Model Setup**: Initialize BERT for sequence classification
4. **Training**: Train with validation after each epoch
5. **Evaluation**: Final test set evaluation
6. **Inference**: Predict sentiment on new text

## 💡 Usage Examples

### Example 1: Basic Prediction
```python
text = "This movie was absolutely fantastic!"
result = predict_sentiment(text, model, tokenizer, device)
# Output: Positive (confidence: 98.5%)
```

### Example 2: Batch Predictions
```python
texts = [
    "Great movie, highly recommend!",
    "Terrible waste of time.",
    "It was okay, nothing special."
]

for text in texts:
    result = predict_sentiment(text, model, tokenizer, device)
    print(f"{text} -> {result['sentiment']} ({result['confidence']:.2%})")
```

## 🛠️ Customization

### Change Training Parameters
```python
# Modify in the training setup section
num_epochs = 5  # Train for more epochs
batch_size = 16  # Increase batch size
learning_rate = 3e-5  # Adjust learning rate
```

### Use a Different BERT Model
```python
# Try other BERT variants
model_name = 'bert-large-uncased'  # Larger model
# or
model_name = 'distilbert-base-uncased'  # Faster, smaller model
```

## 🐛 Troubleshooting

### Out of Memory Error
- Reduce batch size: `batch_size = 4`
- Reduce max sequence length: `max_length = 256`
- Use gradient accumulation

### Slow Training
- Ensure GPU is being used: Check `device` output
- Use mixed precision training (FP16)
- Reduce sequence length

### Poor Performance
- Train for more epochs
- Adjust learning rate
- Try different BERT variants (e.g., RoBERTa)


## 📚 References

- [BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805)
- [Hugging Face Transformers](https://huggingface.co/transformers/)
- [IMDB Dataset](https://huggingface.co/datasets/imdb)

## 👤 Author

Your Name
- GitHub: [@Chetan-Patil13](https://github.com/Chetan-Patil13)
- Email: chetan.patil1397@gmail.com

## 🙏 Acknowledgments

- Hugging Face for the Transformers library
- Google for BERT model
- Stanford for the IMDB dataset

## 📊 Performance Metrics

| Metric | Value |
|--------|-------|
| Test Accuracy | ~92% |
| Positive Class Accuracy | ~91% |
| Negative Class Accuracy | ~93% |
| Inference Time (per sample) | ~0.02s |

---

⭐ If you find this project helpful, please consider giving it a star!
