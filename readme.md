# News Classifier with DistilBERT

This project is a text classification model that classifies news headlines into four categories: World, Sports, Business, and Sci/Tech using DistilBERT.

## Dataset

- The model is trained on the AG News dataset from Hugging Face.
- Dataset classes:
  - 0 → World
  - 1 → Sports
  - 2 → Business
  - 3 → Sci/Tech

## Requirements

- Python 3.8+
- PyTorch
- Transformers
- Datasets
- tqdm

Install dependencies:

```bash
pip install torch transformers datasets tqdm


To train or fine-tune the model: python main.py

To classify new news headlines using the trained model: python inference.py

The trained model and tokenizer are saved in ag_news_model/:
model.save_pretrained("ag_news_model")
tokenizer.save_pretrained("ag_news_model")

Results:
Validation Accuracy: ~94–95%
Validation Loss: ~0.16 