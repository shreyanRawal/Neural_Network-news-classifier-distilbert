import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Setup device and load model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load the trained model and tokenizer
model = AutoModelForSequenceClassification.from_pretrained("ag_news_model")
tokenizer = AutoTokenizer.from_pretrained("ag_news_model")
model.to(device)
model.eval()  # Set model to evaluation mode

# Label mapping
label_names = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}


# Input text to classify


news_examples = [
    "Apple announces new iPhone with amazing features",
    "Manchester United wins the Premier League match",
    "Global markets show signs of recovery",
    "UN holds summit to discuss climate change"
]



# Tokenize the text

inputs = tokenizer(
    news_examples,
    padding=True,
    truncation=True,
    max_length=128,
    return_tensors="pt"
)
inputs = {key: value.to(device) for key, value in inputs.items()}


#  Predict

with torch.no_grad():
    outputs = model(**inputs)
    logits = outputs.logits
    predictions = torch.argmax(logits, dim=1)


#  Display results

for headline, pred in zip(news_examples, predictions):
    print(f"Headline: {headline}")
    print(f"Predicted category: {label_names[pred.item()]}")
    print("---")
