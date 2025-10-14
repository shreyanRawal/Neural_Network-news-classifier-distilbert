import torch
from datasets import load_dataset
from transformers import AutoTokenizer #getting tokenizer
from torch.utils.data import random_split
from transformers import AutoModelForSequenceClassification, DataCollatorWithPadding
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.nn import CrossEntropyLoss
from tqdm import tqdm
from torch import amp
from transformers import DataCollatorWithPadding

#loading dataset
dataset = load_dataset("ag_news")

#splits available in dataset:
print("Splits: ", dataset.keys())

#number of training and testing samples
print("training samples: ", len(dataset["train"]))
print("testing samples: ", len(dataset["test"]))

'''seeing 3 samples
for i in range(3):
    example = dataset["train"][i]
    print(i, example["label"], example["text"][:200])'''

#mapping labels
label_names = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}

# tokenizing
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        padding="max_length",    
        truncation=True,          # cuts long ones
        max_length=128           # fixed length 
    )

tokenized_dataset = dataset.map(tokenize_function, batched= True)
# print(tokenized_dataset["train"][0])

# Hugging Face train/validation split
split_datasets = tokenized_dataset["train"].train_test_split(train_size=0.95)
train_dataset = split_datasets["train"]
valid_dataset = split_datasets["test"]

train_dataset = train_dataset.rename_column("label", "labels")
valid_dataset = valid_dataset.rename_column("label", "labels")

train_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
valid_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print("Using device:", device)

model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=4)
model.to(device)



'''
for batch in train_loader:
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    labels = batch["labels"].to(device)
    
    print(input_ids.shape)       # (batch_size, 256)
    print(attention_mask.shape)  # (batch_size, 256)
    print(labels.shape)          # (batch_size)
    break'''

# Dynamically pad batches (faster)
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# DataLoaders (larger batches)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, collate_fn=data_collator)
valid_loader = DataLoader(valid_dataset, batch_size=64, shuffle=False, collate_fn=data_collator)

# Optimizer + AMP setup
optimizer = AdamW(model.parameters(), lr=2e-5)
scaler = amp.GradScaler("cuda")

num_epochs = 2
model.train()

for epoch in range(num_epochs):
    print(f"\nEpoch {epoch+1}/{num_epochs}")
    total_loss = 0

    for batch in tqdm(train_loader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()

        #  Mixed precision forward pass
        with amp.autocast("cuda"):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss

        # Backprop with scaling
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"Average training loss: {avg_loss:.4f}")


# Put model in evaluation mode
model.eval()

correct = 0
total = 0
val_loss = 0

# No gradient computation needed during validation
with torch.no_grad():
    for batch in tqdm(valid_loader, desc="Validating"):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        # Mixed precision forward pass
        with amp.autocast("cuda"):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            val_loss += loss.item()

        # Get predicted labels
        preds = torch.argmax(outputs.logits, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

# Average loss
avg_val_loss = val_loss / len(valid_loader)
# Accuracy
accuracy = correct / total

print(f"Validation Loss: {avg_val_loss:.4f}, Accuracy: {accuracy:.4f}") 

# Save trained model and tokenizer
model.save_pretrained("ag_news_model")
tokenizer.save_pretrained("ag_news_model")
print("Model and tokenizer saved to 'ag_news_model/'")
