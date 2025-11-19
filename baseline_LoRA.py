# Install required libraries
!pip install transformers datasets peft accelerate

from datasets import load_dataset

dataset = load_dataset("dair-ai/emotion")
train_subset = dataset["train"].shuffle(seed=42).select(range(3000))
val_set = dataset["validation"]
test_set = dataset["test"]

from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

def preprocess(batch):
    return tokenizer(batch["text"], truncation=True, padding=True, max_length=128)

train_encoded = train_subset.map(preprocess, batched=True)
val_encoded = val_set.map(preprocess, batched=True)
test_encoded = test_set.map(preprocess, batched=True)

from transformers import AutoModelForSequenceClassification
from peft import get_peft_model, LoraConfig, TaskType

base_model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=6)

lora_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=8,
    lora_alpha=32,
    lora_dropout=0.1,
    target_modules=["q_lin", "v_lin"],  # or include feedforward layers
)

model = get_peft_model(base_model, lora_config)

from transformers import Trainer, TrainingArguments

training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=64,
    evaluation_strategy="epoch",
    logging_dir="./logs",
    learning_rate=5e-5,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_encoded,
    eval_dataset=val_encoded,
)

trainer.train()

metrics = trainer.evaluate()
print("Validation Accuracy:", metrics["eval_accuracy"])
