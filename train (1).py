"""
Training Script — AI Meeting and Dialogue Summarizer
Fine-tuning facebook/bart-large-cnn on DialogSum dataset using Google Colab GPU.
"""

# STEP 1 — Install dependencies
# !pip install -q transformers datasets torch evaluate rouge_score accelerate

# STEP 2 — Load dataset
from datasets import load_dataset

dataset = load_dataset("knkarthick/dialogsum")
print(dataset)

# STEP 3 — Load base model
from transformers import BartTokenizer, BartForConditionalGeneration

MODEL_NAME = "facebook/bart-large-cnn"
tokenizer = BartTokenizer.from_pretrained(MODEL_NAME)
model = BartForConditionalGeneration.from_pretrained(MODEL_NAME)

# STEP 4 — Preprocess
def preprocess_function(examples):
    inputs = examples["dialogue"]
    targets = examples["summary"]

    model_inputs = tokenizer(
        inputs,
        max_length=384,
        truncation=True,
        padding="max_length"
    )

    with tokenizer.as_target_tokenizer():
        labels = tokenizer(
            targets,
            max_length=96,
            truncation=True,
            padding="max_length"
        )

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

tokenized_datasets = dataset.map(
    preprocess_function,
    batched=True,
    remove_columns=dataset["train"].column_names
)

# STEP 5 — Data collator
from transformers import DataCollatorForSeq2Seq

data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

# STEP 6 — ROUGE evaluation
import evaluate
import numpy as np

rouge = evaluate.load("rouge")

def compute_metrics(eval_pred):
    predictions, labels = eval_pred.predictions, eval_pred.label_ids
    if isinstance(predictions, tuple):
        predictions = predictions[0]
    predictions = np.argmax(predictions, axis=-1)
    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
    result = rouge.compute(predictions=decoded_preds, references=decoded_labels)
    return {
        "rouge1": result["rouge1"],
        "rouge2": result["rouge2"],
        "rougeL": result["rougeL"]
    }

# STEP 7 — Training arguments (GPU)
from transformers import TrainingArguments, Trainer

small_eval_dataset = tokenized_datasets["validation"].shuffle(seed=42).select(range(1))

training_args = TrainingArguments(
    output_dir="./bart-dialogsum",
    eval_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=4,
    num_train_epochs=1,
    fp16=True,
    logging_steps=100,
    save_strategy="no",
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=small_eval_dataset,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics
)

trainer.train()

# STEP 8 — Save model
model.save_pretrained("./bart-dialogsum-finetuned")
tokenizer.save_pretrained("./bart-dialogsum-finetuned")

# STEP 9 — Zip and download
# !zip -r bart-dialogsum-finetuned.zip bart-dialogsum-finetuned
# from google.colab import files
# files.download("bart-dialogsum-finetuned.zip")

# STEP 10 — Upload to HuggingFace Hub
# huggingface-cli login
# huggingface-cli upload yash2907/bart-dialogsum-finetuned bart-dialogsum-finetuned --repo-type model
