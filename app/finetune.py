from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
)
import torch

MODEL_NAME = "openai-community/gpt2"  # 作业指定的小 GPT-2


def load_squad_subset():
    """
    加载一小部分 SQuAD，避免在 Mac 上训练太久。
    """
    dataset = load_dataset("rajpurkar/squad")
    train = dataset["train"].select(range(2000))       # 只取前 2000 条
    val = dataset["validation"].select(range(500))     # 只取前 500 条
    return train, val


def build_format(question: str, context: str, answer: str) -> str:
    """
    把 Q, context, answer 拼成训练用的文本，并加入“固定回答格式”。
    你可以在报告里解释：回答会以 prefix 开头，以 suffix 结尾。
    """
    prefix = "That is a great question.\n"
    suffix = "\nLet me know if you have any other questions."
    prompt = f"Context: {context}\nQuestion: {question}\nAnswer: "
    answer_text = prefix + answer + suffix
    return prompt + answer_text


def main():
    train_ds, val_ds = load_squad_subset()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    # GPT-2 没有 pad token，简单处理：用 eos_token 当 pad
    tokenizer.pad_token = tokenizer.eos_token

    def preprocess(example):
        question = example["question"]
        context = example["context"]
        # SQuAD 里答案是 list，这里简单用第一个
        answer_list = example["answers"]["text"]
        answer = answer_list[0] if len(answer_list) > 0 else ""
        text = build_format(question, context, answer)
        tokens = tokenizer(
            text,
            truncation=True,
            max_length=256,
            padding="max_length",   # ★ 新增：统一 pad 成相同长度
        )
        # 让 labels 和 input_ids 一样长，这样 Trainer 才能算 loss
        tokens["labels"] = tokens["input_ids"].copy()
        return tokens


    train_tokenized = train_ds.map(preprocess, batched=False)
    val_tokenized = val_ds.map(preprocess, batched=False)

    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    model.resize_token_embeddings(len(tokenizer))

    training_args = TrainingArguments(
        output_dir="ft_gpt2_squad",
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        num_train_epochs=1,
        logging_steps=50,
        save_strategy="epoch",
        report_to=[],      # 可以保留
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tokenized,
        eval_dataset=val_tokenized,
        tokenizer=tokenizer,
    )

    trainer.train()
    trainer.save_model("ft_gpt2_squad")
    tokenizer.save_pretrained("ft_gpt2_squad")


if __name__ == "__main__":
    main()
