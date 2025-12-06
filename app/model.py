from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

MODEL_DIR = "ft_gpt2_squad"

_device = "cuda" if torch.cuda.is_available() else "cpu"
_model = None
_tokenizer = None


def load_model():
    """
    懒加载模型：第一次调用时加载，后面复用。
    """
    global _model, _tokenizer
    if _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        _tokenizer.pad_token = _tokenizer.eos_token
        _model = AutoModelForCausalLM.from_pretrained(MODEL_DIR).to(_device)
        _model.eval()
    return _model, _tokenizer


def generate_answer(question: str, context: str, max_new_tokens: int = 64) -> str:
    """
    推理函数：生成回答。
    会沿用训练时指定的 prompt 格式。
    """
    model, tokenizer = load_model()

    prompt = f"Context: {context}\nQuestion: {question}\nAnswer: "
    inputs = tokenizer(prompt, return_tensors="pt").to(_device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            top_p=0.9,
            temperature=0.7,
        )

    text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return text
