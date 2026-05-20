"""
LLM 注意力机制可视化 - 共享工具模块
"""

import torch
import numpy as np
from transformers import GPT2LMHeadModel, GPT2Tokenizer


def load_model(model_name="gpt2"):
    """加载 GPT-2 模型和 tokenizer"""
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name, attn_implementation="eager")
    model.config.output_attentions = True
    model.eval()
    return model, tokenizer


def get_logits(model, tokenizer, text, top_k=10):
    """
    获取 next-token 的 logits 和概率分布

    Returns:
        top_tokens: list of (token_str, probability)
    """
    inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits[0, -1, :]  # last token position
    probs = torch.softmax(logits, dim=-1)

    top_k_probs, top_k_indices = torch.topk(probs, top_k)

    top_tokens = []
    for prob, idx in zip(top_k_probs, top_k_indices):
        token_str = tokenizer.decode([idx.item()])
        top_tokens.append((token_str, prob.item()))

    return top_tokens


def get_attention(model, tokenizer, text):
    """
    获取所有层的注意力矩阵

    Returns:
        attentions: tuple of (num_layers,) each shape [1, num_heads, seq_len, seq_len]
        tokens: list of token strings
    """
    inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)

    attentions = outputs.attentions  # tuple of tensors
    tokens = [tokenizer.decode([t]) for t in inputs["input_ids"][0]]

    return attentions, tokens


def get_embeddings(model, tokenizer, words):
    """
    获取指定词的 embedding 向量

    Args:
        words: list of strings

    Returns:
        embeddings: numpy array of shape (n_words, hidden_dim)
        valid_words: list of words that were successfully tokenized to single tokens
    """
    embedding_matrix = model.transformer.wte.weight.detach().numpy()

    embeddings = []
    valid_words = []

    for word in words:
        token_ids = tokenizer.encode(word, add_special_tokens=False)
        if len(token_ids) == 1:
            embeddings.append(embedding_matrix[token_ids[0]])
            valid_words.append(word)
        else:
            # multi-token word: use mean of sub-token embeddings
            sub_embeddings = embedding_matrix[token_ids]
            embeddings.append(sub_embeddings.mean(axis=0))
            valid_words.append(word)

    return np.array(embeddings), valid_words


def get_attention_for_bertviz(model, tokenizer, text):
    """
    获取 BertViz 格式的注意力数据

    Returns:
        attention: tuple of tensors, each [1, num_heads, seq_len, seq_len]
        tokens: list of token strings
    """
    inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)

    attention = outputs.attentions
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    # BertViz 需要原始 token，但我们也提供清理版本供显示
    tokens_clean = [t.replace('Ġ', ' ').replace('Ċ', '\n') for t in tokens]

    return attention, tokens_clean
