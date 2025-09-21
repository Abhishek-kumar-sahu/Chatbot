from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import re
from collections import deque
import logging

logger = logging.getLogger(__name__)

MODEL_PATH = "./my_finetuned_chatbot"

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model & tokenizer once
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH)
model.to(device)
model.eval()

# Conversation history
MAX_HISTORY_TURNS = 5        # keep only last 5 exchanges
MAX_INPUT_TOKENS = 512       # truncate long contexts
GEN_MAX_LENGTH = 200

# Generation parameters
TEMPERATURE = 0.9
TOP_P = 0.9
TOP_K = 50
REPETITION_PENALTY = 1.2

chat_histories = {}

def clean_response(text: str) -> str:
    """Remove weird tokens & collapse repeats."""
    if not text:
        return text
    text = text.strip()
    text = re.sub(r"<\|.*?\|>", "", text)   # remove special tokens
    text = re.sub(r"([?!\.])\1{2,}", r"\1\1", text)  # collapse repeats
    text = re.sub(r"(\.{2,}|--|,|:|\?|\!)\s*$", "", text)  # trim unfinished
    text = "".join(ch for ch in text if ch.isprintable())
    return text.strip()

def _build_prompt(session_id: str, user_input: str) -> str:
    """Build prompt with limited history."""
    history = chat_histories.get(session_id)
    if history is None:
        history = deque(maxlen=MAX_HISTORY_TURNS)
        chat_histories[session_id] = history

    history.append(f"User: {user_input}")
    prompt = "\n".join(history) + "\nBot:"
    return prompt

def get_bot_response(user_input: str, session_id: str = "default") -> str:
    """Generate response with safe decoding and limited history."""
    try:
        prompt = _build_prompt(session_id, user_input)

        enc = tokenizer(
            prompt + tokenizer.eos_token,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_INPUT_TOKENS
        )
        input_ids = enc["input_ids"].to(device)

        with torch.no_grad():
            outputs = model.generate(
                input_ids,
                max_length=min(GEN_MAX_LENGTH, input_ids.shape[-1] + 80),
                do_sample=True,
                temperature=TEMPERATURE,
                top_k=TOP_K,
                top_p=TOP_P,
                repetition_penalty=REPETITION_PENALTY,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id,
            )

        gen_tokens = outputs[:, input_ids.shape[-1]:][0]
        response = tokenizer.decode(gen_tokens, skip_special_tokens=True)
        response = clean_response(response)

        # Save bot reply into history
        chat_histories[session_id].append(f"Bot: {response}")

        return response if response else "⚠️ Sorry, I didn’t get that."
    except Exception as e:
        logger.exception("Error in get_bot_response")
        return f"Error generating response: {str(e)}"
