"""Подготовка входа для FRED и общая генерация для val и test."""

import json
import re
from argparse import ArgumentParser
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from .data import PROMPT_PREFIX, Dialogue, Message, dialogue_lines
from .prices import BUDGET, PRICE, check_price

PROJECT_DIR = Path(__file__).resolve().parents[1]
BASE_MODEL_ID = "ai-forever/FRED-T5-1.7B"
BASE_MODEL_DIR = PROJECT_DIR / "models" / "FRED-T5-1.7B"
ADAPTER_DIR = PROJECT_DIR / "artifacts" / "fred-lora"
MAX_INPUT_TOKENS = 1024
MAX_OUTPUT_TOKENS = 16
PADDING_MULTIPLE = 16


def add_model_options(parser: ArgumentParser) -> None:
    parser.add_argument("--base-model", type=Path, default=BASE_MODEL_DIR)
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp32"), default="auto")


def add_prediction_options(parser: ArgumentParser) -> None:
    add_model_options(parser)
    parser.add_argument("--adapter", type=Path, default=ADAPTER_DIR)
    parser.add_argument("--batch-size", type=int, default=1)


def resolve_device(requested: str) -> torch.device:
    devices = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if requested == "auto":
        requested = next(name for name, available in devices.items() if available)
    if not devices[requested]:
        raise ValueError(f"Устройство {requested} недоступно.")
    return torch.device(requested)


def resolve_dtype(device: torch.device, precision: str) -> torch.dtype:
    supports_bf16 = device.type == "mps" or (
        device.type == "cuda" and torch.cuda.is_bf16_supported()
    )
    if precision == "auto":
        return torch.bfloat16 if supports_bf16 else torch.float32
    if precision == "bf16" and not supports_bf16:
        raise ValueError(f"Для {device} используйте --precision fp32.")
    return torch.bfloat16 if precision == "bf16" else torch.float32


def load_base_model(path: Path, device: torch.device, dtype: torch.dtype):
    if not path.is_dir():
        raise FileNotFoundError(f"Папка базовой модели не найдена: {path}")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        path, dtype=dtype, local_files_only=True
    ).to(device)
    if tokenizer.eos_token_id is None or tokenizer.eos_token_id != model.config.eos_token_id:
        raise ValueError("EOS токенизатора не совпадает с конфигом модели.")
    if tokenizer.pad_token_id is None or tokenizer.pad_token_id != model.config.pad_token_id:
        raise ValueError("PAD токенизатора не совпадает с конфигом модели.")
    return model, tokenizer


def _priority(message: Message) -> int:
    if not message.side:
        if BUDGET.search(message.text):
            return 0
        return 1 if PRICE.search(message.text) else 2
    if re.search(r"бюджет|сколько|сумм|цен", message.text, re.IGNORECASE):
        return 3
    return 4 if "?" in message.text else 5


def _shorten_dialogue(dialogue: Dialogue, lines: list[str], tokenizer, budget: int) -> list[int]:
    """Сначала отбираем реплики, затем возвращаем их в исходном порядке."""
    separator = tokenizer.encode("\n", add_special_tokens=False)
    # При равном приоритете берём более поздние сообщения.
    ranked = sorted(
        range(len(lines)), key=lambda index: (_priority(dialogue.messages[index]), -index)
    )

    kept = {}
    remaining = budget
    for index in ranked:
        line = lines[index]
        tokens = tokenizer.encode(line, add_special_tokens=False)
        if len(tokens) > budget and not kept:
            # Весь лимит может занять одна длинная заявка. Оставляем окно вокруг суммы.
            anchor = BUDGET.search(line) or PRICE.search(line)
            role = tokenizer.encode(line.partition(":")[0] + ":", add_special_tokens=False)
            if anchor and budget > len(role):
                position = len(tokenizer.encode(line[:anchor.start()], add_special_tokens=False))
                width = budget - len(role)
                start = min(max(len(role), position - width // 2), len(tokens) - width)
                tokens = role + tokens[start : start + width]
            else:
                tokens = tokens[:budget]
        cost = len(tokens) + (len(separator) if kept else 0)
        if cost <= remaining:
            kept[index] = tokens
            remaining -= cost

    body = []
    for index in sorted(kept):
        if body:
            body.extend(separator)
        body.extend(kept[index])
    return body


def encode_dialogue(dialogue: Dialogue, tokenizer, max_tokens: int) -> dict:
    prefix = tokenizer.encode(PROMPT_PREFIX, add_special_tokens=False)
    lines = dialogue_lines(dialogue)
    body = tokenizer.encode("\n".join(lines), add_special_tokens=False)
    budget = max_tokens - len(prefix)
    if budget < 3:
        raise ValueError("Лимита токенов не хватает для инструкции и реплик.")
    if len(body) > budget:
        body = _shorten_dialogue(dialogue, lines, tokenizer, budget)
    input_ids = prefix + body
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids)}


def encode_target(target: str, tokenizer, max_tokens: int) -> list[int]:
    tokens = tokenizer.encode(target, add_special_tokens=False)
    if tokenizer.eos_token_id in tokens:
        raise ValueError(f"В эталоне встретился токен конца ответа: {target!r}")
    labels = tokens + [tokenizer.eos_token_id]
    if len(labels) > max_tokens:
        raise ValueError(f"Эталон длиннее лимита {max_tokens}: {target!r}")
    return labels


def predict_dialogues(
    dialogues: list[Dialogue],
    base_model_dir: Path,
    adapter_dir: Path,
    device_name: str,
    precision: str,
    batch_size: int,
) -> dict[str, str]:
    if batch_size < 1:
        raise ValueError("--batch-size должен быть положительным.")
    config_path = adapter_dir / "run.json"
    if not (adapter_dir / "adapter_config.json").is_file() or not config_path.is_file():
        raise FileNotFoundError(f"В {adapter_dir} нет сохранённого запуска train.py.")
    run = json.loads(config_path.read_text(encoding="utf-8"))
    device = resolve_device(device_name)
    dtype = resolve_dtype(device, precision)
    base_model, tokenizer = load_base_model(base_model_dir, device, dtype)
    model = PeftModel.from_pretrained(base_model, adapter_dir, local_files_only=True)
    model.eval()

    predictions = {}
    with torch.inference_mode():
        for start in range(0, len(dialogues), batch_size):
            batch = dialogues[start : start + batch_size]
            inputs = [
                encode_dialogue(dialogue, tokenizer, run["max_input_tokens"]) for dialogue in batch
            ]
            inputs = tokenizer.pad(
                inputs, pad_to_multiple_of=PADDING_MULTIPLE, return_tensors="pt"
            ).to(device)
            tokens = model.generate(
                **inputs,
                do_sample=False,
                num_beams=1,
                max_new_tokens=run["max_output_tokens"],
                use_cache=True,
            )
            answers = tokenizer.batch_decode(
                tokens.cpu(), skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            for dialogue, answer in zip(batch, answers, strict=True):
                predictions[dialogue.chat_id] = check_price(dialogue, answer)
            done = start + len(batch)
            if done % 100 < batch_size or done == len(dialogues):
                print(f"Обработано {done} из {len(dialogues)} диалогов.", flush=True)
    return predictions
