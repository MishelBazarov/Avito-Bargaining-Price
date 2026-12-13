"""Дообучить FRED на размеченных диалогах и сохранить адаптер LoRA."""

import argparse
import json
import math
import random
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch.utils.data import DataLoader
from transformers import Adafactor, DataCollatorForSeq2Seq, get_constant_schedule_with_warmup

from bargaining_price.data import read_dialogues, read_training_examples
from bargaining_price.model import (
    ADAPTER_DIR,
    BASE_MODEL_DIR,
    BASE_MODEL_ID,
    MAX_INPUT_TOKENS,
    MAX_OUTPUT_TOKENS,
    PADDING_MULTIPLE,
    PROJECT_DIR,
    add_model_options,
    encode_dialogue,
    encode_target,
    load_base_model,
    resolve_device,
    resolve_dtype,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_options(parser)
    parser.add_argument("--train", type=Path, default=PROJECT_DIR / "data" / "train.csv")
    parser.add_argument("--val", type=Path, default=PROJECT_DIR / "data" / "val.csv")
    parser.add_argument(
        "--include-val", action="store_true", help="Добавить размеченные диалоги val в обучение."
    )
    parser.add_argument("--output-dir", type=Path, default=ADAPTER_DIR)
    parser.add_argument(
        "--init-adapter", type=Path, help="Начать с весов сохранённого адаптера LoRA."
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-input-tokens", type=int, default=MAX_INPUT_TOKENS)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, help="Ограничение числа шагов оптимизатора.")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.grad_accum, args.max_input_tokens) < 1:
        parser.error("Число эпох, размер батча, накопление и лимит токенов должны быть положительными.")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps должен быть положительным.")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate должен быть положительным.")
    if args.init_adapter is not None:
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            if not (args.init_adapter / name).is_file():
                parser.error(f"В папке --init-adapter отсутствует {name}.")
    return args


def prepare_model(base_model, adapter: Path | None):
    base_model.config.use_cache = False
    if adapter is not None:
        return PeftModel.from_pretrained(
            base_model, adapter, is_trainable=True, local_files_only=True
        )
    config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q", "v"],
    )
    return get_peft_model(base_model, config)


def train(model, batches, optimizer, scheduler, args, device, dtype) -> int:
    model.train()
    step = 0
    for epoch in range(1, args.epochs + 1):
        batches_in_epoch = len(batches)
        for index, batch in enumerate(batches):
            if index % args.grad_accum == 0:
                # Последняя группа может содержать меньше батчей, чем grad_accum.
                group_size = min(args.grad_accum, batches_in_epoch - index)
                group_loss = 0.0
                optimizer.zero_grad(set_to_none=True)
            batch = {name: tensor.to(device) for name, tensor in batch.items()}
            precision = (
                torch.autocast(device_type=device.type, dtype=dtype)
                if dtype == torch.bfloat16
                else nullcontext()
            )
            with precision:
                loss = model(**batch).loss / group_size
            loss.backward()
            group_loss = group_loss + loss.detach()

            end_of_group = (index + 1) % args.grad_accum == 0 or index + 1 == batches_in_epoch
            if end_of_group:
                loss_value = group_loss.item()
                if not math.isfinite(loss_value):
                    raise RuntimeError(f"Неконечный loss на шаге {step + 1}.")
                optimizer.step()
                scheduler.step()
                step += 1
                if step == 1 or step % 25 == 0 or index + 1 == batches_in_epoch:
                    print(f"Эпоха {epoch}, шаг {step}, loss {loss_value:.4f}", flush=True)
                if args.max_steps is not None and step >= args.max_steps:
                    return step
    return step


def main() -> None:
    args = parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"Папка уже существует, выберите другой --output-dir: {output}")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    dtype = resolve_dtype(device, args.precision)

    if args.include_val:
        # При совпадении переписки и метки сохраняем экземпляр из val.
        examples, data_report = read_training_examples(args.val, [], additional_path=args.train)
    else:
        examples, data_report = read_training_examples(args.train, read_dialogues(args.val))
    print(json.dumps(data_report, ensure_ascii=False), flush=True)
    if not examples:
        raise ValueError("После подготовки не осталось обучающих примеров.")

    base_model, tokenizer = load_base_model(args.base_model, device, dtype)
    model = prepare_model(base_model, args.init_adapter)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.print_trainable_parameters()

    features = []
    for dialogue, target in examples:
        feature = encode_dialogue(dialogue, tokenizer, args.max_input_tokens)
        feature["labels"] = encode_target(target, tokenizer, MAX_OUTPUT_TOKENS)
        features.append(feature)

    collator = DataCollatorForSeq2Seq(
        tokenizer, label_pad_token_id=-100, pad_to_multiple_of=PADDING_MULTIPLE
    )
    batches = DataLoader(
        features,
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
        collate_fn=collator,
    )
    optimizer = Adafactor(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
        relative_step=False,
        scale_parameter=False,
        warmup_init=False,
    )
    planned_steps = args.epochs * math.ceil(len(batches) / args.grad_accum)
    if args.max_steps is not None:
        planned_steps = min(planned_steps, args.max_steps)
    warmup_steps = min(50, int(0.06 * planned_steps))
    scheduler = get_constant_schedule_with_warmup(optimizer, warmup_steps)
    steps = train(model, batches, optimizer, scheduler, args, device, dtype)

    run = {
        "base_model": BASE_MODEL_ID if args.base_model.resolve() == BASE_MODEL_DIR else args.base_model.name,
        "init_adapter": args.init_adapter.name if args.init_adapter is not None else None,
        "include_val": args.include_val,
        "max_input_tokens": args.max_input_tokens,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "learning_rate": args.learning_rate,
        "warmup_steps": warmup_steps,
        "optimizer_steps": steps,
        "device": str(device),
        "dtype": str(dtype),
        "data": data_report,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".adapter-") as directory:
        temporary = Path(directory) / "adapter"
        model.peft_config["default"].base_model_name_or_path = run["base_model"]
        model.save_pretrained(temporary, safe_serialization=True)
        (temporary / "run.json").write_text(
            json.dumps(run, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        temporary.rename(output)
    print(f"Адаптер LoRA сохранён в {output}.")


if __name__ == "__main__":
    main()
