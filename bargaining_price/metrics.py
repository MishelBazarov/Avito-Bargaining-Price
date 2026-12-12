"""Подсчёт макро-F1 и сохранение ответов в формате Stepik"""

from __future__ import annotations

import csv
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .data import Dialogue


VERTICALS = ("Goods", "Transport", "Realty", "Services")
NO_PRICE = "NONE"
ANSWER_COLUMNS = ("chat_id", "target_price")


def _chat_ids(dialogues: list[Dialogue]) -> list[str]:
    chat_ids = [dialogue.chat_id for dialogue in dialogues]
    if len(set(chat_ids)) != len(chat_ids):
        raise ValueError("Один chat_id встречается в нескольких диалогах.")
    if any(not isinstance(chat_id, str) or not chat_id.strip() for chat_id in chat_ids):
        raise ValueError("chat_id должен быть непустой строкой.")
    return chat_ids


def _validate_answers(chat_ids: list[str], answers: dict[str, str], name: str) -> None:
    expected_ids = set(chat_ids)
    if answers.keys() != expected_ids:
        missing = expected_ids - answers.keys()
        extra = answers.keys() - expected_ids
        raise ValueError(
            f"В наборе «{name}» пропущено {len(missing)} chat_id, лишних — {len(extra)}."
        )

    for chat_id, answer in answers.items():
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"В наборе «{name}» ответ для {chat_id} должен быть непустой строкой.")


def score_predictions(
    dialogues: list[Dialogue],
    targets: dict[str, str],
    predictions: dict[str, str],
) -> dict:
    chat_ids = _chat_ids(dialogues)
    _validate_answers(chat_ids, targets, "Разметка")
    _validate_answers(chat_ids, predictions, "Предсказания")

    by_vertical = {
        vertical: {
            "dialogs": 0,
            "predicted": 0,
            "targets": 0,
            "correct": 0,
            "missed": 0,
            "extra": 0,
            "wrong_text": 0,
        }
        for vertical in VERTICALS
    }

    for dialogue in dialogues:
        if dialogue.vertical not in by_vertical:
            raise ValueError(
                f"Для {dialogue.chat_id} указана неизвестная вертикаль {dialogue.vertical!r}."
            )
        counts = by_vertical[dialogue.vertical]
        predicted = predictions[dialogue.chat_id]
        target = targets[dialogue.chat_id]
        counts["dialogs"] += 1
        counts["predicted"] += predicted != NO_PRICE
        counts["targets"] += target != NO_PRICE

        if predicted == target:
            counts["correct"] += target != NO_PRICE
        elif predicted == NO_PRICE:
            counts["missed"] += 1
        elif target == NO_PRICE:
            counts["extra"] += 1
        else:
            counts["wrong_text"] += 1

    for counts in by_vertical.values():
        denominator = counts["predicted"] + counts["targets"]
        counts["f1"] = 2 * counts["correct"] / denominator if denominator else 0.0

    macro_f1 = sum(counts["f1"] for counts in by_vertical.values()) / len(VERTICALS)
    return {"macro_f1": macro_f1, "by_vertical": by_vertical}


def write_predictions(
    path: Path,
    dialogues: list[Dialogue],
    predictions: dict[str, str],
) -> None:
    chat_ids = _chat_ids(dialogues)
    _validate_answers(chat_ids, predictions, "Предсказания")
    rows = [(chat_id, predictions[chat_id]) for chat_id in chat_ids]
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_file = NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    )
    temporary_path = Path(temporary_file.name)
    try:
        with temporary_file as file:
            writer = csv.writer(file)
            writer.writerow(ANSWER_COLUMNS)
            writer.writerows(rows)

        # Читаем временный CSV перед заменой файла, чтобы проверить кавычки и точный текст.
        with temporary_path.open(encoding="utf-8", newline="") as file:
            reader = csv.reader(file, strict=True)
            header = next(reader, None)
            written_rows = [tuple(row) for row in reader]
        if header != list(ANSWER_COLUMNS) or written_rows != rows:
            raise ValueError(f"При записи {path} изменились заголовок или ответы.")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
