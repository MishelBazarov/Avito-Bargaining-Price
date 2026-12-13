"""Чтение CSV, разбор ролей и подготовка диалогов."""

import csv
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path


DIALOGUE_FIELDS = {"chat_id", "vertical", "payload"}
PROMPT_PREFIX = (
    "<LM>Найди максимальную цену покупки, которую покупатель предложил или считает приемлемой. "
    "Для диапазона возьми верхнюю границу. Сохрани написание суммы. "
    "Не учитывай скидку, доставку и доплату при обмене. Если подходящей цены нет, ответь NONE.\n"
)
ESCAPED_SURROGATE_PAIR = re.compile(
    r"\\u([dD][89aAbB][0-9a-fA-F]{2})\\u([dD][cCdDeEfF][0-9a-fA-F]{2})"
)


@dataclass(frozen=True)
class Message:
    side: bool
    text: str


@dataclass(frozen=True)
class Dialogue:
    chat_id: str
    vertical: str
    messages: tuple[Message, ...]


def _read_rows(path: Path, fields: set[str]) -> Iterator[tuple[int, dict[str, str]]]:
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        try:
            header = reader.fieldnames or []
            if len(header) != len(set(header)):
                raise ValueError(f"{path} has repeated CSV column names")
            missing = fields.difference(header)
            if missing:
                raise ValueError(f"{path} is missing columns {', '.join(sorted(missing))}")
            for row in reader:
                if None in row or any(row[field] is None for field in fields):
                    raise ValueError(f"{path}, line {reader.line_num} has a wrong field count")
                yield reader.line_num, {field: row[field] for field in fields}
        except csv.Error as error:
            raise ValueError(f"Invalid CSV in {path}, line {reader.line_num}") from error


def _read_nonempty(value: str, field: str, location: str) -> str:
    if not value.strip():
        raise ValueError(f"Empty {field} in {location}")
    return value


def _restore_emoji(text: str) -> str:
    def decode_pair(match: re.Match[str]) -> str:
        high, low = (int(value, 16) for value in match.groups())
        return chr(0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00))

    # В JSON иногда экранирован сам обратный слеш, поэтому пара остаётся в тексте.
    return ESCAPED_SURROGATE_PAIR.sub(decode_pair, text)


def _read_dialogue(row: dict[str, str], location: str) -> Dialogue:
    chat_id = _read_nonempty(row["chat_id"], "chat_id", location)
    vertical = _read_nonempty(row["vertical"], "vertical", location)
    try:
        payload = json.loads(row["payload"])
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON for chat {chat_id} in {location}") from error
    if not isinstance(payload, list):
        raise ValueError(f"Expected a list of messages for chat {chat_id} in {location}")

    messages = []
    for number, item in enumerate(payload, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Invalid message {number} for chat {chat_id} in {location}")
        side, text = item.get("side"), item.get("text")
        if not isinstance(side, bool) or not isinstance(text, str):
            raise ValueError(
                f"Invalid side or text of message {number} for chat {chat_id} in {location}"
            )
        messages.append(Message(side, _restore_emoji(text)))
    return Dialogue(chat_id, vertical, tuple(messages))


def read_dialogues(path: Path) -> list[Dialogue]:
    """Загружает входы модели без разметки."""
    dialogues = []
    chat_ids = set()
    for line, row in _read_rows(path, DIALOGUE_FIELDS):
        dialogue = _read_dialogue(row, f"{path}, line {line}")
        if dialogue.chat_id in chat_ids:
            raise ValueError(f"Repeated chat_id {dialogue.chat_id} in {path}, line {line}")
        chat_ids.add(dialogue.chat_id)
        dialogues.append(dialogue)
    return dialogues


def read_targets(path: Path) -> dict[str, str]:
    """Загружает эталонные ответы с исходным написанием цен."""
    targets = {}
    for line, row in _read_rows(path, {"chat_id", "target"}):
        location = f"{path}, line {line}"
        chat_id = _read_nonempty(row["chat_id"], "chat_id", location)
        if chat_id in targets:
            raise ValueError(f"Repeated chat_id {chat_id} in {location}")
        targets[chat_id] = _read_nonempty(row["target"], "target", location)
    return targets


def read_training_examples(
    path: Path, validation_dialogues: list[Dialogue], *, additional_path: Path | None = None
) -> tuple[list[tuple[Dialogue, str]], dict[str, int]]:
    """Читает размеченные файлы и исключает повторы, конфликты и отложенные диалоги."""
    by_chat_id: dict[str, list[tuple[Dialogue, str]]] = {}
    counts = dict(
        input_rows=0,
        duplicate_rows=0,
        conflicting_ids=0,
        conflicting_rows=0,
        validation_overlap_rows=0,
        training_rows=0,
    )
    paths = (path,) if additional_path is None else (path, additional_path)
    for source in paths:
        for line, row in _read_rows(source, DIALOGUE_FIELDS | {"target"}):
            location = f"{source}, line {line}"
            dialogue = _read_dialogue(row, location)
            target = _read_nonempty(row["target"], "target", location)
            by_chat_id.setdefault(dialogue.chat_id, []).append((dialogue, target))
            counts["input_rows"] += 1

    validation_messages = {dialogue.messages for dialogue in validation_dialogues}
    seen = set()
    examples = []
    for group in by_chat_id.values():
        dialogue, target = group[0]
        if any(example != group[0] for example in group[1:]):
            counts["conflicting_ids"] += 1
            counts["conflicting_rows"] += len(group)
            continue

        counts["duplicate_rows"] += len(group) - 1
        signature = (dialogue.vertical, dialogue.messages, target)
        if signature in seen:
            counts["duplicate_rows"] += 1
            continue
        seen.add(signature)
        if dialogue.messages in validation_messages:
            counts["validation_overlap_rows"] += 1
            continue
        examples.append((dialogue, target))

    counts["training_rows"] = len(examples)
    return examples, counts


def dialogue_lines(dialogue: Dialogue) -> list[str]:
    lines = []
    for message in dialogue.messages:
        role = "Продавец" if message.side else "Покупатель"
        lines.append(f"{role}: {message.text}")
    return lines
