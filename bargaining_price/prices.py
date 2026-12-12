"""Проверка ответа FRED по исходным сообщениям покупателя."""

import re
from decimal import Decimal

from .data import Dialogue
from .metrics import NO_PRICE


PRICE = re.compile(
    r"""
    (?<![\d#])  # пропускаем номера в <...-#0>
    (?:(?P<before>\b(?:тысяч|тыс|рублей|рубля)) [^\S\r\n]+)?
    (?P<number>\d+ (?:[ \u00a0\u202f]\d{3}(?!\d))* (?:[.,]\d+)*)
    (?:
        (?:[^\S\r\n]* (?P<scale>
            тысяч(?:а|и|у)?|тыщ(?:и|а)?|тыс|[кkт]|миллион(?:а|ов)?|млн|мил|лям(?:а|ов)?
        ))?
        (?:[^\S\r\n]* (?P<currency>₽|€|\$|(?:\.[^\S\r\n]*)?р(?:уб(?:лей|ля|ль)?)?))?
        (?!\w)
    )?
    """,
    re.IGNORECASE | re.VERBOSE,
)
BUDGET = re.compile(
    r"\b(?:бюджет(?: на услугу)?|располага(?:ю|ем)(?: суммой)?|"
    r"рассчитыва(?:ю|ем|л|ла|ли) на|(?:готов[аы]?|могу|можем) (?:за)?платить|"
    r"(?:куплю|заберу|возьму) за)\b"
    r"\s*[:—-]?\s*(?:(?:до|около|максимум|примерно|(?P<lower>от))\b\s*:?\s*)?"
    r"|(?P<approx>\bза\s*(?:\+\s*/?\s*[-−]|±)\s*)",
    re.IGNORECASE,
)
RANGE = re.compile(r"\s*(?:[-–—]|\bдо\b:?)\s*", re.IGNORECASE)
WORD_PRICE = re.compile(
    r"\b(?:один|одн[ауо]|дв[аеу]|три|тр[её]х|четыр|пят|шест|сем|восем|девя|десят|"
    r"сорок|сто\b|сот|тыс|тыщ|мил|лям|лимон|пол(?:\b|тор|тин|мил)|косар|пар[уы]|единич)",
    re.IGNORECASE,
)
EXTRA_WORDS = re.compile(
    r"\s+(?:\w{1,3}\s+)?(?:сутки|час|штуку|заберу|возьму|отдадите|максимум)\b",
    re.IGNORECASE,
)
FEE_BEFORE = re.compile(
    r"\b(?:скидк[аиу]|доставк[аиу]|доплат[ауые](?: при обмене)?)\s*(?:на|в|[:—-])?\s*$", re.I
)
FEE_AFTER = re.compile(r"\s*(?:%|(?:за|на)\s+(?:доставк|обмен)|скидк|доплат)", re.I)
MEASUREMENT = re.compile(
    r":\d\d\b|[xх×]\d+|[^\S\r\n]*(?:кг|км|мм|см|м²|м2|метров|часа?|часов|минут|мин|дней|дня)\b",
    re.IGNORECASE,
)


def _value(match: re.Match) -> Decimal:
    # Число нужно только для сравнения. В CSV возвращается исходный фрагмент.
    number = re.sub(r"\s", "", match["number"])
    scale = (match["scale"] or match["before"] or "").lower()
    if not scale and re.fullmatch(r"\d{1,3}(?:\.\d{3})+", number):
        number = number.replace(".", "")
    elif number.count(".") + number.count(",") > 1:
        number = re.sub(r"[.,]", "", number)
    value = Decimal(number.replace(",", "."))
    if scale.startswith(("м", "лям")):
        return value * 1_000_000
    if scale.startswith(("т", "к", "k")):
        return value * 1_000
    return value


def _currency(match: re.Match) -> str:
    currency = match["currency"]
    return currency if currency in ("$", "€") else "₽"


def _excluded(match: re.Match) -> bool:
    text = match.string
    if MEASUREMENT.match(text, match.end()):
        return True
    return bool(FEE_BEFORE.search(text[:match.start()]) or FEE_AFTER.match(text, match.end()))


def _upper_bound(first: re.Match) -> re.Match | None:
    separator = RANGE.match(first.string, first.end())
    if separator is None:
        return None
    second = PRICE.match(first.string, separator.end())
    if second is None or _currency(first) != _currency(second):
        return None
    return max((second, first), key=_value)


def _copy_literal(texts: list[str], answer: str) -> str | None:
    # У сумм прописью и составных цен сохраняем порядок слов и пробелы автора.
    words = r"\s+".join(re.escape(word) for word in answer.split())
    phrase = re.compile(rf"(?<!\w){words}(?!\w)", re.IGNORECASE)
    variants = {m.group() for text in texts for m in phrase.finditer(text) if not _excluded(m)}
    if answer in variants:
        return answer
    if len(variants) == 1:
        return variants.pop()
    return None


def _spelling(text: str) -> str:
    return re.sub(r"\s", "", text).lower().replace(",", ".")


def _match_amount(texts: list[str], predicted: re.Match) -> str | None:
    value = _value(predicted)
    variants = set()
    same_number = set()
    for text in texts:
        for price in PRICE.finditer(text):
            if _excluded(price) or _currency(price) != _currency(predicted):
                continue
            if price.group() == predicted.group():
                upper = _upper_bound(price)
                if upper and not _excluded(upper):
                    return upper.group()
                return price.group()
            if _value(price) == value:
                variants.add(price.group())
            if predicted.group() == predicted["number"] and price["number"] == predicted["number"]:
                same_number.add(price.group())
    # Если модель пропустила единицу, восстанавливаем её только при одном варианте.
    if not variants and len(same_number) == 1:
        return same_number.pop()
    if len(variants) == 1:
        return variants.pop()
    spelling = _spelling(predicted.group())
    similar = {price for price in variants if _spelling(price) == spelling}
    if len(similar) == 1:
        return similar.pop()
    return None


def _copy_price(texts: list[str], answer: str) -> str | None:
    amounts = list(PRICE.finditer(answer))
    if not amounts:
        return _copy_literal(texts, answer) if WORD_PRICE.match(answer) else None
    if len(amounts) == 2:
        upper = _upper_bound(amounts[0])
        if upper:
            return _match_amount(texts, upper)
    if len(amounts) > 1:
        return _copy_literal(texts, answer)

    predicted = amounts[0]
    if _excluded(predicted):
        return None
    tail = answer[predicted.end():]
    compound = re.match(r"(?:миллион|мил|лям|тысяч за)\s+", answer, re.IGNORECASE)
    if compound or (not predicted.start() and tail and not EXTRA_WORDS.match(tail)):
        literal = _copy_literal(texts, answer)
        if literal:
            return literal
    return _match_amount(texts, predicted)


def _explicit_budget(texts: list[str]) -> str | None:
    budgets = []
    for text in texts:
        for cue in BUDGET.finditer(text):
            if re.search(r"\b(?:не|в|ваш)\s+$", text[:cue.start()], re.IGNORECASE):
                continue
            price = PRICE.match(text, cue.end())
            if not price:
                continue
            upper = _upper_bound(price)
            if cue["lower"] and not upper:
                continue
            price = upper or price
            if cue["approx"] and not (price["scale"] or price["currency"]):
                continue
            if not _excluded(price):
                budgets.append(price)
    if len({_currency(price) for price in budgets}) != 1:
        return None
    return max(budgets, key=_value).group()


def check_price(dialogue: Dialogue, answer: str) -> str:
    """Возвращает точный фрагмент покупателя или NONE."""
    texts = [message.text for message in dialogue.messages if not message.side]
    answer = answer.strip().rstrip("?!],;").strip()
    if answer and answer.upper() != NO_PRICE:
        copied = _copy_price(texts, answer)
        if copied:
            return copied
    return _explicit_budget(texts) or NO_PRICE
