import unittest

from bargaining_price.data import Dialogue, Message
from bargaining_price.prices import check_price


def buyer_chat(*messages: str) -> Dialogue:
    return Dialogue("001", "Services", tuple(Message(False, text) for text in messages))


class PriceTests(unittest.TestCase):
    def test_exact_spelling(self):
        examples = [
            ("За 12,5К заберу?", "12500", "12,5К"),
            ("Есть 12\u00a0500 ₽", "12500", "12\u00a0500 ₽"),
            ("Уложимся в тысяч 8?", "8 тысяч", "тысяч 8"),
            ("За 130 т.р. договоримся?", "130 т.р.", "130 т.р."),
            ("Могу дать шесть сотен", "шесть сотен", "шесть сотен"),
            ("950 за сутки?", "950 за сутки", "950"),
            ("Максимум 7-9 тыс", "7-9 тыс", "9 тыс"),
            ("Потрачу от 8 до 10 тысяч", "8", "10 тысяч"),
            ("Можно в пределах 1500–1200?", "1500–1200", "1500"),
        ]
        for text, answer, expected in examples:
            with self.subTest(text=text):
                self.assertEqual(check_price(buyer_chat(text), answer), expected)

    def test_only_buyer_can_supply_the_price(self):
        messages = (
            Message(False, "Торг возможен?"),
            Message(True, "Отдам за 14 тысяч"),
            Message(False, "Дорого"),
        )
        chat = Dialogue("002", "Goods", messages)
        self.assertEqual(check_price(chat, "14 тысяч"), "NONE")
        self.assertEqual(check_price(chat, "NONE"), "NONE")

    def test_reject_partial_numbers_and_fees(self):
        for text, answer in [
            ("За 1200000?", "120000"),
            ("За 12,5к?", "5"),
            ("Доплата при обмене 5000", "5000"),
            ("Доставка 300 рублей", "300 рублей"),
            ("Скидку 500 дадите?", "500"),
            ("<PERSON_NAME-#1>, здравствуйте", "1"),
            ("Длина 55 см", "55"),
            ("Встреча в 15:30", "15"),
            ("Дорого", "Дорого"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(check_price(buyer_chat(text), answer), "NONE")

    def test_explicit_budget(self):
        chat = buyer_chat("Заказ на 200 штук. Бюджет до 75 рублей за штуку.")
        self.assertEqual(check_price(chat, "NONE"), "75 рублей")
        self.assertEqual(check_price(buyer_chat("Бюджет от 5 до 10 тысяч"), "NONE"), "10 тысяч")
        self.assertEqual(check_price(buyer_chat("Бюджет от 5000"), "NONE"), "NONE")
        self.assertEqual(check_price(buyer_chat("Не готов платить 9000"), "NONE"), "NONE")
        self.assertEqual(check_price(buyer_chat("Бюджет 5к", "Располагаю 6500"), "NONE"), "6500")
