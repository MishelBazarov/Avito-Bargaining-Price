import unittest

from bargaining_price.data import PROMPT_PREFIX, Dialogue, Message
from bargaining_price.model import encode_dialogue


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(char) for char in text]


class DialogueTests(unittest.TestCase):
    def encode(self, messages, budget):
        chat = Dialogue("001", "Services", messages)
        limit = len(PROMPT_PREFIX) + budget
        encoded = encode_dialogue(chat, CharacterTokenizer(), limit)
        tokens = encoded["input_ids"]
        self.assertLessEqual(len(tokens), limit)
        self.assertEqual(encoded["attention_mask"], [1] * len(tokens))
        return "".join(map(chr, tokens))

    def test_keep_buyer_in_middle_and_preserve_order(self):
        messages = (
            Message(False, "Нужен ремонт"),
            Message(True, "Описание работы. " * 50),
            Message(True, "Какой бюджет?"),
            Message(False, "Располагаю около 35000"),
            Message(True, "Предложение. " * 50),
        )
        self.assertEqual(
            self.encode(messages, 100),
            PROMPT_PREFIX + "Покупатель: Нужен ремонт\nПродавец: Какой бюджет?\n"
            "Покупатель: Располагаю около 35000",
        )

    def test_budget_inside_oversized_message(self):
        text = "Описание. " * 100 + "Бюджет 2000 рублей. " + "Подробности. " * 100
        result = self.encode((Message(False, text),), 80)
        self.assertTrue(result.startswith(PROMPT_PREFIX + "Покупатель:"))
        self.assertIn("Бюджет 2000 рублей", result)
