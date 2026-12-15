import os

from src.predict import to_line
from src.train_sft import encode, format_answer, split_by_database


class CharTokenizer:
    """One token per character, so ids can be turned back into text."""

    eos_token = "$"

    def encode(self, text, add_special_tokens=True):
        return [ord(c) for c in text]

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return "".join(m["content"] for m in messages) + "\nassistant:"


def test_split_keeps_databases_apart():
    examples = [{"db_id": f"db{i % 10}"} for i in range(100)]
    train, val = split_by_database(examples, n_val_dbs=3)
    assert len(train) == 70 and len(val) == 30
    assert not {ex["db_id"] for ex in train} & {ex["db_id"] for ex in val}
    assert split_by_database(examples, n_val_dbs=3) == (train, val)  # same split every run


def test_only_the_answer_counts_towards_the_loss(singer_db):
    root = os.path.dirname(os.path.dirname(singer_db))
    example = {"db_id": "singer", "question": "How many singers?", "query": "SELECT count(*) FROM singer ;"}
    row = encode(example, root, CharTokenizer(), max_prompt_tokens=5000)
    learned = "".join(chr(t) for t in row["labels"] if t != -100)
    assert learned == "```sql\nSELECT count(*) FROM singer\n```$"
    text = "".join(map(chr, row["input_ids"]))
    assert text.endswith("assistant:" + learned) and "How many singers?" in text
    assert len(row["input_ids"]) == len(row["labels"]) == len(row["attention_mask"])


def test_too_long_prompts_are_skipped(singer_db):
    root = os.path.dirname(os.path.dirname(singer_db))
    example = {"db_id": "singer", "question": "How many?", "query": "SELECT 1"}
    assert encode(example, root, CharTokenizer(), max_prompt_tokens=10) is None


def test_to_line():
    assert to_line(format_answer("SELECT a\nFROM t")) == "SELECT a FROM t"
    assert to_line("no idea") == "SELECT 1"
