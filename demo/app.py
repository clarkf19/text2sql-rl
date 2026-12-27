"""Demo: ask a question in English or Hinglish, get SQL and its answer (step 34).

    MODEL_FILE=<model>.gguf python demo/app.py   # without MODEL_FILE, the model is fetched from Hugging Face

Runs on a CPU with a 4-bit GGUF model through llama-cpp-python. The query goes through the same guards as in training:
read-only, SELECT only, with a time limit.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.prompts import build_prompt, connect_readonly  # noqa: E402
from src.rewards import extract_sql  # noqa: E402
from src.sql_runner import run_sql  # noqa: E402

MODEL_REPO, MODEL_NAME = "clarkfern/text2sql-grpo-hinglish-1.5b-GGUF", "text2sql-grpo-hinglish-q4_k_m.gguf"
DATABASES = {"IPL cricket": "ipl_cricket", "Train bookings": "train_bookings"}
EXAMPLES = [
    ["IPL cricket", "How many matches were played at Eden Gardens?"],
    ["IPL cricket", "Wankhede Stadium mein kitne matches hue?"],
    ["Train bookings", "What is the name of train number 90231?"],
    ["Train bookings", "Kitne passengers Pune mein rehte hain?"],
]
MAX_QUESTION_CHARS = 500
MAX_ROWS_SHOWN = 50
QUERY_TIMEOUT_S = 5.0


def database_path(name: str) -> str:
    db_id = DATABASES[name]
    return str(ROOT / "fresh_eval" / "database" / db_id / f"{db_id}.sqlite")


def answer(name: str, question: str, generate, count_tokens=None) -> tuple[str, str, dict]:
    """(SQL, message, table) for one question. generate turns chat messages into the model's text."""
    empty = {"headers": [], "data": []}
    question = (question or "").strip()
    if not question:
        return "", "Type a question first.", empty
    if len(question) > MAX_QUESTION_CHARS:
        return "", f"Please keep the question under {MAX_QUESTION_CHARS} characters.", empty

    db_path = database_path(name)
    sql = extract_sql(generate(build_prompt(db_path, question, count_tokens=count_tokens).messages))
    if not sql:
        return "", "The model did not write a query. Try asking in another way.", empty
    rows, error = run_sql(db_path, sql, QUERY_TIMEOUT_S)
    if error:
        return sql, f"The query did not run: {error}", empty

    # run_sql has just accepted this query as a safe SELECT, so it can run again for its column names
    con = connect_readonly(db_path)
    try:
        headers = [column[0] for column in con.execute(sql).description]
    finally:
        con.close()
    message = "1 row" if len(rows) == 1 else f"{len(rows)} rows"
    if len(rows) > MAX_ROWS_SHOWN:
        message += f", showing the first {MAX_ROWS_SHOWN}"
    return sql, message, {"headers": headers, "data": [list(row) for row in rows[:MAX_ROWS_SHOWN]]}


def load_model(model_file: str):
    """(generate, count_tokens) for a GGUF file."""
    from llama_cpp import Llama

    # THREADS is for servers that report more cores than we may use. On a 16-thread laptop, using all 16 was 5 times slower than 8
    threads = int(os.environ.get("THREADS") or min(os.cpu_count(), 8))
    llm = Llama(model_path=model_file, n_ctx=4096, n_threads=threads, n_threads_batch=threads, verbose=False)

    def generate(messages: list[dict]) -> str:
        reply = llm.create_chat_completion(messages, temperature=0, max_tokens=512)
        return reply["choices"][0]["message"]["content"]

    return generate, lambda text: len(llm.tokenize(text.encode("utf-8")))


def model_file() -> str:
    if os.environ.get("MODEL_FILE"):
        return os.environ["MODEL_FILE"]
    from huggingface_hub import hf_hub_download

    return hf_hub_download(MODEL_REPO, MODEL_NAME)


def build_app(generate, count_tokens=None):
    import gradio as gr

    with gr.Blocks(title="Ask a database in English or Hinglish") as app:
        gr.Markdown(
            "# Ask a database in English or Hinglish\n"
            "A 1.5B model trained with reinforcement learning (GRPO) writes the SQL. **It is often wrong:** on our own test questions, the "
            "full-size model got 57% right in English and 40% in Hinglish. So read the query before you trust the answer."
        )
        database = gr.Radio(list(DATABASES), value="IPL cricket", label="Database")
        question = gr.Textbox(label="Question", placeholder="Wankhede Stadium mein kitne matches hue?", max_length=MAX_QUESTION_CHARS)
        ask = gr.Button("Ask", variant="primary")
        gr.Examples(EXAMPLES, [database, question])
        sql = gr.Code(label="SQL written by the model", language="sql", lines=3, wrap_lines=True)
        message = gr.Markdown()
        table = gr.Dataframe(label="Answer", interactive=False, visible=False)
        gr.Markdown(
            "The train bookings are made up. The cricket data comes from [Cricsheet](https://cricsheet.org), added up per player "
            "and innings, under the [Open Data Commons Attribution License](http://opendatacommons.org/licenses/by/1.0/)."
        )

        def show(name, text):
            query, note, result = answer(name, text, generate, count_tokens)
            return query, note, gr.update(value=result, visible=bool(result["headers"]))

        gr.on([ask.click, question.submit], show, [database, question], [sql, message, table], concurrency_limit=1)
    return app


if __name__ == "__main__":
    build_app(*load_model(model_file())).launch()
