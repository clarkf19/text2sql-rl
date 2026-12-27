---
title: Ask a database in English or Hinglish
emoji: 🏏
colorFrom: indigo
colorTo: yellow
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: demo/app.py
license: apache-2.0
models: [clarkfern/text2sql-grpo-hinglish-1.5b-GGUF]
datasets: [clarkfern/text2sql-hinglish-eval]
short_description: A small model writes SQL from English or Hinglish
---

Type a question, and a 1.5B model trained with reinforcement learning writes a SQLite query and runs it, read-only. It is often wrong; the
[model page](https://huggingface.co/clarkfern/text2sql-grpo-hinglish-1.5b-GGUF) has its scores.

It runs on a free CPU, so an answer can take a while.

The cricket data comes from [Cricsheet](https://cricsheet.org), added up per player and innings, under the
[Open Data Commons Attribution License 1.0](http://opendatacommons.org/licenses/by/1.0/). The train bookings are invented.
