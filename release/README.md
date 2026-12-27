# Hugging Face pages (step 33)

Public since 27 December 2026, under Clark's account; both partners agreed:

- [The model](https://huggingface.co/clarkfern/text2sql-grpo-hinglish-1.5b-GGUF): GRPO with Hinglish training questions, 4 bits
- [Our 119 test questions](https://huggingface.co/datasets/clarkfern/text2sql-hinglish-eval), in English and Hinglish, with both databases

To change a page, edit `model_card.md` or `dataset_card.md` and run `publish.py`.

- **The demo is a recorded video, not hosted** (step 34). Hugging Face only hosts Gradio demos for PRO accounts. `space_card.md` and
  `publish.py --space` are ready for that.
- The 500 Hinglish Spider questions are left out: Spider has its own licence (CC BY-SA 4.0).
- Don't list the test questions under `datasets:` in the model card. Hugging Face would show the model as trained on them.
