# LLMs 101 · Building a large language model from scratch

How does `GO BANANAS!` become six numbers?

| G | O | space | BANANA | S | ! |
|:--:|:--:|:--:|:--:|:--:|:--:|
| 71 | 79 | 32 | 259 | 83 | 33 |

In the first episode we build the tokenizer that produces those IDs. The series follows the parts of a language model one at a time, with a small Python example you can run and change in each episode.

[**Run episode 01 in Google Colab →**](https://colab.research.google.com/github/Sujar-Henry/llms-101/blob/main/01-tokenizer/tokenizer.ipynb)

## Episodes

| Episode | Build | Follow along |
| --- | --- | --- |
| 01 | [Build your own tokenizer](01-tokenizer/) | [Notebook](01-tokenizer/tokenizer.ipynb) · [Python](01-tokenizer/tokenizer.py) |

## Run the first episode

With Git and Python 3.8+ installed, run these commands in a terminal. The script uses only the Python standard library.

```sh
git clone https://github.com/Sujar-Henry/llms-101.git
cd llms-101
python3 01-tokenizer/tokenizer.py
```

The script prints every merge, the six IDs above, and the decoded text. You can also [read the notebook](01-tokenizer/tokenizer.ipynb) on GitHub or download it and run the cells in Jupyter. It contains the whole lesson in one file.

## Try one change

What happens if you stop training one merge earlier?

```sh
python3 01-tokenizer/tokenizer.py --vocab-size 259 "GO BANANAS!"
```

You get seven IDs. With room for just three merges, the tokenizer learns `BAN` and `ANA` as separate pieces. The fourth merge turns them into `BANANA`.

[See the four merges](01-tokenizer/README.md#four-merges) · [Run the tests](01-tokenizer/README.md#run-the-tests)
