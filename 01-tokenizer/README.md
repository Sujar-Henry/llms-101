[← LLMs 101](../README.md)

# Episode 01 · Build your own tokenizer

[Run in Colab](https://colab.research.google.com/github/Sujar-Henry/llms-101/blob/main/01-tokenizer/tokenizer.ipynb) · [Follow along in the notebook](tokenizer.ipynb) · [Read the Python code](tokenizer.py)

Byte pair encoding (BPE) learns which neighboring pieces of text to group together. Here we start with UTF-8 bytes. Each byte already has a number from 0 to 255, so the first ID we can give a new token is 256.

## Four merges

Train on four examples, keeping the repeated word. It changes the counts.

```python
["BANANA", "BANDANA", "CAN", "BANANA"]
```

Count adjacent pairs within each example. Each copy of `BANANA` has two `AN` pairs. `BANDANA` has two more, and `CAN` adds one. That makes seven occurrences, so `AN` wins the first round.

| New ID | Pair | Count across the examples | How BANANA splits after the merge |
| --- | --- | ---: | --- |
| 256 | `A` + `N` | 7 | `B` · `AN` · `AN` · `A` |
| 257 | `B` + `AN` | 3 | `BAN` · `AN` · `A` |
| 258 | `AN` + `A` | 3 | `BAN` · `ANA` |
| 259 | `BAN` + `ANA` | 2 | `BANANA` |

Recount after every round. In round two, `B` + `AN` and `AN` + `A` tie. This implementation picks the pair that appeared first. Replacing pairs goes left to right, using each input token at most once per round.

## Encode a new sentence

Run this in Python from the `01-tokenizer` folder.

```python
from tokenizer import EXAMPLES, train, encode, decode

rules, vocab = train(EXAMPLES, vocab_size=260)
ids = encode("GO BANANAS!", rules)
print(ids)                 # [71, 79, 32, 259, 83, 33]
print(decode(ids, vocab))  # GO BANANAS!
```

Encoding reuses the four rules in the order they were learned. The space keeps its byte ID, 32. The six letters in `BANANA` collapse into one token, 259. That ID belongs to this particular vocabulary. Different training examples can give the same number a different meaning.

Try `"BANANA 🍌"`. The emoji takes several bytes. Joining all the bytes before decoding lets us recover it exactly.

## Run the tests

From the repository root, run the following command.

```sh
python3 -m unittest discover -s 01-tokenizer -v
```

The tests check the exact example from the video, every merge stage, ties, overlapping pairs, training boundaries, Unicode, and the minimum vocabulary size.
