"""Train a tiny byte-pair tokenizer and replay the example from LLMs 101."""

from collections import Counter

EXAMPLES = ["BANANA", "BANDANA", "CAN", "BANANA"]
TEXT = "GO BANANAS!"


def merge(ids, pair, new_id):
    """Replace every non-overlapping occurrence of a pair from left to right."""
    result = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            result.append(new_id)
            i += 2
        else:
            result.append(ids[i])
            i += 1
    return result


def train(examples, vocab_size=260):
    """Learn rules in order. Each example has its own pair boundaries."""
    if vocab_size < 256:
        raise ValueError("The byte vocabulary needs at least 256 entries.")

    rows = [list(text.encode("utf-8")) for text in examples]
    vocab = {i: bytes([i]) for i in range(256)}
    rules = []

    for new_id in range(256, vocab_size):
        counts = Counter()
        for row in rows:
            counts.update(zip(row, row[1:]))
        if not counts:
            break

        # Counter breaks ties by first appearance in the examples.
        pair, count = counts.most_common(1)[0]
        left, right = pair
        vocab[new_id] = vocab[left] + vocab[right]
        rules.append((pair, new_id, count))
        rows = [merge(row, pair, new_id) for row in rows]

    return rules, vocab


def encode(text, rules):
    """Apply the learned rules in training order, even for brand-new text."""
    ids = list(text.encode("utf-8"))
    for pair, new_id, _ in rules:
        ids = merge(ids, pair, new_id)
    return ids


def decode(ids, vocab):
    """Join bytes before decoding because one character can span several IDs."""
    return b"".join(vocab[i] for i in ids).decode("utf-8")


def demo(text=TEXT, vocab_size=260):
    rules, vocab = train(EXAMPLES, vocab_size)
    print("Training on", EXAMPLES)
    for (left, right), new_id, count in rules:
        print(f"{new_id}  {vocab[left]!r} + {vocab[right]!r} -> {vocab[new_id]!r}  ({count} pairs)")

    ids = encode(text, rules)
    print("Bytes ", list(text.encode("utf-8")))
    print("Pieces", [vocab[i] for i in ids])
    print("IDs   ", ids)
    print("Text  ", decode(ids, vocab))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="?", default=TEXT, help="text to encode")
    parser.add_argument("--vocab-size", type=int, default=260, help="target size, minimum 256")
    args = parser.parse_args()
    if args.vocab_size < 256:
        parser.error("--vocab-size must be at least 256")
    demo(args.text, args.vocab_size)
