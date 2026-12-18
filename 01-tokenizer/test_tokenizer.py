import unittest

from tokenizer import EXAMPLES, TEXT, decode, encode, merge, train


class TokenizerTests(unittest.TestCase):
    def test_reel(self):
        rules, vocab = train(EXAMPLES)
        self.assertEqual([count for _, _, count in rules], [7, 3, 3, 2])
        self.assertEqual([vocab[i] for i in range(256, 260)], [b"AN", b"BAN", b"ANA", b"BANANA"])
        self.assertEqual(encode(TEXT, rules), [71, 79, 32, 259, 83, 33])

    def test_each_step(self):
        stages = [
            [66, 65, 78, 65, 78, 65],
            [66, 256, 256, 65],
            [257, 256, 65],
            [257, 258],
            [259],
        ]
        for size, expected in enumerate(stages, 256):
            with self.subTest(size=size):
                rules, vocab = train(EXAMPLES, size)
                self.assertEqual(encode("BANANA", rules), expected)
                self.assertEqual(decode(expected, vocab), "BANANA")

    def test_overlapping_pairs(self):
        self.assertEqual(merge([65] * 5, (65, 65), 256), [256, 256, 65])

    def test_never_join_separate_examples(self):
        rules, vocab = train(["A", "B", "", "A"], 300)
        self.assertEqual(rules, [])
        self.assertEqual(len(vocab), 256)

    def test_first_seen_pair_wins_a_tie(self):
        rules, vocab = train(["XY", "AB"], 257)
        self.assertEqual(vocab[256], b"XY")
        self.assertEqual(encode("ABABXY", rules), [65, 66, 65, 66, 256])

    def test_round_trip(self):
        rules, vocab = train(EXAMPLES)
        for text in ("", "  ", "banana", "BANANA\nBANANA", "café 🍌", "東京", "e\u0301"):
            with self.subTest(text=text):
                self.assertEqual(decode(encode(text, rules), vocab), text)

    def test_invalid_vocab_size(self):
        with self.assertRaises(ValueError):
            train(EXAMPLES, 255)


if __name__ == "__main__":
    unittest.main()
