import unittest

import torch

from rondo.memory import HASH_VERSION, HashedNgramMemory, hash_ngrams


class HashedNgramMemoryTests(unittest.TestCase):
    def test_hash_is_deterministic_and_versioned(self):
        tokens = torch.tensor([[11, 23, 37]])
        first = hash_ngrams(tokens, 97, 89)
        second = hash_ngrams(tokens, 97, 89)
        self.assertEqual(HASH_VERSION, 1)
        for left, right in zip(first, second):
            torch.testing.assert_close(left, right)
        self.assertEqual(first[2].tolist(), [[False, True, True]])
        self.assertEqual(first[3].tolist(), [[False, False, True]])
        expected_bigram = ((11 * 1_000_003 + 23) % 2_147_483_647) % 97
        expected_trigram = (((11 * 1_000_003 + 23) % 2_147_483_647) * 1_000_003 + 37) % 2_147_483_647 % 89
        self.assertEqual(first[0][0, 1].item(), expected_bigram)
        self.assertEqual(first[1][0, 2].item(), expected_trigram)

    def test_future_tokens_cannot_change_prefix(self):
        torch.manual_seed(1)
        model = HashedNgramMemory(8, 31, 37, memory_dim=4)
        x = torch.randn(2, 6, 8)
        tokens = torch.randint(0, 100, (2, 6))
        changed = tokens.clone()
        changed[:, 3:] = torch.randint(0, 100, (2, 3))
        torch.testing.assert_close(model(x, tokens)[:, :3], model(x, changed)[:, :3])

    def test_packed_documents_reset_ngram_context(self):
        torch.manual_seed(2)
        model = HashedNgramMemory(4, 17, 19, memory_dim=3)
        x = torch.randn(1, 5, 4)
        tokens = torch.tensor([[1, 2, 3, 4, 5]])
        starts = torch.tensor([[True, False, False, True, False]])
        packed = model(x, tokens, starts)
        isolated = model(x[:, 3:], tokens[:, 3:])
        torch.testing.assert_close(packed[:, 3:], isolated)
        torch.testing.assert_close(packed[:, 3], x[:, 3])
        self.assertFalse(torch.equal(packed[:, 4], x[:, 4]))
        ids = hash_ngrams(tokens, 17, 19, starts)
        self.assertEqual(ids[2][0, 3:].tolist(), [False, True])
        self.assertEqual(ids[3][0, 3:].tolist(), [False, False])

    def test_disable_and_empty_sequence(self):
        model = HashedNgramMemory(4, 8, 8, enabled=False)
        x = torch.randn(2, 3, 4)
        tokens = torch.ones(2, 3, dtype=torch.long)
        self.assertIs(model(x, tokens), x)
        self.assertEqual(model(torch.empty(2, 0, 4), torch.empty(2, 0, dtype=torch.long)).shape, (2, 0, 4))

    def test_invalid_shapes(self):
        model = HashedNgramMemory(4, 8, 8)
        with self.assertRaises(ValueError):
            model(torch.empty(1, 3, 4), torch.empty(1, 2, dtype=torch.long))
        with self.assertRaises(ValueError):
            model(torch.empty(1, 3, 4), torch.empty(1, 3, dtype=torch.long), torch.zeros(1, 3))


if __name__ == "__main__":
    unittest.main()
