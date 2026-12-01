import asyncio
from types import SimpleNamespace
import unittest

import torch

from grpo_group import GROUP_SIZE, OPTIMIZER_STEPS, train_group


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.preferences = torch.nn.Parameter(torch.zeros(2))
        self.generation_config = SimpleNamespace(eos_token_id=None)

    def forward(self, input_ids, use_cache, logits_to_keep):
        return SimpleNamespace(logits=self.preferences.expand(1, logits_to_keep, 2))

    def generate(self, input_ids, attention_mask, generation_config):
        sample = torch.multinomial(self.preferences.softmax(dim=0), 1).view(1, 1)
        return torch.cat((input_ids, sample), dim=1)


class GroupTest(unittest.TestCase):
    def run_group(self, score):
        torch.manual_seed(20261125)
        policy = TinyPolicy()
        optimizer = torch.optim.SGD(policy.parameters(), lr=0.1)
        tokenizer = SimpleNamespace(pad_token_id=0, decode=lambda ids, **_: str(ids.item()))
        result, completions = asyncio.run(train_group(
            policy, optimizer, tokenizer, torch.tensor([[0]]), score, 1,
        ))
        return policy.preferences.detach(), result, completions

    def test_fresh_mixed_group_increases_the_verified_action_probability(self):
        async def score(completion):
            return {'reward': int(completion)}

        preferences, result, completions = self.run_group(score)
        self.assertEqual(len(completions), GROUP_SIZE)
        self.assertEqual(set(completions), {'0', '1'})
        self.assertEqual(result['optimizer_steps'], OPTIMIZER_STEPS)
        self.assertGreater(preferences.softmax(dim=0)[1].item(), 0.5)

    def test_runner_error_leaves_the_optimizer_and_policy_untouched(self):
        async def score(completion):
            return {'reward': None if completion == '1' else 0}

        preferences, result, _ = self.run_group(score)
        self.assertTrue(torch.equal(preferences, torch.zeros(2)))
        self.assertEqual(result['optimizer_steps'], 0)


if __name__ == '__main__':
    unittest.main()
