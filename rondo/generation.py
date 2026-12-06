"""Full-context token generation for the local reference model."""

import torch


@torch.no_grad()
def generate(model, tokens, max_new_tokens, *, temperature=0.0):
    if tokens.ndim != 2 or tokens.shape[1] == 0:
        raise ValueError("tokens must have shape [batch, nonempty sequence]")
    if max_new_tokens < 0 or temperature < 0:
        raise ValueError("max_new_tokens and temperature must be nonnegative")
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            logits = model(tokens)[:, -1]
            if temperature == 0:
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                next_token = torch.multinomial(torch.softmax(logits / temperature, dim=-1), 1)
            tokens = torch.cat((tokens, next_token), dim=1)
        return tokens
    finally:
        model.train(was_training)
