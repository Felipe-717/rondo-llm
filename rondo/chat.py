"""ChatML encoding with assistant-only next-token targets."""

IM_START = 1
IM_END = 2
ROLES = {"system", "user", "assistant"}


def _validate(messages):
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    for message in messages:
        if (not isinstance(message, dict) or message.get("role") not in ROLES
                or not isinstance(message.get("content"), str) or not message["content"].strip()):
            raise ValueError("each message needs a valid role and non-empty content")


def _encode(tokenizer, text):
    return list(tokenizer.encode(text, add_special_tokens=False))


def encode_conversation(tokenizer, messages, max_len):
    _validate(messages)
    if type(max_len) is not int or max_len < 1:
        raise ValueError("max_len must be a positive integer")
    ids, labels = [], []
    for message in messages:
        header = [IM_START] + _encode(tokenizer, message["role"] + "\n")
        content = _encode(tokenizer, message["content"])
        end = [IM_END]
        tail = _encode(tokenizer, "\n")
        ids.extend(header + content + end + tail)
        labels.extend([-100] * len(header))
        labels.extend(content + end if message["role"] == "assistant" else [-100] * (len(content) + 1))
        labels.extend([-100] * len(tail))
    ids, labels = ids[:max_len], labels[:max_len]
    if all(label == -100 for label in labels):
        return None
    return ids, labels


def encode_prompt(tokenizer, messages):
    _validate(messages)
    ids = []
    for message in messages:
        ids.extend([IM_START] + _encode(tokenizer, message["role"] + "\n")
                   + _encode(tokenizer, message["content"]) + [IM_END] + _encode(tokenizer, "\n"))
    return ids + [IM_START] + _encode(tokenizer, "assistant\n")
