"""Build the configured Rondo model with production FLA mixers."""

from rondo.memory import HashedNgramMemory
from rondo.model import RondoLM


def build_production_model(config):
    use_memory = config.get("ngram_memory", True)
    if type(use_memory) is not bool:
        raise ValueError("ngram_memory must be boolean")
    keys = ("vocab_size", "width", "n_heads", "loops", "context_length")
    if use_memory:
        keys += ("bigram_buckets", "trigram_buckets", "memory_dim")
    if any(type(config.get(key)) is not int or config[key] < 1 for key in keys):
        raise ValueError("all configuration dimensions must be positive integers")
    width, heads = config["width"], config["n_heads"]
    if width % heads or (width // heads) % 2:
        raise ValueError("width must divide evenly into heads with even head width")

    from rondo.fla_gdn import FLAGDN

    return RondoLM(
        config["vocab_size"], width, heads, loops=config["loops"],
        gdn_modules=[FLAGDN(width, heads) for _ in range(6)],
        memory=(HashedNgramMemory(width, config["bigram_buckets"], config["trigram_buckets"],
                                   config["memory_dim"]) if use_memory else None),
        ffn_hidden=config.get("ffn_hidden"),
        loop_balance=config.get("loop_balance", False),
        loop_mode=config.get("loop_mode", "add"),
    )
