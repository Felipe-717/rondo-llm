"""Build disjoint Spanish arithmetic families with exact integer traces."""

import argparse
import json
from operator import add, floordiv, mul, sub
from pathlib import Path
import random

from rondo.chat import encode_conversation
from scripts.acquire_spanish import training_tokenizer
from scripts.eval_stages import PROMPTS
from scripts.sft import read_examples

SUFFIX = " Termina con «Respuesta:» y el número."
FEMININE = {"cajas", "fichas", "personas", "botellas", "plantas", "gallinas"}
OPS = {"+": add, "-": sub, "*": mul, "/": floordiv}
# Share of train rows that are bare expressions ("Calcula ..."); the rest are stories.
CALC_SHARE = 0.3

# Each scenario has its own opening, update verbs, unit and final question.
# Openings with two slots start with a multiplication (rows of items).
FAMILIES = {
    "train": [
        ("inventario", "En el almacén hay {} cajas.", "Llegan", "Salen", "cajas"),
        ("compras", "Tengo {} pesos.", "Cobro", "Gasto", "pesos"),
        ("reparto", "El club tiene {} fichas.", "Recibe", "Entrega", "fichas"),
        ("porcentaje", "El fondo tiene {} euros.", "Ingresan", "Retiran", "euros"),
        ("unidades", "El tanque contiene {} litros.", "Entran", "Salen", "litros"),
        ("producto", "Hay {} cajas con {} botellas cada una.", "Llegan", "Se rompen", "botellas"),
    ],
    "validation": [
        ("biblioteca", "La sala guarda {} libros.", "Devuelven", "Prestan", "libros"),
        ("huerto", "En el huerto crecen {} árboles.", "Plantan", "Talan", "árboles"),
        ("vivero", "El vivero tiene {} bandejas de {} plantas.", "Siembran", "Venden", "plantas"),
    ],
    "test": [
        ("refugio", "El refugio alberga {} gatos.", "Rescatan", "Adoptan", "gatos"),
        ("estadio", "En el estadio hay {} personas.", "Entran", "Salen", "personas"),
        ("granja", "La granja tiene {} corrales con {} gallinas.", "Compran", "Venden", "gallinas"),
    ],
}


def run(steps):
    """Evaluate (left, op, right) steps; None stands for the previous result."""
    trace, value = [], None
    for left, op, right in steps:
        left, right = (value if x is None else x for x in (left, right))
        value = OPS[op](left, right)
        trace.append(f"{left} {op} {right} = {value}")
    return trace, value


def expression(rng):
    a, b, c, q = rng.randint(2, 199), rng.randint(2, 99), rng.randint(2, 12), rng.randint(2, 40)
    kind = rng.randrange(8)
    if kind == 7:
        pct, n = rng.choice([10, 20, 25, 50, 75]), 20 * rng.randint(1, 50)
        return f"el {pct} % de {n}", [f"{n} * {pct / 100:g} = {n * pct // 100}"], n * pct // 100
    text, steps = [
        (f"{a} + {b}", [(a, "+", b)]),
        (f"{a + b} - {b}", [(a + b, "-", b)]),
        (f"{a} × {q}", [(a, "*", q)]),
        (f"{q * c} ÷ {c}", [(q * c, "/", c)]),
        (f"({a} + {b}) × {c}", [(a, "+", b), (None, "*", c)]),
        (f"({q * c + b} - {b}) ÷ {c}", [(q * c + b, "-", b), (None, "/", c)]),
        (f"{b * c + a} - {b} × {c}", [(b, "*", c), (b * c + a, "-", None)]),
    ][kind]
    return text, *run(steps)


def story(template, steps, rng):
    family, start, add_verb, remove_verb, unit = template
    if start.count("{}") == 2:
        rows, per_row = rng.randint(2, 30), rng.randint(2, 40)
        text, (trace, value) = [start.format(rows, per_row)], run([(rows, "*", per_row)])
    else:
        value = rng.randint(5, 999)
        text, trace = [start.format(value)], []
    final = f"¿Cuánt{'as' if unit in FEMININE else 'os'} {unit} hay al final?"
    while len(trace) < steps:
        before, last = value, len(trace) == steps - 1
        divisors = [d for d in range(2, 13) if value % d == 0]
        pcts = [p for p in (10, 20, 25, 50, 75) if value * p % 100 == 0]
        if last and family == "reparto" and divisors:
            groups = rng.choice(divisors)
            text.append(f"Se reparten por igual entre {groups} socios.")
            final = "¿Cuántas fichas recibe cada socio?"
            op, value = f"/ {groups}", value // groups
        elif last and family == "porcentaje" and pcts:
            pct = rng.choice(pcts)
            final = f"¿Cuántos euros son el {pct} % del saldo?"
            op, value = f"* {pct / 100:g}", value * pct // 100
        elif last and family == "unidades":
            final = "¿Cuántos mililitros hay al final?"
            op, value = "* 1000", value * 1000
        else:
            change = rng.randint(1, 300)
            if change < value and rng.randrange(2):
                change = -change
            text.append(f"{add_verb if change > 0 else remove_verb} {abs(change)} {unit}.")
            op = f"{'+' if change > 0 else '-'} {abs(change)}"
            value += change
        trace.append(f"{before} {op} = {value}")
    return " ".join([*text, final]), trace, value


def problem(split, rng):
    if split == "train" and rng.random() < CALC_SHARE:
        family, (text, trace, value) = "calculo", expression(rng)
        prompt = f"Calcula {text}."
    else:
        template = rng.choice(FAMILIES[split])
        family, (prompt, trace, value) = template[0], story(template, rng.randint(1, 6), rng)
    if rng.randrange(2):
        prompt += SUFFIX
    return {"family": family, "answer": value, "messages": [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": "\n".join([*trace, f"Respuesta: {value}"])}]}


def generate(tokenizer, counts, seed):
    rng = random.Random(seed)
    # Compare without the optional instruction so fixed evaluation questions never leak.
    seen = {row["prompt"].removesuffix(SUFFIX) for row in read_examples(PROMPTS)}
    for split, count in counts.items():
        for _ in range(count):
            for attempt in range(100):
                row = problem(split, rng)
                prompt = row["messages"][0]["content"].removesuffix(SUFFIX)
                if prompt in seen:
                    continue
                encoded = encode_conversation(tokenizer, row["messages"], 513)
                if encoded and len(encoded[0]) <= 512:
                    seen.add(prompt)
                    yield split, row
                    break
            else:
                raise ValueError("cannot generate enough unique examples within 512 tokens")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--train", type=int, default=3000)
    p.add_argument("--holdout", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if min(args.train, args.holdout) < 1:
        p.error("positive split sizes required")
    counts = {"train": args.train, "validation": args.holdout, "test": args.holdout}
    rows = generate(training_tokenizer(), counts, args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    for split, count in counts.items():
        with (args.output / f"{split}.jsonl").open("x", encoding="utf-8", newline="\n") as out:
            for _ in range(count):
                _, row = next(rows)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
