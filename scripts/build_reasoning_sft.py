"""Build disjoint Spanish or English arithmetic families with exact integer traces."""

import argparse
import json
from operator import add, floordiv, mul, sub
from pathlib import Path
import random

from rondo.chat import encode_conversation
from scripts.acquire_spanish import training_tokenizer
from scripts.eval_stages import PROMPTS, PROMPTS_EN, SUFFIX_EN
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


FAMILIES_EN = {
    "train": [
        ("inventory", "A warehouse has {} boxes.", "Workers add", "Workers ship", "boxes"),
        ("shopping", "I have {} dollars.", "I earn", "I spend", "dollars"),
        ("sharing", "The club has {} tokens.", "It receives", "It gives away", "tokens"),
        ("percentage", "A fund has {} euros.", "We deposit", "We withdraw", "euros"),
        ("units", "A tank holds {} liters.", "We add", "We drain", "liters"),
        ("product", "There are {} crates of {} bottles each.", "We add", "We break", "bottles"),
    ],
    "validation": [
        ("library", "A library has {} books.", "Readers return", "Readers borrow", "books"),
        ("orchard", "An orchard has {} trees.", "Workers plant", "Workers remove", "trees"),
        ("nursery", "A nursery has {} trays of {} plants each.", "We grow", "We sell", "plants"),
    ],
    "test": [
        ("shelter", "A shelter houses {} cats.", "Staff rescue", "Families adopt", "cats"),
        ("stadium", "A stadium has {} spectators.", "Staff admit", "Staff escort out", "spectators"),
        ("farm", "A farm has {} pens with {} hens each.", "We buy", "We sell", "hens"),
    ],
    "grpo": [("bakery", "A bakery has {} rolls.", "We bake", "We sell", "rolls")],
    "grpo-validation": [("garden", "A garden has {} roses.", "We plant", "We cut", "roses")],
}


def run(steps):
    """Evaluate (left, op, right) steps; None stands for the previous result."""
    trace, value = [], None
    for left, op, right in steps:
        left, right = (value if x is None else x for x in (left, right))
        value = OPS[op](left, right)
        trace.append(f"{left} {op} {right} = {value}")
    return trace, value


def expression(rng, lang="es"):
    a, b, c, q = rng.randint(2, 199), rng.randint(2, 99), rng.randint(2, 12), rng.randint(2, 40)
    kind = rng.randrange(8)
    if kind == 7:
        pct, n = rng.choice([10, 20, 25, 50, 75]), 20 * rng.randint(1, 50)
        text = f"{pct}% of {n}" if lang == "en" else f"el {pct} % de {n}"
        return text, [f"{n} * {pct / 100:g} = {n * pct // 100}"], n * pct // 100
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


def story(template, steps, rng, lang="es"):
    en = lang == "en"
    family, start, add_verb, remove_verb, unit = template
    if start.count("{}") == 2:
        rows, per_row = rng.randint(2, 30), rng.randint(2, 40)
        text, (trace, value) = [start.format(rows, per_row)], run([(rows, "*", per_row)])
    else:
        value = rng.randint(5, 999)
        text, trace = [start.format(value)], []
    final = f"¿Cuánt{'as' if unit in FEMININE else 'os'} {unit} hay al final?"
    if en:
        final = f"How many {unit} are there at the end?"
    while len(trace) < steps:
        before, last = value, len(trace) == steps - 1
        divisors = [d for d in range(2, 13) if value % d == 0]
        pcts = [p for p in (10, 20, 25, 50, 75) if value * p % 100 == 0]
        if last and family in ("reparto", "sharing") and divisors:
            groups = rng.choice(divisors)
            text.append(f"The tokens are split equally among {groups} members." if en else f"Se reparten por igual entre {groups} socios.")
            final = "How many tokens does each member get?" if en else "¿Cuántas fichas recibe cada socio?"
            op, value = f"/ {groups}", value // groups
        elif last and family in ("porcentaje", "percentage") and pcts:
            pct = rng.choice(pcts)
            final = f"How many euros is {pct}% of the balance?" if en else f"¿Cuántos euros son el {pct} % del saldo?"
            op, value = f"* {pct / 100:g}", value * pct // 100
        elif last and family in ("unidades", "units"):
            final = "How many milliliters are there at the end?" if en else "¿Cuántos mililitros hay al final?"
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


def problem(split, rng, lang="es"):
    en = lang == "en"
    if split == "train" and rng.random() < CALC_SHARE:
        family, (text, trace, value) = ("calculation" if en else "calculo"), expression(rng, lang)
        prompt = f"Calculate {text}." if en else f"Calcula {text}."
    else:
        template = rng.choice((FAMILIES_EN if en else FAMILIES)[split])
        family, (prompt, trace, value) = template[0], story(template, rng.randint(1, 6), rng, lang)
    if rng.randrange(2):
        prompt += SUFFIX_EN if en else SUFFIX
    return {"family": family, "answer": value, "messages": [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": "\n".join([*trace, f"Answer: {value}" if en else f"Respuesta: {value}"])}]}


def generate(tokenizer, counts, seed, lang="es"):
    suffix, panel = (SUFFIX_EN, PROMPTS_EN) if lang == "en" else (SUFFIX, PROMPTS)
    rng = random.Random(seed)
    # Compare without the optional instruction so fixed evaluation questions never leak.
    seen = {row["prompt"].removesuffix(suffix) for row in read_examples(panel)}
    for split, count in counts.items():
        for _ in range(count):
            for attempt in range(100):
                row = problem(split, rng, lang)
                prompt = row["messages"][0]["content"].removesuffix(suffix)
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
    p.add_argument("--lang", choices=("es", "en"), default="es")
    p.add_argument("--grpo-train", type=int, default=0)
    args = p.parse_args()
    if min(args.train, args.holdout) < 1:
        p.error("positive split sizes required")
    counts = {"train": args.train, "validation": args.holdout, "test": args.holdout}
    if args.grpo_train:
        if args.lang != "en" or args.grpo_train < 1:
            p.error("--grpo-train requires English and a positive size")
        counts.update({"grpo": args.grpo_train, "grpo-validation": 8})
    rows = generate(training_tokenizer(), counts, args.seed, args.lang)
    args.output.mkdir(parents=True, exist_ok=False)
    for split, count in counts.items():
        with (args.output / f"{split}.jsonl").open("x", encoding="utf-8", newline="\n") as out:
            for _ in range(count):
                _, row = next(rows)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
