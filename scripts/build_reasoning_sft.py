"""Build disjoint Spanish arithmetic families with exact integer traces."""

import argparse
import json
from pathlib import Path
import random

from rondo.chat import encode_conversation
from scripts.acquire_spanish import training_tokenizer
from scripts.eval_stages import PROMPTS
from scripts.sft import read_examples

# Each scenario has its own opening, update verbs, unit and final question.
FAMILIES = {
    "train": [
        ("inventario", "En el almacén hay {} cajas.", "Llegan", "Salen", "cajas"),
        ("compras", "Tengo {} pesos.", "Cobro", "Gasto", "pesos"),
        ("reparto", "El club tiene {} fichas.", "Recibe", "Entrega", "fichas"),
        ("porcentaje", "El fondo tiene {} euros.", "Ingresan", "Retiran", "euros"),
        ("unidades", "El tanque contiene {} litros.", "Entran", "Salen", "litros"),
    ],
    "validation": [
        ("biblioteca", "La sala guarda {} libros.", "Devuelven", "Prestan", "libros"),
        ("huerto", "En el huerto crecen {} árboles.", "Plantan", "Talan", "árboles"),
    ],
    "test": [
        ("refugio", "El refugio alberga {} gatos.", "Rescatan", "Adoptan", "gatos"),
        ("estadio", "En el estadio hay {} personas.", "Entran", "Salen", "personas"),
    ],
}


def problem(template, steps, rng):
    family, start, add, remove, unit = template
    value = rng.randint(5, 150) * 10
    story, trace = [start.format(value)], []
    final = f"¿Cuánt{'as' if unit in ('cajas', 'fichas', 'personas') else 'os'} {unit} quedan?"
    for i in range(steps):
        before = value
        if i == steps - 1 and family == "reparto":
            groups = rng.choice([2, 5, 10])
            story.append(f"Se reparten por igual entre {groups} socios.")
            final = "¿Cuántas fichas recibe cada socio?"
            op, value = f"/ {groups}", value // groups
        elif i == steps - 1 and family == "porcentaje":
            pct = rng.choice([10, 20, 30, 50])
            final = f"¿Cuántos euros son el {pct} % del saldo?"
            op, value = f"* 0.{pct // 10}", value * pct // 100
        elif i == steps - 1 and family == "unidades":
            final = "¿Cuántos mililitros hay al final?"
            op, value = "* 1000", value * 1000
        else:
            change = rng.randint(1, 40) * 10
            if change < value and rng.randrange(2):
                change = -change
            story.append(f"{add if change > 0 else remove} {abs(change)} {unit}.")
            op = f"{'+' if change > 0 else '-'} {abs(change)}"
            value += change
        trace.append(f"{before} {op} = {value}")
    return {"family": family, "answer": value, "messages": [
        {"role": "user", "content": " ".join([*story, final])},
        {"role": "assistant", "content": "\n".join([*trace, f"Respuesta: {value}"])}]}


def generate(tokenizer, counts, seed):
    rng = random.Random(seed)
    seen = {row["prompt"] for row in read_examples(PROMPTS)}
    for split, count in counts.items():
        for _ in range(count):
            for attempt in range(100):
                row = problem(rng.choice(FAMILIES[split]), rng.randint(1, 6), rng)
                prompt = row["messages"][0]["content"]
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
