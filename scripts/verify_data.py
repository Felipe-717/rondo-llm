"""Validate the local tokenized dataset manifest and shards."""

import argparse

from rondo.data import validate_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="directory containing manifest.json")
    args = parser.parse_args()
    manifest = validate_dataset(args.dataset)
    for split, info in manifest["splits"].items():
        print(f"{split}: documents={info['documents']} tokens={info['tokens']}")
    print("manifest and shards verified")


if __name__ == "__main__":
    main()
