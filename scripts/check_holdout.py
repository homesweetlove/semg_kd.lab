"""Local ID overlap check for the six-family study. Never prints IDs."""
import argparse
import json
from pathlib import Path

PROTOCOL = Path(__file__).resolve().parents[1] / "results/six-family/protocol.json"


def unique_ids(lines):
    people = set()
    for line in lines:
        if not isinstance(line, str) or not line.strip().isascii() or not line.strip().isdecimal():
            raise ValueError("Expected one numeric study ID per line")
        key = line.strip().lstrip("0") or "0"
        if key in people:
            raise ValueError("Duplicate participant ID")
        people.add(key)
    if not people:
        raise ValueError("Empty participant list")
    return people


def check(development, candidates, expected):
    reference = unique_ids(development)
    if len(reference) != 30:
        raise ValueError("Expected 30 development participants")
    sample = unique_ids(candidates)
    if reference & sample:
        raise ValueError("At least one ID was used during development")
    if len(sample) != expected:
        raise ValueError("Participant count differs from the planned count")
    return len(sample)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", type=Path, help="Private local text file, one study ID per line")
    parser.add_argument("--expected", type=int, required=True, help="Planned number of participants")
    args = parser.parse_args()
    try:
        config = json.loads(PROTOCOL.read_text(encoding="utf-8"))["configuration"]
        candidates = args.ids.read_text(encoding="utf-8-sig").splitlines()
        count = check(config["source_people"], candidates, args.expected)
    except (OSError, UnicodeError, KeyError, TypeError, json.JSONDecodeError):
        parser.error("Cannot read the protocol or ID file")
    except ValueError as error:
        parser.error(str(error))
    print(f"{count} distinct IDs, no match with the 30 development IDs. ID check only.")


if __name__ == "__main__":
    main()
