import argparse
import torch
import os
import sys
try:
    import Logger
    import Utils
    import Constants
except:
    sys.path.insert(0,"..")
    import Logger
    import Utils
    import Constants
log = Logger.Logger(writesLog=False, verbose_level=1, prints_thread_id=False)

def arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("input_path", type=str, help="Path to input .pt file")
    parser.add_argument("output_path", type=str, help="Path to save modified file")
    parser.add_argument("value", type=str, help="New value for the field")
    parser.add_argument(
        "field",
        type=str,
        nargs="+",
        help="Field path (space-separated keys for nested access)"
    )

def parse(parser: argparse.ArgumentParser) -> argparse.Namespace:
    args = parser.parse_args()
    if not os.path.isfile(args.input_path):
        log.error(f"The provided input file does not exist.", 1)
    return args

def parse_value(value_str):
    """
    Try to interpret the value as int, float, bool, or fallback to string.
    """
    for cast in (int, float):
        try:
            return cast(value_str)
        except ValueError:
            pass

    if value_str.lower() in ("true", "false"):
        return value_str.lower() == "true"

    return value_str

def set_nested_field(d, keys, value):
    """
    Recursively descend into dict using keys[:-1],
    then set keys[-1] = value.
    """
    if not keys:
        raise KeyError("Empty key path")
    key = keys[0]
    if key not in d:
        raise KeyError(f"Key '{key}' not found")
    if len(keys) == 1:
        d[key] = value
        return
    if not isinstance(d[key], dict):
        raise TypeError(f"Key '{key}' does not map to a dict")
    set_nested_field(d[key], keys[1:], value)

def main() -> None:
    # Main variables initialization
    global log
    parser = argparse.ArgumentParser()
    arguments(parser)
    args = parse(parser)

    checkpoint = torch.load(args.input_path, map_location="cpu")

    try:
        new_value = parse_value(args.value)
        set_nested_field(checkpoint, args.field, new_value)
    except KeyError as e:
        log.error(f"Top-level keys: {list(checkpoint.keys())}", 1, e)
    torch.save(checkpoint, args.output_path)
    log.info(f"Updated field path '{' -> '.join(args.field)}' with new value '{new_value}' and saved to {args.output_path}")

if __name__ == "__main__":
    main()