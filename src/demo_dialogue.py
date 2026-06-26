"""Γρήγορη μη-διαδραστική επίδειξη του διαλόγου με έναν επιλεγμένο αναλυτή."""
import sys
from dialogue import load_parser, dispatch
from world import World
from parser import ParseError, AmbiguityError


def demo(parser_name: str, commands: list[str]):
    print(f"=== Dialogue demo using parser: {parser_name} ===\n")

    parse = load_parser(parser_name)
    world = World()
    for cmd_text in commands:
        print(f">>> {cmd_text}")
        try:
            cmd = parse(cmd_text, world)
            print(f"    parsed: intent={cmd.intent}  args={cmd.args}")
            r = dispatch(cmd, world)

            print(f"    {r.message}")
            for w in r.warnings:
                print(f"    ! {w}")
        except AmbiguityError as e:
            print(f"    ambiguous: {e}  candidates={e.candidates}")
        except ParseError as e:
            print(f"    error: {e}")
        print()


if __name__ == "__main__":
    parser_name = sys.argv[1] if len(sys.argv) > 1 else "hf"
    
    commands = [
        "i wanna go to the forest",
        "please chop down the oak tree",
        "chop the pine",
        "head over to the base",
        "craft me some planks",
        "make a stick",
        "build a wooden axe",
        "go back to the woods",
        "knock down a tree",
        "what stuff am i carrying",
    ]
    demo(parser_name, commands)
