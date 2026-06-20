"""
Minimal KIF (Knowledge Interchange Format) parser.

Reads .kif files containing S-expression assertions and returns them as
nested Python tuples. Designed to be simple now, extensible later toward
full CycL expressivity.

Syntax supported:
  (predicate arg1 arg2 ...)     ; assertion
  (pred (nested term) arg)      ; nested S-expressions
  ?Variable                     ; variable (preserved as string, for future use)
  "string literal"              ; quoted string
  ; comment to end of line

Each top-level S-expression becomes a nested tuple, e.g.:
  (isa FoodProduction Quantity)  ->  ('isa', 'FoodProduction', 'Quantity')
  (positiveInfluence (tileOutput Irrigation) FoodProduction)
    -> ('positiveInfluence', ('tileOutput', 'Irrigation'), 'FoodProduction')
"""

from pathlib import Path
from typing import Any, Union

# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

Expr = Union[str, tuple]   # an atom (str) or compound expression (tuple)


# ---------------------------------------------------------------------------
# Tokeniser
# ---------------------------------------------------------------------------

_LPAREN = "("
_RPAREN = ")"


def _tokenize(text: str) -> list[str]:
    """Return a flat list of tokens from KIF text.

    Tokens are: '(', ')', quoted-string values, and bare atoms.
    Comments (';' to end of line) are stripped.
    """
    tokens: list[str] = []
    i = 0
    n = len(text)

    while i < n:
        c = text[i]

        # Whitespace
        if c in " \t\r\n":
            i += 1

        # Line comment
        elif c == ";":
            while i < n and text[i] != "\n":
                i += 1

        # Parens
        elif c == "(":
            tokens.append(_LPAREN)
            i += 1
        elif c == ")":
            tokens.append(_RPAREN)
            i += 1

        # Quoted string — store the content (without quotes) as a single token.
        # We prefix with \x00 internally so we can distinguish it from a bare
        # atom at parse time if needed (currently treated identically).
        elif c == '"':
            i += 1
            buf: list[str] = []
            while i < n and text[i] != '"':
                if text[i] == "\\" and i + 1 < n:
                    i += 1
                    buf.append(text[i])
                else:
                    buf.append(text[i])
                i += 1
            if i < n:
                i += 1  # consume closing "
            tokens.append("".join(buf))

        # Bare atom (symbol, variable, number, etc.)
        else:
            j = i
            while j < n and text[j] not in " \t\r\n();\"":
                j += 1
            tokens.append(text[i:j])
            i = j

    return tokens


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def _parse_expr(tokens: list[str], pos: int) -> tuple[Expr, int]:
    """Parse one S-expression starting at *pos*.

    Returns ``(expr, new_pos)`` where *expr* is either a bare string (atom)
    or a tuple of sub-expressions (compound).
    """
    if pos >= len(tokens):
        raise SyntaxError("Unexpected end of KIF input")

    tok = tokens[pos]

    if tok == _RPAREN:
        raise SyntaxError(f"Unexpected ')' at token index {pos}")

    if tok == _LPAREN:
        items: list[Expr] = []
        pos += 1
        while pos < len(tokens) and tokens[pos] != _RPAREN:
            expr, pos = _parse_expr(tokens, pos)
            items.append(expr)
        if pos >= len(tokens):
            raise SyntaxError("Unmatched '(' — missing closing ')'")
        pos += 1  # consume ')'
        return tuple(items), pos

    # Bare atom or quoted string (already unwrapped by tokenizer)
    return tok, pos + 1


def parse_kif(text: str) -> list[Expr]:
    """Parse KIF source text and return a list of top-level expressions."""
    tokens = _tokenize(text)
    assertions: list[Expr] = []
    pos = 0
    while pos < len(tokens):
        expr, pos = _parse_expr(tokens, pos)
        assertions.append(expr)
    return assertions


# ---------------------------------------------------------------------------
# File / directory loaders
# ---------------------------------------------------------------------------


def load_kif(path: Union[str, Path]) -> list[Expr]:
    """Load and parse a single .kif file, returning its assertions."""
    text = Path(path).read_text(encoding="utf-8")
    return parse_kif(text)


def load_kif_dir(directory: Union[str, Path]) -> list[Expr]:
    """Load all .kif files from *directory* (sorted), returning combined assertions."""
    assertions: list[Expr] = []
    for kif_file in sorted(Path(directory).glob("*.kif")):
        assertions.extend(load_kif(kif_file))
    return assertions
