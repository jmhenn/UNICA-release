"""Exact rational expressions: a small parser and evaluation on a line.

DE matrices come as text (Mathematica InputForm or Python/sympy syntax).  They are parsed
once into a tree and then evaluated with exact arithmetic in an environment that maps every
symbol either to a rational number or to a rational function of the line parameter t.
This avoids general computer algebra: restricting a multivariate matrix to a line is one
evaluation pass per entry.

Accepted syntax: integers, symbols, + - * / and powers (^ or **) with integer exponents,
parentheses, lists {..} or [..], rules  lhs -> rhs, juxtaposition as multiplication.
Function calls (Sqrt[..], Log[..]) are parsed but cannot be evaluated: a DE with algebraic
letters must be rationalised first.
"""
from __future__ import annotations

import re
from fractions import Fraction

import flint
from flint import fmpq, fmpq_poly

__all__ = ["Rat", "parse", "parse_file_text", "evaluate", "symbols", "ExprError", "ZeroDenominator",
           "to_fmpq"]


class ExprError(ValueError):
    pass


class ZeroDenominator(ExprError, ZeroDivisionError):
    """A denominator is zero for the given values of the symbols."""


def to_fmpq(x) -> fmpq:
    if isinstance(x, fmpq):
        return x
    if isinstance(x, int):
        return fmpq(x)
    if isinstance(x, Fraction):
        return fmpq(x.numerator, x.denominator)
    if isinstance(x, str):
        v = evaluate(parse(x), {})
        if isinstance(v, Rat):
            raise ExprError(f"not a number: {x}")
        return v
    raise ExprError(f"cannot convert {x!r} to a rational number")


class Rat:
    """Reduced rational function num/den in one variable over Q (den monic)."""
    __slots__ = ("num", "den")

    def __init__(self, num: fmpq_poly, den: fmpq_poly | None = None, reduce: bool = True):
        if den is None:
            self.num, self.den = num, fmpq_poly([1])
            return
        if den.is_zero():
            raise ZeroDivisionError("rational function with zero denominator")
        if reduce:
            g = num.gcd(den)
            if g.degree() > 0:
                num, den = num // g, den // g
            lc = den.leading_coefficient()
            if lc != 1:
                num, den = num / lc, den / lc
        self.num, self.den = num, den

    @staticmethod
    def t() -> "Rat":
        return Rat(fmpq_poly([0, 1]))

    @staticmethod
    def const(c) -> "Rat":
        return Rat(fmpq_poly([to_fmpq(c)]))

    def is_zero(self) -> bool:
        return self.num.is_zero()

    def __add__(self, o):
        if not isinstance(o, Rat):
            return Rat(self.num + self.den * o, self.den, reduce=False)
        if self.den == o.den:
            return Rat(self.num + o.num, self.den)
        g = self.den.gcd(o.den)
        if g.degree() > 0:
            a, b = self.den // g, o.den // g
            return Rat(self.num * b + o.num * a, a * o.den)
        return Rat(self.num * o.den + o.num * self.den, self.den * o.den, reduce=False)

    __radd__ = __add__

    def __neg__(self):
        return Rat(-self.num, self.den, reduce=False)

    def __sub__(self, o):
        return self + (-o)

    def __rsub__(self, o):
        return (-self) + o

    def __mul__(self, o):
        if not isinstance(o, Rat):
            return Rat(self.num * o, self.den, reduce=False)
        return Rat(self.num * o.num, self.den * o.den)

    __rmul__ = __mul__

    def inv(self):
        return Rat(self.den, self.num)

    def __truediv__(self, o):
        if not isinstance(o, Rat):
            return Rat(self.num / o, self.den, reduce=False)
        return self * o.inv()

    def __rtruediv__(self, o):
        return self.inv() * o

    def __pow__(self, k: int):
        if k < 0:
            return self.inv() ** (-k)
        return Rat(self.num ** k, self.den ** k, reduce=False)

    def diff(self):
        return Rat(self.num.derivative() * self.den - self.num * self.den.derivative(), self.den * self.den)

    def __call__(self, x):
        return self.num(x) / self.den(x)

    def __repr__(self):
        return f"Rat({self.num}, {self.den})"


class Dual:
    """a + b*h with h^2 = 0 over Q: value and first derivative."""
    __slots__ = ("a", "b")

    def __init__(self, a, b=0):
        self.a, self.b = fmpq(a), fmpq(b)

    def __add__(self, o):
        return Dual(self.a + o.a, self.b + o.b) if isinstance(o, Dual) else Dual(self.a + o, self.b)

    __radd__ = __add__

    def __neg__(self):
        return Dual(-self.a, -self.b)

    def __mul__(self, o):
        if isinstance(o, Dual):
            return Dual(self.a * o.a, self.a * o.b + self.b * o.a)
        return Dual(self.a * o, self.b * o)

    __rmul__ = __mul__

    def is_zero(self) -> bool:
        """The value vanishes, so there is no inverse."""
        return self.a == 0

    def inv(self):
        i = 1 / self.a
        return Dual(i, -self.b * i * i)

    def __pow__(self, k: int):
        if k < 0:
            return self.inv() ** (-k)
        return Dual(self.a ** k, k * self.a ** (k - 1) * self.b) if k else Dual(1)


# ------------------------------------------------------------------------- parser
_TOKEN = re.compile(r"\s*(?:(\d+\.\d+)|(\d+)|([A-Za-z_$][A-Za-z0-9_$]*)|(->|\*\*|[-+*/^(){}\[\],]))")
_COMMENT = re.compile(r"\(\*.*?\*\)", re.S)


def _tokens(s: str):
    out, pos, n = [], 0, len(s)
    while pos < n:
        m = _TOKEN.match(s, pos)
        if not m:
            if s[pos:].strip() == "":
                break
            raise ExprError(f"cannot read expression near: {s[pos:pos + 40]!r}")
        if m.group(1):
            raise ExprError(f"floating-point number {m.group(1)} in an exact expression")
        if m.group(2):
            out.append(("n", m.group(2)))
        elif m.group(3):
            out.append(("s", m.group(3)))
        else:
            out.append(("o", m.group(4)))
        pos = m.end()
    out.append(("e", ""))
    return out


class _Parser:
    def __init__(self, toks):
        self.t, self.i = toks, 0

    def peek(self):
        return self.t[self.i]

    def eat(self, val=None):
        tok = self.t[self.i]
        if val is not None and tok[1] != val:
            raise ExprError(f"expected {val!r}, found {tok[1]!r}")
        self.i += 1
        return tok

    def rule(self):
        lhs = self.sum()
        if self.peek() == ("o", "->"):
            self.eat()
            return ("rule", lhs, self.rule())
        return lhs

    def sum(self):
        terms = [self.term()]
        while self.peek() in (("o", "+"), ("o", "-")):
            op = self.eat()[1]
            x = self.term()
            terms.append(x if op == "+" else ("neg", x))
        return terms[0] if len(terms) == 1 else ("add", terms)

    def term(self):
        fs = [self.unary()]
        while True:
            k, v = self.peek()
            if (k, v) == ("o", "*"):
                self.eat()
                fs.append(self.unary())
            elif (k, v) == ("o", "/"):
                self.eat()
                fs.append(("inv", self.unary()))
            elif k in "ns" or (k, v) == ("o", "("):          # juxtaposition
                fs.append(self.unary())
            else:
                break
        return fs[0] if len(fs) == 1 else ("mul", fs)

    def unary(self):
        if self.peek() == ("o", "-"):
            self.eat()
            return ("neg", self.unary())
        if self.peek() == ("o", "+"):
            self.eat()
            return self.unary()
        return self.power()

    def power(self):
        base = self.primary()
        if self.peek() in (("o", "^"), ("o", "**")):
            self.eat()
            e = _const_int(self.unary())
            return ("pow", base, e)
        return base

    def items(self, close):
        out = []
        if self.peek() == ("o", close):
            self.eat()
            return out
        while True:
            out.append(self.rule())
            if self.peek() == ("o", ","):
                self.eat()
                continue
            self.eat(close)
            return out

    def primary(self):
        k, v = self.eat()
        if k == "n":
            return ("num", fmpq(int(v)))
        if k == "s":
            if self.peek() == ("o", "["):
                self.eat()
                return ("call", v, self.items("]"))
            return ("sym", v)
        if (k, v) == ("o", "("):
            x = self.sum()
            self.eat(")")
            return x
        if (k, v) == ("o", "{"):
            return ("list", self.items("}"))
        if (k, v) == ("o", "["):
            return ("list", self.items("]"))
        raise ExprError(f"unexpected {v!r}")


def _const_int(node) -> int:
    try:
        v = evaluate(node, {})
    except ExprError:
        v = None
    if isinstance(v, fmpq) and v.q == 1:
        return int(v.p)
    raise ExprError("only integer exponents are allowed (symbolic or fractional power found)")


def parse(s: str):
    """Parse one expression (or list / rule structure) into a tree."""
    p = _Parser(_tokens(s))
    x = p.rule()
    if p.peek()[0] != "e":
        raise ExprError(f"unexpected {p.peek()[1]!r} after the expression")
    return x


def parse_file_text(text: str):
    """Parse the content of a Mathematica file holding one expression: comments, line
    continuations, a leading `name =` and a trailing `;` are removed.  An association
    <|key -> value, ...|> is read as a list of rules; string keys become names."""
    text = _COMMENT.sub(" ", text).replace("\\\n", "")
    text = text.replace("<|", "{").replace("|>", "}")            # association -> list of rules
    text = re.sub(r'"([A-Za-z_$][A-Za-z0-9_$]*)"', r"\1", text)      # string keys -> names
    m = re.match(r"\s*[A-Za-z_$][A-Za-z0-9_$]*\s*=(?!=)", text)
    if m:
        text = text[m.end():]
    return parse(text.strip().rstrip(";"))


# ----------------------------------------------------------------------- evaluation
def evaluate(node, env: dict):
    """Evaluate a scalar tree.  env: {symbol: fmpq | Rat | Dual}.  Returns a value of these types.

    Every factor of a product is evaluated, also after a zero, so that a zero denominator
    always raises ZeroDenominator: 0/0 has no value.  An expression such as (d-4)/(d-4) at
    d = 4 is therefore refused, although it has a limit; cancel the factor in the input."""
    k = node[0]
    if k == "num":
        return node[1]
    if k == "sym":
        try:
            return env[node[1]]
        except KeyError:
            raise ExprError(f"no value for the symbol {node[1]!r}") from None
    if k == "add":
        acc = evaluate(node[1][0], env)
        for x in node[1][1:]:
            acc = acc + evaluate(x, env)
        return acc
    if k == "mul":
        acc = evaluate(node[1][0], env)
        for x in node[1][1:]:
            acc = acc * evaluate(x, env)
        return acc
    if k == "neg":
        return -evaluate(node[1], env)
    if k == "inv" or k == "pow":
        v = evaluate(node[1], env)
        e = -1 if k == "inv" else node[2]
        if e >= 0:
            return v ** e
        zero = v.is_zero() if isinstance(v, (Rat, Dual)) else v == 0
        if zero:
            raise ZeroDenominator("a denominator vanishes identically for the given values of the variables and "
                                  "parameters; if the factor cancels, cancel it in the input")
        return (v.inv() if isinstance(v, (Rat, Dual)) else 1 / v) ** (-e)
    if k == "call":
        raise ExprError(f"function {node[1]}[...] in a DE matrix: only rational functions are supported")
    raise ExprError(f"cannot evaluate a {k} as a number")


def symbols(node, acc=None) -> set:
    """Free symbols of a tree (function heads excluded)."""
    acc = set() if acc is None else acc
    k = node[0]
    if k == "sym":
        acc.add(node[1])
    elif k in ("add", "mul", "list"):
        for x in node[1]:
            symbols(x, acc)
    elif k in ("neg", "inv"):
        symbols(node[1], acc)
    elif k == "pow":
        symbols(node[1], acc)
    elif k == "rule":
        symbols(node[2], acc)
    elif k == "call":
        for x in node[2]:
            symbols(x, acc)
    return acc


def denominators(node, acc=None) -> list:
    """Sub-trees that occur as denominators (under a division or a negative power)."""
    acc = [] if acc is None else acc
    k = node[0]
    if k in ("add", "mul", "list"):
        for x in node[1]:
            denominators(x, acc)
    elif k == "neg":
        denominators(node[1], acc)
    elif k == "inv":
        acc.append(node[1])
        denominators(node[1], acc)
    elif k == "pow":
        if node[2] < 0:
            acc.append(node[1])
        denominators(node[1], acc)
    return acc
