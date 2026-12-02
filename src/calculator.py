from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

SI_MULTIPLIERS = {
    "T": 1e12,
    "G": 1e9,
    "M": 1e6,
    "k": 1e3,
    "m": 1e-3,
    "u": 1e-6,
    "μ": 1e-6,
    "µ": 1e-6,
    "n": 1e-9,
    "p": 1e-12,
}

VALUE_UNIT_RE = re.compile(
    r"(?P<num>-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*"
    r"(?P<prefix>[TGMkmuμµnp])?"
    r"(?P<unit>ohms?|ohm|Ω|volts?|V|amps?|A|watts?|W|farads?|F|henrys?|henries|H|Hz|S|siemens|s|sec)\b",
    re.IGNORECASE,
)

# Only these characters may appear in a user-typed `calc:` / `solve:` expression.
SAFE_EXPR_RE = re.compile(r"^[0-9A-Za-z_+\-*/^().,\s=]+$")


@dataclass
class CalcResult:
    matched: bool
    formula_name: str
    citation: str
    symbolic_equation: str
    substitution: str
    result_text: str


def _parse_quantity(raw_num: str, prefix: str | None) -> float:
    val = float(raw_num)
    if prefix and prefix in SI_MULTIPLIERS:
        val *= SI_MULTIPLIERS[prefix]
    return val


def _extract_quantities(question: str) -> list[tuple[float, str, str]]:
    found: list[tuple[float, str, str]] = []
    for m in VALUE_UNIT_RE.finditer(question):
        num = m.group("num")
        prefix = m.group("prefix")
        unit = m.group("unit")
        raw_match = m.group(0)
        val = _parse_quantity(num, prefix)
        found.append((val, unit.lower(), raw_match))
    return found


OHM_UNITS = ("ω", "ohm", "ohms")
VOLT_UNITS = ("v", "volt", "volts")
AMP_UNITS = ("a", "amp", "amps")


def solve_ohms_law(q: str) -> CalcResult | None:
    vals = _extract_quantities(q)
    v_vals = [v for v, u, _ in vals if u in VOLT_UNITS]
    r_vals = [v for v, u, _ in vals if u in OHM_UNITS]
    i_vals = [v for v, u, _ in vals if u in AMP_UNITS]

    V, I, R = sp.symbols("V I R", positive=True)
    eq = sp.Eq(V, I * R)
    cite = "DC Electrical Circuit Analysis: A Practical Approach, PDF p. 79 (Eq. 3.3)"

    if len(v_vals) == 1 and len(r_vals) == 1 and not i_vals:
        sol = sp.solve(eq.subs({V: v_vals[0], R: r_vals[0]}), I)[0]
        p_val = float(v_vals[0] * float(sol))
        return CalcResult(
            matched=True,
            formula_name="Ohm's Law & Power Law",
            citation=f"{cite}; Power Law: PDF p. 40 (Eq. 2.7)",
            symbolic_equation="V = I * R  =>  I = V / R",
            substitution=f"I = {v_vals[0]:g} V / {r_vals[0]:g} ohm",
            result_text=f"I = {float(sol):.6g} A ({float(sol)*1e3:.4g} mA); P = {p_val:.6g} W",
        )
    if len(i_vals) == 1 and len(r_vals) == 1 and not v_vals:
        sol = sp.solve(eq.subs({I: i_vals[0], R: r_vals[0]}), V)[0]
        p_val = float((i_vals[0] ** 2) * r_vals[0])
        return CalcResult(
            matched=True,
            formula_name="Ohm's Law & Power Law",
            citation=f"{cite}; Power Law: PDF p. 40 (Eq. 2.7)",
            symbolic_equation="V = I * R",
            substitution=f"V = {i_vals[0]:g} A * {r_vals[0]:g} ohm",
            result_text=f"V = {float(sol):.6g} V; P = {p_val:.6g} W",
        )
    if len(v_vals) == 1 and len(i_vals) == 1 and not r_vals:
        sol = sp.solve(eq.subs({V: v_vals[0], I: i_vals[0]}), R)[0]
        return CalcResult(
            matched=True,
            formula_name="Ohm's Law",
            citation=cite,
            symbolic_equation="V = I * R  =>  R = V / I",
            substitution=f"R = {v_vals[0]:g} V / {i_vals[0]:g} A",
            result_text=f"R = {float(sol):.6g} ohm",
        )
    return None


def solve_series_resistors(q: str) -> CalcResult | None:
    """Series total resistance, plus current/power if one source voltage is given."""
    low = q.lower()
    if "series" not in low or "parallel" in low:
        return None
    vals = _extract_quantities(q)
    r_vals = [v for v, u, _ in vals if u in OHM_UNITS]
    v_vals = [v for v, u, _ in vals if u in VOLT_UNITS]
    i_vals = [v for v, u, _ in vals if u in AMP_UNITS]
    if len(r_vals) < 2:
        return None

    symbols = sp.symbols(f"R1:{len(r_vals)+1}", positive=True)
    rt_expr = sum(symbols)
    rt = float(rt_expr.subs(dict(zip(symbols, r_vals))))
    msg = f"R_total = {rt:.6g} ohm"
    if len(v_vals) == 1 and not i_vals:
        i_val = v_vals[0] / rt
        msg += f"; I = V / R_total = {i_val:.6g} A ({i_val*1e3:.4g} mA); P = {v_vals[0]*i_val:.6g} W"
    return CalcResult(
        matched=True,
        formula_name="Series Equivalent Resistance & Ohm's Law",
        citation=(
            "Series rule R_total = R1 + R2 + ... (confirm page in the retrieved DC Electrical Circuit "
            "Analysis excerpts); Ohm's Law: PDF p. 79 (Eq. 3.3)"
        ),
        symbolic_equation="R_total = sum(R_i);  I = V / R_total",
        substitution="R_total = " + " + ".join(f"{v:g}" for v in r_vals),
        result_text=msg,
    )


def solve_parallel_resistors(q: str) -> CalcResult | None:
    if "parallel" not in q.lower():
        return None
    r_vals = [v for v, u, _ in _extract_quantities(q) if u in OHM_UNITS]
    if len(r_vals) < 2:
        return None
    symbols = sp.symbols(f"R1:{len(r_vals)+1}", positive=True)
    inv_sum = sum(1 / r for r in symbols)
    r_eq_expr = 1 / inv_sum
    subs = dict(zip(symbols, r_vals))
    val = float(r_eq_expr.subs(subs).evalf())
    return CalcResult(
        matched=True,
        formula_name="Parallel Equivalent Resistance",
        citation="DC Electrical Circuit Analysis: A Practical Approach, PDF pp. 112-113 (Eq. 4.3, 4.4)",
        symbolic_equation="1 / R_parallel = sum(1 / R_i)",
        substitution="R_parallel = 1 / (" + " + ".join(f"1/{v:g}" for v in r_vals) + ")",
        result_text=f"R_parallel = {val:.6g} ohm",
    )


def solve_rc_rl_time_constant(q: str) -> CalcResult | None:
    vals = _extract_quantities(q)
    r_vals = [v for v, u, _ in vals if u in OHM_UNITS]
    c_vals = [v for v, u, _ in vals if u in ("f", "farad", "farads")]
    l_vals = [v for v, u, _ in vals if u in ("h", "henry", "henrys", "henries")]
    t_vals = [v for v, u, _ in vals if u in ("s", "sec")]
    v_vals = [v for v, u, _ in vals if u in VOLT_UNITS]

    if len(r_vals) == 1 and len(c_vals) == 1:
        R, C, tau, E, t = sp.symbols("R C tau E t", positive=True)
        tau_val = float((R * C).subs({R: r_vals[0], C: c_vals[0]}).evalf())
        msg = f"tau = {tau_val:.6g} s ({tau_val*1e3:.4g} ms); steady-state (5*tau) = {5*tau_val:.6g} s"
        if v_vals and t_vals:
            vc_expr = E * (1 - sp.exp(-t / tau))
            vc_val = float(vc_expr.subs({E: v_vals[0], tau: tau_val, t: t_vals[0]}).evalf())
            msg += f"; V_C({t_vals[0]:g}s) = {vc_val:.6g} V"
        return CalcResult(
            matched=True,
            formula_name="RC Time Constant & Charging Transient",
            citation="DC Electrical Circuit Analysis: A Practical Approach, PDF pp. 275-276 (Eq. 8.10-8.12)",
            symbolic_equation="tau = R * C;  V_C(t) = E * (1 - exp(-t / tau))",
            substitution=f"tau = {r_vals[0]:g} ohm * {c_vals[0]:g} F",
            result_text=msg,
        )
    if len(r_vals) == 1 and len(l_vals) == 1:
        R, L = sp.symbols("R L", positive=True)
        tau_val = float((L / R).subs({L: l_vals[0], R: r_vals[0]}).evalf())
        return CalcResult(
            matched=True,
            formula_name="RL Time Constant",
            citation="DC Electrical Circuit Analysis: A Practical Approach, PDF pp. 308-309 (Eq. 9.13)",
            symbolic_equation="tau = L / R",
            substitution=f"tau = {l_vals[0]:g} H / {r_vals[0]:g} ohm",
            result_text=f"tau = {tau_val:.6g} s; steady-state (5*tau) = {5*tau_val:.6g} s",
        )
    return None


def solve_decibel_or_fc(q: str) -> CalcResult | None:
    low = q.lower()
    vals = _extract_quantities(q)
    r_vals = [v for v, u, _ in vals if u in OHM_UNITS]
    c_vals = [v for v, u, _ in vals if u in ("f", "farad", "farads")]
    if ("critical" in low or "cutoff" in low or "break" in low) and len(r_vals) == 1 and len(c_vals) == 1:
        R, C = sp.symbols("R C", positive=True)
        fc_expr = 1 / (2 * sp.pi * R * C)
        fc_val = float(fc_expr.subs({R: r_vals[0], C: c_vals[0]}).evalf())
        return CalcResult(
            matched=True,
            formula_name="RC Lead/Lag Critical Frequency",
            citation="Semiconductor Devices: Theory and Application, 2E, PDF pp. 414, 432",
            symbolic_equation="f_c = 1 / (2 * pi * R * C)",
            substitution=f"f_c = 1 / (2*pi * {r_vals[0]:g} * {c_vals[0]:g})",
            result_text=f"f_c = {fc_val:.6g} Hz",
        )
    return None


def solve_bjt_re_prime(q: str) -> CalcResult | None:
    low = q.lower()
    if "r'e" not in low and "r_e'" not in low and "dynamic emitter" not in low:
        return None
    i_vals = [v for v, u, _ in _extract_quantities(q) if u in AMP_UNITS]
    if len(i_vals) != 1:
        return None
    I_C = sp.Symbol("I_C", positive=True)
    re_expr = sp.Rational(26, 1000) / I_C
    val = float(re_expr.subs({I_C: i_vals[0]}).evalf())
    return CalcResult(
        matched=True,
        formula_name="BJT Emitter Dynamic Resistance (r'e)",
        citation="Semiconductor Devices: Theory and Application, 2E, PDF p. 161 (Eq. 7.3)",
        symbolic_equation="r'_e = 26 mV / I_C",
        substitution=f"r'_e = 0.026 V / {i_vals[0]:g} A",
        result_text=f"r'_e = {val:.6g} ohm",
    )


def solve_explicit_math(q: str) -> CalcResult | None:
    """Safely evaluate explicit SymPy expressions prefixed with `calc:` or `solve:`."""
    m = re.search(r"(?:calc|compute|solve)\s*:\s*(.+)$", q, re.IGNORECASE)
    if not m:
        return None
    expr_str = m.group(1).strip()

    # parse_expr uses eval() internally, so only allow plain math characters.
    if not SAFE_EXPR_RE.match(expr_str) or "__" in expr_str:
        return None

    transforms = standard_transformations + (implicit_multiplication_application, convert_xor)
    allowed_syms = {
        "pi": sp.pi,
        "e": sp.E,
        "sqrt": sp.sqrt,
        "log": sp.log,
        "ln": sp.ln,
        "exp": sp.exp,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "atan": sp.atan,
    }
    # In SymPy, I/E/S/N/O/Q are special objects (I = imaginary unit!). Circuit problems use
    # I for current, so treat these capitals as ordinary variables.
    for name in "IESNOQ":
        allowed_syms[name] = sp.Symbol(name)

    try:
        if "=" in expr_str:
            lhs_s, rhs_s = expr_str.split("=", 1)
            lhs = parse_expr(lhs_s, local_dict=allowed_syms, transformations=transforms)
            rhs = parse_expr(rhs_s, local_dict=allowed_syms, transformations=transforms)
            eq = sp.Eq(lhs, rhs)
            free = list(eq.free_symbols)
            if len(free) == 1:
                sols = sp.solve(eq, free[0])
                evals = [float(s.evalf()) if s.is_real else str(s.evalf()) for s in sols]
                return CalcResult(
                    matched=True,
                    formula_name="SymPy Symbolic Equation Solver",
                    citation="Exact symbolic solution via SymPy (verify formula source in retrieved textbook excerpts)",
                    symbolic_equation=f"{lhs} = {rhs}",
                    substitution=f"Solving for {free[0]}",
                    result_text=f"{free[0]} = {evals}",
                )
            return None
        parsed = parse_expr(expr_str, local_dict=allowed_syms, transformations=transforms)
        val = parsed.evalf()
        return CalcResult(
            matched=True,
            formula_name="SymPy Numeric Evaluator",
            citation="Computed via SymPy",
            symbolic_equation=str(parsed),
            substitution=expr_str,
            result_text=str(val),
        )
    except Exception:
        return None


SOLVERS: tuple[Callable[[str], CalcResult | None], ...] = (
    solve_explicit_math,
    solve_rc_rl_time_constant,
    solve_decibel_or_fc,
    solve_bjt_re_prime,
    solve_parallel_resistors,
    solve_series_resistors,
    solve_ohms_law,
)


def maybe_calculate(question: str) -> CalcResult | None:
    for solver in SOLVERS:
        res = solver(question)
        if res is not None and res.matched:
            return res
    return None