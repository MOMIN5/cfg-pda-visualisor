from dataclasses import dataclass
from collections import deque
import re
from typing import Any, Deque, Dict, List, Set, Tuple, cast

EPS = "ε"


@dataclass
class Production:
    lhs: str
    rhs: List[str]


def normalize_epsilon(token: str) -> str:
    t = token.strip()
    if not t:
        return EPS
    lowers = t.lower()
    if t in {"ε", "λ"} or lowers in {"epsilon", "eps", "empty"}:
        return EPS
    return t


def split_symbols(rhs_part: str) -> List[str]:
    clean = rhs_part.strip()
    if not clean:
        return []

    normalized = normalize_epsilon(clean)
    if normalized == EPS:
        return []

    if any(ch.isspace() for ch in clean):
        return [
            normalize_epsilon(s)
            for s in clean.split()
            if normalize_epsilon(s) not in {"", EPS}
        ]

    return [
        normalize_epsilon(s)
        for s in list(clean)
        if normalize_epsilon(s) not in {"", EPS}
    ]


def parse_cfg(text: str) -> Dict[str, Any]:
    raw_lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]

    if not raw_lines:
        raise ValueError("Please enter at least one production.")

    productions: List[Production] = []
    variables: List[str] = []
    variable_set = set()

    for line in raw_lines:
        if "->" in line:
            parts = line.split("->", 1)
        elif "→" in line:
            parts = line.split("→", 1)
        else:
            raise ValueError(f'Invalid production line: "{line}". Use A -> α | β format.')

        lhs = parts[0].strip()
        if not lhs:
            raise ValueError(f'Missing left-hand side in line: "{line}".')
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", lhs):
            raise ValueError(
                f'Invalid CFG variable "{lhs}" in line: "{line}". Use uppercase variables like S, A, B.'
            )

        if lhs not in variable_set:
            variable_set.add(lhs)
            variables.append(lhs)

        rhs_text = parts[1].strip()
        alternatives = [alt.strip() for alt in rhs_text.split("|")]
        if not alternatives:
            raise ValueError(f'Missing right-hand side in line: "{line}".')

        for alt in alternatives:
            productions.append(Production(lhs=lhs, rhs=split_symbols(alt)))

    terminals: List[str] = []
    terminal_set = set()
    for p in productions:
        for sym in p.rhs:
            if sym not in variable_set and sym not in terminal_set:
                terminal_set.add(sym)
                terminals.append(sym)

    if variables[0] != "S":
        raise ValueError(
            'Invalid CFG: first production must use start symbol S (example: "S -> a S b | ε").'
        )

    return {
        "variables": variables,
        "terminals": terminals,
        "start_symbol": variables[0],
        "productions": productions,
    }


def cfg_to_pda(cfg: Dict[str, Any]) -> Dict[str, Any]:
    q_start, q_loop, q_accept = "q₀", "q₁", "q_f"
    bottom = "Z₀"

    transitions: List[Dict[str, Any]] = [
        {
            "from": q_start,
            "to": q_loop,
            "input": EPS,
            "pop": EPS,
            "push": [bottom, cfg["start_symbol"]],
            "kind": "init",
        }
    ]

    productions = cast(List[Production], cfg["productions"])
    for p in productions:
        transitions.append(
            {
                "from": q_loop,
                "to": q_loop,
                "input": EPS,
                "pop": p.lhs,
                "push": list(reversed(p.rhs)),
                "kind": "production",
                "source": f"{p.lhs} -> {symbols_to_text(p.rhs)}",
            }
        )

    terminals = cast(List[str], cfg["terminals"])
    for t in terminals:
        transitions.append(
            {
                "from": q_loop,
                "to": q_loop,
                "input": t,
                "pop": t,
                "push": [],
                "kind": "match",
            }
        )

    transitions.append(
        {
            "from": q_loop,
            "to": q_accept,
            "input": EPS,
            "pop": bottom,
            "push": [],
            "kind": "accept",
        }
    )

    steps = [
        f"Create PDA states {q_start}, {q_loop}, {q_accept}.",
        (
            "Add initialization transition: "
            f"{q_start}, {EPS}, {EPS} -> {q_loop}, {bottom} {cfg['start_symbol']}"
        ),
        (
            f"Generate production transitions from CFG ({len(productions)} total):"
        ),
    ]

    for p in productions:
        rhs_text = symbols_to_text(p.rhs)
        push_text = symbols_to_text(list(reversed(p.rhs)))
        steps.append(
            f"- {p.lhs} -> {rhs_text}  =>  {q_loop}, {EPS}, {p.lhs} -> {q_loop}, {push_text}"
        )

    steps.append(f"Generate terminal match transitions ({len(terminals)} total):")
    for t in terminals:
        steps.append(f"- {q_loop}, {t}, {t} -> {q_loop}, {EPS}")

    steps.append(
        f"Add accept transition: {q_loop}, {EPS}, {bottom} -> {q_accept}, {EPS}"
    )

    return {
        "states": [q_start, q_loop, q_accept],
        "start_state": q_start,
        "accept_states": [q_accept],
        "stack_alphabet": [
            *cast(List[str], cfg["variables"]),
            *cast(List[str], cfg["terminals"]),
            bottom,
        ],
        "transitions": transitions,
        "steps": steps,
    }


def parse_pda_transitions(text: str) -> List[Dict[str, Any]]:
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]

    if not lines:
        raise ValueError("Please provide PDA transitions.")

    transitions = []
    for line in lines:
        if line.startswith("δ(") or line.startswith("delta("):
            transitions.append(_parse_delta_transition(line))
            continue

        if "->" not in line:
            raise ValueError(f'Invalid transition: "{line}"')

        left, right = [s.strip() for s in line.split("->", 1)]
        left_parts = [s.strip() for s in left.split(",")]
        right_parts = [s.strip() for s in right.split(",")]

        if len(left_parts) != 3 or len(right_parts) != 2:
            raise ValueError(f'Invalid transition format: "{line}"')

        from_state, input_raw, pop_raw = left_parts
        to_state, push_raw = right_parts

        if not from_state or not to_state:
            raise ValueError(f'Invalid PDA transition (missing state) in: "{line}"')
        if from_state.isspace() or to_state.isspace():
            raise ValueError(f'Invalid PDA transition (blank state) in: "{line}"')

        input_sym = normalize_epsilon(input_raw)
        pop_sym = normalize_epsilon(pop_raw)
        push_norm = normalize_epsilon(push_raw)
        push = [] if push_norm == EPS else split_symbols(push_raw)

        transitions.append(
            {
                "from": from_state,
                "to": to_state,
                "input": input_sym,
                "pop": pop_sym,
                "push": push,
            }
        )

    return transitions


def _parse_delta_transition(line: str) -> Dict[str, Any]:
    pattern = re.compile(
        r"^(?:δ|delta)\(\s*([^,]+)\s*,\s*([^,]+)\s*,\s*([^\)]+)\s*\)\s*=\s*\(\s*([^,]+)\s*,\s*(.+)\s*\)$",
        flags=re.IGNORECASE,
    )
    match = pattern.match(line)
    if not match:
        raise ValueError(f'Invalid delta transition format: "{line}"')

    from_state, input_raw, pop_raw, to_state, push_raw = [group.strip() for group in match.groups()]

    input_sym = normalize_epsilon(input_raw)
    pop_sym = normalize_epsilon(pop_raw)

    if push_raw.startswith("[") and push_raw.endswith("]"):
        inner = push_raw[1:-1].strip()
        push = [] if normalize_epsilon(inner) == EPS else split_symbols(inner)
    else:
        push = [] if normalize_epsilon(push_raw) == EPS else split_symbols(push_raw)

    return {
        "from": from_state,
        "to": to_state,
        "input": input_sym,
        "pop": pop_sym,
        "push": push,
    }


def pda_to_cfg_subset(transitions: List[Dict[str, Any]]) -> Dict[str, Any]:
    q_loop = "q₁"

    production_transitions = [
        t
        for t in transitions
        if t["input"] == EPS and t["from"] == q_loop and t["to"] == q_loop and t["pop"] != EPS
    ]

    if not production_transitions:
        raise ValueError(
            f"No grammar-like transitions detected. Expected {q_loop}, ε, A -> {q_loop}, α."
        )

    has_start_symbol_transition = any(cast(str, t["pop"]) == "S" for t in production_transitions)
    if not has_start_symbol_transition:
        raise ValueError(
            (
                "Invalid PDA for subset conversion: missing start-variable transition with S. "
                f"Add a transition like {q_loop}, ε, S -> {q_loop}, α."
            )
        )

    grouped: Dict[str, List[List[str]]] = {}
    variables = []
    var_set = set()

    for tr in production_transitions:
        lhs = cast(str, tr["pop"])
        rhs = list(reversed(cast(List[str], tr["push"])))

        if lhs not in grouped:
            grouped[lhs] = []
        grouped[lhs].append(rhs)

        if lhs not in var_set:
            var_set.add(lhs)
            variables.append(lhs)

    lines = []
    for lhs, rhs_list in grouped.items():
        rhs_text = " | ".join(symbols_to_text(rhs) for rhs in rhs_list)
        lines.append(f"{lhs} -> {rhs_text}")

    return {
        "start": variables[0] if variables else "S",
        "lines": lines,
        "steps": [
            f"Detect ε-transitions in {q_loop} that pop grammar variables.",
            f"Interpret {q_loop}, ε, A -> {q_loop}, γ as production A -> reverse(γ).",
            "Group productions with the same left side using |.",
        ],
    }


def symbols_to_text(symbols: List[str]) -> str:
    return " ".join(symbols) if symbols else EPS


def pda_to_text(pda: Dict[str, Any]) -> str:
    transitions = cast(List[Dict[str, Any]], pda["transitions"])

    def format_push(push_symbols: List[str]) -> str:
        if not push_symbols:
            return "[ε]"
        return f"[{' '.join(push_symbols)}]"

    return "\n".join(
        f"δ({tr['from']}, {tr['input']}, {tr['pop']}) = ({tr['to']}, {format_push(cast(List[str], tr['push']))})"
        for tr in transitions
    )


def find_accepting_run(
    pda: Dict[str, Any],
    input_string: str,
    max_nodes: int = 25000,
    max_stack_len: int = 80,
) -> Dict[str, Any]:
    """Find one accepting run of the generated PDA for the given input string.

    Returns a dictionary with:
    - accepted: bool
    - trace: list of transitions used in one accepting path (if accepted)
    - reason: optional rejection reason
    """
    transitions = cast(List[Dict[str, Any]], pda["transitions"])
    accept_states = set(cast(List[str], pda["accept_states"]))
    start_state = str(pda["start_state"])

    # BFS keeps the shortest successful path and avoids deep epsilon cycling.
    initial_stack = cast(Tuple[str, ...], tuple())
    queue: Deque[Tuple[str, int, Tuple[str, ...], List[Dict[str, Any]]]] = deque(
        [(start_state, 0, initial_stack, [])]
    )
    visited: Set[Tuple[str, int, Tuple[str, ...]]] = {(start_state, 0, initial_stack)}
    explored = 0

    while queue and explored < max_nodes:
        state, pos, stack_tuple, trace = queue.popleft()
        explored += 1

        if state in accept_states and pos == len(input_string):
            return {"accepted": True, "trace": trace}

        stack = cast(List[str], list(stack_tuple))

        for tr in transitions:
            if str(tr["from"]) != state:
                continue

            input_sym = str(tr["input"])
            pop_sym = str(tr["pop"])
            push_syms = cast(List[str], tr["push"])

            if pop_sym != EPS:
                if not stack or stack[-1] != pop_sym:
                    continue

            new_pos = pos
            if input_sym != EPS:
                if pos >= len(input_string) or input_string[pos] != input_sym:
                    continue
                new_pos += 1

            new_stack = cast(List[str], list(stack))
            if pop_sym != EPS:
                new_stack.pop()
            for sym in push_syms:
                new_stack.append(sym)

            if len(new_stack) > max_stack_len:
                continue

            next_state = str(tr["to"])
            key = (next_state, new_pos, tuple(new_stack))
            if key in visited:
                continue

            visited.add(key)
            queue.append((next_state, new_pos, tuple(new_stack), trace + [tr]))

    return {
        "accepted": False,
        "trace": [],
        "reason": "No accepting run found within search limits.",
    }
