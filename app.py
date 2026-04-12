import html
import json
from typing import Any, Dict, List, Optional, Set, cast

import streamlit as st
import streamlit.components.v1 as components
from core import (
    Production,
    cfg_to_pda,
    find_accepting_run,
    normalize_epsilon,
    parse_cfg,
    parse_pda_transitions,
    pda_to_cfg_subset,
    pda_to_text,
    symbols_to_text,
)

LIGHT_THEME = {
    "bg_a": "#f3fbff",
    "bg_b": "#eef8f2",
    "bg_c": "#fff7ee",
    "surface": "#ffffff",
    "surface_soft": "#f8fcff",
    "border": "#9ec8dc",
    "accent": "#4d9bc0",
    "accent_soft": "#d9edf7",
    "text": "#1f4355",
    "text_muted": "#4d6f80",
    "graph_node_fill": "#e2f1fb",
    "graph_node_border": "#6ca9c7",
    "graph_accept_fill": "#e5f7ef",
    "graph_accept_border": "#74b99c",
    "graph_node_text": "#1b3f52",
}

DARK_THEME = {
    "bg_a": "#0c1620",
    "bg_b": "#121f2a",
    "bg_c": "#1a1f2e",
    "surface": "#1b2633",
    "surface_soft": "#243446",
    "border": "#4e7288",
    "accent": "#6ab3d9",
    "accent_soft": "#2a4359",
    "text": "#e6f2ff",
    "text_muted": "#a7bfd1",
    "graph_node_fill": "#2b465e",
    "graph_node_border": "#84bbdd",
    "graph_accept_fill": "#2f5b53",
    "graph_accept_border": "#8dd4b8",
    "graph_node_text": "#e9f5ff",
}


def render_graphviz(pda: Dict[str, Any], theme: Dict[str, str]) -> None:
    states = cast(List[str], pda["states"])
    accept_states = set(cast(List[str], pda["accept_states"]))
    transitions = cast(List[Dict[str, Any]], pda["transitions"])
    start_state = str(pda["start_state"])
    state_ids = {state: f"n{i}" for i, state in enumerate(states)}

    lines = [
        "digraph PDA {",
        "  rankdir=LR;",
        "  labelloc=t;",
        "  label=\"Generated PDA from Input CFG\";",
        "  bgcolor=\"transparent\";",
        (
            "  node [shape=circle, style=filled, "
            f"fillcolor=\"{theme['graph_node_fill']}\", "
            f"color=\"{theme['graph_node_border']}\", "
            f"fontcolor=\"{theme['graph_node_text']}\", "
            "width=1.2, height=1.2, fixedsize=true];"
        ),
    ]

    for state in states:
        node_id = state_ids[state]
        safe_label = state.replace('"', '\\"')
        if state in accept_states:
            lines.append(
                f"  {node_id} [label=\"{safe_label}\", peripheries=2, fillcolor=\"{theme['graph_accept_fill']}\", color=\"{theme['graph_accept_border']}\"];"
            )
        else:
            lines.append(f"  {node_id} [label=\"{safe_label}\"];")

    lines.append("  phantom [shape=point, width=0.1, label=\"\"];")
    if start_state in state_ids:
        lines.append(f"  phantom -> {state_ids[start_state]};")

    loop_labels: Dict[str, List[str]] = {}

    for tr in transitions:
        src = str(tr["from"])
        dst = str(tr["to"])
        inp = str(tr["input"])
        pop = str(tr["pop"])
        push = symbols_to_text(cast(List[str], tr["push"]))

        label_text = f"{inp}, {pop} -> {push}".replace('"', '\\"')
        if src == dst:
            loop_labels.setdefault(src, []).append(label_text)
        else:
            if src in state_ids and dst in state_ids:
                lines.append(f"  {state_ids[src]} -> {state_ids[dst]} [label=\"{label_text}\"];")

    for state, labels in loop_labels.items():
        if state not in state_ids:
            continue
        compact_label = "\\l".join(labels) + "\\l"
        lines.append(
            f"  {state_ids[state]} -> {state_ids[state]} [label=\"{compact_label}\", fontsize=10, labeldistance=2.1, loopdist=1.9];"
        )

    lines.append("}")
    st.graphviz_chart("\n".join(lines))


def render_transition_table(transitions: List[Dict[str, Any]]) -> None:
    rows = [
        {
            "From": tr["from"],
            "To": tr["to"],
            "Input": tr["input"],
            "Pop": tr["pop"],
            "Push": symbols_to_text(cast(List[str], tr["push"])),
        }
        for tr in transitions
    ]
    st.dataframe(rows, use_container_width=True, hide_index=True)


def append_cfg_token(text: str, token: str) -> str:
    if token == "\n":
        return text + "\n"
    if token == " ":
        return text + " "

    if token == "->":
        if text and not text.endswith((" ", "\n")):
            text += " "
        return text + "-> "

    if token == "|":
        if text and not text.endswith((" ", "\n")):
            text += " "
        return text + "| "

    if token in {"(", ")", "[", "]"}:
        return text + token

    if text and not text.endswith((" ", "\n", "(", "[", "|")):
        text += " "
    return text + token


def append_pda_token(text: str, token: str) -> str:
    if token == "\n":
        return text + "\n"
    if token == " ":
        return text + " "

    if token in {",", "(", ")", "[", "]"}:
        return text + token

    if token in {"->", "="}:
        if text and not text.endswith((" ", "\n")):
            text += " "
        return text + token + " "

    if token == "δ(":
        if text and not text.endswith(("\n", " ")):
            text += " "
        return text + "δ("

    if text and not text.endswith((" ", "\n", "(", "[", ",")):
        text += " "
    return text + token


def build_stack_events(
    transitions: List[Dict[str, Any]],
    trace: Optional[List[Dict[str, Any]]] = None,
    input_string: str = "",
    display_input_only: bool = False,
    input_symbols: Optional[Set[str]] = None,
) -> List[Dict[str, str]]:
    def should_show_symbol(symbol: str) -> bool:
        if not display_input_only:
            return True
        if input_symbols is None:
            return False
        return symbol in input_symbols

    if trace is not None:
        events: List[Dict[str, str]] = []
        read_index = 0
        simulated_stack: List[str] = []

        for tr in trace:
            src = str(tr.get("from", "?"))
            dst = str(tr.get("to", "?"))
            input_sym = str(tr.get("input", "ε"))
            pop_symbol = str(tr.get("pop", "ε"))
            push_symbols = cast(List[str], tr.get("push", []))

            if pop_symbol != "ε":
                if simulated_stack and simulated_stack[-1] == pop_symbol:
                    simulated_stack.pop()
                    if should_show_symbol(pop_symbol):
                        events.append(
                            {
                                "action": "pop",
                                "symbol": pop_symbol,
                                "label": f"{src} -> {dst}: pop {pop_symbol}",
                            }
                        )
                else:
                    # The simulator trace should keep stack-consistent pops; if not,
                    # annotate instead of showing an incorrect pop label.
                    current_top = simulated_stack[-1] if simulated_stack else "∅"
                    events.append(
                        {
                            "action": "note",
                            "symbol": "",
                            "label": (
                                f"{src} -> {dst}: expected top {pop_symbol}, "
                                f"found {current_top}"
                            ),
                        }
                    )

            for sym in push_symbols:
                simulated_stack.append(sym)
                if should_show_symbol(sym):
                    events.append(
                        {
                            "action": "push",
                            "symbol": sym,
                            "label": f"{src} -> {dst}: push {sym}",
                        }
                    )

            if input_sym != "ε":
                consumed = input_string[read_index] if read_index < len(input_string) else input_sym
                read_index += 1
                events.append(
                    {
                        "action": "consume",
                        "symbol": consumed,
                        "label": f"consume input: {consumed}",
                    }
                )

        events.append({"action": "note", "symbol": "", "label": "accepted: input consumed"})
        return events

    events: List[Dict[str, str]] = []
    simulated_stack: List[str] = []

    for tr in transitions:
        kind = str(tr.get("kind", "transition"))
        pop_symbol = str(tr.get("pop", "ε"))
        push_symbols = cast(List[str], tr.get("push", []))

        if pop_symbol != "ε":
            if pop_symbol in simulated_stack:
                # Align top-of-stack with requested pop symbol for a smooth, valid demo.
                while simulated_stack and simulated_stack[-1] != pop_symbol:
                    top = simulated_stack.pop()
                    events.append(
                        {
                            "action": "pop",
                            "symbol": top,
                            "label": f"align: pop {top}",
                        }
                    )
                if simulated_stack and simulated_stack[-1] == pop_symbol:
                    simulated_stack.pop()
                    events.append(
                        {
                            "action": "pop",
                            "symbol": pop_symbol,
                            "label": f"{kind}: pop {pop_symbol}",
                        }
                    )
                else:
                    events.append(
                        {
                            "action": "note",
                            "symbol": "",
                            "label": f"{kind}: skip pop {pop_symbol} (not on top)",
                        }
                    )
            else:
                events.append(
                    {
                        "action": "note",
                        "symbol": "",
                        "label": f"{kind}: skip pop {pop_symbol} (stack empty)",
                    }
                )

        for sym in push_symbols:
            simulated_stack.append(sym)
            events.append(
                {
                    "action": "push",
                    "symbol": sym,
                    "label": f"{kind}: push {sym}",
                }
            )

    # Ensure the animation always ends with an empty stack.
    while simulated_stack:
        top = simulated_stack.pop()
        events.append(
            {
                "action": "pop",
                "symbol": top,
                "label": f"cleanup: pop {top}",
            }
        )

    return events


def render_stack_animation(
    events: List[Dict[str, str]], theme: Dict[str, str], show_string_tracker: bool = False
) -> None:
    events_json = json.dumps(events)
    string_bar_html = (
        '<div class="string-bar">String: <span id="string-view">ε</span></div>'
        if show_string_tracker
        else ""
    )
    animation_html = f"""
        <div class="stack-anim-wrap">
            <div class="stack-toolbar">
                <button id="play-btn" class="stack-btn">Play</button>
                <button id="pause-btn" class="stack-btn">Pause</button>
                <button id="reset-btn" class="stack-btn">Reset</button>
                <label class="stack-speed">Speed
                    <span class="speed-hint">Slow</span>
                    <input id="speed-range" type="range" min="1" max="10" step="1" value="6" />
                    <span class="speed-hint">Fast</span>
                </label>
            </div>
            <div id="event-label" class="event-label">Press Play to animate stack operations.</div>
            {string_bar_html}
            <div class="stack-frame">
                <div class="stack-title">Top</div>
                <div id="stack-view" class="stack-view"></div>
                <div class="stack-title">Bottom</div>
            </div>
        </div>

        <style>
            .stack-anim-wrap {{
                border: 1px solid {theme["border"]};
                border-radius: 14px;
                padding: 0.8rem;
                background: linear-gradient(145deg, {theme["surface_soft"]}, {theme["accent_soft"]});
            }}
            .stack-toolbar {{
                display: flex;
                flex-wrap: wrap;
                gap: 0.5rem;
                align-items: center;
                margin-bottom: 0.6rem;
                justify-content: center;
            }}
            .stack-btn {{
                border: 1px solid {theme["border"]};
                border-radius: 8px;
                background: linear-gradient(180deg, {theme["surface_soft"]}, {theme["accent_soft"]});
                color: {theme["text"]};
                padding: 0.3rem 0.7rem;
                cursor: pointer;
            }}
            .stack-speed {{
                font-size: 0.86rem;
                color: {theme["text_muted"]};
                display: inline-flex;
                align-items: center;
                gap: 0.4rem;
            }}
            .speed-hint {{
                font-size: 0.74rem;
                color: {theme["text_muted"]};
                font-weight: 600;
            }}
            .event-label {{
                min-height: 1.3rem;
                margin-bottom: 0.6rem;
                color: {theme["text"]};
                text-align: center;
            }}
            .string-bar {{
                min-height: 1.3rem;
                margin-bottom: 0.6rem;
                color: {theme["text_muted"]};
                text-align: center;
                font-weight: 600;
            }}
            .stack-frame {{
                border: 1px dashed {theme["border"]};
                border-radius: 12px;
                padding: 0.6rem;
                background: {theme["surface"]};
            }}
            .stack-title {{
                color: {theme["text_muted"]};
                font-size: 0.82rem;
                margin: 0.2rem 0;
                text-align: center;
            }}
            .stack-view {{
                min-height: 220px;
                display: flex;
                flex-direction: column-reverse;
                gap: 0.4rem;
                padding: 0.4rem;
                max-width: 560px;
                margin: 0 auto;
            }}
            .stack-item {{
                background: linear-gradient(135deg, {theme["accent_soft"]}, {theme["surface_soft"]});
                border: 1px solid {theme["border"]};
                border-radius: 8px;
                color: {theme["text"]};
                text-align: center;
                padding: 0.36rem 0.4rem;
                font-weight: 600;
                animation: slideIn 280ms ease-out;
            }}
            @keyframes slideIn {{
                from {{ opacity: 0; transform: translateY(-10px) scale(0.98); }}
                to {{ opacity: 1; transform: translateY(0) scale(1); }}
            }}
        </style>

        <script>
            const events = {events_json};
            const stack = [];
            let timer = null;
            let idx = 0;
            let delay = 680;

            const stackView = document.getElementById("stack-view");
            const eventLabel = document.getElementById("event-label");
            const playBtn = document.getElementById("play-btn");
            const pauseBtn = document.getElementById("pause-btn");
            const resetBtn = document.getElementById("reset-btn");
            const speedRange = document.getElementById("speed-range");
            const stringView = document.getElementById("string-view");
            let acquiredString = "";

            const updateStringView = () => {{
                if (stringView) {{
                    stringView.textContent = acquiredString.length ? acquiredString : "ε";
                }}
            }};

            const renderStack = () => {{
                stackView.innerHTML = "";
                for (const symbol of stack) {{
                    const item = document.createElement("div");
                    item.className = "stack-item";
                    item.textContent = symbol;
                    stackView.appendChild(item);
                }}
            }};

            const applyEvent = (eventObj) => {{
                if (eventObj.action === "push") {{
                    stack.push(eventObj.symbol);
                }} else if (eventObj.action === "pop") {{
                    if (stack.length && stack[stack.length - 1] === eventObj.symbol) {{
                        stack.pop();
                    }}
                }} else if (eventObj.action === "consume") {{
                    acquiredString += eventObj.symbol;
                    updateStringView();
                }}
                eventLabel.textContent = eventObj.label;
                renderStack();
            }};

            const stop = () => {{
                if (timer) {{
                    clearInterval(timer);
                    timer = null;
                }}
            }};

            const start = () => {{
                if (timer || !events.length) return;
                timer = setInterval(() => {{
                    if (idx >= events.length) {{
                        stop();
                        eventLabel.textContent = "Animation complete.";
                        return;
                    }}
                    applyEvent(events[idx]);
                    idx += 1;
                }}, delay);
            }};

            playBtn.addEventListener("click", start);
            pauseBtn.addEventListener("click", stop);
            resetBtn.addEventListener("click", () => {{
                stop();
                idx = 0;
                stack.length = 0;
                acquiredString = "";
                updateStringView();
                eventLabel.textContent = "Press Play to animate stack operations.";
                renderStack();
            }});
            speedRange.addEventListener("input", (e) => {{
                const speedValue = Number(e.target.value);
                delay = 1400 - speedValue * 120;
                if (timer) {{
                    stop();
                    start();
                }}
            }});

            renderStack();
            updateStringView();
        </script>
        """
    components.html(animation_html, height=430, scrolling=False)


def render_pda_transition_walkthrough(pda: Dict[str, Any], theme: Dict[str, str]) -> None:
    states = cast(List[str], pda["states"])
    accept_states = set(cast(List[str], pda["accept_states"]))
    start_state = str(pda["start_state"])
    transitions = cast(List[Dict[str, Any]], pda["transitions"])

    transition_payload = [
        {
            "from": str(tr["from"]),
            "to": str(tr["to"]),
            "label": f"{tr['input']}, {tr['pop']} -> {symbols_to_text(cast(List[str], tr['push']))}",
        }
        for tr in transitions
    ]

    payload = {
        "states": states,
        "start": start_state,
        "accept": list(accept_states),
        "transitions": transition_payload,
    }

    anim_html = f"""
        <div class="pda-walk-wrap">
            <div class="pda-toolbar">
                <button id="pda-play" class="pda-btn">Play</button>
                <button id="pda-pause" class="pda-btn">Pause</button>
                <button id="pda-reset" class="pda-btn">Reset</button>
                <label class="pda-speed">Speed
                    <input id="pda-speed" type="range" min="1" max="10" value="6" />
                </label>
            </div>

            <div id="pda-current" class="pda-current">Press Play to start transition walkthrough.</div>

            <svg id="pda-svg" viewBox="0 0 760 260" aria-label="Animated PDA walkthrough"></svg>

            <div class="pda-transition-list">
                <div class="pda-list-title">Transitions</div>
                <ol id="pda-list"></ol>
            </div>
        </div>

        <style>
            .pda-walk-wrap {{
                border: 1px solid {theme["border"]};
                border-radius: 14px;
                padding: 0.85rem;
                background: linear-gradient(145deg, {theme["surface_soft"]}, {theme["accent_soft"]});
            }}
            .pda-toolbar {{
                display: flex;
                gap: 0.5rem;
                flex-wrap: wrap;
                align-items: center;
                justify-content: center;
                margin-bottom: 0.6rem;
            }}
            .pda-btn {{
                border: 1px solid {theme["border"]};
                border-radius: 8px;
                padding: 0.28rem 0.72rem;
                background: linear-gradient(180deg, {theme["surface_soft"]}, {theme["accent_soft"]});
                color: {theme["text"]};
                cursor: pointer;
                font-weight: 600;
            }}
            .pda-speed {{
                color: {theme["text_muted"]};
                font-size: 0.85rem;
                display: inline-flex;
                gap: 0.35rem;
                align-items: center;
            }}
            .pda-current {{
                text-align: center;
                color: {theme["text"]};
                min-height: 1.4rem;
                margin-bottom: 0.5rem;
                font-weight: 600;
            }}
            #pda-svg {{
                width: 100%;
                min-height: 250px;
                border: 1px dashed {theme["border"]};
                border-radius: 10px;
                background: {theme["surface"]};
            }}
            .pda-edge {{
                stroke: color-mix(in srgb, {theme["graph_node_border"]} 72%, #9db9ff);
                stroke-width: 2;
                fill: none;
                opacity: 0.42;
            }}
            .pda-edge.active {{
                stroke: {theme["accent"]};
                stroke-width: 3.2;
                opacity: 1;
                filter: drop-shadow(0 0 4px color-mix(in srgb, {theme["accent"]} 70%, white));
            }}
            .pda-state {{
                fill: {theme["graph_node_fill"]};
                stroke: {theme["graph_node_border"]};
                stroke-width: 2;
            }}
            .pda-state.accept {{
                fill: {theme["graph_accept_fill"]};
                stroke: {theme["graph_accept_border"]};
            }}
            .pda-state.active {{
                stroke: {theme["accent"]};
                stroke-width: 3.4;
                filter: drop-shadow(0 0 6px color-mix(in srgb, {theme["accent"]} 65%, white));
            }}
            .pda-label {{
                fill: {theme["graph_node_text"]};
                font-size: 17px;
                text-anchor: middle;
                dominant-baseline: middle;
                font-weight: 600;
            }}
            .pda-edge-label {{
                fill: {theme["text_muted"]};
                font-size: 14px;
                text-anchor: middle;
            }}
            .pda-transition-list {{
                margin-top: 0.65rem;
                border-top: 1px solid color-mix(in srgb, {theme["border"]} 65%, transparent);
                padding-top: 0.55rem;
            }}
            .pda-list-title {{
                color: {theme["text"]};
                font-weight: 700;
                margin-bottom: 0.3rem;
            }}
            #pda-list {{
                margin: 0;
                padding-left: 1.2rem;
                max-height: 150px;
                overflow: auto;
            }}
            #pda-list li {{
                color: {theme["text_muted"]};
                margin-bottom: 0.24rem;
                padding: 0.1rem 0.2rem;
                border-radius: 6px;
            }}
            #pda-list li.active {{
                background: color-mix(in srgb, {theme["accent_soft"]} 78%, white);
                color: {theme["text"]};
                font-weight: 700;
            }}
        </style>

        <script>
            const model = {json.dumps(payload)};
            const svg = document.getElementById("pda-svg");
            const listEl = document.getElementById("pda-list");
            const currentEl = document.getElementById("pda-current");
            const playBtn = document.getElementById("pda-play");
            const pauseBtn = document.getElementById("pda-pause");
            const resetBtn = document.getElementById("pda-reset");
            const speedInput = document.getElementById("pda-speed");

            const stateNodes = {{}};
            const edgeNodes = {{}};
            const transitionItems = [];

            const width = 760;
            const y = 135;
            const radius = 36;
            const leftPad = 90;
            const rightPad = 90;
            const spacing = model.states.length > 1
                ? (width - leftPad - rightPad) / (model.states.length - 1)
                : 0;

            const pos = {{}};
            model.states.forEach((state, i) => {{
                pos[state] = {{ x: leftPad + i * spacing, y }};
            }});

            const mk = (tag, attrs = {{}}) => {{
                const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
                Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, String(v)));
                return el;
            }};

            const defs = mk("defs");
            const marker = mk("marker", {{
                id: "pda-arrow",
                markerWidth: 10,
                markerHeight: 10,
                refX: 8,
                refY: 3,
                orient: "auto",
                markerUnits: "strokeWidth",
            }});
            marker.appendChild(mk("path", {{ d: "M0,0 L0,6 L9,3 z", fill: "#7da7c7" }}));
            defs.appendChild(marker);
            svg.appendChild(defs);

            const edgeLabelMap = {{}};
            model.transitions.forEach((tr) => {{
                const key = `${{tr.from}}|${{tr.to}}`;
                if (!edgeLabelMap[key]) edgeLabelMap[key] = [];
                edgeLabelMap[key].push(tr.label);
            }});

            const seenEdge = new Set();
            model.transitions.forEach((tr) => {{
                const key = `${{tr.from}}|${{tr.to}}`;
                if (seenEdge.has(key)) return;
                seenEdge.add(key);

                const src = pos[tr.from];
                const dst = pos[tr.to];
                if (!src || !dst) return;

                let edge;
                let lx;
                let ly;
                if (tr.from === tr.to) {{
                    const d = `M ${{src.x - radius*0.55}} ${{src.y - radius*0.88}} C ${{src.x - radius*1.45}} ${{src.y - radius*2.15}}, ${{src.x + radius*1.45}} ${{src.y - radius*2.15}}, ${{src.x + radius*0.55}} ${{src.y - radius*0.88}}`;
                    edge = mk("path", {{ d, class: "pda-edge", "data-key": key, "marker-end": "url(#pda-arrow)" }});
                    lx = src.x;
                    ly = src.y - radius * 2.15;
                }} else {{
                    edge = mk("line", {{
                        x1: src.x + radius,
                        y1: src.y,
                        x2: dst.x - radius,
                        y2: dst.y,
                        class: "pda-edge",
                        "data-key": key,
                        "marker-end": "url(#pda-arrow)",
                    }});
                    lx = (src.x + dst.x) / 2;
                    ly = src.y - 16;
                }}

                svg.appendChild(edge);
                edgeNodes[key] = edge;

                const label = mk("text", {{ x: lx, y: ly, class: "pda-edge-label" }});
                const joined = (edgeLabelMap[key] || []).join(" | ");
                label.textContent = joined || `${{tr.from}} -> ${{tr.to}}`;
                svg.appendChild(label);
            }});

            model.states.forEach((state) => {{
                const p = pos[state];
                if (!p) return;
                const circle = mk("circle", {{
                    cx: p.x,
                    cy: p.y,
                    r: radius,
                    class: `pda-state${{model.accept.includes(state) ? " accept" : ""}}`,
                    "data-state": state,
                }});
                svg.appendChild(circle);

                if (model.accept.includes(state)) {{
                    svg.appendChild(mk("circle", {{
                        cx: p.x,
                        cy: p.y,
                        r: radius - 6,
                        fill: "none",
                        stroke: "#8bcfb3",
                        "stroke-width": 1.5,
                    }}));
                }}

                const t = mk("text", {{ x: p.x, y: p.y + 1, class: "pda-label" }});
                t.textContent = state;
                svg.appendChild(t);

                stateNodes[state] = circle;
            }});

            const start = pos[model.start];
            if (start) {{
                svg.appendChild(mk("line", {{
                    x1: start.x - 76,
                    y1: start.y,
                    x2: start.x - radius,
                    y2: start.y,
                    class: "pda-edge",
                    "marker-end": "url(#pda-arrow)",
                }}));
            }}

            model.transitions.forEach((tr, i) => {{
                const li = document.createElement("li");
                li.textContent = `${{tr.from}}, ${{tr.label}}`;
                listEl.appendChild(li);
                transitionItems.push(li);
            }});

            let pointer = 0;
            let phase = 0;
            let timer = null;
            let delay = 1000;

            const clearActive = () => {{
                Object.values(stateNodes).forEach((n) => n.classList.remove("active"));
                Object.values(edgeNodes).forEach((n) => n.classList.remove("active"));
                transitionItems.forEach((n) => n.classList.remove("active"));
            }};

            const resetView = () => {{
                clearActive();
                pointer = 0;
                phase = 0;
                currentEl.textContent = "Press Play to start transition walkthrough.";
            }};

            const step = () => {{
                if (!model.transitions.length) {{
                    currentEl.textContent = "No transitions available.";
                    stop();
                    return;
                }}

                if (pointer >= model.transitions.length) {{
                    currentEl.textContent = "Walkthrough complete.";
                    stop();
                    return;
                }}

                const tr = model.transitions[pointer];
                const edgeKey = `${{tr.from}}|${{tr.to}}`;
                clearActive();

                if (phase === 0) {{
                    if (stateNodes[tr.from]) stateNodes[tr.from].classList.add("active");
                    currentEl.textContent = `State highlight: ${{tr.from}}`;
                    phase = 1;
                }} else {{
                    if (stateNodes[tr.to]) stateNodes[tr.to].classList.add("active");
                    if (edgeNodes[edgeKey]) edgeNodes[edgeKey].classList.add("active");
                    if (transitionItems[pointer]) transitionItems[pointer].classList.add("active");
                    currentEl.textContent = `Transition: ${{tr.from}} -- [${{tr.label}}] -> ${{tr.to}}`;
                    pointer += 1;
                    phase = 0;
                }}
            }};

            const play = () => {{
                if (timer) return;
                timer = setInterval(step, delay);
            }};

            const stop = () => {{
                if (!timer) return;
                clearInterval(timer);
                timer = null;
            }};

            playBtn.addEventListener("click", play);
            pauseBtn.addEventListener("click", stop);
            resetBtn.addEventListener("click", () => {{
                stop();
                resetView();
            }});
            speedInput.addEventListener("input", (e) => {{
                const speed = Number(e.target.value);
                delay = 1450 - speed * 110;
                if (timer) {{
                    stop();
                    play();
                }}
            }});

            resetView();
        </script>
    """

    components.html(anim_html, height=560, scrolling=False)


def inject_styles(theme: Dict[str, str]) -> None:
        root_vars = f"""
                :root {{
                        --theme-bg-a: {theme['bg_a']};
                        --theme-bg-b: {theme['bg_b']};
                        --theme-bg-c: {theme['bg_c']};
                        --theme-surface: {theme['surface']};
                        --theme-surface-soft: {theme['surface_soft']};
                        --theme-border: {theme['border']};
                        --theme-accent: {theme['accent']};
                        --theme-accent-soft: {theme['accent_soft']};
                        --theme-text: {theme['text']};
                        --theme-text-muted: {theme['text_muted']};
                }}
        """

        st.markdown(
                """
                <style>
                    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=IBM+Plex+Mono:wght@400;600&display=swap');
                """
                + root_vars
                + """
                    .stApp {
                        background:
                            radial-gradient(1200px 620px at -10% -15%, rgba(157, 224, 216, 0.26), transparent 60%),
                            radial-gradient(1100px 600px at 115% 5%, rgba(255, 214, 173, 0.28), transparent 62%),
                            linear-gradient(145deg, var(--theme-bg-a) 0%, var(--theme-bg-b) 48%, var(--theme-bg-c) 100%);
                        color: var(--theme-text);
                        font-family: 'Space Grotesk', sans-serif;
                    }

                    .main .block-container {
                        background: color-mix(in srgb, var(--theme-surface) 78%, transparent);
                        border: 1px solid color-mix(in srgb, var(--theme-border) 40%, transparent);
                        border-radius: 20px;
                        box-shadow: 0 12px 30px rgba(86, 136, 159, 0.12);
                        padding-top: 1.1rem;
                        padding-bottom: 1.5rem;
                        max-width: 1180px;
                        margin: 0 auto;
                        animation: riseIn 700ms ease-out;
                    }

                    @keyframes riseIn {
                        from { opacity: 0; transform: translateY(18px); }
                        to { opacity: 1; transform: translateY(0); }
                    }

                    h1, h2, h3 {
                        text-align: center;
                        color: var(--theme-text);
                    }

                    p, label {
                        color: var(--theme-text-muted);
                    }

                    .stTextArea > div,
                    .stTextInput > div {
                        max-width: 920px;
                        margin-left: auto;
                        margin-right: auto;
                    }

                    [data-testid="column"] > div {
                        max-width: 620px;
                        margin-left: auto;
                        margin-right: auto;
                    }

                    [data-testid="stHorizontalBlock"] {
                        justify-content: center;
                    }

                    [data-testid="stDataFrame"],
                    [data-testid="stGraphVizChart"] {
                        max-width: 980px;
                        margin-left: auto;
                        margin-right: auto;
                    }

                    .hero {
                        border: 1px solid color-mix(in srgb, var(--theme-border) 54%, transparent);
                        border-radius: 16px;
                        padding: 1rem 1.2rem;
                        background: linear-gradient(120deg, var(--theme-surface-soft), var(--theme-accent-soft));
                        box-shadow: 0 12px 24px rgba(94, 148, 172, 0.16);
                        margin-bottom: 1rem;
                        text-align: center;
                    }

                    .hero h1 {
                        margin: 0;
                        font-size: 1.7rem;
                        letter-spacing: 0.02em;
                        color: var(--theme-text);
                    }

                    .hero p {
                        margin: 0.4rem 0 0;
                        color: var(--theme-text-muted);
                    }

                    .chip {
                        display: inline-block;
                        margin: 0 0.4rem 0.4rem 0;
                        padding: 0.28rem 0.6rem;
                        border-radius: 999px;
                        background: color-mix(in srgb, var(--theme-accent-soft) 80%, white);
                        border: 1px solid color-mix(in srgb, var(--theme-border) 62%, transparent);
                        color: var(--theme-text);
                        font-size: 0.8rem;
                        animation: pulseGlow 2.2s ease-in-out infinite;
                    }

                    .mono {
                        font-family: 'IBM Plex Mono', monospace;
                        white-space: pre-wrap;
                        background: color-mix(in srgb, var(--theme-surface-soft) 90%, white);
                        border: 1px solid color-mix(in srgb, var(--theme-border) 58%, transparent);
                        border-radius: 12px;
                        padding: 0.75rem;
                        color: var(--theme-text);
                        max-width: 920px;
                        margin-left: auto;
                        margin-right: auto;
                    }

                    .stTextArea [data-baseweb="base-input"] {
                        border-radius: 12px;
                        overflow: hidden;
                        background: var(--theme-surface);
                        border: 1px solid color-mix(in srgb, var(--theme-border) 65%, transparent);
                        box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.75);
                    }

                    .stTextArea textarea {
                        background: var(--theme-surface) !important;
                        color: var(--theme-text) !important;
                        caret-color: var(--theme-accent) !important;
                        border: 0 !important;
                        border-radius: 12px !important;
                        scrollbar-color: color-mix(in srgb, var(--theme-border) 72%, transparent) var(--theme-surface);
                    }

                    .stTextArea textarea::-webkit-resizer,
                    .stTextArea textarea::-webkit-scrollbar-corner {
                        background: var(--theme-surface);
                        border: 0;
                    }

                    .stTextArea textarea:focus {
                        outline: none;
                        box-shadow: inset 0 0 0 1px color-mix(in srgb, var(--theme-accent) 52%, transparent);
                    }

                    .stButton > button {
                        background: linear-gradient(145deg, var(--theme-surface-soft), var(--theme-accent-soft));
                        color: var(--theme-text);
                        border: 1px solid color-mix(in srgb, var(--theme-border) 70%, transparent);
                        border-radius: 10px;
                        font-weight: 600;
                    }

                    .stButton > button:hover {
                        border-color: color-mix(in srgb, var(--theme-accent) 70%, transparent);
                        box-shadow: 0 6px 14px rgba(92, 144, 170, 0.2);
                    }

                    @keyframes pulseGlow {
                        0% { box-shadow: 0 0 0 rgba(108, 174, 200, 0.0); }
                        50% { box-shadow: 0 0 14px rgba(108, 174, 200, 0.24); }
                        100% { box-shadow: 0 0 0 rgba(108, 174, 200, 0.0); }
                    }
                </style>
                """,
                unsafe_allow_html=True,
        )


def render_cfg_summary(cfg: Dict[str, Any]) -> None:
    st.markdown("### CFG Summary")
    st.write(f"Start symbol: {cfg['start_symbol']}")

    st.markdown("Variables")
    variables = cast(List[str], cfg["variables"])
    if variables:
        chips = " ".join(f"<span class='chip'>Variable: {html.escape(v)}</span>" for v in variables)
        st.markdown(chips, unsafe_allow_html=True)
    else:
        st.info("No variables found.")

    st.markdown("Terminals")
    terminals = cast(List[str], cfg["terminals"])
    if terminals:
        chips = " ".join(f"<span class='chip'>Terminal: {html.escape(t)}</span>" for t in terminals)
        st.markdown(chips, unsafe_allow_html=True)
    else:
        st.info("No terminals found.")

    st.markdown("Productions")
    productions = cast(List[Production], cfg["productions"])
    prod_text = "\n".join(f"{p.lhs} -> {symbols_to_text(p.rhs)}" for p in productions)
    st.markdown(f"<div class='mono'>{html.escape(prod_text)}</div>", unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(page_title="CFG ⇄ PDA Visual Converter", page_icon="🔁", layout="wide")

    theme_base = str(st.get_option("theme.base") or "light").lower()
    theme = DARK_THEME if theme_base == "dark" else LIGHT_THEME
    inject_styles(theme)

    st.markdown(
        """
        <div class="hero">
          <h1>CFG ⇄ PDA Visual Converter</h1>
          <p>Convert Context-Free Grammars to PDAs, inspect transition mechanics, and recover a CFG from generated PDA-style transitions.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "last_pda" not in st.session_state:
        st.session_state.last_pda = None
    if "last_cfg" not in st.session_state:
        st.session_state.last_cfg = None
    if "last_cfg_from_pda" not in st.session_state:
        st.session_state.last_cfg_from_pda = None
    if "active_result_view" not in st.session_state:
        st.session_state.active_result_view = None

    default_cfg = "S -> a S b | ε"
    default_pda = "δ(q₁, ε, S) = (q₁, [b S a])\nδ(q₁, a, a) = (q₁, [ε])"

    if "cfg_text_input" not in st.session_state:
        st.session_state.cfg_text_input = default_cfg
    if "pda_text_input" not in st.session_state:
        st.session_state.pda_text_input = default_pda

    col_cfg, col_pda = st.columns(2, gap="large")

    with col_cfg:
        st.subheader("1) CFG -> PDA")
        st.caption("Quick CFG symbols")

        symbol_rows = [
            [("S", "S"), ("A", "A"), ("B", "B"), ("a", "a"), ("b", "b")],
            [("->", "->"), ("|", "|"), ("ε", "ε"), ("(", "("), (")", ")"), ("New Line", "\n")],
        ]

        for row_i, row in enumerate(symbol_rows):
            symbol_cols = st.columns(len(row))
            for col_i, (label, token) in enumerate(row):
                if symbol_cols[col_i].button(
                    label,
                    key=f"cfg_sym_{row_i}_{col_i}",
                    use_container_width=True,
                ):
                    st.session_state.cfg_text_input = append_cfg_token(
                        str(st.session_state.cfg_text_input), token
                    )

        # Keep textareas aligned: PDA keypad has one additional symbol row.
        st.markdown("<div style='height: 56px;'></div>", unsafe_allow_html=True)

        helper_cols = st.columns(2)
        with helper_cols[0]:
            if st.button("Add Space", key="cfg_add_space", use_container_width=True):
                st.session_state.cfg_text_input = append_cfg_token(
                    str(st.session_state.cfg_text_input), " "
                )
        with helper_cols[1]:
            if st.button("Clear CFG", key="cfg_clear_text", use_container_width=True):
                st.session_state.cfg_text_input = ""

        cfg_text = st.text_area(
            "Grammar format: one production per line, e.g. S -> a S b | ε",
            key="cfg_text_input",
            height=180,
        )

        left_actions = st.columns(2)
        with left_actions[0]:
            run_cfg_btn = st.button("Convert CFG to PDA", use_container_width=True)
        with left_actions[1]:
            example_btn = st.button("Load Example CFG", use_container_width=True)

    with col_pda:
        st.subheader("2) PDA -> CFG (subset mode)")
        st.caption("Quick PDA symbols")

        pda_symbol_rows = [
            [("δ", "δ"), (",", ","), ("(", "("), (")", ")"), ("[", "["), ("]", "]")],
            [("=", "="), ("->", "->"), ("ε", "ε"), ("q₀", "q₀"), ("q₁", "q₁"), ("q_f", "q_f")],
            [("S", "S"), ("A", "A"), ("a", "a"), ("b", "b"), ("Z₀", "Z₀"), ("New Line", "\n")],
        ]

        for row_i, row in enumerate(pda_symbol_rows):
            symbol_cols = st.columns(len(row))
            for col_i, (label, token) in enumerate(row):
                if symbol_cols[col_i].button(
                    label,
                    key=f"pda_sym_{row_i}_{col_i}",
                    use_container_width=True,
                ):
                    st.session_state.pda_text_input = append_pda_token(
                        str(st.session_state.pda_text_input), token
                    )

        pda_helpers = st.columns(2)
        with pda_helpers[0]:
            if st.button("Add Space", key="pda_add_space", use_container_width=True):
                st.session_state.pda_text_input = append_pda_token(
                    str(st.session_state.pda_text_input), " "
                )
        with pda_helpers[1]:
            if st.button("Clear PDA", key="pda_clear_text", use_container_width=True):
                st.session_state.pda_text_input = ""

        pda_text = st.text_area(
            "Transition format: δ(from, input, pop) = (to, [push])",
            key="pda_text_input",
            height=180,
        )

        right_actions = st.columns(2)
        with right_actions[0]:
            run_pda_btn = st.button("Convert PDA to CFG", use_container_width=True)
        with right_actions[1]:
            use_generated_btn = st.button("Use Generated PDA", use_container_width=True)

    if example_btn:
        cfg_text = "S -> a S b | ε\nA -> a A | a"
        run_cfg_btn = True

    if use_generated_btn:
        if st.session_state.last_pda:
            pda_text = pda_to_text(st.session_state.last_pda)
            run_pda_btn = True
        else:
            st.warning("Generate a PDA from CFG first.")

    if run_cfg_btn:
        try:
            cfg = parse_cfg(cfg_text)
            pda = cfg_to_pda(cfg)
            st.session_state.last_cfg = cfg
            st.session_state.last_pda = pda
            st.session_state.active_result_view = "cfg_to_pda"
        except ValueError as err:
            st.error(str(err))

    if run_pda_btn:
        try:
            transitions = parse_pda_transitions(pda_text)
            cfg_back = pda_to_cfg_subset(transitions)
            st.session_state.last_cfg_from_pda = cfg_back
            st.session_state.active_result_view = "pda_to_cfg"
        except ValueError as err:
            st.error(str(err))

    if (
        st.session_state.active_result_view == "pda_to_cfg"
        and st.session_state.last_cfg_from_pda is not None
    ):
        cfg_back = cast(Dict[str, Any], st.session_state.last_cfg_from_pda)

        st.success("PDA subset transitions converted back to CFG.")
        st.markdown("### Recovered CFG")
        recovered = "\n".join(cast(List[str], cfg_back["lines"]))
        st.markdown(f"<div class='mono'>{html.escape(recovered)}</div>", unsafe_allow_html=True)

        st.markdown("### Reconstruction Steps")
        for step in cast(List[str], cfg_back["steps"]):
            st.markdown(f"- {step}")
    elif (
        st.session_state.active_result_view == "cfg_to_pda"
        and st.session_state.last_pda is not None
        and st.session_state.last_cfg is not None
    ):
        cfg = cast(Dict[str, Any], st.session_state.last_cfg)
        pda = cast(Dict[str, Any], st.session_state.last_pda)

        st.success("CFG converted to PDA successfully.")
        c1, c2 = st.columns(2, gap="large")
        with c1:
            render_cfg_summary(cfg)
        with c2:
            st.markdown("### PDA Visualization")
            render_graphviz(pda, theme)

        s1, s2 = st.columns([1, 1], gap="large")
        with s1:
            st.markdown("### Step-by-step Conversion")
            for step in cast(List[str], pda["steps"]):
                st.markdown(f"- {step}")
        with s2:
            st.markdown("### PDA Walkthrough Animation")
            render_pda_transition_walkthrough(pda, theme)

        st.markdown("### PDA Transition Table")
        render_transition_table(cast(List[Dict[str, Any]], pda["transitions"]))

        st.markdown("### Stack Animation (Push/Pop View)")
        transitions = cast(List[Dict[str, Any]], pda["transitions"])
        events = build_stack_events(transitions)

        use_input_run = st.checkbox(
            "Animate using a specific input string run",
            value=False,
            help="If the string is accepted by generated PDA, stack animation follows that accepting run.",
            key="runtime_anim_toggle",
        )
        show_string_tracker = False
        input_run_text = st.text_input(
            "Input string for runtime animation (use ε for empty string)",
            value="",
            disabled=not use_input_run,
            key="runtime_anim_input",
        )

        if use_input_run:
            cleaned_input = input_run_text.strip()
            normalized_input = "" if normalize_epsilon(cleaned_input) == "ε" else cleaned_input
            run_result = find_accepting_run(pda, normalized_input)
            if run_result["accepted"]:
                display_value = normalized_input if normalized_input else "ε"
                st.success(f"Input '{display_value}' is accepted. Animation now shows this accepting run.")
                events = build_stack_events(
                    transitions,
                    trace=cast(List[Dict[str, Any]], run_result["trace"]),
                    input_string=normalized_input,
                    display_input_only=False,
                )
                show_string_tracker = bool(normalized_input)
            else:
                display_value = normalized_input if normalized_input else "ε"
                st.warning(
                    f"Input '{display_value}' is not accepted by generated PDA. "
                    "Showing default transition animation instead."
                )

        render_stack_animation(events, theme, show_string_tracker=show_string_tracker)

        st.markdown("### Generated PDA Text")
        st.code(pda_to_text(pda), language="text")


if __name__ == "__main__":
    main()
