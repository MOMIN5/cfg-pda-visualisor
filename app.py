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


def render_graphviz(pda: Dict[str, Any]) -> None:
    states = cast(List[str], pda["states"])
    accept_states = set(cast(List[str], pda["accept_states"]))
    transitions = cast(List[Dict[str, Any]], pda["transitions"])
    start_state = str(pda["start_state"])

    lines = [
        "digraph PDA {",
        "  rankdir=LR;",
        "  labelloc=t;",
        "  label=\"Generated PDA from Input CFG\";",
        "  bgcolor=\"transparent\";",
        "  node [shape=circle, style=filled, fillcolor=\"#e2f1fb\", color=\"#6ca9c7\", fontcolor=\"#1b3f52\"];",
    ]

    for state in states:
        if state in accept_states:
            lines.append(
                f"  {state} [label=\"{state}\", peripheries=2, fillcolor=\"#e5f7ef\", color=\"#74b99c\"];"
            )
        else:
            lines.append(f"  {state} [label=\"{state}\"];")

    lines.append("  phantom [shape=point, width=0.1, label=\"\"];")
    lines.append(f"  phantom -> {start_state};")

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
            lines.append(f"  {src} -> {dst} [label=\"{label_text}\"];")

    for state, labels in loop_labels.items():
        compact_label = "\\l".join(labels) + "\\l"
        lines.append(
            f"  {state} -> {state} [label=\"{compact_label}\", fontsize=10, labeldistance=2.1, loopdist=1.9];"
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


def build_stack_events(
    transitions: List[Dict[str, Any]],
    trace: Optional[List[Dict[str, Any]]] = None,
    input_string: str = "",
    display_input_only: bool = False,
    input_symbols: Optional[Set[str]] = None,
) -> List[Dict[str, str]]:
    hidden_stack_symbols = {"Z₀", "Z0", "$"}

    def should_show_symbol(symbol: str) -> bool:
        if symbol in hidden_stack_symbols:
            return False
        if not display_input_only:
            return True
        if input_symbols is None:
            return False
        return symbol in input_symbols

    if trace is not None:
        events: List[Dict[str, str]] = []
        read_index = 0

        for tr in trace:
            src = str(tr.get("from", "?"))
            dst = str(tr.get("to", "?"))
            input_sym = str(tr.get("input", "ε"))
            pop_symbol = str(tr.get("pop", "ε"))
            push_symbols = cast(List[str], tr.get("push", []))

            if pop_symbol != "ε" and should_show_symbol(pop_symbol):
                events.append(
                    {
                        "action": "pop",
                        "symbol": pop_symbol,
                        "label": f"{src} -> {dst}: pop {pop_symbol}",
                    }
                )

            for sym in push_symbols:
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
                        "action": "note",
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


def render_stack_animation(events: List[Dict[str, str]]) -> None:
    events_json = json.dumps(events)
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
            <div class="stack-frame">
                <div class="stack-title">Top</div>
                <div id="stack-view" class="stack-view"></div>
                <div class="stack-title">Bottom</div>
            </div>
        </div>

        <style>
            .stack-anim-wrap {{
                border: 1px solid rgba(117, 170, 194, 0.45);
                border-radius: 14px;
                padding: 0.8rem;
                background: linear-gradient(145deg, #f4fbff, #edf8f4);
            }}
            .stack-toolbar {{
                display: flex;
                flex-wrap: wrap;
                gap: 0.5rem;
                align-items: center;
                margin-bottom: 0.6rem;
            }}
            .stack-btn {{
                border: 1px solid rgba(106, 166, 192, 0.45);
                border-radius: 8px;
                background: linear-gradient(180deg, #e7f4fb, #dceff5);
                color: #1d4358;
                padding: 0.3rem 0.7rem;
                cursor: pointer;
            }}
            .stack-speed {{
                font-size: 0.86rem;
                color: #2f5a70;
                display: inline-flex;
                align-items: center;
                gap: 0.4rem;
                margin-left: auto;
            }}
            .speed-hint {{
                font-size: 0.74rem;
                color: #5f8293;
                font-weight: 600;
            }}
            .event-label {{
                min-height: 1.3rem;
                margin-bottom: 0.6rem;
                color: #24526a;
            }}
            .stack-frame {{
                border: 1px dashed rgba(108, 169, 199, 0.55);
                border-radius: 12px;
                padding: 0.6rem;
                background: rgba(255, 255, 255, 0.72);
            }}
            .stack-title {{
                color: #3f6980;
                font-size: 0.82rem;
                margin: 0.2rem 0;
            }}
            .stack-view {{
                min-height: 220px;
                display: flex;
                flex-direction: column-reverse;
                gap: 0.4rem;
                padding: 0.4rem;
            }}
            .stack-item {{
                background: linear-gradient(135deg, rgba(167, 222, 233, 0.45), rgba(176, 204, 244, 0.45));
                border: 1px solid rgba(108, 169, 199, 0.55);
                border-radius: 8px;
                color: #1f4256;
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
                    }} else if (stack.length) {{
                        stack.pop();
                    }}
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
        </script>
        """
    components.html(animation_html, height=430, scrolling=False)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
          @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=IBM+Plex+Mono:wght@400;600&display=swap');

                    .stApp {
                        background:
                            radial-gradient(1200px 620px at -10% -15%, rgba(157, 224, 216, 0.34), transparent 60%),
                            radial-gradient(1100px 600px at 115% 5%, rgba(255, 214, 173, 0.34), transparent 62%),
                            linear-gradient(145deg, #f5fbff 0%, #eef8f4 48%, #fff8ef 100%);
                        color: #1f4355;
                        font-family: 'Space Grotesk', sans-serif;
                    }

                    .main .block-container {
                        background: rgba(255, 255, 255, 0.70);
                        border: 1px solid rgba(103, 160, 186, 0.22);
                        border-radius: 18px;
                        box-shadow: 0 12px 30px rgba(86, 136, 159, 0.14);
                        padding-top: 1.1rem;
                        padding-bottom: 1.5rem;
                    }

          .block-container {
            animation: riseIn 700ms ease-out;
          }

          @keyframes riseIn {
            from { opacity: 0; transform: translateY(18px); }
            to { opacity: 1; transform: translateY(0); }
          }

          .hero {
                        border: 1px solid rgba(105, 166, 194, 0.35);
            border-radius: 16px;
            padding: 1rem 1.2rem;
                        background: linear-gradient(120deg, rgba(231, 246, 255, 0.92), rgba(232, 246, 240, 0.88));
                        box-shadow: 0 12px 24px rgba(94, 148, 172, 0.16);
            margin-bottom: 1rem;
          }

          .hero h1 {
            margin: 0;
            font-size: 1.7rem;
            letter-spacing: 0.02em;
                        color: #1c3f53;
          }

          .hero p {
            margin: 0.4rem 0 0;
                        color: #3a6072;
          }

          .chip {
            display: inline-block;
            margin: 0 0.4rem 0.4rem 0;
            padding: 0.28rem 0.6rem;
            border-radius: 999px;
                        background: rgba(152, 212, 229, 0.25);
                        border: 1px solid rgba(101, 164, 192, 0.5);
                        color: #21506a;
            font-size: 0.8rem;
            animation: pulseGlow 2.2s ease-in-out infinite;
          }

          .mono {
            font-family: 'IBM Plex Mono', monospace;
            white-space: pre-wrap;
                        background: rgba(247, 253, 255, 0.96);
                        border: 1px solid rgba(116, 174, 201, 0.38);
            border-radius: 12px;
            padding: 0.75rem;
                        color: #1c4255;
          }

                    .stTextArea [data-baseweb="base-input"] {
                        border-radius: 12px;
                        overflow: hidden;
                                                background: #fcfeff;
                                                border: 1px solid rgba(110, 167, 193, 0.42);
                                                box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.75);
                    }

                    .stTextArea textarea {
                                                background: #fcfeff !important;
                                                color: #1f4255 !important;
                                                caret-color: #126c96 !important;
                        border: 0 !important;
                        border-radius: 12px !important;
                                                scrollbar-color: rgba(111, 173, 199, 0.7) #fcfeff;
                    }

                    .stTextArea textarea::-webkit-resizer {
                                                background: #fcfeff;
                        border: 0;
                    }

                    .stTextArea textarea::-webkit-scrollbar-corner {
                                                background: #fcfeff;
                    }

                    .stTextArea textarea:focus {
                        outline: none;
                                                box-shadow: inset 0 0 0 1px rgba(92, 164, 194, 0.45);
                    }

                                        .stButton > button {
                                                background: linear-gradient(145deg, #e7f4fb, #e8f5ee);
                                                color: #21485c;
                                                border: 1px solid rgba(104, 164, 192, 0.45);
                                                border-radius: 10px;
                                                font-weight: 600;
                                        }

                                        .stButton > button:hover {
                                                border-color: rgba(83, 148, 178, 0.7);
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
    inject_styles()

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

    default_cfg = "S -> a S b | ε"
    default_pda = "δ(q_loop, ε, S) = (q_loop, [b S a])\nδ(q_loop, a, a) = (q_loop, [ε])"

    col_cfg, col_pda = st.columns([1.25, 1], gap="large")

    with col_cfg:
        st.subheader("1) CFG -> PDA")
        cfg_text = st.text_area(
            "Grammar format: one production per line, e.g. S -> a S b | ε",
            value=default_cfg,
            height=180,
        )
        left_actions = st.columns(2)
        with left_actions[0]:
            run_cfg_btn = st.button("Convert CFG to PDA", use_container_width=True)
        with left_actions[1]:
            example_btn = st.button("Load Example CFG", use_container_width=True)

    with col_pda:
        st.subheader("2) PDA -> CFG (subset mode)")
        pda_text = st.text_area(
            "Transition format: δ(from, input, pop) = (to, [push])",
            value=default_pda,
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
        except ValueError as err:
            st.error(str(err))

    if st.session_state.last_pda is not None and st.session_state.last_cfg is not None:
        cfg = cast(Dict[str, Any], st.session_state.last_cfg)
        pda = cast(Dict[str, Any], st.session_state.last_pda)

        st.success("CFG converted to PDA successfully.")
        c1, c2 = st.columns(2, gap="large")
        with c1:
            render_cfg_summary(cfg)
        with c2:
            st.markdown("### PDA Visualization")
            render_graphviz(pda)

        st.markdown("### Step-by-step Conversion")
        for step in cast(List[str], pda["steps"]):
            st.markdown(f"- {step}")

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
                    display_input_only=True,
                    input_symbols=set(normalized_input),
                )
            else:
                display_value = normalized_input if normalized_input else "ε"
                st.warning(
                    f"Input '{display_value}' is not accepted by generated PDA. "
                    "Showing default transition animation instead."
                )

        render_stack_animation(events)

        st.markdown("### Generated PDA Text")
        st.code(pda_to_text(pda), language="text")

    if run_pda_btn:
        try:
            transitions = parse_pda_transitions(pda_text)
            cfg_back = pda_to_cfg_subset(transitions)

            st.success("PDA subset transitions converted back to CFG.")
            st.markdown("### Recovered CFG")
            recovered = "\n".join(cast(List[str], cfg_back["lines"]))
            st.markdown(f"<div class='mono'>{html.escape(recovered)}</div>", unsafe_allow_html=True)

            st.markdown("### Reconstruction Steps")
            for step in cast(List[str], cfg_back["steps"]):
                st.markdown(f"- {step}")
        except ValueError as err:
            st.error(str(err))


if __name__ == "__main__":
    main()
