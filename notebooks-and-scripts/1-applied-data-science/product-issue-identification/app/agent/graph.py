"""A bounded investigation graph for a single user question."""

import json
import os
import re
from time import perf_counter
from typing import TypedDict

import requests
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph

from .evidence import named_pair, summary, unsupported_quote, wants_quote
from .prompts import SYSTEM_PROMPT
from .tools import build_tools

MAX_CALLS = 5
MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b-instruct-2507-q4_K_M")


class State(TypedDict, total=False):
    question: str
    messages: list
    evidence: list[dict]
    answer: str
    status: str
    trace: list[dict]
    retried: bool


def stop(status, answer):
    """Return a terminal state update without discarding earlier evidence."""
    return {"status": status, "answer": answer}


def build_graph(model=None, *, retry=True):
    """Compile a graph using a local chat model or an injected test model."""
    tools = {tool.name: tool for tool in build_tools()}
    if model is None:
        model = ChatOllama(
            model=MODEL,
            base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
            reasoning=False, temperature=0, num_ctx=4096,
            client_kwargs={"timeout": 120, "trust_env": False},
        )
    chat = model.bind_tools(list(tools.values()))

    labels = tools["get_issue_statistics"].args["topic_label"]["enum"]

    def start(state):
        question = state["question"].strip()
        if not question:
            raise ValueError("Enter a question.")
        return {"messages": [SystemMessage(content=SYSTEM_PROMPT),
                             HumanMessage(content=question)],
                "trace": [], "retried": False, "evidence": [], "answer": "", "status": "running"}

    def check_evidence(state):
        """Format verified predictions, named comparisons and customer quotes."""
        question = state["question"]
        evidence = state["evidence"]
        if len(evidence) == 1 and evidence[0]["name"] == "predict_sentiment":
            # The tool already validated the scores. No generated quote is needed.
            prediction = evidence[0]["result"]
            label = prediction["sentiment"].title()
            score = prediction["confidence"]
            return stop("answered", f"Predicted sentiment: {label}. Top model score: {score:.2%}.")

        trace = list(state["trace"])
        records = list(evidence)

        def retrieve(name, **args):
            started = perf_counter()
            result = tools[name].invoke(args)
            trace.append({"step": name, "source": "evidence_rule",
                          "seconds": round(perf_counter() - started, 4)})
            records.append({"name": name, "args": args, "result": result})
            return result

        pair = named_pair(question, labels)
        if pair and "sentiment" not in question.lower():
            rows = retrieve("compare_issues", topic_labels=pair)
            if wants_quote(question) or re.search(r"\bexamples?\b", question, re.I):
                parts = []
                for row in rows:
                    reviews = retrieve("get_representative_reviews",
                                       topic_label=row["topic_label"])
                    quote = next((r["analysis_text"] for r in reviews
                                  if isinstance(r.get("analysis_text"), str)
                                  and r["analysis_text"].strip()), None)
                    if not quote:
                        return {"trace": trace, "evidence": records,
                                **stop("no_data", "Missing customer quote for "
                                       + row["topic_label"] + ".")}
                    parts.append(summary([row]) + f'\nCustomer quote: “{quote}”')
                answer = "\n\n".join(parts)
            else:
                answer = summary(rows)
            return {"trace": trace, "evidence": records, **stop("answered", answer)}

        if wants_quote(question) and len(evidence) == 1:
            first = evidence[0]
            if first["name"] == "rank_issues" and len(first["result"]) == 1:
                row = first["result"][0]
            elif first["name"] == "get_issue_statistics":
                row = first["result"]
            else:
                return {}
            result = retrieve("get_representative_reviews", topic_label=row["topic_label"])
            updates = {"trace": trace, "evidence": records}
            if not result:
                return {**updates, **stop("no_data", "No exported quote for this topic.")}
            answer = summary([row]) + '\nCustomer quote: “' + result[0]["analysis_text"] + '”'
            return {**updates, **stop("answered", answer)}
        return {}

    def decide(state):
        started = perf_counter()
        reply = chat.invoke(state["messages"])
        meta = reply.response_metadata
        event = {"step": "model", "seconds": round(perf_counter() - started, 3),
                 "tokens": meta.get("eval_count"), "calls": len(reply.tool_calls)}
        for key in ("load_duration", "prompt_eval_duration", "eval_duration"):
            if isinstance(meta.get(key), (int, float)):
                event[key + "_ms"] = round(meta[key] / 1e6, 1)
        trace = [*state["trace"], event]

        def finish(status, text):
            return {**stop(status, text), "trace": trace}

        if reply.invalid_tool_calls or meta.get("done_reason") == "length":
            return finish("invalid", "Incomplete model response. Try a narrower question.")
        if not reply.tool_calls:
            if not state["evidence"]:
                return finish("no_data", "Ask about review topics or provide a review to classify.")
            answer = reply.text.rsplit("</think>", 1)[-1].strip()
            if not answer or "<think>" in answer:
                return finish("invalid", "No complete answer was returned.")
            if unsupported_quote(answer, state["evidence"], labels):
                return finish("unverified", "Unable to verify the quotation against the exports.")
            if wants_quote(state["question"]):
                reviews = [item for item in state["evidence"]
                           if item["name"] == "get_representative_reviews"]
                if not reviews:
                    return finish("unverified", "No customer quote was retrieved.")
                answer = "\n".join(
                    f'{item["args"]["topic_label"]} — “{row["analysis_text"]}”'
                    for item in reviews for row in item["result"]
                )
                if not answer:
                    return finish("no_data", "No exported reviews for this topic.")
            return finish("answered", answer)

        if len(state["evidence"]) + len(reply.tool_calls) > MAX_CALLS:
            return finish("limit", "Tool limit reached. Please narrow the question.")

        request = AIMessage(content="", tool_calls=reply.tool_calls)
        messages = [*state["messages"], request]
        problems = []
        for call in reply.tool_calls:
            name, args = call["name"], call["args"]
            if name not in tools:
                problems.append({"tool": name, "error": "unknown_tool"})
                continue
            expected = set(tools[name].args)
            if set(args) != expected:
                problems.append({"tool": name, "error": "argument_keys",
                                 "missing": sorted(expected - set(args)),
                                 "extra": sorted(set(args) - expected)})
        if problems:
            event["rejected"] = problems
            if not retry or state["retried"]:
                return finish("invalid", "Invalid tool request. See trace for details.")
            event["retry"] = True
            # Reject the complete batch before executing any tool.
            errors = {item["tool"]: item for item in problems}
            for call in reply.tool_calls:
                name = call["name"]
                if name not in tools:
                    hint = "Unknown tool. Use only the available functions."
                elif name in errors:
                    hint = "Required keys: " + ", ".join(tools[name].args)
                else:
                    hint = "Another call in this batch was invalid."
                messages.append(ToolMessage(
                    name=name, tool_call_id=call["id"], status="error",
                    content="Batch skipped. " + hint + " Retry one valid call."
                ))
            return {"messages": messages, "trace": trace, "retried": True,
                    "status": "retry"}
        return {"messages": messages, "trace": trace, "status": "running"}

    def execute(state):
        messages = state["messages"].copy()
        evidence = state["evidence"].copy()
        trace = state["trace"].copy()

        def fail(status, message):
            return {**stop(status, message), "trace": trace, "evidence": evidence}

        for call in state["messages"][-1].tool_calls:
            name, args = call["name"], call["args"]
            if any(row["name"] == name and row["args"] == args for row in evidence):
                return fail("repeated", "Duplicate call stopped. Please narrow the question.")
            if name == "predict_sentiment":
                text = args["text"]
                if not isinstance(text, str) or text.strip() not in state["question"]:
                    return fail("invalid", "Provide the exact review to classify.")
            started = perf_counter()
            try:
                result = tools[name].invoke(args)
            except requests.RequestException:
                return fail("unavailable", "Check the sentiment API and try again.")
            except (TypeError, ValueError, KeyError):
                return fail("invalid", "Check the requested values and tool output.")
            finally:
                trace.append({"step": name, "seconds": round(perf_counter() - started, 4)})
            evidence.append({"name": name, "args": args, "result": result})
            messages.append(ToolMessage(content=json.dumps(result, ensure_ascii=False),
                                        name=name, tool_call_id=call["id"]))
        return {"messages": messages, "evidence": evidence, "trace": trace}

    graph = StateGraph(State)
    graph.add_node("start", start)
    graph.add_node("decide", decide)
    graph.add_node("execute", execute)
    graph.add_edge(START, "start")
    graph.add_node("check_evidence", check_evidence)
    graph.add_edge("start", "check_evidence")
    graph.add_conditional_edges(
        "check_evidence", lambda s: "decide" if s["status"] == "running" else END
    )
    graph.add_conditional_edges(
        "decide", lambda s: {"retry": "decide", "running": "execute"}.get(s["status"], END)
    )
    graph.add_conditional_edges(
        "execute", lambda s: "check_evidence" if s["status"] == "running" else END
    )
    return graph.compile()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, choices=range(1, 11), default=1)
    parser.add_argument("--no-retry", action="store_true")
    parser.add_argument("question", nargs="*")
    options = parser.parse_args()
    question = " ".join(options.question) or (
        "Which topic has the highest negative share? "
        "Give its review count and one customer quote from that topic."
    )
    print(question)
    graph = build_graph(retry=not options.no_retry)
    for i in range(options.repeat):
        started = perf_counter()
        state = graph.invoke({"question": question})
        print(f"Run {i + 1} | {state['status']} | {perf_counter() - started:.2f}s")
        for event in state["trace"]:
            print(json.dumps(event))
        print("Evidence:", json.dumps(state["evidence"], ensure_ascii=False))
        print("Answer:", state["answer"])
