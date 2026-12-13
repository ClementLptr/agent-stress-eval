import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Annotated

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict
from websockets.sync.server import serve

from agent_stress_eval.adapters import HttpTarget, LangGraphTarget, RunnableTarget, WebSocketTarget


class _EchoState(TypedDict):
    messages: Annotated[list, add_messages]


def test_langgraph_target_accepts_a_custom_message_graph():
    def reply(state):
        last = state["messages"][-1]
        return {"messages": [AIMessage(content=f"Noted: {last.content}")]}

    graph = StateGraph(_EchoState)
    graph.add_node("reply", reply)
    graph.add_edge(START, "reply")
    graph.add_edge("reply", END)
    target = LangGraphTarget(graph.compile(checkpointer=MemorySaver()), name="echo")
    turn = target.turn("hello", session_id="echo-1")
    assert turn.text == "Noted: hello"
    assert turn.graph_nodes == ["reply"]


def test_runnable_target():
    runnable = RunnableLambda(lambda payload: {"text": f"echo {payload['text']}", "tool_calls": []})
    turn = RunnableTarget(runnable).turn("ping", session_id="s")
    assert turn.text == "echo ping"


def test_http_target_against_a_local_server():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
            data = json.dumps({"text": f"echo {body['text']}", "tool_calls": [], "ttft_ms": 0.5}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        turn = HttpTarget(f"http://127.0.0.1:{port}/turn").turn("ping", session_id="http")
        assert turn.text == "echo ping"
        assert turn.ttft_ms == 0.5
    finally:
        server.shutdown()


def test_websocket_target_against_a_local_server():
    ready = threading.Event()
    holder: dict[str, int] = {}

    def handler(socket):
        raw = socket.recv()
        message = json.loads(raw)
        socket.send(json.dumps({"text": f"echo {message['text']}", "tool_calls": [], "ttft_ms": 0.2}))

    def serve_forever():
        with serve(handler, "127.0.0.1", 0) as server:
            holder["port"] = server.socket.getsockname()[1]
            ready.set()
            server.serve_forever()

    thread = threading.Thread(target=serve_forever, daemon=True)
    thread.start()
    assert ready.wait(3)
    turn = WebSocketTarget(f"ws://127.0.0.1:{holder['port']}").turn("ping", session_id="ws")
    assert turn.text == "echo ping"
