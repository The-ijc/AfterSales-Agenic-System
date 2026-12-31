import os

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from .sql_tools import get_product


load_dotenv()

api_key = os.getenv("LLM_API_KEY")
model_name = os.getenv("LLM_MODEL")
base_url = os.getenv("LLM_BASE_URL")

if not api_key or not model_name or not base_url:
    raise SystemExit("请检查 .env 中的三个 LLM_ 配置项")

model = ChatOpenAI(
    model=model_name,
    api_key=api_key,
    base_url=base_url,
)

tools = [get_product]
model_with_tools = model.bind_tools(tools)

system_prompt = SystemMessage(
    content=(
        "你是家电售后助手。先确认产品品牌、完整型号和问题现象。"
        "需要查询产品信息时，调用 get_product 工具，依据查询结果回答。"
        "目前没有接入说明书、订单和保修规则；"
        "不要编造维修步骤、订单信息或保修资格。"
    )
)


def ask_node(state: MessagesState):
    """调用模型，让模型回答或提出工具调用请求。"""
    response = model_with_tools.invoke(
        [system_prompt, *state["messages"]]
    )
    return {"messages": [response]}


def route_after_ask(state: MessagesState) -> str:
    """模型请求了工具就执行工具，否则结束本轮。"""
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tools"
    return END


workflow = StateGraph(MessagesState)
workflow.add_node("ask", ask_node)
workflow.add_node("tools", ToolNode(tools))

workflow.add_edge(START, "ask")
workflow.add_conditional_edges("ask", route_after_ask)
workflow.add_edge("tools", "ask")

graph = workflow.compile(checkpointer=InMemorySaver())


def main():
    config = {
        "configurable": {"thread_id": "demo_1"},
        "recursion_limit": 10,
    }

    print("售后 Agent 已启动，输入“退出”结束。")

    while True:
        try:
            user_text = input("请输入您的问题：").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if user_text == "退出":
            break
        if not user_text:
            continue

        try:
            result = graph.invoke(
                {"messages": [HumanMessage(content=user_text)]},
                config=config,
            )
        except Exception as exc:
            print(f"调用失败：{type(exc).__name__}")
            continue

        reply = result["messages"][-1]
        print(f"Agent：{reply.content}")


if __name__ == "__main__":
    main()