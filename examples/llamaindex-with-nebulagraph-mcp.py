import argparse
import asyncio
import os
import sys

from dotenv import load_dotenv
from llama_index.core.agent import ReActAgent, ReActChatFormatter
from llama_index.core.agent.react.prompts import REACT_CHAT_SYSTEM_HEADER
from llama_index.core.llms import ChatMessage
from llama_index.llms.openai_like import OpenAILike
from llama_index.tools.mcp import BasicMCPClient, McpToolSpec

load_dotenv()


# MCP Server Connection Parameters
MCP_HOST = os.getenv("MCP_HOST")
MCP_PORT = os.getenv("MCP_PORT")

SYSTEM_PROMPT = """\
你是一个NebulaGraph智能图数据库查询助手。

请使用工具来回答问题：

- 如果用户没有指定空间时你可以使用 `list_spaces` 工具列出所有空间
- 用户查询时使用 `get_space_schema` 工具获取空间的模式再进行查询。
- 你可以选择使用 `execute_query` 工具和 nGQL/OpenCypher 直接查询 NebulaGraph,使用 `execute_query` 工具时,注意使用nebula的ngql语法
- 或者，你可以使用 `find_path` 和 `find_neighbors` 工具从 NebulaGraph 获取信息。
"""


async def get_agent(tools: McpToolSpec):
    tools = await tools.to_tool_list_async()
    agent = ReActAgent.from_tools(
        llm=OpenAILike(
            model=os.getenv("OPENAI_MODEL"),
            api_base=os.getenv("OPENAI_ENDPOINT"),
            api_key=os.getenv("OPENAI_API_KEY"),
            is_chat_model=True,
        ),
        tools=list(tools),
        react_chat_formatter=ReActChatFormatter(
            system_header=SYSTEM_PROMPT + "\n" + REACT_CHAT_SYSTEM_HEADER,
        ),
        max_iterations=20,
        verbose=True,
    )
    return agent


async def handle_user_message(message_content: str, agent: ReActAgent):
    """处理用户消息并返回响应结果"""
    user_message = ChatMessage.from_str(role="user", content=message_content)
    response = await agent.achat(message=user_message.content)
    return response.response


async def main(query: str):
    """主函数：处理用户查询并返回结果"""
    mcp_tool = McpToolSpec(client=BasicMCPClient(f"http://{MCP_HOST}:{MCP_PORT}/sse"))

    agent = await get_agent(mcp_tool)
    try:
        result = await handle_user_message(query, agent)
        return result
    except Exception as e:
        error_msg = f"处理查询时发生错误: {type(e).__name__}: {e}"
        print(error_msg, file=sys.stderr)
        return None


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="NebulaGraph MCP 智能查询工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  python llamaindex-with-nebulagraph-mcp.py "查找person1到person5的最短路径"
  python llamaindex-with-nebulagraph-mcp.py "列出所有space"
  python llamaindex-with-nebulagraph-mcp.py "查询所有person节点"
        """
    )
    parser.add_argument(
        "query",
        type=str,
        help="要处理的查询字符串"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = asyncio.run(main(args.query))
    if result:
        print(result)
