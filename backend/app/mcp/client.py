# client.py
import asyncio
import json
import os
from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient

# 添加项目根目录到 Python 路径
import sys
from pathlib import Path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from app.utils.logger import logger


load_dotenv()


class MCPManager:
    """MCP 客户端管理器"""
    
    def __init__(self, config_path: str = None):
        if config_path is None:
            config_path = os.path.join(os.path.dirname(__file__), "mcp.json")
        self.config_path = config_path
        self.client = None
        self.tools = []
    
    async def initialize(self):
        """初始化 MCP 客户端并加载所有工具"""
        try:
            # 1. 从 mcp.json 加载配置
            with open(self.config_path, "r", encoding="utf-8") as f:
                config = json.load(f)

            # 配置中的 mcpServers 部分
            raw_servers = config.get("mcpServers", {})
            
            if not raw_servers:
                logger.warning("⚠️ mcp.json 中没有配置任何 MCP 服务")
                return

            # 2. 为每个服务设置正确的 cwd 和绝对路径（mcp.json 中路径相对于 mcp 目录）
            mcp_dir = os.path.dirname(os.path.abspath(self.config_path))
            servers = {}
            load_errors = []
            
            for name, server_config in raw_servers.items():
                servers[name] = dict(server_config)  # 拷贝配置
                
                # 如果是 Python 脚本，将 args 中的相对路径转换为绝对路径
                if server_config.get("command") == "python":
                    # 用当前后端解释器启动，避免 PATH 中的 python 缺少 fastmcp 等依赖
                    servers[name]["command"] = sys.executable
                    args = servers[name].get("args", [])
                    new_args = []
                    for arg in args:
                        # 如果参数是相对路径（包含/或\），则转换为绝对路径
                        if "/" in arg or "\\" in arg:
                            abs_path = os.path.join(mcp_dir, arg)
                            new_args.append(abs_path)
                            logger.debug(f"  路径转换：{arg} -> {abs_path}")
                        else:
                            new_args.append(arg)
                    servers[name]["args"] = new_args
                
                # 检查环境变量是否已设置
                env_config = server_config.get("env", {})
                for env_key, env_value in env_config.items():
                    if env_value.startswith("${"):
                        actual_env_val = os.getenv(env_value[2:-1])
                        if not actual_env_val:
                            load_errors.append(f"MCP [{name}] 缺少必要的环境变量: {env_key}={env_value}")
                
                # 设置工作目录为 mcp 目录，确保相对路径正确解析
                servers[name]["cwd"] = mcp_dir
                logger.debug(f"  MCP 服务 [{name}]: cmd={server_config.get('command')}, args={servers[name].get('args')}")

            # 报告环境配置警告
            for err in load_errors:
                logger.warning(f"⚠️ {err}")

            try:
                self.client = MultiServerMCPClient(servers)
                self.tools = await self.client.get_tools()
            except Exception as e:
                import traceback
                tb = traceback.format_exc()
                logger.error(f"❌ MCP 客户端获取工具失败: {e}")
                logger.error(f"   详细堆栈:\n{tb[:1000]}")
                
                # 分析常见失败原因
                error_str = str(e).lower()
                if "npx" in error_str or "node" in error_str or "command not found" in error_str:
                    logger.error("💡 可能原因: npx/Node.js 未安装或不在系统 PATH 中")
                    logger.error("💡 解决方案: 安装 Node.js 后重启后端服务")
                elif "permission" in error_str or "eperm" in error_str.lower():
                    logger.error("💡 可能原因: npm 全局权限不足")
                    logger.error("💡 解决方案: 以管理员身份运行: npm install -g @amap/amap-maps-mcp-server")
                elif "key" in error_str or "api" in error_str:
                    logger.error("💡 可能原因: API Key 验证失败")
                    logger.error("💡 解决方案: 检查 AMAP_MAPS_API_KEY 环境变量是否正确设置")
                elif "timeout" in error_str:
                    logger.error("💡 可能原因: MCP 服务启动超时")
                    logger.error("💡 解决方案: 网络问题导致 npm 包下载缓慢，请检查网络连接后重试")
                
                self.tools = []
                # 不抛出异常，允许服务继续启动（即使没有工具）

            # 只显示工具数量，工具明细仅记录到 debug，避免启动日志刷屏
            logger.info(f"MCP 初始化完成，已加载 {len(self.tools)} 个工具")
            for tool in self.tools:
                logger.debug(f"   - {tool.name}: {tool.description}")
                
        except Exception as e:
            logger.error(f"MCP 客户端初始化失败：{e}")
            import traceback
            logger.error(traceback.format_exc())
            raise
    
    def get_tools(self):
        """获取所有已加载的工具"""
        return self.tools
    
    async def call_tool(self, tool_name: str, arguments: dict):
        """调用指定的工具"""
        if not self.client:
            raise RuntimeError("MCP 客户端未初始化")
        
        return await self.client.call_tool(tool_name, arguments)


async def main():
    """测试 MCP 客户端"""
    manager = MCPManager()
    await manager.initialize()

    # 列出所有工具
    tools = manager.get_tools()
    logger.info(f"✅ 已加载 {len(tools)} 个工具：")
    for tool in tools:
        logger.info(f"   - {tool.name}: {tool.description}")

if __name__ == "__main__":
    asyncio.run(main())