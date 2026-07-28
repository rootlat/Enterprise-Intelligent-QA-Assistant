from fastmcp import FastMCP
from datetime import datetime
import pytz

mcp = FastMCP("TimeService")


@mcp.tool()
def get_current_time(timezone: str = "Asia/Shanghai") -> str:
    """
    获取指定时区的当前时间。

    Args:
        timezone: 时区名称，如 "Asia/Shanghai", "America/New_York"。默认为中国时区。
    """
    try:
        tz = pytz.timezone(timezone)
        now = datetime.now(tz)
        return now.strftime("%Y-%m-%d %H:%M:%S %Z")
    except Exception as e:
        return f"获取时间失败：{str(e)}"


@mcp.tool()
def get_current_date() -> str:
    """获取当前日期（北京时间）"""
    tz = pytz.timezone("Asia/Shanghai")
    now = datetime.now(tz)
    return now.strftime("%Y年%m月%d日")


if __name__ == "__main__":
    mcp.run(transport="stdio")