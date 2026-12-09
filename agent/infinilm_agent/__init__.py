"""InfiniLM 自主进化 Agent。

模块划分：
    config    配置
    env       命令执行
    workspace git/补丁/实验分支
    llm       OpenAI 兼容 LLM 接入
    tools     构建/基准/剖析/正确性
    analyze   性能诊断
    planner   优化假设生成（规则知识库 + LLM）
    memory    实验记忆
    loop      闭环主控
    report    报告生成
"""

__version__ = "0.1.0"
