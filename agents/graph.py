from langgraph.graph import StateGraph, START, END
from agents.state import AgentState, route_after_collection
from agents.nodes.planner_node import planner_node
from agents.nodes.collector_node import collector_node
from agents.nodes.standardizer_node import standardizer_node
from agents.nodes.exporter_node import exporter_node
from agents.nodes.eda_node import eda_node
from utils.logger import get_logger

logger = get_logger("graph_builder")


def route_from_planner(state: AgentState) -> str:
    """Маршрутизатор после планировщика."""
    if state.get("current_source"):
        return "collector_node"

    if state.get("standardized_datasets"):
        return "exporter_node"

    return END


def build_data_collection_graph():
    """Сборка и компиляция StateGraph."""
    logger.info("[INFO]: Инициализация графа DataCollectionAgent...")

    workflow = StateGraph(AgentState)

    workflow.add_node("planner_node", planner_node)
    workflow.add_node("collector_node", collector_node)
    workflow.add_node("standardizer_node", standardizer_node)
    workflow.add_node("exporter_node", exporter_node)
    workflow.add_node("eda_node", eda_node)

    workflow.add_edge(START, "planner_node")

    workflow.add_conditional_edges("planner_node", route_from_planner)
    workflow.add_conditional_edges("collector_node", route_after_collection)

    workflow.add_edge("standardizer_node", "planner_node")
    workflow.add_edge("exporter_node", "eda_node")
    workflow.add_edge("eda_node", END)

    return workflow.compile()
