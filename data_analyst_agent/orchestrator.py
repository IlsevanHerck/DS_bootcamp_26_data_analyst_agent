"""Orchestrator that chains data-cleaning and EDA sub-graphs."""

import logging
from typing import Optional, TypedDict

import pandas as pd
from langgraph.graph import END, StateGraph

from data_cleaning_agent import make_lightweight_data_cleaning_agent
from eda_workflow.eda_workflow import make_eda_baseline_workflow

from data_analyst_agent.guardrails import check_pii_columns

logger = logging.getLogger(__name__)
AGENT_NAME = "data_analyst_agent"


def _build_invoke_state(
    data_raw: dict,
    user_instructions: Optional[str] = None,
    max_retries: int = 3,
    retry_count: int = 0,
) -> dict:
    """Return the full parent state required by native subgraph nodes."""
    return {
        "data_raw": data_raw,
        "user_instructions": user_instructions,
        "max_retries": max_retries,
        "retry_count": retry_count,
        "pii_flagged_columns": [],
        "data_cleaned": None,
        "data_cleaner_function": "",
        "data_cleaner_function_path": None,
        "data_cleaner_function_name": "",
        "data_cleaner_error": None,
        "cleaning_response": {},
        "eda_response": {},
        "dataframe": {},
        "results": {},
        "observations": {},
        "current_step": "",
        "summary": "",
        "recommendations": [],
    }


class DataAnalystAgent:
    """Thin orchestration layer for data cleaning and EDA.

    Compiles a LangGraph parent graph that runs the cleaning sub-graph
    first and, on success, feeds the cleaned data into the EDA sub-graph.

    Parameters
    ----------
    model : langchain_core.language_models.BaseChatModel
        The chat model used by both sub-graphs.
    checkpointer : object, optional
        LangGraph checkpointer for state persistence.

    Attributes
    ----------
    response : dict or None
        Raw output from the last ``invoke_workflow`` call.
    """

    def __init__(self, model, checkpointer: Optional[object] = None) -> None:
        self.model = model
        self.checkpointer = checkpointer
        self.response = None
        self._compiled_graph = make_data_analyst_agent(
            model=model,
            checkpointer=checkpointer,
        )

    def invoke_workflow(
        self,
        filepath: str,
        user_instructions: Optional[str] = None,
        max_retries: int = 3,
        retry_count: int = 0,
        **kwargs,
    ) -> None:
        """Read a CSV and run the full cleaning-then-EDA pipeline."""
        df = pd.read_csv(filepath)

        response = self._compiled_graph.invoke(
            _build_invoke_state(
                data_raw=df.to_dict(),
                user_instructions=user_instructions,
                max_retries=max_retries,
                retry_count=retry_count,
            ),
            **kwargs,
        )

        self.response = response
        return None

    def get_data_cleaned(self) -> Optional[pd.DataFrame]:
        """Return the cleaned DataFrame, or ``None`` if unavailable."""
        if self.response and self.response.get("data_cleaned"):
            return pd.DataFrame(self.response.get("data_cleaned"))
        return None

    def get_eda_summary(self) -> Optional[str]:
        """Return the EDA summary text, or ``None`` if unavailable."""
        if not self.response:
            return None
        return self.response.get("summary") or self.response.get(
            "eda_response", {},
        ).get("summary")

    def get_eda_recommendations(self) -> Optional[list]:
        """Return the list of EDA recommendations, or ``None`` if unavailable."""
        if not self.response:
            return None
        return self.response.get("recommendations") or self.response.get(
            "eda_response", {},
        ).get("recommendations")

    def get_eda_results(self) -> Optional[dict]:
        """Return the raw EDA results dict, or ``None`` if unavailable."""
        if not self.response:
            return None
        return self.response.get("results") or self.response.get(
            "eda_response", {},
        ).get("results")

    def get_pii_flags(self) -> list:
        """Return column names flagged as potential PII, or empty list."""
        if self.response:
            return self.response.get("pii_flagged_columns", [])
        return []


def make_data_analyst_agent(model, checkpointer: Optional[object] = None):
    """Build a parent graph that orchestrates existing cleaning and EDA graphs."""

    cleaning_graph = make_lightweight_data_cleaning_agent(
        model=model,
        checkpointer=checkpointer,
    )
    eda_graph = make_eda_baseline_workflow(
        model=model,
        checkpointer=checkpointer,
    )

    # Superset of parent, cleaning, and EDA state keys for native subgraph nodes.
    class OrchestrationState(TypedDict):
        data_raw: dict
        user_instructions: Optional[str]
        max_retries: int
        retry_count: int
        pii_flagged_columns: list
        data_cleaned: Optional[dict]
        data_cleaner_function: str
        data_cleaner_function_path: Optional[str]
        data_cleaner_function_name: str
        data_cleaner_error: Optional[str]
        cleaning_response: dict
        eda_response: dict
        dataframe: dict
        results: dict
        observations: dict
        current_step: str
        summary: str
        recommendations: list

    def pii_check_node(state: OrchestrationState) -> dict:
        """Flag columns that look like PII before any LLM call."""
        logger.info("Running PII guardrail")
        columns = list(state.get("data_raw", {}).keys())
        flagged = check_pii_columns(columns)
        if flagged:
            logger.warning("PII guardrail flagged columns: %s", flagged)
        return {"pii_flagged_columns": flagged}

    def route_after_pii_check(state: OrchestrationState) -> str:
        """Block the pipeline if PII columns were detected."""
        if state.get("pii_flagged_columns"):
            return "end"
        return "clean_data"

    def prepare_eda_node(state: OrchestrationState) -> dict:
        """Map cleaned data into the EDA subgraph's expected state keys."""
        logger.info("Preparing EDA subgraph input")
        return {
            "dataframe": state.get("data_cleaned") or {},
            "results": {},
            "observations": {},
            "current_step": "",
            "summary": "",
            "recommendations": [],
        }

    def finalize_results_node(state: OrchestrationState) -> dict:
        """Pack subgraph outputs for backward-compatible response access."""
        cleaning_response = {
            "user_instructions": state.get("user_instructions"),
            "data_raw": state.get("data_raw", {}),
            "data_cleaned": state.get("data_cleaned"),
            "data_cleaner_function": state.get("data_cleaner_function"),
            "data_cleaner_function_path": state.get("data_cleaner_function_path"),
            "data_cleaner_function_name": state.get("data_cleaner_function_name"),
            "data_cleaner_error": state.get("data_cleaner_error"),
            "max_retries": state.get("max_retries", 3),
            "retry_count": state.get("retry_count", 0),
        }
        eda_response = {
            "dataframe": state.get("dataframe", {}),
            "results": state.get("results", {}),
            "observations": state.get("observations", {}),
            "current_step": state.get("current_step", ""),
            "summary": state.get("summary", ""),
            "recommendations": state.get("recommendations", []),
        }
        return {
            "cleaning_response": cleaning_response,
            "eda_response": eda_response,
        }

    def route_after_cleaning(state: OrchestrationState) -> str:
        """Route to EDA if cleaning succeeded, otherwise end."""
        cleaned = state.get("data_cleaned")
        cleaning_error = state.get("data_cleaner_error")
        if cleaned and cleaning_error is None:
            return "prepare_eda"
        return "end"

    workflow = StateGraph(OrchestrationState)

    workflow.add_node("pii_check", pii_check_node)
    workflow.add_node("clean_data", cleaning_graph)
    workflow.add_node("prepare_eda", prepare_eda_node)
    workflow.add_node("run_eda", eda_graph)
    workflow.add_node("finalize_results", finalize_results_node)

    workflow.set_entry_point("pii_check")
    workflow.add_conditional_edges(
        "pii_check",
        route_after_pii_check,
        {"clean_data": "clean_data", "end": END},
    )
    workflow.add_conditional_edges(
        "clean_data",
        route_after_cleaning,
        {"prepare_eda": "prepare_eda", "end": END},
    )
    workflow.add_edge("prepare_eda", "run_eda")
    workflow.add_edge("run_eda", "finalize_results")
    workflow.add_edge("finalize_results", END)

    return workflow.compile(checkpointer=checkpointer, name=AGENT_NAME)
