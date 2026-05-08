from typing import Literal
from pydantic import BaseModel, Field

class TriageResult(BaseModel):
    """
    The final output schema representing a triaged support ticket.
    Must perfectly align with the required 5-column CSV output format.
    """
    status: Literal["replied", "escalated"] = Field(
        description="Whether the agent should answer directly or escalate"
    )
    product_area: str = Field(
        description="The most relevant support category or domain area"
    )
    response: str = Field(
        description="A user-facing answer grounded in the support corpus, or an out-of-scope message"
    )
    justification: str = Field(
        description="A concise explanation of the decision & response"
    )
    request_type: Literal["product_issue", "feature_request", "bug", "invalid"] = Field(
        description="The best-fit request classification"
    )
