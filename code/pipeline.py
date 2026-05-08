import os
import json
from pathlib import Path
from typing import Optional, List
from pydantic import BaseModel, Field
from openai import OpenAI

from schema import TriageResult
from classifier import SupportClassifier
from retriever import SupportRetriever
from utils import seed_everything

class GeneratorOutput(BaseModel):
    can_answer: bool = Field(
        description="True if the support snippets contain enough information to fully and safely answer the user's query."
    )
    response: str = Field(
        description="The 100% grounded answer starting exactly with 'Based on [Company] support documentation...'. Blank if cannot answer."
    )
    justification: str = Field(
        description="Concise explanation of the response or why the information was missing."
    )
    confidence_score: float = Field(
        description="Confidence score between 0.0 and 1.0 of the response grounding."
    )
    sources: List[str] = Field(
        description="List of source filenames used to generate the answer."
    )

class TriagePipeline:
    def __init__(self, data_dir: str | Path):
        # Ensure reproducibility across the entire pipeline
        seed_everything(seed=42)
        
        self.classifier = SupportClassifier()
        self.retriever = SupportRetriever(data_dir=data_dir)
        self.client = OpenAI(
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1"
        )

    def process_ticket(self, issue: str, subject: str, company: Optional[str]) -> TriageResult:
        """
        Orchestrates the triage flow: Classify -> Retrieve -> Generate.
        Implements a Double-Check mechanism to ensure both safety and factual grounding.
        """
        # Step 1: Classification & Risk Assessment
        class_out = self.classifier.classify(issue, subject, company)
        result = class_out.triage_result
        
        # If classifier escalated it (high risk, ambiguous domain), return immediately
        if result.status == "escalated":
            return result
            
        # If it's an invalid request, the classifier already formulated a standard reply. Return it.
        if result.request_type == "invalid":
            return result

        # Determine which company namespace to search
        # If the original company was provided, use it. Otherwise use the classifier's inferred_company.
        search_company = company if company and company.lower() != "none" else class_out.inferred_company
        
        # Step 2: Retrieval
        snippets = self.retriever.retrieve(query=f"{subject}\n{issue}", company=search_company, k=3)
        
        if not snippets:
            # Escalation fallback if retrieval yields nothing
            result.status = "escalated"
            result.justification = "Support corpus does not contain the required information for this specific query."
            return result

        # Step 3: Grounded Generation (The Second Check)
        context_parts = []
        for s in snippets:
            context_parts.append(f"--- Source: {s['metadata']['filename']} ---\n{s['text']}")
        context_text = "\n\n".join(context_parts)
        
        # Truncate context to prevent 413 Request too large errors (~6000 tokens)
        if len(context_text) > 24000:
            context_text = context_text[:24000] + "\n...[Content Truncated]..."
        
        company_name = search_company.capitalize() if search_company else "The Company"
        
        system_prompt = (
            f"You are a strict technical support generator for {company_name}.\n"
            "You will be provided with a user's issue and relevant snippets from the support documentation.\n"
            "Rules:\n"
            "1. You must answer the query using ONLY the provided snippets. Do not use outside knowledge.\n"
            "2. If the snippets DO NOT contain the answer, set can_answer to false and leave response blank.\n"
            f"3. If you can answer it, set can_answer to true and START your response EXACTLY with: 'Based on {company_name} support documentation (Source: <filename>)...'\n"
            "4. Provide a brief justification for your decision."
        )
        
        schema_desc = json.dumps(GeneratorOutput.model_json_schema(), indent=2)
        system_prompt += (
            f"\n\nReturn ONLY a valid JSON object matching the following schema:\n{schema_desc}"
        )
        
        user_prompt = f"Issue:\n{subject}\n{issue}\n\nSnippets:\n{context_text}"
        
        gen_response = self.client.chat.completions.create(
            model="meta-llama/llama-4-scout-17b-16e-instruct",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            response_format={"type": "json_object"},
            max_tokens=1024,
            seed=42,
            temperature=0.0
        )
        
        try:
            gen_out = GeneratorOutput.model_validate_json(gen_response.choices[0].message.content)
        except Exception as e:
            result.status = "escalated"
            result.justification = f"JSON Schema Parsing Failure: {str(e)}"
            return result
        
        # Grounding Enforcement Check
        if not gen_out.can_answer:
            result.status = "escalated"
            result.justification = "Support corpus does not contain the required information for this specific query."
        elif gen_out.confidence_score < 0.75:
            result.status = "escalated"
            result.justification = "Low confidence: Retrieved documentation is not sufficiently specific for a grounded reply."
        else:
            result.response = gen_out.response
            result.justification = gen_out.justification
            
        return result
