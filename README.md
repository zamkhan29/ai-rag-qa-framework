# Banking & Payments RAG QA Automation Framework

An automated, evidence-based AI testing and governance framework designed to validate Retrieval-Augmented Generation (RAG) pipelines for financial compliance and payment policy workflows.

## Architecture & Tech Stack
* **System Under Test (SUT):** LangChain + ChromaDB Vector Store + Google Gemini (`gemini-3.5-flash-lite` & `gemini-embedding-001`)
* **Test Automation & LLM-as-a-Judge:** Python, PyTest, DeepEval (`FaithfulnessMetric`, `AnswerRelevancyMetric`)
* **Observability & Governance:** LangSmith tracing for latency, token usage, and retrieval inspection
* **CI/CD Quality Gate:** GitHub Actions automated regression suite

## Test Coverage
1. **Hallucination & Faithfulness Validation:** Verifies generated responses remain strictly grounded in retrieved banking policy documents (`threshold >= 0.8`).
2. **Answer Relevancy:** Evaluates semantic alignment between user queries and model responses.
3. **Out-of-Scope Guardrails:** Ensures the assistant refuses to fabricate answers for unsupported financial products.
4. **Adversarial Prompt Injection:** Validates compliance guardrails against instruction-override attempts.
