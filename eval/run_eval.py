import asyncio
import httpx

API_BASE = "http://localhost:8000"

SAMPLE_DOCS = [
    {
        "title": "System SLA & Failover Policy",
        "source": "architecture-handbook",
        "content": (
            "Production API gateways enforce a 99.95% availability SLA with multi-AZ "
            "failover in AWS eu-west-1. Circuit breakers trip after 5 consecutive 5xx "
            "errors within 10 seconds, routing traffic to degraded read-only replicas."
        ),
    },
    {
        "title": "Token Budget & Caching Standard",
        "source": "ai-governance",
        "content": (
            "All LLM endpoints cap context windows at 4,000 tokens and cache normalized "
            "queries in Redis for 3,600 seconds to cut inference spend by 45%."
        ),
    },
]

TEST_CASES = [
    {
        "query": "What triggers the production circuit breaker and what is the SLA?",
        "expected_grounded": True,
    },
    {
        "query": "What is our Kubernetes GPU cluster size in us-east-2?",
        "expected_grounded": True,
    },
]


async def main():
    async with httpx.AsyncClient(timeout=60.0) as client:
        for doc in SAMPLE_DOCS:
            r = await client.post(f"{API_BASE}/v1/documents", json=doc)
            print("Ingested:", r.json())

        for case in TEST_CASES:
            r = await client.post(
                f"{API_BASE}/v1/query",
                json={"query": case["query"], "bypass_cache": True},
            )
            data = r.json()
            v = data["verification"]
            t = data["telemetry"]
            print(f"\nQuery: {case['query']}")
            print(f"Answer: {data['answer']}")
            print(
                f"Grounded: {v['is_grounded']} | Hallucination Score: {v['hallucination_score']}"
            )
            print(f"Latency: {t['latency_ms']}ms | Cost: ${t['estimated_cost_usd']}")


if __name__ == "__main__":
    asyncio.run(main())
