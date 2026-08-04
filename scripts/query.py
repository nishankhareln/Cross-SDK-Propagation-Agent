"""
scripts/query.py

Interactive retrieval testing tool.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from configs import settings
from adapters.adapters import ADAPTER_REGISTRY, get_adapter
from adapters.router import AdapterRouter
from vectordb.schema import CODE_COLLECTION, DOCS_COLLECTION, SOPS_COLLECTION, IMAGE_COLLECTION
from utils.logger import get_logger

logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Query the RAG pipeline")
    parser.add_argument("query", help="Your search query")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results")
    parser.add_argument("--adapter", choices=list(ADAPTER_REGISTRY.keys()), help="Force a specific adapter")
    parser.add_argument("--language", help="Filter by programming language")
    parser.add_argument(
        "--collections",
        nargs="+",
        choices=[CODE_COLLECTION, DOCS_COLLECTION, SOPS_COLLECTION, IMAGE_COLLECTION],
        help="Restrict retrieval to specific collections",
    )
    parser.add_argument("--no-rerank", action="store_true", help="Skip reranking (faster)")
    parser.add_argument("--generate-local", action="store_true", help="Generate an answer with the local fine-tuned adapter")
    parser.add_argument("--training-config", default=str(settings.local_generation.config_path), help="Fine-tuning config used to resolve adapter checkpoints")
    parser.add_argument("--adapter-checkpoint", help="Optional explicit adapter or merged-model directory")
    parser.add_argument("--max-new-tokens", type=int, default=settings.local_generation.max_new_tokens, help="Maximum number of generation tokens for local inference")
    args = parser.parse_args()

    router = AdapterRouter()

    if args.adapter:
        adapter_name = args.adapter
        confidence = 1.0
        reasoning = "manually specified"
    else:
        prediction = router.predict(args.query)
        adapter_name = prediction.adapter_name
        confidence = prediction.confidence
        reasoning = prediction.reasoning

    print(f"\nAdapter: {adapter_name} (confidence: {confidence:.0%}) - {reasoning}")

    adapter = get_adapter(adapter_name)
    filters = {"language": args.language} if args.language else None
    result = adapter.run(
        args.query,
        top_k=args.top_k,
        filters=filters,
        collections=args.collections,
        skip_rerank=args.no_rerank,
    )

    print(f"\n{result.context_summary()}")

    if args.generate_local:
        from adapters.local_llm import LocalAdapterLLM

        llm = LocalAdapterLLM(config_path=args.training_config)
        answer = llm.generate_from_adapter_response(
            result,
            adapter_name=adapter_name,
            adapter_path=args.adapter_checkpoint,
            max_new_tokens=args.max_new_tokens,
        )
        print(f"\n{'=' * 60}")
        print("LOCAL MODEL ANSWER:")
        print(answer)
        return

    print(f"\n{'=' * 60}")
    print("SYSTEM PROMPT:")
    print(result.system_prompt)
    print(f"\n{'=' * 60}")
    print("USER PROMPT (sent to LLM):")
    print(result.built_prompt[:2000], "..." if len(result.built_prompt) > 2000 else "")
    print(f"\n{'=' * 60}")
    print("To send to GPT-4o, add to your script:")
    print("  messages = result.to_llm_messages()")
    print("  openai_client.chat.completions.create(model='gpt-4o', messages=messages)")


if __name__ == "__main__":
    main()
