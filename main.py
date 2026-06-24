import sys
import argparse
import logging
from agent import BrowserAgent
import config

# Retrieve logger configured in config.py
logger = logging.getLogger("BrowserAgent.Main")

def main() -> None:
    parser = argparse.ArgumentParser(description="GPT-OSS Browser-Enabled Agent CLI")
    parser.add_argument("query", type=str, nargs="?", help="The search query or instruction to execute.")
    parser.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="Run the agent in an interactive loop."
    )

    args = parser.parse_args()

    # Pre-flight API check warning
    if not config.LLMAPI_API_KEY or config.LLMAPI_API_KEY == "your_api_key_here":
        print("\n" + "!" * 80)
        print("WARNING: LLMAPI_API_KEY environment variable is not configured.")
        print("Please obtain an API key from https://api.llmapi.ai/ and configure it in '.env' as:")
        print("LLMAPI_API_KEY=your_actual_api_key")
        print("!" * 80 + "\n")

    logger.info("Initializing BrowserAgent...")
    agent = BrowserAgent()

    # If no query is provided, or the user requested interactive mode
    if args.interactive or not args.query:
        print("=" * 70)
        print("GPT-OSS Browser Agent CLI - Interactive Mode")
        print("Type your questions, and the agent will use web capabilities to answer them.")
        print("Type 'exit' or 'quit' to terminate.")
        print("=" * 70)

        while True:
            try:
                prompt = input("\nAgent Prompt > ").strip()
                if not prompt:
                    continue
                if prompt.lower() in ["exit", "quit"]:
                    print("Exiting. Goodbye!")
                    break

                print("\n[Processing request with browser tools...]")
                response = agent.run(prompt)
                print(f"\n[Agent Response]\n{response}\n")

            except KeyboardInterrupt:
                print("\nSession interrupted. Exiting...")
                break
            except Exception as e:
                logger.error(f"Error during interactive agent execution: {e}", exc_info=True)
                print(f"\nAn error occurred: {e}")
    else:
        # Run standard single query mode
        query = args.query
        print(f"\nRunning Agent Query: '{query}'")
        print("[Processing request with browser tools...]")
        try:
            response = agent.run(query)
            print(f"\n[Agent Response]\n{response}\n")
        except Exception as e:
            logger.error(f"Error during query execution: {e}", exc_info=True)
            print(f"\nAn error occurred: {e}")

if __name__ == "__main__":
    main()
