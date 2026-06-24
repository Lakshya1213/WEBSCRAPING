import os
import json
import logging
from typing import List, Dict, Any, Optional
from openai import OpenAI
from browser_tool import BrowserTool
import config

logger = logging.getLogger("BrowserAgent.Agent")

class BrowserAgent:
    """
    A GPT-OSS Agent that integrates BrowserTool and utilizes OpenAI-compatible function calling
    to search the web, open webpages, search for keywords, and summarize information.
    """

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        # Prioritize key passed in constructor, fallback to config
        self.api_key = api_key or config.LLMAPI_API_KEY
        if not self.api_key or self.api_key == "your_api_key_here":
            logger.warning("LLMAPI_API_KEY is not configured or is using a placeholder. Calls to llmapi.ai will fail.")

        self.model = model or config.LLMAPI_MODEL
        self.base_url = config.LLMAPI_BASE_URL

        # Initialize the OpenAI-compatible client
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )

        # Initialize BrowserTool
        self.browser = BrowserTool()

        # State to persist text from the last opened webpage (allows 'find' to run without sending giant texts)
        self.last_opened_text = ""

    def _get_tools_definition(self) -> List[Dict[str, Any]]:
        """Returns the tools schema for OpenAI function calling."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "description": "Search the web using DuckDuckGo and retrieve a list of page titles, URLs, and snippets.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "The search query to look up on the web."
                            },
                            "max_results": {
                                "type": "integer",
                                "description": "Optional. The maximum number of search results to return.",
                                "default": 5
                            }
                        },
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "open",
                    "description": "Fetch the webpage content at the specified URL and extract clean text content.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "url": {
                                "type": "string",
                                "description": "The URL of the page to open and retrieve content from."
                            }
                        },
                        "required": ["url"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "find",
                    "description": (
                        "Find specific sections, sentences, or paragraphs in a page text that contain "
                        "the specified keyword. If you omit the 'text' argument, the tool will automatically "
                        "search inside the content of the webpage you opened last."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "text": {
                                "type": "string",
                                "description": "Optional. The full text content to search within. If omitted, uses the last opened webpage."
                            },
                            "keyword": {
                                "type": "string",
                                "description": "The keyword or phrase to match (case-insensitive)."
                            }
                        },
                        "required": ["keyword"]
                    }
                }
            }
        ]

    def run(self, user_prompt: str, max_iterations: int = 8) -> str:
        """
        Execute the agent loop to answer a prompt. The agent can invoke tools,
        process outputs, and loop until it produces the final answer.

        Args:
            user_prompt: The goal or query from the user.
            max_iterations: Maximum tool execution loops to prevent infinite runs.

        Returns:
            The final answer or summary produced by the agent.
        """
        logger.info(f"Agent starting task: '{user_prompt}'")

        system_prompt = (
            "You are a helpful AI assistant equipped with web browsing capabilities.\n"
            "You can use the following tools to accomplish the user's request:\n"
            "1. 'search': Use this to get search results (title, URL, snippet) for a query.\n"
            "2. 'open': Use this to fetch the full clean text of a specific URL.\n"
            "3. 'find': Use this to search a text for matching keywords (especially useful on long pages).\n\n"
            "Guidelines:\n"
            "- First search the web when asked about real-world facts, current events, or details you don't know.\n"
            "- Select the most relevant search results and open their URLs to get deep information.\n"
            "- Once you open a page, you can either read it or call the 'find' tool if the text is long and you are looking for a specific topic.\n"
            "- Combine findings from multiple sources if necessary and provide a coherent, summarized response."
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        tools = self._get_tools_definition()

        for iteration in range(max_iterations):
            logger.info(f"Iteration {iteration + 1}/{max_iterations}")

            try:
                # Call LLMAPI using OpenAI-compatible client
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=tools,
                    tool_choice="auto"
                )
            except Exception as e:
                logger.error(f"Failed to communicate with LLMAPI: {e}", exc_info=True)
                return f"Error communicating with LLM API: {str(e)}"

            response_message = response.choices[0].message
            tool_calls = response_message.tool_calls

            # We must append the model's message (which contains the tool call requests, if any)
            # Standard OpenAI client requires appending the message object directly.
            messages.append(response_message)

            if not tool_calls:
                logger.info("Agent finished thinking. Returning final response.")
                return response_message.content or "No response generated."

            logger.info(f"Agent requested {len(tool_calls)} tool calls.")

            for tool_call in tool_calls:
                function_name = tool_call.function.name
                tool_call_id = tool_call.id

                try:
                    function_args = json.loads(tool_call.function.arguments)
                except Exception as parse_err:
                    logger.error(f"Failed to parse tool arguments: {parse_err}")
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "name": function_name,
                        "content": f"Error: Failed to parse arguments JSON: {str(parse_err)}"
                    })
                    continue

                logger.info(f"Calling tool '{function_name}' with args: {function_args}")
                tool_output = ""

                try:
                    if function_name == "search":
                        query = function_args.get("query", "")
                        max_res = function_args.get("max_results", 5)
                        search_results = self.browser.search(query, max_res)

                        print("\n" + "=" * 80)
                        print("SEARCH RESULTS RETURNED TO GPT")
                        print("=" * 80)
                        print(search_results[:3000])
                        print("=" * 80 + "\n")

                        tool_output = search_results

                    elif function_name == "open":
                        url = function_args.get("url", "")
                        page_content = self.browser.open(url)
                        # Store in state
                        self.last_opened_text = page_content

                        # Guard against huge context windows: truncate if page is massive
                        if len(page_content) > 15000:
                            tool_output = (
                                page_content[:15000] +
                                f"\n\n[TRUNCATED. The page content was too long ({len(page_content)} characters). "
                                "Use the 'find' tool with keyword to search for specific sections.]"
                            )
                        else:
                            tool_output = page_content

                    elif function_name == "find":
                        text = function_args.get("text") or self.last_opened_text
                        keyword = function_args.get("keyword", "")

                        if not text:
                            tool_output = "Error: No text content provided to search, and no webpage has been opened yet."
                        else:
                            matches = self.browser.find(text, keyword)
                            tool_output = matches

                    else:
                        tool_output = f"Error: Function '{function_name}' is not supported."

                except Exception as tool_err:
                    logger.error(f"Exception during tool execution of '{function_name}': {tool_err}", exc_info=True)
                    tool_output = f"Error executing tool '{function_name}': {str(tool_err)}"

                # Append tool response
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "name": function_name,
                    "content": tool_output
                })

        logger.warning("Reached maximum iterations without generating a final response.")
        return "Error: Agent reached the maximum iteration threshold without finishing the task."