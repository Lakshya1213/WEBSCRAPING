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
                    "description": (
                        "Fetch the webpage content and extract clean text content. You can pass either "
                        "a link ID number (e.g. '0', '1', '2' from the search results in brackets) "
                        "or a direct URL string."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "id": {
                                "type": "string",
                                "description": "The link ID (e.g. '0', '1', '2') or the direct URL of the page to open."
                            }
                        },
                        "required": ["id"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "find",
                    "description": (
                        "Find specific sections, sentences, or paragraphs in the webpage you opened last "
                        "that contain the specified keyword (case-insensitive)."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "keyword": {
                                "type": "string",
                                "description": "The keyword or phrase to search for."
                            }
                        },
                        "required": ["keyword"]
                    }
                }
            }
        ]

    def run(self, user_prompt: str, max_iterations: int = 12) -> str:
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
                        target_id = function_args.get("id") or function_args.get("url", "")
                        page_content = self.browser.open(target_id)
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
                        keyword = function_args.get("keyword", "")
                        matches = self.browser.find(self.last_opened_text, keyword)
                        tool_output = matches

                    else:
                        tool_output = f"Error: Function '{function_name}' is not supported."

                except Exception as tool_err:
                    from gpt_oss.tools.simple_browser.backend import BackendError
                    if isinstance(tool_err, BackendError) or "Fetch failed" in str(tool_err) or "Search failed" in str(tool_err):
                        logger.warning(f"Tool '{function_name}' returned expected error: {tool_err}")
                    else:
                        logger.error(f"Unexpected exception during tool execution of '{function_name}': {tool_err}", exc_info=True)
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