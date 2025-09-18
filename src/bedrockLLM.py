import boto3
import json
from typing import Optional, List, Any, Dict
from langchain.llms.base import LLM
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from botocore.exceptions import ClientError
from pydantic import PrivateAttr

# aws-azure-login --profile ams-master


# --- Bedrock LLM definition ---
class BedrockLLM(LLM):
    model_id: str
    session_profile: str = ""  # please set this
    region_name: str = ""  # please set this
    temperature: float = 0.5
    max_tokens: int = 512  # Required by Bedrock API
    inference_profile_arn: Optional[str] = None

    _session: Optional[boto3.Session] = PrivateAttr(default=None)
    _client: Optional[boto3.client] = PrivateAttr(default=None)
    _bound_tools: List[BaseTool] = PrivateAttr(default_factory=list)

    def _initialize_client(self):
        if self._session is None or self._client is None:
            self._session = boto3.Session(
                profile_name=self.session_profile, region_name=self.region_name
            )
            self._client = self._session.client(service_name="bedrock-runtime")

    @property
    def client(self):
        self._initialize_client()
        return self._client

    @property
    def _llm_type(self) -> str:
        return "bedrock"

    def _call(self, prompt: str, stop: Optional[List[str]] = None) -> str:
        native_request = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": prompt}],
                }
            ],
        }
        request_body = json.dumps(native_request)

        try:
            kwargs = {"modelId": self.model_id, "body": request_body}
            if self.inference_profile_arn:
                kwargs["inferenceProfileArn"] = self.inference_profile_arn

            response = self.client.invoke_model(**kwargs)

        except (ClientError, Exception) as e:
            raise ValueError(f"Error invoking model {self.model_id}: {e}")

        model_response = json.loads(response["body"].read())
        text = model_response["content"][0]["text"]
        return text

    def bind_tools(self, tools: List[BaseTool]) -> "BedrockLLM":
        """Bind tools to this LLM instance"""
        new_llm = self.__class__(
            model_id=self.model_id,
            session_profile=self.session_profile,
            region_name=self.region_name,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            inference_profile_arn=self.inference_profile_arn,
        )
        new_llm._bound_tools = tools.copy()
        return new_llm

    def invoke(self, messages: List[BaseMessage]) -> Any:
        """Invoke the LLM with messages, handling tool calls if tools are bound"""
        # Convert messages to a single prompt string
        prompt_parts = []
        for message in messages:
            if isinstance(message, SystemMessage):
                prompt_parts.append(f"System: {message.content}")
            elif isinstance(message, HumanMessage):
                prompt_parts.append(f"Human: {message.content}")
            else:
                prompt_parts.append(f"{message.content}")

        prompt = "\n".join(prompt_parts)

        # If tools are bound, add tool information to the prompt
        if self._bound_tools:
            tool_descriptions = []
            for tool in self._bound_tools:
                tool_descriptions.append(f"- {tool.name}: {tool.description}")

            tool_prompt = f"""
You have access to the following tools:
{chr(10).join(tool_descriptions)}

If you need to use a tool, respond with: TOOL_CALL: {{tool_name}} {{arguments_as_json}}
Otherwise, respond normally.
"""
            prompt = tool_prompt + "\n" + prompt

        response_text = self._call(prompt)

        # Check if the response contains a tool call
        if self._bound_tools and response_text.startswith("TOOL_CALL:"):
            # Parse tool call
            try:
                tool_call_parts = (
                    response_text.replace("TOOL_CALL:", "").strip().split(" ", 1)
                )
                tool_name = tool_call_parts[0]
                tool_args = (
                    json.loads(tool_call_parts[1]) if len(tool_call_parts) > 1 else {}
                )

                # Find and execute the tool
                for tool in self._bound_tools:
                    if tool.name == tool_name:
                        result = tool.invoke(tool_args)
                        return MockResponse(
                            content=str(result),
                            tool_calls=[
                                {"name": tool_name, "args": tool_args, "result": result}
                            ],
                        )

                return MockResponse(
                    content=f"Tool {tool_name} not found", tool_calls=[]
                )
            except Exception as e:
                return MockResponse(
                    content=f"Error executing tool call: {str(e)}", tool_calls=[]
                )

        return MockResponse(content=response_text, tool_calls=[])


class MockResponse:
    """Mock response object to simulate LangChain's response format"""

    def __init__(self, content: str, tool_calls: List[Dict] = None):
        self.content = content
        self.tool_calls = tool_calls or []
