import boto3
import json
from typing import List
from langchain.embeddings.base import Embeddings
from botocore.exceptions import ClientError


class BedrockEmbeddings(Embeddings):
    model_id: str
    session_profile: str = ""
    region_name: str = ""

    def __init__(
        self,
        model_id: str,
        session_profile: str = "",  # please set this
        region_name: str = "",  # please set this
    ):
        self.model_id = model_id
        self.session_profile = session_profile
        self.region_name = region_name
        self.session = boto3.Session(
            profile_name=self.session_profile, region_name=self.region_name
        )
        self.client = self.session.client(service_name="bedrock-runtime")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        native_request = {"inputText": text}
        request_body = json.dumps(native_request)

        try:
            response = self.client.invoke_model(
                modelId=self.model_id, body=request_body
            )
        except (ClientError, Exception) as e:
            raise ValueError(
                f"Error invoking Bedrock embedding model {self.model_id}: {e}"
            )

        model_response = json.loads(response["body"].read())
        embedding = model_response.get("embedding")

        if embedding is None:
            raise ValueError("No embedding returned from the model")

        return embedding
