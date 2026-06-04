import os
import yaml
import base64
from langchain_openai import ChatOpenAI

def load_model(model_id: str):
    mlflow_host = os.environ.get("MLFLOW_AI_GATEWAY_URI", os.environ["MLFLOW_TRACKING_URI"]).rstrip("/")
    user = os.environ.get("MLFLOW_AI_GATEWAY_USERNAME", os.environ["MLFLOW_TRACKING_USERNAME"])
    pw = os.environ.get("MLFLOW_AI_GATEWAY_PASSWORD", os.environ["MLFLOW_TRACKING_PASSWORD"])

    # Create the Basic Auth string: "username:password" encoded in base64
    auth_str = f"{user}:{pw}"
    encoded_auth = base64.b64encode(auth_str.encode("ascii")).decode("ascii")

    llm = ChatOpenAI(
        model=model_id,
        # Ensure the path points correctly to your MLflow Deployments/Gateway route
        base_url=f"{mlflow_host}/gateway/mlflow/v1", 
        # We pass the Basic Auth token as the 'api_key'
        api_key=encoded_auth, 
        default_headers={
            "Authorization": f"Basic {encoded_auth}"
        }
    )

    return llm