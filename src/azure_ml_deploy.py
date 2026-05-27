from azure.ai.ml import MLClient
from azure.ai.ml.entities import (
    ManagedOnlineEndpoint,
    ManagedOnlineDeployment,
    Model,
    Environment,
    CodeConfiguration,
)
from azure.identity import InteractiveBrowserCredential
from azure.ai.ml.constants import AssetTypes

SUBSCRIPTION_ID = "PASTE_SUBSCRIPTION_ID_HERE"
RESOURCE_GROUP = "deakinuni"
WORKSPACE_NAME = "Share-Market-Trading-Agent"

MODEL_NAME = "share-trading-recommendation-model"
ENDPOINT_NAME = "share-trading-endpoint"
DEPLOYMENT_NAME = "blue"

ml_client = MLClient(
    InteractiveBrowserCredential(), SUBSCRIPTION_ID, RESOURCE_GROUP, WORKSPACE_NAME)

model = Model(
    path="models/recommendation_model.pkl",
    name=MODEL_NAME,
    type=AssetTypes.CUSTOM_MODEL,
)

registered_model = ml_client.models.create_or_update(model)
print("Model registered")

endpoint = ManagedOnlineEndpoint(
    name=ENDPOINT_NAME,
    auth_mode="key",
)
ml_client.online_endpoints.begin_create_or_update(endpoint).result()
print("Endpoint created")

# environment = Environment(
#     name="share-trading-env",
#     image="mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu22.04:latest",
#     conda_file="environment/conda.yml"
# )

registered_env = "azureml://registries/azureml/environments/sklearn-1.5/labels/latest"
print("Using curated Azure ML sklearn environment")

# registered_env = ml_client.environments.create_or_update(environment)
# print("Environment registered")

deployment = ManagedOnlineDeployment(
    name=DEPLOYMENT_NAME,
    endpoint_name=ENDPOINT_NAME,
    model=registered_model,
    environment=registered_env,
    code_configuration=CodeConfiguration(code="src", scoring_script="score.py"),
    instance_type="Standard_DS3_v2",
    instance_count=1,
)

ml_client.online_deployments.begin_create_or_update(deployment).result()
print("Deployment created")

endpoint.traffic = {DEPLOYMENT_NAME: 100}
ml_client.online_endpoints.begin_create_or_update(endpoint).result()

print("Deployment finished.")
print(f"Endpoint name: {ENDPOINT_NAME}")