import os
from darwin2.client.ollama import OllamaClient
from darwin2.configuration.ollama import OllamaConfig

config = OllamaConfig(
    samplers={"qwen2.5-3b-instruct": 1.0},
    n_samplers=2,
    n_correctors=0,
    n_evaluators=2,
)

client = OllamaClient(
    endpoints=["http://127.0.0.1:8000/generate"],
    corrector_endpoints=["http://127.0.0.1:8000/generate"],
    config=config,
    database_save=None,
)

with open("./monotone_k_spec.py", "r") as f:
    spec = f.read()

if __name__ == "__main__":
    client.start(
        spec,
        evolve_function_name="propose",
        solve_function_name="evaluate",
        inputs=(),
        log_base_path=os.environ["BASE_LOG_PATH"],
    )
