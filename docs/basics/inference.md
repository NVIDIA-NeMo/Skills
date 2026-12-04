# Inference

Here are the instructions on how to run inference with our repo.

## Download/convert the model

Get the model you want to use. You can use any model that's supported by vLLM, sglang, TensorRT-LLM or Megatron.
You can also use [Nvidia NIM API](https://www.nvidia.com/en-us/ai/) for models that are hosted there.

## Start the server

Start the server hosting your model. Skip this step if you want to use cloud models through an API.

```bash
ns start_server \
    --cluster local \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --server_type vllm \
    --server_gpus 1 \
    --server_nodes 1
```

Code execution has been removed from NeMo-Skills (the former `--with_sandbox` option now stops with an error).
If the model needs to execute code, use [NeMo-Gym](https://github.com/NVIDIA-NeMo/Gym).

You could also launch an interactive web chat application by adding `--launch_chat_interface`, for more details see the [Chat Interface documentation](chat_interface.md).

## Send inference requests

Click on :material-plus-circle: symbols in the snippet below to learn more details.


=== "Self-hosted models"

    ```python
    from nemo_skills.inference.model import get_model
    from nemo_skills.prompt.utils import get_prompt
    import asyncio

    llm = get_model(model="meta-llama/Llama-3.1-8B-Instruct", server_type="vllm")  # localhost by default
    prompt_obj = get_prompt('generic/default') # (1)!
    prompt = prompt_obj.fill({'question': "What's 2 + 2?"})
    print(prompt) # (2)!
    output = asyncio.run(llm.generate_async(prompt=prompt))
    print(output["generation"]) # (3)!
    ```

    1.   Here we use [generic/default](https://github.com/NVIDIA-NeMo/Skills/tree/main/nemo_skills/prompt/config/generic/default.yaml) config.

         See [nemo_skills/prompt/config](https://github.com/NVIDIA-NeMo/Skills/tree/main/nemo_skills/prompt/config) for more config options
         or [create your own prompts](prompt-format.md)


    2.   This should print

         ```python-console
         >>> print(prompt)
         [{'role': 'user', 'content': "What's 2 + 2?"}]
         ```

         If you don't want to use our prompt class, just create this list yourself

    3.   This should print
         ```python-console
         >>> print(output["generation"])
         2 + 2 = 4.
         ```

=== "API models"

    ```python
    from nemo_skills.inference.model import get_model
    from nemo_skills.prompt.utils import get_prompt
    import asyncio

    llm = get_model( # (1)!
        server_type="openai",  # NIM models are using OpenAI API
        base_url="https://integrate.api.nvidia.com/v1",
        model="meta/llama-3.1-8b-instruct",
    )
    prompt_obj = get_prompt('generic/default') # (2)!

    prompt = prompt_obj.fill({'question': "What's 2 + 2?"})

    print(prompt) # (3)!
    output = asyncio.run(llm.generate_async(prompt=prompt))
    print(output["generation"]) # (4)!
    ```

    1.   Don't forget to define `NVIDIA_API_KEY`.

         To use OpenAI models, use `OPENAI_API_KEY` and set `base_url=https://api.openai.com/v1`.

    2.   Here we use [generic/default](https://github.com/NVIDIA-NeMo/Skills/tree/main/nemo_skills/prompt/config/generic/default.yaml) config.

         See [nemo_skills/prompt/config](https://github.com/NVIDIA-NeMo/Skills/tree/main/nemo_skills/prompt/config) for more config options
         or [create your own prompts](prompt-format.md)


    3.   This should print

         ```python-console
         >>> print(prompt)
         [{'role': 'user', 'content': "What's 2 + 2?"}]
         ```

         If you don't want to use our prompt class, just create this list yourself

    4.   This should print
         ```python-console
         >>> print(output["generation"])
         2 + 2 = 4.
         ```

If you want to use completions api, you can also provide `tokenizer` parameter to `get_prompt` and it will use
tokenizer's chat template to format messages and return you a string.

You can learn more about how our prompt formatting works in the [prompt format docs](../basics/prompt-format.md).

!!! note

    You can also use slurm config when launching a server. If you do that, add `host=<slurm node hostname>`
    to the `get_model` call and define `NEMO_SKILLS_SSH_KEY_PATH` and `NEMO_SKILLS_SSH_SERVER` env vars
    to set the connection through ssh.