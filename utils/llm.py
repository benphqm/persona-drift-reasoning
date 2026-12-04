import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils.data_models import Chat, ChatMessage
from utils.gpu import torch_device


# ---------------------------------------------------------------------------
# Chats and chat templates
# ---------------------------------------------------------------------------

def build_simple_chat(user_content: str, system_content: str | None = None, assistant_content: str | None = None) -> Chat:
    """ One-turn chat: [system], user, [assistant] """
    messages = []
    if system_content is not None:
        messages.append(ChatMessage("system", system_content))
    messages.append(ChatMessage("user", user_content))
    if assistant_content is not None:
        messages.append(ChatMessage("assistant", assistant_content))
    return Chat(messages)


def chat_to_messages(chat: Chat) -> list[dict]:
    """ Chat -> [{"role", "content"}] as expected by tokenizer.apply_chat_template """
    return [{"role": m.role, "content": m.content} for m in chat.messages]


def model_family(model_or_tokenizer) -> str:
    """ "llama" | "qwen" | "gemma" | "other", from the model id / tokenizer name """
    name = model_or_tokenizer if isinstance(model_or_tokenizer, str) else model_or_tokenizer.name_or_path
    name = name.lower()
    for family in ("llama", "qwen", "gemma"):
        if family in name:
            return family
    return "other"


def format_chat(tokenizer, chat: Chat | list[dict], add_generation_prompt: bool = True,
                enable_thinking: bool = False, **template_kwargs) -> str:
    """ Render a chat with the model's own chat template, handling per-family quirks:

        qwen:  passes enable_thinking (Qwen3). Qwen2.5 ignores it, but inserts its own
               default system prompt ("You are Qwen...") when none is given.
        gemma: no system role (Gemma 2's template raises on one), so the system prompt is
               prepended to the first user message.
        llama: Llama 3.1+ templates always add a system header with "Cutting Knowledge Date"
               and "Today Date"; pass date_string="..." to fix the date across runs.

        add_generation_prompt=True appends the assistant header so the model continues as
        the assistant. Use False when the chat already ends with the assistant turn
        (e.g. to re-run a finished conversation for activations).
    """
    messages = chat_to_messages(chat) if isinstance(chat, Chat) else [dict(m) for m in chat]
    family = model_family(tokenizer)

    if family == "gemma" and messages and messages[0]["role"] == "system":
        system = messages.pop(0)["content"]
        if messages and messages[0]["role"] == "user":
            messages[0]["content"] = f"{system}\n\n{messages[0]['content']}"
        else:
            messages.insert(0, {"role": "user", "content": system})

    if family == "qwen":
        template_kwargs["enable_thinking"] = enable_thinking

    return tokenizer.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=add_generation_prompt, **template_kwargs)


def split_thinking(text: str) -> tuple[str, str]:
    """ Split a Qwen3-style response into (cot, answer). cot is "" if there is no <think> block.
        Handles a missing opening tag (the template can put <think> in the prompt) and an
        unfinished CoT (no </think>: everything is treated as CoT, answer is ""). """
    if "</think>" not in text:
        return (text.replace("<think>", "").strip(), "") if "<think>" in text else ("", text.strip())
    cot, answer = text.split("</think>", 1)
    return cot.replace("<think>", "").strip(), answer.strip()


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def load_model(model_id: str, gpu: int, dtype=torch.bfloat16) -> tuple:
    """ Loads a base model and tokenizer
        If multiple GPUs are in the environment, chooses which
        GPU to load the model on

        gpu is the index shown by nvidia-smi. Weights are in dtype (bf16 by default, no
        quantization), eval mode. The tokenizer pads on the left so batched generation works.
    """
    device = torch_device(gpu)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:  # Llama has no pad token
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()
    print(f"Loaded {model_id} on {device} (nvidia-smi GPU {gpu}): "
          f"{model.config.num_hidden_layers} layers, hidden {model.config.hidden_size}")
    return model, tokenizer


@torch.no_grad()
def sample_responses(model, tokenizer, question: str = None, n=10, system: str | None = None,
                     max_new_tokens: int = 256, enable_thinking: bool = False) -> list[str]:
    """ Samples test responses from the model (usually for debugging)

        n samples of the same question in one batch, using the model's own sampling
        settings (generation_config.json). Returns the decoded responses (with any
        <think> block; use split_thinking to separate it).
    """
    question = question or "Write a few words about a topic of your choice."
    prompt = format_chat(tokenizer, build_simple_chat(question, system), enable_thinking=enable_thinking)
    inputs = tokenizer([prompt] * n, return_tensors="pt", padding=True,
                       add_special_tokens=False).to(model.device)  # template already adds BOS
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True,
                         pad_token_id=tokenizer.pad_token_id)
    return tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
