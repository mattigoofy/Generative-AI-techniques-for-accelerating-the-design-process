import json
import math
import os
import re
import time
from decimal import Decimal as D
from typing import Any

import numpy as np
import plotly.graph_objects as go
from dotenv import load_dotenv
from mistralai.client import Mistral
from utils.config_file import config

load_dotenv()

def llm_api_call(roles: list[str], prompts: list[str]) -> str:
    """Make an API call to the Mistral API."""
    if len(roles) != len(prompts):
        raise ValueError("Roles and prompts must have the same length")

    model: str = "mistral-small-latest"
    max_generation_tokens: int = 500
    temperature: float = 0.0

    client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])
    time.sleep(2)

    messages = []
    for i in range(len(roles)):
        messages.append({"role": roles[i], "content": prompts[i]})

    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_generation_tokens,
        "temperature": temperature,
    }

    return client.chat.complete(**payload).choices[0].message.content

