import io
import os
import json
import base64
import logging

import numpy as np
import requests
import torch
from PIL import Image

logger = logging.getLogger("ReveImage")

API_BASE = "https://api.reve.com"

ASPECT_RATIOS = ["1:1", "16:9", "9:16", "3:2", "2:3", "4:3", "3:4", "auto"]


def _get_api_key() -> str:
    key = os.getenv("REVE_API_KEY")
    if not key:
        raise ValueError(
            "未检测到 REVE_API_KEY 环境变量，请先设置后再使用 Reve 节点。"
        )
    return key


def _tensor_to_base64(tensor: torch.Tensor) -> str:
    if tensor.dim() == 4:
        tensor = tensor[0]
    img_np = (tensor.cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    img = Image.fromarray(img_np)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _base64_to_tensor(b64_str: str) -> torch.Tensor:
    img_data = base64.b64decode(b64_str)
    img = Image.open(io.BytesIO(img_data)).convert("RGB")
    img_np = np.array(img).astype(np.float32) / 255.0
    return torch.from_numpy(img_np).unsqueeze(0)


def _make_headers(api_key: str) -> dict:
    return {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
        "Content-Type": "application/json",
    }


def _post_and_parse(endpoint: str, payload: dict) -> tuple[torch.Tensor, str]:
    api_key = _get_api_key()
    headers = _make_headers(api_key)
    url = f"{API_BASE}{endpoint}"

    logger.info("Reve API request -> %s", url)
    response = requests.post(url, headers=headers, json=payload, timeout=300)
    response.raise_for_status()

    result = response.json()

    log_lines = [
        f"Request ID: {result.get('request_id', 'N/A')}",
        f"Credits used: {result.get('credits_used', 'N/A')}",
        f"Credits remaining: {result.get('credits_remaining', 'N/A')}",
    ]

    if result.get("content_violation"):
        raise ValueError("Reve API: 内容策略违规 (content policy violation)")

    b64_image = result.get("image")
    if not b64_image:
        raise ValueError(
            f"Reve API 返回中未找到图片数据。响应: "
            f"{json.dumps(result, ensure_ascii=False)[:500]}"
        )

    tensor = _base64_to_tensor(b64_image)
    return tensor, "\n".join(log_lines)


# ---------------------------------------------------------------------------
# Node 1: Reve Image Create
# ---------------------------------------------------------------------------
class ReveImageCreate:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "描述你想要生成的图片...",
                }),
                "aspect_ratio": (ASPECT_RATIOS, {"default": "1:1"}),
                "version": ("STRING", {"default": "latest"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "log")
    FUNCTION = "generate"
    CATEGORY = "Reve"

    def generate(self, prompt: str, aspect_ratio: str, version: str):
        if not prompt.strip():
            raise ValueError("prompt 不能为空")

        payload = {
            "prompt": prompt,
            "aspect_ratio": aspect_ratio,
            "version": version,
        }

        tensor, log = _post_and_parse("/v1/image/create", payload)
        return (tensor, log)


# ---------------------------------------------------------------------------
# Node 2: Reve Image Edit
# ---------------------------------------------------------------------------
class ReveImageEdit:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "edit_instruction": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "描述你想要对图片进行的编辑...",
                }),
                "aspect_ratio": (ASPECT_RATIOS, {"default": "1:1"}),
                "version": ("STRING", {"default": "latest"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "log")
    FUNCTION = "edit"
    CATEGORY = "Reve"

    def edit(
        self,
        image: torch.Tensor,
        edit_instruction: str,
        aspect_ratio: str,
        version: str,
    ):
        if not edit_instruction.strip():
            raise ValueError("edit_instruction 不能为空")

        payload = {
            "edit_instruction": edit_instruction,
            "reference_image": _tensor_to_base64(image),
            "aspect_ratio": aspect_ratio,
            "version": version,
        }

        tensor, log = _post_and_parse("/v1/image/edit", payload)
        return (tensor, log)


# ---------------------------------------------------------------------------
# Node 3: Reve Image Remix
# ---------------------------------------------------------------------------
class ReveImageRemix:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_1": ("IMAGE",),
                "prompt": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "描述你想要如何混合这些图片...",
                }),
                "aspect_ratio": (ASPECT_RATIOS, {"default": "1:1"}),
                "version": ("STRING", {"default": "latest"}),
            },
            "optional": {
                "image_2": ("IMAGE",),
                "image_3": ("IMAGE",),
                "image_4": ("IMAGE",),
                "image_5": ("IMAGE",),
                "image_6": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "log")
    FUNCTION = "remix"
    CATEGORY = "Reve"

    def remix(
        self,
        image_1: torch.Tensor,
        prompt: str,
        aspect_ratio: str,
        version: str,
        image_2=None,
        image_3=None,
        image_4=None,
        image_5=None,
        image_6=None,
    ):
        if not prompt.strip():
            raise ValueError("prompt 不能为空")

        reference_images = [_tensor_to_base64(image_1)]
        for img in (image_2, image_3, image_4, image_5, image_6):
            if img is not None:
                reference_images.append(_tensor_to_base64(img))

        payload = {
            "prompt": prompt,
            "reference_images": reference_images,
            "aspect_ratio": aspect_ratio,
            "version": version,
        }

        tensor, log = _post_and_parse("/v1/image/remix", payload)
        return (tensor, log)


# ---------------------------------------------------------------------------
# Mappings
# ---------------------------------------------------------------------------
NODE_CLASS_MAPPINGS = {
    "ReveImageCreate": ReveImageCreate,
    "ReveImageEdit": ReveImageEdit,
    "ReveImageRemix": ReveImageRemix,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ReveImageCreate": "Reve Image Create",
    "ReveImageEdit": "Reve Image Edit",
    "ReveImageRemix": "Reve Image Remix",
}
